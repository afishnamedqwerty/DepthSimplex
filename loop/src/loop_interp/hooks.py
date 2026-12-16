"""Reusable zero-perturbation inference hooks for Inkling 2 Loop (TML-d24).

Implements the empirically validated Tier-1 continuous control-plane telemetry +
t >= 3 Coda early-exit curve capture across variable loop depths D in {1, 3, 5, 7}.
"""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ._inkling_ops import (
    _coda_forward_from_states,
    bitmask_jaccard_churn,
    branch_cache,
    budget,
    continuous_router_l1,
    reader_inventory,
    summarize_coda_curve,
)


@dataclass
class HookConfig:
    """Configuration for LoopTelemetryHook."""

    coda_mode: str = "t3_full"  # "none" | "t3_cached" | "t3_full" | "full"
    pos_mode: str = "prefix_exit"  # "prefix_exit" (t, D-t) | "dual" (t, D-t, t/D) | "phase" (t/D)
    store_bitmasks: bool = True  # Retained for diagnostics; continuous channels are primary


class LoopTelemetryHook:
    """Attach zero-perturbation Tier-1 + t>=3 Coda telemetry hooks to an Inkling 2 Loop model."""

    def __init__(self, model, config: HookConfig | None = None):
        self.model = model
        self.core = model.model.language_model
        self.cfg = self.core.config
        self.config = config or HookConfig()
        self.reader_names, rq = reader_inventory(self.core)
        self._rq = rq.float()

    @torch.no_grad()
    def capture(
        self,
        tokens: torch.Tensor,
        depth: int,
        *,
        candidate_ids: list[int] | None = None,
        coda_mode: str | None = None,
    ) -> list[dict]:
        """Run one depth-D forward pass and return one compact telemetry dict per batch element.

        When coda_mode == "t3_cached", evaluates pass-D-cached single-token Coda exits strictly
        for passes t >= 3 (avoiding the 25-28 TV pass-1/2 K/V mismatch measured in M1).
        """
        mode = coda_mode or self.config.coda_mode
        if mode not in ("none", "t3_cached", "t3_full", "full"):
            raise ValueError(f"Unsupported coda_mode={mode!r}")

        core = self.core
        cfg = self.cfg
        start = cfg.loop_layer_index_start
        end = cfg.loop_layer_index_end
        middle = end - cfg.n_layers_per_attn_res_block
        n_core = end - start
        n_coda = cfg.num_hidden_layers - end
        bsz, seqlen = tokens.shape
        device = tokens.device
        rq = self._rq.to(device=device, dtype=torch.float32)
        rq_scale = rq.shape[-1] ** -0.5

        need_full_blocks = mode in ("t3_full", "full")
        # Include t=2 as predecessor strictly so t=2->3 transition features at row t=3 are exact
        # while extract_pass_features(..., "tier1_plus_coda_t3") still masks rows t=1,2 to zero.
        coda_passes = (
            list(range(1, depth + 1))
            if mode == "full"
            else (list(range(2, depth + 1)) if mode in ("t3_full", "t3_cached") and depth >= 3 else [])
        )

        writer_vecs = {2: [], 3: []}
        full_blocks = {}
        coda_bank = []
        coda_kwargs = []

        core_idx, core_scr, core_mrg = [], [], []
        coda_idx, coda_scr, coda_mrg = [], [], []
        rho_list, beta3_list = [], []

        def make_writer(bid: int):
            def hook(mod, args, out):
                t = len(writer_vecs[bid]) + 1
                writer_vecs[bid].append(out[:, -1].detach().float().cpu())
                if need_full_blocks and t in coda_passes:
                    full_blocks[(t, bid)] = out.detach()
            return hook

        def make_router(is_core: bool):
            def hook(mod, args, out):
                logits, _, indices = out
                ll = logits.reshape(bsz, seqlen, -1)[:, -1].float()
                il = indices.reshape(bsz, seqlen, -1)[:, -1]
                sc = mod.score_fn(ll)
                biased = sc + mod.e_score_correction_bias.float()
                top = biased.topk(min(mod.top_k + 1, biased.shape[-1]), dim=-1).values
                mrg = top[:, -2] - top[:, -1] if top.shape[-1] > mod.top_k else torch.zeros_like(top[:, 0])
                if is_core:
                    core_idx.append(il.to(torch.uint8).cpu())
                    core_scr.append(sc.to(torch.float16).cpu())
                    core_mrg.append(mrg.cpu())
                else:
                    coda_idx.append(il.to(torch.uint8).cpu())
                    coda_scr.append(sc.to(torch.float16).cpu())
                    coda_mrg.append(mrg.cpu())
            return hook

        def gate_hook(mod, args, out):
            x, m = args[0][:, -1].float(), args[1][:, -1].float()
            gin = torch.cat([mod.norm(x), mod.norm(m)], dim=-1)
            gh = mod.down_proj(gin.to(mod.down_proj.weight.dtype)).float()
            keep = 1.0 - torch.tanh(mod.forget_gate_proj(gh))
            gain = torch.tanh(mod.message_gate_proj(gh))
            rho = (gain * m).norm(dim=-1) / ((keep * x).norm(dim=-1) + 1e-8)
            rho_list.append(rho.cpu())

        def msg_in_hook(mod, args):
            old, last, lidx = args
            vals = torch.cat([old[:, -1], last[:, -1, None]], dim=1)
            normed = mod.norm(vals.float())
            q = mod.query[lidx].float()
            sc = torch.einsum("bsh,qh->bqs", normed, q) * (vals.shape[-1] ** -0.5)
            beta3_list.append(sc.softmax(dim=-1)[:, :, 1].cpu())

        def coda_pre_hook(mod, args, kwargs):
            if not coda_bank:
                coda_bank.append(args[1].detach())
            coda_kwargs.append({k: v for k, v in kwargs.items() if k != "cache"})

        with budget(self.model, depth), ExitStack() as hooks:
            hooks.callback(core.layers[middle - 1].register_forward_hook(make_writer(2)).remove)
            hooks.callback(core.layers[end - 1].register_forward_hook(make_writer(3)).remove)
            hooks.callback(core.message_input.register_forward_pre_hook(msg_in_hook).remove)
            for idx in range(start, end):
                layer = core.layers[idx]
                hooks.callback(layer.mlp.gate.register_forward_hook(make_router(True)).remove)
                for site in ("q", "k", "v", "mlp"):
                    gate = getattr(layer, f"{site}_message_gate", None)
                    if gate is not None:
                        hooks.callback(gate.register_forward_hook(gate_hook).remove)
            for idx in range(end, cfg.num_hidden_layers):
                layer = core.layers[idx]
                hooks.callback(layer.mlp.gate.register_forward_hook(make_router(False)).remove)
                if need_full_blocks:
                    hooks.callback(layer.register_forward_pre_hook(coda_pre_hook, with_kwargs=True).remove)

            out = self.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
            final_logits = out.logits[:, -1].float().cpu()

        # Stack writers & 104 reader projections
        w2 = torch.stack(writer_vecs[2], dim=1)
        w3 = torch.stack(writer_vecs[3], dim=1)
        writers = torch.stack([w2, w3], dim=2)  # [B, D, 2, H]
        brms = writers.square().mean(dim=-1).sqrt()
        wf = writers.to(device)
        wn = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-6)
        rproj = (torch.einsum("bdch,qh->bdcq", wn, rq) * rq_scale).cpu().half()

        ci = torch.stack(core_idx, dim=1).reshape(bsz, depth, n_core, cfg.num_experts_per_tok)
        cs = torch.stack(core_scr, dim=1).reshape(bsz, depth, n_core, cfg.num_local_experts)
        cm = torch.stack(core_mrg, dim=1).reshape(bsz, depth, n_core)
        ki = torch.stack(coda_idx, dim=1).reshape(bsz, n_coda, cfg.num_experts_per_tok)
        ks = torch.stack(coda_scr, dim=1).reshape(bsz, n_coda, cfg.num_local_experts)
        km = torch.stack(coda_mrg, dim=1).reshape(bsz, n_coda)

        if depth > 1:
            rho = torch.stack(rho_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
            beta3 = torch.stack(beta3_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
            pj = bitmask_jaccard_churn(ci[:, 1:], ci[:, :-1])
            pl1 = continuous_router_l1(cs[:, 1:], cs[:, :-1])
            bcos = F.cosine_similarity(writers[:, 1:], writers[:, :-1], dim=-1)
            bvel = (writers[:, 1:] - writers[:, :-1]).norm(dim=-1) / (writers[:, :-1].norm(dim=-1) + 1e-8)
        else:
            rho = torch.empty(bsz, 0, n_core, 4)
            beta3 = torch.empty(bsz, 0, n_core, 4)
            pj = torch.empty(bsz, 0, n_core)
            pl1 = torch.empty(bsz, 0, n_core)
            bcos = torch.empty(bsz, 0, 2)
            bvel = torch.empty(bsz, 0, 2)

        # Optional Coda early-exit curves (either full-sequence or fast pass-D-cached single-token for t >= 3)
        coda_logits_map = {}
        if mode in ("full", "t3_full") and coda_passes:
            with budget(self.model, depth):
                for t in coda_passes:
                    if t == depth:
                        coda_logits_map[t] = final_logits
                    else:
                        coda_logits_map[t] = _coda_forward_from_states(
                            self.model, full_blocks[(t, 2)], full_blocks[(t, 3)], coda_bank[0], coda_kwargs, cache=None
                        )
            del full_blocks, coda_bank, coda_kwargs
        elif mode == "t3_cached" and coda_passes and seqlen >= 2:
            with budget(self.model, depth):
                pref_cache = self.model(input_ids=tokens[:, :-1], use_cache=True, logits_to_keep=1).cache
                step_blocks, step_bank, step_kwargs = {}, [], []
                seen = {2: 0, 3: 0}

                def mk_sw(bid):
                    def hook(mod, args, out):
                        seen[bid] += 1
                        if seen[bid] in coda_passes:
                            step_blocks[(seen[bid], bid)] = out.detach()
                    return hook

                def s_pre(mod, args, kwargs):
                    if not step_bank:
                        step_bank.append(args[1].detach())
                    step_kwargs.append({k: v for k, v in kwargs.items() if k != "cache"})

                with ExitStack() as hooks:
                    hooks.callback(core.layers[middle - 1].register_forward_hook(mk_sw(2)).remove)
                    hooks.callback(core.layers[end - 1].register_forward_hook(mk_sw(3)).remove)
                    for idx in range(end, cfg.num_hidden_layers):
                        hooks.callback(core.layers[idx].register_forward_pre_hook(s_pre, with_kwargs=True).remove)
                    step_final = self.model(
                        input_ids=tokens[:, -1:], cache=branch_cache(pref_cache), use_cache=True, logits_to_keep=1
                    ).logits[:, -1].float().cpu()

                for t in coda_passes:
                    if t == depth:
                        coda_logits_map[t] = step_final
                    else:
                        coda_logits_map[t] = _coda_forward_from_states(
                            self.model,
                            step_blocks[(t, 2)],
                            step_blocks[(t, 3)],
                            step_bank[0],
                            step_kwargs,
                            cache=branch_cache(pref_cache),
                        )
                del pref_cache, step_blocks, step_bank, step_kwargs

        # Build aligned [B, D, V] Coda tensors (zero-filled for uncaptured t < 3 in t3_* modes)
        coda_metrics = None
        coda_cand_logits = None
        if coda_logits_map:
            # Fill t < min_pass with final_logits placeholder, then explicitly mask t < 3 in feature extraction!
            ordered = [coda_logits_map.get(t, coda_logits_map[min(coda_logits_map)]) for t in range(1, depth + 1)]
            stacked = torch.stack(ordered, dim=1)  # [B, D, V]
            coda_metrics = summarize_coda_curve(stacked, candidate_ids=candidate_ids)
            if candidate_ids is not None:
                coda_cand_logits = stacked[:, :, candidate_ids]

        records = []
        for b in range(bsz):
            rec = dict(
                depth=depth,
                coda_mode=mode,
                coda_valid_mask=tuple(t in coda_logits_map for t in range(1, depth + 1)),
                final_top1=int(final_logits[b].argmax().item()),
                core_router_idx=ci[b] if self.config.store_bitmasks else None,
                core_router_scores=cs[b],
                core_router_margin=cm[b],
                coda_router_idx=ki[b] if self.config.store_bitmasks else None,
                coda_router_scores=ks[b],
                coda_router_margin=km[b],
                rho_loop=rho[b],
                beta3=beta3[b],
                pass_jaccard=pj[b],
                pass_router_l1=pl1[b],
                block_rms=brms[b],
                reader_proj=rproj[b],
                block_cos_prev=bcos[b],
                block_delta_rel=bvel[b],
            )
            if candidate_ids is not None:
                rec["candidate_ids"] = list(candidate_ids)
                rec["final_cand_logits"] = final_logits[b, candidate_ids]
                rec["final_cand_probs"] = final_logits[b, candidate_ids].softmax(dim=-1)
            if coda_metrics is not None:
                rec.update(
                    coda_vocab_top1=coda_metrics["vocab_top1"][b],
                    coda_vocab_js=coda_metrics["vocab_js"][b],
                    coda_vocab_tv=coda_metrics["vocab_tv"][b],
                    coda_vocab_flip_pass=int(coda_metrics["vocab_flip_pass"][b].item()),
                    coda_vocab_tv_to_final=coda_metrics["vocab_tv_to_final"][b],
                )
                if coda_cand_logits is not None:
                    cl = coda_cand_logits[b]
                    rec["coda_cand_logits"] = cl
                    rec["coda_cand_probs"] = cl.softmax(dim=-1)
                    rec["coda_cand_flip_pass"] = int(coda_metrics["cand_flip_pass"][b].item())
            records.append(rec)
        return records


def extract_pass_features(
    rec: dict,
    channel: str = "tier1_plus_coda_t3",
    pos_mode: str = "prefix_exit",
) -> np.ndarray:
    """Convert one telemetry record into a depth-agnostic per-pass matrix [D, F].

    Channels:
      - "tier1_continuous":   290 continuous Tier-1 dims + pos (zero Coda, zero binary bitmasks)
      - "tier1_plus_coda_t3": 290 continuous Tier-1 + 7 label-free Coda dims strictly for t >= 3 + pos
      - "tier1_plus_coda_full": 290 continuous Tier-1 + 7 label-free Coda dims for all t + pos
      - "bitmasks_only":      140 binary bitmask + Jaccard dims + pos (diagnostic baseline)
      - "static_last_pass":   single final-pass vector [1, 290 + pos] (static decoder baseline)
    """
    d = int(rec["depth"])
    rp = rec["reader_proj"].float().reshape(d, -1).numpy()  # [D, 208]
    brms = rec["block_rms"].float().numpy()  # [D, 2]

    if rec.get("status") == "INCOMPLETE" and channel.startswith("tier1_plus_coda"):
        raise ValueError("INCOMPLETE_PASS_TRACE")
    if rec.get("router_entropy") is not None:
        c_ent = rec["router_entropy"].float().numpy()
        c_max = rec["router_max"].float().numpy()
    else:
        c_scr = rec["core_router_scores"].float().numpy()  # [D, 12, 128]
        c_p = c_scr / np.clip(c_scr.sum(axis=-1, keepdims=True), 1e-8, None)
        c_ent = -(np.clip(c_p, 1e-8, None) * np.log(np.clip(c_p, 1e-8, None))).sum(axis=-1)  # [D, 12]
        c_max = c_p.max(axis=-1)  # [D, 12]
    c_mrg = rec["core_router_margin"].float().numpy()  # [D, 12]

    if d > 1:
        rho_l = np.vstack([np.zeros((1, 12), np.float32), rec["rho_loop"].float().mean(dim=-1).numpy()])
        rho_s = np.vstack([np.zeros((1, 4), np.float32), rec["rho_loop"].float().mean(dim=1).numpy()])
        beta_l = np.vstack([np.zeros((1, 12), np.float32), rec["beta3"].float().mean(dim=-1).numpy()])
        jacc_l = np.vstack([np.zeros((1, 12), np.float32), rec["pass_jaccard"].float().numpy()])
        rl1_l = np.vstack([np.zeros((1, 12), np.float32), rec["pass_router_l1"].float().numpy()])
        bcos = np.vstack([np.ones((1, 2), np.float32), rec["block_cos_prev"].float().numpy()])
        bvel = np.vstack([np.zeros((1, 2), np.float32), rec["block_delta_rel"].float().numpy()])
    else:
        rho_l = np.zeros((1, 12), np.float32)
        rho_s = np.zeros((1, 4), np.float32)
        beta_l = np.zeros((1, 12), np.float32)
        jacc_l = np.zeros((1, 12), np.float32)
        rl1_l = np.zeros((1, 12), np.float32)
        bcos = np.ones((1, 2), np.float32)
        bvel = np.zeros((1, 2), np.float32)

    tier1_cont = np.concatenate([rp, brms, c_ent, c_max, c_mrg, rho_l, rho_s, beta_l, rl1_l, bcos, bvel], axis=-1)

    if "coda_vocab_js" in rec:
        vjs = np.concatenate([[0.0], rec["coda_vocab_js"].float().numpy()])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        vtv = np.concatenate([[0.0], rec["coda_vocab_tv"].float().numpy()])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        vtv_fin = rec["coda_vocab_tv_to_final"].float().numpy()[:, None] / 100.0
        vt1 = rec["coda_vocab_top1"].long().numpy()
        t1_chg = np.concatenate([[0.0], (vt1[1:] != vt1[:-1]).astype(np.float32)])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        if "coda_cand_probs" in rec:
            cp = np.sort(rec["coda_cand_probs"].float().numpy(), axis=-1)[:, ::-1]
            c_top1 = cp[:, :1]
            c_gap = (cp[:, :1] - cp[:, 1:2]) if cp.shape[1] >= 2 else np.zeros((d, 1), np.float32)
            c_ent_c = -(np.clip(cp, 1e-8, None) * np.log(np.clip(cp, 1e-8, None))).sum(axis=-1, keepdims=True)
        else:
            c_top1 = np.zeros((d, 1), np.float32)
            c_gap = np.zeros((d, 1), np.float32)
            c_ent_c = np.zeros((d, 1), np.float32)
        coda_full = np.concatenate([vjs, vtv / 100.0, vtv_fin, t1_chg, c_top1, c_gap, c_ent_c], axis=-1)
        coda_t3 = coda_full.copy()
        coda_t3[: min(2, d)] = 0.0
    else:
        coda_full = np.zeros((d, 7), np.float32)
        coda_t3 = np.zeros((d, 7), np.float32)

    ts = np.arange(1, d + 1, dtype=np.float32)
    t_abs = (ts / 7.0)[:, None]
    d_rem = ((d - ts) / 7.0)[:, None]
    tau = (ts / float(d))[:, None]
    is_entry = (ts == 1).astype(np.float32)[:, None]
    is_exit = (ts == d).astype(np.float32)[:, None]
    if pos_mode == "prefix_exit":
        pos = np.concatenate([t_abs, d_rem, is_entry, is_exit], axis=-1)
    elif pos_mode == "dual":
        pos = np.concatenate([t_abs, d_rem, tau, is_entry, is_exit], axis=-1)
    elif pos_mode == "phase":
        pos = np.concatenate([tau, is_entry, is_exit], axis=-1)
    else:
        raise ValueError(f"Unknown pos_mode={pos_mode!r}")

    if channel == "tier1_continuous":
        return np.concatenate([tier1_cont, pos], axis=-1).astype(np.float32)
    if channel == "tier1_plus_coda_t3":
        return np.concatenate([tier1_cont, coda_t3, pos], axis=-1).astype(np.float32)
    if channel == "tier1_plus_coda_full":
        return np.concatenate([tier1_cont, coda_full, pos], axis=-1).astype(np.float32)
    if channel == "static_last_pass":
        return np.concatenate([tier1_cont[-1:], pos[-1:]], axis=-1).astype(np.float32)
    if channel == "bitmasks_only":
        c_idx = rec["core_router_idx"].long().numpy()
        bm = np.zeros((d, 128), dtype=np.float32)
        for t in range(d):
            for l in range(12):
                bm[t, c_idx[t, l]] += 1.0 / 12.0
        return np.concatenate([bm, jacc_l, pos], axis=-1).astype(np.float32)
    raise ValueError(f"Unknown channel={channel!r}")
