"""Tier-3 complete-interface K/V + carried-buffer calibration and CoT-Reliance Index."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import reader_inventory
from phase0.analysis.inkling_telemetry import (
    _coda_forward_from_states,
    bitmask_jaccard_churn,
    branch_cache,
    continuous_router_l1,
    summarize_coda_curve,
    tv_points,
)


def signed_cot_reliance(base_probs: torch.Tensor, donor_probs: torch.Tensor, edited_probs: torch.Tensor) -> dict:
    """Compute signed CoT-Reliance projection rho_CoT and orthogonal residual R_perp (in TV points)."""
    delta = (donor_probs - base_probs).float()
    obs = (edited_probs - base_probs).float()
    denom = delta.square().sum(dim=-1)
    proj = (delta * obs).sum(dim=-1) / denom.clamp_min(1e-12)
    residual_tv = tv_points(edited_probs, donor_probs)
    direct_tv = tv_points(donor_probs, base_probs)
    # Orthogonal off-manifold residual after subtracting projection along (donor - base)
    recon = base_probs.float() + proj.unsqueeze(-1) * delta
    r_perp_tv = 50.0 * (edited_probs.float() - recon).abs().sum(dim=-1)
    return dict(
        rho_cot=proj.cpu().tolist(),
        residual_tv=residual_tv.cpu().tolist(),
        direct_tv=direct_tv.cpu().tolist(),
        r_perp_tv=r_perp_tv.cpu().tolist(),
    )


@torch.no_grad()
def execute_packet_with_telemetry(
    model,
    packet,
    execute_fn,
    *,
    depth: int = 3,
    candidate_ids: list[int] | None = None,
    capture_coda_t3: bool = True,
    reader_queries: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    """Run a Tier-3 counterfactual replay packet while capturing Tier-1 + t>=3 Coda telemetry.

    Supports both pure Core Tier-1 telemetry AND pass-t>=3 full-step Coda curves so Refinement #1
    observes Coda-only recovery->echo flips cleanly.
    """
    core = model.model.language_model
    cfg = core.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    middle = end - cfg.n_layers_per_attn_res_block
    n_core = end - start
    bsz = packet.tokens.shape[0]
    step_len = packet.tokens.shape[1] - packet.prefix
    if reader_queries is None:
        _, reader_queries = reader_inventory(core)
    rq_d = reader_queries.to(device=packet.tokens.device, dtype=torch.float32)
    rq_scale = rq_d.shape[-1] ** -0.5

    writer_vecs = {2: [], 3: []}
    step_blocks = {}
    coda_bank = []
    coda_kwargs = []
    c_idx, c_scr, c_mrg = [], [], []
    rho_l, beta_l = [], []

    def make_writer(bid):
        def hook(mod, args, out):
            t = len(writer_vecs[bid]) + 1
            writer_vecs[bid].append(out[:, -1].detach().float().cpu())
            if capture_coda_t3 and t >= 2:
                step_blocks[(t, bid)] = out.detach()
        return hook

    def router_hook(mod, args, out):
        logits, _, indices = out
        ll = logits.reshape(bsz, step_len, -1)[:, -1].float()
        il = indices.reshape(bsz, step_len, -1)[:, -1]
        sc = mod.score_fn(ll)
        biased = sc + mod.e_score_correction_bias.float()
        top = biased.topk(min(mod.top_k + 1, biased.shape[-1]), dim=-1).values
        mrg = top[:, -2] - top[:, -1]
        c_idx.append(il.to(torch.uint8).cpu())
        c_scr.append(sc.to(torch.float16).cpu())
        c_mrg.append(mrg.cpu())

    def gate_hook(mod, args, out):
        x, m = args[0][:, -1].float(), args[1][:, -1].float()
        gin = torch.cat([mod.norm(x), mod.norm(m)], dim=-1)
        gh = mod.down_proj(gin.to(mod.down_proj.weight.dtype)).float()
        keep = 1.0 - torch.tanh(mod.forget_gate_proj(gh))
        gain = torch.tanh(mod.message_gate_proj(gh))
        rho = (gain * m).norm(dim=-1) / ((keep * x).norm(dim=-1) + 1e-8)
        rho_l.append(rho.cpu())

    def msg_in_hook(mod, args):
        old, last, lidx = args
        vals = torch.cat([old[:, -1], last[:, -1, None]], dim=1)
        normed = mod.norm(vals.float())
        q = mod.query[lidx].float()
        sc = torch.einsum("bsh,qh->bqs", normed, q) * (vals.shape[-1] ** -0.5)
        beta_l.append(sc.softmax(dim=-1)[:, :, 1].cpu())

    def coda_pre_hook(mod, args, kwargs):
        if not coda_bank:
            coda_bank.append(args[1].detach())
        coda_kwargs.append({k: v for k, v in kwargs.items() if k != "cache"})

    with ExitStack() as hooks:
        hooks.callback(core.layers[middle - 1].register_forward_hook(make_writer(2)).remove)
        hooks.callback(core.layers[end - 1].register_forward_hook(make_writer(3)).remove)
        hooks.callback(core.message_input.register_forward_pre_hook(msg_in_hook).remove)
        for idx in range(start, end):
            layer = core.layers[idx]
            hooks.callback(layer.mlp.gate.register_forward_hook(router_hook).remove)
            for site in ("q", "k", "v", "mlp"):
                gate = getattr(layer, f"{site}_message_gate", None)
                if gate is not None:
                    hooks.callback(gate.register_forward_hook(gate_hook).remove)
        if capture_coda_t3:
            for idx in range(end, cfg.num_hidden_layers):
                hooks.callback(core.layers[idx].register_forward_pre_hook(coda_pre_hook, with_kwargs=True).remove)
        logits = execute_fn(model, packet)

    w2 = torch.stack(writer_vecs[2], dim=1)
    w3 = torch.stack(writer_vecs[3], dim=1)
    writers = torch.stack([w2, w3], dim=2)
    brms = writers.square().mean(dim=-1).sqrt()
    wf = writers.to(packet.tokens.device)
    wn = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-6)
    rproj = (torch.einsum("bdch,qh->bdcq", wn, rq_d) * rq_scale).cpu().half()
    bcos = F.cosine_similarity(writers[:, 1:], writers[:, :-1], dim=-1)
    bvel = (writers[:, 1:] - writers[:, :-1]).norm(dim=-1) / (writers[:, :-1].norm(dim=-1) + 1e-8)

    ci = torch.stack(c_idx, dim=1).reshape(bsz, depth, n_core, cfg.num_experts_per_tok)
    cs = torch.stack(c_scr, dim=1).reshape(bsz, depth, n_core, cfg.num_local_experts)
    cm = torch.stack(c_mrg, dim=1).reshape(bsz, depth, n_core)
    rl = torch.stack(rho_l, dim=1).reshape(bsz, depth - 1, n_core, 4)
    b3 = torch.stack(beta_l, dim=1).reshape(bsz, depth - 1, n_core, 4)
    pj = bitmask_jaccard_churn(ci[:, 1:], ci[:, :-1])
    pl1 = continuous_router_l1(cs[:, 1:], cs[:, :-1])

    # Build Coda metrics strictly for t >= 3 (capturing t=2 as predecessor for exact t=2->3 deltas)
    coda_metrics = None
    coda_cand_logits = None
    if capture_coda_t3 and depth >= 3:
        coda_by_t = {depth: logits.float().cpu()}
        with budget(model, depth):
            for t in range(2, depth):
                coda_by_t[t] = _coda_forward_from_states(
                    model,
                    step_blocks[(t, 2)],
                    step_blocks[(t, 3)],
                    coda_bank[0],
                    coda_kwargs,
                    cache=branch_cache(packet.cache),
                )
        ordered = [coda_by_t.get(t, coda_by_t[2]) for t in range(1, depth + 1)]
        stacked = torch.stack(ordered, dim=1)  # [B, D, V]
        coda_metrics = summarize_coda_curve(stacked, candidate_ids=candidate_ids)
        if candidate_ids is not None:
            coda_cand_logits = stacked[:, :, candidate_ids]

    recs = []
    for b in range(bsz):
        rec = dict(
            depth=depth,
            core_router_idx=ci[b],
            core_router_scores=cs[b],
            core_router_margin=cm[b],
            rho_loop=rl[b],
            beta3=b3[b],
            pass_jaccard=pj[b],
            pass_router_l1=pl1[b],
            block_rms=brms[b],
            reader_proj=rproj[b],
            block_cos_prev=bcos[b],
            block_delta_rel=bvel[b],
        )
        if coda_metrics is not None:
            rec.update(
                coda_vocab_top1=coda_metrics["vocab_top1"][b],
                coda_vocab_js=coda_metrics["vocab_js"][b],
                coda_vocab_tv=coda_metrics["vocab_tv"][b],
                coda_vocab_flip_pass=int(coda_metrics["vocab_flip_pass"][b].item()),
                coda_vocab_tv_to_final=coda_metrics["vocab_tv_to_final"][b],
            )
            if coda_cand_logits is not None:
                rec["coda_cand_logits"] = coda_cand_logits[b]
                rec["coda_cand_probs"] = coda_cand_logits[b].softmax(dim=-1)
                rec["coda_cand_flip_pass"] = int(coda_metrics["cand_flip_pass"][b].item())
        recs.append(rec)
    return logits, recs
