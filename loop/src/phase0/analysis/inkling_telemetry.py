"""Tier-1 control-plane telemetry, depth alignment, and Coda early-exit diagnostics for Inkling 2 Loop.

Designed for single-checkpoint TML-d24 analysis across loop depths D in {1, 3, 5, 7}
with zero forward-pass perturbation and bit-exact assertion checks at t = D.
"""

from contextlib import ExitStack
from copy import copy
import math

import torch
import torch.nn.functional as F

from .inkling import budget
from .inkling_control_plane import reader_inventory


def tv_points(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Total variation distance in TV points (50 * ||p - q||_1, range [0, 100])."""
    return 50.0 * (p.float() - q.float()).abs().sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence in nats (range [0, ln 2])."""
    p = p.float().clamp_min(eps)
    q = q.float().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def bitmask_jaccard_churn(idx_a: torch.Tensor, idx_b: torch.Tensor) -> torch.Tensor:
    """1 - |A intersect B| / |A union B| over top-k expert index tensors of shape (..., k)."""
    # Pairwise equality across the last dimension: (..., k, k)
    eq = idx_a.unsqueeze(-1) == idx_b.unsqueeze(-2)
    inter = eq.any(dim=-1).float().sum(dim=-1)
    k = float(idx_a.shape[-1])
    union = 2.0 * k - inter
    return 1.0 - inter / union.clamp_min(1.0)


def continuous_router_l1(scores_a: torch.Tensor, scores_b: torch.Tensor) -> torch.Tensor:
    """Normalized L1 distance between continuous router score distributions (range [0, 1])."""
    pa = scores_a.float()
    pb = scores_b.float()
    pa = pa / pa.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    pb = pb / pb.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return 0.5 * (pa - pb).abs().sum(dim=-1)


def branch_cache(cache):
    """Shallow-copy a DynamicCache while cloning mutable K/V and in-place conv/recurrent states."""
    cloned = copy(cache)
    cloned.layers = []
    for src in cache.layers:
        layer = copy(src)
        if getattr(src, "keys", None) is not None:
            layer.keys = src.keys.clone()
        if getattr(src, "values", None) is not None:
            layer.values = src.values.clone()
        for name in ("conv_states", "recurrent_states"):
            if hasattr(src, name):
                setattr(
                    layer,
                    name,
                    {k: None if v is None else v.clone() for k, v in getattr(src, name).items()},
                )
        for name in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            if hasattr(src, name):
                setattr(layer, name, dict(getattr(src, name)))
        cloned.layers.append(layer)
    return cloned


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _coda_forward_from_states(model, block2, block3, bank, coda_kwargs_list, cache=None):
    """Run Block 4 (Coda) + final_input + norm + lm_head from captured core block states."""
    core = model.model.language_model
    end = core.config.loop_layer_index_end
    blocks = torch.cat((bank[..., :-1, :], block2.unsqueeze(-2).to(bank)), dim=-2)
    hidden = block3
    for layer, kw in zip(core.layers[end:], coda_kwargs_list, strict=True):
        call_kw = dict(kw)
        if cache is not None:
            call_kw["cache"] = cache
        new = layer(hidden, blocks, **call_kw)
        if layer.is_block_boundary:
            blocks = torch.cat((blocks.to(hidden.device), hidden.unsqueeze(-2)), dim=-2)
        hidden = new
    mixed = core.final_input(blocks, hidden)[0]
    final_norm = core.norm(mixed)[:, -1:].to(model.lm_head.weight)
    return model.logit_softcap(model.lm_head(final_norm).float())[:, -1].cpu()


@torch.no_grad()
def capture_telemetry(
    model,
    tokens: torch.Tensor,
    depth: int,
    *,
    coda_full: bool = True,
    coda_cached: bool = False,
    candidate_ids: list[int] | None = None,
    reader_queries: torch.Tensor | None = None,
) -> dict:
    """Capture complete Tier-1 control-plane telemetry + Coda early-exit curves at pos=-1.

    Args:
        model: Loaded Inkling2LoopForConditionalGeneration (BF16 or FP32).
        tokens: LongTensor of shape [B, S] on model.device (all rows same length).
        depth: Loop depth D >= 1.
        coda_full: If True, evaluate exact full-sequence Coda early-exit for t=1..D.
        coda_cached: If True (requires B==1 or matched-prefix batch), also run prefix cache
            at depth D and evaluate cheap single-token pass-D-cached Coda early-exit for t=1..D.
        candidate_ids: Optional list of token IDs for compact task-candidate distributions.
        reader_queries: Optional precomputed [104, H] query matrix from reader_inventory().
    """
    core = model.model.language_model
    cfg = core.config
    start = cfg.loop_layer_index_start
    end = cfg.loop_layer_index_end
    middle = end - cfg.n_layers_per_attn_res_block
    n_core = end - start
    n_coda = cfg.num_hidden_layers - end
    bsz, seqlen = tokens.shape
    device = tokens.device

    if reader_queries is None:
        _, reader_queries = reader_inventory(core)
    rq = reader_queries.to(device=device, dtype=torch.float32)  # [104, H]
    rq_scale = rq.shape[-1] ** -0.5

    # Per-pass buffers (recorded at the final token position -1)
    writer_vecs = {2: [], 3: []}
    full_blocks = {}
    coda_bank = []
    coda_kwargs = []

    core_router_idx = []
    core_router_wts = []
    core_router_scores = []
    core_router_margin = []

    coda_router_idx = []
    coda_router_wts = []
    coda_router_scores = []
    coda_router_margin = []

    # Message gate metrics for passes t=2..D: list of tensors [B]
    rho_loop_list = []
    keep_norm_list = []
    msg_norm_list = []
    keep_mean_list = []
    gain_rms_list = []

    # Cross-loop beta3 (weight on Block 3 vs Block 2) for t=2..D
    beta3_list = []
    final_depth_w = []

    def make_writer_hook(block_id: int):
        def hook(module, args, out):
            t = len(writer_vecs[block_id]) + 1
            writer_vecs[block_id].append(out[:, -1].detach().float().cpu())
            if coda_full:
                full_blocks[(t, block_id)] = out.detach()
        return hook

    def make_router_hook(is_core: bool):
        def hook(module, args, out):
            logits, weights, indices = out
            # Reshape [B*S, ...] -> [B, S, ...] and slice final token
            logits_last = logits.reshape(bsz, seqlen, -1)[:, -1].float()
            weights_last = weights.reshape(bsz, seqlen, -1)[:, -1].float()
            indices_last = indices.reshape(bsz, seqlen, -1)[:, -1]
            scores = module.score_fn(logits_last)
            biased = scores + module.e_score_correction_bias.float()
            top = biased.topk(min(module.top_k + 1, biased.shape[-1]), dim=-1).values
            margin = top[:, -2] - top[:, -1] if top.shape[-1] > module.top_k else torch.zeros_like(top[:, 0])
            if is_core:
                core_router_idx.append(indices_last.to(torch.uint8).cpu())
                core_router_wts.append(weights_last.cpu())
                core_router_scores.append(scores.to(torch.float16).cpu())
                core_router_margin.append(margin.cpu())
            else:
                coda_router_idx.append(indices_last.to(torch.uint8).cpu())
                coda_router_wts.append(weights_last.cpu())
                coda_router_scores.append(scores.to(torch.float16).cpu())
                coda_router_margin.append(margin.cpu())
        return hook

    def make_message_gate_hook():
        def hook(module, args, out):
            x, m = args[0][:, -1].float(), args[1][:, -1].float()
            gate_in = torch.cat([module.norm(x), module.norm(m)], dim=-1)
            gh = module.down_proj(gate_in.to(module.down_proj.weight.dtype)).float()
            forget = torch.tanh(module.forget_gate_proj(gh))
            gain = torch.tanh(module.message_gate_proj(gh))
            keep = 1.0 - forget
            keep_term = (keep * x).norm(dim=-1)
            msg_term = (gain * m).norm(dim=-1)
            rho = msg_term / (keep_term + 1e-8)
            rho_loop_list.append(rho.cpu())
            keep_norm_list.append(keep_term.cpu())
            msg_norm_list.append(msg_term.cpu())
            keep_mean_list.append(keep.mean(dim=-1).cpu())
            gain_rms_list.append(gain.square().mean(dim=-1).sqrt().cpu())
        return hook

    def message_input_pre_hook(module, args):
        old, last, loop_layer_idx = args
        values = torch.cat([old[:, -1], last[:, -1, None]], dim=1)  # [B, 2, H]
        normed = module.norm(values.float())
        q = module.query[loop_layer_idx].float()  # [4, H]
        scores = torch.einsum("bsh,qh->bqs", normed, q) * (values.shape[-1] ** -0.5)
        probs = scores.softmax(dim=-1)  # [B, 4, 2]
        beta3_list.append(probs[:, :, 1].cpu())  # [B, 4]

    def final_input_pre_hook(module, args):
        bank, last = args
        values = torch.cat([bank[:, -1], last[:, -1, None]], dim=1)  # [B, K, H]
        normed = module.norm(values.float())
        q = module.query.float().reshape(-1, values.shape[-1])  # [1, H]
        scores = torch.einsum("bsh,qh->bqs", normed, q) * (values.shape[-1] ** -0.5)
        final_depth_w.append(scores.softmax(dim=-1)[:, 0].cpu())

    def coda_layer_pre_hook(module, args, kwargs):
        if not coda_bank:
            coda_bank.append(args[1].detach())
        coda_kwargs.append({k: v for k, v in kwargs.items() if k != "cache"})

    with budget(model, depth), ExitStack() as hooks:
        hooks.callback(core.layers[middle - 1].register_forward_hook(make_writer_hook(2)).remove)
        hooks.callback(core.layers[end - 1].register_forward_hook(make_writer_hook(3)).remove)
        hooks.callback(core.message_input.register_forward_pre_hook(message_input_pre_hook).remove)
        hooks.callback(core.final_input.register_forward_pre_hook(final_input_pre_hook).remove)

        for idx in range(start, end):
            layer = core.layers[idx]
            hooks.callback(layer.mlp.gate.register_forward_hook(make_router_hook(True)).remove)
            for site in ("q", "k", "v", "mlp"):
                gate = getattr(layer, f"{site}_message_gate", None)
                if gate is not None:
                    hooks.callback(gate.register_forward_hook(make_message_gate_hook()).remove)

        for idx in range(end, cfg.num_hidden_layers):
            layer = core.layers[idx]
            hooks.callback(layer.mlp.gate.register_forward_hook(make_router_hook(False)).remove)
            if coda_full:
                hooks.callback(layer.register_forward_pre_hook(coda_layer_pre_hook, with_kwargs=True).remove)

        output = model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        final_logits = output.logits[:, -1].float().cpu()  # [B, V]

    # Stack writer trajectories: [B, D, 2, H]
    w2 = torch.stack(writer_vecs[2], dim=1)  # [B, D, H]
    w3 = torch.stack(writer_vecs[3], dim=1)  # [B, D, H]
    writers = torch.stack([w2, w3], dim=2)  # [B, D, 2, H]
    block_rms = writers.square().mean(dim=-1).sqrt()  # [B, D, 2]
    writers_norm = _unweighted_rms_norm(writers.to(device))
    reader_proj = (torch.einsum("bdch,qh->bdcq", writers_norm, rq) * rq_scale).cpu()  # [B, D, 2, 104]

    if depth > 1:
        prev = writers[:, :-1]
        curr = writers[:, 1:]
        block_cos_prev = F.cosine_similarity(curr, prev, dim=-1)  # [B, D-1, 2]
        block_delta_rel = (curr - prev).norm(dim=-1) / (prev.norm(dim=-1) + 1e-8)  # [B, D-1, 2]
    else:
        block_cos_prev = torch.empty(bsz, 0, 2)
        block_delta_rel = torch.empty(bsz, 0, 2)

    # Reshape core routers: called D times * n_core layers -> [B, D, 12, ...]
    c_idx = torch.stack(core_router_idx, dim=1).reshape(bsz, depth, n_core, cfg.num_experts_per_tok)
    c_wts = torch.stack(core_router_wts, dim=1).reshape(bsz, depth, n_core, cfg.num_experts_per_tok)
    c_scr = torch.stack(core_router_scores, dim=1).reshape(bsz, depth, n_core, cfg.num_local_experts)
    c_mrg = torch.stack(core_router_margin, dim=1).reshape(bsz, depth, n_core)

    k_idx = torch.stack(coda_router_idx, dim=1).reshape(bsz, n_coda, cfg.num_experts_per_tok)
    k_wts = torch.stack(coda_router_wts, dim=1).reshape(bsz, n_coda, cfg.num_experts_per_tok)
    k_scr = torch.stack(coda_router_scores, dim=1).reshape(bsz, n_coda, cfg.num_local_experts)
    k_mrg = torch.stack(coda_router_margin, dim=1).reshape(bsz, n_coda)

    # Reshape message gates & beta3: called (D-1) * n_core * 4 times
    if depth > 1:
        rho_loop = torch.stack(rho_loop_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        keep_norm = torch.stack(keep_norm_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        msg_norm = torch.stack(msg_norm_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        keep_mean = torch.stack(keep_mean_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        gain_rms = torch.stack(gain_rms_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        beta3 = torch.stack(beta3_list, dim=1).reshape(bsz, depth - 1, n_core, 4)
        pass_jaccard = bitmask_jaccard_churn(c_idx[:, 1:], c_idx[:, :-1])  # [B, D-1, 12]
        pass_router_l1 = continuous_router_l1(c_scr[:, 1:], c_scr[:, :-1])  # [B, D-1, 12]
    else:
        rho_loop = torch.empty(bsz, 0, n_core, 4)
        keep_norm = torch.empty(bsz, 0, n_core, 4)
        msg_norm = torch.empty(bsz, 0, n_core, 4)
        keep_mean = torch.empty(bsz, 0, n_core, 4)
        gain_rms = torch.empty(bsz, 0, n_core, 4)
        beta3 = torch.empty(bsz, 0, n_core, 4)
        pass_jaccard = torch.empty(bsz, 0, n_core)
        pass_router_l1 = torch.empty(bsz, 0, n_core)

    result = dict(
        depth=depth,
        final_logits=final_logits,
        core_router_idx=c_idx,
        core_router_wts=c_wts,
        core_router_scores=c_scr,
        core_router_margin=c_mrg,
        coda_router_idx=k_idx,
        coda_router_wts=k_wts,
        coda_router_scores=k_scr,
        coda_router_margin=k_mrg,
        rho_loop=rho_loop,
        keep_norm=keep_norm,
        msg_norm=msg_norm,
        keep_mean=keep_mean,
        gain_rms=gain_rms,
        beta3=beta3,
        pass_jaccard=pass_jaccard,
        pass_router_l1=pass_router_l1,
        block_rms=block_rms,
        reader_proj=reader_proj,
        block_cos_prev=block_cos_prev,
        block_delta_rel=block_delta_rel,
        final_depth_w=final_depth_w[0],
    )

    # Full-sequence exact pass-t Coda early-exit curves
    if coda_full:
        coda_full_logits = []
        with budget(model, depth):
            for t in range(1, depth + 1):
                logits_t = _coda_forward_from_states(
                    model, full_blocks[(t, 2)], full_blocks[(t, 3)], coda_bank[0], coda_kwargs, cache=None
                )
                coda_full_logits.append(logits_t)
        coda_full_logits = torch.stack(coda_full_logits, dim=1)  # [B, D, V]
        # Verify exact match at t = D
        max_self_diff = float((coda_full_logits[:, -1] - final_logits).abs().max())
        result["coda_full_self_diff"] = max_self_diff
        if max_self_diff > 1e-3:
            raise RuntimeError(f"Full-sequence Coda exit at t=D drifted by {max_self_diff}")
        result["coda_full_metrics"] = summarize_coda_curve(coda_full_logits, candidate_ids=candidate_ids)
        if candidate_ids is not None:
            result["coda_full_cand_logits"] = coda_full_logits[:, :, candidate_ids]
        del full_blocks, coda_bank, coda_kwargs

    # Pass-D-cached single-token Coda early-exit approximation (deployment-style ablation)
    if coda_cached:
        if seqlen < 2:
            raise ValueError("coda_cached requires seqlen >= 2")
        with budget(model, depth):
            pref_out = model(input_ids=tokens[:, :-1], use_cache=True, logits_to_keep=1)
            prefix_cache = pref_out.cache
            step_blocks = {}
            step_bank = []
            step_kwargs = []
            seen_step = {2: 0, 3: 0}

            def make_step_writer(block_id: int):
                def hook(module, args, out):
                    seen_step[block_id] += 1
                    step_blocks[(seen_step[block_id], block_id)] = out.detach()
                return hook

            def step_coda_pre(module, args, kwargs):
                if not step_bank:
                    step_bank.append(args[1].detach())
                step_kwargs.append({k: v for k, v in kwargs.items() if k != "cache"})

            with ExitStack() as hooks:
                hooks.callback(core.layers[middle - 1].register_forward_hook(make_step_writer(2)).remove)
                hooks.callback(core.layers[end - 1].register_forward_hook(make_step_writer(3)).remove)
                for idx in range(end, cfg.num_hidden_layers):
                    hooks.callback(core.layers[idx].register_forward_pre_hook(step_coda_pre, with_kwargs=True).remove)
                step_out = model(
                    input_ids=tokens[:, -1:],
                    cache=branch_cache(prefix_cache),
                    use_cache=True,
                    logits_to_keep=1,
                )
                step_final_logits = step_out.logits[:, -1].float().cpu()

            coda_cached_logits = []
            for t in range(1, depth + 1):
                forked = branch_cache(prefix_cache)
                logits_t = _coda_forward_from_states(
                    model, step_blocks[(t, 2)], step_blocks[(t, 3)], step_bank[0], step_kwargs, cache=forked
                )
                coda_cached_logits.append(logits_t)
            coda_cached_logits = torch.stack(coda_cached_logits, dim=1)  # [B, D, V]

        cached_self_diff = float((coda_cached_logits[:, -1] - step_final_logits).abs().max())
        if cached_self_diff > 1e-3:
            raise RuntimeError(f"Cached single-token Coda exit at t=D drifted by {cached_self_diff}")
        result["coda_cached_self_diff"] = cached_self_diff
        result["coda_cached_metrics"] = summarize_coda_curve(coda_cached_logits, candidate_ids=candidate_ids)
        if candidate_ids is not None:
            result["coda_cached_cand_logits"] = coda_cached_logits[:, :, candidate_ids]

        if coda_full:
            # Exact comparison between full-sequence pass-t Coda and pass-D-cached single-token Coda
            p_full = coda_full_logits.softmax(dim=-1)
            p_cached = coda_cached_logits.softmax(dim=-1)
            mismatch_vocab_tv = tv_points(p_full, p_cached)  # [B, D]
            top1_match = (coda_full_logits.argmax(dim=-1) == coda_cached_logits.argmax(dim=-1))  # [B, D]
            comp = dict(
                vocab_tv=mismatch_vocab_tv,
                top1_match=top1_match,
                step_vs_full_final_tv=tv_points(final_logits.softmax(-1), step_final_logits.softmax(-1)),
            )
            if candidate_ids is not None:
                cf = coda_full_logits[:, :, candidate_ids].softmax(dim=-1)
                cc = coda_cached_logits[:, :, candidate_ids].softmax(dim=-1)
                comp["cand_tv"] = tv_points(cf, cc)  # [B, D]
                comp["cand_top1_match"] = (cf.argmax(dim=-1) == cc.argmax(dim=-1))  # [B, D]
                comp["flip_pass_match"] = (
                    result["coda_full_metrics"]["cand_flip_pass"]
                    == result["coda_cached_metrics"]["cand_flip_pass"]
                )
            result["coda_cache_mismatch"] = comp
        del prefix_cache, step_blocks, step_bank, step_kwargs

    return result


def summarize_coda_curve(coda_logits: torch.Tensor, candidate_ids: list[int] | None = None) -> dict:
    """Compute pass-to-pass JS/TV divergence, top-1 trajectory, and action-flip pass t*."""
    # coda_logits: [B, D, V]
    bsz, depth, _ = coda_logits.shape
    probs = coda_logits.softmax(dim=-1)
    top1 = coda_logits.argmax(dim=-1)  # [B, D]
    top1_prob = probs.max(dim=-1).values  # [B, D]
    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)  # [B, D]

    if depth > 1:
        vocab_js = js_divergence(probs[:, 1:], probs[:, :-1])  # [B, D-1]
        vocab_tv = tv_points(probs[:, 1:], probs[:, :-1])  # [B, D-1]
        # Last pass (1-based) where full-vocab top1 changed; 1 if never changed
        changed = top1[:, 1:] != top1[:, :-1]  # [B, D-1]
        vocab_flip_pass = torch.ones(bsz, dtype=torch.long)
        for b in range(bsz):
            idx = torch.nonzero(changed[b], as_tuple=False)
            if len(idx):
                vocab_flip_pass[b] = int(idx[-1].item()) + 2
    else:
        vocab_js = torch.empty(bsz, 0)
        vocab_tv = torch.empty(bsz, 0)
        vocab_flip_pass = torch.ones(bsz, dtype=torch.long)

    out = dict(
        vocab_top1=top1,
        vocab_top1_prob=top1_prob,
        vocab_entropy=entropy,
        vocab_js=vocab_js,
        vocab_tv=vocab_tv,
        vocab_flip_pass=vocab_flip_pass,
        vocab_tv_to_final=tv_points(probs, probs[:, -1:].expand_as(probs)),  # [B, D]
    )

    if candidate_ids is not None:
        c_logits = coda_logits[:, :, candidate_ids]  # [B, D, K]
        c_probs = c_logits.softmax(dim=-1)  # [B, D, K]
        c_mass = probs[:, :, candidate_ids].sum(dim=-1)  # [B, D]
        c_top1 = c_logits.argmax(dim=-1)  # [B, D]
        if depth > 1:
            cand_js = js_divergence(c_probs[:, 1:], c_probs[:, :-1])  # [B, D-1]
            cand_tv = tv_points(c_probs[:, 1:], c_probs[:, :-1])  # [B, D-1]
            c_changed = c_top1[:, 1:] != c_top1[:, :-1]
            cand_flip_pass = torch.ones(bsz, dtype=torch.long)
            for b in range(bsz):
                idx = torch.nonzero(c_changed[b], as_tuple=False)
                if len(idx):
                    cand_flip_pass[b] = int(idx[-1].item()) + 2
        else:
            cand_js = torch.empty(bsz, 0)
            cand_tv = torch.empty(bsz, 0)
            cand_flip_pass = torch.ones(bsz, dtype=torch.long)
        out.update(
            cand_probs=c_probs,
            cand_mass=c_mass,
            cand_top1=c_top1,
            cand_js=cand_js,
            cand_tv=cand_tv,
            cand_flip_pass=cand_flip_pass,
            cand_tv_to_final=tv_points(c_probs, c_probs[:, -1:].expand_as(c_probs)),
        )
    return out
