"""Self-contained Inkling 2 Loop (TML-d24) operational primitives for standalone `loop_interp`."""

from contextlib import contextmanager
from copy import copy

import torch

MODEL = "thinkingmachines/TML-d24-varloop-research"


@contextmanager
def budget(model, depth: int):
    """Temporarily set the recurrent loop pass budget on an Inkling 2 Loop model."""
    cfg = model.model.language_model.config
    old = cfg.loop_num_passes
    cfg.loop_num_passes = depth
    try:
        yield
    finally:
        cfg.loop_num_passes = old


def reader_inventory(core) -> tuple[list[str], torch.Tensor]:
    """Enumerate all depth and cross-loop attention reader query rows with stable names."""
    names, rows = [], []
    for name, module in core.named_modules():
        if name != "message_input" and not name.endswith(("attention_input", "mlp_input", "final_input")):
            continue
        table = module.query.detach().float()
        for i, row in enumerate(table.reshape(-1, table.shape[-1])):
            names.append(f"{name}:{i}")
            rows.append(row)
    return names, torch.stack(rows)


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
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=-1) + (q * (q.log() - m.log())).sum(dim=-1))


def bitmask_jaccard_churn(idx_a: torch.Tensor, idx_b: torch.Tensor) -> torch.Tensor:
    """1 - |A intersect B| / |A union B| over top-k expert index tensors of shape (..., k)."""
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


def summarize_coda_curve(coda_logits: torch.Tensor, candidate_ids: list[int] | None = None) -> dict:
    """Compute pass-to-pass JS/TV divergence, top-1 trajectory, and action-flip pass t*."""
    bsz, depth, _ = coda_logits.shape
    probs = coda_logits.softmax(dim=-1)
    top1 = coda_logits.argmax(dim=-1)
    top1_prob = probs.max(dim=-1).values
    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)

    if depth > 1:
        vocab_js = js_divergence(probs[:, 1:], probs[:, :-1])
        vocab_tv = tv_points(probs[:, 1:], probs[:, :-1])
        changed = top1[:, 1:] != top1[:, :-1]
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
        vocab_tv_to_final=tv_points(probs, probs[:, -1:].expand_as(probs)),
    )

    if candidate_ids is not None:
        c_logits = coda_logits[:, :, candidate_ids]
        c_probs = c_logits.softmax(dim=-1)
        c_mass = probs[:, :, candidate_ids].sum(dim=-1)
        c_top1 = c_logits.argmax(dim=-1)
        if depth > 1:
            cand_js = js_divergence(c_probs[:, 1:], c_probs[:, :-1])
            cand_tv = tv_points(c_probs[:, 1:], c_probs[:, :-1])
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
