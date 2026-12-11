"""Capture, residual patch, K/V path patch, soft interchange, ablation and clamp hooks.

All hooks address sites by name (see ``transformer.py``). Hook functions take ``(tensor, name)`` and
return a replacement tensor or ``None`` (read-only).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def hooked(model, hooks):
    """Temporarily register ``[(site, fn), ...]``; restores the previous hook table on exit."""
    saved = {k: list(v) for k, v in model.hooks.items()}
    try:
        for name, fn in hooks:
            model.add_hook(name, fn)
        yield model
    finally:
        model.hooks.clear()
        model.hooks.update(saved)


def capture_hook(store: dict, positions=None, to_cpu: bool = False, dtype=None):
    """Read-only copy of a site into ``store[name]``. ``positions``: None, int, or long index over T."""

    def fn(x, name):
        y = x.detach()
        if positions is not None:
            if name.startswith("attn.pattern"):
                y = y[:, :, positions]
            else:
                y = y[:, positions]
        if dtype is not None:
            y = y.to(dtype)
        store[name] = y.cpu() if to_cpu else y.clone()
        return None

    return fn


@torch.no_grad()
def run_with_cache(model, tokens, sites, positions=None, to_cpu=False, dtype=None, **fwd):
    store: dict = {}
    fn = capture_hook(store, positions, to_cpu, dtype)
    with hooked(model, [(s, fn) for s in sites]):
        logits = model(tokens, **fwd)
    return logits, store


def replace_hook(source: torch.Tensor, pos_mask: torch.Tensor | None = None, unit_mask=None):
    """Residual/site patch: copy ``source`` into the site where pos_mask [B,T] (and unit_mask) is true.

    unit_mask indexes the trailing dims (e.g. neurons [d_mlp] or heads [H] for head_out [B,T,H,d]).
    """

    def fn(x, name):
        src = source.to(x.dtype)
        if pos_mask is None and unit_mask is None:
            return src.expand_as(x).clone()
        m = torch.ones(x.shape, dtype=torch.bool, device=x.device)
        if pos_mask is not None:
            pm = pos_mask
            while pm.dim() < x.dim():
                pm = pm.unsqueeze(-1)
            m = m & pm
        if unit_mask is not None:
            um = unit_mask
            if x.dim() == 4:  # head_out: units are heads (dim 2)
                um = um[:, None]
            m = m & um
        return torch.where(m, src, x)

    return fn


def soft_interchange_hook(source: torch.Tensor, alpha: torch.Tensor, pos_mask: torch.Tensor | None = None):
    """MAttr soft interchange F*(u) = alpha * F(u) + (1 - alpha) * h(s), per unit.

    alpha: [U] over the site's unit axis (d_mlp for mlp.act, H for head_out). pos_mask [B,T] limits the
    intervention to chosen positions.
    """

    def fn(x, name):
        a = alpha.to(x.dtype)
        if x.dim() == 4:
            a = a[:, None]
        y = a * x + (1 - a) * source.to(x.dtype)
        if pos_mask is None:
            return y
        pm = pos_mask
        while pm.dim() < x.dim():
            pm = pm.unsqueeze(-1)
        return torch.where(pm, y, x)

    return fn


def ablation_hook(kind: str, ref: torch.Tensor | None = None, unit_mask=None, pos_mask=None, generator=None):
    """Mean (ref = dataset mean over B,T), zero, or resample (ref = activations from other inputs)."""

    def fn(x, name):
        if kind == "zero":
            v = torch.zeros_like(x)
        elif kind == "mean":
            v = ref.to(x.dtype).expand_as(x)
        elif kind == "resample":
            idx = torch.randperm(ref.shape[0], generator=generator, device="cpu")[: x.shape[0]]
            v = ref[idx.to(ref.device)].to(x.dtype)
        else:
            raise ValueError(kind)
        return replace_hook(v, pos_mask, unit_mask)(x, name)

    return fn


def clamp_hook(W: torch.Tensor, source_resid: torch.Tensor, pos_mask: torch.Tensor | None = None):
    """Set the decoded subspace (row space of readout weights W [k, d]) to the source run's value.

    r' = r + P (r_src - r), P = W^+ W the orthogonal projector onto row(W). For a linear readout
    D(r) = W r + c this gives D(r') = D(r_src) while leaving the orthogonal complement untouched.
    """
    P = torch.linalg.pinv(W.double()) @ W.double()

    def fn(x, name):
        y = x + ((source_resid.double() - x.double()) @ P.T).to(x.dtype)
        if pos_mask is None:
            return y
        return torch.where(pos_mask[..., None], y, x)

    return fn


@torch.no_grad()
def collect_kv(model, tokens):
    """Keys (post-rotary) and values at every layer: {l: (k, v)} with shapes [B,T,H,D]."""
    store: dict = {}
    fn = capture_hook(store)
    sites = [f"attn.k.{l}" for l in range(model.cfg.n_layers)] + [f"attn.v.{l}" for l in range(model.cfg.n_layers)]
    with hooked(model, [(s, fn) for s in sites]):
        logits = model(tokens)
    return logits, {l: (store[f"attn.k.{l}"], store[f"attn.v.{l}"]) for l in range(model.cfg.n_layers)}


def kv_patch_spec(src_kv: dict, layers, keys: torch.Tensor, query, base_kv: dict | None = None) -> dict:
    """``kv_patches`` argument: K/V from ``src_kv`` at layers ``layers`` and key positions ``keys`` (bool [T] or
    [B,T]), seen only by query ``query`` (int or long [B]). Pass ``base_kv`` (from ``collect_kv`` on the base input)
    to keep every other query's view of column t at its base value, making the patch strictly local to t."""
    return {"query": query, "layers": {l: {"k": src_kv[l][0], "v": src_kv[l][1], "keys": keys} for l in layers},
            "base": base_kv}
