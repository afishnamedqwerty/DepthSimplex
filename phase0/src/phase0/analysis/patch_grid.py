"""Step 2 corridor grid: K/V path patching as seen by the decision query only.

For each pair (same set, same decision column t), keys and values at source layer ℓ (computed from resid_pre.ℓ)
are taken from the source run at column set S and seen only by query t:
  S ∈ {t-1 only, recent window t-W..t-1, distant s < t-W, all s < t};  plus the joint patch (all layers, all s < t).
Readouts at the decision column: decoded transition variables and the model's next-token distribution.
TF_z(ℓ, S) = <z_patched - z_base, z_source - z_base> / ||z_source - z_base||^2 per pair.
"""
from __future__ import annotations

import pandas as pd
import torch

from phase0.analysis.units import decision_resid, transfer_fraction
from phase0.model.hooks import capture_hook, collect_kv, hooked, kv_patch_spec


def column_masks(t: torch.Tensor, W: int, T: int) -> dict[str, torch.Tensor]:
    s = torch.arange(T, device=t.device)[None, :]
    tt = t[:, None]
    return {"t-1": s == tt - 1,
            "recent": (s >= tt - W) & (s <= tt - 1),
            "distant": s < tt - W,
            "all": s < tt}


@torch.no_grad()
def patch_grid(model, zfns: dict, base: torch.Tensor, src: torch.Tensor, t: torch.Tensor, W: int,
               batch: int = 256, unions: list[tuple[str, list[int], str]] | None = None,
               single_layers: bool = True) -> pd.DataFrame:
    """Returns one row per (pair, layer, column set) with TF for every z in ``zfns`` and for next-token probs.
    ``unions``: extra (label, layers, column set) configs patching several layers at once (e.g. every layer >= 1
    at distant columns); ``single_layers=False`` skips the per-layer grid."""
    L = model.cfg.n_layers
    rows = []
    for b0 in range(0, base.shape[0], batch):
        b, s, tt = base[b0:b0 + batch], src[b0:b0 + batch], t[b0:b0 + batch]
        # per-pair z functions (e.g. log-odds against a per-pair reference) expose for_rows(start, stop)
        zfb = {n: (f.for_rows(b0, b0 + b.shape[0]) if hasattr(f, "for_rows") else f) for n, f in zfns.items()}
        idx = torch.arange(b.shape[0], device=b.device)
        rb, lb = decision_resid(model, b, tt)
        rs, ls = decision_resid(model, s, tt)
        _, kv = collect_kv(model, s)
        _, kvb = collect_kv(model, b)
        masks = column_masks(tt, W, b.shape[1])
        zb = {n: f(rb) for n, f in zfb.items()}
        zs = {n: f(rs) for n, f in zfb.items()}
        pb, ps = lb.softmax(-1)[:, 1:], ls.softmax(-1)[:, 1:]
        configs = [(str(l), [l], cs) for l in range(L) for cs in masks] if single_layers else []
        configs += [("joint", list(range(L)), "all")] + list(unions or [])
        for layer, layers, cs in configs:
            spec = kv_patch_spec(kv, layers, masks[cs], tt, base_kv=kvb)
            # decision-column residual under the patch
            store: dict = {}
            fin = f"resid_post.{L - 1}"
            with hooked(model, [(fin, capture_hook(store))]):
                logits = model(b, kv_patches=spec)
            rp = store[fin][idx, tt]
            pp = logits[idx, tt].softmax(-1)[:, 1:]
            rec = {"layer": str(layer), "cols": cs}
            tf = {f"tf_{n}": transfer_fraction(f(rp), zb[n], zs[n]) for n, f in zfb.items()}
            tf["tf_next"] = transfer_fraction(pp, pb, ps)
            tfn = {k: v.cpu().numpy() for k, v in tf.items()}
            for i in range(b.shape[0]):
                rows.append({**rec, "pair": b0 + i, **{k: float(v[i]) for k, v in tfn.items()}})
    return pd.DataFrame(rows)
