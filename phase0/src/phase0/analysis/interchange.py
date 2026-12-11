"""Exhaustive single-unit and pairwise interchange: the ground-truth causal ranking per transition.

For each unit u and contrast pair (base b, source s): run b with u's activation (all positions) taken from s,
decode z at the decision column, and score TF_u = <z_u - z_b, z_s - z_b> / ||z_s - z_b||^2. The mean over pairs
is the unit's causal effect. Pairwise interchange runs on the 64 units with the largest |effect| (2,016 pairs),
reporting the interaction  e_uv - e_u - e_v.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch

from phase0.analysis.units import (Unit, all_units, decision_resid, row_budget, source_activations,
                                   transfer_fraction, unit_patch_hooks)


@torch.no_grad()
def interchange_effects(model, zfn, base: torch.Tensor, src: torch.Tensor, t: torch.Tensor, units: list[Unit] | None = None,
                        group_size: int | None = None, max_rows: int | None = None) -> dict:
    """Single-unit interchange over all units. Returns per-unit mean/sem TF and per-pair matrix [U, N]."""
    units = units or all_units(model)
    N = base.shape[0]
    rb, _ = decision_resid(model, base, t)
    rs, _ = decision_resid(model, src, t)
    zb, zs = zfn(rb), zfn(rs)
    acts = source_activations(model, src)
    reps = group_size or max(1, (max_rows or row_budget(model, base.shape[1])) // N)
    tf = torch.zeros(len(units), N, device=base.device)
    for g0 in range(0, len(units), reps):
        grp = units[g0:g0 + reps]
        R = len(grp)
        hooks = unit_patch_hooks(grp, acts, N, R)
        r, _ = decision_resid(model, base.repeat(R, 1), t.repeat(R), hooks)
        zp = zfn(r).view(R, N, -1)
        tf[g0:g0 + R] = transfer_fraction(zp, zb[None], zs[None])
    return {"units": units, "tf": tf.cpu().numpy(), "zb": zb.cpu().numpy(), "zs": zs.cpu().numpy()}


def effects_table(res: dict) -> pd.DataFrame:
    tf = res["tf"]
    return pd.DataFrame({"unit": [u.name for u in res["units"]], "kind": [u.kind for u in res["units"]],
                         "layer": [u.layer for u in res["units"]], "index": [u.index for u in res["units"]],
                         "effect": tf.mean(1), "sem": tf.std(1, ddof=1) / np.sqrt(tf.shape[1]),
                         "abs_effect": np.abs(tf.mean(1))})


@torch.no_grad()
def pairwise_interchange(model, zfn, base, src, t, units: list[Unit], single: np.ndarray, top: int = 64,
                         max_rows: int | None = None) -> pd.DataFrame:
    """Joint interchange of every pair among the ``top`` units by |single effect|."""
    order = np.argsort(-np.abs(single))[:top]
    sel = [units[i] for i in order]
    N = base.shape[0]
    rb, _ = decision_resid(model, base, t)
    rs, _ = decision_resid(model, src, t)
    zb, zs = zfn(rb), zfn(rs)
    acts = source_activations(model, src)
    pairs = list(itertools.combinations(range(len(sel)), 2))
    reps = max(1, (max_rows or row_budget(model, base.shape[1])) // N)
    rows = []
    for g0 in range(0, len(pairs), reps):
        grp = pairs[g0:g0 + reps]
        R = len(grp)
        hooks = []
        by_site: dict = {}
        for r_i, (a, b) in enumerate(grp):
            for u in (sel[a], sel[b]):
                by_site.setdefault(u.site, []).append((r_i, u.index))
        for site, lst in by_site.items():
            s = acts[site].repeat(R, *([1] * (acts[site].dim() - 1)))
            U = acts[site].shape[-1] if site.startswith("mlp") else acts[site].shape[2]
            mask = torch.zeros(R * N, U, dtype=torch.bool, device=s.device)
            for r_i, j in lst:
                mask[r_i * N:(r_i + 1) * N, j] = True

            def fn(x, name, s=s, mask=mask):
                m = mask[:, None, :] if x.dim() == 3 else mask[:, None, :, None]
                return torch.where(m, s.to(x.dtype), x)

            hooks.append((site, fn))
        r, _ = decision_resid(model, base.repeat(R, 1), t.repeat(R), hooks)
        tfp = transfer_fraction(zfn(r).view(R, N, -1), zb[None], zs[None]).mean(1).cpu().numpy()
        for r_i, (a, b) in enumerate(grp):
            ea, eb = single[order[a]], single[order[b]]
            rows.append({"unit_a": sel[a].name, "unit_b": sel[b].name, "joint": float(tfp[r_i]),
                         "single_a": float(ea), "single_b": float(eb),
                         "interaction": float(tfp[r_i] - ea - eb)})
    return pd.DataFrame(rows)
