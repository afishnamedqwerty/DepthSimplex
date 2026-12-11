"""Translation vs homothety classification of unit writes in belief coordinates.

For a unit's decoded write δb_c to block c at incoming state (w_c, η_c), Δw_c = 1ᵀ δb_c:
  η'_c = w_c/(w_c+Δw_c) η_c + Δw_c/(w_c+Δw_c) η*_c ,  η*_c = δb_c / Δw_c .
Zero-sum writes (Δw_c = 0) are translations by δb_c / w_c (readable from weights); mass-carrying writes are
homotheties centred at η*_c (state-dependent). Per unit we report the weight-level zero-sum fraction, η* per
block and whether it lies in the simplex, and the empirical translation/homothety split over Sets A and B
(abstaining on blocks with w_c <= w_min).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from phase0.model.hooks import capture_hook, hooked


def write_directions(model, readouts: dict) -> dict[str, np.ndarray]:
    """Decoded per-unit write directions G d_j (neurons) in belief coordinates: {layer: [d_mlp, S]}."""
    out = {}
    for l in range(model.cfg.n_layers):
        if model.cfg.has_mlp:
            G = readouts[f"resid_post.{l}"].W
            out[l] = (model.blocks[l].mlp.W_down.T @ G).detach().cpu().numpy()
    return out


def classify_weights(directions: dict[int, np.ndarray], n_comp: int) -> pd.DataFrame:
    rows = []
    for l, D in directions.items():
        blk = D.reshape(D.shape[0], n_comp, 3)
        mass = blk.sum(-1)  # [U, C]
        zs = blk - mass[..., None] / 3
        tot = (blk ** 2).sum((-1, -2))
        zfrac = (zs ** 2).sum((-1, -2)) / np.maximum(tot, 1e-30)
        with np.errstate(divide="ignore", invalid="ignore"):
            eta_star = blk / mass[..., None]
        inside = np.all(eta_star >= -1e-9, -1) & np.isfinite(eta_star).all(-1)
        for j in range(D.shape[0]):
            row = {"layer": l, "neuron": j, "zero_sum_fraction": float(zfrac[j]), "write_norm": float(np.sqrt(tot[j]))}
            for c in range(n_comp):
                row[f"mass_c{c}"] = float(mass[j, c])
                row[f"eta_star_inside_c{c}"] = bool(inside[j, c])
                row[f"eta_star_c{c}"] = eta_star[j, c].tolist()
            rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def empirical_split(model, readouts: dict, tokens: torch.Tensor, t: torch.Tensor, n_comp: int, w_min: float = 0.05,
                    rel_tol: float = 0.01, batch: int = 256) -> pd.DataFrame:
    """At the decision column of each history, for each neuron and active block (decoded w_c > w_min at the
    sublayer input), classify the actual write a_j G d_j as translation (|Δw_c| / w_c < rel_tol) or homothety."""
    rows = []
    L = model.cfg.n_layers
    for l in range(L):
        if not model.cfg.has_mlp:
            break
        G = readouts[f"resid_post.{l}"].W
        Gd = model.blocks[l].mlp.W_down.T @ G  # [U, S]
        dec_in = readouts[f"resid_mid.{l}"]
        n_tr = torch.zeros(model.cfg.d_mlp, device=tokens.device)
        n_ho = torch.zeros_like(n_tr)
        n_abs = torch.zeros_like(n_tr)
        for b0 in range(0, tokens.shape[0], batch):
            tk, tt = tokens[b0:b0 + batch], t[b0:b0 + batch]
            store: dict = {}
            with hooked(model, [(f"mlp.act.{l}", capture_hook(store)), (f"resid_mid.{l}", capture_hook(store))]):
                model(tk)
            idx = torch.arange(tk.shape[0], device=tk.device)
            a = store[f"mlp.act.{l}"][idx, tt]  # [B, U]
            b_in = dec_in(store[f"resid_mid.{l}"][idx, tt]).clamp(min=0)  # [B, S]
            w = b_in.view(-1, n_comp, 3).sum(-1)  # [B, C]
            db = a[..., None] * Gd[None]  # [B, U, S]
            dw = db.view(*db.shape[:2], n_comp, 3).sum(-1)  # [B, U, C]
            active = (w > w_min)[:, None, :]  # [B,1,C]
            rel = dw.abs() / w.clamp(min=1e-6)[:, None, :]
            tr = (rel < rel_tol) & active
            ho = (rel >= rel_tol) & active
            n_tr += tr.float().sum((0, 2))
            n_ho += ho.float().sum((0, 2))
            n_abs += (~active).float().expand_as(rel).sum((0, 2))
        for j in range(model.cfg.d_mlp):
            tot = float(n_tr[j] + n_ho[j])
            rows.append({"layer": l, "neuron": j, "translation_frac": float(n_tr[j]) / tot if tot else float("nan"),
                         "homothety_frac": float(n_ho[j]) / tot if tot else float("nan"),
                         "n_classified": tot, "n_abstained": float(n_abs[j])})
    return pd.DataFrame(rows)
