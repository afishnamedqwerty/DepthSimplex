"""RelP: one backward pass per pair through the linearized model (frozen RMS denominators, frozen GELU gate
factor, frozen attention probabilities, half rule on the gated product). Score = Δactivation · linearized grad.
Used as a baseline and a MAttr warm start, never as ground truth.
"""
from __future__ import annotations

import numpy as np
import torch

from phase0.analysis.units import all_units, decision_resid, final_site, source_activations, unit_sites
from phase0.model.hooks import hooked


def relp_scores(model, zfn, base: torch.Tensor, src: torch.Tensor, t: torch.Tensor, batch: int = 64) -> np.ndarray:
    """Per-unit RelP attribution (flat ``all_units`` order), averaged over pairs.

    Metric m = <z(base), d> with d = (z_s - z_b) / ||z_s - z_b||^2, so a score is the linearized estimate of the
    unit's transfer fraction.
    """
    units = all_units(model)
    sites = unit_sites(model)
    fin = final_site(model)
    total = {s: torch.zeros(n, device=base.device, dtype=torch.float64) for s, n in sites.items()}
    N = base.shape[0]
    for i in range(0, N, batch):
        b, s, tt = base[i:i + batch], src[i:i + batch], t[i:i + batch]
        rb, _ = decision_resid(model, b, tt)
        rs, _ = decision_resid(model, s, tt)
        zb, zs = zfn(rb), zfn(rs)
        d = (zs - zb) / ((zs - zb) ** 2).sum(-1, keepdim=True).clamp(min=1e-12)
        acts_s = source_activations(model, s)
        grabbed: dict = {}

        def grab(x, name):
            # A fresh leaf replaces the site: downstream computation flows from it (head_out edits enter through the
            # delta path), so its .grad is the linearized gradient even with frozen parameters.
            y = x.detach().clone().requires_grad_(True)
            grabbed[name] = y
            return y

        fin_store: dict = {}

        def grab_fin(x, name):
            fin_store["r"] = x
            return None

        with torch.enable_grad(), hooked(model, [(st, grab) for st in sites] + [(fin, grab_fin)]):
            model(b, relp=True)
            idx = torch.arange(b.shape[0], device=b.device)
            m = (zfn(fin_store["r"][idx, tt]) * d).sum()
            m.backward()
        pos = torch.arange(b.shape[1], device=b.device)[None, :] <= tt[:, None]  # [B, T]
        for st in sites:
            a_b = grabbed[st].detach()
            g = grabbed[st].grad
            delta = acts_s[st] - a_b
            if a_b.dim() == 3:  # neurons [B,T,U]
                contrib = (delta * g * pos[..., None]).sum((0, 1))
            else:  # heads [B,T,H,d]
                contrib = (delta * g * pos[..., None, None]).sum((0, 1, 3))
            total[st] += contrib.double()
        model.zero_grad(set_to_none=True)
    flat = torch.cat([total[s] for s in sites]) / N
    assert flat.numel() == len(units)
    return flat.cpu().numpy()


@torch.no_grad()
def contrastive_screen(model, base: torch.Tensor, src: torch.Tensor, t: torch.Tensor, batch: int = 128) -> np.ndarray:
    """Forward-only screen: mean |activation difference| across contrast pairs (positions <= t), flat order."""
    sites = unit_sites(model)
    tot = {st: 0.0 for st in sites}
    npos = 0.0
    for b0 in range(0, base.shape[0], batch):
        b, s, tt = base[b0:b0 + batch], src[b0:b0 + batch], t[b0:b0 + batch]
        ab, as_ = source_activations(model, b), source_activations(model, s)
        pos = (torch.arange(b.shape[1], device=b.device)[None, :] <= tt[:, None]).float()
        npos += float(pos.sum())
        for st in sites:
            diff = (as_[st] - ab[st]).abs()
            if diff.dim() == 4:
                diff = diff.norm(dim=-1)
            tot[st] = tot[st] + (diff * pos[..., None]).sum((0, 1))
    return torch.cat([tot[st] / npos for st in sites]).cpu().numpy()
