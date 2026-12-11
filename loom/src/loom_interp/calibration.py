"""Tier-3 Dual-Stream Causal Calibration & Control-vs-Content Factorization for LoomFormer.

Extends `signed_cot_reliance` from `loop_interp` to explicitly decompose behavioral flips across
LoomFormer's two residual streams:
  - Vector Stream (Control / Routing): `vec_only_probs`
  - Matrix Memory Stream (Content):    `mat_only_probs`
  - Complete Dual-Stream Replay:       `joint_probs`
"""

import torch

from .hooks import tv_points


def _signed_proj(base: torch.Tensor, donor: torch.Tensor, edited: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    delta = (donor - base).float()
    obs = (edited - base).float()
    denom = delta.square().sum(dim=-1).clamp_min(1e-12)
    rho = (delta * obs).sum(dim=-1) / denom
    res_tv = tv_points(edited, donor)
    recon = base.float() + rho.unsqueeze(-1) * delta
    r_perp = 50.0 * (edited.float() - recon).abs().sum(dim=-1)
    return rho, res_tv, r_perp


def dual_stream_cot_reliance(
    base_probs: torch.Tensor,
    donor_probs: torch.Tensor,
    joint_probs: torch.Tensor,
    *,
    vec_only_probs: torch.Tensor | None = None,
    mat_only_probs: torch.Tensor | None = None,
) -> dict:
    """Compute signed CoT-Reliance + optional Vector-vs-Matrix stream causal factorization."""
    rho_j, res_j, perp_j = _signed_proj(base_probs, donor_probs, joint_probs)
    direct = tv_points(donor_probs, base_probs)
    out = dict(
        rho_joint=rho_j.cpu().tolist(),
        residual_tv=res_j.cpu().tolist(),
        r_perp_tv=perp_j.cpu().tolist(),
        direct_tv=direct.cpu().tolist(),
    )
    if vec_only_probs is not None:
        rv, resv, perpv = _signed_proj(base_probs, donor_probs, vec_only_probs)
        out["rho_vector_only"] = rv.cpu().tolist()
        out["vector_residual_tv"] = resv.cpu().tolist()
        out["vector_r_perp_tv"] = perpv.cpu().tolist()
    if mat_only_probs is not None:
        rm, resm, perpm = _signed_proj(base_probs, donor_probs, mat_only_probs)
        out["rho_matrix_only"] = rm.cpu().tolist()
        out["matrix_residual_tv"] = resm.cpu().tolist()
        out["matrix_r_perp_tv"] = perpm.cpu().tolist()
    if vec_only_probs is not None and mat_only_probs is not None:
        # Interaction / synergy: how much of the joint flip exceeds additive vector + matrix effects
        additive = (base_probs.float() + (vec_only_probs.float() - base_probs.float()) + (mat_only_probs.float() - base_probs.float())).clamp(0.0, 1.0)
        out["dual_stream_synergy_tv"] = tv_points(joint_probs, additive).cpu().tolist()
    return out
