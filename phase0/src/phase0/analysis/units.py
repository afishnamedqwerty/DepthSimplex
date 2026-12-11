"""Units (MLP neurons + attention heads), contrast-pair batches and linear transition metrics shared by the
interchange, RelP, MAttr and patch-grid instruments.

Transition variables are linear functions of the decoded joint belief b̂ = G r + c at the decision column's
final residual, so every effect is a projection:
  w   (Set B):  z = block sums of b̂                       (C dims)
  eta (Set A):  z = b̂                                       (S dims; w is matched, so Δb is the η change)
  fut (Set C):  z = b̂ F2  (exact 2-step future operator)   (9 dims)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from phase0.model.hooks import capture_hook, hooked


@dataclass(frozen=True)
class Unit:
    kind: str  # "neuron" | "head"
    layer: int
    index: int

    @property
    def site(self) -> str:
        return f"mlp.act.{self.layer}" if self.kind == "neuron" else f"attn.head_out.{self.layer}"

    @property
    def name(self) -> str:
        return f"{'N' if self.kind == 'neuron' else 'H'}{self.layer}.{self.index}"


def all_units(model) -> list[Unit]:
    cfg = model.cfg
    units = []
    for l in range(cfg.n_layers):
        if cfg.has_mlp:
            units += [Unit("neuron", l, j) for j in range(cfg.d_mlp)]
        units += [Unit("head", l, h) for h in range(cfg.n_heads)]
    return units


def unit_sites(model) -> dict[str, int]:
    cfg = model.cfg
    out = {}
    for l in range(cfg.n_layers):
        if cfg.has_mlp:
            out[f"mlp.act.{l}"] = cfg.d_mlp
        out[f"attn.head_out.{l}"] = cfg.n_heads
    return out


def site_offsets(model) -> dict[str, int]:
    """Offset of each site's units in the flat ``all_units`` ordering."""
    off, out = 0, {}
    for s, n in unit_sites(model).items():
        out[s] = off
        off += n
    return out


class LinearZ:
    """z = (G r + c) @ M  for the final residual r at the decision column."""

    def __init__(self, W: torch.Tensor, b: torch.Tensor, M: np.ndarray, name: str):
        self.W, self.b = W.float(), b.float()
        self.M = torch.as_tensor(M, dtype=torch.float32, device=W.device)
        self.name = name

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        return (r.float() @ self.W + self.b) @ self.M


def transition_z(readout, process, kind: str) -> LinearZ:
    """readout: Ridge fit on the final residual -> joint belief b (S dims)."""
    from phase0.processes.filter import future_matrix

    S, C = process.n_states, process.n_comp
    if kind == "w":
        M = np.kron(np.eye(C), np.ones((3, 1)))  # S x C block sums
    elif kind == "eta":
        M = np.eye(S)
    elif kind == "fut":
        M = future_matrix(process, 2)
    else:
        raise ValueError(kind)
    return LinearZ(readout.W, readout.b, M, kind)


def final_site(model) -> str:
    return f"resid_post.{model.cfg.n_layers - 1}"


@torch.no_grad()
def decision_resid(model, tokens: torch.Tensor, t: torch.Tensor, hooks=()) -> tuple[torch.Tensor, torch.Tensor]:
    """Final residual and logits at the decision column t for each row (optionally under extra hooks)."""
    store: dict = {}
    site = final_site(model)
    with hooked(model, list(hooks) + [(site, capture_hook(store))]):
        logits = model(tokens)
    idx = torch.arange(tokens.shape[0], device=tokens.device)
    return store[site][idx, t], logits[idx, t]


def transfer_fraction(z_p: torch.Tensor, z_b: torch.Tensor, z_s: torch.Tensor) -> torch.Tensor:
    """TF = <z_p - z_b, z_s - z_b> / ||z_s - z_b||^2, per pair."""
    d = z_s - z_b
    return ((z_p - z_b) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-12)


@torch.no_grad()
def source_activations(model, tokens: torch.Tensor, batch: int = 256, to_cpu: bool = False) -> dict[str, torch.Tensor]:
    out: dict[str, list] = {s: [] for s in unit_sites(model)}
    for b0 in range(0, tokens.shape[0], batch):
        store: dict = {}
        with hooked(model, [(s, capture_hook(store)) for s in out]):
            model(tokens[b0:b0 + batch])
        for s in out:
            out[s].append(store[s].cpu() if to_cpu else store[s])
    return {s: torch.cat(v) for s, v in out.items()}


def unit_patch_hooks(units: list[Unit], src_acts: dict, B: int, reps: int):
    """Hooks for a replicated batch: replica i (rows i*B..(i+1)*B) gets unit i interchanged from the source."""
    by_site: dict[str, list[tuple[int, int]]] = {}
    for i, u in enumerate(units):
        by_site.setdefault(u.site, []).append((i, u.index))
    hooks = []
    for site, lst in by_site.items():
        src = src_acts[site].repeat(reps, *([1] * (src_acts[site].dim() - 1)))
        U = src_acts[site].shape[-1] if site.startswith("mlp") else src_acts[site].shape[2]
        mask = torch.zeros(reps * B, U, dtype=torch.bool, device=src.device)
        for i, j in lst:
            mask[i * B:(i + 1) * B, j] = True

        def fn(x, name, src=src, mask=mask):
            m = mask[:, None, :] if x.dim() == 3 else mask[:, None, :, None]
            return torch.where(m, src.to(x.dtype), x)

        hooks.append((site, fn))
    return hooks


def row_budget(model, T: int, bytes_budget: float = 6e8) -> int:
    """Rows per forward so that one layer's attention scores stay within ``bytes_budget``."""
    return max(1, int(bytes_budget // (T * T * model.cfg.n_heads * 4 * 3)))
