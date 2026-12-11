"""Seed-stacked models via ``torch.func.stack_module_state`` + ``vmap``.

Each seed keeps its own parameters, optimizer moments, initialization and data stream; the stacked loss is
the sum of per-seed mean losses, so per-seed gradients are exactly the unbatched gradients. Gradient
clipping is applied per seed (torch ``clip_grad_norm_`` semantics).
"""
from __future__ import annotations

import copy

import torch
from torch.func import functional_call, stack_module_state, vmap

from phase0.determinism import seed_all
from phase0.model.transformer import ModelConfig, Transformer, next_token_loss


def init_models(cfg: ModelConfig, init_seeds: list[int], device="cuda") -> list[Transformer]:
    models = []
    for s in init_seeds:
        seed_all(s)
        models.append(Transformer(cfg).to(device))
    return models


class SeedStack:
    def __init__(self, models: list[Transformer]):
        self.n = len(models)
        self.cfg = models[0].cfg
        params, buffers = stack_module_state(models)
        self.params = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        self.buffers = buffers
        base = copy.deepcopy(models[0]).to("meta")
        base.train(models[0].training)
        base.set_fast(True)
        self.base = base
        dev = next(iter(self.params.values())).device
        # Pre-build rotary tables on the real device (the meta base cannot create them).
        self.base._rope_cache[(self.cfg.context, str(dev))] = models[0]._rope(self.cfg.context, dev)

        def per_seed_logits(p, b, tokens):
            return functional_call(self.base, (p, b), (tokens,))

        def per_seed_loss(p, b, tokens):
            return next_token_loss(per_seed_logits(p, b, tokens), tokens)

        rnd = "different" if self.cfg.dropout > 0 else "error"
        self._loss = vmap(per_seed_loss, in_dims=(0, 0, 0), randomness=rnd)
        self._logits = vmap(per_seed_logits, in_dims=(0, 0, 0), randomness=rnd)

    def train(self, mode: bool = True):
        self.base.train(mode)

    def losses(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [n_seeds, B, T] -> per-seed mean loss [n_seeds]."""
        return self._loss(self.params, self.buffers, tokens)

    @torch.no_grad()
    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [n_seeds, B, T] (or [B, T], broadcast to all seeds) -> logits [n_seeds, B, T, V]."""
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0).expand(self.n, *tokens.shape)
        return self._logits(self.params, self.buffers, tokens)

    def state_dict(self, i: int) -> dict[str, torch.Tensor]:
        return {k: v[i].detach().clone() for k, v in self.params.items()}

    def load_seed(self, i: int, state: dict[str, torch.Tensor]):
        with torch.no_grad():
            for k, v in state.items():
                self.params[k][i].copy_(v)

    def model(self, i: int, device="cuda") -> Transformer:
        m = Transformer(self.cfg).to(device)
        m.load_state_dict(self.state_dict(i))
        return m.eval()


@torch.no_grad()
def clip_per_seed(params: dict[str, torch.Tensor], max_norm: float) -> torch.Tensor:
    """Per-seed global-norm clipping (same formula as torch.nn.utils.clip_grad_norm_). Returns norms."""
    grads = [p.grad for p in params.values() if p.grad is not None]
    n = grads[0].shape[0]
    sq = torch.stack([g.reshape(n, -1).pow(2).sum(1) for g in grads]).sum(0)
    norms = sq.sqrt()
    coef = (max_norm / (norms + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef.view(n, *([1] * (g.dim() - 1))))
    return norms
