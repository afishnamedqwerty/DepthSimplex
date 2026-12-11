"""Linear map with a custom vmap rule for seed-stacked training.

Under ``torch.func.vmap`` the default batching of ``x @ W.T`` turns the weight gradient into a batched GEMM with a
huge reduction dimension, which cuBLAS runs without split-K (~40x slower than per-seed GEMMs on tall-skinny
shapes). The vmap rule below routes the stacked call to ``_StackedLinear``, whose backward computes each seed's
weight gradient with its own GEMM. Values and gradients are the same function as ``x @ W.T``.
"""
from __future__ import annotations

import torch


class _StackedLinear(torch.autograd.Function):
    """x [S, ..., in], W [S, out, in] -> [S, ..., out]."""

    @staticmethod
    def forward(x, W):
        S = x.shape[0]
        y = torch.bmm(x.reshape(S, -1, x.shape[-1]), W.transpose(1, 2))
        return y.view(*x.shape[:-1], W.shape[1])

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):
        x, W = ctx.saved_tensors
        S = x.shape[0]
        gf = g.reshape(S, -1, g.shape[-1])
        dx = dW = None
        if ctx.needs_input_grad[0]:
            dx = torch.bmm(gf, W).view_as(x)
        if ctx.needs_input_grad[1]:
            xf = x.reshape(S, -1, x.shape[-1])
            dW = torch.stack([gf[s].T @ xf[s] for s in range(S)])
        return dx, dW


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(x, W):
        return x @ W.T

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):
        x, W = ctx.saved_tensors
        dx = g @ W if ctx.needs_input_grad[0] else None
        dW = g.reshape(-1, g.shape[-1]).T @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return dx, dW

    @staticmethod
    def vmap(info, in_dims, x, W):
        xd, wd = in_dims
        x = x.movedim(xd, 0) if xd is not None else x.unsqueeze(0).expand(info.batch_size, *x.shape)
        W = W.movedim(wd, 0) if wd is not None else W.unsqueeze(0).expand(info.batch_size, *W.shape)
        return _StackedLinear.apply(x, W), 0


def linear(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """x @ W.T with seed-stack-friendly gradients."""
    return _Linear.apply(x, W)
