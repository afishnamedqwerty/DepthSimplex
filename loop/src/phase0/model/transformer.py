"""Decoupled-attention, bias-free, pre-RMSNorm decoder with named hook sites.

Every analysis site is routed through ``self._h(name, tensor)``. With no hooks registered this is the
identity, so training (including ``torch.func`` seed-batched training) never pays for instrumentation.

Hook sites (per layer ``l``)
  resid_pre.l, resid_mid.l, resid_post.l           [B, T, d_model]
  attn.q.l, attn.k.l, attn.v.l                     [B, T, H, d_head]   (q, k after rotary)
  attn.pattern.l                                   [B, H, T_q, T_k]
  attn.z.l                                         [B, T, H, d_head]   (per-head mix before W_O)
  attn.head_out.l                                  [B, T, H, d_model]  (only materialized if hooked)
  attn.out.l                                       [B, T, d_model]
  mlp.gate_pre.l, mlp.up.l, mlp.act.l              [B, T, d_mlp]
  mlp.out.l                                        [B, T, d_model]
  norm_scale.attn.l, norm_scale.mlp.l, norm_scale.final   [B, T, 1]  (RMS denominators)
  resid_final                                      [B, T, d_model]   (after the final norm)
K/V path patches are passed per call via ``kv_patches`` = {"query": t, "layers": {l: {"k","v","keys"}},
"base": {l: (k, v)} | None} (built by ``hooks.kv_patch_spec``). With "base" supplied, every query other than
t reads the base run's K/V at column t, so only the decision column's stream changes.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from phase0.model.linear import linear


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512  # 0 = attention-only
    context: int = 128
    vocab: int = 4
    dropout: float = 0.0  # applied to every residual write when > 0
    init_std: float = 0.02
    norm_eps: float = 1e-6
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.d_head % 2:
            raise ValueError("rotary embeddings need an even d_head")

    @property
    def d_attn(self) -> int:
        return self.n_heads * self.d_head

    @property
    def has_mlp(self) -> bool:
        return self.d_mlp > 0

    def to_dict(self) -> dict:
        return asdict(self)

    def n_params(self) -> int:
        per_layer = 4 * self.d_model * self.d_attn + 3 * self.d_model * self.d_mlp + 2 * self.d_model
        return self.n_layers * per_layer + 2 * self.vocab * self.d_model + self.d_model


def rotary_tables(T: int, d_head: int, base: float, device, dtype=torch.float32):
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float64) / d_head))
    ang = torch.arange(T, device=device, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().to(dtype), ang.sin().to(dtype)  # [T, d_head/2]


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, T, H, D]; rotate adjacent pairs (x0, x1)."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, h, name: str, frozen: bool = False):
        scale = h(name, torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))
        if frozen:
            scale = scale.detach()
        return x / scale * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        self.W_Q = nn.Parameter(torch.empty(cfg.d_attn, cfg.d_model))
        self.W_K = nn.Parameter(torch.empty(cfg.d_attn, cfg.d_model))
        self.W_V = nn.Parameter(torch.empty(cfg.d_attn, cfg.d_model))
        self.W_O = nn.Parameter(torch.empty(cfg.d_model, cfg.d_attn))

    def forward(self, x, h, cos, sin, kv_patch=None, relp=False):
        cfg, l = self.cfg, self.layer
        B, T, _ = x.shape
        H, D = cfg.n_heads, cfg.d_head
        if getattr(self, "fast", False) and kv_patch is None and not relp and not h.hooks:
            # Training path (no instrumentation requested): fused QKV projection + memory-efficient causal SDPA.
            # Same function as the instrumented path up to float rounding; analysis always uses the hooked path.
            qkv = linear(x, torch.cat([self.W_Q, self.W_K, self.W_V]))
            q, k, v = qkv.view(B, T, 3, H, D).unbind(2)
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
            z = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               is_causal=True).transpose(1, 2)
            return linear(z.reshape(B, T, H * D), self.W_O)
        q = apply_rotary((x @ self.W_Q.T).view(B, T, H, D), cos, sin)
        k = apply_rotary((x @ self.W_K.T).view(B, T, H, D), cos, sin)
        v = (x @ self.W_V.T).view(B, T, H, D)
        q, k, v = h(f"attn.q.{l}", q), h(f"attn.k.{l}", k), h(f"attn.v.{l}", v)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        k_view, v_view, qpos = k, v, None
        if kv_patch is not None:
            qpos = kv_patch["query"]
            if not torch.is_tensor(qpos):
                qpos = torch.full((B,), int(qpos), dtype=torch.long, device=x.device)
            if kv_patch.get("base") is not None:
                # Every other query reads the base run's K/V at column t, so only query t's stream is altered.
                col = (torch.arange(T, device=x.device)[None, :] == qpos[:, None])[:, :, None, None]
                kb, vb = kv_patch["base"]
                k_view = torch.where(col, kb.to(k.dtype), k)
                v_view = torch.where(col, vb.to(v.dtype), v)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k_view) / math.sqrt(D)
        scores = scores.masked_fill(~mask, float("-inf"))
        pattern = h(f"attn.pattern.{l}", scores.softmax(-1))
        if relp:
            pattern = pattern.detach()
        z = torch.einsum("bhqk,bkhd->bqhd", pattern, v_view)
        if kv_patch is not None:
            z = self._query_row(q, k, v, z, kv_patch.get("patch"), qpos)
        z = h(f"attn.z.{l}", z)
        out = z.reshape(B, T, H * D) @ self.W_O.T
        name = f"attn.head_out.{l}"
        if h.wants(name):
            # Per-head writes are materialized only when hooked. Edits enter as a delta, so read-only hooks and
            # identity interventions leave the output bit-identical to the unhooked path.
            W_O = self.W_O.view(cfg.d_model, H, D)
            head_out = torch.einsum("bthd,mhd->bthm", z, W_O)
            edited = h(name, head_out)
            if edited is not head_out:
                out = out + (edited - head_out).sum(2)
        return h(f"attn.out.{l}", out)

    def _query_row(self, q, k, v, z, patch, qpos):
        """Recompute query row t (``qpos`` per batch row) from its own K/V view, with K/V replaced at
        ``patch['keys']`` (bool [B,T] or [T]) by ``patch['k'/'v']`` when this layer is patched."""
        B, T, H, D = q.shape
        k2, v2 = k, v
        if patch is not None:
            keys = patch["keys"]
            if keys.dim() == 1:
                keys = keys[None].expand(B, T)
            sel = keys[:, :, None, None]
            k2 = torch.where(sel, patch["k"].to(k.dtype), k)
            v2 = torch.where(sel, patch["v"].to(v.dtype), v)
        bidx = torch.arange(B, device=q.device)
        qrow = q[bidx, qpos]  # [B, H, D]
        sc = torch.einsum("bhd,bkhd->bhk", qrow, k2) / math.sqrt(D)
        valid = torch.arange(T, device=q.device)[None, :] <= qpos[:, None]  # [B, T]
        sc = sc.masked_fill(~valid[:, None, :], float("-inf"))
        zrow = torch.einsum("bhk,bkhd->bhd", sc.softmax(-1), v2)
        z = z.clone()
        z[bidx, qpos] = zrow
        return z


class MLP(nn.Module):
    """Gated GELU: a_j = GELU(g_j . x) (u_j . x); write sum_j a_j d_j."""

    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.W_gate = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.W_up = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.W_down = nn.Parameter(torch.empty(cfg.d_model, cfg.d_mlp))

    def forward(self, x, h, relp=False):
        l = self.layer
        if getattr(self, "fast", False) and not relp and not h.hooks:
            g, u = linear(x, torch.cat([self.W_gate, self.W_up])).chunk(2, dim=-1)
            return linear(F.gelu(g) * u, self.W_down)
        g = h(f"mlp.gate_pre.{l}", x @ self.W_gate.T)
        u = h(f"mlp.up.{l}", x @ self.W_up.T)
        if relp:
            # RelP: GELU(g) = g * Phi(g) with Phi frozen; half rule on the gated product.
            phi = (0.5 * (1.0 + torch.erf(g / math.sqrt(2.0)))).detach()
            A = g * phi
            a = 0.5 * (A * u.detach() + A.detach() * u)
        else:
            a = F.gelu(g) * u
        a = h(f"mlp.act.{l}", a)
        return h(f"mlp.out.{l}", a @ self.W_down.T)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        self.ln1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, layer)
        if cfg.has_mlp:
            self.ln2 = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.mlp = MLP(cfg, layer)

    def _drop(self, x):
        p = self.cfg.dropout
        return F.dropout(x, p=p, training=self.training) if p > 0 else x

    def forward(self, x, h, cos, sin, kv_patch=None, relp=False):
        l = self.layer
        x = h(f"resid_pre.{l}", x)
        a = self.attn(self.ln1(x, h, f"norm_scale.attn.{l}", relp), h, cos, sin, kv_patch, relp)
        x = x + self._drop(a)
        if self.cfg.has_mlp:
            x = h(f"resid_mid.{l}", x)
            m = self.mlp(self.ln2(x, h, f"norm_scale.mlp.{l}", relp), h, relp)
            x = x + self._drop(m)
        return h(f"resid_post.{l}", x)


class _HookRunner:
    """Callable used inside forward. Hook fns: fn(tensor, name) -> tensor | None."""

    __slots__ = ("hooks",)

    def __init__(self, hooks):
        self.hooks = hooks

    def wants(self, name):
        return name in self.hooks

    def __call__(self, name, x):
        fns = self.hooks.get(name)
        if not fns:
            return x
        for fn in fns:
            y = fn(x, name)
            if y is not None:
                x = y
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.empty(cfg.vocab, cfg.d_model))
        self.blocks = nn.ModuleList([Block(cfg, l) for l in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.W_U = nn.Parameter(torch.empty(cfg.vocab, cfg.d_model))
        self.hooks: dict[str, list] = {}
        self._rope_cache: dict = {}
        self.reset_parameters()

    @property
    def device(self) -> torch.device:
        return self.W_E.device

    def set_fast(self, on: bool = True):
        """Training-only fused/SDPA kernels; taken only when no hooks, patches or RelP are active."""
        self.fast = on
        for blk in self.blocks:
            blk.attn.fast = on
            if self.cfg.has_mlp:
                blk.mlp.fast = on
        return self

    def reset_parameters(self):
        for name, p in self.named_parameters():
            if name.endswith("weight"):  # RMSNorm gains
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=self.cfg.init_std)

    def _rope(self, T, device):
        key = (T, str(device))
        if key not in self._rope_cache:
            self._rope_cache[key] = rotary_tables(T, self.cfg.d_head, self.cfg.rope_base, device)
        return self._rope_cache[key]

    def forward(self, tokens: torch.Tensor, kv_patches: dict | None = None, relp: bool = False,
                return_resid: bool = False):
        h = _HookRunner(self.hooks)
        B, T = tokens.shape
        cos, sin = self._rope(T, tokens.device)
        fast = getattr(self, "fast", False) and not kv_patches and not relp and not self.hooks
        if fast:  # one-hot matmul: deterministic and fast weight gradient (no index_put backward)
            x = linear(F.one_hot(tokens.long(), self.cfg.vocab).to(self.W_E.dtype), self.W_E.T)
        else:
            x = self.W_E[tokens.long()]
        first = min(kv_patches["layers"]) if kv_patches else None
        for blk in self.blocks:
            kvp = None
            if kv_patches and blk.layer >= first:
                kvp = {"query": kv_patches["query"], "patch": kv_patches["layers"].get(blk.layer),
                       "base": (kv_patches.get("base") or {}).get(blk.layer)}
            x = blk(x, h, cos, sin, kvp, relp)
        r = h("resid_final", self.ln_f(x, h, "norm_scale.final", relp))
        logits = linear(r, self.W_U) if fast else r @ self.W_U.T
        return (logits, x) if return_resid else logits

    # ------------------------------------------------------------------ hook management
    def add_hook(self, name: str, fn):
        self.hooks.setdefault(name, []).append(fn)

    def clear_hooks(self):
        self.hooks.clear()

    def site_names(self) -> list[str]:
        names = []
        for l in range(self.cfg.n_layers):
            names += [f"resid_pre.{l}", f"norm_scale.attn.{l}", f"attn.q.{l}", f"attn.k.{l}",
                      f"attn.v.{l}", f"attn.pattern.{l}", f"attn.z.{l}", f"attn.head_out.{l}",
                      f"attn.out.{l}"]
            if self.cfg.has_mlp:
                names += [f"resid_mid.{l}", f"norm_scale.mlp.{l}", f"mlp.gate_pre.{l}", f"mlp.up.{l}",
                          f"mlp.act.{l}", f"mlp.out.{l}"]
            names.append(f"resid_post.{l}")
        return names + ["norm_scale.final", "resid_final"]

    def residual_sites(self) -> list[str]:
        """Ordered residual sites: resid_pre.0, (resid_mid.l), resid_post.l ..."""
        out = ["resid_pre.0"]
        for l in range(self.cfg.n_layers):
            if self.cfg.has_mlp:
                out.append(f"resid_mid.{l}")
            out.append(f"resid_post.{l}")
        return out


def next_token_loss(logits: torch.Tensor, tokens: torch.Tensor, reduction: str = "mean"):
    """Cross-entropy for positions 0..T-2 predicting tokens 1..T-1. BOS is never a target."""
    V = logits.shape[-1]
    return F.cross_entropy(logits[:, :-1].reshape(-1, V).float(), tokens[:, 1:].reshape(-1).long(),
                           reduction=reduction)


def token_probs(logits: torch.Tensor) -> torch.Tensor:
    """Model probabilities of the 3 real tokens (softmax over the full vocabulary, as in the loss)."""
    return logits.float().softmax(-1)[..., 1:]
