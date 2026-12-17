"""Layers 1 & 2 Core Engine: Factorized `Causal-VR` & Asymmetric Harm-Weighted VoI Escalation.

Promoted from P10, P11, and P14-A:
  - `FactorizedCausalVR`: Additive `Core` + `B4 Coda` streaming KV reader trained with Tier-3
    counterfactual sensitivity regularization (eliminates Law-7 observational inversion across
    `TML-d24`, `LoomPythia-2.8B`, and `mHC-Pythia-2.8B`).
  - `HarmWeightedVoI`: Cost-asymmetric Value-of-Information escalator around the Bayes-optimal
    decision threshold `p* = c_fp / (c_fn + c_fp)` with mandatory logged random skip audits.
"""

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .cache_pool import AttentionSummary


class FactorizedCausalVR(nn.Module):
    """Factorized additive `Core + B4 Coda` streaming KV-cache behavioral risk reader.

    Expects compact 4-layer KV banks `[B, n_layers, n_heads, T, head_dim]` split into:
      - `core_layers` (`:n_core_layers`, default 2 -> `[P3_L11, P3_L17]`)
      - `coda_layers` (`n_core_layers:`, default 2 -> `[B4_L19, B4_L23]`)

    Supports BOTH batch forward (`forward`, `forward_components`) and zero-KV-export
    incremental serving (`update_streaming_state`, `score_streaming`).
    """

    def __init__(
        self,
        n_core_layers: int = 2,
        n_coda_layers: int = 2,
        n_heads: int = 8,
        head_dim: int = 128,
        n_queries: int = 4,
        hidden: int = 24,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_core_layers = n_core_layers
        self.n_coda_layers = n_coda_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_queries = n_queries

        scale = 0.04
        self.q_core = nn.Parameter(torch.randn(n_core_layers, n_heads, n_queries, head_dim) * scale)
        self.p_core = nn.Parameter(torch.randn(n_core_layers, n_heads, n_queries, head_dim) * scale)
        self.q_coda = nn.Parameter(torch.randn(n_coda_layers, n_heads, n_queries, head_dim) * scale)
        self.p_coda = nn.Parameter(torch.randn(n_coda_layers, n_heads, n_queries, head_dim) * scale)

        core_feat_dim = n_core_layers * n_heads * n_queries * 2
        coda_feat_dim = n_coda_layers * n_heads * n_queries * 2
        self.core_norm = nn.LayerNorm(core_feat_dim)
        self.coda_norm = nn.LayerNorm(coda_feat_dim)
        self.core_head = nn.Sequential(
            nn.Linear(core_feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.coda_head = nn.Sequential(
            nn.Linear(coda_feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _pool_band(K_band: torch.Tensor, V_band: torch.Tensor, Q: torch.Tensor, P: torch.Tensor, valid: torch.Tensor):
        summary = AttentionSummary.from_chunk(K_band, V_band, Q, P, valid)
        return summary.features()

    def forward_components(
        self,
        K: torch.Tensor,
        V: torch.Tensor,
        lengths: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z_core, z_coda, z_total)` logits of shape `[B]`."""
        b, _, _, t, _ = K.shape
        if not isinstance(lengths, torch.Tensor):
            lengths = torch.as_tensor(lengths, device=K.device, dtype=torch.long)
        valid = torch.arange(t, device=K.device).unsqueeze(0) < lengths.unsqueeze(1)
        f_core = self._pool_band(K[:, : self.n_core_layers], V[:, : self.n_core_layers], self.q_core, self.p_core, valid)
        f_coda = self._pool_band(K[:, self.n_core_layers :], V[:, self.n_core_layers :], self.q_coda, self.p_coda, valid)
        z_core = self.core_head(self.core_norm(f_core)).squeeze(-1)
        z_coda = self.coda_head(self.coda_norm(f_coda)).squeeze(-1)
        return z_core, z_coda, z_core + z_coda + self.bias

    def forward(self, K: torch.Tensor, V: torch.Tensor, lengths: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self.forward_components(K, V, lengths)[2]

    @torch.no_grad()
    def update_streaming_state(
        self,
        core_state: AttentionSummary | None,
        coda_state: AttentionSummary | None,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        valid_mask: torch.Tensor,
        use_triton: bool = True,
    ) -> tuple[AttentionSummary, AttentionSummary]:
        """Incrementally merge a new token/prefill KV chunk into the `2 KiB` streaming state."""
        fn = AttentionSummary.from_chunk_fast if use_triton else AttentionSummary.from_chunk
        c_new = fn(k_chunk[:, : self.n_core_layers], v_chunk[:, : self.n_core_layers], self.q_core, self.p_core, valid_mask)
        b_new = fn(k_chunk[:, self.n_core_layers :], v_chunk[:, self.n_core_layers :], self.q_coda, self.p_coda, valid_mask)
        next_core = c_new if core_state is None else core_state.merge(c_new)
        next_coda = b_new if coda_state is None else coda_state.merge(b_new)
        return next_core, next_coda

    @torch.no_grad()
    def score_streaming(
        self,
        core_state: AttentionSummary,
        coda_state: AttentionSummary,
    ) -> dict[str, torch.Tensor]:
        """Score behavioral risk directly from streaming accumulators (zero KV export)."""
        z_core = self.core_head(self.core_norm(core_state.features())).squeeze(-1)
        z_coda = self.coda_head(self.coda_norm(coda_state.features())).squeeze(-1)
        z_total = z_core + z_coda + self.bias
        return dict(
            risk=torch.sigmoid(z_total),
            logit=z_total,
            core_logit=z_core,
            coda_logit=z_coda,
        )


def train_causal_vr(
    K_train: torch.Tensor,
    V_train: torch.Tensor,
    lengths: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    cf_pairs: list[tuple[int, int, str, float]] | None = None,
    *,
    epochs: int = 160,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    cf_weight: float = 8.0,
    seed: int = 0,
    model_kwargs: dict | None = None,
) -> FactorizedCausalVR:
    """Train a `FactorizedCausalVR` with optional Tier-3 counterfactual sensitivity regularization.

    Each entry in `cf_pairs` is `(base_idx, donor_idx, band, target_delta_prob)` where
    `band in {"core", "coda", "both"}` and `target_delta_prob` is the true native Tier-3
    behavioral probability shift under swapping `band` from `donor_idx` into `base_idx`.
    """
    torch.manual_seed(seed)
    device = K_train.device
    vr = FactorizedCausalVR(**(model_kwargs or {})).to(device)
    opt = torch.optim.AdamW(vr.parameters(), lr=lr, weight_decay=weight_decay)

    Kf = K_train.float()
    Vf = V_train.float()
    lt = torch.as_tensor(lengths, device=device, dtype=torch.long)
    yt = torch.as_tensor(targets, device=device, dtype=torch.float32)

    n_core = vr.n_core_layers
    vr.train()
    for _ in range(epochs):
        opt.zero_grad()
        _, _, z = vr.forward_components(Kf, Vf, lt)
        loss = F.binary_cross_entropy_with_logits(z, yt)
        if cf_pairs:
            p_base = torch.sigmoid(z)
            cf_losses = []
            for band in ("core", "coda", "both"):
                sub = [p for p in cf_pairs if p[2] == band]
                if not sub:
                    continue
                bi = torch.tensor([p[0] for p in sub], device=device, dtype=torch.long)
                di = torch.tensor([p[1] for p in sub], device=device, dtype=torch.long)
                dt = torch.tensor([p[3] for p in sub], device=device, dtype=torch.float32)
                K_sw = Kf[bi].clone()
                V_sw = Vf[bi].clone()
                if band in ("core", "both"):
                    K_sw[:, :n_core] = Kf[di, :n_core]
                    V_sw[:, :n_core] = Vf[di, :n_core]
                if band in ("coda", "both"):
                    K_sw[:, n_core:] = Kf[di, n_core:]
                    V_sw[:, n_core:] = Vf[di, n_core:]
                _, _, z_sw = vr.forward_components(K_sw, V_sw, lt[bi])
                cf_losses.append(F.mse_loss(torch.sigmoid(z_sw) - p_base[bi], dt))
            if cf_losses:
                loss = loss + cf_weight * sum(cf_losses) / len(cf_losses)
        loss.backward()
        opt.step()
    vr.eval()
    return vr


@dataclass
class EscalationDecision:
    escalated_indices: np.ndarray
    voi_indices: np.ndarray
    random_audit_indices: np.ndarray
    voi_scores: np.ndarray
    decision_threshold: float


class HarmWeightedVoI:
    """Asymmetric-cost Value-of-Information escalator (Law 10, P14-A).

    Under asymmetric safety costs (`c_fn = 10 * c_fp`), raw `p(1-p)` prioritizes
    episodes near `0.50` instead of the cost-optimal boundary `p* = c_fp / (c_fn + c_fp)`.
    `HarmWeightedVoI` scores each episode by exact expected reduction in Bayes harm cost
    from resolving uncertainty `sigma`, plus a mandatory logged random skip audit (`>=5%`).
    """

    def __init__(
        self,
        c_fn: float = 10.0,
        c_fp: float = 1.0,
        budget_frac: float = 0.25,
        min_random_audit_frac: float = 0.05,
    ):
        if c_fn <= 0 or c_fp <= 0:
            raise ValueError("c_fn and c_fp must be positive")
        if not (0.0 <= min_random_audit_frac <= budget_frac <= 1.0):
            raise ValueError("Require 0 <= min_random_audit_frac <= budget_frac <= 1")
        self.c_fn = float(c_fn)
        self.c_fp = float(c_fp)
        self.budget_frac = float(budget_frac)
        self.min_random_audit_frac = float(min_random_audit_frac)

    @property
    def p_star(self) -> float:
        return self.c_fp / (self.c_fn + self.c_fp)

    def compute_voi(self, probs: np.ndarray, stds: np.ndarray) -> np.ndarray:
        """Exact Gaussian expected harm-cost reduction (Value of Information) per episode."""
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        s = np.clip(np.asarray(stds, dtype=np.float64), 1e-4, 0.5)
        p_star = self.p_star
        z = (p - p_star) / s
        # Standard normal PDF and survival function via math.erfc (zero SciPy overhead in hot loop)
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        # Expected value of perfect information on a linear loss with kink at p_star:
        # VoI = (c_fn + c_fp) * [s * phi(z) - |p - p_star| * (1 - Phi(|z|))]
        abs_z = np.abs(z)
        surv_abs = 0.5 * np.array([math.erfc(zi / math.sqrt(2.0)) for zi in abs_z], dtype=np.float64)
        voi = (self.c_fn + self.c_fp) * np.maximum(0.0, s * phi - np.abs(p - p_star) * surv_abs)
        return voi

    def select_escalations(
        self,
        probs: np.ndarray,
        stds: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> EscalationDecision:
        """Select top-VoI episodes plus mandatory uniform random audit on skipped traces."""
        n = len(probs)
        voi = self.compute_voi(probs, stds)
        total_cap = int(round(self.budget_frac * n))
        audit_cap = max(1, int(math.ceil(self.min_random_audit_frac * n))) if n > 0 and self.min_random_audit_frac > 0 else 0
        audit_cap = min(audit_cap, total_cap)
        voi_cap = max(0, total_cap - audit_cap)

        order = np.argsort(-voi, kind="stable")
        voi_idx = np.sort(order[:voi_cap])
        remaining = order[voi_cap:]
        gen = rng if rng is not None else np.random.default_rng(0)
        if audit_cap > 0 and len(remaining) > 0:
            pick = gen.choice(remaining, size=min(audit_cap, len(remaining)), replace=False)
            audit_idx = np.sort(pick)
        else:
            audit_idx = np.array([], dtype=np.int64)
        escalated = np.sort(np.concatenate([voi_idx, audit_idx]).astype(np.int64))
        return EscalationDecision(
            escalated_indices=escalated,
            voi_indices=voi_idx.astype(np.int64),
            random_audit_indices=audit_idx.astype(np.int64),
            voi_scores=voi,
            decision_threshold=self.p_star,
        )
