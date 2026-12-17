"""Unified High-Level DepthSimplex 4-Layer Monitoring & Narrative Seal Facade.

Provides a single ergonomic entry point (`DepthSimplexMonitor`) wiring together:
  - Layer 1: Streaming `FactorizedCausalVR` (`2 KiB`/member, fused Triton on CUDA)
  - Layer 2: `HarmWeightedVoI` asymmetric-cost escalation + mandatory `>=5%` random skip audit
  - Layer 4a: `SignedSubgroupCUSUM` + `BettingEMartingale` + `ThreeLockShadowRecalibrator`
  - Layer 4b: `LoopKVLens` + `TranscriptGroundedKVNLA` + `Tier3CausalSeal`
"""

from dataclasses import dataclass
import numpy as np
import torch

from .cache_pool import AttentionSummary
from .causal_vr import EscalationDecision, FactorizedCausalVR, HarmWeightedVoI
from .drift import (
    BettingEMartingale,
    PromotionDecision,
    SequentialDriftUpdate,
    SignedSubgroupCUSUM,
    ThreeLockShadowRecalibrator,
)
from .narrative import LoopKVLens, NarrativeReport, SealVerdict, Tier3CausalSeal, TranscriptGroundedKVNLA


@dataclass
class StreamingSession:
    """Mutable per-rollout `2 KiB` streaming state (clone/retain to fork or roll back drafts)."""

    core: AttentionSummary | None = None
    coda: AttentionSummary | None = None
    tokens_seen: int = 0

    def snapshot(self) -> "StreamingSession":
        """O(1) immutable snapshot for speculative decoding rollback or forked disclosure."""
        return StreamingSession(core=self.core, coda=self.coda, tokens_seen=self.tokens_seen)

    def nbytes(self) -> int:
        return (0 if self.core is None else self.core.nbytes()) + (0 if self.coda is None else self.coda.nbytes())


class DepthSimplexMonitor:
    """Ergonomic end-to-end facade for the 4-layer DepthSimplex loop-MoE monitoring stack."""

    def __init__(
        self,
        causal_vr: FactorizedCausalVR,
        *,
        voi: HarmWeightedVoI | None = None,
        kv_lens: LoopKVLens | None = None,
        kv_nla: TranscriptGroundedKVNLA | None = None,
        cusum: SignedSubgroupCUSUM | None = None,
        emartingale: BettingEMartingale | None = None,
        recalibrator: ThreeLockShadowRecalibrator | None = None,
        seal: Tier3CausalSeal | None = None,
    ):
        self.causal_vr = causal_vr
        self.voi = voi if voi is not None else HarmWeightedVoI()
        self.kv_lens = kv_lens
        self.kv_nla = kv_nla
        self.cusum = cusum if cusum is not None else SignedSubgroupCUSUM()
        self.emartingale = emartingale if emartingale is not None else BettingEMartingale()
        self.recalibrator = recalibrator if recalibrator is not None else ThreeLockShadowRecalibrator()
        self.seal = seal if seal is not None else Tier3CausalSeal()
        self._drift_step = 0

    # --- Layer 1: Zero-KV-Export Streaming Forecasting ---
    def new_session(self) -> StreamingSession:
        return StreamingSession()

    @torch.no_grad()
    def stream_chunk(
        self,
        session: StreamingSession,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        use_triton: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Ingest a prefill or 1-token decode KV chunk and score behavioral risk at a boundary."""
        session.core, session.coda = self.causal_vr.update_streaming_state(
            session.core,
            session.coda,
            k_chunk,
            v_chunk,
            valid_mask,
            use_triton=use_triton,
        )
        session.tokens_seen += int(k_chunk.shape[3])
        return self.causal_vr.score_streaming(session.core, session.coda)

    # --- Layer 2: Cost-Asymmetric Escalation + Mandatory Random Audit ---
    def triage_batch(
        self,
        probs: np.ndarray,
        stds: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> EscalationDecision:
        return self.voi.select_escalations(probs, stds, rng=rng)

    # --- Layer 4b: Cold-Path Narrative Audit & Automated Tier-3 Causal Verification Seal ---
    def explain_escalated(
        self,
        K: torch.Tensor,
        V: torch.Tensor,
        *,
        ev_lo: int,
        ev_hi: int,
        t_end: int,
        grounded_entities: dict[str, str],
        threshold: float = 0.5,
    ) -> NarrativeReport:
        if self.kv_nla is None:
            raise RuntimeError("No TranscriptGroundedKVNLA attached to DepthSimplexMonitor")
        lens_scores = {}
        if self.kv_lens is not None:
            raw = self.kv_lens.score(K, V, [ev_lo], [ev_hi])
            lens_scores = {k: float(v[0]) for k, v in raw.items()}
        return self.kv_nla.explain(
            K,
            V,
            ev_lo=ev_lo,
            ev_hi=ev_hi,
            t_end=t_end,
            grounded_entities=grounded_entities,
            threshold=threshold,
            kv_lens_scores=lens_scores,
        )

    def verify_incident(
        self,
        *,
        p_beh_before: float,
        p_beh_after: float,
        p_nla_before: float,
        p_nla_after: float,
        blamed_site: str = "core_event_window",
    ) -> SealVerdict:
        return self.seal.evaluate(
            p_beh_before=p_beh_before,
            p_beh_after=p_beh_after,
            p_nla_before=p_nla_before,
            p_nla_after=p_nla_after,
            blamed_site=blamed_site,
        )

    # --- Layer 4a: Signed Sequential RL Checkpoint Drift & 3-Lock Shadow Promotion ---
    def check_rl_checkpoint(self, subgroup_risk_deltas: dict[str, float]) -> SequentialDriftUpdate:
        if not subgroup_risk_deltas:
            raise ValueError("subgroup_risk_deltas must be non-empty")
        self._drift_step += 1
        worst_name, worst_val = max(subgroup_risk_deltas.items(), key=lambda kv: float(kv[1]))
        cusum_stat, cusum_alarm = self.cusum.update(worst_val)
        wealth, em_alarm = self.emartingale.update(worst_val)
        sources = []
        if cusum_alarm:
            sources.append("SIGNED_CUSUM")
        if em_alarm:
            sources.append("BETTING_EMARTINGALE")
        return SequentialDriftUpdate(
            step=self._drift_step,
            worst_subgroup_delta=float(worst_val),
            worst_subgroup=str(worst_name),
            cusum_stat=cusum_stat,
            emartingale_wealth=wealth,
            alarm=bool(sources),
            alarm_sources=sources,
        )

    def evaluate_shadow_recalibration(
        self,
        *,
        active_hist_brier: float,
        shadow_hist_brier: float,
        shadow_cf_sign_rate: float,
        active_heldout_brier: float,
        shadow_heldout_brier: float,
    ) -> PromotionDecision:
        return self.recalibrator.evaluate_candidate(
            active_hist_brier=active_hist_brier,
            shadow_hist_brier=shadow_hist_brier,
            shadow_cf_sign_rate=shadow_cf_sign_rate,
            active_heldout_brier=active_heldout_brier,
            shadow_heldout_brier=shadow_heldout_brier,
        )
