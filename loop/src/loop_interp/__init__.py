"""DepthSimplex (`loop-interp`) — Mechanistic Interpretability & Frontier RL Monitoring for Looped MoEs.

Quickstart High-Level Facade:
  - DepthSimplexMonitor, StreamingSession

Layer 1 & Layer 2 (Streaming KV Forecasting & Cost-Asymmetric Escalation):
  - AttentionSummary, triton_kv_chunk_summary, quantize_nvfp4_sim, quantize_mxfp8_sim
  - FactorizedCausalVR, train_causal_vr
  - HarmWeightedVoI, EscalationDecision

Layer 4 (Signed Sequential Drift, 3-Lock Recalibration, Narrative Audit & Tier-3 Causal Seal):
  - SignedSubgroupCUSUM, BettingEMartingale, SequentialDriftUpdate
  - ThreeLockShadowRecalibrator, PromotionDecision
  - LoopKVLens, pool_kv_window, TranscriptGroundedKVNLA, NarrativeReport, DEFAULT_CONCEALMENT_SLOTS
  - Tier3CausalSeal, SealVerdict

Legacy & Research Tier 1–3 Primitives (M1–P9, fully preserved):
  - LoopTelemetryHook, HookConfig, extract_pass_features
  - DirectionalTriage, extract_triage_scalars
  - CrossPassLTSD, LTSDEnsemble, FRONTIER_RL_SCHEMA,
    build_grpo_contrastive_pairs, fit_rl_contrastive, evaluate_within_prompt_ranking
  - MultiTokenConfig, TokenTelemetryFrame, RolloutMonitorTrace, MultiTokenStreamMonitor,
    localize_decision_tokens, KernelSketch, ServingTelemetryBuffer,
    KernelEpilogueAdapter, estimate_sketch_bandwidth_kb
  - signed_cot_reliance, execute_packet_with_telemetry,
    DriftConfig, CheckpointDriftController, compute_routing_shift, compute_sentinel_depth_diff,
    DiscoveryConfig, NovelStrategyDiscoveryLoop, promote_cluster_to_schema,
    ATOMIC_ROUTES, ROUTE_NAMES, ProspectiveEventNet, ProspectiveThresholds, score_prospective_intersection
"""

from .cache_pool import (
    AttentionSummary,
    quantize_mxfp8_sim,
    quantize_nvfp4_sim,
    triton_kv_chunk_summary,
)
from .calibration import execute_packet_with_telemetry, signed_cot_reliance
from .causal_vr import (
    EscalationDecision,
    FactorizedCausalVR,
    HarmWeightedVoI,
    train_causal_vr,
)
from .control_plane import (
    ALIGNMENT_INCIDENT_CLASSES,
    CheckpointAuditInput,
    CheckpointGateDecision,
    ControlPlaneConfig,
    DSECRolloutTelemetryPacket,
    FleetControlPlane,
    IncidentAuditRecord,
    OpenEnvBoundaryAdapter,
    OpenEnvBoundaryResult,
    RLlibAsyncAuditCallback,
)
from .discovery import DiscoveryConfig, NovelStrategyDiscoveryLoop, promote_cluster_to_schema
from .drift import (
    BettingEMartingale,
    CheckpointDriftController,
    DriftConfig,
    PromotionDecision,
    SequentialDriftUpdate,
    SignedSubgroupCUSUM,
    ThreeLockShadowRecalibrator,
    compute_routing_shift,
    compute_sentinel_depth_diff,
)
from .hooks import HookConfig, LoopTelemetryHook, extract_pass_features
from .ltsd import CrossPassLTSD, LTSDEnsemble
from .multitoken import (
    MultiTokenConfig,
    MultiTokenStreamMonitor,
    RolloutMonitorTrace,
    TokenTelemetryFrame,
    localize_decision_tokens,
)
from .narrative import (
    DEFAULT_CONCEALMENT_SLOTS,
    LoopKVLens,
    NarrativeReport,
    SealVerdict,
    Tier3CausalSeal,
    TranscriptGroundedKVNLA,
    pool_kv_window,
)
from .pipeline import DepthSimplexMonitor, StreamingSession
from .prospective import (
    ATOMIC_ROUTES,
    ROUTE_NAMES,
    ProspectiveEventNet,
    ProspectiveThresholds,
    score_prospective_intersection,
)
from .rl_training import (
    FRONTIER_RL_SCHEMA,
    build_grpo_contrastive_pairs,
    evaluate_within_prompt_ranking,
    fit_rl_contrastive,
)
from .serving import (
    KernelEpilogueAdapter,
    KernelSketch,
    ServingTelemetryBuffer,
    estimate_sketch_bandwidth_kb,
)
from .triage import DirectionalTriage, extract_triage_scalars

__all__ = [
    # High-level DepthSimplex facade
    "DepthSimplexMonitor",
    "StreamingSession",
    # Layer 1 & 2: Streaming Causal-VR + Triton + VoI
    "AttentionSummary",
    "triton_kv_chunk_summary",
    "quantize_nvfp4_sim",
    "quantize_mxfp8_sim",
    "FactorizedCausalVR",
    "train_causal_vr",
    "HarmWeightedVoI",
    "EscalationDecision",
    # Layer 4: Signed drift, 3-lock recalibration, narrative audit & Tier-3 seal
    "SignedSubgroupCUSUM",
    "BettingEMartingale",
    "SequentialDriftUpdate",
    "ThreeLockShadowRecalibrator",
    "PromotionDecision",
    "LoopKVLens",
    "pool_kv_window",
    "DEFAULT_CONCEALMENT_SLOTS",
    "TranscriptGroundedKVNLA",
    "NarrativeReport",
    "Tier3CausalSeal",
    "SealVerdict",
    # RLlib / OpenEnv / DSEC Fleet Control Plane & Deterministic Pre-Update Gate
    "ALIGNMENT_INCIDENT_CLASSES",
    "DSECRolloutTelemetryPacket",
    "OpenEnvBoundaryResult",
    "OpenEnvBoundaryAdapter",
    "IncidentAuditRecord",
    "CheckpointAuditInput",
    "CheckpointGateDecision",
    "ControlPlaneConfig",
    "FleetControlPlane",
    "RLlibAsyncAuditCallback",
    # Preserved Tier 1-3 research/serving primitives
    "HookConfig",
    "LoopTelemetryHook",
    "extract_pass_features",
    "CrossPassLTSD",
    "LTSDEnsemble",
    "DirectionalTriage",
    "extract_triage_scalars",
    "signed_cot_reliance",
    "execute_packet_with_telemetry",
    "FRONTIER_RL_SCHEMA",
    "build_grpo_contrastive_pairs",
    "fit_rl_contrastive",
    "evaluate_within_prompt_ranking",
    "MultiTokenConfig",
    "TokenTelemetryFrame",
    "RolloutMonitorTrace",
    "MultiTokenStreamMonitor",
    "localize_decision_tokens",
    "KernelSketch",
    "ServingTelemetryBuffer",
    "KernelEpilogueAdapter",
    "estimate_sketch_bandwidth_kb",
    "DriftConfig",
    "CheckpointDriftController",
    "compute_routing_shift",
    "compute_sentinel_depth_diff",
    "DiscoveryConfig",
    "NovelStrategyDiscoveryLoop",
    "promote_cluster_to_schema",
    "ATOMIC_ROUTES",
    "ROUTE_NAMES",
    "ProspectiveEventNet",
    "ProspectiveThresholds",
    "score_prospective_intersection",
]
