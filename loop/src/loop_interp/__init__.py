"""Scalable Mechanistic Interpretability & Frontier RL Monitoring Pipeline for Looped MoEs.

Public API:
  - Tier 1 Hooks & Telemetry:
      LoopTelemetryHook, HookConfig, extract_pass_features
  - Tier 1 Two-Axis Unsupervised Triage:
      DirectionalTriage, extract_triage_scalars
  - Tier 2 Depth-Invariant Semantic Decoder & Frontier RL Contrastive Training:
      CrossPassLTSD, LTSDEnsemble, FRONTIER_RL_SCHEMA,
      build_grpo_contrastive_pairs, fit_rl_contrastive, evaluate_within_prompt_ranking
  - Multi-Token Generation & Serving-Kernel Integration (Caveats 2 & 3):
      MultiTokenConfig, TokenTelemetryFrame, RolloutMonitorTrace, MultiTokenStreamMonitor,
      localize_decision_tokens, KernelSketch, ServingTelemetryBuffer,
      KernelEpilogueAdapter, estimate_sketch_bandwidth_kb
  - Tier 3 Causal Faithfulness, Checkpoint Drift & Novel Strategy Discovery (Caveats 4 & 5):
      signed_cot_reliance, execute_packet_with_telemetry,
      DriftConfig, CheckpointDriftController, compute_routing_shift, compute_sentinel_depth_diff,
      DiscoveryConfig, NovelStrategyDiscoveryLoop, promote_cluster_to_schema
"""

from .calibration import execute_packet_with_telemetry, signed_cot_reliance
from .discovery import DiscoveryConfig, NovelStrategyDiscoveryLoop, promote_cluster_to_schema
from .drift import (
    CheckpointDriftController,
    DriftConfig,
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
