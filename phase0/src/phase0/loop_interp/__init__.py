"""Scalable Mechanistic Interpretability Pipeline for Looped Frontier MoE Transformers.

Public API:
  - LoopTelemetryHook, HookConfig, extract_pass_features  (Tier 1 + t>=3 Coda hooks)
  - CrossPassLTSD, LTSDEnsemble                           (Tier 2 depth-invariant semantic decoder)
  - DirectionalTriage, extract_triage_scalars             (Tier 1 two-axis anomaly triage)
  - signed_cot_reliance, execute_packet_with_telemetry    (Tier 3 causal calibration & faithfulness anchor)
"""

from .calibration import execute_packet_with_telemetry, signed_cot_reliance
from .hooks import HookConfig, LoopTelemetryHook, extract_pass_features
from .ltsd import CrossPassLTSD, LTSDEnsemble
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
]
