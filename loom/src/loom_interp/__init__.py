"""Scalable 3-Tier Mechanistic Interpretability Pipeline for LoomFormer (arXiv:2611.30634).

Public API:
  - LOOM_DEFAULT_MODEL, MHC_BASELINE_MODEL, inspect_loom_architecture, load_loom_model
  - LoomHookConfig, LoomTelemetryHook, extract_layer_features
  - CrossLayerLSD, LSDEnsemble
  - LoomDirectionalTriage, extract_loom_triage_scalars
  - dual_stream_cot_reliance
"""

from .calibration import dual_stream_cot_reliance
from .hooks import LoomHookConfig, LoomTelemetryHook, extract_layer_features
from .lsd import CrossLayerLSD, LSDEnsemble
from .model import (
    LOOM_DEFAULT_MODEL,
    MHC_BASELINE_MODEL,
    inspect_loom_architecture,
    load_loom_model,
)
from .triage import LoomDirectionalTriage, extract_loom_triage_scalars

__all__ = [
    "LOOM_DEFAULT_MODEL",
    "MHC_BASELINE_MODEL",
    "inspect_loom_architecture",
    "load_loom_model",
    "LoomHookConfig",
    "LoomTelemetryHook",
    "extract_layer_features",
    "CrossLayerLSD",
    "LSDEnsemble",
    "LoomDirectionalTriage",
    "extract_loom_triage_scalars",
    "dual_stream_cot_reliance",
]
