"""Phase 0: exact belief geometry, instrumented transformers, causal analysis toolkit."""
from . import determinism as determinism  # noqa: F401  (must run before any torch work)

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SCRATCH = ROOT / "scratch"
CONF = ROOT / "conf"
PREREG = ROOT / "prereg"
REGISTRY = ROOT / "registry"
