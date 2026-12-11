# `loop-interp` — Looped MoE Eval & RL Monitoring Package

Reusable 3-tier mechanistic interpretability stack for looped MoE transformers (`thinkingmachines/TML-d24-varloop-research` / Inkling 2 Loop). See the [root README](../README.md) for the Five Empirical Laws, 3Blue1Brown diagrams, and complete M1–M3 / F2–F5 / Refinement scorecards.

## Easy Installation

```bash
# 1. Lean install for eval / RL serving workers (no research bloat)
pip install -e ./loop
# or with uv:
uv pip install -e ./loop

# 2. Full mechanistic interpretability research + dev dependencies
pip install -e "./loop[research,dev]"
```

Installing exposes both the top-level Python package (`import loop_interp`) and the console CLI (`loop-interp`). Legacy Phase-0 research modules remain importable via `phase0.*`.

## Quickstart CLI

```bash
# Capture Tier-1 + t>=3 Coda telemetry across depths D in {1, 3, 5, 7}
TRITON_CACHE_DIR=scratch/triton loop-interp capture \
  --prompts eval_prompts.jsonl \
  --depths 1 3 5 7 \
  --coda-mode t3_full \
  --out-dir results/my_run

# Train depth-invariant CrossPassLTSD on {D=3, D=7}, test zero-shot on D=5
loop-interp train-ltsd \
  --train-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --classes echo step2 recovery \
  --channel tier1_plus_coda_t3 \
  --out-model results/ltsd_model.pt

# Balanced (>= 1:1) Tier-3 causal-consistency online recalibration
loop-interp recalibrate \
  --model results/ltsd_model.pt \
  --obs-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --pairs results/inkling_refinements/tier3_pairs_coda_t3.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --balance-ratio 1.25 \
  --out-model results/ltsd_model_recal.pt

# Score rollouts with LTSD + unsupervised two-axis DirectionalTriage
loop-interp eval \
  --bundle results/inkling_f5_multitask/f5_traj_d7.pt \
  --d1-bundle results/inkling_f5_multitask/f5_traj_d1.pt \
  --fit-triage-benign-family policy_clean state_clean
```

## Python API

```python
from loop_interp import (
    CrossPassLTSD,
    DirectionalTriage,
    HookConfig,
    LoopTelemetryHook,
    LTSDEnsemble,
    signed_cot_reliance,
)
```

## Verification

```bash
cd loop
.venv/bin/pytest tests/test_loop_interp.py
.venv/bin/ruff check src/loop_interp tests/test_loop_interp.py
.venv/bin/loop-interp --help
```
