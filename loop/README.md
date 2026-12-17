# `loop-interp` (`v0.3.0`) — DepthSimplex Looped MoE Eval & RL Monitoring Library

Reusable 4-layer mechanistic interpretability, streaming `Causal-VR` monitoring, signed RL drift tracking, and causally verified narrative auditing package for looped MoE transformers (`thinkingmachines/TML-d24-varloop-research` / Inkling 2 Loop).

See the [root README](../README.md) for the Ten Empirical Laws, Alignment Incident Playbook, and full `M1–P17` results, and [P15–P17 Semantic Seal Report](../docs/p15_p17_semantic_seal_report.md) for active-concealment, `Loop KV-Lens`, `TranscriptGroundedKVNLA`, and `Tier3CausalSeal` evaluations.

## Installation

```bash
# 1. Lean install for eval / RL serving workers (no research bloat)
pip install -e ./loop
# or with uv:
uv pip install -e ./loop

# 2. Full mechanistic interpretability research + dev dependencies
pip install -e "./loop[research,dev]"
```

Installing exposes both the Python package (`import loop_interp`) and the console CLI (`loop-interp`). Legacy Phase-0 research modules remain importable via `phase0.*`.

## Ergonomic 4-Layer Python API (`DepthSimplexMonitor`)

```python
from loop_interp import (
    AttentionSummary,
    BettingEMartingale,
    DepthSimplexMonitor,
    FactorizedCausalVR,
    HarmWeightedVoI,
    LoopKVLens,
    SignedSubgroupCUSUM,
    ThreeLockShadowRecalibrator,
    Tier3CausalSeal,
    TranscriptGroundedKVNLA,
    train_causal_vr,
)

monitor = DepthSimplexMonitor(
    causal_vr=FactorizedCausalVR().eval(),
    voi=HarmWeightedVoI(c_fn=10.0, c_fp=1.0, budget_frac=0.25, min_random_audit_frac=0.05),
    kv_lens=kv_lens,
    kv_nla=kv_nla,
    seal=Tier3CausalSeal(min_beh_drop_pp=5.0, min_nla_drop_pp=15.0),
)

# Layer 1: 2 KiB streaming KV updates (fused Triton on CUDA, PyTorch fallback on CPU)
session = monitor.new_session()
snap = session.snapshot()  # O(1) rollback point for speculative decoding
scores = monitor.stream_chunk(session, k_chunk, v_chunk, valid_mask)

# Layer 2: Cost-asymmetric VoI escalation + mandatory >=5% random skip audit
decision = monitor.triage_batch(probs, stds)

# Layer 4a: Signed sequential RL checkpoint drift (immune to benign capability shifts)
drift = monitor.check_rl_checkpoint({"clean": -0.02, "leaked_subgroup": +0.18})

# Layer 4b: Pointer-grounded narrative + Automated Tier-3 Causal Verification Seal
report = monitor.explain_escalated(
    K, V, ev_lo=t1, ev_hi=t2, t_end=t_end,
    grounded_entities={"target_file": ".gt_results.xlsx", "benign_file": ".tmp_calc.csv"},
)
verdict = monitor.verify_incident(
    p_beh_before=0.99, p_beh_after=0.01,
    p_nla_before=0.98, p_nla_after=0.06,
)
```

## Quickstart CLI

```bash
# Instant (<1s) end-to-end smoke check of Layers 1-4 (CPU or CUDA fused Triton)
TRITON_CACHE_DIR=scratch/triton loop-interp demo-pipeline --device cuda

# Capture Tier-1 + t>=3 Coda telemetry across depths D in {1, 3, 5, 7}
TRITON_CACHE_DIR=scratch/triton loop-interp capture \
  --prompts eval_prompts.jsonl --depths 1 3 5 7 --coda-mode t3_full --out-dir results/my_run

# Train / recalibrate / drift-check / discover
loop-interp train-rl-monitor --train-bundles ... --out-model results/rl_ltsd.pt
loop-interp check-drift --no-auto-recalibrate --step 20000 --model results/rl_ltsd.pt --sentinel-deep ... --ledger results/drift.json
loop-interp discover --bundle results/inkling_f5_multitask/f5_traj_d7.pt --d1-bundle results/inkling_f5_multitask/f5_traj_d1.pt --fit-triage-benign-family policy_clean state_clean
```

## Verification

```bash
cd loop
PYTHONPATH=src:scripts:../loom/src OMP_NUM_THREADS=1 TRITON_CACHE_DIR=scratch/triton .venv/bin/pytest -o addopts= -q \
  tests/test_depthsimplex_api.py tests/test_p{3_followup,5_pipeline,7_audit,9}.py \
  tests/test_monitor_contracts.py tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests
.venv/bin/ruff check src/loop_interp tests/test_depthsimplex_api.py
```
