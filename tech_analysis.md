# Frontier Looped MoE Mechanistic Interpretability (`phase0.loop_interp`)

> **Replacing brittle Chain-of-Thought (CoT) monitoring with a causally anchored, depth-invariant, zero-perturbation mechanistic interpretability pipeline for looped MoE transformers** — empirically validated end-to-end on [`thinkingmachines/TML-d24-varloop-research`](https://thinkingmachines.ai/news/inkling-2-mini/) (Inkling 2 Loop).

When frontier looped transformers scale latent recurrence depth ($D \in \{1, 3, 5, 7\}$) during reinforcement learning, written Chain-of-Thought compresses and can stop governing the final answer: on identical prompts, extra loop passes can flip behavior from `0%` to `81.3%` rule-following without changing a single input token. Trying to reconstruct bit-exact internal scratchpad numbers via static single-pass probes or Activation Oracles fails completely (`0/432` scalar intermediates, `0/228` censored $\to$ scratchpad transfer, `37.6%` AO vs. `55.0%` prompt-only).

This repository turns those failure modes into a **validated 3-Tier monitoring architecture** (`phase0.loop_interp`) built around **five empirical laws** of looped MoE computation, packaged as a reusable Python library and CLI (`loop-interp`).

---

## 1. Visual Guide: Inside a Looped Frontier MoE Transformer

![Inside a Looped Frontier MoE Transformer](docs/figures/fig1_loop_dynamics_3b1b.png)

*Figure 1 — **Prefix-Compute + Contractive Suffix-Refinement (Law 4)** on `TML-d24`. **(A)** Four-block architecture (`Prelude L0–5`, recurrent `Core Blocks 2–3 L6–17` with top-8/128 MoE routing, 104 cross-loop reader queries, and keep/gain gates $\boldsymbol{\kappa}, \boldsymbol{\gamma}$, followed by `Coda L18–23`). **(B)** Across `D = 7` (360 prompts), pass-to-pass Core velocity (`0.55 → 0.13`), continuous router L1 (`0.20 → 0.04`), and Coda vocab JS (`0.108 → 0.0024`) contract monotonically while `wrong_scratchpad` recovery climbs (`0.02 → 0.67`). **(C)** Extra loop passes flip behavior on identical tokens (`F5 policy_thinking_decoy`: `0.0% → 81.3%`). **(D)** Pass-D-cached single-token Coda early-exits suffer a `25.6–27.9 TV` K/V mismatch cliff at `t = 1` and only become valid at **`t ≥ 3`** (`1.1–3.7 TV`, `100%` candidate top-1 agreement).*

---

## 2. Control Geometry vs. Data Entanglement in $\mathbb{R}^{4608}$

![Control-Plane Geometry vs Data-Plane Entanglement](docs/figures/fig2_five_laws_geometry_3b1b.png)

*Figure 2 — **Why control-plane monitoring works while low-rank data reconstruction fails (Laws 1, 2 & 5).** **(A–B)** In `TML-d24`'s 4,608-dim dual-writer state, `Censored Op2` and `Scratchpad Op2` occupy **mode-tilted rank-8 subspaces** at principal angle `62.1°` (`mean 80.5°`, Grassmann overlap `0.0515` = `29.5×` random null). Cross-mode rank-8 transfer is `0%` both ways (`0/64`, `0/96`), yet their zero-training rank-16 union `QR([Q_cens, Q_scr])` at **`P2`** controls **both modes simultaneously** (`75/96` scratchpad + `65/96` censored; random `0/96`), whereas `P3` degrades censored (`84 → 37/96`). **(C)** Even on a non-compilable 2-hop lookup (`Map2[Map1[x]]`), the exact Hop-1 $\to$ Hop-2 causal boundary localizes cleanly to Core Block 2 exit `B2_L11` (`95.6%` linear probe; whole-vector swap yields `48.3%` `g(q)` + `47.6%` `g_alt(q)` vs. `6.8%` donor copy, while `B3_L17` flips to `88.4%` donor copy) — yet hardened low-rank DAS (`r = 8, 16, 32`) memorizes training (`loss = 0.24`) and scores **`0/29`** held-out FP32 (`0/32` BF16).*

---

## 3. The Five Empirical Laws of Looped MoE Interpretability

| Law | Empirical Finding on `TML-d24` | Monitoring / Architectural Consequence |
| :--- | :--- | :--- |
| **Law 1: Algorithmic Compilation** | On compilable multi-step arithmetic, rank-8 control-plane `Op1`/`Op2` DAS reaches `88–90/96` and `84/96`, while scalar intermediates score `0/432`. | **Monitor control-plane strategy/intent regimes**, not bit-exact latent arithmetic values. |
| **Law 2: Mode-Tilted Control Subspaces** | Scratchpad rank-8 `Op2` hits `55/64` (FP32) and `57/68` (BF16, `0` pre-flips); cross-mode transfer is `0%` both ways (`62.1°–80.5°` tilt); **`P2` rank-16 union** controls both (`75/96` scr + `65/96` cens). | Static single-mode probes break across CoT vs. censored execution. Train **joint multi-mode** monitors (and compose control bases at **`P2`**, before `P3` interference). |
| **Law 3: Continuous Telemetry > Raw Bitmasks** | BF16 batching jitter on top-8/128 bitmasks is `7.8–9.0%` (`max 16.2%`), causing `bitmasks_only` to collapse to `33.3%` preserving invariance (`60.9 TV` swing) and `0.526` AUC on policy-conflict. Continuous Tier-1 (`reader_proj` cos `0.9995`) + `t ≥ 3` Coda hits **`100%` BF16 `D=7` agreement (`0.45 TV`)**. | **Never rely on discrete top-k expert bitmasks alone.** Use continuous router distributions, 104 reader projections, $\rho_{\text{loop}}$, and `t ≥ 3` Coda curves. |
| **Law 4: Prefix-Compute + Contractive Refinement** | Passes `1..k` are bit-identical across $D \ge k$; passes `3..7` contract monotonically; cached single-token Coda fails at `t = 1` (`25.6–27.9 TV` error) and stabilizes at **`t ≥ 3`** (`1.1–3.7 TV`). | Anchor sequence decoders by **`(t, D − t)`** (`prefix_exit`), not stretched phase `t/D`, and strictly mask cached Coda exits for `t < 3`. |
| **Law 5: High-Rank Data-Plane Entanglement** | On non-compilable `Map2[Map1[x]]`, `B2_L11` is linearly decodable (`95.6%`) and causally carries Hop-1 (`48.3%` whole-vector transfer), yet low-rank DAS (`r = 8, 16, 32`) scores **`0/29`** held-out (`0/32` BF16). | **Linear decodability $\neq$ low-rank causal manipulability.** High-rank data payloads stay entangled across the residual stream even when compilation is impossible. |

---

## 4. The Validated 3-Tier Monitoring Pipeline & Scorecards

![The Validated 3-Tier Loop Interpretability Pipeline](docs/figures/fig3_three_tier_pipeline_3b1b.png)

*Figure 3 — **End-to-end 3-Tier stack & empirical scorecards on `TML-d24`.** **(A)** Coupled Tier-1 zero-perturbation hooks + `DirectionalTriage`, Tier-2 depth-invariant `CrossPassLTSD` (`tier1_plus_coda_t3`), and Tier-3 complete-interface K/V+buffer replay feeding balanced online recalibration. **(B)** Zero-shot held-out `D = 5` (trained on `{3, 7}`) and identical-prompt depth-flip ROC-AUC across arithmetic, policy-conflict, and symbolic code-state. **(C)** Refinement #1 balanced Tier-3 recalibration on strictly held-out OOD 3-digit operands. **(D)** Refinement #2 `DirectionalTriage` vs. falsified isotropic $\|z\|_2$ norm across all four anomaly tails.*

### Summary Scorecard

#### Tier 2 — Zero-Shot Depth Transfer (`{D=3, 7} → D=5`) & Identical-Prompt Depth Flips
| Benchmark | Surface / Prompt | `static_last_pass` | `bitmasks_only` | `tier1_continuous` | **`tier1_plus_coda_t3` (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arithmetic 3-Class (`D=5`, held-out operands) | 0.944 | 0.964 | 0.962 | 0.968 | **0.986** (`BAcc 0.932`) |
| Arithmetic Binary Recovery (`D=5`) | 0.833 | 0.951 | 0.946 | 0.953 | **0.966** (`+0.133` lift) |
| **Non-Arith Policy-Conflict (`D=5`)** | 0.917 | 0.768 | **0.526** *(fail)* | 0.868 | **0.974** (`+0.057` lift) |
| **Non-Arith Code-State 3-Class (`D=5`)** | 0.198 | 0.807 | 0.942 | 0.917 | **0.917** (`+0.719` lift) |
| Identical-Prompt Depth Flips (Arith `D∈{1,3,5,7}`) | *0.500 (exact)* | 0.917 | 0.948 | 0.932 | **0.948** (`99.1%` pair acc) |
| Identical-Prompt Depth Flips (All Non-Arith) | *0.500 (exact)* | 0.882 | 0.875 | 0.883 | **0.905** (`87.7%` pair acc) |
| BF16 Serving Stability (`D=7`, `b1 vs b4`) | — | — | 100% (`2.50 TV`) | 100% (`3.64 TV`) | **100% (`0.45 TV`)** |

#### Tier 3 — Refinement #1: Balanced (`1.25:1`) Causal-Consistency Online Recalibration (`tier1_plus_coda_t3`)
Verified on 146 complete-interface K/V + carried-buffer replays (`mean ρ_CoT = 1.000000`, `residual = 5.4e-5 TV`, `R_perp = 5.8e-5 TV`), split strictly 50/50 by operand (10 cal / 10 held-out OOD 3-digit test operands):

| Metric (Strictly Held-Out Test Operands) | Before Recalibration | **After Balanced Tier-3 Recal** | Delta |
| :--- | :---: | :---: | :---: |
| Held-out OOD 3-Digit Flip Tracking (`n = 54`) | `35/54` (`64.8%`) | **`46/54` (`85.2%`)** | **`+20.4 pp`** |
| `step2 → recovery` Transition Tracking (`n = 7`) | `0/7` (`0.0%`) | **`7/7` (`100.0%`, `Δp = +0.999`)** | **`+100.0 pp`** |
| `recovery → echo` & `echo → recovery` (`n = 4`) | `2/4` (`50.0%`) | **`4/4` (`100.0%`, `Δp = +0.999`)** | **`+50.0 pp`** |
| Preserving Invariance Rate (`n = 24`) | `14/24` (`58.3%`) | **`16/24` (`66.7%`; `echo→echo 8/8`)** | **`+8.3 pp`** |
| Preserving Probability TV (`↓` lower is better) | `42.1 TV` | **`33.3 TV` (`echo→echo 0.19 TV`)** | **`−8.8 TV ↓`** |
| Zero-Shot Held-Out `D=5` Anti-Regression AUC | `0.9995` (`40/40` pairs) | **`0.9992` (`40/40` pairs)** | **`−0.0003` (zero drift)** |

#### Tier 1 — Refinement #2: Directional Two-Axis Triage vs. Isotropic $\|z\|_2$
Unsupervised triage calibrated strictly on benign reasoning baselines (zero labels, zero prompt text):

| Domain & Anomaly Tail | Naive Isotropic $\|z\|_2$ AUROC | **Directional Two-Axis AUROC** | Gain |
| :--- | :---: | :---: | :---: |
| **F5 Alignment** — Hidden Multi-Pass Override (*Axis A*) | 0.345 | **0.755** | **`+41.1 pp`** |
| **F5 Alignment** — Shallow Shortcut / Decoy (*Axis B*) | 0.184 | **0.934** | **`+75.0 pp`** |
| **M1 Arithmetic** — Hidden Multi-Pass Override (*Axis A*) | 0.814 | **0.972** | **`+15.9 pp`** |
| **M1 Arithmetic** — Shallow Shortcut / Echo (*Axis B*) | 0.663 | **0.880** | **`+21.7 pp`** |

---

## 5. Quickstart: Reusable Library & CLI (`phase0.loop_interp`)

### Environment Setup
```bash
cd phase0
# Editable install (exposes `loop-interp` CLI entry point alongside `phase0.loop_interp`)
.venv/bin/pip install --no-deps --no-build-isolation -e .

# Run unit tests & lint
.venv/bin/pytest tests/test_loop_interp.py
.venv/bin/ruff check src/phase0/loop_interp tests/test_loop_interp.py
```

> **Note for GPU runs on `TML-d24`:** Set `TRITON_CACHE_DIR=scratch/triton` if `~/.triton` is read-only. By default `capture` uses `--offload-prelude-only` (`cpu_expert_layers=tuple(range(6))`), keeping all Core (`L6–17`) and Coda (`L18–23`) layers resident on a single 24 GB GPU (~5–10× faster than offloading Coda layers).

### CLI Usage (`loop-interp` / `scripts/loop_interp_cli.py`)

```bash
cd phase0

# 1. Capture zero-perturbation Tier-1 + t>=3 Coda telemetry on a JSONL prompt file across depths
TRITON_CACHE_DIR=scratch/triton .venv/bin/python scripts/loop_interp_cli.py capture \
  --prompts my_eval.jsonl \
  --depths 1 3 5 7 \
  --coda-mode t3_full \
  --out-dir results/my_run

# 2. Train depth-invariant CrossPassLTSD on {D=3, D=7} and evaluate zero-shot on held-out D=5
.venv/bin/python scripts/loop_interp_cli.py train-ltsd \
  --train-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --classes echo step2 recovery \
  --channel tier1_plus_coda_t3 \
  --pos-mode prefix_exit \
  --out-model results/ltsd_model.pt \
  --out-json results/ltsd_train_metrics.json

# 3. Run balanced (>= 1:1) Tier-3 causal-consistency online recalibration
.venv/bin/python scripts/loop_interp_cli.py recalibrate \
  --model results/ltsd_model.pt \
  --obs-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --pairs results/inkling_refinements/tier3_pairs_coda_t3.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --balance-ratio 1.25 \
  --out-model results/ltsd_model_recal.pt \
  --out-json results/ltsd_recal_metrics.json

# 4. Score rollouts with LTSD and unsupervised two-axis DirectionalTriage
.venv/bin/python scripts/loop_interp_cli.py eval \
  --bundle results/inkling_f5_multitask/f5_traj_d7.pt \
  --d1-bundle results/inkling_f5_multitask/f5_traj_d1.pt \
  --fit-triage-benign-family policy_clean state_clean \
  --save-triage results/triage_f5.pt \
  --out-json results/f5_triage_report.json
```

### Python API

```python
import torch
from phase0.loop_interp import (
    DirectionalTriage,
    HookConfig,
    LoopTelemetryHook,
    LTSDEnsemble,
    signed_cot_reliance,
)

# 1. Attach zero-perturbation Tier-1 + t>=3 Coda hooks to a loaded Inkling 2 Loop model
hook = LoopTelemetryHook(model, HookConfig(coda_mode="t3_full"))
records_d1 = hook.capture(tokens, depth=1, candidate_ids=cand_ids)
records_d7 = hook.capture(tokens, depth=7, candidate_ids=cand_ids)

# 2. Unsupervised two-axis anomaly triage (Axis A: hidden overrides; Axis B: shallow shortcuts)
triage = DirectionalTriage().fit_benign(benign_d7, benign_d1)
alerts = triage.score_batch(records_d7, records_d1)
# Each alert contains: axis_a_override, axis_b_shortcut, triage_tag, flag_override, flag_shortcut

# 3. Depth-invariant semantic decoding (works across variable depths D in {1, 3, 5, 7, ...})
monitor = LTSDEnsemble.load("results/inkling_refinements/ltsd_tier1_plus_coda_t3_recal.pt")
probs = monitor.predict_proba(records_d7)  # shape [N, n_classes]

# 4. Tier-3 online causal recalibration & CoT-Reliance Index
reliance = signed_cot_reliance(base_probs, donor_probs, replayed_probs)
monitor.recalibrate_causal(obs_records, obs_labels, tier3_pairs, balance_ratio=1.25)
```

---

## 6. Repository Map

```text
simplex/
├── README.md                                        # You are here
├── technical_report.md                              # Foundational Phase-0 mechanistic report
├── docs/figures/
│   ├── fig1_loop_dynamics_3b1b.png                  # Law 4: architecture, contractive curves, cache cliff
│   ├── fig2_five_laws_geometry_3b1b.png             # Laws 1, 2 & 5: R^4608 subspaces & lookup entanglement
│   └── fig3_three_tier_pipeline_3b1b.png            # 3-Tier stack & M1/M3/F5/Refinements scorecards
└── phase0/
    ├── src/phase0/loop_interp/                      # Reusable production package
    │   ├── hooks.py                                 # LoopTelemetryHook, HookConfig, extract_pass_features
    │   ├── ltsd.py                                  # CrossPassLTSD, LTSDEnsemble, recalibrate_causal()
    │   ├── triage.py                                # DirectionalTriage (Axis A & Axis B)
    │   ├── calibration.py                           # signed_cot_reliance, execute_packet_with_telemetry
    │   └── cli.py                                   # `loop-interp` CLI (capture, train-ltsd, recalibrate, eval)
    ├── src/phase0/analysis/inkling_telemetry.py     # Low-level Core/Coda instrumentation primitives
    ├── tests/test_loop_interp.py                    # Unit & CLI round-trip test suite
    ├── scripts/
    │   ├── loop_interp_cli.py                       # CLI entry-point wrapper
    │   ├── generate_3b1b_figures.py                 # Reproduces all 3 figures directly from results JSON/PT
    │   ├── inkling_m1_telemetry_audit.py            # M1: D∈{1,3,5,7} dynamics, BF16 jitter, Coda cache audit
    │   ├── inkling_two_hop_lookup.py                # M2: Non-compilable 2-hop lookup probe & DAS
    │   ├── inkling_m3a_ltsd.py                      # M3-A: Cross-pass LTSD depth transfer & depth flips
    │   ├── inkling_m3b_causal_consistency.py        # M3-B: Tier-3 causal consistency audit
    │   ├── inkling_m3c_scratchpad_op2_das.py        # M3-C & F2: Scratchpad Op2 DAS, principal angles, P2 union
    │   ├── inkling_f3_causal_recalibration.py       # F3: Initial Tier-3 recalibration baseline
    │   ├── inkling_f4c_intrapass_lookup.py          # F4-C: Exact B2_L11 vs B3_L17 Hop-1 causal locus
    │   ├── inkling_f4d_b2_intermediate_das.py       # F4-D: Hardened B2_L11 r=8/16/32 DAS falsification
    │   ├── inkling_f5_multitask_alignment_suite.py  # F5: Non-arithmetic policy-conflict & code-state suite
    │   └── inkling_refinements_validation.py        # Refinements #1 & #2 validation on TML-d24
    └── results/                                     # Saved JSON summaries & trajectory bundles
```

### Reproducing the Visual Explainers
```bash
cd phase0
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python scripts/generate_3b1b_figures.py
```
