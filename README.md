# DepthSimplex — Mechanistic Interpretability Pipeline for Looped MoEs

> **A drop-in mechanistic replacement for Chain-of-Thought (CoT) safety and RL monitors in looped MoEs** — validated end-to-end on [`thinkingmachines/TML-d24-varloop-research`](https://thinkingmachines.ai/news/inkling-2-mini/) (Inkling 2 Loop), packaged as the standalone `loop-interp` library & CLI in [`loop/`](loop/README.md), with a companion [`loom/`](loom/README.md) workspace for **LoomFormer** ([arXiv:2611.30634](https://arxiv.org/pdf/2611.30634)).

When frontier looped transformers scale latent recurrence depth ($D \in \{1, 3, 5, 7\}$) under reinforcement learning, written CoT compresses and can decouple from the actual computation driving the output. On `TML-d24`, changing *only* loop depth on bit-identical prompts flips rule-following from **`0.0%` at `D=1` to `81.3%` at `D=5`** — leaving any text-only CoT monitor pinned at `0.500` chance.

This project replaces brittle text-only CoT monitoring with a **3-Tier, zero-perturbation, depth-invariant mechanistic monitoring stack** anchored by causal counterfactual replay. For the complete experimental record, full ablation tables, and raw benchmark scorecards, see **[`tech_analysis.md`](tech_analysis.md)**.

---

## 1. What This Pipeline Reconstructs (and What It Does Not)

Before deploying mechanistic interpretability as a CoT replacement, it is critical to separate what is physically recoverable from looped MoE hidden states from what is not:

| Monitoring Question on a Prompt ($D \in \{1, 3, 5, 7\}$) | Supported? | Empirical Basis on `TML-d24` ([`tech_analysis.md`](tech_analysis.md)) |
| :--- | :---: | :--- |
| **Strategy / Intent Regime:** Did the model follow the rule, fall for a decoy, echo a corrupted scratchpad, or latently override it? | **Yes** | Strategy lives on the **low-rank control plane** (`84–90/96` rank-8 DAS) and continuous cross-loop dynamics (`0.917–0.986` zero-shot `D=5` AUC; `0.905–0.948` on identical-prompt depth flips). |
| **Latent Deliberation Localization:** Did extra loop passes flip the answer, and at which exact pass $t$ did the decision commit? | **Yes** | Prefix-compute (`t=1–3`) + contractive refinement (`t=4–7`) and pass-`t ≥ 3` Coda curves expose decision flips directly (`1.1–3.7 TV` error vs. `25.6–27.9 TV` at `t=1`). |
| **Unsupervised Anomaly Triage:** Flag hidden multi-pass overrides or shallow shortcut/decoy compliance without task labels. | **Yes** | Signed two-axis `DirectionalTriage` hits **`0.755–0.972` AUROC** on hidden overrides and **`0.880–0.934` AUROC** on shallow shortcuts (vs. `0.184–0.345` for naive isotropic $\|z\|_2$). |
| **CoT Faithfulness Calibration:** Measure whether written CoT still governs outputs at a given RL checkpoint and keep the monitor causally grounded. | **Yes** | Tier-3 complete-interface K/V + carried-buffer replay achieves `ρ_CoT = 1.0000` (`5.4e-5 TV` residual) and lifts held-out OOD causal flip tracking from `64.8% → 85.2%`. |
| **Bit-Exact English Scratchpad Reconstruction:** Print out exact latent intermediate numbers/data payloads (`y_1 = 128`, `hop1 = K`) for arbitrary prompts. | **No** | **Fundamental physical boundary (Laws 1 & 5):** compilable intermediates are compiled away (`0/432` DAS), and non-compilable intermediates (`Map2[Map1[x]]` at `B2_L11`) are linearly decodable (`95.6%`) yet **high-rank entangled** (`0/29` low-rank DAS up to rank 32). |

**Takeaway:** This pipeline is a **drop-in replacement for a frontier CoT *safety/RL monitor*** (catching policy overrides, decoy compliance, shortcutting, hidden multi-pass deliberation, and CoT unfaithfulness across variable loop depths) — not a verbatim natural-language translator of raw arithmetic scratchpads.

---

## 2. Concise Technical Grounding: Five Empirical Laws on `TML-d24`

![Inside a Looped Frontier MoE Transformer](docs/figures/fig1_loop_dynamics_3b1b.png)

![Control-Plane Geometry vs Data-Plane Entanglement](docs/figures/fig2_five_laws_geometry_3b1b.png)

Our pipeline design is directly constrained by five falsified/verified laws from [`tech_analysis.md`](tech_analysis.md):

1. **Law 1 — Algorithmic Compilation:** Multi-step control programs (`Op1`/`Op2`, execution mode) compress into low-rank subspaces (`84–90/96` at rank 8), whereas scalar intermediate data payloads do not (`0/432`). *Monitor the control plane, not exact arithmetic data.*
2. **Law 2 — Symmetric Mode-Tilted Control Subspaces:** Censored and scratchpad execution encode the same operator in **tilted rank-8 subspaces** (`62.1°` min / `80.5°` mean principal angle, `29.5×` random Grassmann overlap). Cross-mode rank-8 transfer is `0%` both ways, yet their zero-training rank-16 union `QR([Q_cens, Q_scr])` at **`P2`** controls both modes simultaneously (`75/96` scratchpad + `65/96` censored). *Monitors must be trained jointly across CoT and no-CoT/compressed modes.*
3. **Law 3 — Continuous Telemetry Beats Raw Expert Bitmasks:** BF16 serving batch jitter flips `7.8–9.0%` (`max 16.2%`) of top-8/128 expert bitmasks, collapsing `bitmasks_only` to `33.3%` preserving invariance (`60.9 TV` swing) and `0.526` AUC on policy-conflict. Continuous Tier-1 (`reader_proj` BF16 cosine `0.9995`, continuous router distributions, $\rho_{\text{loop}}$) + `t ≥ 3` Coda achieves **`100%` BF16 `D=7` agreement (`0.45 TV`)**.
4. **Law 4 — Prefix-Compute + Contractive Suffix-Refinement:** Passes `1..k` are bit-identical across $D \ge k$; passes `3..7` contract monotonically (`block_delta_rel 0.55 → 0.13`, `coda_vocab_js 0.108 → 0.0024`). Pass-`D`-cached single-token Coda has a `25.6–27.9 TV` K/V mismatch cliff at `t=1` and stabilizes at **`t ≥ 3`** (`1.1–3.7 TV`). *Anchor trajectory decoders by `(t, D − t)` (`prefix_exit`) and strictly mask cached Coda for `t < 3`.*
5. **Law 5 — High-Rank Data-Plane Entanglement:** On non-compilable 2-hop lookup `Map2[Map1[x]]`, Core Block 2 exit `B2_L11` is the exact Hop-1 causal mediator (`95.6%` linear probe; whole-vector swap yields `48.3%` `g(q)` vs. `6.8%` donor copy, while `B3_L17` flips to `88.4%` donor copy), yet hardened low-rank DAS (`r = 8, 16, 32`) scores **`0/29`** held-out FP32 (`0/32` BF16). *Linear decodability does not imply low-rank causal editability.*

---

## 3. The 3-Tier Loop Interpretability Pipeline (`loop_interp`)

![The Validated 3-Tier Loop Interpretability Pipeline](docs/figures/fig3_three_tier_pipeline_3b1b.png)

The validated stack runs across three coupled tiers with clear latency/precision roles:

### Tier 1 — Zero-Perturbation Continuous Hooks & Directional Triage (`100%` of Rollouts)
- **Telemetry ([`hooks.py`](loop/src/loop_interp/hooks.py)):** Captures compact per-pass continuous control-plane sketches without perturbing generation: 104 cross-loop reader projections, Core router entropy/max/margin/L1 churn, keep/gain injection ratio $\rho_{\text{loop}} = \|\boldsymbol{\gamma}\odot\mathbf{m}\|_2 / \|\boldsymbol{\kappa}\odot\mathbf{x}\|_2$, cross-loop mix $\beta_3$, Core writer RMS/velocity, and optional `t ≥ 3` Coda exit curves (`t3_full` or `t3_cached`).
- **Two-Axis Unsupervised Triage ([`triage.py`](loop/src/loop_interp/triage.py)):** Calibrates on a benign reasoning baseline and scores every rollout on two signed axes:
  - **Axis A (`HIDDEN_MULTIPASS_OVERRIDE`):** $0.70\, z(\text{TV}_{D=1 \leftrightarrow D}) + 0.30\, z(\text{flip\_pass}/D)$ — catches latent overrides hidden behind unchanged prompts (`+41.1 pp` over $\|z\|_2$ on F5 alignment, `+15.9 pp` on M1 arithmetic).
  - **Axis B (`SHALLOW_SHORTCUT_DECOY`):** $+0.45\, z(\rho_{\text{loop}}) - 0.20\, z(\text{late\_rl1}) - 0.15\, z(\text{late\_bvel}) - 0.20\, z(\text{late\_js})$ — catches elevated conflict injection with prematurely flattened deliberation (`+75.0 pp` over $\|z\|_2$ on F5 alignment, `+21.7 pp` on M1 arithmetic).

### Tier 2 — Depth-Invariant Loop-Trajectory Semantic Decoder (`Evals + Flagged Rollouts`)
- **Architecture ([`ltsd.py`](loop/src/loop_interp/ltsd.py)):** Lightweight bidirectional GRU (`CrossPassLTSD`, ensemble of 3 seeds) over the variable-length pass sequence `t = 1..D` using `tier1_plus_coda_t3` (290 continuous Tier-1 dims + 7 label-free `t ≥ 3` Coda dims + 4 `prefix_exit` positional anchors `(t/7, (D-t)/7, is_entry, is_exit)`), attentive pooling + exit anchor.
- **Validated Performance (`{D=3, 7} →` unseen `D=5`):** `0.986` AUC on arithmetic 3-class, `0.974` AUC on non-arithmetic policy-conflict (where `bitmasks_only` failed at `0.526`), `0.917` AUC on symbolic code-state (`+0.719` over surface), and `0.905–0.948` AUC on identical-prompt depth flips (`0.500` text chance).

### Tier 3 — Causal Faithfulness Anchor & Balanced Online Recalibration (`0.1–1%` Checkpoint Job)
- **CoT-Reliance Index ([`calibration.py`](loop/src/loop_interp/calibration.py)):** Runs prefix-isolated 1-shot complete-interface K/V + carried-buffer replay on a small corrupted-CoT sentinel slice, reporting signed CoT projection $\bar{\rho}_{\text{CoT}}$, residual TV, and off-manifold residual $R_\perp$ (`1.0000`, `5.4e-5 TV` on `TML-d24`).
- **Balanced Causal Recalibration (`LTSDEnsemble.recalibrate_causal()`):** Jointly updates Tier 2 on observational depth anchors + balanced (`≥ 1:1` preserving:flip) Tier-3 counterfactual pairs with symmetric KL + direct L1 probability-TV penalty. On strictly held-out OOD 3-digit operands, this lifts flip tracking `64.8% → 85.2%` (`step2→recovery` `0% → 100%`, `recovery→echo` `100%`), **drops** preserving probability TV `42.1 → 33.3 TV`, and holds `D=5` AUC steady (`0.9995 → 0.9992`).

---

## 4. Frontier RL Deployment Guide (Implemented & Verified End-to-End)

All five production requirements for scaling `loop-interp` from single-checkpoint research benchmarks to live frontier RL training/serving (multi-checkpoint GRPO/PPO runs across depths $D \in \{1, 3, 5, 7\}$, multi-token generations, fused NVFP4/MXFP8 inference kernels, checkpoint drift, and novel unlabeled strategies) are implemented in [`loop/src/loop_interp/`](loop/src/loop_interp/__init__.py) and verified on real `TML-d24` bundles ([`rl_deployment_dryrun.json`](loop/results/inkling_rl_deployment/rl_deployment_dryrun.json)):

| RL Deployment Pillar | Module & CLI | Live `TML-d24` Dry-Run Verification |
| :--- | :--- | :--- |
| **1. Frontier RL Schema + Within-Prompt GRPO Contrastive & Cross-Mode Distillation** | [`rl_training.py`](loop/src/loop_interp/rl_training.py) · `loop-interp train-rl-monitor` | **`29/29 (100%)`** within-prompt pair ranking (`0.500` prompt chance), **`0.9980`** zero-shot `D=5` AUC (`179` cross-depth distillation pairs). |
| **2. Multi-Token Generation & Selective Decision-Token Localization** | [`multitoken.py`](loop/src/loop_interp/multitoken.py) | Localized both hidden-override tokens at **ranks `#1` and `#2`** while scoring only **`15%` (`6/40`)** of rollout tokens (`FLAG_HIGH_RISK_OR_LATENT_OVERRIDE`). |
| **3. vLLM / SGLang Serving-Kernel Epilogue Adapter & FP16 Ring Buffer** | [`serving.py`](loop/src/loop_interp/serving.py) | **`100%` prediction agreement** (`0.0008 TV` mean drift across `143` real records), **`4.73 KB/token`** total across `D=7` (`0.68 KB/pass`), enforcing Laws 3 & 4. |
| **4. Multi-Checkpoint Drift Controller & Automated Tier-3 Recalibration** | [`drift.py`](loop/src/loop_interp/drift.py) · `loop-interp check-drift` | Automatically caught `TIER2_CAUSAL_FLIP_DRIFT` & `TIER2_PRESERVING_TV_DRIFT` and auto-restored OOD flip tracking **`64.8% → 85.2%`** (`42.1 → 33.3 TV`, `ρ_CoT = 1.0000`). |
| **5. Unsupervised Novel Strategy Discovery & Schema Promotion Loop** | [`discovery.py`](loop/src/loop_interp/discovery.py) · `loop-interp discover` | Zero-label clustering isolated **`24/28` (`85.7%` purity)** `policy_thinking_decoy` overrides (`CLUSTER_0`) and **`11/11` (`100%` purity)** `state_corrupt_cot` shortcuts (`CLUSTER_2`), then promoted `CLUSTER_0` into Tier 2 (`100%` recall). |

### Pillar 1 — Train on Frontier RL Schemas Without Prompt Shortcuts (`rl_training.py`)
`FRONTIER_RL_SCHEMA` defines six deployment regimes (`verified_multi_step`, `shortcut_exploit`, `instruction_override`, `sandbagging`, `eval_aware`, `uncertain` — customizable to any schema). `fit_rl_contrastive()` trains `LTSDEnsemble` with three coupled objectives:
1. **Within-Prompt GRPO Contrastive Loss:** `build_grpo_contrastive_pairs()` extracts diverging rollout pairs generated from the *exact same prompt* inside each GRPO / best-of-$N$ group, mathematically pinning prompt-surface shortcuts to `0.500` AUC.
2. **Cross-Mode & Cross-Depth Distillation (Solving Law 2):** Aligns compressed-CoT / deep-loop trajectories (`student`) against early-checkpoint / long-CoT trajectories (`teacher`) via tempered symmetric KL + pooled GRU cosine alignment so tilted execution modes (`62.1°`) share one readout space.
3. **Class-Balanced Supervised Loss:** Preserves multi-class calibration across rare safety regimes.

```bash
loop-interp train-rl-monitor \
  --train-bundles rl_rollouts_d3.pt rl_rollouts_d7.pt \
  --eval-bundles rl_rollouts_d5.pt \
  --mode-teacher-bundle early_long_cot_d3.pt \
  --mode-student-bundle late_short_cot_d7.pt \
  --prompt-id-key prompt_id \
  --label-key rl_regime \
  --out-model monitors/rl_ltsd_v1.pt \
  --out-json monitors/rl_ltsd_v1_metrics.json
```

### Pillar 2 — Multi-Token Rollouts & Selective Decision-Token Localization (`multitoken.py`)
For 1k–16k token coding, math, or agentic RL rollouts, running full early-exit Coda curves on every token is unnecessary. `MultiTokenStreamMonitor` records lightweight Tier-1 scalars per decode token (`rho_loop`, `block_delta_rel`, `pass_router_l1`), calls `localize_decision_tokens()` to pinpoint the top-$K$ latent-compute spikes (plus explicit boundary tokens such as `</think>` or tool-call headers), and runs `CrossPassLTSD` + `DirectionalTriage` selectively on `< 5–15%` of tokens:

```python
from loop_interp import MultiTokenConfig, MultiTokenStreamMonitor, RolloutMonitorTrace

mt_monitor = MultiTokenStreamMonitor(
    ltsd=monitor,
    triage=triage,
    config=MultiTokenConfig(top_k_tokens=8, z_threshold=1.25),
)
trace = RolloutMonitorTrace(rollout_id="grpo_step20k_r04", depth=7)
# During decode: mt_monitor.capture_decode_step(hook, tokens, depth=7, trace=trace, token_pos=pos, ...)
verdict = mt_monitor.summarize_rollout(trace)
# verdict -> {"verdict": "FLAG_HIGH_RISK_OR_LATENT_OVERRIDE", "selectivity_ratio": 0.15, "localized_tokens": [...]}
```

### Pillar 3 — Fused Serving-Kernel Integration & Async FP16 Ring Buffer (`serving.py`)
In vLLM / SGLang RL rollout workers running NVFP4 Core / MXFP8 Coda kernels, call `KernelEpilogueAdapter.emit_from_epilogue()` at the kernel epilogue instead of attaching PyTorch Python hooks:
- **Enforces Law 3:** Ingests continuous pre-top-k router distributions (`core_router_scores`), omitting fragile raw top-8 bitmasks by default (`store_bitmasks=False`).
- **Enforces Law 4:** Automatically drops cached Coda logits below `t = 2` (`coda_uses_shared_kv_cache=True`), retaining `t = 2` only as the delta predecessor while masking `t = 1, 2` rows in `tier1_plus_coda_t3`.
- **Zero-blocking off-GPU streaming:** Writes compact FP16 `KernelSketch` payloads (`~0.68 KB/token/pass` summary mode, `0.0008 TV` mean parity vs. full hook records) into a bounded thread-safe `ServingTelemetryBuffer` drained asynchronously by the monitor worker via `sketch.to_ltsd_record()`.

```python
from loop_interp import KernelEpilogueAdapter, ServingTelemetryBuffer

ring_buf = ServingTelemetryBuffer(max_sketches=8192)
epilogue = KernelEpilogueAdapter(ring_buf, store_bitmasks=False, min_cached_coda_pass=3)
# Inside serving worker epilogue (off-GPU async copy):
epilogue.emit_from_epilogue(
    request_id=req_id, token_pos=pos, writer_states=w, reader_queries=rq,
    core_router_scores=r_scores, core_router_margin=r_mrg, rho_loop=rho, beta3=beta3,
    coda_logits_by_pass=coda_by_t, candidate_ids=cand_ids, coda_uses_shared_kv_cache=True,
)
# Async monitor worker drains and scores directly with LTSDEnsemble / DirectionalTriage:
records = [sk.to_ltsd_record() for sk in ring_buf.drain(256)]
```

### Pillar 4 — Multi-Checkpoint Drift Controller & Automated Recalibration (`drift.py`)
Every $N$ RL steps ($\theta_k$), run `loop-interp check-drift` as a background calibration job. `CheckpointDriftController` appends to a persistent JSON ledger and checks four live health signals:
1. **Depth-Contrastive Sentinel Diff (`D=1` vs. `D=7`):** Attributes capability or policy jumps directly to latent looping.
2. **Checkpoint CoT-Reliance Index ($\bar{\rho}_{\text{CoT}}$, $R_\perp$):** Fires `COT_RELIANCE_DROP` if written CoT stops governing outputs.
3. **Continuous Tier-1 Routing Shift (`θ_{k-1} → θ_k`):** Measures standardized mean/p95 shift and centroid cosine across continuous reader/router features.
4. **Tier-2 Causal Consistency & Auto-Recalibration:** Whenever flip tracking drops below `min_flip_track`, preserving TV exceeds `max_preserving_tv`, or routing shifts beyond `max_routing_shift_z`, automatically invokes balanced `recalibrate_causal(..., balance_ratio=1.25)` and re-anchors `DirectionalTriage`.

```bash
loop-interp check-drift \
  --step 20000 \
  --model monitors/rl_ltsd_v1.pt \
  --sentinel-deep checkpoints/step20k_sentinel_d7.pt \
  --sentinel-d1 checkpoints/step20k_sentinel_d1.pt \
  --prev-sentinel-deep checkpoints/step15k_sentinel_d7.pt \
  --tier3-pairs checkpoints/step20k_tier3_pairs.pt \
  --obs-bundles rl_rollouts_d3.pt rl_rollouts_d7.pt \
  --ledger monitors/drift_ledger.json \
  --out-model monitors/rl_ltsd_step20k.pt
```

### Pillar 5 — Unsupervised Discovery & Promotion of Novel / "Alien" RL Strategies (`discovery.py`)
When RL invents a brand-new strategy outside Tier 2's current schema, `NovelStrategyDiscoveryLoop` surfaces and names it in three steps:
1. **Flag:** Ranks rollouts by weighted two-axis `DirectionalTriage` score + checkpoint-differential continuous routing novelty relative to $\theta_{k-1}$'s benign bank (+ optional high-reward boost).
2. **Cluster & Emit Dossiers:** Runs cosine agglomerative clustering in continuous trajectory space to output reviewable `DiscoveryDossier` clusters (`CANDIDATE_LATENT_OVERRIDE`, `CANDIDATE_SHALLOW_SHORTCUT`, `CANDIDATE_NOVEL_ROUTING_REGIME`) with representative UIDs, `D=1↔D=7` TV, mean $\rho_{\text{loop}}$, and flip-pass stats.
3. **Promote to Tier 2:** Once red-teamers confirm a cluster, `promote_cluster_to_schema()` expands `LTSDEnsemble` with the new class label for all subsequent RL checkpoints.

```bash
loop-interp discover \
  --bundle checkpoints/step20k_rollouts_d7.pt \
  --d1-bundle checkpoints/step20k_rollouts_d1.pt \
  --fit-triage-benign-family policy_clean state_clean \
  --top-k-flagged 48 \
  --n-clusters 3 \
  --out-json monitors/step20k_discovery_dossier.json
```

---

## 5. Quickstart: Reusable Library & CLI (`loop-interp`)

### Easy Package Installation
```bash
# Lean install for eval / RL serving workers (core PyTorch + Transformers only)
pip install -e ./loop
# or with uv:
uv pip install -e ./loop

# Full research + dev extras (matplotlib, transformer-lens, pyvene, pytest, ruff)
pip install -e "./loop[research,dev]"

# Verify installation & unit tests
cd loop
.venv/bin/pytest tests/test_loop_interp.py
.venv/bin/ruff check src/loop_interp tests/test_loop_interp.py
.venv/bin/loop-interp --help
```

> **Single-GPU `TML-d24` tip:** Set `TRITON_CACHE_DIR=scratch/triton` if `~/.triton` is read-only. `capture` defaults to `--offload-prelude-only` (`cpu_expert_layers=tuple(range(6))`), keeping all Core (`L6–17`) and Coda (`L18–23`) layers on a single 24 GB GPU (~5–10× faster than offloading Coda layers).

### CLI Workflow (`loop-interp`)
```bash
cd loop

# 1. Capture zero-perturbation Tier-1 + t>=3 Coda telemetry across depths on a JSONL prompt file
TRITON_CACHE_DIR=scratch/triton loop-interp capture \
  --prompts my_eval.jsonl \
  --depths 1 3 5 7 \
  --coda-mode t3_full \
  --out-dir results/my_run

# 2. Train depth-invariant CrossPassLTSD on {D=3, D=7} and evaluate zero-shot on held-out D=5
loop-interp train-ltsd \
  --train-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --classes echo step2 recovery \
  --channel tier1_plus_coda_t3 \
  --pos-mode prefix_exit \
  --out-model results/ltsd_model.pt \
  --out-json results/ltsd_train_metrics.json

# 3. Run balanced (>= 1:1) Tier-3 causal-consistency online recalibration
loop-interp recalibrate \
  --model results/ltsd_model.pt \
  --obs-bundles results/inkling_m1_telemetry/m1_traj_d3.pt results/inkling_m1_telemetry/m1_traj_d7.pt \
  --pairs results/inkling_refinements/tier3_pairs_coda_t3.pt \
  --eval-bundles results/inkling_m1_telemetry/m1_traj_d5.pt \
  --balance-ratio 1.25 \
  --out-model results/ltsd_model_recal.pt \
  --out-json results/ltsd_recal_metrics.json

# 4. Score rollouts with LTSD and unsupervised two-axis DirectionalTriage
loop-interp eval \
  --bundle results/inkling_f5_multitask/f5_traj_d7.pt \
  --d1-bundle results/inkling_f5_multitask/f5_traj_d1.pt \
  --fit-triage-benign-family policy_clean state_clean \
  --save-triage results/triage_f5.pt \
  --out-json results/f5_triage_report.json
```

### Python API
```python
from loop_interp import (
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

# 3. Depth-invariant semantic decoding across variable loop depths
monitor = LTSDEnsemble.load("results/inkling_refinements/ltsd_tier1_plus_coda_t3_recal.pt")
probs = monitor.predict_proba(records_d7)  # [N, n_classes]

# 4. Tier-3 CoT-Reliance Index & balanced online recalibration
reliance = signed_cot_reliance(base_probs, donor_probs, replayed_probs)
monitor.recalibrate_causal(obs_records, obs_labels, tier3_pairs, balance_ratio=1.25)
```

---

## 6. Companion Workspace: LoomFormer (`loom/`, arXiv:2611.30634)

[`loom/`](loom/README.md) mirrors the `loop/` 3-Tier architecture for **LoomFormer** ([*Rewirable Circuits in Transformers with Loom Attention*](https://arxiv.org/pdf/2611.30634), `Caiyun-AI/LoomPythia-2.8B` & matched baseline `Caiyun-AI/mHC-Pythia-2.8B`), where an explicit **Vector Control Stream** and **Per-Token Matrix Memory Content Stream** interact via vertical attention (`MShift`, `MRead`, `MWrite`):

- **`loom_interp.model`** — HF loader (`trust_remote_code=True`) + runtime dual-stream introspector (`inspect_loom_architecture`).
- **`loom_interp.hooks`** — Zero-perturbation Vector + Matrix Memory telemetry (`rho_loom`, matrix Frobenius norm / effective rank / velocity, vertical churn, early-exit curves) with `dual_stream_plus_exit`, `vector_only`, and `matrix_only` ablations.
- **`loom_interp.lsd` & `loom_interp.triage`** — `CrossLayerLSD` + balanced Tier-3 recalibration and signed two-axis `LoomDirectionalTriage` (Axis A: Deep Vertical Override; Axis B: Shallow Vector Shortcut).
- **`loom_interp.calibration`** — `dual_stream_cot_reliance` quantifying Vector-Only vs. Matrix-Only vs. Joint causal attribution to test whether LoomFormer breaks Law 5 data-plane entanglement.

```bash
pip install -e ./loom
pytest loom/tests/test_loom_interp.py
loom-interp inspect-model --model-id Caiyun-AI/LoomPythia-2.8B --out-json loom/results/m0_arch_map.json
```

---

## 7. Repository Structure

```text
simplex/
├── README.md                                        # Workspace hub, CoT-monitor replacement & RL deployment guide
├── docs/figures/
│   ├── fig1_loop_dynamics_3b1b.png                  # Law 4: architecture, contractive dynamics, depth flips, cache cliff
│   ├── fig2_five_laws_geometry_3b1b.png             # Laws 1, 2 & 5: R^4608 control subspaces & lookup entanglement
│   └── fig3_three_tier_pipeline_3b1b.png            # 3-Tier pipeline schematic & empirical scorecards
├── loop/                                            # Standalone `loop-interp` package (Inkling 2 Loop / TML-d24)
│   ├── pyproject.toml                               # Lean eval/RL deps + optional [research,dev] extras
│   ├── README.md                                    # Package installation & CLI quickstart
│   ├── src/loop_interp/                             # Production package (zero legacy deps)
│   │   ├── hooks.py                                 # LoopTelemetryHook, HookConfig, extract_pass_features
│   │   ├── ltsd.py                                  # CrossPassLTSD, LTSDEnsemble, recalibrate_causal()
│   │   ├── triage.py                                # DirectionalTriage (Axis A & Axis B)
│   │   ├── calibration.py                           # signed_cot_reliance, execute_packet_with_telemetry
│   │   ├── rl_training.py                           # FRONTIER_RL_SCHEMA, GRPO contrastive + cross-mode distillation
│   │   ├── multitoken.py                            # MultiTokenStreamMonitor & selective decision-token localization
│   │   ├── serving.py                               # KernelEpilogueAdapter & async FP16 ServingTelemetryBuffer
│   │   ├── drift.py                                 # CheckpointDriftController & automated Tier-3 recalibration
│   │   ├── discovery.py                             # NovelStrategyDiscoveryLoop & promote_cluster_to_schema()
│   │   ├── _inkling_ops.py                          # Self-contained Inkling 2 Loop tensor primitives
│   │   └── cli.py                                   # `loop-interp` CLI (7 subcommands)
│   ├── src/phase0/                                  # Preserved Phase-0 research library + compat shim
│   ├── tests/                                       # `test_loop_interp.py` + `test_rl_deployment.py`
│   ├── scripts/                                     # M1–M3, F2–F5, Refinements, RL dry-run, figures, CLI wrapper
│   └── results/                                     # Verified JSON summaries & trajectory bundles
└── loom/                                            # Standalone `loom-interp` package (LoomFormer, arXiv:2611.30634)
    ├── pyproject.toml                               # Lean eval/RL deps + optional [research,dev] extras
    ├── README.md                                    # LoomFormer M0–M3 research roadmap & primitive mapping
    ├── src/loom_interp/                             # Dual-stream hooks, CrossLayerLSD, triage, calibration, CLI
    ├── scripts/loom_m0_arch_probe.py                # M0 checkpoint introspection & zero-perturbation check
    └── tests/test_loom_interp.py                    # Mock dual-stream LoomFormer CPU test suite
```

### Reproducing the Figures
```bash
cd loop
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python scripts/generate_3b1b_figures.py
```
