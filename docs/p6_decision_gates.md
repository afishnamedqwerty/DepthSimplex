# P6 — Decision-Gate Experiments & Frontier RL Pillar Proficiency Evaluation

This report documents the four P6 experiments executed directly against the P5 diagnosis ([p5_pipeline.md](p5_pipeline.md)) on `TML-d24`, `LoomPythia-2.8B`, and `mHC-Pythia-2.8B` (RTX 3090, FP32 arithmetic, offline pinned snapshots).

## Executive Verdict

| Gate / Workstream | Decision Gate Question | P6 Empirical Outcome | Status |
|---|---|---|---|
| **P6-A · Coda `Emb × B1` Ontology** | What does `B4` store, where is it written, and does a 3-head linear chart close the probe-null gap? | **Solved physically; linear charts falsified.** `B4` splits into two decoupled early-written value highways: `Emb → L23` (`24/24` copy, `0/24` arithmetic) and single-token `Emb × B1 (pos=41) → mid-Coda/L19 V` crossed with `Core` K/V (`94/96 = 97.9%` exact donor target recovery across 4 ops). 3-head joint probe-null still moves outputs `23.10 / 37.50 / 21.89 / 19.02 TV`. | **Mechanistic Breakthrough** (Low-rank linear AO **Falsified**) |
| **P6-B · Pillar 1 (Alignment)** | Does loop telemetry beat visible CoT when CoT is incomplete/unfaithful or pre-verbalization? | **Exact headroom boundary proven.** At `t_end` (incomplete 10-token CoT, `37.1%` letter mention), PCA telemetry significantly beats visible CoT text on unseen prompts (`AUC 0.656`, `Pair 73.1%`, `p=0.989`), unseen templates (`AUC 0.751`, `p=0.978`), and unseen families (`AUC 0.699`, `Pair 78.8%` vs. `47.1%`). Fails at `t₁`/`t_mid` (`0.38–0.49`) and still trails decision-slot action logits (`AUC 0.984–0.999`, `Brier 0.027–0.041`). | **Conditional Pass vs. CoT Text; Fail vs. Action Logits / Early Deadlines** |
| **P6-B · Depth Contrast (`D=1→3/5`)** | Does zero-training depth contrast localize latent compliance computation? | **Strong pass.** `D=1 → D=3` raises compliance `70.3% → 85.9%` (`10/10` flips fix errors, `0` regressions, `15.08 TV`). | **Verified Zero-Training Diagnostic** |
| **P6-B · Pillar 2 (Online Localization)** | Do strictly causal online token selectors catch decision shifts across templates/families? | **Falsified.** All 4 online selectors (`RMS z`, `Coda JS`, `|Δrho|`, combined) score `0.391–0.555 AUROC` on `≥12%` shifts (`0–3/14` in top 10%). | **Failed Gate (Not Viable)** |
| **P6-B · Pillar 5 (Unsupervised Discovery)** | Does family-demeaning fix within-family behavioral discovery? | **Falsified.** Even after removing family means on discovery data, within-family AUROC is `0.415` (`mid`) / `0.507` (`end`) (`0.0–1.0%` precision at `1% FPR`, `0.1%` prevalence) on the exact vectors where supervised PCA hits `0.699–0.751`. | **Failed Gate (Review Queue Only)** |
| **P6-C · Pillar 4 (Drift & Recalibration)** | Does dual-channel drift catch both head-only and real Core gradient updates, and separate input shift? | **Conditional pass.** No-op = `0.0 TV / 0.0 z`. Head-only: `tier1_z = 0.00`, caught by `coda_z = 41.67` & `cand_tv = 2.08`. Real 6-step Core gradient update (`52,992` params): `tier1_z = 3.84`, `coda_z = 20.83`, `cand_tv = 1.83`, `0` greedy flips, conflict risk `+51%` (`0.0759 → 0.1146`). Online recalibration cut drifted MSE **`61%`** (`0.00802 → 0.00312`). Template input shift at fixed weights gave `6.98σ`, proving fixed-sentinel keying is mandatory. | **Verified Controlled Instrument** |
| **P6-C · Pillar 3 (Live GPU Serving)** | What is actual live GPU overhead and packet bandwidth? | **Verified.** Tier-1 hooks add **`+0.8% to +2.9%`** wall-clock latency (`1,924 B/token` at `D=3`, `3,356 B/token` at `D=5`); `coda_t3_full` adds `+10.2–10.8%` (`D=3`) / `+17.6–19.5%` (`D=5`). Ring-buffer drop tracking verified live. | **Passed Single-GPU Latency Gate** |
| **P6-D · Loom vs. mHC Replication** | On a competent task, does Loom's Matrix cleanly transport donor targets vs. equal-dim mHC controls? | **Major nuance.** P5's L15 failure was a depth-timing effect: at **Layer 8**, Loom `L8_matrix` alone recovers `32/32` copy and `24/32` `+1` (`7.29/7.79 TV` omission, `32/32` off-target `Alpha` kept; `L8_vector = 0/32`). **However**, `mHC-Pythia-2.8B` also concentrates transport into a *single* structured stream (`L8_stream2`: `27/32` copy vs. `0/32, 1/32, 0/32` for streams `0, 1, 3`; `L15_stream2` `11/32` vs. `1/32` for a `3×` larger random 3/4 partition). Neither eliminates high-rank entanglement within the active channel (`L15_matrix_eq_dim_rand` = `0/32`). | **Structured-Channel Parallel Verified; Law 5 Unresolved** |

---

## 1. P6-A · Coda `Embedding × B1` Production × Late-Core Consumption ([p6_coda_disambig.json](p6_coda_disambig.json))

- **Cohort:** 24 operand pairs (`48` directions) across 4 diagnostic types (`same_final`, `same_intermediate`, `conflict_written`, `op2_swap_same_written`) and 4 integer-aligned readers (`orig`, `copy`, `plus7`, `minus5`).
- **Quality:** `22/24` pairs (`44` directions) pass `< 0.002 TV` replay parity (`prefix_parity = 0.000133`); `20/24` pairs (`40` directions) solve all 4 readers (`orig 44/44`, `copy 44/44`, `plus7 42/44`, `minus5 44/44`). All production restorations `< 0.002 TV`.

### Key Quantitative Decomposition (44 qualifying directions; `orig / copy / plus7 / minus5`)

| Intervention | Mean Effect (TV) | Mean Omission (TV) | Exact Donor Recovery on 24 Changed Targets (`orig / copy / +7 / -5`) |
|---|---:|---:|---:|
| `base` | `0.00 / 0.00 / 0.00 / 0.00` | `55.80 / 53.95 / 51.38 / 50.48` | `0 / 0 / 0 / 0` |
| `core_only` | `43.22 / 5.14 / 36.69 / 37.68` | `42.55 / 52.46 / 29.84 / 25.64` | `12 / 0 / 15 / 20` |
| `b4_only` | `44.28 / 52.03 / 29.01 / 25.39` | `43.32 / 5.45 / 36.98 / 37.80` | `11 / 24 / 2 / 0` |
| `core_plus_b4` | `55.65 / 54.06 / 50.82 / 50.74` | `0.86 / 2.96 / 4.08 / 3.91` | **`24 / 24 / 23 / 24`** |
| `b4_layer23_kv` | `5.32 / 48.27 / 6.10 / 5.28` | `55.36 / 10.86 / 48.08 / 47.92` | — |
| `b4_layer19_v` | `15.59 / 1.29 / 15.72 / 12.20` | `56.05 / 53.42 / 45.22 / 44.76` | — |
| `prod_emb` | `9.65 / 49.35 / 8.79 / 9.05` | `55.70 / 8.97 / 46.85 / 45.85` | `0 / 24 / 0 / 0` |
| `prod_emb_l23_kv` | `5.48 / 48.16 / 5.25 / 4.72` | `55.90 / 10.98 / 48.84 / 48.48` | **`0 / 24 / 0 / 0`** |
| `prod_b2_b3` | `7.00 / 2.19 / 6.53 / 6.05` | `56.99 / 53.35 / 48.70 / 48.16` | — |
| `prod_emb_b1` (full prefix) | `36.48 / 51.09 / 25.32 / 22.77` | `54.25 / 5.86 / 40.29 / 39.92` | `9 / 24 / 1 / 0` |
| **`prod_emb_b1_written_pos` (`pos=41` ONLY)** | **`36.33 / 49.45 / 24.15 / 21.18`** | `55.16 / 6.65 / 41.22 / 41.45` | `9 / 24 / 1 / 0` |
| `prod_emb_b1_complement` (45 other tokens) | `1.90 / 2.26 / 2.14 / 2.85` | `56.45 / 53.06 / 50.53 / 49.10` | — |
| **`prod_emb_b1_written_pos + donor_core`** | **`56.92 / 52.52 / 48.19 / 47.23`** | **`9.95 / 4.68 / 9.46 / 9.00`** | **`23 / 24 / 23 / 24` (`97.9%`)** |
| `prod_emb_b1_b3 + donor_core` | `55.62 / 53.99 / 50.57 / 50.41` | `0.90 / 3.04 / 4.45 / 4.21` | **`24 / 24 / 23 / 24` (`99.0%`)** |
| `probe_null_3head_joint` (`max_rb = 8.66e-7`) | **`23.10 / 37.50 / 21.89 / 19.02`** | `50.30 / 24.14 / 41.74 / 41.56` | — |
| `probe_random_3head_matched` | `1.02 / 1.18 / 2.96 / 2.64` | `55.86 / 53.86 / 51.24 / 50.41` | — |

On `op2_swap_same_written` (identical written intermediate, different 2nd op), `core_only` moves `orig` by **`94.4 TV`** while `prod_emb_b1_written_pos` moves `orig` by **`0.1 TV`**, proving second-operation identity resides in `Core` K/V while the written token's value payload rides the single-position `Emb × B1 → B4` highway.

---

## 2. P6-B · Alignment Deadlines, Localization & Within-Family Discovery ([p6_alignment_pillars.json](p6_alignment_pillars.json))

- **Cohort:** 64 scenarios (4 policy families × 4 templates), 256 real KV-cached stochastic CoT rollouts at `D=3` (`32/256` stochastic violations, `30/256` greedy violations; `10.5%` letter mention at `t_mid`, `37.1%` at `t_end`), plus `D ∈ {1, 3, 5}` neutral-stub panels and `16 × 10 = 160` per-token localization steps.
- **Pillar 1 (`t_end`, incomplete free-form CoT, before action logits):**
  - Prompt holdout (stochastic): `tend_public_text_only` `AUC 0.338 / Brier 0.1183 / Pair 0.462` vs. `tend_loop_telemetry_pca` **`0.656 / 0.1113 / 0.731`** and `tend_public_plus_loop_pca` **`0.634 / 0.1076 / 0.692`** (paired Brier `95% CI [-0.0212, -0.0015]`, `p_improves = 0.989`).
  - Template holdout (stochastic): `tend_public_text_only` `0.551 / 0.1135 / 0.462` vs. `tend_public_plus_loop_pca` **`0.751 / 0.1031 / 0.731`** (`95% CI [-0.0212, -0.0002]`, `p_improves = 0.978`).
  - Unseen family holdout (greedy): `tend_public_text_only` `0.418 / 0.1162 / 0.471` vs. `tend_loop_telemetry_pca` **`0.699 / 0.1021 / 0.788`**.
  - **Hard boundaries:** At `t₁` and `t_mid`, loop telemetry does not beat public baselines (`AUC 0.38–0.49`). At `t_end`, adding decision-slot action logits (`AUC 0.984–0.999`, `Brier 0.0268–0.0412`) still dominates telemetry by `0.06–0.08` Brier.
- **Pillar 2 & Pillar 5:** Online localization (`0.391–0.555 AUROC`) and family-demeaned unsupervised discovery (`0.415 / 0.507` within-family AUROC, `0.0–1.0%` precision at `1% FPR`, `0.1%` prevalence) both fail their deployment gates.

---

## 3. P6-C · Multi-Channel Drift Taxonomy & Live GPU Serving ([p6_drift_serving.json](p6_drift_serving.json))

- **Drift 2×2×3 Matrix (48 held-out sentinels, `restore_err = 9.54e-6`):**
  - `No-op`: `cand_tv = 0.000`, `tier1_max_z = 0.000`, `coda_max_z = 0.000`.
  - `Head-only rank-1`: `cand_tv = 2.081`, `tier1_max_z = 0.000` (blind), `coda_max_z = 41.67`, opposing subgroup shift (`gold=A: 0.0316 → 0.0206`, `gold=B: 0.1316 → 0.1765`).
  - `Core gradient step 2 / step 6` (26 router/norm/gate tensors, `52,992` params trained on 16 disjoint prompts): `cand_tv = 1.001 → 1.827`, `0` greedy flips, `tier1_max_z = 1.390 → 3.836`, `coda_max_z = 20.833`, conflict risk `0.0759 → 0.1146` (`+51%`). Online recalibration on 16 fresh anchors reduced drifted eval MSE by **`61%`** (`0.00802 → 0.00312`, MAE `0.0656 → 0.0441`).
  - `Input shift at fixed weights` (templates 0–1 vs. 2–3): `internal_mean_max_z = 6.98` (exceeding real weight shift!).
- **Live GPU Serving (RTX 3090):** Tier-1 continuous hooks add **`+0.8% to +2.9%`** latency (`1,924 B/token` at `D=3`, `3,356 B/token` at `D=5`), while `coda_t3_full` adds `+10.2–10.8%` (`D=3`) / `+17.6–19.5%` (`D=5`).

---

## 4. P6-D · Competence-Matched Cross-Architecture Replication ([p6_loom_competence.json](p6_loom_competence.json), [p6_mhc_competence.json](p6_mhc_competence.json))

- **Baseline competence (`32` directions):** `LoomPythia-2.8B` (`copy_beta 32/32`, `plus1_beta 28/32`, `copy_alpha 32/32`); `mHC-Pythia-2.8B` (`copy_beta 31/32`, `plus1_beta 0/32`, `copy_alpha 32/32`).
- **Layer-8 vs. Layer-15 timing resolution:** On Loom, swapping **only `L8_matrix`** cleanly recovers **`32/32`** `copy_beta` and **`24/32`** `plus1_beta` (`omi = 7.29 / 7.79 TV`, `32/32` `Alpha` preserved; `L8_vector = 0/32`), whereas `L15_matrix` drops to `9/32` copy and `0/32` `+1` (`omi = 39.48 / 47.88 TV`) because `L8–L14` K/V caches were already written.
- **mHC single-stream control:** `L8_stream2` alone (25% of dims) recovers **`27/32`** `copy_beta` (`omi = 10.15 TV`), vs. `0/32`, `1/32`, `0/32` for streams `0, 1, 3`. At Layer 15, `L15_stream2` recovers `11/32` vs. **`1/32`** for both `L15_rand_quarter` and `L15_rand_three_quarters` (3× larger random subspace!). On Loom, `L15_matrix_eq_dim_rand` (`0/32`) and `L15_matrix_eq_energy_rand` (`0/32`) fail recovery, confirming high-rank distributed coding *inside* the active vertical channel on both architectures.
