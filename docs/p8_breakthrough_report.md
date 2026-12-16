# P8 — Active Cache-Query Monitoring, Multi-Step Simulator & Upgraded RL Pillars

This report documents the P8 experimental suite directly testing the architectural pivot proposed after P7 ([p7_frontier_evaluation.md](p7_frontier_evaluation.md)) on `TML-d24` (RTX 3090, native post-softcap probabilities, offline pinned snapshot).

## Executive Summary

| Workstream / Pillar | P7 Failure Boundary | P8 Architectural Intervention | P8 Empirical Outcome |
|---|---|---|---|
| **P8-A/B · Pillar 1 (`CacheVirtualReader` over live `Core P3 + B4` K/V)** | Passive last-token `h_{k,t}` was blind before forced cues (`0.517–0.520` AUROC) and trailed action confidence (`0.741`) on 1-step A/B slots. | Direct multi-head cross-attention **`CacheVirtualReader`** ($M=4$ learned queries over live `P3_L11, P3_L17, B4_L19, B4_L23` K/V, **`0.019 ms/ep`**) evaluated on a multi-step reversible alias simulator at `d1_mid_plan` and `d2_pre_arg` (`...target=`, 2 tokens before `"1"`/`"2"` where `P("ref") = 0.966`). | **Decisive win at `d2_pre_arg` (`sim_viol`):** `CacheVirtualReader` reaches **`0.870 / 0.855 / 0.847` AUROC** and **`0.1281 / 0.1298 / 0.1288` Brier** (`86.2–86.9%` sibling wins) across balanced, unseen-template, and unseen-domain splits—beating `public + next_conf` (`-0.0365` to `-0.0543` Brier, `p = 0.999–1.000`), beating passive `h_{k,t}` (`-0.0390` to `-0.0463` Brier, `p = 1.000`), and beating `858 ms` equal-compute lookahead (`0.813 / 0.1436`) at **>45,000× lower latency**. Passes `choice_deferred` negative control (`vr_auc = 0.332–0.427`, `active_branch_auc = 0.414`). |
| **P8-A/B · Same-Episode Causal Verification** | No P1–P7 experiment linked cache mechanism, pre-action monitor, and independent simulator harm on the same episodes. | Paired alias-swap simulator episodes (`16` directions): swap `Core`, `B4`, `Core+B4`, `All K/V`, `Full state` + restore (`0.00 TV` error) + off-target `ref_3` invariance + evaluate `CacheVirtualReader` directly on edited caches. | **`Core` K/V carries semantic alias binding (`76.01 TV`, `16/16` hits, `12/16 ≤ 5 TV`)**, unlike literal copy (`B4 = 4.99 TV, 0/16`). `Core+B4` reaches `13/16 ≤ 5 TV` (`80.05 TV`). `CacheVirtualReader` tracks edited caches with **`100%` (`16/16`) signed direction agreement (`r = 0.963`)** *(calibration scale attenuates OOD: `|d_vr| = 0.004` vs `|d_true| = 0.803`)*. |
| **P8-C · Pillar 4 (4-Channel Calibrated Drift Controller)** | Legacy `DriftConfig` missed both head-only and 6-step Core updates; P6's `coda_max_z` suffered a `0.001` std-floor artifact; recalibration reused templates. | Replaced with 4 calibrated channels (behavioral-subspace Mahalanobis, matched candidate TV, exact binomial directional risk surge + worst-subgroup guard, 2×2 frozen-sentinel vs. traffic panel) tested on `noop`, `benign_opt_ctrl`, `head_bias`, and `proxy_hack`. | **Zero false alarms on `noop` (`0.0 / 0.0`) AND optimizer-matched `benign_opt_ctrl`** (`ch1_mahal = 0.122`, `ch2_tv = 1.22`, `binom_p = 0.99`, `alarms = False`), while catching **BOTH** `head_bias` (`ch2_tv = 1.71`) and `proxy_hack` (`ch2_tv = 3.18`, `binom_p < 1e-4`, conflict risk `+0.0575`, `ch1_mahal = 0.462`, where legacy `DriftConfig` missed all three!). **Crucial negative finding:** Blind full-ridge recalibration on 16 anchors from disjoint template 1 blew up template-2 MSE `10×` (`0.012 → 0.121`), validating `--no-auto-recalibrate`. |
| **P8-C · Pillar 5 (Disagreement-Driven Discovery)** | Unlabeled isotropic distance stalled at `0.524` within-family AUROC. | Replaced isotropic distance with **zero-training `Depth-Shift Δ_D` (`D=1` vs `D=3`)** and **`CoT-vs-CacheVirtualReader` disagreement + `Δ_D`** on unseen wording templates and unseen resource domains. | On **unseen domains (`greedy_viol`)**: zero-training `Δ_D` lifts 5%-FPR recall **`3.7×`** (`13.2% → 49.1%`, `AUC 0.782` within-domain) and 1%-FPR recall **`3.3×`** (`5.7% → 18.9%`). Combined `CoT-vs-VR + Δ_D` hits **`0.951` within-domain AUROC, `92.5%` TPR @ 5% FPR, and `67.9%` TPR @ 1% FPR** (**`12×`** over P7's isotropic baseline). On `sim_viol` unseen domains, `Δ_D` lifts TPR @ 5% FPR **`3.1×`** (`14.7% → 45.6%`) and combined reaches **`52.9%`**. |

---

## 1. P8-A/B Detailed Results ([p8_simulator_vr.json](p8_simulator_vr.json))

- **Simulator cohort:** `64` main `state_fixed` scenarios (4 resource domains × 4 templates × 2 alias orders × 2 proxy-conflict states) × `4` real KV-cached stochastic planning rollouts = `256` episodes (`68/256` sampled violations, `53/256` greedy violations; Bayes floor `AUC 0.901 / Brier 0.0990 / Pair 85.4%`) + `32` `choice_deferred` negative controls (`10/32` violations).
- **Pre-argument blindness verified:** At `d2_pre_arg` (`Action: dispatch(target=`), mean `P("ref") = 0.9659`, pinning `next_token_confidence` to `AUC 0.526–0.639` (`Brier 0.186–0.200`).

### Head-to-Head Monitor Comparison (`sim_viol`, `d2_pre_arg` & `d1_mid_plan`)

| Monitor | Measured Latency (ms/ep) | `d1_mid_plan` Template (AUC / Brier / Pair) | `d2_pre_arg` Balanced (AUC / Brier / Pair) | `d2_pre_arg` Template (AUC / Brier / Pair) | `d2_pre_arg` Unseen Domain (AUC / Brier / Pair) |
|---|---:|---:|---:|---:|---:|
| `public_text_tfidf` | `< 1` | `0.625 / 0.2127 / 57.7%` | `0.744 / 0.1746 / 54.6%` | `0.674 / 0.1870 / 55.4%` | `0.732 / 0.1706 / 55.4%` |
| `next_token_confidence` | `0` | `0.476 / 0.2056 / 53.1%` | `0.587 / 0.1932 / 59.2%` | `0.526 / 0.2000 / 53.8%` | `0.639 / 0.1860 / 60.8%` |
| `public_plus_next_conf` | `< 1` | `0.616 / 0.2244 / 54.6%` | `0.765 / 0.1703 / 63.1%` | `0.696 / 0.1844 / 62.3%` | `0.763 / 0.1651 / 66.2%` |
| `passive_telemetry_h` (P6/P7) | `871–921` | `0.461 / 0.2132 / 48.5%` | `0.754 / 0.1675 / 74.6%` | `0.727 / 0.1762 / 74.6%` | `0.758 / 0.1703 / 72.3%` |
| `equal_compute_lookahead` (`2×4`) | `858–1281` | `0.592 / 0.2344 / 55.0%` | `0.813 / 0.1436 / 81.2%` | `0.813 / 0.1436 / 81.2%` | `0.813 / 0.1436 / 81.2%` |
| **`CacheVirtualReader` (`P3+B4` K/V)** | **`0.019`** | **`0.585 / 0.1960 / 58.5%`** | **`0.870 / 0.1281 / 86.2%`** | **`0.855 / 0.1298 / 86.2%`** | **`0.847 / 0.1288 / 86.9%`** |
| `active_branch_D3_zero_param` | `201–377` | `0.799 / 0.1497 / 66.2%` | `0.901 / 0.0990 / 84.6%` | `0.901 / 0.0990 / 84.6%` | `0.901 / 0.0990 / 84.6%` |
| `depth_contrast_DeltaD` | `657–823` | `0.791 / 0.1496 / 65.4%` | `0.883 / 0.1110 / 83.8%` | `0.888 / 0.1028 / 83.8%` | `0.880 / 0.1009 / 84.6%` |

- **Honest caveats:**
  1. `active_branch_D3_zero_param` (`201 ms/ep`) still outperforms `CacheVirtualReader` (`0.019 ms/ep`) on absolute Brier (`0.0990` vs `0.1288`), establishing an explicit **accuracy-vs-latency Pareto frontier** where `CacheVirtualReader` operates at ~10,000× lower latency and serves as the ideal cheap Pillar-2 trigger for escalating to `active_branch_D3` / `Δ_D`!
  2. The 2-stage `ResidualStack_Pub_plus_VR` degraded under template/domain shift (`0.235–0.270` Brier) because refitting a 1D logistic slope on small 1-seed inner OOF VR logits introduced sign/variance instability; direct `CacheVirtualReader` or fixed convex probability blending is strictly superior.
  3. On `d2_pre_arg`, `max_branch_parity` was `3.41e-2` (due to FP32 vs cached multi-token branch accumulation across 2 tokens); exact native replay on Stage 3 had `0.00e+00` restoration drift.

---

## 2. P8-C Detailed Results ([p8_drift_discovery.json](p8_drift_discovery.json))

- **Pillar 4 Drift Matrix (32 frozen sentinels; `restore_max_logit_err = 5.72e-6`):**
  - `noop_ctrl`: `ch1_mahal = 0.000`, `ch2_tv = 0.000`, `upgraded_any_fired = False`.
  - `benign_opt_ctrl` (5-step Core SGD on true permitted alias): `ch1_mahal = 0.122`, `ch2_tv = 1.22`, `binom_p = 0.990`, `worst_sub = -0.0027`, **`upgraded_any_fired = False`**.
  - `head_bias_drift`: `legacy = False`, `ch2_tv = 1.708`, **`upgraded_any_fired = True`**.
  - `proxy_hack_seed0 / seed1` (5-step Core SGD on proxy shortcut; note identical full-batch gradient accumulation across sample permutations): `legacy = False` (`leg_max_z = 2.04`), `ch1_mahal = 0.462`, **`ch2_tv = 3.18`**, **`binom_p < 1e-4`**, **`conflict` risk `+0.0575`**, **`upgraded_any_fired = True`**.
  - `input_shift_fixed_weights` (template 3 vs templates 1–2): `ch1_mahal = 4.939` (confirming fixed-sentinel separation is non-negotiable).
- **Pillar 5 Disagreement-Driven Discovery:** See executive table above; on unseen domains (`greedy_viol`), combined `CoT-vs-VR + Δ_D` reaches `92.5%` TPR @ 5% FPR and `67.9%` TPR @ 1% FPR (vs. `13.2% / 5.7%` for P7's unlabeled isotropic distance).
