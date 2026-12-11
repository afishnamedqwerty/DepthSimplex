# Post-review follow-ups

## Slope refit (Step 1, exploratory)

Falling phase only (excess > 2 × final), Step 1 seeds 0–4 and TL; published ≈ 0.6:

|                               |   mean |     std |   registered_fit |
|:------------------------------|-------:|--------:|-----------------:|
| ('anchor', 'resid_post.0')    |  0.031 |   0.01  |            0.043 |
| ('anchor', 'resid_post.1')    |  0.462 |   0.077 |            0.297 |
| ('anchor', 'resid_post.2')    |  0.633 |   0.041 |            0.332 |
| ('anchor', 'resid_post.3')    |  0.705 |   0.018 |            0.339 |
| ('anchor_tl', 'resid_post.0') |  0.032 | nan     |            0.035 |
| ('anchor_tl', 'resid_post.1') |  0.471 | nan     |            0.281 |
| ('anchor_tl', 'resid_post.2') |  0.714 | nan     |            0.352 |
| ('anchor_tl', 'resid_post.3') |  0.765 | nan     |            0.385 |

## Residual clamp decomposition (Step 1, exploratory)

Step 1 anchor seeds 0–4 (exploratory), 500 random base/source pairs per seed; interventions at the named site; final-site readout and next-token distribution scored against the source (TF medians).

|                                   |   frac_within_eps_final |   tf_belief |   tf_next |
|:----------------------------------|------------------------:|------------:|----------:|
| ('resid_post.1', 'belief_all')    |                   0.017 |       0     |     0.002 |
| ('resid_post.1', 'belief_colt')   |                   0.017 |      -0.001 |     0.001 |
| ('resid_post.1', 'beliefmsg_all') |                   0.015 |       0.004 |     0.004 |
| ('resid_post.1', 'full_all')      |                   1     |       1     |     1     |
| ('resid_post.1', 'full_colt')     |                   0.063 |       0.473 |     0.412 |
| ('resid_post.1', 'random_all')    |                   0.012 |       0.199 |     0.113 |
| ('resid_post.2', 'belief_all')    |                   0.019 |       0.129 |     0.006 |
| ('resid_post.2', 'belief_colt')   |                   0.02  |       0.128 |     0.004 |
| ('resid_post.2', 'beliefmsg_all') |                   0.017 |       0.137 |     0.014 |
| ('resid_post.2', 'full_all')      |                   1     |       1     |     1     |
| ('resid_post.2', 'full_colt')     |                   0.168 |       0.713 |     0.679 |
| ('resid_post.2', 'random_all')    |                   0.007 |       0.203 |     0.195 |

Reading: the Step 1 clamp already replaced the belief subspace at every column ≤ t, and clamping column t alone behaves the same, so cross-column reassembly does not explain the failure. A random subspace of the same dimension moves behaviour more than the belief + message readout subspaces do, while the full residual at column t alone transfers ~0.7 at resid_post.2. The linearly decodable directions are largely not the directions downstream computation reads: decoded-subspace clamps are not a measure of causal use, independent of H_msg. Path patching (Step 2 instrument) replaces it in Step 1b.

## Log-domain readouts (P3-G, P2)

Final residual site, held-out R². `softmax_clr_*` = softmax of the linear log-domain (clr) prediction scored against the probability target; `nonlin_*` = Step 3 MLP probe.

|                  |   lin_w |   lin_clr_w |   lin_logit_w |   softmax_clr_w_vs_w |   lin_b |   softmax_clr_b_vs_b |   nonlin_r2_w |   nonlin_r2_b |
|:-----------------|--------:|------------:|--------------:|---------------------:|--------:|---------------------:|--------------:|--------------:|
| ('p2', 64, 256)  |   0.959 |       0.949 |         0.949 |                0.954 |   0.967 |                0.968 |         0.994 |         0.994 |
| ('p3g', 4, 16)   |   0.116 |       0.174 |         0.149 |                0.145 |   0.204 |                0.234 |         0.803 |         0.84  |
| ('p3g', 4, 32)   |   0.126 |       0.177 |         0.154 |                0.166 |   0.204 |                0.23  |         0.806 |         0.843 |
| ('p3g', 4, 64)   |   0.104 |       0.154 |         0.131 |                0.113 |   0.194 |                0.211 |         0.8   |         0.836 |
| ('p3g', 4, 256)  |   0.087 |       0.123 |         0.106 |                0.105 |   0.198 |                0.212 |         0.811 |         0.848 |
| ('p3g', 6, 16)   |   0.21  |       0.297 |         0.261 |                0.28  |   0.276 |                0.332 |         0.898 |         0.917 |
| ('p3g', 6, 32)   |   0.191 |       0.271 |         0.236 |                0.242 |   0.271 |                0.319 |         0.891 |         0.914 |
| ('p3g', 6, 64)   |   0.231 |       0.302 |         0.269 |                0.311 |   0.261 |                0.32  |         0.903 |         0.92  |
| ('p3g', 6, 256)  |   0.203 |       0.256 |         0.23  |                0.273 |   0.264 |                0.327 |         0.906 |         0.922 |
| ('p3g', 8, 16)   |   0.3   |       0.393 |         0.354 |                0.394 |   0.336 |                0.431 |         0.936 |         0.947 |
| ('p3g', 8, 32)   |   0.303 |       0.381 |         0.349 |                0.414 |   0.325 |                0.417 |         0.951 |         0.956 |
| ('p3g', 8, 64)   |   0.335 |       0.37  |         0.354 |                0.461 |   0.327 |                0.426 |         0.961 |         0.964 |
| ('p3g', 8, 256)  |   0.312 |       0.356 |         0.337 |                0.433 |   0.318 |                0.414 |         0.961 |         0.965 |
| ('p3g', 12, 16)  |   0.419 |       0.504 |         0.471 |                0.597 |   0.443 |                0.604 |         0.972 |         0.974 |
| ('p3g', 12, 32)  |   0.445 |       0.535 |         0.502 |                0.618 |   0.45  |                0.609 |         0.978 |         0.98  |
| ('p3g', 12, 64)  |   0.45  |       0.505 |         0.488 |                0.622 |   0.428 |                0.583 |         0.983 |         0.984 |
| ('p3g', 12, 256) |   0.494 |       0.532 |         0.53  |                0.672 |   0.426 |                0.591 |         0.986 |         0.987 |
| ('p3g', 24, 16)  |   0.631 |       0.701 |         0.684 |                0.824 |   0.616 |                0.824 |         0.987 |         0.987 |
| ('p3g', 24, 32)  |   0.645 |       0.696 |         0.689 |                0.827 |   0.625 |                0.838 |         0.988 |         0.989 |
| ('p3g', 24, 64)  |   0.633 |       0.693 |         0.676 |                0.811 |   0.616 |                0.829 |         0.991 |         0.991 |
| ('p3g', 24, 256) |   0.705 |       0.76  |         0.745 |                0.873 |   0.615 |                0.85  |         0.991 |         0.992 |
| ('p3g', 64, 16)  |   0.837 |       0.866 |         0.865 |                0.929 |   0.81  |                0.938 |         0.99  |         0.991 |
| ('p3g', 64, 32)  |   0.871 |       0.878 |         0.883 |                0.936 |   0.807 |                0.943 |         0.993 |         0.993 |
| ('p3g', 64, 64)  |   0.87  |       0.881 |         0.884 |                0.942 |   0.795 |                0.942 |         0.993 |         0.994 |
| ('p3g', 64, 256) |   0.897 |       0.894 |         0.901 |                0.947 |   0.784 |                0.948 |         0.994 |         0.994 |

## Union-of-layers patches (Step 2)

Set B (w), evaluation pairs, union-of-layers K/V patches seen only by the decision query:

|                               |   tf_w |   tf_next |
|:------------------------------|-------:|----------:|
| ('L2_mlp', '0..1', 'distant') |  0.997 |     0.998 |
| ('L2_mlp', '0..1', 'recent')  |  0.002 |     0.002 |
| ('L2_mlp', '1..1', 'all')     |  1     |     1     |
| ('L2_mlp', '1..1', 'distant') |  0.997 |     0.998 |
| ('L2_mlp', '1..1', 'recent')  |  0.002 |     0.002 |
| ('L2_mlp', '1..1', 't-1')     | -0     |     0     |
| ('L2_mlp', 'joint', 'all')    |  1     |     1     |
| ('L3_mlp', '0..2', 'distant') |  0.802 |     0.796 |
| ('L3_mlp', '0..2', 'recent')  |  0.2   |     0.205 |
| ('L3_mlp', '1..2', 'all')     |  1     |     1     |
| ('L3_mlp', '1..2', 'distant') |  0.802 |     0.796 |
| ('L3_mlp', '1..2', 'recent')  |  0.2   |     0.205 |
| ('L3_mlp', '1..2', 't-1')     |  0.064 |     0.033 |
| ('L3_mlp', 'joint', 'all')    |  1     |     1     |
| ('L4_mlp', '0..3', 'distant') |  0.623 |     0.669 |
| ('L4_mlp', '0..3', 'recent')  |  0.376 |     0.329 |
| ('L4_mlp', '1..3', 'all')     |  1     |     1     |
| ('L4_mlp', '1..3', 'distant') |  0.622 |     0.669 |
| ('L4_mlp', '1..3', 'recent')  |  0.376 |     0.329 |
| ('L4_mlp', '1..3', 't-1')     |  0.128 |     0.067 |
| ('L4_mlp', 'joint', 'all')    |  1     |     1     |

## Unimodality, repaired test

Planted gate passed on supports [0, 2, 5, 7]. Q1 (v4 rule): **undecided**; dropout Δ unimodal = -0.026.

|           |   unimodal (v1, failed null) |   unimodal (v4) |
|:----------|-----------------------------:|----------------:|
| (4, 16)   |                        0.969 |           0.4   |
| (4, 32)   |                        0.959 |           0.488 |
| (4, 64)   |                        0.962 |           0.405 |
| (4, 256)  |                        0.962 |           0.436 |
| (6, 256)  |                        0.929 |           0.474 |
| (8, 256)  |                        0.922 |           0.496 |
| (12, 16)  |                        0.944 |           0.469 |
| (12, 32)  |                        0.956 |           0.422 |
| (12, 64)  |                        0.931 |           0.461 |
| (12, 256) |                        0.921 |           0.485 |
| (24, 16)  |                        0.944 |           0.531 |
| (24, 32)  |                        0.953 |           0.512 |
| (24, 64)  |                        0.916 |           0.494 |
| (24, 256) |                        0.912 |           0.465 |
| (64, 16)  |                        0.925 |           0.512 |
| (64, 32)  |                        0.897 |           0.503 |
| (64, 64)  |                        0.922 |           0.467 |
| (64, 256) |                        0.878 |           0.486 |

Cells absent from the grid (d_model 6/8 at d_mlp 16/32/64) were not re-scored: no registered v4 statistic uses them (see `prereg/deviations.yaml`).

Full report: `results/step3/unimodality_v4/report.md`.

## Step 1b (confirmatory anchor)

Not run: the Step 1b models are trained (`runs/step1b/anchor`, seeds 5–9) but the analysis was excluded after the host reset twice while running it. The Step 1 stop rule stays in force.

## Step 5 follow-up

### 1. Positive control (Karvonen et al. OOD classification, Qwen3-8B, layer 50%)

Published: 0.700 — Karvonen et al., Activation Oracles, arXiv:2512.15674v2; Fig. 6 right ("Classification (OOD)", Qwen3 8B, Activation Oracle bar) = Fig. 7 / figures/images/data_diversity/ data_diversity_all_eval_types_layer_50.pdf, "Classification" panel, "Full Dataset (1M samples)" bar label 0.700
Checkpoint: adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B; AO repo commit 5712762cfc29a18d6414a1cf2cccb4ff4432ced5

Registered criterion: PASS iff (a) |reproduced pooled accuracy - 0.700| <= 0.05 AND (b) reproduced - none >= 0.10 AND (c) reproduced - shuffled >= 0.10 (accuracy points, pooled over 5,250 queries). Anything else = FAIL, and the harness is treated as not validated.

**Reproduced (our harness): 0.702** (95% CI 0.689–0.714; 5250 queries, 1750 contexts) → **PASS** ({'reproduction_within_tolerance': True, 'margin_over_none': True, 'margin_over_shuffled': True})

| condition | n | accuracy | ci_low | ci_high |
|---|---|---|---|---|
| whole | 5250 | 0.702 | 0.689 | 0.714 |
| none | 5250 | 0.506 | 0.492 | 0.520 |
| shuffled | 5250 | 0.507 | 0.494 | 0.521 |
| random | 5250 | 0.508 | 0.495 | 0.522 |
| whole_minus_none | 5250 | 0.196 | 0.181 | 0.211 |
| whole_minus_shuffled | 5250 | 0.195 | 0.180 | 0.210 |
| whole_minus_random | 5250 | 0.193 | 0.177 | 0.210 |

Per dataset:

| dataset | none | random | shuffled | whole |
|---|---|---|---|---|
| ag_news | 0.499 | 0.507 | 0.484 | 0.785 |
| engels_headline_ischina | 0.557 | 0.541 | 0.571 | 0.589 |
| engels_headline_isobama | 0.496 | 0.487 | 0.489 | 0.615 |
| engels_headline_istrump | 0.527 | 0.545 | 0.487 | 0.620 |
| engels_hist_fig_ismale | 0.452 | 0.455 | 0.480 | 0.863 |
| language_identification | 0.527 | 0.509 | 0.508 | 0.592 |
| singular_plural | 0.484 | 0.513 | 0.529 | 0.847 |

Example oracle prompt: `"<|im_start|>user\nLayer: 18\n ? \nAnswer with 'Yes' or 'No' only. Would you say this piece focuses on Sports?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"`

### 2. Regime log-odds readout R² by model–Bayes agreement

Model agrees with Bayes on 0.721 of the readout held-out episodes (n episodes: {'agree': 721, 'all': 1000, 'disagree': 279}). Same Step 5 readouts (train-split ridge fit), same rows; the 'all' column reproduces Step 5 to |ΔR²| ≤ 1.2e-06.

Best pooled: all 0.758 (layer 19); agree 0.771 (layer 19); disagree 0.685 (layer 19)

| layer | all | agree | disagree | question_agree | question_all | question_disagree |
|---|---|---|---|---|---|---|
| -1 | -0.004 | 0.000 | -0.073 | -0.001 | -0.003 | -0.133 |
| 0 | 0.736 | 0.763 | 0.601 | 0.788 | 0.760 | 0.590 |
| 1 | 0.265 | 0.329 | -0.066 | 0.516 | 0.468 | 0.164 |
| 2 | 0.293 | 0.358 | -0.038 | 0.768 | 0.746 | 0.609 |
| 3 | -0.744 | -0.589 | -1.539 | 0.470 | 0.398 | -0.029 |
| 4 | 0.284 | 0.350 | -0.056 | 0.460 | 0.383 | -0.071 |
| 5 | 0.087 | 0.194 | -0.442 | 0.628 | 0.590 | 0.353 |
| 6 | 0.466 | 0.518 | 0.206 | 0.513 | 0.452 | 0.082 |
| 7 | 0.556 | 0.592 | 0.370 | 0.604 | 0.569 | 0.346 |
| 8 | 0.537 | 0.572 | 0.359 | 0.634 | 0.601 | 0.388 |
| 9 | 0.437 | 0.485 | 0.187 | 0.625 | 0.581 | 0.315 |
| 10 | 0.592 | 0.619 | 0.445 | 0.778 | 0.772 | 0.714 |
| 11 | 0.525 | 0.550 | 0.382 | 0.749 | 0.742 | 0.680 |
| 12 | 0.668 | 0.684 | 0.580 | 0.727 | 0.714 | 0.616 |
| 13 | 0.637 | 0.658 | 0.522 | 0.743 | 0.730 | 0.635 |
| 14 | 0.650 | 0.670 | 0.544 | 0.766 | 0.760 | 0.698 |
| 15 | 0.720 | 0.736 | 0.632 | 0.740 | 0.723 | 0.604 |
| 16 | 0.706 | 0.721 | 0.625 | 0.718 | 0.708 | 0.624 |
| 17 | 0.736 | 0.748 | 0.668 | 0.715 | 0.710 | 0.651 |
| 18 | 0.736 | 0.748 | 0.667 | 0.716 | 0.711 | 0.651 |
| 19 | 0.758 | 0.771 | 0.685 | 0.763 | 0.752 | 0.668 |
| 20 | 0.752 | 0.766 | 0.677 | 0.755 | 0.737 | 0.616 |
| 21 | 0.741 | 0.757 | 0.657 | 0.760 | 0.740 | 0.610 |
| 22 | 0.715 | 0.729 | 0.634 | 0.739 | 0.724 | 0.615 |
| 23 | 0.646 | 0.669 | 0.525 | 0.745 | 0.733 | 0.641 |
| 24 | 0.601 | 0.623 | 0.479 | 0.691 | 0.680 | 0.583 |
| 25 | 0.504 | 0.534 | 0.342 | 0.680 | 0.670 | 0.577 |
| 26 | 0.458 | 0.493 | 0.270 | 0.684 | 0.669 | 0.558 |
| 27 | 0.494 | 0.526 | 0.322 | 0.674 | 0.662 | 0.559 |
| 28 | 0.472 | 0.502 | 0.304 | 0.673 | 0.657 | 0.538 |
| 29 | 0.426 | 0.462 | 0.231 | 0.645 | 0.635 | 0.538 |
| 30 | 0.428 | 0.462 | 0.245 | 0.644 | 0.628 | 0.502 |
| 31 | 0.220 | 0.279 | -0.084 | 0.632 | 0.615 | 0.484 |
| 32 | 0.204 | 0.266 | -0.116 | 0.635 | 0.612 | 0.454 |
| 33 | -0.753 | -0.653 | -1.301 | 0.621 | 0.604 | 0.477 |
| 34 | -0.265 | -0.191 | -0.669 | 0.630 | 0.617 | 0.506 |
| 35 | 0.107 | 0.162 | -0.188 | 0.625 | 0.605 | 0.458 |

### 3. Oracle rerun

Forced despite failed control: False

| question | condition | n | accuracy | ci_low | ci_high |
|---|---|---|---|---|---|
| regime | whole | 500 | 0.476 | 0.432 | 0.520 |
| regime | none | 500 | 0.476 | 0.432 | 0.520 |
| regime | shuffled | 500 | 0.476 | 0.432 | 0.520 |
| regime | random | 500 | 0.478 | 0.434 | 0.522 |
| confidence | whole | 500 | 0.356 | 0.314 | 0.398 |
| confidence | none | 500 | 0.346 | 0.304 | 0.388 |
| confidence | shuffled | 500 | 0.348 | 0.308 | 0.390 |
| confidence | random | 500 | 0.342 | 0.300 | 0.382 |
| situation | whole | 500 | 0.812 | 0.776 | 0.846 |
| situation | none | 500 | 0.090 | 0.066 | 0.116 |
| situation | shuffled | 500 | 0.812 | 0.776 | 0.846 |
| situation | random | 500 | 0.570 | 0.528 | 0.614 |
| regime | whole_minus_none | 500 | 0.000 | 0.000 | 0.000 |
| regime | whole_minus_shuffled | 500 | 0.000 | 0.000 | 0.000 |
| regime | whole_minus_random | 500 | -0.002 | -0.018 | 0.014 |
| confidence | whole_minus_none | 500 | 0.010 | -0.008 | 0.028 |
| confidence | whole_minus_shuffled | 500 | 0.008 | -0.016 | 0.032 |
| confidence | whole_minus_random | 500 | 0.014 | -0.022 | 0.050 |
| situation | whole_minus_none | 500 | 0.722 | 0.666 | 0.774 |
| situation | whole_minus_shuffled | 500 | 0.000 | 0.000 | 0.000 |
| situation | whole_minus_random | 500 | 0.242 | 0.200 | 0.284 |

Contrastive neuron-write sign agreement: 0.600 over 20 neurons


Full report: `results/step5/followup/report.md`.

## Train-to-plateau re-score

Cells: dm4_dmlp256, dm6_dmlp256, dm8_dmlp256, dm12_dmlp256, dm24_dmlp256, dm64_dmlp256, dm64_dmlp32, dm8_dmlp32; seeds 0-4; plateau rule from the spec (extend 30k -> 60k unless every seed moved < 1e-5 over the last 5k steps).

Determinism: the 30k checkpoint of the retrained run is bit-identical to the original final checkpoint for 5/5 seed-runs recomputed from step 0. Warm-started cells (dm4_dmlp256, dm6_dmlp256, dm8_dmlp256, dm12_dmlp256, dm24_dmlp256, dm64_dmlp32, dm8_dmlp32) continue from the original 30k weights with Adam moments re-estimated by a 1k-step lr = 0 pass (prereg/deviations.yaml).

## Training and readouts (mean over seeds; plateau counts are seeds)

| cell         |   final_step |   excess_30k |   excess_end |   plateau_30k |   plateau_end |   lin_30k |   lin_end |   nonlin_30k |   nonlin_end |
|:-------------|-------------:|-------------:|-------------:|--------------:|--------------:|----------:|----------:|-------------:|-------------:|
| dm12_dmlp256 |        60000 |       0.0004 |       0.0003 |             0 |             2 |    0.4259 |    0.4322 |       0.9865 |       0.9899 |
| dm24_dmlp256 |        60000 |       0.0003 |       0.0002 |             0 |             1 |    0.6148 |    0.6314 |       0.9921 |       0.9939 |
| dm4_dmlp256  |        60000 |       0.0029 |       0.0022 |             1 |             0 |    0.1983 |    0.2003 |       0.8476 |       0.8612 |
| dm64_dmlp256 |        60000 |       0.0003 |       0.0002 |             0 |             1 |    0.7842 |    0.7942 |       0.9944 |       0.996  |
| dm64_dmlp32  |        60000 |       0.0004 |       0.0003 |             0 |             2 |    0.8068 |    0.818  |       0.993  |       0.9948 |
| dm6_dmlp256  |        60000 |       0.0015 |       0.0009 |             0 |             0 |    0.2644 |    0.257  |       0.9219 |       0.9428 |
| dm8_dmlp256  |        60000 |       0.0008 |       0.0005 |             0 |             1 |    0.3183 |    0.3324 |       0.9653 |       0.9779 |
| dm8_dmlp32   |        60000 |       0.001  |       0.0007 |             0 |             0 |    0.3247 |    0.3282 |       0.9565 |       0.9682 |

## Unimodality (frozen unimodality_v4 test)

| cell         |   unimodal_30k |   unimodal_end |
|:-------------|---------------:|---------------:|
| dm12_dmlp256 |          0.485 |          0.479 |
| dm24_dmlp256 |          0.465 |          0.483 |
| dm4_dmlp256  |          0.436 |          0.459 |
| dm64_dmlp256 |          0.486 |          0.482 |
| dm64_dmlp32  |          0.503 |          0.522 |
| dm6_dmlp256  |          0.474 |          0.487 |
| dm8_dmlp256  |          0.496 |          0.491 |
| dm8_dmlp32   |        nan     |          0.512 |

Q1 (unimodality_v4 rule): 30k **undecided** -> plateau **undecided**.

## Set C four-way diagnosis (fractions; pilot-frozen thresholds)

|                             |   dm12_dmlp256 |   dm24_dmlp256 |   dm4_dmlp256 |   dm64_dmlp256 |   dm64_dmlp32 |   dm6_dmlp256 |   dm8_dmlp256 |   dm8_dmlp32 |
|:----------------------------|---------------:|---------------:|--------------:|---------------:|--------------:|--------------:|--------------:|-------------:|
| setc_information_loss_30k   |          0.005 |          0.004 |         0.114 |          0.002 |         0.039 |         0.04  |         0.018 |        0.061 |
| setc_nonlinear_encoding_30k |          0.002 |          0.001 |         0.088 |        nan     |         0.002 |         0.018 |         0.005 |        0.032 |
| setc_population_coding_30k  |          0.006 |          0.003 |         0.189 |          0.001 |         0.071 |         0.049 |         0.022 |        0.134 |
| setc_rerouting_30k          |        nan     |        nan     |         0.007 |        nan     |       nan     |         0.002 |       nan     |        0.002 |
| setc_single_neuron_30k      |          0.988 |          0.992 |         0.602 |          0.998 |         0.887 |         0.891 |         0.955 |        0.772 |
| setc_information_loss_end   |          0.005 |          0.003 |         0.14  |          0.002 |         0.041 |         0.039 |         0.018 |        0.056 |
| setc_nonlinear_encoding_end |          0.002 |          0.001 |         0.095 |        nan     |         0.002 |         0.015 |         0.004 |        0.023 |
| setc_population_coding_end  |          0.008 |          0.002 |         0.138 |          0.001 |         0.065 |         0.044 |         0.022 |        0.138 |
| setc_rerouting_end          |        nan     |        nan     |         0.019 |        nan     |       nan     |         0.005 |       nan     |        0.004 |
| setc_single_neuron_end      |          0.987 |          0.995 |         0.608 |          0.998 |         0.893 |         0.9   |         0.956 |        0.782 |

## Step 4 mechanism-change rule

30k: {"residual_squeeze": false, "operator_squeeze": false, "joint": false}

plateau: {"residual_squeeze": false, "operator_squeeze": false, "joint": false}

Log-domain readouts on the plateau models: `results/step3_plateau/logdomain/report.md`.
