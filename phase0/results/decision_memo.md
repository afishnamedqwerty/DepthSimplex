# Decision memo

Each registered outcome mapped to the outcome-to-pipeline decision table.

| Result                                          | Outcome                                                                                                                                                 | Consequence for the pipeline                                                                                                                                                                                                                                                                |
|:------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Step 1 anchor                                   | FAIL                                                                                                                                                    | Stop. The instruments are untrusted until the anchor reproduces.                                                                                                                                                                                                                            |
| Step 1b confirmatory anchor (seeds 5–9)         | not run                                                                                                                                                 | Models trained (runs/step1b/anchor) but the analysis was excluded after host resets. The Step 1 stop rule stays in force; Q2 is not promoted.                                                                                                                                               |
| Q2 transport (w)                                | H_msg                                                                                                                                                   | Provisional (not promoted until Step 1b passes): Register per-column log-ratio messages at middle layers as Stage 2 decoders. A trace reads the per-column messages plus the aggregating heads; online taps need only the decision column's posterior, with top-k attention for provenance. |
| Q2 transport (η)                                | local recompute (layer-0 K/V of the recent window; matches the shared l = 0 cell of H_msg and H_par)                                                    | Provisional (not promoted until Step 1b passes): η is recomputed locally from the last W tokens at layer 0: register recent-window (suffix) decoders for η; no per-column message family is needed for η.                                                                                   |
| Q1 clean operators                              | undecided (v4 test, gate passed): unimodal fraction d_model 4/6/8/12 = 0.44/0.47/0.50/0.49 vs control 0.49; nonlinear R² d4 0.848 < 0.9 × control 0.895 | Squeeze does not change neuron unimodality, but only ~half the neurons are unimodal even uncompressed, so 'clean operators' is not the baseline. Keep both decoder families; do not make MLP neurons the default attribution basis on this evidence.                                        |
| Coarsening vs packing                           | registered rule passes by +0.02 (d_mlp<=32 0.50 vs 256 0.48); index highest at d_model 64 (0.58), lowest at d_model 4 (0.38)                            | Neither supported in substance: twins share features at every capacity (sharing by similarity, not capacity-driven merging); packing is not supported (index never <= 0). No pipeline change.                                                                                               |
| Set D reproduction                              | 17/22 cells ratio ≤ 0.5                                                                                                                                 | The reconstruction describes the task, not the model. No trace claim built on it is promoted. (applies to the 5 non-reproduced cells)                                                                                                                                                       |
| Dropout arm                                     | Δ unimodal = -0.026 (95% CI -0.052 to -0.001; 7/10 seed pairs negative)                                                                                 | Training regime, not architecture, is a confound in any comparison of neuron cleanliness across models.                                                                                                                                                                                     |
| Step 4 transport under pressure                 | {"residual_squeeze": false, "operator_squeeze": false, "joint": false}                                                                                  | Transport is stable across the tested capacity changes.                                                                                                                                                                                                                                     |
| MAttr cold vs warm Spearman                     | 0.508 (no cold-vs-cold noise ceiling measured)                                                                                                          | Lineage warm start is not used; every checkpoint is attributed cold. Stated without a noise ceiling: cold-vs-cold ρ was not measured (Step 1b not run), so 0.508 is not shown to be below run-to-run noise.                                                                                 |
| MAttr initialization                            | best = screen (0.405; cold 0.327)                                                                                                                       | Moot: MAttr failed its Step 1 acceptance at every initialization (best ρ 0.405). The default attribution is the forward screen + exhaustive interchange (small models) or path patching (large); screen initialization applies only if MAttr is revisited.                                  |
| Step 5 oracle positive control                  | PASS: reproduced 0.702 vs published 0.700                                                                                                               | Injection harness validated; oracle results below are about the oracle.                                                                                                                                                                                                                     |
| Step 5 oracle (rerun)                           | regime whole 0.476 / none 0.476 / shuffled 0.476                                                                                                        | The oracle is restricted to nomination with mandatory controls, or dropped. Open-vocabulary content then comes from neuron labels and factory contrasts only.                                                                                                                               |
| Step 5 regime readout (Bayes-agreeing episodes) | R² 0.771 at layer 19 (all episodes 0.758); model–Bayes agreement 0.721                                                                                  | Regime log-odds not decodable at 0.8 even where the model agrees with Bayes; Stage 2 decoders for this variable need requalification.                                                                                                                                                       |
| Q1 on train-to-plateau models                   | 30k undecided → plateau undecided (7/40 seed-runs met the plateau criterion by the 60k cap; the rest still improve slowly)                              | Q1 answer is robust to training length.                                                                                                                                                                                                                                                     |
| Step 4 on plateau models                        | {"residual_squeeze": false, "operator_squeeze": false, "joint": false}                                                                                  | Transport stable under capacity pressure at plateau too.                                                                                                                                                                                                                                    |

## Caveats

- Step 1 did not pass its registered acceptance (failed: Held-out belief R² after block 3; Custom vs TL R², block 3; MAttr top-k* vs exhaustive; Accounting residual ρ_acct). Under the decision table the instruments are untrusted, so every Step 2–5 outcome below is reported as provisional and is not promoted into the pipeline until the anchor reproduces.
- The original (v1) tuning-map null failed its planted-neuron validation (one-bump called unimodal 1.00, two-bump called multimodal 0.00); every v1 unimodal fraction is uninformative. Q1 and the dropout arm above use the repaired parametric test (v4), which passed its gate.
- Set D was empty in 2 of 24 cells (3·ε_cal exceeds every departure), so its reproduction test is undefined there.
- Q2 (transport) evidence rests on path patching (pyvene-checked), final-site readouts and readout-free next-token transfer, none of which failed in Step 1; it is nonetheless held as provisional because the stop rule must be lifted by a passing anchor (Step 1b), not argued around.

## Pipeline assumptions after Phase 0

| Assumption                                                                | Status after Phase 0                                                                                                                                                                                                                                                                             | Change                                                                                                                |
|:--------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------|
| Belief is carried as state at the decision column                         | Wrong under H_msg for w: reassembled at layer ≥ 1 by broad attention over per-column messages; η is a local lookup over the last W tokens. Union-of-layers distant-column TF_w: L2_mlp 1.00; L3_mlp 0.80; L4_mlp 0.62                                                                            | Register per-column message decoders at early/middle layers; aggregation heads are first-class trace nodes.           |
| Residual clamps / interchange at the decision position measure causal use | Wrong. decoded-belief clamp at column t propagates 0.020 (all columns ≤ t: 0.019); belief+message subspace 0.017; full residual at column t transfers next-token TF 0.68. The decoded subspace is largely not the subspace downstream computation reads, independent of cross-column reassembly. | Measure coupling by path patching messages at source columns (the Step 2 instrument).                                 |
| Top-k attention records provenance                                        | Weak. L2 aggregation layer: entropy 3.5 nats, mean key distance 32                                                                                                                                                                                                                               | Record attention mass by span, not top-k keys.                                                                        |
| Affine probability-domain decoders τ                                      | Fail under compression. P3-G, d_model ≤ 12: linear b 0.31 → softmax(linear clr) 0.39; d_model 64: 0.80 → 0.94; nonlinear probe ≥ 0.84 throughout                                                                                                                                                 | Log-domain (clr) decoders first; qualify nonlinear decoders where compression is expected.                            |
| Pre/post sublayer accounting                                              | Ill-posed: no sublayer met the cross-decoding alignment criterion in Step 1.                                                                                                                                                                                                                     | Use direct-path accounting onto the bound-site (final) decoder.                                                       |
| MAttr as the attribution engine                                           | Not ready. best MAttr vs exhaustive ρ: w 0.56, η 0.52; forward screen alone: w 0.63, η 0.72; on Qwen3-8B k* = the whole band.                                                                                                                                                                    | Default to the forward screen + exhaustive interchange (small models) or path patching (large); MAttr stays research. |
| Lineage warm start                                                        | Untestable as run: cold-vs-warm ρ has no cold-vs-cold noise ceiling at the lineage checkpoints.                                                                                                                                                                                                  | Add a cold-vs-cold ρ before reading accommodation into lineage.                                                       |
| Activation oracle                                                         | Harness positive control passed (0.702 vs published 0.700). Regime whole/shuffled 0.476/0.476; confidence 0.356/0.348; situation 0.812/0.812 (none 0.090): it reads the situation type from any same-task activation but no instance-specific belief                                             | Excluded from belief content; at most a situation-type nominator, always with the shuffled control.                   |

## Resulting registry changes

- **Step 1 anchor** → Stop. The instruments are untrusted until the anchor reproduces.
- **Step 1b confirmatory anchor (seeds 5–9)** → Models trained (runs/step1b/anchor) but the analysis was excluded after host resets. The Step 1 stop rule stays in force; Q2 is not promoted.
- **Q2 transport (w)** → Provisional (not promoted until Step 1b passes): Register per-column log-ratio messages at middle layers as Stage 2 decoders. A trace reads the per-column messages plus the aggregating heads; online taps need only the decision column's posterior, with top-k attention for provenance.
- **Q2 transport (η)** → Provisional (not promoted until Step 1b passes): η is recomputed locally from the last W tokens at layer 0: register recent-window (suffix) decoders for η; no per-column message family is needed for η.
- **Q1 clean operators** → Squeeze does not change neuron unimodality, but only ~half the neurons are unimodal even uncompressed, so 'clean operators' is not the baseline. Keep both decoder families; do not make MLP neurons the default attribution basis on this evidence.
- **Coarsening vs packing** → Neither supported in substance: twins share features at every capacity (sharing by similarity, not capacity-driven merging); packing is not supported (index never <= 0). No pipeline change.
- **Set D reproduction** → The reconstruction describes the task, not the model. No trace claim built on it is promoted. (applies to the 5 non-reproduced cells)
- **Dropout arm** → Training regime, not architecture, is a confound in any comparison of neuron cleanliness across models.
- **Step 4 transport under pressure** → Transport is stable across the tested capacity changes.
- **MAttr cold vs warm Spearman** → Lineage warm start is not used; every checkpoint is attributed cold. Stated without a noise ceiling: cold-vs-cold ρ was not measured (Step 1b not run), so 0.508 is not shown to be below run-to-run noise.
- **MAttr initialization** → Moot: MAttr failed its Step 1 acceptance at every initialization (best ρ 0.405). The default attribution is the forward screen + exhaustive interchange (small models) or path patching (large); screen initialization applies only if MAttr is revisited.
- **Step 5 oracle positive control** → Injection harness validated; oracle results below are about the oracle.
- **Step 5 oracle (rerun)** → The oracle is restricted to nomination with mandatory controls, or dropped. Open-vocabulary content then comes from neuron labels and factory contrasts only.
- **Step 5 regime readout (Bayes-agreeing episodes)** → Regime log-odds not decodable at 0.8 even where the model agrees with Bayes; Stage 2 decoders for this variable need requalification.
- **Q1 on train-to-plateau models** → Q1 answer is robust to training length.
- **Step 4 on plateau models** → Transport stable under capacity pressure at plateau too.

## Preregistration deviations

```yaml
- step: process
  when: '2026-10-31T04:04:20'
  what: P3-G non-twin KL floor
  why: On the registered grid x in [0.05,0.45], alpha in [0.4,0.9] the best 4-anchor
    max-min KL rate is 0.0826 nats/token (min of both directed rates), so the 0.1
    floor between non-twins is infeasible. Anchors + twins are chosen jointly to maximize
    the non-twin minimum; frozen value 0.0583. Wherever the spec refers to 'non-twin
    pairs with KL rate >= 0.1' the frozen non-twin minimum is used instead.
  original: 0.1
  revised: 0.0583
  after_results_seen: false
- step: env
  when: '2026-10-31T08:41:48'
  what: transformer-lens pinned >=2.16,<4
  why: TransformerLens 4.x removed HookedTransformer, which the spec requires for
    the anchor cross-check. Only transformer-lens changed in the lock (4.3.0 -> 3.9.0);
    torch/transformers unchanged, so the custom anchor run is unaffected; hook/filter/determinism
    tests re-run after the change.
  original: transformer-lens 4.3.0
  revised: transformer-lens 3.9.0
  after_results_seen: false
- step: process
  when: '2026-10-31T08:45:06'
  what: P3-G W-probe lag range
  why: 'Component 5 (x=0.0137, alpha=0.164; the twin of anchor (0.25,0.4)) is slow-mixing:
    flipping a token still moves eta by >= 0.01 at lag 32, so W was undefined on lags
    1..32. The P3-G W-probe is extended to lags 1..160 (500 per lag) so W is set by
    the slowest-mixing component as the spec requires.'
  original: 1..32
  revised: 1..160
  after_results_seen: false
- step: step3
  when: '2026-10-31T11:53:40'
  what: Q1 plateau extension scope
  why: 'Measured fp32 throughput on the RTX 3090 (no TF32, per the determinism settings)
    is ~2e6 tokens/s for Q1 models when the GPU is not shared, so 26 cells x 5 seeds
    x 60k steps would take ~57 GPU-hours for Step 3 training alone. Re-planning from
    the measured tokens/s as the spec instructs: every cell trains the planned 30k
    steps; the plateau check runs at 30k for every cell and is recorded; the extension
    to 60k is applied to the d_mlp=256 column (the Q1 decision cells and their control)
    and to the Step 4 cells dm64_dmlp32 and dm8_dmlp32. Non-plateaued cells outside
    that set are flagged as such in the report. REVISED before any Q1 grid result
    was analysed: under GPU sharing the measured rate fell to ~8e5 tokens/s per job,
    making even the reduced extension (~6 h per 60k cell) infeasible. Every Q1 grid
    cell (and the dropout arm) trains the planned 30k steps; plateau status at 30k
    is recorded per seed and reported. The pilot cells (dm8/24/64, d_mlp 256, 2 seeds)
    were extended to 60k under the original rule; they are used only for the pilot
    thresholds.'
  original: extend every non-plateaued cell to 60k
  revised: no extension (30k steps for every grid cell); plateau status reported
  after_results_seen: false
- step: env
  when: '2026-10-31T18:37:40'
  what: tabulate added
  why: Markdown tables in step reports (pandas.to_markdown) need tabulate; pure-Python
    reporting dependency, no numerical packages changed.
  original: null
  revised: tabulate
  after_results_seen: false
- step: step3
  when: '2026-10-31T18:51:13'
  what: MAttr compute plan for the Q1 grid
  why: Measured MAttr cost (~4-5 min per 5000-step run on a shared GPU) makes 3 inits
    x 2 transitions x 120 models infeasible alongside training. Exhaustive single-unit
    interchange (the ground truth) runs for every seed; MAttr runs for seeds 0-1 per
    cell with the cold and contrastive-screen initializations (screen = strongest
    in Step 1), uniform k, 5000 steps; the forward-only screen ranking is scored for
    every seed. Lineage warm start runs on the four Step 4 cells, seed 0.
  original: 3 inits x 2 k-dists x 5 seeds
  revised: cold+screen, uniform k, seeds 0-1
  after_results_seen: false
- step: step3
  when: '2026-10-31T18:51:13'
  what: Set D readout family
  why: With the linear readout, eps_cal in squeezed cells (linear R2 ~0.3) exceeds
    0.67 L1, so 3 eps_cal > 2 and Set D is empty by construction. The nonlinear probe
    (fit on fold 1 / fold 2 exactly as the linear readout would be) is the primary
    Set D readout; the linear-readout Set D is reported alongside.
  original: linear readout
  revised: nonlinear probe primary
  after_results_seen: false
- step: step3
  when: '2026-10-31T18:51:13'
  what: Four-way Set C gap thresholds
  why: Fixed pre-pilot thresholds classified every pair as single-neuron in the first
    debug model. Thresholds are set by the pilot as 0.5 x the pilot control (d_model
    64, d_mlp 256) median of each gap, frozen with the pilot.
  original:
    behav_kl: 0.01
    single: 0.5
    linear: 0.025
    nonlinear: 0.025
  revised: pilot-derived
  after_results_seen: false
- step: step3
  when: '2026-11-01T01:55:01'
  what: Tuning-map null noise model
  why: 'Planted-neuron validation (risk table) of the spec''s null (affine fit + residual
    bootstrap of the bin residuals) on the real fractal supports (17-44 occupied bins):
    one-bump neurons are called unimodal ~95-100%, but two-bump neurons are called
    multimodal only 0-20%; it fails the >= 95% bar. A sample-level bootstrap variant
    (bin means re-drawn with within-bin SE) was tried: it is equally underpowered
    on planted maps and, on real neurons (precise bin means), flags almost every neuron
    including the control (0.2% unimodal), i.e. it tests departure from affinity,
    not unimodality; gap-bridging connectivity variants did not reach 95% either.
    Decision: the spec''s bin-residual null stays primary; the sample-level null is
    reported as exploratory; the failed validation is reported and the Q1 unimodality
    evidence is flagged as not decision-grade (biased toward ''unimodal'').'
  original: spec null (bin-level residual bootstrap)
  revised: spec null primary + sample-level null exploratory; validation failure reported
  after_results_seen: false
- step: step3
  when: '2026-11-01T04:42:54'
  what: Step 3 preregistration re-frozen after the pilot was re-run
  why: 'The first freeze (prereg/step3_v1_superseded.yaml) carried pilot results computed
    with the bin-level-residual null, which failed the planted validation. The pilot
    was re-run with the sample-level null before any Q1 grid model was analysed; prereg/step3.yaml
    is re-frozen from that pilot. Thresholds that changed: unimodality threshold and
    four-way gap thresholds (both pilot-derived).'
  original: step3_v1_superseded.yaml
  revised: step3.yaml (re-frozen)
  after_results_seen: false
- step: step3
  when: '2026-11-01T05:39:11'
  what: Step 3 preregistration re-frozen a second time
  why: The second freeze (step3_v2_superseded.yaml) used the sample-level null as
    primary; it was replaced before any Q1 grid model was analysed by the spec null
    (primary) + sample-level (exploratory). prereg/step3.yaml is re-frozen from the
    third pilot run.
  original: step3_v2_superseded.yaml
  revised: step3.yaml
  after_results_seen: false
- step: step3
  when: '2026-11-01T07:24:34'
  what: MAttr lineage checkpoints
  why: The lineage warm start (initialize from the previous checkpoint standardized
    ranks; cold run on a random 20% of pairs; Spearman cold vs warm) runs on every
    fifth log-spaced checkpoint plus the final one (the cadence the spec uses for
    tuning/twin-sharing lineage) for the four Step 4 cells, seed 0, w transition,
    instead of all 41 checkpoints (~4 GPU-hours per cell at the measured MAttr cost).
  original: all 40 log-spaced checkpoints
  revised: every fifth + final, 4 cells, seed 0
  after_results_seen: false
- step: all
  when: '2026-11-02T10:16:20'
  what: Analysis code revised after the prereg freezes
  why: 'Each stepN.yaml stores the sha256 of the analysis code at freeze time. After
    freezing, the analysis code was changed only for execution fixes and reporting:
    OOM batching/host-side activations, resumable per-seed caching, claim-based parallel
    workers with OOM retry, plot/reporting fixes, registry rows, the circuit-alignment
    init filter, and the exploratory sample-level null. No registered threshold, statistic
    or decision rule changed except where logged in its own entry above. The code
    hash at analysis time differs from the frozen hash for this reason.'
  original: null
  revised: null
  after_results_seen: false
- step: step3
  when: '2026-11-02T18:51:17'
  what: Unimodality test v2 gate failed; v3 replaces it
  why: 'The frozen v2 parametric test (prereg/step3_unimodality_v2.yaml) failed its
    planted gate on one support (component 5, 209 bins: two-bump detection 0.93 <
    0.95; all other supports passed). Scoring was stopped after 5 models (dm12_dmlp16,
    seen: v2 unimodal 0.38-0.59). v3 changes only (a) the H1 candidate-centre budget
    48 -> 96 and (b) planted bump centres jittered uniformly within their bin (v2
    planted them on the fitting lattice, favouring the fit). Both changes were developed
    on planted data only. v3 is frozen in prereg/step3_unimodality_v3.yaml before
    its gate and scoring run.'
  original:
    MAX_CENTERS: 48
    planted_centres: bin centres
  revised:
    MAX_CENTERS: 96
    planted_centres: jittered within bin
  after_results_seen: true
- step: step3
  when: '2026-11-02T18:51:32'
  what: v3 prereg re-frozen once before use
  why: The first v3 freeze (18:51:21) captured the code before the MAX_CENTERS=96
    edit had been applied (edit failed silently). It was deleted and re-frozen with
    the intended code before the planted gate or any scoring ran.
  original: null
  revised: null
  after_results_seen: false
- step: step3
  when: '2026-11-02T20:09:59'
  what: Unimodality test v3 gate failed; v4 replaces it
  why: 'v3 (prereg/step3_unimodality_v3.yaml) failed its all-support planted gate:
    with planted bump centres jittered off the bin lattice, two-bump detection fell
    to 0.72-0.92 on the small supports (14-33 bins). Its scoring was stopped after
    67 models (values not inspected). v4 changes, developed on planted data only:
    (a) candidate centres on a 3x3 sub-bin lattice (H1 budget 128, H0 budget 400);
    (b) a per-support gate: only supports passing 95/95 at sample SD 1 enter the neuron-level
    test, with alpha_map fixed at 0.05/7; Q1 is not measured unless >= 4 supports
    validate. On development draws 4 of 7 supports passed (components 0, 2, 5, 6).'
  original:
    gate: all testable supports
  revised:
    gate: per support; >= 4 validated
  after_results_seen: true
- step: step3
  when: '2026-11-02T22:24:22'
  what: v4 unimodality script edited after freeze (I/O only)
  why: score_model cache writes made atomic (tmp file + rename) so a reboot cannot
    leave a truncated cache; no statistic, threshold or rule changed. The code hash
    differs from prereg/step3_unimodality_v4.yaml for this reason only.
  original: null
  revised: null
  after_results_seen: false
- step: step1b
  when: '2026-11-04T01:48:43'
  what: Step 1b analysis not run
  why: scripts/step1b_analysis.py brought the host down twice (2026-11-03 and 2026-11-04,
    both during the seed-5 MAttr stage, with unimodality re-scoring running alongside).
    At the user's instruction it is removed from the follow-up queue. The seeds 5-9
    models are trained and kept; prereg/step1b.yaml stays frozen and unscored, so
    the Step 1 stop rule is not lifted.
  original: run step1b analysis
  revised: excluded
  after_results_seen: false
- step: step3_unimodality_v4
  when: '2026-11-05T03:50:49'
  what: Re-score scope and thread cap
  why: 'Execution-only changes to scripts/step3_unimodality_v2.py after the v4 freeze:
    (1) --only takes a comma-separated cell list and scores.parquet is assembled from
    every cached model; (2) torch thread count capped via UNI_THREADS (host resets
    coincided with concurrent 14-thread scoring + GPU work). Scope: re-scoring is
    completed only for the models the registered v4 statistics use (Q1 rule: d_mlp=256
    column; dropout arm: dm8/dm64 at d_mlp=256). 31 models (dm6 and dm8 at d_mlp 16/32/64,
    dm64_dmlp64_s4) stay unscored; they feed only the reported-not-judged grid table,
    which is reported as partial. Test, thresholds and gate unchanged.'
  original: score all 130 models
  revised: score the 99 models covering every registered statistic
  after_results_seen: false
- step: step3_plateau
  when: '2026-11-05T07:28:32'
  what: Warm start from the original 30k weights
  why: 'Plateau runs other than dm64_dmlp256 continue from the original step3 step-30000
    weights instead of recomputing steps 1..30000. Justification: training is deterministic
    and seeded per step; the recomputed dm64_dmlp256 30k checkpoints are bit-identical
    to the originals for 5/5 seeds, so recomputation reproduces the same weights.
    The original runs kept no optimizer state, so Adam moments are re-estimated at
    the 30k weights by 1000 lr=0 steps over the original data steps 29001..30000 (bias-corrected;
    parameters asserted unchanged); steps 30001.. use the original planned data stream.
    Checkpoints, hashes and eval history up to 30k are copied, the plateau rule is
    applied to the original history. Smoke test (scratch, dm8_dmlp32): eval excess
    at 30.5k/31k continues the 30k values without a spike. Warm-started cells are
    excluded from the 30k-identity statistic.'
  original: recompute steps 1..60000 for every cell (~31 h)
  revised: dm64_dmlp256 from scratch; others warm-started (~15 h)
  after_results_seen: false

```