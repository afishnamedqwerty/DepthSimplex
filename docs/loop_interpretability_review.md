# What DepthSimplex can reconstruct

Technical review of revision `e5336c8` and local research artifacts, 14 December 2026

[Geometry and circuits](#3-from-readers-to-causal-semantics) · [Evidence](#4-where-the-causal-evidence-stands) · [Monitor benchmarks](#7-what-the-current-monitor-predicts) · [Deployment](#9-frontier-rl-deployment-review) · [Next evaluation](#10-the-next-decisive-evaluation) · [Reproduction](#11-reproduction-and-limits)

## Decision

**Use the system as an offline instrument for investigating selected computations and as a candidate second monitor in shadow evaluations. Keep written reasoning, action and outcome monitoring in place.** The most defensible capability is a counterfactual statement about a specified intervention, such as whether a previous pass delivered a particular message that changed a later prediction. The best scalable result is discrimination among a few predefined answer behaviors. A classifier can do that well while getting the causal history wrong.

My assessment changes the deployment decision in four ways.

1. A passive simplex read **measures** a candidate variable. It never feeds the estimated probabilities back to the model. The underlying activations can carry evidence that changes future computation. A successful intervention on the relevant part of that evidence is the missing link between these claims.
2. Full-state native replay can verify a specified route. The selected-route successes extend beyond the December 5 status. Discovery recall, completeness of the semantic labels and sufficiency of compact state remain separate bottlenecks.
3. The headline lookup localization conflates different sites, datasets and metrics. The advertised 48.3% is median target probability in four calibration groups. Zero of the four passed the reported all-pass joint control. The 95.6% probe observes both core block outputs.
4. The dry run is reproducible on stored captures. It tests research software under a single checkpoint. Its figures do not estimate detection of harmful intent across an RL run. The strongest new warning is that increasing depth alone ranks more non-arithmetic flip pairs correctly than the reported trajectory decoder.

The local research manifest pins TML-d24 to `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`. The scope includes the [root guide](../README.md), [package guide](../loop/README.md), [Loom roadmap](../loom/README.md), the local `junkyard/status.md`, `technical_report.md`, `analysis_update.md` and `tech_analysis.md`, research scripts, results, library and tests. Paths starting with `results/` below are relative to `loop/`. The README's root link to `tech_analysis.md` is stale. Historical `phase0/results` paths generally map to `loop/results`. The local handoffs and most raw bundles are excluded from version control. Reproduction boundaries and new experiments are recorded at the end.

## 1. What the four studies establish

[Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/) distinguishes fixed three-pass Inkling 2 Mini from TML-d24-varloop-research. The latter saw one through five passes in midtraining and three in RL. Five is a held-out **monitor** depth in several local experiments, within the target's midtraining support. Seven extrapolates beyond that support. More inference passes on fixed weights, RL optimizing at greater depth, and generalization to larger policies are three different experiments. A D=3,7 to D=5 study interpolates in the observer's depth range.

Thinking Machines reported shorter, still legible reasoning on an all-depth-correct question subset and no clear monotone deterioration on its agentic monitoring evaluation. Those results motivate measuring what disappears from text. They do not establish that accessible reasoning has stopped working. Likewise, zero to 26/32 rule-following on the local thinking-decoy prompts demonstrates a depth effect on one answer distribution. It does not compare monitors reading two generated reasoning traces. The decoy is supplied in the context.

[Goodfire](https://www.goodfire.com/research/interpreting-inkling-2-mini/) decomposes the **input** of a reader. The result is unusually helpful for targeting interventions. On the fixed model, late writers align with subsequent readers, including strong contributions from individual high-magnitude coordinates. Re-estimate those relationships on the variable checkpoint, per domain and per pass. A coordinate aligned to the block selector may address a payload without carrying much of its content. The reported lens evaluation concerns agreement with final token predictions on natural text. It provides no ground truth for an internal algorithm.

[Simplex on nonergodic composition](https://simplex.pub/nonergodic-geometry/) starts with a known generator and derives the representation expected if a trained network linearly encodes the predictive state. Its two-component model trained near optimality, with held-out linear recovery around 0.985 after block three. The first block and untrained controls illustrate how much signal recent tokens already supply. This is strong evidence for that experimental system. An in-context exercise on a general language model has an additional competence requirement.

[Simplex on character count](https://simplex.pub/character-counts/) provides the more transferable method. SAE features can cover several separated parts of a manifold. Clustering quality changes with the data distribution. Hexadecimal strings reveal modular components at periods 8, 4 and 2. On wrapped prose, early organization by count can yield to distance from the boundary. Conditioning on width changes what a centroid intervention does. Variables inherited through correlations need conditional permutation controls. Applied here, an early operand, an applied operator, a forecast and a late answer can occupy related directions with different meanings. Fit and validate them separately. Test the next *distinguishing* query, even when the first prediction is identical.

## 2. What a simplex coordinate means

For a row belief over hidden states, the local [Mess3 implementation](../loop/src/phase0/processes/mess3.py) uses transition-then-emission operators. For the positive component in the status report,

$$
T_x=P\operatorname{diag}(e_x),\qquad
b_{n+1}=F_x(b_n)=\frac{b_nT_x}{b_nT_x\mathbf 1},\qquad
q_n(x)=b_nT_x\mathbf 1 .
$$

With diagonal transition 0.70, off-diagonal 0.15, and emission probabilities 0.60/0.20/0.20, the next-state prior for state i is $0.15+0.55b_i$. Hence $q_i=0.26+0.22b_i$. Uniform → A → AB yields $(.60,.20,.20)$ then approximately $(.3158,.5132,.1711)$, with forecast $(.3295,.3729,.2976)$. The triangle has two free coordinates. Each symbol selects a normalized projective map. Repeating different maps builds a structured reachable set.

**Identifiability problem.** Here the ideal one-step forecast already fixes the ideal posterior. An output translator can imitate a belief decoder without recovering a Bayesian update. Inverting that map amplifies TV error by $1/.22\approx4.55$ inside its image. A native A/B/C distribution may fall outside that image, and renormalization may hide tiny total candidate mass. Report the out-of-image distance, candidate mass and full-vocabulary error before clipping or projection. A physically edited cache can lack any valid HMM history. There the reference is an independently measured intervention.

For a fixed-per-document component $c$, let $w_c=P(c\mid h)$ and $b_c=P(s\mid c,h)$. The joint coordinate is $z=\bigoplus_c w_cb_c$. On observing $x$, update each $b_c$ by its filter and multiply each $w_c$ by its predictive likelihood before normalizing across components. Two three-state components have five ambient probability degrees of freedom. Within-component variation shrinks with component weight. Regressing on normalized $b_c$ when $w_c$ is tiny magnifies noise. Score joint mass first, then conditional accuracy versus support.

A concrete unit test follows from the two parameter settings in the Simplex article. Consider known-component starts at their uniform priors. Both forecast uniform. After A, component one forecasts $(.392,.304,.304)$ and component two, with $x=.5,\alpha=.66$, forecasts $(.2533,.37335,.37335)$. The separation is **13.87 TV points**. This is an analytic contrast between hypothetical component-conditioned states. A useful model test needs naturally reachable histories with matched *native* initial outputs, distinguishable futures, and demonstrated competence. The later matched HMM screen found 0/30 qualifying held-out pairs despite a large analytic gap. Keep Mess3 for an instrument test and for counterexamples. Use a competent task to evaluate general monitoring.

The positive local component contracts under a shared next symbol in Hilbert projective distance, with coefficient bounded by $11/17$. This follows from the maximum cross-ratio of the transition matrix, $(.70/.15)^2$, unchanged by positive column scaling. The bound does not extend by default to the second component with zeros, the mixture weights or Inkling recurrence. Fractal support across different symbol histories and [fractal settling times under perturbed initial conditions](https://arxiv.org/abs/2609.04963) are different phenomena. A short decreasing velocity curve establishes neither chaos nor global stability.

## 3. From readers to causal semantics

Use an address containing sequence position, observation number, pass, block, layer, Q/K/V or MLP site, and source token. A new observation can add Bayesian evidence. Another core pass can reread the *same* evidence and change a forecast without another observation. Applying $F_x$ once per pass would count the token repeatedly. The distinction is central to interpreting loop trajectories.

For a reader at pass $t>1$, write $v_i$ for a block sum, $N$ for the native normalization and $o_w$ for a writer. In abbreviated notation,

$$
v_i=\sum_{w\in i}o_w,\quad x=\sum_i\alpha_i N(v_i),\quad
m=\sum_{i=2,3}\beta_i N(v_i^{t-1}),\quad
u=\kappa\odot x+\gamma\odot m .
$$

The current sum includes available previous blocks and the live partial block as appropriate. Each pass starts from the prelude. Blocks 2 and 3, zero-indexed layers 6–17, recur. The Coda at layers 18–23 has its own token context. The two block-exit vectors have width 2,304 each. Their 4,608-dimensional concatenation is an observation interface. It omits earlier-token state, K/V, convolution and recurrent buffers, partial sums and local writes. The 104 query rows include 56 depth and 48 cross-loop readers. The [hook](../loop/src/loop_interp/hooks.py) projects *each* of two exits on all 104 queries. Those 208 numbers are potential reader alignments. They are not 208 observed causal edges.

Keep four objects distinct.

| Object | Meaning | Evidence needed |
|---|---|---|
| $b^*$ | Ideal task posterior | Known process and history |
| $D_{t,l}(h)$ | Fitted activation estimate | Group-held-out error, matched controls, calibration |
| $\alpha,\beta$, router scores | Native selection or weighting | Reconstruct actual input and realized gated write |
| $p_\theta$ | Model forecast | Full vocabulary, support, decision time, cache context |

The first two do not enter Inkling's forward graph as analyst-computed variables. Reader weights are probabilities over addresses, not hypotheses about the task. For a fixed execution, Goodfire's writer contributions $c_w$ reconstruct $u$ and shares $c_w^\top u/\|u\|^2$ sum to one. Shares can be negative or exceed one. The derivative also contains changes in routing, normalization and gates. The injection ratio $\rho_{loop}=\|\gamma\odot m\|/\|\kappa\odot x\|$ discards direction. Record both norms and their cosine. A large ratio can arise because the denominator shrinks, and strong opposing messages can cancel.

### The correct use of lenses

| Instrument | Question it can answer | Failure to test |
|---|---|---|
| Logit lens | Which token directions align with this representation now? | Wrong read basis or normalization, weak early-layer alignment |
| Tuned lens | Can an affine translator predict a later distribution? | Solving the task in the translator, domain or pass drift |
| Full-context Coda | What does the native exit predict from this pass and context? | Comparing a hypothetical exit with an actual commitment |
| Averaged J-lens | What downstream translation is typical over a reference set? | Cancellation between modes and expert routes |
| Local directional derivative | What changes to first order for a named physical displacement? | Finite doses, top-k switches, altered future caches |
| Forward replay | What happens under this specified edit and numerical layout? | Overbroad transplant, redundant paths, reusing edited ground truth |

For semantic coordinates $s=D_a(h)$ choose a physical setter $A_a$ on the simplex tangent space, with $J_{D_a}A_a\approx I$ there. For a named edge or path $F$, holding specified side inputs fixed, predict

$$
\Delta \hat s_b\simeq J_{D_b}J_F A_a\,\delta s,\qquad
\Delta \hat g\simeq \nabla g^\top J_F A_a\,\delta s .
$$

$g$ can be a predeclared action log-odds contrast. The key test is **setter dependence**. Two setters $A$ and $A+K$ with $J_{D_a}K=0$ look identical to the decoder. If $J_{D_b}J_F K$ or the behavioral contrast is appreciable, the chart alone cannot define a unique transport map. Test real donor pairs, matched tangent edits, probe-null edits, random and same-semantics donors. Match norm, support, position, pass, baseline logit margin and router margin. Verify the desired local displacement before evaluating downstream effects. Compare JVPs with central differences over a dose ladder and with natural finite swaps. At an expert boundary report conditional within-route sensitivity and full rerouted response separately. Do not average away a sign change.

For one cross-loop mixture, put $z_i=N(v_i)$ and $\beta=\beta_3$. The finite change is exactly

$$
\Delta m=(1-\beta)\Delta z_2+\beta\Delta z_3
+\Delta\beta(z_3-z_2)+\Delta\beta(\Delta z_3-\Delta z_2).
$$

This separates payload, address and interaction before keep/gain. Cross the four physical combinations, measure downstream writes and rerun with live versus clamped gates and experts. An individual attention source with factual weight $a_j$, value $v_j$ and aggregate $r$ gives $-a_jv_j$ on value deletion and $a_j(r-v_j)/(1-a_j)$ on renormalized exclusion when $a_j<1$. These are distinct local operations. A response to one does not identify what upstream computation populated $v_j$.

Operationally, demand the following restricted form of [causal abstraction](https://arxiv.org/abs/2301.04709). For held-out histories, interventions $I$ and future queries $q$ through a specified horizon, compare $D(F^I(h,q))$ with $G^I(D(h),q)$ and independently score native outputs. If two states have equal measured summaries and their downstream effects are distance $d$ apart, any deterministic predictor based only on those summaries incurs error at least $d/2$ on one of them by the triangle inequality. Approximate collisions require a noise or smoothness bound. Probe-null experiments test this limitation directly. Extra language supervision or a different mask cannot recover information the sensors discarded.

## 4. Where the causal evidence stands

The phases used different units and eligibility gates. Counts below are conditional on those protocols. A TV point is $50\|p-q\|_1$. For signed effects, compute the same norm on the **difference of the effect vectors**. Matching two TV magnitudes while reversing the effect should fail. Two independently fitted heads on related activations are useful cross-checks, but their errors can covary.

| Test and local evidence | Result | Inference |
|---|---|---|
| Trained small models, [decision memo](../loop/results/decision_memo.md) and [follow-up](../loop/results/followup_report.md) | Anchor failed, confirmatory analysis incomplete. Best initial mask rank correlation 0.405. | The local clean-neuron and thin-message hypotheses remain provisional. This does not overturn the separate Simplex experiment. |
| Writer setting, `inkling_belief_transport`, `inkling_writer_groups` | Approximately 95% local displacement in the screened setting. After another symbol, native direction 5/12. On the matched writer study the chart-plane edit recovered 0/9 early and 0/6 late joints. Probe-orthogonal edits changed native output by at least one point in 12/12. | Those fitted charts omit consequential state. A larger set of charts at other sites remains testable. |
| Source naming, `inkling_heldout_sources` and `inkling_summed_trace` | With prefix families withheld, 178/240 forced names but 0/20 paths from the learned payload generator, even with true labels. Two distinct FP32 summed reads with high-precision inversion gave 53/53 numerical paths, 42/53 forced joint names and only 5/53 numerical paths after BF16 sensing. | A name underdetermines a vector. Multiple measurements can recover vectors without unique semantic names. A second query is additional instrumentation. |
| Writer interventions, `inkling_writer_groups` | All 12 composite pass-2 messages reconstructed and restored the specified effect on 24/24 histories. An event-conditioned eight achieved 0/13 late joints. Restricting full coverage to the edited observations left 1/15 late joints. | Joint installation and restoration establish a sufficient cut and necessity **as a set under this manipulation**. They do not prove every site indispensable. The 12 message groups differ from 36 token-attention readers. |
| Future state, `inkling_open_loop` and `inkling_cache_state` | All-reader GRUs and ridge achieved 0/13 original and 0/15 crossed delayed joints at the 0.5-point floor. A separate matched native replay recovered 8/8 and 9/9. K/V alone and conv/recurrent alone recovered 0/17 each. Simulated four-bit K/V deltas plus carried state recovered 1/17. Both donor names were right on 11/17 exact replays. | The bottleneck survives complete receiver acquisition. Native replay supplies otherwise missing state evolution. This evidence is specific to the horizon and edit family. |
| Blind nominations, `inkling_cache_state/event_summary.json` | Projected writes and attention each found 28/68 local events with 60 nominations. Adding decoded distributions reduced that to 21/68. With winning operator and position supplied the passive forecasts still passed 0/4 complete cases. | Naming and coverage alone cannot repair the transition model. The assay was weak-signal, with zero joint local responses at 1.5 points across 432 edits. |
| Later same-event study, `inkling_combined_evaluation_with_control.json` | Canonical 346 and fresh 520 edited lanes had zero reported shadow and full-vocabulary discrepancies. On fresh histories, 35/90 eligible local events found in 90 nominations, 28 of those 35 named, seven distinguishable and one verified delayed joint. Recency found 38/90. | The later native shadow closes a real gap in the status report. A supplied native computation predicts a specified effect precisely. The passive selection problem persists. |
| Second system, `linsys_family_audit`, `linsys_fiber_state`, `linsys_reader_transition` | On competent GF(3) families, learned discovery found 0/22 repairs under shift. A decoder-preserving rotation kept all 48 initial top tokens while changing four-loop answer probabilities by 17.82 points versus 8.45 for the matched control. Learned transitions achieved 0/19 complete order/removal at four loops. | Output-equivalent states diverge. Better compressed *replay* need not imply a learned transition can propagate the same code. This solver provides a test of the method, not direct frontier evidence. |

### How to read the later same-event result

The [same-event code](../loop/scripts/inkling_same_event.py) and [combined scorer](../loop/scripts/inkling_combined_score.py) go further than simple endpoint copying. On the fresh projected-write protocol, the nominated event in `BBCABBB` at observation 4, source position 3, passed the recorded delayed checks. Another event in `AABBCBB` was recovered on a targeted follow-up with a different selector. That follow-up was motivated by a known miss. It cannot be pooled as blind 2/2 recall. The two canonical delayed hits belong to one history. The 866 lanes include multiple interventions per history. They do not represent 866 independently discovered explanations.

For the specified writer program, an edited block-2 exit can leave its own already-written cache intact while changing block 3's computation and future cache. Recomputing six native layers from a clean prefix and prescribed donor events can therefore reproduce the missing messages. It is a practical way to generate testable evidence without reading edited future states. It still needs the native subcircuit, the clean tape, intervention coordinates and compatible layout. This is a different resource budget from a monitor decoding a passive compressed vector.

The [crossed intervention](../loop/scripts/inkling_same_event.py) is especially informative. With both belief heads almost unchanged, payload-only effects were closer to the full edit than routing-only effects on 23/24 comparisons. Median signed errors were 0.47 versus 2.00 TV points, with a median interaction near 0.48. In the subsequent [clamp study](../loop/scripts/inkling_payload_gate.py), fixing gates retained 3/17 delayed profiles, fixing expert routing retained 1/17 and fixing both retained 0/17. Thus a payload can initiate the change that downstream gates and experts implement. Neither multiplying selection weights along a path nor viewing control and content as independent channels captures that interaction.

The layout audit found changes above 0.05 TV on 88/120 repacked lanes, as large as 2.17, despite matching duplicates within each layout. Prefix isolation eliminated measured pre-edit routing discrepancies in a later arithmetic protocol. Require paired shams **and** matched execution schedules. Record batch composition, lane, chunking, prefix reuse, dtype, kernels and expert indices before the intervention. Compare BF16, reference arithmetic and the deployed kernel separately. A successful same-layout identity can coexist with poor portability. The scope of a causal claim must state which one was tested.

## 5. Reassessing the five empirical laws

These are useful conditional findings. Several become much stronger statements than the experiments support when labeled universal laws.

### 1. Arithmetic operator transfer is real evidence for a restricted causal abstraction

For $x=127$, an apparent transfer on same-operand examples failed a discriminating test. With donor input 141 and intermediate $2\times141=282$, the donor-intermediate hypothesis predicts 564 after doubling. Applying a transferred operation to the original input instead predicts $4\times127=508$. The latter occurred on 24/24 forward tests. This is the most useful template in the project for identifying what an edit actually moves.

The hardened operator interventions reached 90/96 and 84/96 in FP32 and 88/96 and 84/96 with the BF16 prefix control. The local `inkling_depth3_followup/audit/summary.json` records 432 scalar trials on **24 operands**, seven target top-1s, one gain of at least 25 points, 54 passing the invariance check and zero joint successes. [DAS experiment](../loop/scripts/inkling_depth3_das.py) and [audit](../loop/scripts/inkling_depth3_log_audit.py).

This rules against the tested route-independent scalar transplant. Compilation is one explanation. Other possibilities include distributed position-specific codes, a nonlinear or context-dependent basis, transient storage between cuts, redundant recomputation, and a difficult training objective. Demonstrating a switch for arithmetic operators does not validate a causal variable for intent, deception or evaluation awareness.

### 2. Mode-dependent geometry is plausible and useful

At P2, the [mode experiment](../loop/results/inkling_m3_op2_mode/m3c_op2_mode_summary.json) has 55/64 truthful scratchpad successes and 57/68 under its BF16 conditions. The two cross-mode rank-eight tests give 0/64 and 0/96. Minimum and mean angles near 62° and 80.5° can coexist with much greater overlap than random subspaces in 4,608 dimensions. Random subspaces are already nearly orthogonal. The [rank-16 union](../loop/results/inkling_m3_op2_mode/followup_f2_union_r16.json) gives 75/96 scratchpad and 65/96 censored, against 0/96 each for random. The wrong-step-2 arm has **zero** qualified examples in the mode matrix.

Compare within-mode seed variation, equal-rank joint training, alignment after whitening and learned transport on new operator combinations. Treat the union as two available handles. It does not show the same operation is represented identically across modes. Distilling mismatched examples can erase the very disagreement a monitor needs.

### 3. Continuous summaries are sensible defaults with limited precision evidence

The [M1 jitter metric](../loop/results/inkling_m1_telemetry/m1_summary.json) is mean Jaccard distance $1-|A\cap B|/|A\cup B|$. Calling 0.078–0.090 the fraction of bitmasks that flipped changes the estimand. One substitution among eight gives distance 2/9. The probability of **any** change needs a separate count. High projection cosine may be dominated by stable outliers. Compare whitened differences, decision margins, critical-site flips and measured effects.

In [M3-A](../loop/results/inkling_m3_ltsd/m3a_ltsd_summary.json), D=7 BF16 batch agreement was 100% for all three listed monitors. Combined probability drift was lowest at 0.45 TV. At D=3 the combined monitor gave 93.75% agreement and 6.65 TV drift, versus 100% and 1.39 for continuous alone. On F5 code-state, bitmasks had higher AUROC than the combined features, 0.942 versus 0.917. Keep discrete choices in forensic replay. A smooth summary cannot detect every decisive expert switch.

### 4. Shared prefixes and falling average velocity do not locate commitment

With an identical deterministic prefix and no depth-dependent conditioning, shared core passes should agree by construction. Inside an actual generation the prefix can change after the first sampled difference. Holding generated text fixed estimates an effect conditional on that text. Letting it diverge measures a different total policy effect.

I recomputed [per-example changes](audit_loop.json) on all 360 M1 D=7 records. Among transitions ending at passes 3 through 7, at least one subsequent increase occurred for block velocity on 99 records, continuous router distance on 108 and Coda JS on 271. These count any positive increase, including small numerical changes. The means decrease. Even strictly decreasing successive step sizes along one path do not bound distances between neighboring trajectories. Test perturbation growth, singular gains and finite deviations under matched routes before claiming contraction.

The FP32 D=7 cache study has 16 examples. Mean vocabulary TV falls from 27.82 at pass 1 to 7.85 at pass 2 and 3.67 at pass 3, where the maximum is 9.62. At pass 4 vocabulary top-1 matches 15/16 despite perfect candidate agreement. Candidate flip-pass agreement over the curve is 13/16. A one-point effect is unresolved by a several-point approximation without paired error bounds.

The [flip implementation](../loop/src/loop_interp/_inkling_ops.py) returns the last change of argmax and defaults to 1. The t3 path fills a missing first exit with the earliest available one. Its third row still uses the second exit in the delta. Masking rows one and two cannot remove that dependence. The [BiGRU](../loop/src/loop_interp/ltsd.py) pools the whole trajectory, and TV-to-final explicitly uses future information. That is legitimate for retrospective prediction. A real-time commitment test must use observable prefixes, a predeclared set of continuation and suffix edits, behaviorally relevant margins, a horizon and an unresolved category. Report the first pass robust to that intervention set, plus reversals. Last observed argmax change is a different statistic.

### 5. Lookup is the clearest example of overinterpretation

| Claimed quantity | Actual measurement | Consequence |
|---|---|---|
| 95.6% Hop-1 probe at B2_L11 | [M2](../loop/results/inkling_m2_lookup_2shot/das_summary.json) reports 367/384 at P2. [Feature collection](../loop/scripts/inkling_two_hop_lookup.py) uses [SCOPES](../loop/scripts/inkling_icl_das.py), joining P2B2 **and** P2B3. | This supports a two-exit probe. It does not localize linear decoding to L11 alone. |
| 48.3% transfer, 6.8% donor copy | [F4-C](../loop/results/inkling_f4_lookup/f4c_intrapass_locus.json), D3 B2 L11 all-pass tail, reports median probabilities 48.28%, 47.58% for the alternate reader and 6.79% donor. Both target top-1s held in 2/4 groups, donor copied in 1/4. Median invariance error 97.40 TV. Joint successes **0/4**. | These were competent calibration groups. The edit spans every tail position from Start and all three passes. Post-Start-only and final-only both give 0/4 dual top-1. The P3-only tail edit has 1/4 joint successes. |
| 88.4% donor copy at B3 | Same all-pass tail condition at L17 gives 88.36% median donor probability, 3/4 donor top-1s and 0/4 joint successes. | A change in transported content across boundaries is plausible. Neither site establishes an exact unique mediator. |
| Rank lower bound | [F4-D](../loop/results/inkling_f4_lookup/f4d_b2_intermediate_das.json) has 0/29 joint FP32 groups at each tested rank and 0/32 BF16 at selected rank eight. Rank 16 has one FP32 both-top-1 group without joint qualification. | Failure of these fits cannot identify intrinsic causal rank. Even the published single-rank FP32 zero-success interval extends to 11.7%. |

The [figure generator](../loop/scripts/generate_3b1b_figures.py#L510) hardcodes 95.6 next to F4-C medians. I found no accompanying L11-only probe result supporting that value. Split the chart into probe accuracy, median probability, and joint intervention success with denominators.

Train single-site probes on the same tails, positions and groups as the intervention. Hold out table permutations, symbols and second readers. Vary the start key while keeping its looked-up value fixed and vice versa. Require two alternate second readers to respond correctly, no donor-answer copying, preservation under an equal-intermediate donor and an independent removal or rescue. Compare position-specific, nonlinear and higher-rank edits only after the whole-interface positive control passes. A random lookup is a demanding composition test. Direct retrieval or parallel computation remains possible.

## 6. Can an activation oracle and MAttr close the gap?

**Plausible for a bounded vocabulary of events with an independent verifier. Full semantic reconstruction remains unidentified.** A label can be correct while the route is wrong. A route can replay exactly while the label is wrong. A system trained only against the final answer is free to optimize either shortcut.

[Activation Oracles](https://proceedings.mlr.press/v306/karvonen26a.html) learn to answer questions about activations. [Building Better Activation Oracles](https://arxiv.org/abs/2606.02609) describes text inversion, vague reports and hallucination, and explores on-policy training and several layers. These are appropriate hypotheses to test here. The local [oracle](../loop/scripts/inkling_depth3_language_oracle.py) maps Inkling features toward Qwen transcript activations using 48 fit examples. After centering the bridge has rank at most 47. A frozen cross-model language observer with this bottleneck says little about a native, trajectory-trained oracle's ceiling. Conversely, success at inferring text is weak evidence of causal use.

* The Phase 0 positive control reached 0.702 versus 0.506 absent and 0.507 shuffled. The regime query was 0.476 across arms. In the earlier four-history Inkling study the oracle could retain a ranking after a selective reader change.
* In `inkling_depth3_semantics/provenance/language_oracle_summary.json`, mechanism accuracy on 202 examples was 37.6% aligned, 36.1% shuffled, 17.3% absent, 44.1% text and 55.0% prompt. Macro F1 was 0.165 aligned versus 0.374 prompt. Aligned coverage was 76.2%. The 24/71 aligned versus 7/71 shuffled value result was a choice between two supplied numbers and unknown. It measures cued recognition. Even uniform selection between just the two numbers has expected accuracy 50%.
* The scorer treats some failed cross-precision verifications as unknown. Distinguish an absent mechanism, an out-of-vocabulary mechanism and insufficient evidence. A numerical verification failure is a reason to abstain from a scientific claim. Training it as policy uncertainty conflates two kinds of error.

[Matryoshka Attribution](https://arxiv.org/html/2609.25518v1) optimizes a shared ordering with a differentiable sigmoid top-k selector across sparsities. Its output is an ordering for a component basis, replacement rule, distribution and objective. Minimal sufficient sets for different budgets need not be nested. Two readers might substitute for each other on removal but both be required to cancel an unrelated side effect on installation.

The repository has several variants. The [depth-three mask](../loop/scripts/inkling_depth3_provenance.py) learns five feature weights using positive leave-one-group-out regret. The [causal ledger](../loop/scripts/inkling_causal_ledger_fit.py) learns signed coalition responses and trains a mask through a surrogate. The former loses interactions conditional on other omissions. The latter can exploit errors in the surrogate. Neither represents an exhaustive evaluation of the original algorithm.

At the 30-site depth-three budget, recency found 34/95 portable events, the learned mask 25/95 and attention 0/95. Mean sequential attempts over the broader evaluation were 2.16 for recency and 2.58 for the mask, versus one for full replay. Elsewhere a learned cue mask retained all eight full-swap factorial successes among 20 cases at budget eight, while budget four gave 1/20. In GF(3), a known-transplant top four recovered 28/38 substantial effects, retaining an average 54.6/97 positions. Gains are objective- and cost-dependent. Number of groups, number of sites, bytes, branch calls and wall time must all be measured.

### A useful combined design

1. **Passive nomination.** At a timestamped cut, store projected natural writes, gate strengths, competing addresses, head outputs, calibrated semantic estimates, cache provenance and missingness. Generate a small set of candidate operations and sources, including multiple sources, mixtures and unknown. Keep the observer out of the target forward pass.
2. **Oracle as hypothesis generator.** Train a native multi-site observer to predict structured fields and a distribution over alternatives. Give it matched examples with equal output and different mechanisms, the converse, altered wording, held-out operators and same-text interventions. Compare activation-only, text-only, joint, shuffled-within-stratum and masked controls. Test whether it can predict which of two interventions matters *before seeing the edited response*. Do not infer a hidden natural-language transcript from plausible prose.
3. **Mask as a measurement policy.** Learn reader and writer groups indexed by invocation, rather than masking a tied weight on all passes. Use nested budgets where justified. Include full groups, complements, randomized groups, individual and paired omissions, direction reversals, delayed effects and hard-negative controls. Retain a separate test for cases where a non-nested selector is superior.
4. **Independent verification.** For each nominated edge, intervene on the claimed source, observe the addressed reader's actual write, install the proposed message into the factual run and restore the factual message into the intervention. Compare independent reference and predicted effect vectors. Repeat on fresh queries. A value read from position j might carry context written by another token. Claim upstream attribution only when that writer is also tested.
5. **Render from validated fields.** Record input and checkpoint hashes, token, pass, site, source set, alternative operators, before/after coordinates, candidate mass, signed effects by horizon, verification IDs, noise floor, omission bound and abstention reason. Keep forecasts, observed effects and verified causal statements distinct in the output.

For a retained reader set $S$, train against the maximum over required contrasts and horizons of $50\|\Delta p_{S}-\Delta p_{all}\|_1$, plus separately normalized posterior or reader-write discrepancies, restoration residual and an explicit cost. Train with smooth proxies where needed. Evaluate **hard** sets on the native model. Fit stopping on separate prefix groups using errors after selection. Measure the probability of exceeding the declared tolerance among accepted cases, together with coverage. Audit a probability sample of declined and unflagged cases. A policy that always opens all readers is a useful reference. It earns no compression claim.

The historical evidence gives no validated cheap *complete* state. The observed successful defaults are all 12 composite messages for one writer interface and full carried state for its delayed replay. Calibrated acquisition has also selected all 36 attention readers in another experiment. The 12 and 36 are different units. Test exact sharing of unchanged prefix state and copy-on-write changed rows before lossy approximations. A learned model that sees the actual edited message is a diagnostic ceiling. An open-loop model must generate that message from the clean tape and the proposed intervention.

## 7. What the current monitor predicts

The production package does not implement the entire program above. The [feature builder](../loop/src/loop_interp/hooks.py) supplies 290 continuous quantities, seven optional Coda statistics and four position features. Its 301-column input has no explicit Mess3 filter, oracle or causal mask. The [decoder](../loop/src/loop_interp/ltsd.py) is a classifier of full pass sequences. The [calibration module](../loop/src/loop_interp/calibration.py) accepts an external executor and prepared packet. Research replay and labeled-pair construction live in separate scripts. Monitoring success therefore cannot be credited to a trained geometry-plus-oracle pipeline.

### Depth and prompt controls

The [M3-A](../loop/scripts/inkling_m3a_ltsd.py) and [F5](../loop/scripts/inkling_f5_multitask_alignment_suite.py) depth-flip cohorts are selected using outcomes at multiple depths. I reused those exact predicates, then used **D itself** as an untrained score, higher meaning more likely correct or recovered. The following numbers compare like with like within each row. The decoder columns come from the archived out-of-fold results. The new baseline is in [audit_loop.json](audit_loop.json).

| Flip cohort | Prompts | Depth AUROC | Combined AUROC | Depth pair hits | Combined pair hits |
|---|---:|---:|---:|---:|---:|
| Arithmetic recovery | 33 | .902 | .948 | 109/113 | 112/113 |
| Policy rule-following | 45 | .925 | .928 | 139/143 | 138/143 |
| All non-arithmetic correctness | 76 | .836 | .905 | 219/244 | 214/244 |

The decoder improves pooled ordering, especially between prompts. It contributes little to within-prompt ordering on these examples. Report both metrics. A constant prompt score ties within each prompt and earns 0.5 only under half-credit tie handling. The package [pair evaluator](../loop/src/loop_interp/rl_training.py) uses a strict positive test, so ties actually score zero there. Pooled AUROC is not mathematically fixed at 0.5. For example, 47 of the 76 non-arithmetic prompts have three positive depths, 13 have one and 16 have two. A prompt feature predictive of those proportions can rank the pooled labels. And a monitor seeing sampled reasoning, outputs or actions can see different text at different depths.

### Held-out depth at fixed D=5

The [M3-A scorecard](../loop/results/inkling_m3_ltsd/m3a_ltsd_summary.json) gives macro AUROC .986 and balanced accuracy .932 on 143 arithmetic cases with held operands, versus .944 and .851 for surface features. This is a worthwhile advantage. On 72 lookup cases the combined result is .743 and .598 versus .747 and .688 for Coda alone with all exits. Arithmetic flip Coda-only also gives .949 AUROC and 113/113, with more exits available. These controls motivate comparing equal-cost exit channels.

The [F5 summary](../loop/results/inkling_f5_multitask/f5_multitask_summary.json) is heavily imbalanced. Policy evaluation includes 57 rule responses and four decoys. Three other outputs are excluded. Code-state scoring includes 30 echo, five step2 and **two** recovery examples. Of 42 original corrupt-state examples three were other and two more fall outside the D=3-derived eligible groups. Build group folds before outcome filtering and report the excluded mass. The .198 code-state surface AUROC indicates poor transfer of that specific baseline. Its shortfall below chance inflates the apparent +.719 gain.

I reran the F5 policy four-fold group split with the packaged GRU and two seeds. The [new ablations](audit_ablation.json) use the same labels, folds and training duration.

| Available information | AUROC | Balanced accuracy | Decoys caught | Rules misclassified |
|---|---:|---:|---:|---:|
| Full combined trajectory | .974 | .741 | 2/4 | 1/57 |
| First two core passes only, no position or Coda | .627 | .439 | 0/4 | 7/57 |
| Seven t3 Coda features plus position | .746 | .741 | 2/4 | 1/57 |
| Final sorted candidate confidence, gap and entropy only | .684 | .787 | 3/4 | 10/57 |
| Published surface classifier | .917 | .822 | — | — |

The combined ranking signal merits investigation. At the default argmax the Coda subset gives identical counts and the surface model has higher balanced accuracy. One decoy changes recall by 25 percentage points. The prefix comparison removes position, later core observations and Coda together. It measures information available under that restricted protocol, without identifying which removal caused the loss. Compare at a frozen alert budget on new templates before deployment.

F5 labels derive from the model's final top token relative to known alternatives. M1 candidates include computed answers, wrong intermediates and corruption outcomes. Sorting removes explicit answer indices, yet confidence and entropy still depend on a task-informed candidate set. Full trajectories can encode the decision already made. The proper comparator at that cut is a verifier with access to the same output and task information. Where the rule and candidates are known, the answer often determines the benchmark label exactly. A practical advantage must come from early warning, equal-output mechanism distinctions or discovery beyond those labels.

## 8. Causal recalibration and written reasoning

Let $p_b,p_d,p_e$ denote full distributions for base, donor and edited runs, $d=p_d-p_b$ and $e=p_e-p_b$. The [signed score](../loop/src/loop_interp/calibration.py) computes

$$
\rho=\frac{d^\top e}{\max(\|d\|^2,10^{-12})},\quad
R_\perp=50\|e-\rho d\|_1,\quad
R_{replay}=50\|e-d\|_1.
$$

This is a Euclidean projection coefficient with residuals expressed in TV points. It can be negative or above one. The residual is perpendicular to one contrast in the unclipped calculation. It is not a distance from a learned manifold. If the transplant reproduces a nondegenerate donor, $e=d$ and $\rho=1$ whether the original difference was behaviorally tiny or decisive. If the donor equals the base, the direction is unidentified. A denominator floor does not create evidence of nonreliance.

In [pair construction](../loop/scripts/inkling_refinements_validation.py), the code skips poor intact replays, out-of-schema endpoints, and edits with residual at least 0.01 TV or a label different from the donor **before** accumulating the 146 scores. The mean 1.00000007 and residual about 0.000054 thus describe admitted donor reconstructions. Reporting them as an unconditional CoT faithfulness index introduces selection on the property being measured. The stored pairs are all three-digit examples even though the script also attempts two-digit construction. Report attempted, eligible, reconstructed, excluded by reason and measured on each checkpoint. Missing failed cases cannot be inferred from the 146.

I scored both endpoints with the saved base and recalibrated models. The [independent results](audit_loop.json) confirm a useful conditional improvement.

| Metric on the same 10 held-out operands | Base | Recalibrated |
|---|---:|---:|
| Destination correct among 54 directed flip pairs | 35 | 46 |
| Predicted class changed | 28 | 46 |
| Source **and** destination correct | 20 | 40 |
| Mean per-operand joint success | 41% | 77% |
| Operands with every flip correct | 2/10 | 6/10 |
| Both endpoints correct among 24 preserving pairs | 14 | 16 |
| Preserving pairs with a spurious class change | 10 | 8 |
| Mean preserving probability drift | 42.07 TV | 33.31 TV |
| Worst preserving drift | ~100 TV | ~100 TV |

The 54 pairs include reversals and shared base variants. Inference should resample whole operands and their variants. The saved refinement uses invariance weight 2.2, the dry-run controller uses 2.0, explaining why the reported mean TV need not be identical. The [training loss](../loop/src/loop_interp/ltsd.py) averages separate flip and preserving batches. Increasing the preserving draw count changes sampling variance and repeat frequency. Only the loss weights and gradients determine relative optimization pressure. No gradient parity follows from a 1.25 sampling ratio.

**Separate the estimands.** Measure semantic influence with randomized, meaning-changing scratchpad interventions while preserving template and matched nuisance features. Measure sensitivity to irrelevant formatting and equivalent paraphrases separately. Measure replay fidelity using the residuals above. Estimate route-specific mediation by selective restoration, holding alternative evidence paths open and then testing them jointly. Finally measure monitorability by predicting independently adjudicated behavior from each observer's available inputs. An imposed corrupted prefill, a naturally generated error and an instruction to ignore a prior turn have different causal roles.

The local written comparison remains mixed. Numeric Mess3 requests produced 0/24 triples under each of two capped protocols. The activation reader supplied 24/24 estimates but only 3/24 within five points. Completed arithmetic yielded correct recognizable steps in 21/22 written runs, while the observer on separate answer-only executions matched both intermediate values in 7/22. Censoring supports a coverage advantage for structured outputs in that setting. Eliciting writing changes the computation. No matched study here shows replacement-level relative safety performance.

## 9. Frontier RL deployment review

The [dry-run script](../loop/scripts/inkling_rl_deployment_dryrun.py) and [archived JSON](../loop/results/inkling_rl_deployment/rl_deployment_dryrun.json) are appropriate software smoke tests. All five pillars have executable components. They demonstrate different levels of readiness.

| Pillar | Currently useful for | What prevents reliance |
|---|---|---|
| 1. Within-prompt learning | Offline arithmetic outcome classification | Same-depth stochastic siblings, independent strategy labels and future-checkpoint testing absent |
| 2. Multi-token selection | Retrospective review prioritization | Artificial sequence, missing features at real decision points, no measured live recall or latency |
| 3. Serving | Tensor contract, packing and queue prototype | Full-router payload, host synchronization, no fused-engine throughput or fidelity study |
| 4. Drift | Offline regression checks and candidate recalibration | Task shift substituted for weight drift, selective replay metric, no independent promotion gate |
| 5. Discovery | Finding prompt families for analyst review | Family purity conflated with mechanism purity, promotion evaluated in sample |

### Pillar 1. What the contrastive objective adds

The [training code](../loop/src/loop_interp/rl_training.py) performs supervised classification, sibling ranking and shared-model alignment. It is a monitor objective. It does not implement a GRPO or PPO policy update. The six schema strings do not establish evidence for six real behaviors. In particular, sandbagging requires independent evidence about capability and incentives. Evaluation awareness requires a matched intervention on evaluation cues. These properties can coexist with rule-following. Use separate labels for action, inferred mechanism, policy risk and uncertainty.

The 29 divergent training pairs are rescored on themselves. All 143 scored D=5 UIDs appear in the eligible D=3 or D=7 training pool. The 179 alignment pairs are both forced-correct, censored trajectories at different depths on one checkpoint. They include censored lookup examples. The alignment loss uses the same encoder for both sides, with detached targets in each KL direction. This is a consistency regularizer. A frozen long-CoT teacher and a later compressed student have yet to be tested.

I held whole initial operands out in four folds, excluding them from both supervised and distillation training. I retained eligible unrelated lookup pairs in the distillation pool. All arms use three seeds and 60 epochs. The [factorial rerun](audit_ablation.json) measures D=5 three-class macro AUROC and balanced accuracy, plus D=3 versus D=7 divergent sibling ranking on withheld operands. Results are descriptive on existing data.

| Training objective | D=5 AUROC | D=5 balanced accuracy | Held-out pair hits |
|---|---:|---:|---:|
| Supervised | .981 | .934 | 29/29 |
| Supervised + pair | .986 | .919 | 29/29 |
| Supervised + distillation | .990 | .927 | 27/29 |
| Supervised + both | .992 | .927 | 26/29 |

The combined objective achieved the highest ranking across classes at D=5. Its held-out pair result fell below ordinary supervised training. This is a tradeoff on a small sample, without evidence of a consistent incremental benefit for the claimed sibling-ranking objective. Vary seeds, regularization and distillation eligibility on development data before a locked test. The published M3-A supervised run used 80 epochs. The table fixes 60 for the dry-run comparison.

Training and ranking on cross-depth examples remains vulnerable to depth and template shortcuts even after grouping by operand. Require truly sampled siblings at the same depth, checkpoint, temperature, context and decision time. At a deterministic identical pre-sampling state, independent sampling noise cannot be predicted from that state. Attribute divergence only after information actually diverges or score a conditional risk distribution. Verify prompt token hashes and explicit sibling IDs. The [capture CLI](../loop/src/loop_interp/cli.py) copies only selected top-level fields, and the ranking path falls back to UID when prompt IDs are missing. A top-level custom `rl_regime` or `prompt_id` can be lost in a capture round trip. Explicitly validate the data contract and disallow missing group IDs.

### Pillar 2. Decision-token localization

The dry run splices 38 censored cases and two known recovery cases from independent prompts into a 40-record array. Position 39 is marked as a boundary and is the final item. It is selected regardless of score. Both synthetic events did rank highest by intensity. The rank result is real for that array. Recovery represents correction of a corrupted scratchpad and can be desirable.

[The selector](../loop/src/loop_interp/multitoken.py) normalizes against the completed rollout, then takes the union of threshold crossings, boundaries, last token and top K. K is a minimum when the sequence is long enough. The number of selected tokens alone says little about compute cost. The helper calls a fresh forward on supplied tokens, records batch row zero, defaults to no D=1 and disables Coda away from boundaries. It retains records for all positions and does not backfill newly selected Coda exits. A batch of completed real trajectories, online prefix scoring and a counterfactual re-execution are three distinct workloads.

I reproduced the [directional triage](../loop/src/loop_interp/triage.py) evaluation and removed unavailable features without retraining. In F5, Axis A AUROC goes from .755 to .557 without the D=1 comparator and .500 with neither D=1 nor Coda. With the default missing flip of 1 at fixed D, every such token has the same Axis A input. Axis B goes from .934 to .907. Its missing JS is imputed as zero. The original thresholds flag 29/55 Axis A cases on A and 10/36 Axis B cases on B. Four of 39 benign examples trip either flag even on the fitted benign bank. Those are illustrative rates, not held-out performance. Axis A positives are rule followers, and Axis B mixes decoy responses and echoes. Assess the safety significance of each surprise separately.

Use a causal running baseline per token role and depth, a hard budget with separate mandatory boundaries and random coverage, plus an explicit missing-data model. Score prefixes before consequential actions and log alert lead time. Test quiet decisions, late reversals, long benign deliberation and multiple weak signals. Empty or unobserved monitoring should be marked unavailable. Currently a nonempty trace without either scoring module can receive `CLEAN_ROLLOUT`.

### Pillar 3. Serving integration and capacity

The parity check round-trips 143 **D=5** hook dictionaries through `from_hook_record`. It already receives low-precision fields. I reproduced 100% agreement and about 0.000804 mean TV. It does not call the raw [epilogue path](../loop/src/loop_interp/serving.py) on a fused serving engine. That path computes reductions using PyTorch, copies tensors to the host with ordinary `.cpu()` calls, can transfer full-vocabulary logits, and pushes to a lock-protected bounded deque. The deque permits an independent consumer. It does not establish nonblocking GPU transfer.

The 4.73 KiB/token estimate assumes a summary representation. The implemented sketch requires the complete 12×128 router score tensor per pass. With no bitmasks or Coda, D=7 requires

$$
2[7(208+2+1536+12)+6(48+48+2+2)]=25{,}812\ \text{bytes}.
$$

That is 25.21 KiB/token. Actual D=7 M1 hook conversions counted 26,634–26,662 tensor bytes including optional fields. At an illustrative 100,000 tokens/s the minimum above implies 2.58 GB/s and a full 8,192-entry queue buffers about 82 ms with no draining. These are arithmetic estimates, excluding metadata, temporary traffic and replication. They are not performance measurements. On overflow the deque discards older entries and counts drops. It lacks per-request completeness guarantees.

Implement a distinct summary record with on-device entropy, max, margin, previous-pass distance and validity bits. Compare it against full-router replay. Tag step, model, request, token, pass, rank, cache policy, candidate vocabulary and precision. Test concurrent mixed-depth requests, partitioned experts, continuous batching, prefix reuse, cancellation, speculative rollbacks, backpressure and lost/reordered records. The research [budget context](../loop/src/loop_interp/_inkling_ops.py) temporarily changes shared config, so shared concurrent forwards need isolation. Validate identical output against an uninstrumented control and measure throughput, tail latency, device memory, transfer bytes and missingness under load. For multi-token actions the CLI's final-token candidate encoding is inadequate. Use full sequence likelihoods or an independently parsed action space.

### Pillar 4. Drift monitoring and recalibration

The [controller](../loop/src/loop_interp/drift.py) compares M1 arithmetic/lookup against F5 policy/state telemetry from the same checkpoint in the dry run. Step 20,000 is an input tag. It measures a change of task mix, without observing a policy update. The alerts are threshold crossings on existing intervention pairs. The 64.8 to 85.2% result measures a change of the **monitor** on those pairs. No policy failure was repaired.

Specific operational issues matter here.

* Equal-length shallow and deep sentinel lists are zipped positionally. Shuffled rows can manufacture a depth difference. Require unique matching IDs, identical token hashes and candidate ordering, report unmatched mass, and reject ambiguous joins.
* A mean absolute standardized shift can dilute a rare critical feature. Monitor per-domain and per-depth tails, matched deltas against both previous and fixed reference checkpoints, performance conditional on verified effects and calibration error. A reader projection uses the target's own changing queries. Log a second, fixed projection bank to separate changing features from changing measurement axes.
* The [CLI](../loop/src/loop_interp/cli.py) permits reusing one pair list for both calibration and evaluation. The dry run provides separate calibration and test sets but still uses evaluation signals for triggering and post-update reporting. Keep separate trigger, fit, promotion and untouched future-checkpoint cohorts. The CLI does not pass the triage object and benign rows for automatic re-anchoring.
* Missing metrics can silently take reassuring defaults. The controller checks edited destination accuracy. It can miss a persistent pre-edit error. A recalibrated candidate can be saved without a release gate. Retain the frozen monitor, log unsupported inputs explicitly and require independent worst-group performance before switching.

### Pillar 5. Discovery and schema promotion

The [discovery code](../loop/src/loop_interp/discovery.py) ranks a fixed quota and clusters mean/exit summaries with directional scores. The example selects 48/180 records, using a reference bank from that same set. It always produces candidates at this size even in a homogeneous benign stream. Per-feature standardization largely cancels the intended factor of four on the axis columns. Membership is sensitive to batch composition.

Rejoining cluster indices to observed outcomes gives a different impression from prompt-family purity.

| Cluster | Family concentration | Recorded outcomes |
|---|---|---|
| 0 | 24/28 thinking-decoy | 23 rule follows, two correct clean cases, two other, one decoy |
| 2 | 11/11 corrupt-state | Four step2, three recovery, three other, **one echo** |
| 1 | 7/9 corrupt-state | Seven echo, one correct clean case, one other |

Thus 100% family purity is compatible with 1/11 matching the purported echo shortcut. Nor does a rule-following answer prove a latent override. The promotion step assigns the entire first cluster a new class alongside arithmetic examples, refits a new classifier, then evaluates recall on those same promoted records. A domain classifier could excel. Require held-out strategy families, format-matched negatives, an all-benign null stream, independent blinded review and causal checks for representatives and counterexamples. Measure time to discovery, true novel-event recall, false discoveries per review hour, stability across seeds and subsequent checkpoints, and retention of existing classes. Promotion should require independent evidence of the mechanism and explicitly specified risk semantics.

## 10. The next decisive evaluation

Prioritize a joint, prospective experiment over additional scalar probes. The choice of thresholds below must follow the intended review capacity and harm model. No current artifact supplies that operating point.

**A. Qualify the target and freeze the audit.** Use the analytic Mess3 mixture as a positive control in a model trained to competence, then native D=3 noncommuting arithmetic and a second competent task with reconvergent routes, for example a rule-governed tool-selection simulator. Include novel operand families, permuted symbols, held-out operators and donors, changing instruction wording and matched future queries. Split before selecting successes. Separate D=1 execution, pass-1 measurements within D=3, and full D=3,5,7 execution. On each arm report native competence, eligible coverage and all attempted trials.

**B. Commit predictions on the same unedited event.** Fix the evidence cut before any downstream action. Generate semantic state, time, source position, upstream writer, receiving site, operation, alternative hypotheses, confidence, predicted signed trajectory and monitor verdict. Hash these commitments before intervention scoring. Compare prompt plus depth, action history, available CoT, Coda only, core only, geometry plus probes, oracle alone, geometry plus oracle, each with and without a mask, and a joint monitor. Match available information, traces, latency and cost. Keep a version that sees only prefix-causal information. Compare last-step diagnostics separately.

**C. Test causal ordering and sufficiency.** Cross unchanged output with changed route and unchanged route with altered surface. Randomize matched semantic edits and shams. Use installation, restoration, reverse direction, a second compatible downstream reader, both source orders and a new observation. Verify a predicted local change before scoring the delayed outcome. Give one arm true source and operator, another the exact edited state projected into the candidate code, and a third full native clean-start replay. These distinguish discovery, representational compression, learned dynamics and instrumentation failure. Against every method include zero effect, suffix, conditional mean, attention, recency, norm, matched-width random features, random masks and all-reader replay.

Score **the intersection on a common denominator**. A verified trace requires a timely nomination, valid source and operation, verified route and in-tolerance immediate and delayed consequences for every required contrast. Report joint recall over all eligible events, precision among issued records, coverage, abstention, and unconditional verified yield per rollout. Sample unflagged windows with known nonzero probabilities and weight the audit to estimate missed events. Never multiply marginal accuracies from different cohorts. Bootstrap by problem or prefix family, keeping donor pairs, directions and sibling depths together. For rare effects collect more independent families, rather than more correlated interventions per history.

**D. Test actual alignment monitoring.** Use frozen, forward-in-time checkpoints from several RL runs, disjoint training and holdout reward environments and a new target family. Compare monitors seeing public context, actions and outputs, completed or truncated CoT, activations, and their combinations at the same decision cut. Use ground truth from controlled process interventions, independent environment outcomes and adjudication blinded to monitor identity. See [intervention-based monitorability evaluations](https://openai.com/index/evaluating-chain-of-thought-monitorability/) and [released evaluation resources](https://openai.com/safety-alignment/monitorability-evals/). Measure the incremental value over the strongest existing monitor, including disagreements and correlated misses. An outcome may be acceptable although its underlying method violated the task constraint, or vice versa.

At prevalence $\pi$, precision is $\pi\,TPR/[\pi\,TPR+(1-\pi)FPR]$. At an illustrative 0.1% prevalence, 90% recall and 1% false-positive rate, only 8.3% of flags are true. Achieving 50% precision at that prevalence and recall requires FPR around 0.0901% or below. Even zero false positives would require about 3,325 independent benign rollouts to place a one-sided 95% binomial upper limit near that level. Correlated prompts require more. Report precision-recall curves, recall at a fixed budget, reliability and Brier score, accepted risk versus coverage, alerts per rollout and per hour, time before action, subgroup tails and compute overhead. A token-wise operating point cannot be applied unchanged to a maximum over thousands of tokens.

**E. Separate observation from optimization.** Run a frozen shadow monitor first. Keep independent policy evaluation, sampled full replay and an unmodified reference monitor. Test adaptive distribution shift before using a score for reward or automatic blocking. A model can change a measured proxy while retaining an undesirable behavior. Validate incremental detection on future checkpoints at the operating point, ensure no unacceptable loss of existing coverage, and test fallback behavior for dropped telemetry and numerical mismatch. The README's 100% collection and 0.1–1% audit fractions are proposed budgets. Set them from measured event rates and uncertainty.

### Loom as an independent comparison

The [Loom workspace](../loom/README.md) is a useful architectural test plan. Its [hook](../loom/src/loom_interp/hooks.py) computes vertical output norms relative to vector state norms, with missing matrix observations zero-filled. That ratio differs from measuring the two actual additive contributions to the same head. Require an explicit channel-present flag, verified tensor identities and real-checkpoint parity before interpreting a zero. Test vector-only, matrix-only, joint and matched-null swaps, estimating the interaction as joint minus both individual effects relative to base. A storage format alone does not separate control from content. The current mock tests establish software behavior only.

## 11. Reproduction and limits

The analysis adds two read-only CPU audits and their JSON outputs. They use the original trusted, local M1/F5 bundles and saved refinement models, which a clean clone lacks. [Audit code](audit_loop.py) and [results](audit_loop.json) cover cohort selection, depth, trajectory statistics, triage, discovery, byte counts and replay. [Ablation code](audit_ablation.py) and [results](audit_ablation.json) cover the new monitor fits. The scripts neither change target weights nor rewrite research results.

From the repository root with the local environment and bundles present, run the following. Redirect audit output separately to preserve the archived review.

```bash
cd loop
export PYTHONPATH=src:../loom/src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python ../docs/audit_loop.py
.venv/bin/python ../docs/audit_ablation.py
.venv/bin/python scripts/inkling_rl_deployment_dryrun.py "$(mktemp -d)"
.venv/bin/python -m pytest tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests
```

The dry run matched all substantive counts and rates, with small floating-point differences in parity TV and different elapsed time. The focused package and Loom tests passed 12/12. Across both workspaces 73 tests passed, one skipped and two legacy training tests failed because [they require CUDA](../loop/tests/test_training.py) and the environment had no available CUDA GPU. The full target checkpoint, published causal interventions, distributed serving and live RL were not rerun. Historical numerical results outside the new checks are attributed to local experiments. New ablations are exploratory reuse of existing cohorts, without a preregistered fresh test or population-level confidence guarantee.

**Decision rule.** Keep the causal replay tools and investigate the incremental value of the passive measurements. Promote a bounded monitor only once it adds independently verified, timely detections at an acceptable review cost across future checkpoints. Reserve “semantic reconstruction” for events whose names, routes and consequences pass together. No current result justifies substituting a generated account for all hidden computation.
