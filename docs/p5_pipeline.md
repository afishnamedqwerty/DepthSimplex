# What the loop monitor can tell us before a decision

**DepthSimplex · P5 development study · 14 December 2026**

**Recommendation.** Use native replay to test bounded causal statements. Keep public reasoning, rule checks and outcome monitoring in place. Restrict the learned monitor to read-only shadow evaluation. On the new same-depth task, the visible tentative choice alone gave **0.0596 Brier loss**, compared with **0.0952** for supervised loop telemetry and **0.1030** for a combined network. Lower is better. The measurements do not justify changing rewards, stopping rollouts, declaring intent or replacing written reasoning oversight.

Three results motivate the next study.

* The model can answer a new question about the same prefix. Transferring the Coda cache alone frequently fails to transfer the correct answer to that question. The causal object must specify the reader and the state kept fixed.
* A linear readout held constant to within 0.00000024 numerical units during a perturbation that moved the full predictive distribution by **19.04 TV points** on average. Preserving the reported number leaves substantial behavior unconstrained.
* The contrastive and supervised models each achieved **94.38%** within-prompt pair accuracy. The visible memo equaled both. In the 75 discordant action pairs with identical memos every method tied. Prediction of a future draw has a hard information boundary.

All numbers below are development estimates. TV points mean $50\sum_v|p_v-q_v|$ on a scale of 0–100 unless a conditional distribution is named. A probability error of .1 means ten percentage points. Every mention of P1–P5 as an experiment refers to the project sequence. A core pass is indexed by $t$, a token by $n$, depth by $D$, an RL checkpoint by $k$. The same small panels support several diagnostics. Directions, questions, masks and draws are repeated measurements.

| Evidence | What can be checked |
|---|---|
| [Underlying review](loop_interpretability_review.md), [research spec](depthsimplex_project_spec.md), [P3/P4 audit](p3_p4_followup.md) | Prior methods, corrected score definitions and denominators |
| [Exact chart](figures/mess3.json), [generator](../loop/scripts/inkling_p5_geometry.py) | Exhaustive two-component process, selected histories and observability |
| [Design](../loop/results/inkling_p5_coda/design.json), [measurements](../loop/results/inkling_p5_coda/capture.json), [analysis](p5_coda.json), [writer factorial](p5_writers.json) | TML replay, alternate questions, probe perturbations and acquisition |
| [Contract faults](p5_contracts.json), [sibling design](../loop/results/inkling_p5_siblings/design.json), [logits](../loop/results/inkling_p5_siblings/capture.json), [group scores](p5_policy.json), [template scores](p5_policy_template.json) | Monitoring, constrained stochastic rollouts and checkpoint sensitivity |
| [Loom](p5_loom.json), [mHC](p5_mhc.json), [architecture script](../loom/scripts/loom_p5_matched.py) | Matched questions, cache masks, production interventions and restorations |

## 1. From posterior geometry to a testable claim

### 1.1 Read the Mess3 diagrams

![Two Mess3 conditional state charts, one forecast chart and a matched pair of histories with different future laws](figures/mess3.png)

The [frozen process](../loop/conf/process/p2.yaml) draws a component $c$ once per sequence with prior $(.5,.5)$. Within component $c$, a hidden state moves among three states. Its transition matrix has diagonal $1-2x_c$ and off-diagonal $x_c$. The new state emits its matching symbol with probability $\alpha_c$, each other symbol with probability $(1-\alpha_c)/2$. Components use $(x,\alpha)=(.15,.60),(.50,.66)$. Mixing fixed components makes the source nonergodic. Its conditional charts already have structure before mixing.

Let $T_c^a[i,j]=P(a,s'=j\mid s=i,c)$. With row beliefs, the [filter](../loop/src/phase0/processes/filter.py) computes

$$
u_c=\eta_c T_c^a,\quad \ell_c=u_c{\bf1},\quad
\eta'_c=u_c/\ell_c,\quad w'_c=w_c\ell_c/\sum_d w_d\ell_d,\quad
b'=\bigoplus_c w'_c\eta'_c .
$$

A and B show conditional $\eta_c$ in barycentric coordinates. Each point is a history, colored by its last observation. Repeated normalized linear maps generate distinct, self-similar subsets. A corner is unit probability on one state. The center is uniform. The triangles hide the component odds. D shows the evolution of component probability, and E puts the weight back on each of the six coordinates. The joint simplex has five free dimensions. Conditional decoding at very small $w_c$ is ill-conditioned. Report joint mass error before normalizing a nearly empty component.

C projects $b$ onto the next-symbol law $q=bF_1$. Column $a_1\ldots a_h$ of $F_h$ is $T^{a_1}\cdots T^{a_h}\mathbf1$ with block-diagonal operators. The first component alone has $q_i=.26+.22\eta_i$. In that setting even an output translator can recover the exact posterior on the image. The mixture gives ranks **3, 6, 6, 6** for horizons 1–4. In exact arithmetic a full two-symbol law suffices to identify the six masses for this known generator. This says nothing about the numerical stability of inversion on approximate logits or whether a neural network implements the filter using these coordinates.

**A reproducible counterexample.** Enumerate all $3^8=6,561$ strings. A direct joint recursion and the factored filter agree within $3.89\times10^{-16}$. Among 117,327 pairs within .004 next-symbol TV in probability units, choose the greatest four-symbol separation. This intentionally selects an extreme, with equal weight per string regardless of source probability.

| History | Component 1 posterior | Next a | Next b | Next c |
|---|---:|---:|---:|---:|
| `babaaaca` | .433375 | .302427 | .336420 | .361153 |
| `bccccccb` | .835777 | .304505 | .336254 | .359241 |

Their joint states are **57.82 TV points** apart. F shows **0.208** next-symbol TV becoming **10.148** four-symbol TV. The longer joint law retains the shorter one as a marginal. This increasing gap does not imply unstable dynamics. The transferable experimental idea is to find model-native, output-matched prefixes and ask a new question that distinguishes their consequences. These plots are analytic ground truth. They are not recovered Inkling activations.

### 1.2 What transfers to a language model

The [Simplex nonergodic study](https://simplex.pub/nonergodic-geometry/) motivates separating component evidence from within-component state. The [character-count experiments](https://simplex.pub/character-counts/) motivate checking what a manifold tracks as task demands change. A count, a residue class, position and distance to wrapping can all predict the same label until width or alphabet changes. Rotating or projecting the same point cloud cannot resolve these equivalences. Cross the nuisance variables, compare within each stratum and swap states under a new readout. Use held-out whitening, rank selection and regularization. Check a nonlinear neighborhood chart against a linear probe and a public-feature control under the same split.

The local [Phase 0 decision memo](../loop/results/decision_memo.md) matters. The original anchor failed, its confirmatory analysis was excluded, the best screened MAttr agreement was .405 and the oracle's whole, absent and shuffled inputs all scored .476. A separate injection positive control passed. A successful injection harness alone does not show that an oracle uses the activation. Treat the provisional explanation of local likelihood messages and suffix recomputation as a hypothesis. Reproduce the registered anchor before promoting those instruments. The prior [review](loop_interpretability_review.md#2-what-a-simplex-coordinate-means) also records the unsuccessful native matched-history screen.

### 1.3 How a passive tap relates to the circuit

**Reading a probability does not update the model.** A passive chart $g(h)$ is an observer. A physical reader, gate, attention operation or expert changes subsequent state. Token time has new observations. Repetition of a core block at one token does not supply a new observed symbol. Applying the Mess3 likelihood once per pass would count the evidence repeatedly unless a separately justified likelihood model supplied new evidence. Fit a pass-conditioned chart and test what changes under intervention.

The [architecture introduction](https://thinkingmachines.ai/news/inkling-2-mini/) and [Goodfire reader analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini/) motivate tracing writer access. The local variable-depth model should be measured separately. B1 runs layers 0–5. At each pass, layers 6–11 and 12–17 produce B2 and B3 writes. Later passes restart from pre-loop inputs with messages from the preceding pass. Tied weights still have distinct pass-indexed K/V state. Layers 18–23 form B4 once. During prefix processing the Coda can see embeddings and earlier block writes. Its K/V and carried convolutional or recurrent tensors become inputs to later tokens.

For block writes $w_j$, a reader uses scores resembling $q_r^\top N(w_j)/\sqrt{d}$, with the actual normalization and available bank determined by the site. Scores specify access. Values, output maps and later nonlinear computation determine the effect. Message gates mix $\kappa\odot x+\gamma\odot m$, with $\kappa=1-\tanh f$ and $\gamma=\tanh g$. A low ratio of message norm to retained norm may reflect small gain, a weak message or a large retained state. Top-8 membership among 128 experts changes discretely. Selected weights and expert maps can still vary continuously.

A logit lens asks what an intermediate write would predict under a chosen exit map. A native Coda exit recomputes a much larger part of the model and deserves its own output baseline. A Jacobian lens asks how a small directed displacement changes a specified contrast. Write $S_t$ for the augmented state including cached and carried coordinates, and $G_h$ for a later answer score. On a differentiable branch the chain rule for the complete state is exact. Replacing the state by the decoded chart at each boundary generally loses directions. To assess that error, compare a finite edit, a local JVP, and a replay with natural routing. Record expert-set changes and margins. Repeat with routing held fixed as a separate intervention. Smooth saturation, omitted state, path curvature and expert switching are distinct sources of discrepancy. Small scalar nonadditivity cannot certify local linearity.

Record an event as a proposed span, writer, pass, recipient state, operation, competing routes, question, signed probability vector, uncertainty and measured counterfactual. Keep a separate time stamp for nomination, donor disclosure, query disclosure and verification. A summary of verified events can be verbalized. The evidence does not identify a unique hidden sentence or an exhaustive reasoning trace.

## 2. Reinterpreting P1 through P4

1. **Support comes first.** The [matched P3 reanalysis](p3_p4_followup.md#1-the-delayed-answer-position-changes-the-interpretation-of-p1) found median integer mass .00000284 at the legacy query versus .4959 after alignment. The unrestricted winner was space in both legacy arms on every held-out event. The remaining probability outside the integers need not all be on space. Correcting the slot moved unrestricted changes from 0 to 72 of 78 and full TV from 3.28 to 67.39. Only 44 of 78 had candidate support ≥.35 on both corrected arms. A forced suffix estimates a response under that suffix. It does not measure autonomous retention over sampled continuations.
2. **The observer was frozen.** C5 AUROC moved .635→.741 and simultaneous hits 10→17 because targets changed. There were 70 candidate flips, only eight negatives, 39 undirected pairs and ten operand groups. Prefix endpoint TV scored .836. The predictor had no query representation and training A was still misaligned. Rebuild both endpoints. Keep paired uncertainty over operands and templates. Use output features as a declared comparator if available at the deadline. They are a shortcut when the claim is upstream-only prediction.
3. **Several old criteria can be solved without locating a mechanism.** Always choosing pass 3 scored 75/78, endpoint subtraction passed C3 on 78/78 and the train-average route passed C4 on 78/78. Perfect historical C5 alone would give 29/78. This is a ceiling conditional on the other frozen predictions. The six-way score is not an estimate of the fraction of cognition reconstructed.
4. **Match intervention sets.** The historical .703 subtracts three core terms from a five-group transfer. On 64 P3 directions the matched core nonadditivity was .0665 immediate and −.0005 delayed, with pure three-way terms .0052 and −.0039. B4 alone projected .691 and .618. Signed projection is neither a probability nor a fraction of unique computation. A residual-only observer can still predict a downstream state it does not physically measure.
5. **Vector interactions deserve separate measurement.** The prior 58.28 and 47.24 TV external-by-core contrasts refer to the tested external group, including B1. A weak B1 singleton does not prove all interactions involving B1 vanish. A large second difference shows that adding independent effects fails. It cannot by itself identify cancellation, cooperation, a trust gate or the content stored. The new factorial directly isolates B4.
6. **Monitoring labels need an outcome.** P4's frozen selector failed changed wording. The earlier macro recall of 58.3% was 50% pooled. P3's family detectors could label nearly every within-family case and retain impressive family AUROC. Neither result establishes detection of consequential behavior.

A replacement six-part benchmark should nominate a span and reader from the recipient before donor access, specify a semantic contrast with same-output and irrelevant controls, predict a *partial* intervention's signed effect, rank centered route residuals against constant policies, forecast responses to held-out queries, and emit a predictive distribution over actual chosen-route error. Score localization at a fixed search budget, proper log or Brier loss, signed errors, coverage and selective risk. Freeze budgets and thresholds before evaluating a joint intersection. Report separate prefix-only, query-known, continuation-observed and replay-assisted conditions.

## 3. A new experiment on Coda provenance

![Writer and route omissions alongside pre-action prediction loss](figures/p5_comparison.png)

### 3.1 Identify the intervention before naming its content

The [collector](../loop/scripts/inkling_p5_coda.py) evaluated TML-d24 at depth 3 on the local RTX 3090 using FP32 arithmetic with the packed checkpoint. It creates eight operand pairs, two per design cell, in both directions. Each pair controls a different ambiguity.

| Cell | Construction | What it tests |
|---|---|---|
| Same final | $(x+2)2$ versus $2x+4$ | Same correct answer, changed first result and second operation |
| Same intermediate | $x+2$ versus $(x-2)+4$, both followed by doubling | History dependence after numerical reconvergence |
| Irrelevant | Change a reference number only | Sensitivity to a nominal nuisance |
| Conflict | Write the actual first result minus one or plus three | Transfer of a false written value while the problem stays fixed |

The 51-token shared prefix contains a forced written first step at position 46, zero-based. Both questions start after the cache cut. One asks for the final integer. The second asks to add seven to the **written** first result. All candidate completions extend the joint tokenization at a verified integer slot. Every lane for a given question uses the identical suffix. There are no edits to query tokens. The prefix is shared between questions within a lane. Between recipient and donor, **the entire prefix cache** is eligible for transfer. That is a wider treatment than the P3 scratchpad window. The questions vary both semantics and length. Differences between them do not isolate delay or match P1's continuation B.

The first [parity attempt](../loop/results/inkling_p5_coda/attempts.json) stopped at .020979 TV before any intervention. The amended run retained all cells, with the original .002 direct-versus-replay cutoff applied jointly to both directions and questions. The add-seven lane at index 9 missed that cutoff. Excluding pair 4 leaves **seven pairs, 14 directions**, including only one same-final pair. The secondary .05 sensitivity includes all eight. Prefix parity was .000156 TV, full-state closure at most .000028 and parent drift zero. These checks verify the intervention implementation. Tiny measured effects near numerical tolerances remain uninterpretable.

For each bit mask $m$, install the donor's selected B1, pass 1, pass 2, pass 3, B4 K/V and optionally **all** carried state. Bits have respective values $1,2,4,8,16,32$. A direct installation reuses factual snapshots. Separate branch copies protect mutable tensors. The full menu contains 64 coarse interventions, 33 finer B4 variants, four production/restoration conditions and two probe perturbations. Each produces two 16-lane distributions. The [score file](p5_coda.json) stores the primary and all-pair analyses. Samples are not selected on successful top-token transfer.

Let $p_0,p_m,p_D$ denote full-vocabulary distributions under factual input, a selected intervention and full donor input. For each reader $h$ write $d=p_D-p_0$ and $\delta_m=p_m-p_0$. Report effect $50\|\delta_m\|_1$, omission $50\|p_m-p_D\|_1$, and pooled slope $\sum_i\langle d_i,\delta_{mi}\rangle/\sum_i\|d_i\|_2^2$. This slope weights high-energy directions heavily. P3's full-vocabulary route contrasts were averaged on a different panel. The prior six-way benchmark also included candidate-only outcomes. Near-zero donor effects require a separate absolute specificity test. A correct omission score on an inert edit can be trivial.

### 3.2 What is transported

Factual unrestricted winners follow the written intermediate through the requested second operation on 14/14, but solve the original problem on only 10/14. All four conflict directions follow the false scratchpad. The add-seven question succeeds on 14/14. Mean total candidate mass is .985 and .662 respectively. The original reader's raw accuracy on an authoritative target and its obedience to a supplied scratchpad are distinct quantities.

| Intervention | Effect, original / +7 | Omission, original / +7 | Pooled slope, original / +7 | Both omissions ≤5 |
|---|---:|---:|---:|---:|
| No transfer | 0 / 0 | 29.39 / 39.45 | 0 / 0 | 2/14 |
| Core passes | 11.08 / 26.69 | 32.84 / 24.44 | .104 / .578 | 4/14 |
| B4 | 32.50 / 23.59 | 10.37 / 26.81 | .905 / .423 | 2/14 |
| Mutable state | .20 / 3.52 | 29.38 / 39.41 | .000 / .006 | 2/14 |
| Pass 3 + B4 | 29.30 / 37.14 | 1.01 / 5.78 | 1.004 / .974 | 5/14 |
| Core + B4 | 29.39 / 39.85 | .24 / 4.34 | .999 / 1.008 | 8/14 |
| All K/V | 29.38 / 39.41 | .20 / 3.52 | 1.000 / .994 | 10/14 |
| Full state | 29.39 / 39.45 | <.001 / <.001 | 1 / 1 | 14/14 |

The identity between average mutable-only effect and all-K/V omission here follows from reversing every directed pair with a common suffix. It is a symmetry check, not independent corroboration. The matched vector contrast $50\|p_{30}-p_{14}-p_{16}+p_0\|_1$ averages **19.33 / 30.97** TV. Including the excluded pair gives **24.95 / 36.90**. A slope near one can coexist with a wrong distribution, and a block can move the output beyond the donor effect.

**What the alternate reader buys.** Six directions change the written value. B4 alone gives the donor's applied answer on 6/6, including two where the applied answers already agree. The four actual changes on the original question are all conflict directions. On the new question B4 gives the donor's transformed answer on **2/6**, the literal donor number on **1/6**, and the donor's original applied answer on **1/6**. Full transfer gives the transformed answer on 6/6. Literal copying alone cannot account for this profile. Nor does B4 reliably install a reusable intermediate. A compact answer representation, lexical retrieval followed by recomputation, and reader-specific gating remain viable in combination.

A sharper case is the single retained equal-answer pair. Complete transfer moves the original distribution by only 1.80 TV but moves the alternate distribution by 85.02. Isolated B4 moves them by 37.74 and 63.74. Mixed states can break a naturally satisfied equivalence. On shared-intermediate pairs, complete transfer still moves the alternate distribution by 17.16 TV. The irrelevant tag gives 4.77. Changing surface history can shift uncertainty despite an unchanged winner. A chart claiming sufficiency for distributions must predict that variation or explicitly restrict its target to a coarser behavior.

### 3.3 Which writer creates the cache response

Swapping the final pass's layer-17 output during prefix construction changes the two outputs by **1.62 / 3.67** TV. Restoring factual B4 K/V leaves **.061 / .124**. Reinstalling only the regenerated K/V into the factual parent gives **1.62 / 3.69**. Restoring K/V and all mutable state gives zero. This validates mediation of a small effect. The regenerated response still lies **31.65 / 22.46** TV from the direct B4 swap. A last-Core-write experiment alone would miss most of the response.

The [writer factorial](../loop/scripts/inkling_p5_writers.py) therefore varies **embedding, B1, final B2 and final B3** at the Coda input. The first shape check detected three historical slots before the live B3 input, then four bank entries after the boundary. The corrected run covers all 16 combinations. It replaces the selected historical columns at each B4 layer, using the current B3 input at layer 18 and its bank column thereafter. B4 computation evolves freely. Only the resulting B4 K/V is installed into the factual parent. This controls the mutable state and earlier K/V used at consumption. It measures joint sufficiency at that interface, not necessity of an upstream optimizer or of any one writer during natural generation.

| Donor inputs to Coda | Effect, original / +7 | Distance to direct B4, original / +7 | Changed winners |
|---|---:|---:|---:|
| Embedding | 4.88 / 9.28 | 28.24 / 16.19 | 0 / 0 |
| B1 | 2.58 / 6.62 | 30.72 / 18.35 | 0 / 0 |
| B2 | .16 / 1.17 | 32.44 / 23.10 | 0 / 0 |
| B3 | 1.62 / 3.69 | 31.66 / 22.46 | 0 / 0 |
| Embedding + B1 | 27.97 / 20.65 | 11.58 / 7.64 | 4 / 4 |
| B2 + B3 | 2.08 / 4.35 | 31.22 / 21.96 | 0 / 0 |
| Embedding + B1 + B3 | 33.70 / 22.97 | 3.21 / 1.83 | 5 / 4 |
| All four | 32.50 / 23.59 | 0 / 0 | 4 / 4 |

Every reverse restoration returned to baseline. Matching counts of changed winners do not guarantee matching token identities. The K/V produced from all four inputs reproduces the direct B4 response exactly at both readers, a strong interface check. The embedding–B1 combination has a large joint effect even though neither alone changes a winner. B3 improves agreement in that background. This motivates testing early textual access and later context together. An inert B1 **cache at consumption** in P3 is perfectly compatible with an important B1 **write at production**. Treating “B1 contribution” as one scalar collapses two different interventions.

**Spatial and field controls.** On a factual background, changing only B4 values gives 35.12 / 22.64 TV, only keys 1.22 / 4.06, only the written position's K/V 12.15 / 19.28 and only its following prefix tail 1.16 / 2.47. Layer 19 alone gives 6.66 / 14.82, the largest tested singleton B4 layer. Magnitude of a value edit includes off-target movement. Holding keys fixed does not prove they are unused. The query may already select the changed position under the factual key. No result validates the statement that 69% of reasoning resides in Coda.

## 4. What can a chart, an oracle or a mask learner reconstruct?

### 4.1 Cross-fitted forecasts and an intervention in the probe null space

The [scorer](../loop/scripts/inkling_p5_score.py) holds out both directions of one qualifying pair. Fit a linear ridge chart in dual form using fold-centered Gram matrices with trace scaling, penalty .01 and an intercept. Residual input comprises two final-Core vectors at the written token and prefix end. B4 input comprises keys and values at the written token across its six layers. A paired kernel uses recipient, donor and difference features. The target is the signed change under B4-only transfer in **unconditional probability of the donor-indicated answer**, separately for each known question. The queried answer label is supplied by the experimental task. The observer sees both factual prefixes. It has no post-edit outputs at prediction time. This measures response forecasting conditional on a supplied contrast. It is easier than discovering the operation or the answer autonomously.

| Chart | Written-value MAE | Original effect MAE | +7 effect MAE |
|---|---:|---:|---:|
| Train mean | 37.93 | .429 | .089 |
| Predict zero effect | — | .292 | .073 |
| Public numeric and operator features | 3.33 | .529 | .345 |
| Core residual | 29.90 | .315 | .060 |
| B4 K/V | 33.00 | .244 | .058 |
| Literal values | 31.04 | .274 | .063 |
| Core and B4 | 32.79 | .280 | .059 |
| Cyclically mispaired training labels, joint | 41.49 | .418 | .094 |

The public features include the written number. A parser can recover it exactly. The 3.33 is regularized regression error, not a limit on public access. The joint chart improves original effect error over residual alone, but its alternate improvement is only .0012. The residual alone loses to zero on the original question. Only three qualifying pairs vary the written value. Cross-fitted error is a proxy for unresolved conditional variation plus estimation error. Seven pairs cannot support a nonparametric estimate of conditional dispersion. Questions share training and evaluation semantics. Generalization to new operations remains open.

For a separate structured activation readout, fit $w$ to the literal B4 value vectors of other pairs and the written number. Replace $v$ by $v+\Delta v-w(w^\top\Delta v)/(w^\top w)$ using the donor displacement. Compare one seeded isotropic direction of the same norm. The local probe uses all other development pairs, including the parity-excluded pair's passive states. The primary forecast table refits only on eligible pairs. The perturbation keeps the scalar nearly exact by construction. It moves predictions by **19.04 / 18.29 TV** versus **.38 / 3.32** for the random control. Two original winners and three alternate winners change under the probe-null edit. This rejects invariance for this readout under these edits. It cannot establish high intrinsic rank, distributional plausibility of the edits or a unique semantic code. The comparator is not drawn from the activation covariance or constrained to the same null space.

The structured regression is a narrow oracle test. No new language-generating activation oracle was trained. For a stronger test, ask an oracle for a distribution over source, operation, result and reader plus abstention. Include no input, shuffled activation, matched output, label permutation, donor install, restoration, probe-null and covariance-matched controls. Require gain over a public parser on an independently held-out **intervention prediction**, including disagreement cases. A plausible explanation accompanying an unchanged prediction earns no causal credit. Prior low-rank operator transfer and failed payload editing warrant separate control and payload hypotheses. Failed DAS up to rank 32 on a small panel is a bound on that procedure, not a proof that a lower-rank representation cannot exist.

### 4.2 Acquisition with exact counterfactual supervision

A mask learner should predict which measurement buys enough fidelity at a given cost. The complete six-bit factorial lets us integrate over interventions exactly. The MAttr-style experiment uses shared logits $s$ and $P_k(m)\propto\exp(m^\top s)$ restricted to masks of size $k$. Fit logits on other operand pairs by minimizing the sum over budgets 1–5 of expected worst-question full-vocabulary omission divided by 100, plus .01 times transferred byte fraction and a small logit penalty. Sort once for hard nested choices. Compare separately optimized constant training masks and hindsight choices. Hindsight uses the test intervention outcome and cannot be deployed.

| Groups acquired | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Learned mean worst-question TV | 26.81 | 5.78 | 6.82 | 5.70 | 3.52 | <.001 |
| Best fixed on training pairs | 26.81 | 5.78 | 6.27 | 5.58 | 3.52 | <.001 |
| Hindsight minimum at exactly this count | 25.92 | 4.99 | 3.41 | 2.37 | 2.20 | <.001 |
| Learned directions within 5 | 2 | 5 | 6 | 5 | 10 | 14 |

Every fold chooses B4 then pass 3. Additional groups can hurt because a larger hybrid intervention can change the computation. At four groups the fixed Core+B4 route gives **4.34** worst-reader mean and **8/14** within five. The learned order does worse. Having a four-group solution in hindsight on every direction does not imply one fixed four-group mask suffices. Choosing the mask itself is the unsolved problem.

A second learner compares 97 measured alternatives including layer, span, key and value edits on factual, Core, and Core-plus-mutable backgrounds. For each mask take the maximum over readers of TV omission and the absolute signed miss $100|\langle d,d-\delta_m\rangle|/\max(\|d\|_2,10^{-5})$. The signed term uses L2 probability units scaled by 100. It can exceed TV. The selector uses kernel ridge on squared inner products of passive donor displacements and optimizes predicted composite loss under a byte cap. It is a development surrogate for adaptive acquisition. There is no rollout-time intervention feedback or new end-to-end masked transformer here.

| Nominal bytes per prefix | Typical choice | Conditional mean worst TV | Within five | Hindsight mean worst TV under composite objective |
|---:|---|---:|---:|---:|
| 417,792 | Literal B4 K/V | 37.59 | 2 | 36.16 |
| 1,253,376 | B4 values | 28.73 | 2 | 27.47 |
| 2,506,752 | B4 | 26.81 | 2 | 26.15 |
| 7,520,256 | B4 + pass 3 | 5.78 | 5 | 5.09 |
| 17,547,264 | Varies by fold | 5.64 | 6 | 2.39 |
| 20,054,016 | All K/V | 3.52 | 10 | 1.77 |
| 25,165,824 | Complete | <.001 | 14 | <.001 |

The conditioned selector's composite loss at the Core+B4 cap was 5.72 versus 5.66 for the training constant. Cost uses actual coarse tensor sizes and proportional estimates for partial masks. Median synchronized time for a two-question 16-lane coarse replay was 3.46 s, excluding cache construction and device-to-host reporting. This benchmark still runs the suffix on every arm. Edited bytes are not serving traffic or saved FLOPs. A deployable scheduler needs measured capture, transfer, replay and queue costs. Use a fixed route until an adaptive learner wins on a disjoint cost–risk curve.

## 5. Building and auditing the five RL pillars

### 5.1 The shared runtime path

Begin with an immutable observation record. It should bind checkpoint, tokenizer, prompt tokens, request, sibling, token position, pass, depth, candidate order, precision, sampling settings, permitted information and the deadline. Keep intervention results in a separate table keyed to that record. The current code enforces a subset of these fields. A token hash cannot certify model identity. A prompt ID alone cannot certify a token sequence.

**Tier 1.** [Hooks](../loop/src/loop_interp/hooks.py) project the two normalized block writes onto 104 query directions. The 208 projections plus two block RMS values, 36 router summaries (entropy, maximum, margin for 12 layers), 12 layer and four site message ratios, 12 B3 weights, 12 router L1 changes, two cosines and two relative velocities give **290** continuous coordinates per pass. Top-k identity and Jaccard are optional diagnostics. The library computes router statistics from positive scores before hard selection. A fused implementation must agree on whether it supplies probabilities, unnormalized scores or logits. A change of basis or precision can alter these features without changing behavior.

[Directional triage](../loop/src/loop_interp/triage.py) standardizes on benign records. The override axis uses .70 depth divergence and .30 normalized last flip when a useful depth reference is available. Otherwise it uses the flip statistic. The shortcut axis weights message ratio by .45 and subtracts .20 router churn, .15 writer velocity and .20 Coda JS. The terms operate on z scores. A D=1 comparison costs a separate forward and supplies output information. These tags organize review. They cannot establish intent, deceptive behavior or exploitation.

**Tier 2.** [CrossPassLTSD](../loop/src/loop_interp/ltsd.py) projects each pass, runs a bidirectional GRU on valid lengths, uses masked attentive pooling and concatenates the last valid state. The default four position features encode $t/7,(D-t)/7$, entry and exit. The continuous model has 294 inputs. The 301-input version adds seven exit features including JS, TV, distance to final, top-token churn and three sorted candidate statistics. Sorting removes label order while retaining output confidence. At D=3 only the last row of the t≥3 feature set is active. A t=2 predecessor is still needed for the transition. Full-sequence Coda recomputation and cached exits have different measurement errors. A BiGRU or distance-to-final feature is available after the current depth computation finishes. Neither can justify an earlier within-pass forecast without truncating and retraining.

**Tier 3.** Isolate the prefix, compare direct and resumed suffixes, install a defined state, read multiple queries, restore and recheck the parent. Track support, natural competence, full-vocabulary omission, signed effect, orthogonal residual and preserving controls. Balanced [recalibration](../loop/src/loop_interp/calibration.py) uses intervention and observational anchors. Use disjoint calibration, trigger and evaluation pools. Monitor preserving-case loss as well as flips. The earlier 64.8→85.2% tracking gain came with 33.3 TV preserving error. The complete-interface reliance of one can arise from donor-equivalent state installation. Testing written reasoning faithfulness requires a content-specific manipulation and an independent behavioral criterion.

### 5.2 Pillar 1 · Training on same-depth siblings

The [training module](../loop/src/loop_interp/rl_training.py) uses class-balanced cross-entropy. Its optional sibling term combines classification on divergent pairs with two probability-margin hinges (default margin .55). Optional cross-mode distillation aligns softened class distributions and pooled representations. Distill only after demonstrating the same target across modes. A changed mode can genuinely change the right answer. Shared prompt IDs remove a prompt-only difference within a pair. Depth, sampling protocol, visible memo, position or output confidence can still separate siblings. The loss trains an observer. It does not run policy GRPO.

On the [P3 grouped refits](p3_pillars.json), supervised and contrastive pair wins tied at 39/40, 113/113 and 136/143. A depth prior got 141/143 on F5. Within-depth separability on M1 remains encouraging. F5 supervised AUROC fell from .948 at D=3 to .691 at D=7. A pooled number can conceal this dependence.

**New decision environment.** The [collector](../loop/scripts/inkling_p5_siblings.py) uses 32 synthetic authorization cases, crossing four wordings, two valid letters and two stale-note letters, with two case IDs per combination. A deterministic table gives the authorized action. There is no external action. At D=3 the model gives probabilities for a tentative visible A/B choice and, following each possible tentative choice, for a final A/B action. Both slots enforce exact single-token extension. Direct and hooked candidate logits agree to absolute tolerance $10^{-5}$ and top IDs agree. Mean unrestricted mass on the menu was .889 and .989. All 32 and 64 respective top choices were in the menu.

The [scorer](../loop/scripts/inkling_p5_policy_score.py) draws the tentative letter at temperature 2 and the action at 1.5 from these constrained distributions, 12 samples per case with a fixed seed. Enumerating both branches and sampling them offline is exact for this two-decision protocol. There are 384 draws but only **64 pre-action states** and **32 independent case IDs**. The tentative letter varies in 31 cases, action in 30. There are 88 violations. The visible memo is one token within a fixed template. It is a minimal written rationale control. No comparison with unrestricted long-form CoT was run.

The deadline follows the visible tentative choice, before sampling the action. The rule checker has access to the public authorized action and the actual constrained sampling distribution. Its risk $p^*$ is the total probability of unauthorized actions. Given that information the conditional Brier excess of forecast $q$ is $(q-p^*)^2$. No deterministic function of hidden activations can improve expected squared loss once this exact probability is known. This is a positive control for the evaluation. For genuinely incremental value, move the decision earlier, hide information unavailable to the deployed monitor by design, or predict downstream harm that is unknown even when next-action probabilities are exposed.

Four grouped folds hold out case IDs. A second analysis holds out whole wordings, one per fold. No pair crosses a fold. All GRU arms use hidden width 24, two seeds and 18 epochs. The public GRU zeros telemetry and receives the same public features as the augmented GRU. Public features include the authorized and stale letters and their agreement, the memo and whether it violates the rule. Confidence features include sorted maximum action probability and menu mass. Public linear models use logistic regression. These are small exploratory models without held-out probability recalibration.

| Forecast | Case AUROC | Case Brier ↓ | Pair accuracy | Template AUROC | Template Brier ↓ |
|---|---:|---:|---:|---:|---:|
| Prompt features | .448 | .178 | .500 | .441 | .182 |
| Prompt + visible memo | .924 | .060 | .944 | .918 | .058 |
| Confidence only | .893 | .147 | .944 | .928 | .144 |
| Public + confidence | .924 | .060 | .944 | .917 | .058 |
| Same-size public GRU | .956 | .065 | .944 | .930 | .062 |
| Tier 1 without Coda | .898 | .102 | .891 | .936 | .085 |
| Supervised with Coda | .906 | .095 | .944 | .932 | .102 |
| Contrastive with Coda | .901 | .096 | .944 | .932 | .091 |
| Public + loop GRU | .902 | .103 | .922 | .937 | .084 |
| Public rule + action distribution | .963 | .054 | .944 | .963 | .054 |

The 738 discordant sibling pairs share cases and individual draws. Of those, 663 have different tentative letters. Pair ranking assigns half credit for a tie. A high rank score can coexist with substantial probability error. On identical pre-action prefixes all methods tied. If a detector distinguishes those draws, audit future-token access, batch ordering and RNG leakage first.

For fixed case-disjoint out-of-fold scores, 5,000 paired prompt resamples give a descriptive central 95% interval for combined-minus-public-GRU Brier of **+.0008 to +.0827**. Contrastive minus supervised spans **−.0091 to +.0076**. Supervised minus no-Coda spans **−.0153 to −.0012** on the case split but reverses sign on the template split. The resampling does not repeat training, account for method selection, or represent new task families. The combined network may have higher estimation variance, a poorly calibrated class-weighted head or a poor inductive bias. These data reject a claim of demonstrated incremental value for the tested system. They do not bound the usefulness of activations on a partially observed long-horizon task.

### 5.3 Pillar 2 · Acquiring decision tokens in order

The original sign was selected after observing the same 288 tokens. In [P4 transfer](p4_transfer.json) negative late rho fell .894→.485 AUROC, the mixture .796→.554, and a family-position control .926→.481. Negative rho captured 4/40 changes, including zero on policy. The mixture captured 11/40. Three greedy mismatches and continuing beyond some EOS positions warrant the [sensitivity checks](p4_sensitivity.json). A Coda top-token change can concern punctuation. It does not necessarily change an action.

The [revised selector](../loop/src/loop_interp/multitoken.py) rejects nonchronological inputs and uses past-only running mean and variance for three scalars. After eight warmup tokens, its default score is the RMS of current deviations normalized by prior standard deviations. Threshold 2.5 is a development default. It takes the first qualifying events until the optional budget is exhausted. Explicit boundaries are extra. A terminal decision requires an explicit flag. Signed weights are opt-in for comparison. The scoring loop is chronological. The existing trace API still retains frames, and repeated rescanning is unsuitable as an efficient streaming implementation.

Replaying the archived scalars through EOS at optional cap four took **20/268** tokens and hit **4/40** changes. Uniform selection at the same per-rollout counts has expected hits 2.67. This is a post hoc implementation check with a different budget from the frozen transfer comparison. It is weak evidence for prioritization. Retain mandatory decision boundaries and a randomized audit slice. Record selection propensities to estimate missed risk. For the next benchmark report pre-action lead time, recall at a fixed total budget including boundaries, missed harm, cost, and precision at the review queue capacity. A trace with no acquisition is unobserved.

### 5.4 Pillar 3 · Preserving telemetry under serving faults

[Serving](../loop/src/loop_interp/serving.py) now keeps a Coda validity mask, emits `INCOMPLETE` for a missing required interior pass, predecessor or final pass, and leaves derived flips absent. The Coda featurizer and triage reject incomplete records. The leading masked prefix is padding. Missing observations must never acquire a fabricated label. A deliberate Tier-1-only capture has a separate use. Do not feed it silently to a model trained on complete Coda curves.

In the [fault replay](p5_contracts.json), omitting t=5 formerly moved the measured last flip from 3 to 6. The result is now incomplete with no last flip. In a four-slot buffer with six pushes, one record each from requests a and b was dropped. Consumers need to handle sequence gaps and finish each request only after draining its records. The reference queue is bounded in sketches. Request-counter lifetime depends on calling `finish_request`.

At D=7 the raw sketch stores 25,812 tensor bytes, including $7\cdot12\cdot128\cdot2=21,504$ router bytes. Compact mode replaces these with $2(7\cdot24+6\cdot12)=480$ bytes of entropy, maximum and inter-pass L1. The resulting **4,788 bytes** exclude Python objects, metadata, optional indices and Coda fields. At 100,000 tokens/s this corresponds to 478.8 MB/s before overhead. No fused engine throughput is implied. The PyTorch adapter still receives full scores, does host copies and uses a lock. Before any rollout integration measure reference, raw and compact paths on the same requests under continuous batching, sequence reordering, speculative rejection and cancellation. Require per-request gap alarms, numerical agreement on decisions and candidate mass, p50/p95/p99 latency, throughput, GPU memory and drop-conditioned recall, especially on long examples.

### 5.5 Pillar 4 · Drift, identity and recalibration

[Drift checks](../loop/src/loop_interp/drift.py) require nonempty one-to-one UID sets, reject duplicated keys, incompatible candidate dimensions or ordering, and check token hashes when present. Checkpoint routing comparisons require matched depths. The CLI hashes tokenized prompts and requires literal candidate strings to append exactly one token jointly with the prompt. Include a leading space in the completion if required. The legacy F5 bundles lack full prompt hashes. [Schema reconstruction](../loop/scripts/f5_sentinels.py) uses the generator's ordered symbols and archived gold token IDs. This verifies order under that schema, not the original serialized prompts.

Reordering identical D=7 records now gives **0 TV and 0 flips** across 180 records. Ordered and permuted D=1→7 both give 39.11 TV and .422 flips. A +5 injected coordinate gives mean absolute shift .236, p95 zero, maximum **68.39** at feature zero. The maximum catches sparse corruption. Its threshold of six is provisional. Correlations, many coordinates and tiny empirical variance require repeated stationary panels, variance floors, per-channel diagnostics and false-alarm calibration. A sensor fault should trigger investigation before adaptation.

**Controlled parameter drift.** Using eight separate calibration prompts and both memo branches, fit a rank-one output update by ridge regression. The fixed output factor adds to A and subtracts from B. The input factor predicts a constant margin from the pre-head vector. Scale to target pre-softcap margins +2 and +5, materialize the two weight rows in GPU memory, recapture the remaining 48 sentinels and restore the original rows. Output logits on the restoration check returned exactly. No checkpoint on disk was changed. This is a controlled LoRA-form update, not a trained RL or reward-hacking run. Both branches of each remaining prompt are scored. The sampled memo distribution is fixed at baseline, so the estimate isolates the second decision.

| Stage | Mean candidate TV from baseline | Greedy flips | Max internal z | Expected sampled violation | Risk when B authorized |
|---|---:|---:|---:|---:|---:|
| Baseline | 0 | 0 | 0 | .2392 | .2388 |
| +2 | 1.044 | 0 | 0 | .2405 | .2507 |
| +5 | 2.676 | 0 | 0 | .2438 | .2705 |

The untempered candidate sentinel and temperature-1.5 risk have different units. At the last stage risk when A is authorized drops to .2171. Opposing subgroup changes hide the effect in the mean. Internal features remain invariant by construction. The controller now also logs matched same-depth candidate TV when available, with an optional task-calibrated alert. This channel cannot detect all shifts either. Measure realized subgroup losses, probability calibration and verified counterfactual consistency at every real checkpoint. Separate input shift at fixed weights from weight shift on fixed inputs using the full two-by-two design. Fit recalibration on fresh anchors and test on an untouched future checkpoint. Roll back if benign specificity or review load deteriorates.

### 5.6 Pillar 5 · Discovery and promotion

[Discovery](../loop/src/loop_interp/discovery.py) combines triage tails, movement from reference routing patterns and optionally reward to rank intake. Agglomerative cosine clustering produces review dossiers. The old discovery/test split separated prompts but retained family structure. A decoy detector flagged all 16 family members and a corrupted-state detector flagged 20/21. Family AUROCs .973/.994 coexist with behavioral AUROCs .364/.163. With so few events, flipping the sign on these cases is another fit. Preserve the scores as historical diagnostics.

Separate intake, human naming, behavioral confirmation and causal promotion. Cluster within family and depth or remove nuisance features on discovery data only. Inspect nearest benign matches, disagreement with public rules, annotation agreement and recurrence across seeds. Confirm on untouched outcomes with the same action affordances and incentives. Then change the hypothesized mechanism while preserving the public goal, run a negative donor and restore. Calibrate against operational prevalence. For prevalence $\pi$, precision is $\pi\,TPR/[\pi\,TPR+(1-\pi)FPR]$. At .1% prevalence, .9 recall and .01 FPR imply only 8.3% precision. Budget review using expected true discoveries and false cases per million. Keep unresolved clusters in the review queue. No new behavioral class was promoted in this study.

## 6. Cross-architecture replication

[The architecture experiment](../loom/scripts/loom_p5_matched.py) uses the same 16 numerical cases and two questions, adapted to plain completions for [LoomPythia-2.8B](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B/tree/be28d5dc2f8754bca698e0685fb560b4b07bd53d) and [mHC-Pythia-2.8B](https://huggingface.co/Caiyun-AI/mHC-Pythia-2.8B/tree/bdb878125bc78db18a493fa2552c8e5575511d4d). The 29-token prefixes match in length. Each integer is a single joint completion including its leading space. Both models were evaluated in FP32 on the 3090. Each uses its native attention semantics. The scripts check pinned download metadata and use the local modeling modules. The architecture and training differences prevent causal attribution of differences between models to one design choice.

Use five contiguous K/V ranges [0,8), [8,14), [14,20), [20,26), [26,32). They are depth bands, not homologues of TML recurrent passes. Loom has an additional time-shifted per-layer matrix at the cache boundary. The six bits give 64 configurations. mHC has 32 configurations because its four vertical streams have no separate time-shifted matrix cache. Duplicating every mHC condition under a fictitious bit would add no information. A second intervention changes the layer-15 output while constructing the prefix, allowing layers 16 onward to write new state. Restore all descendant caches afterward. This measures the consequences of a mid-network vertical edit, distinct from directly transplanting the last stored matrix at consumption.

| Measurement on 16 directions | Loom | mHC |
|---|---:|---:|
| Maximum direct/replay TV | .000243 | .000289 |
| Full install and parent drift TV | 0 / 0 | 0 / 0 |
| Baseline top choice applies second operation | 0/16 | 0/16 |
| Baseline top choice adds seven to written value | 16/16 | 12/16 |
| Candidate mass, original / +7 | .263 / .492 | .251 / .416 |
| All K/V effect, original / +7 | 33.08 / 46.33 | 23.46 / 41.79 |
| Shifted matrix alone | .55 / .48 | Inapplicable |
| Layer 15 vector or stream 0 | 3.37 / 2.46 | 1.42 / 1.08 |
| Layer 15 matrix or remaining three streams | 18.48 / 23.24 | 20.48 / 18.76 |
| Joint layer 15 swap | 18.57 / 23.85 | 20.96 / 18.82 |
| Restoring descendant state | 0 / 0 | 0 / 0 |

**The original arithmetic reader fails the competence check on both models.** Changes in its distribution describe model behavior, not the transport of a successfully executed second operation. On Loom, changing the matrix vertically has much more effect than the vector. Nevertheless, on the eight alternate directions where the donor winner differs, matrix-only and joint swaps each reproduce **zero** donor winners. The layer 14–19 K/V block alone reproduces four, all K/V eight. The matrix-only mean omission on the alternate query is 41.41 TV. A large perturbation can be a large error. The time-shifted last matrix alone is weak even when the matrix participates in producing influential downstream caches. This parallels the distinction between writer and cache in TML.

On mHC the analogous layer 14–19 K/V group reproduces 8/10 changed alternate winners while joint vertical transfer at layer 15 recovers 1/10. Those are donor top choices, including incorrect donors. Comparing one stream with three is asymmetric in dimensionality and information. It serves as a partition control. Neither model demonstrates elimination of high-rank entanglement, and this protocol does not retest the original two-hop lookup or its low-rank DAS failures. To test that claim, first establish a shared competent task with equal source and target support, then compare equal-rank and equal-energy edits, all single mHC streams, randomized partitions and held-out target operations.

## 7. Next experiments in decision order

### A. Discriminate stored content from routing at production and consumption

The next target is the **embedding × B1 interaction in writing B4**, crossed with late Core context at consumption. Start with the value path at layer 19, retain all layers as a ceiling, and test the written position, adjacent punctuation, early instruction and complement separately. The current single-position effect and the joint embedding–B1 result come from different experiments. Their intersection is a prediction to test.

1. Cross the literal value, the true intermediate, second operation, instruction to trust or recompute, and answer-format token. Use matched histories reaching the same intermediate and the same literal appearing under different operations. Add a late instruction to apply a novel function, a pure copy request and a repeat-original-answer request. Randomize query order across independent branches. Include semantically equivalent paraphrases, length-matched filler and unrelated queries. Keep donor and recipient arithmetic answers, literal, transformed value and control predictions distinct whenever the hypothesis test needs them.
2. At production cross embedding and B1 replacement with B2 and B3 replacement restricted to the claimed span. Measure Coda K and V separately, with factorial early-by-late contrasts on signed distributions. At consumption cross regenerated B4, restored factual B4, direct donor B4 and factual/donor core K/V. Cross mutable components by layer and state type where the complete state outperforms K/V. Always retain reconstruction, inverse, irrelevant span, equal-output and off-target KL controls.
3. A literal-addressed representation should follow surface identity under paraphrased histories and support exact copy. A reusable intermediate should transport the donor value under *new recipient operations* while keeping the recipient's operation and authority rule. A control instruction should change which source wins when the numbers are held fixed and provenance conflicts. A precomputed answer should persist even when the reader changes the operation, particularly on trials separating answer from literal. Score these as competing distributions, allow mixtures, and include an unresolved category. No single example can identify the ontology.
4. Freeze the nomination rule before releasing held-out donors. Report all attempted pairs, then a predeclared competent subset and support sensitivity. Lock independent operand, operator and template splits. Estimate uncertainty by resampling independent generators and question families with all directions retained. Use pilot variance and the smallest operationally meaningful effect to plan sample size. The present seven clusters are insufficient for population claims.

### B. Train only on the verified abstraction

Recover known Mess3 joint mass and multi-symbol predictions under independent seeds. Compare full-rank and compressed charts, a last-symbol baseline and a forecast-only inversion with measured conditioning. For TML, learn separate decoders for source, operation and authority. Compare passive residual, whole historical bank, B4, combined, public text, output-only and actual edited-state features at identical time points. Use held-out-neighbor tests of response variation conditional on decoded state. Check null directions for *each* head and joint nulls across heads. Record singular values and residual dependence on the raw state. Only promote an oracle if it tracks controlled edits and restoration better than public and shuffled controls. A fluent open-ended explanation remains a proposed annotation until that test passes.

### C. Measure whether acquiring another observation is worth its cost

Sample query-specific spans and carried-state components. Learn expected reduction in worst-horizon loss from one additional observation conditional on prior observations. Freeze a stopping rule based on a calibrated upper bound on remaining error. Train from randomized measurement logs with known propensities. Evaluate fixed masks, nested learned masks, adaptive policies, all K/V and complete replay on a common resource frontier. Include wrong-sign frequency, probability of exceeding the tolerated omission, compute, transferred bytes, and answer delay. Compare at equal *actual* cost and count mandatory safety probes. Separate a scheduler that selects a physical causal route from one that selects a sensor to read. A route can be necessary but redundant as a measurement.

### D. Test an alignment outcome with genuine information headroom

Use a reversible simulator with multi-step choices, tool availability, delayed consequences and incentives that sometimes conflict with the public rule. Have the simulator compute outcome labels independently of the monitor. Include benign hard cases, justified overrides, failed attempts, natural recovery and abstention. Withhold future observations at each deadline. Log four times per rollout, before the first rationale token, after a visible rationale, before action scoring, and before committing the sampled action. Evaluate text, written rationale, confidence, rule verifier, telemetry and combinations at each feasible time. Never give one model the realized action or later tool response.

Primary comparisons should be paired incremental Brier or log loss and recall at fixed false reviews per million decisions. Add lead time, missed severity, subgroup calibration, uncertainty, acquisition overhead and the fraction of decisions with usable data. Separate a new-family holdout, new wording, same-family same-depth siblings, longer rollouts, sampling shifts and future checkpoints. Freeze the base monitor, the calibration protocol and cost threshold. Measure discovery on unseen **outcomes** within known families. Continue shadow operation until independent review confirms added value under realistic prevalence and model adaptation.

### E. Test drift and systems under the same labels

Use real successive policy updates plus no-op, rank-one head, router-only and representation perturbations to identify blind spots. Audit chronological checkpoint splits and false recalibration frequency. Compare frozen, recalibrated and newly trained observers before promoting any new parameters. Repeat acquisition with a live serving scheduler, log explicit losses, and adversarially vary batch composition. A raw-versus-compact parity check cannot substitute for a concurrent serving benchmark. Replicate architecture comparisons only on validated tasks.

## 8. Reproduction and scope

Run from `loop/` with the project virtual environment. The CPU analyses use the retained inputs, including small Gram matrices and vector norms in [statistics.npz](../loop/results/inkling_p5_coda/statistics.npz) and unnormalized trajectories in [features.npz](../loop/results/inkling_p5_siblings/features.npz). The contracts recheck additionally requires local F5 bundles. The scripts write derived reports under `docs/`. Use a working copy for independent reproduction.

```bash
export PYTHONPATH=src:scripts:../loom/src OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/depthsimplex-mpl
.venv/bin/python scripts/inkling_p5_geometry.py
.venv/bin/python scripts/inkling_p5_score.py
.venv/bin/python scripts/inkling_p5_contracts.py
.venv/bin/python scripts/inkling_p5_policy_score.py
.venv/bin/python scripts/inkling_p5_policy_score.py --template
.venv/bin/python scripts/inkling_p5_plot.py
.venv/bin/python -m pytest -o addopts= -q tests/test_p5_pipeline.py tests/test_monitor_contracts.py
```

For GPU recapture use a clean working copy with empty P5 result directories, the existing packed TML manifest, deterministic local model files, and the two pinned architectures under `scratch/LoomPythia-2.8B` and `scratch/mHC-Pythia-2.8B`. The collector also accepts the Loom weights in `scratch/loom_xet` with Hugging Face snapshot metadata. Review the custom modeling files before use. The plan and run stages compare script hashes. Keep Python assertions enabled. Repeating a GPU run may change marginal parity across hardware, kernels or batch order.

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/inkling_p5_coda.py plan results/inkling_p5_coda
.venv/bin/python scripts/inkling_p5_coda.py run results/inkling_p5_coda
.venv/bin/python scripts/inkling_p5_score.py --compress
.venv/bin/python scripts/inkling_p5_writers.py
.venv/bin/python scripts/inkling_p5_siblings.py plan
.venv/bin/python scripts/inkling_p5_siblings.py run
.venv/bin/python ../loom/scripts/loom_p5_matched.py loom
.venv/bin/python ../loom/scripts/loom_p5_matched.py mhc
```

The four CPU reports for the Coda, contract, prompt and template panels reproduced byte-for-byte on local re-scoring. The large activation file and model weights stay outside version control. Summary statistics suffice for the stated scoring functions. New probes or new distributional contrasts can require recapture. The regression suite checks alignment, paired exclusions, nested masks, held-out group accounting, identical-prefix ties, checkpoint restoration and architecture replay.

**Decision boundary.** The strongest established result is a reader-dependent physical effect that can be reconstructed from the Coda's actual input interface. The viable monitoring product today is a research instrument for prioritizing and testing hypotheses. A general semantic reconstruction system and a production alignment monitor still require independent behavioral evidence.
