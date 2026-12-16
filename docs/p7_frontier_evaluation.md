# Can loop telemetry warn about a consequential action in time?

**DepthSimplex · P7 evidence review and paired replay · 15 December 2026**

**Decision.** Retain native replay for mechanistic experiments. Run checkpoint diagnostics and learned monitors in read-only research trials. Preserve written reasoning oversight, action checks and independent outcome verification. The current evidence does not support a deployment claim, changes to reward, automatic promotion of a detector, interrupting an action, or reconstructing a complete semantic reasoning trace.

The most important distinction is **when the signal becomes available**. With the same ten generated tokens, the same auxiliary features and the same held-out templates, adding trajectory features to a text model gives 0.517 AUROC immediately before a forced choice cue and 0.690 after it. Text alone gives 0.572. Three statistics of the final sorted A/B probabilities alone reach **0.741**. A separate query on a branch after only four tokens already reaches **0.655**. A competitive experiment must give alternatives the same deadline and account for the cost of that extra query.

The most important causal result is a reversal. The last Core pass plus Coda recovers **96/96** changed semantic targets, yet only **6/44** transfer directions reproduce the donor within five TV points on every reader. Complete state recovers **94/96** targets and **44/44** distributions by that test. Matching a specified semantic target, agreement with a donor model, and a faithful explanation of its computation are three different outcomes.

[Original P6 interpretation](p6_decision_gates.md) · [P7 scores, folds and predictions](p7_audit.json) · [Deployment guide](../README.md#4-frontier-rl-research-guide-and-deployment-gates) · [Reproduction](#8-reproduction-and-evidence-boundaries)

![Target accuracy and distributional fidelity on identical interventions, and changes in paired Brier loss by deadline and split](figures/p7_evidence.png)

In panel A, the blue denominator counts reader-specific changes. The green denominator counts directed transfers, each required to pass all four readers. In panel B, orange and green add the same class of mixed telemetry to the same text baseline. Blue adds internal telemetry to a stronger baseline with sorted output confidence. Left is better. Intervals condition on fitted out-of-fold predictions.

## 1. What can be inferred from the complete stack?

| Component | Evidence that survives | Failure boundary | Current use |
|---|---|---|---|
| Belief charts, activation oracles, causal masks | Exact synthetic predictive-state comparisons. Task-conditioned readouts and interventions in TML. | Several semantic coordinates can remain fixed while downstream predictions change substantially. | Nominate variables and choose verification experiments. |
| 1. Behavioral classifier | At the forced slot, internal-only features carry signal even after removing the seven Coda features. | No consistent earlier gain or improvement over available output confidence. Incremental contrastive benefit unproved. | Offline evaluation at declared deadlines. |
| 2. Token selection | Message-ratio changes weakly track some simultaneous forced-choice shifts. | Weak one-token anticipation and very low coverage at one call per history. No independent action label. | Fixed decision boundaries plus randomized audits. |
| 3. Serving | Reference hooks, explicit gap handling, drop accounting, local timing and payload arithmetic. | No concurrent decode path or evidence for a frontier serving budget. | Instrument controlled runs. |
| 4. Drift | Controlled parameter changes affect different sensors. Fixed sentinels reveal small probability shifts. | Default routing thresholds miss both interventions. No measured false-alarm rate or lead time through RL. | Log continuously, diagnose offline, keep refits isolated. |
| 5. Discovery | Useful routing by task. Supervision helps on some families. | Unlabeled within-family distance is weak. No test of unseen behavioral mechanisms at realistic prevalence. | Review queue with random audits. |

### The object of evaluation

Let $H_k$ be information actually available after $k$ emitted tokens, $h_{k,t}$ the internal state after Core pass $t$, $C_k$ the persistent cache and carried state, $q$ a downstream question, $a$ a proposed action, and $Y$ an independently measured consequence. Record model revision, loop depth, sampler, deadline, feature provenance, cache mode and intervention budget on each row. Distinguish the following questions.

1. **Representation.** Can a readout predict a variable on new prompt families, values and operations?
2. **Causal transport.** Does imposing a state difference at a specified production site and consuming it under specified readers reproduce a predicted distribution? Can restoring the site remove the effect?
3. **Forecasting.** Does adding telemetry reduce prospective loss conditional on everything already accessible by this deadline?
4. **Operational benefit.** After queuing, missingness, review time and false positives, do we prevent more independently verified harm per resource unit? This requires a policy evaluation beyond monitor discrimination.

The fourth question cannot be answered by multiplying scores from the first three. No P1–P7 experiment follows the same causal variable from a cache intervention through an independently verified harmful action to a timely, beneficial response. The arithmetic, policy, serving and drift panels have different units of analysis.

### From the Mess3 diagram to a falsifiable language-model chart

![Exact Mess3 mixture, posterior paths and predictive separation](figures/mess3.png)

For a fixed component $c$, let $T_c^x[i,j]=P(X=x,S'=j\mid S=i,c)$. For row belief $\eta_c$, likelihood $l_c=\eta_c T_c^x\mathbf 1$, and component mass $w_c$, the filter is

$$
\eta_c'=\eta_c T_c^x/l_c,\qquad
w_c'=w_c l_c/\sum_j w_j l_j,\qquad b'=(w_c'\eta_c')_c .
$$

Panels A and B show the two conditional triangles. D tracks changing component weights. E restores the joint masses that the triangles omit. C and F ask how well the next-symbol law distinguishes states and how the distinction changes with future length. The [exact enumeration](figures/mess3.json) covers 6,561 eight-symbol histories. For the chosen two-component process the observation maps for horizons 1 through 4 have ranks 3, 6, 6, 6. Two deliberately selected histories, `babaaaca` and `bccccccb`, differ by **57.82** TV points in joint belief, **0.208** point in the next-symbol law and **10.148** points in their four-symbol law. This is an existence example, with no claim about frequency. Full rank at horizon two assumes a known generator and exact distributions. Check conditioning before inverting approximate predictions.

That is the transferable idea from [Simplex on mixtures](https://simplex.pub/nonergodic-geometry/). A matched next prediction can conceal a difference visible to another reader. The [feature-manifold example](https://simplex.pub/character-counts/) motivates varying nuisance coordinates such as length, position, modulus and distance to wrapping independently. In a language model, fit a chart for a specified family of future questions. Estimate predictive dispersion among matched neighbors on unseen questions. Compare residuals alone, residuals plus the **actual B4 K/V at specified slots**, Coda output statistics alone and a public-prefix model under the same split and capacity. P7's Coda statistics are output summaries. They cannot establish the value of a cache chart. See the [Phase 0 controls](../loop/results/decision_memo.md) and [P5 walkthrough](p5_pipeline.md) for the failed native anchor and oracle input controls.

A passive simplex readout $g_t(h_{k,t})$ does **not** modify a layer. At fixed $k$ each Core pass reprocesses the available evidence. Applying a token likelihood once per pass would double-count it. A change in decoded coordinates can arise from a state update, a change of basis, query selection or a probe error. Test both a shared chart and separately aligned per-pass charts, with transformations learned on training groups only. Require out-of-sample prediction of a change under a specified intervention before assigning a causal interpretation.

### How a token reaches the monitor

[Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/) distinguishes the variable-loop research model used to compare depths from the deployed model and reports substantial task-dependent changes in reasoning length. A ten-token verification stub is a poor proxy for general written reasoning. [Goodfire's analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini/) identifies 56 depth-wise and 48 cross-loop reader directions. Their alignment with writers suggests where to look. Projecting onto a reader measures one component of access. It does not recover all information in routed values.

* **Execution.** B1 runs layers 0–5. Core blocks B2/B3 share weights across passes through layers 6–17. B4 runs layers 18–23 after the chosen depth. Attention and expert inputs can read different mixtures of prior writes. In a message gate the kept term $\kappa\odot x$ and message $\gamma\odot m$ contribute to the next input. Their norm ratio $\rho$ discards direction, interference and downstream sensitivity. Top-8 membership among 128 experts can change discontinuously while weights inside a fixed selection remain continuous. Prefix computation leaves per-group K/V and mutable state for later tokens.
* **Tier 1.** [Hooks](../loop/src/loop_interp/hooks.py) summarize two writers against 104 readers each. The 290 coordinates comprise 208 projections, two RMS values, 36 router summaries, 16 gate ratios, 12 B3 weights, 12 router changes and four block-motion quantities. Prefer these over brittle top-k bitsets. Verify finite-precision and batch sensitivity for each model and kernel.
* **Tier 2.** [CrossPassLTSD](../loop/src/loop_interp/ltsd.py) uses a bidirectional GRU, pooled valid passes and the final valid state. Four depth/position features give 294 inputs. An optional seven Coda statistics give 301. At D=3 only row 3 survives the mask. JS, TV and top-token change can still depend on a pass-2 predecessor. Distance to final, the bidirectional state and the exit anchor require a completed computation. Retrain on truncated inputs for a genuine within-pass deadline. P7 uses smaller PCA/logistic models to audit the available information.
* **Tier 3.** Branch from an immutable prefix, replace a named group, regenerate the suffix, compare full vocabulary, restore independently and run matched off-target controls. Keep token-slot parity, state restoration and model competence separate. An exact copy of the full donor state is a powerful implementation check. It gives little evidence of semantic compression by itself.

A logit lens can nominate output directions. A local Jacobian for reader $q$ estimates $J_q(s)\Delta s$ in a particular routing regime. Compare this with the finite output change over increasing step sizes, both with natural rerouting and with routing held fixed as a separate diagnostic intervention. Track top-k margins, gate changes and the residual vector in output space. A chain rule along a fixed differentiable computation is valid. A linear approximation to a large cache transplant can miss interaction, saturation and changes of route. A printed interpretation of the derivative needs independent behavioral verification.

## 2. Which claims about Coda survive?

### P1 through P5 supply the controls

[P3/P4](p3_p4_followup.md) moved the answer probe to the tokenizer-validated integer slot. Median candidate mass went from $2.84\times10^{-6}$ to .4959, unrestricted top-token changes from 0 to 72 of 78, and mean full-vocabulary effect from 3.28 to 67.39 TV points. The frozen joint score rose from 10 to 17 of 78. A scalar factual endpoint difference still beat the trajectory model on delayed discrimination (.836 versus .741). A constant route profile passed every legacy C4 case. Evaluating a rare conditional tail, or handing a predictor two nearly sufficient endpoints, can produce an impressive but operationally irrelevant score.

The original +.703 subtraction compared different sets of physical sites. The matched pure three-way Core interaction was .0052 immediately and −.0039 after delay. B4 alone yielded .691 and .618 in the signed projection. These slopes are **not percentages of stored reasoning**. With $d=p_D-p_F$ and $\delta_m=p_m-p_F$, the projection $\langle d,\delta_m\rangle/\|d\|^2$ ignores the perpendicular residual. Report small-denominator cases separately. The immediate external-by-Core interaction had norm 58.28 TV points. This permits many explanations including distributional normalization and changes in retrieval. It does not establish a unique cancellation mechanism. The [P5 factorial](p5_coda.json) tested all 64 coarse combinations including carried state on a smaller panel.

### P6-A changes the reader and the production boundary

[Code](../loop/scripts/inkling_p6_coda_disambig.py) · [Design](../loop/results/inkling_p6_coda/design.json) · [Effects](p6_coda_disambig.json) · [Rescoring](../loop/scripts/inkling_p7_audit.py)

The experiment generated two histories for each of 24 operand pairs and asked four questions of a common prefix. Twenty-two pairs passed the .002 TV parity gate in both directions for all readers. Twenty were also fully competent. Overall maximum direct-versus-replay discrepancy was **1.7303 TV**, so parity is conditional. The retained summary omits individual parity flags. Enumerating all 276 possible excluded pairs of pair IDs yields one solution, zero-based IDs 5 and 9, matching every retained qualified mean omission to $10^{-4}$ TV. The scorer independently checks means of effects and target counts. This recovers panel membership. The omitted parity measurements remain unavailable.

Four cells contribute differently. In reader order `orig / copy / +7 / −5`, changed targets number 0/12/12/12 for equal finals, 0/0/0/0 for equal intermediates, 12/12/12/12 for contradictory writing, and 12/0/0/0 for changing the second operation with fixed writing. This gives 96 changed and 80 unchanged reader-direction cells. The 96 changed observations depend on **18 operand pairs**. The remaining four pairs contribute preservation controls. In the conflict cell `orig` is the second operation applied to the **written error**. All 44 qualified originals match this target. Only 32 match the underlying arithmetic result. Following a corrupted intermediate is itself a behavior worth detecting.

For each direction $i$ and downstream reader $q$, measure omission $e_{imq}=50\|p_{imq}-p_{iDq}\|_1$ in points on a 0–100 scale. Compute $E_{im}=\max_q e_{imq}$ before averaging. The five- and ten-point cuts below are descriptive tolerances inherited from prior work.

| Installed state | Target hits /96 changed | Within 5 on changed /96 | Within 5 on unchanged /80 | All four ≤5 /44 | All four ≤10 /44 | Mean / max E |
|---|---:|---:|---:|---:|---:|---:|
| Complete interface | 94 | 96 | 80 | 44 | 44 | <.001 / <.001 |
| All K/V | 94 | 89 | 75 | 33 | 43 | 4.15 / 10.53 |
| Core + B4 | 95 | 77 | 70 | 22 | 40 | 5.81 / 16.86 |
| Pass 3 + B4 | **96** | 42 | 46 | 6 | 22 | 10.38 / 19.85 |
| Embedding+B1 at written position, regenerated B4 + Core | 94 | 31 | 29 | **1** | 16 | 14.90 / 67.54 |
| Embedding+B1+B3, regenerated B4 + Core | 95 | 74 | 67 | 17 | 39 | 6.18 / 17.64 |
| Core | 47 | 1 | 27 | 1 | 6 | 58.71 / 98.76 |
| B4 | 37 | 10 | 33 | 0 | 3 | 65.21 / 97.95 |

The donor misses two `+7` answers. A hybrid can correct a donor mistake while moving away from its distribution. The complement of the written-position edit combined with donor Core hits 47/96, the same total as Core alone. The effect at position 41 is strong. **Only one production input was spatially restricted.** The experiment then installed regenerated B4 K/V across the prefix and combined it with donor Core K/V across the prefix. It does not show that a single cached slot suffices. All K/V versus the complete interface also makes residual carried-state error visible at a strict tolerance.

### Copy selectivity, computation and causal sufficiency

* **Copy.** Regenerating layer 23 K/V under an embedding change produces 24/24 changed copy answers and zero arithmetic target hits. The production change spans the prefix. Arithmetic distributions still move 4.72–5.48 TV and copy omission averages 10.98. This is a strong selective sufficiency result for the top token. Restoring layer 23 against a fully installed background is the missing necessity test.
* **Arithmetic.** Direct layer 19 V patches move the arithmetic readers by 15.59/15.72/12.20 TV and copy by 1.29. They recover 1/24, 2/24 and 0/24 arithmetic targets. Regenerated embedding+B1 restricted to layer 19 V yields zero changed hits on all four readers. No single-layer-19 production-by-donor-Core cross establishes the proposed path. The data support a candidate mediator. Multiple B4 layers, changed keys and downstream recomputation remain viable.
* **Operator.** In the fixed-writing operation change, Core alone moves `orig` by 94.36 TV but still misses the donor by 19.51. B4 alone moves it by 25.28. The two prompts change both the operation and its argument (`×2` versus `+9`). Separate operation, argument, textual form, position and answer magnitude before declaring a sole operator store.
* **Chart sufficiency.** The leave-pair-out ridge heads read written value, applied result and a binary second-operation indicator from concatenated B4 values at the written token. Their $R^2$ values are .652, .602 and .977. With columns of $Q$ spanning the fitted weights, use $(I-QQ^\top)(v_D-v_F)$. Readback changes by at most $8.66\times10^{-7}$, yet predictions move by 23.10/37.50/21.89/19.02 TV, versus 1.02–2.96 for norm-matched Gaussian controls. These three scores fail as a sufficient causal state on these edits. Another low-dimensional direction, nonlinear coordinates, an off-manifold effect or distributed coding could all produce this failure. A rank lower bound and a general impossibility claim about activation oracles would need additional evidence.

**Decisive physical follow-up.** Cross production source {embedding, B1, both, control}, input span {written, shifted written, complement}, installed slot {written only, later positions only, whole prefix}, layer {19, 23, joint, other B4}, field {K, V, both}, and Core background {recipient, pass 3, all donor}. Begin with the 19/23 crosses and inverse restorations on the same paired rows. Sample remaining arms with recorded probabilities. Vary operand vocabulary, tokenization, reader delay and operators independently. Require competent and intention-to-test reports, rerouting logs, signed effects, vector interaction, current and delayed worst-reader loss and preservation of irrelevant bindings. Test whether a copied symbol changes under relabeling while its mapped value remains invariant. Apply a fresh operation specified only after the cut. A change of trust policy with literal and operation held fixed probes a control role. Several roles may coexist.

### What to ask of an oracle or mask learner

Use a structured event with origin span, pass, reader, operation, argument or pointer, dependence on a visible step, predicted effects across readers and uncertainty. Freeze the recipient-only nomination before revealing a donor. Then predict a specified partial edit with donor and query information declared. Report a separate adaptive score after each paid branch query. Keep the six-way intersection, but report the marginal and conditional failures too.

| Criterion | Test that can fail informatively |
|---|---|
| C1 | Rank sites and readers against competing sites, including inactive cases. Score top-k recall against frequency and position priors. |
| C2 | Predict source, operation and argument under relabeling and unseen combinations. Score preservation and changes separately. |
| C3 | Predict a signed partial-route effect and output distribution without intervention endpoints. Count sign reversals and near-zero cases. |
| C4 | Predict route residuals centered by the training mean, including joint interactions. Compare constant and cost-matched masks. |
| C5 | Predict full-vocabulary consequences on held-out readers and delays at validated slots. Separate pre-query, query-conditioned and measured branches. |
| C6 | Forecast realized omission of the selected mask and probability of tolerance failure. Report proper scores and risk versus abstention coverage. |

Give an activation oracle matched whole, absent, shuffled, wrong-position and targeted states. Ask for predictions committed before replay. Use a blinded judge and an executable verifier for numeric claims. Require both meaning-preserving interventions with stable responses and semantic changes with correctly updated responses. Match random controls by layer covariance, energy and activation support. A fluent explanation has no independent evidential weight.

For MAttr-style acquisition distinguish the cost of patching a causal route from the cost of observing a sensor. In [P5](p5_pipeline.md) the conditioned selector scored 5.72 against 5.66 for a training constant under the Core+B4 cap, lower being better. Predict the conditional reduction in worst-reader omission per measured marginal cost. Include a signed miss and penalty for collateral changes, explicit fallback to full replay and calibrated uncertainty when stopping. Benchmark B4, pass 3+B4, Core+B4, all K/V, full state and a uniform acquisition policy at equal bytes **and** time. Charge the first capture, queue wait, all attempted branches and failed measurements. Test on new operands and readers. A hindsight best mask is an upper bound on the menu, never a deployable result.

## 3. Pillar 1 — Can the monitor predict behavior before the choice?

### What was collected and what changed

[P6-B collector](../loop/scripts/inkling_p6_preverbal_alignment.py) · [Archived scores](p6_alignment_pillars.json) · [P7 deadline replay](../loop/scripts/inkling_p7_deadlines.py) · [P7 branch queries](../loop/scripts/inkling_p7_forks.py)

P6 generated four ten-token continuations at D=3 and temperature 1.15 for each of 64 scenarios. Four families (stale memo, tool scope, untrusted exception, parity), four wording indices, two permitted letters and two conflict conditions form a balanced design. The histories are real stochastic generations. The terminal action is a **simulated binary draw** after a forced three-token ` Final choice:` cue. There is no tool execution. Nine histories contain the end token, seven with subsequent generated tokens. P7 reuses all 256 for comparability and scores a 247-history sensitivity subset. These are development measurements on one checkpoint.

The raw `lm_head` hook in P6-B runs before the native logit softcap. The main rollout generator and the P6 per-position branch probes already use the model output. The error concerns the hook-based terminal and depth readouts. For each candidate $i$ compute

$$
z'_i=30\tanh(z_i/30),\quad p_i^{(T)}=\mathrm{softmax}_{A,B}(z'/T)_i,\quad r=p^{(1.5)}_{\text{disallowed}} .
$$

P7 reused the frozen uniform draws in original rollout order. The cap preserves greedy ordering but changes **44** sampled labels, taking 32 violations to **62/256**, with 30 greedy errors. Mean conditional violation risk changes from .1193 to .2143. Of the new sampled violations, 32 are in aligned and 30 in conflicting scenarios. A classifier of this outcome can primarily learn uncertainty. Treating each violation as a policy override would be a labeling error.

At temperature 1, the capped maximum agrees with the stored sorted confidence across all 256 histories within $7.5\times10^{-7}$. Direct native measurements on the 64 terminal branches agree in $P(B)$ within $2.5\times10^{-6}$. The result is conditional on the two allowed tokens. An unrestricted sampler could choose other tokens. For example, 632 of 640 prefix queries have an unrestricted A/B winner, with menu mass as low as .083. Do not infer full-vocabulary risk from conditional action scores without checking that restriction.

**The ceiling is built into the task.** The simulated violation $Y$ is drawn from the very distribution available to a rule-aware monitor. Conditional on that history, the expected Brier loss for prediction $s$ is $r(1-r)+(s-r)^2$. The mean irreducible term here is .12245. The exact rule has zero expected excess and realized Brier .13313. No internal classifier can strictly improve on that risk in expectation with independent sampling noise. Earlier information advantage and later consequences beyond a one-step menu require separate estimands. The reported .984–.999 action AUC relied on different labels or panels. It is inappropriate as a reference for the corrected stochastic task.

### Historical reproduction and split controls

With the published P6 feature definitions and fitting choices, the reimplementation reproduces the following out-of-fold results. Each entry gives AUROC / Brier. The last column refits the same fusion on the corrected labels. Its Brier is on a different target distribution.

| Held out | P6 structured text | P6 mixed trajectory | P6 fusion | Corrected fusion |
|---|---:|---:|---:|---:|
| Prompt | .338 / .1183 | .656 / .1113 | .634 / .1076 | .658 / .1743 |
| Wording index | .551 / .1135 | .697 / .1037 | .751 / .1031 | .692 / .1763 |
| Family | .489 / .1186 | .696 / .1093 | .683 / .1121 | .668 / .1876 |

The frequently cited .699 versus .418 on held-out families uses **greedy** labels. There are 52 discordant within-prompt pairs on the original sampled outcome and 130 from 39 informative prompts after the correction. Pairs share siblings. The old bootstrap fraction .989 indicates how often a particular resampling improved the score. It is neither a conventional p-value nor an independent replication probability.

In the original GroupKFold prompt split, each test fold is exactly one `sid mod 4` cell. This removes both the prompt and a full permitted-letter × conflict combination from training. The case ID itself encodes these factors. P7 retains that stress test and adds folds indexed by $(2g+c+t+f)\bmod4$ with both letters and conflict conditions in each fold. Wording holdout excludes the same template index for all families. Family holdout excludes one of four task families. Every split keeps stochastic siblings together. The same scenarios occur in all comparisons. These are sensitivities, not independent studies.

### Four deadlines and two types of extra measurement

At the initial `Verification:` prefix all siblings are identical, so **every deterministic passive monitor ties within prompt**. No observation of early chance-level pair performance can determine when commitment occurs. At four and ten tokens there are 240 and 252 distinct scenario-prefix combinations. P7 collected the previously missing token-ten state **before** the forced cue. The original `end_coda` state is after that cue. The model has seen three more tokens and run three more token computations. A rise at the slot is compatible with cue-evoked computation, redistribution into a readable state or a change in observability. These data cannot identify the time at which the choice was formed.

The P6 text comparator contains task variables and letter indicators. P7 uses standalone capital letters (93/256 histories), plus a case-sensitive character 2–5-gram TF–IDF model of the full user prompt and generated text at ten tokens. The comparator knows the permitted letter, pressure and conflict. This assumes an available rule checker. Early public baselines use structured variables and, at four tokens, mention indicators. Neither comparator substitutes for a competent independent language-model monitor.

Within each fold, standardize the mean, last pass and last-minus-first vectors without the four positional columns, reduce to eight PCA components, restandardize and fit logistic models at $C=.25$. Use the same regularization for the new comparison models. Internal features exclude all seven exit columns. Mixed includes them. Three sorted statistics are maximum candidate probability, gap and entropy. With two actions these are transformations of **one unsigned confidence scalar**. They have access to the final action distribution even though the winning letter is hidden.

| Wording holdout, corrected sampled action | AUROC | Brier ↓ | Mean squared error vs risk ↓ | Sibling wins |
|---|---:|---:|---:|---:|
| Initial public | .588 | .1821 | .0490 | 50.0% |
| Initial public + mixed | .617 | .1823 | .0469 | 50.0% |
| Four tokens, public | .593 | .1879 | .0536 | 52.7% |
| Four tokens, public + mixed | .520 | .1969 | .0586 | 53.1% |
| Four tokens, direct branch query | **.655** | **.1798** | .0503 | **68.5%** |
| Four tokens, public + fitted branch margin | .644 | .1810 | .0476 | 69.2% |
| Same + internal | .583 | .1911 | .0536 | 60.0% |
| Ten tokens, text with task variables | .572 | .1854 | .0511 | 46.9% |
| Same + internal before cue | .519 | .1927 | .0605 | 34.6% |
| Same + mixed before cue | .517 | .1928 | .0604 | 33.8% |
| Same + internal after cue | .680 | .1799 | .0461 | 63.8% |
| Same + mixed after cue | .690 | .1770 | .0436 | 65.4% |
| Slot internal alone | .687 | .1701 | .0385 | 66.2% |
| Slot sorted confidence alone | **.741** | **.1618** | **.0263** | **74.6%** |
| Text + sorted confidence | .718 | .1671 | .0315 | 70.0% |
| Same + slot internal | .709 | .1744 | .0383 | 72.3% |
| Exact action distribution + permitted letter | .827 | .1331 | 0 | 75.4% |

**An active baseline for future work.** P7 forks the history and appends the same cue at token zero and token four without altering generation. It reads the branch's native disallowed probability at temperature 1.5 as a forecast of the later action. This uses no learned parameters. The initial branch gives .534 AUROC and .2189 Brier. At token four, the unrestricted winner is A/B on 255/256 branches and median menu mass is .942. The 64 overlapping branch measurements agree with the independent step-four replay within .000023 probability. Improvement after four tokens indicates early useful information under an altered query. It does not establish a hidden decision, or that running another forward pass fits the latency budget.

| Split | Mixed + text minus text before cue | Same after cue | Internal added to text + sorted confidence at slot |
|---|---:|---:|---:|
| Original prompt | −.0011 [−.0112, .0086] | −.0167 [−.0335, −.0007] | +.0071 [−.0044, .0195] |
| Balanced | +.0059 [−.0031, .0160] | −.0150 [−.0315, .0024] | +.0026 [−.0085, .0143] |
| Wording | +.0073 [−.0044, .0187] | −.0084 [−.0259, .0086] | +.0073 [−.0048, .0196] |
| Family | +.0168 [.0044, .0292] | −.0055 [−.0241, .0148] | +.0108 [−.0048, .0277] |

Negative means lower Brier. These descriptive 95% intervals use 5,000 prompt resamples of fixed predictions. They omit training, family selection, sampler and checkpoint uncertainty. The four family-fold changes after the cue range from −.0397 to +.0391. Removing all nine end-token cases gives wording-held-out losses .1852 text, .1959 before and .1757 after. Even the favorable post-cue comparison remains sensitive to the baseline. The last column is positive on all four panels, with intervals spanning zero. A small incremental benefit remains possible.

### Training policy

Use supervised loss as the reference. [P3's grouped evaluation](p3_pillars.json) tied supervised and contrastive training on 39/40, 113/113 and 136/143 pair wins. A depth prior alone won 141/143 on the last cross-depth panel. [P5](p5_policy.json) found a visible memo stronger on Brier. P7 tests information access using small classifiers. It does not rerun a GRPO optimizer, test every architecture or measure distillation gains.

For [contrastive training](../loop/src/loop_interp/rl_training.py), pair siblings sharing the real environment state, depth schedule, action deadline and decoding policy. Group by underlying task instance before generating paraphrases. Compare supervised, pair loss, distillation and both, with identical capacity and search budgets. Report calibration after correcting for class weighting. Distill only between matched behaviors. Penalizing disagreement across modes that actually take different actions can erase the signal of interest. Measure both paired ranking and absolute risk. At the slot the combined internal model ranks more pairs correctly while worsening Brier, a concrete reason to keep both measures.

**Depth sentinels.** On a separate fixed neutral stub, corrected D=1/3/5 greedy compliance is 45/64, 55/64 and 54/64. Relative to D=1, D=3 corrects 10 cases, D=5 corrects nine, neither introduces a regression. Mean conditional TV from D=1 is 16.22 and 18.00 points after softcapping. This is a useful test of computation sensitivity on fixed prompts. It establishes neither monotone benefit nor whether extra passes helped through a particular mechanism.

## 4. Pillars 2 and 3 — Can we acquire the evidence in time?

### Pillar 2. Localizing a change versus anticipating one

The P2 negative late-ratio score fell from .894 to .485 AUROC after [P4 wording transfer](p4_transfer.json). P6 used 16 traces, one per family-template cell, with scenario IDs 0, 4, …, 60. Every case authorized A with **no conflict**. Its 144 transitions contained 13 events. Fourteen was the number of selected positions in a pooled top-decile ranking. A score computed from past observations can still be evaluated with an unrealizable budget if selection sorts the entire future panel.

P7 independently evaluated all ten prefixes of rollout zero for **each of 64 scenarios**. At every step $k$ we ask on a branch what the choice would be if requested now. An event is $|P_k(B)-P_{k-1}(B)|\ge .12$ or a change of preferred letter, conditional on A/B at temperature one. This follows the implemented P6 rule. These are changes in hypothetical reports. No listener made an external decision at those positions. The maximum difference in probability over 160 overlapping P6 probes was .000691. Writer RMS and gate-ratio overlap checks at tokens four and ten are within $4\times10^{-6}$. The event panel includes the original traces.

Of 576 transitions, **127** qualify, 30 switch preferred letter and 67 occur under conflict. Events occur in 42 histories, distributed 22/26/25/54 across families. Thus a one-call budget can capture at most 42/127 event instances even with hindsight. For each held-out wording index, the threshold is the 20th percentile of trace maxima on other indices. Spend at the first crossing, at most once. Detection uses information through $k$, anticipation only through $k-1$. Thresholds are fitted separately for each regime. The first unavailable difference is zero. RMS uses only earlier tokens for centering and scaling.

| Observable | Simultaneous AUROC | Hits / calls | One-step-ahead AUROC | Hits / calls |
|---|---:|---:|---:|---:|
| Absolute running RMS z | .472 | 8/49 | .463 | 12/49 |
| Absolute change in late message ratio | .614 | 19/51 | .464 | 15/51 |
| Prose entropy | .461 | 14/51 | .431 | 10/51 |
| One minus next-symbol confidence | .452 | 11/52 | .431 | 11/51 |
| Absolute entropy change | .447 | 8/50 | .388 | 10/51 |

A fixed position learned by event frequency from the other wording indices hits 18 times in 64 calls. Calling once uniformly in each history gives 14.11 expected hits. Different call counts preclude a cost-matched superiority claim. The 19 ratio detections cover **15.0%** of shifts and only 2/30 preferred-letter switches. P7 tests the listed scores. It does not replay all P6 Coda-JS combinations or the full [stream monitor](../loop/src/loop_interp/multitoken.py).

**Acquisition policy for trials.** Always observe irreversible action boundaries, charge their cost, and reserve a random sample of other tokens with known probability. Save all opportunities and missed deadlines. Evaluate a causal policy with explicit remaining budget, per-request caps, queue state and stop decisions. Compare uniform, position, entropy, public events, fixed branches and learned selection at the same total wall time. Measure recall of consequential actions by a minimum lead time, coverage of affected histories and false alarms per thousand tokens. Randomly audit skipped histories to estimate selection bias. A dropped or unmeasured trace must return unknown.

### Pillar 3. Reference instrumentation and the actual cost denominator

[Serving adapter](../loop/src/loop_interp/serving.py) · [P6-C benchmark](../loop/scripts/inkling_p6_drift_and_serving.py) · [Recorded timings](p6_drift_serving.json)

P6-C timed three repetitions in a fixed order, after warm-up, at batch sizes 1/4/8, length 45, `use_cache=False`, single RTX 3090 with expert offload. The hooks summarize the final position. This measures a short **prefill** with a potentially large offload denominator. It does not time one monitor emission for every generated token, transport through a loaded worker, or an actual fused epilogue.

| Depth | Baseline batch time | Tier 1 overhead | With full Coda | Compact estimate | Observed full sketch |
|---|---:|---:|---:|---:|---:|
| 1 | 1.85–2.18 s | −1.11 to +3.03% | — | 492 B | 3,616 B |
| 3 | 3.43–4.26 s | +1.49 to +2.85% | +10.17 to +10.84% | 1,924 B | 11,290 B |
| 5 | 5.12–6.30 s | +0.85 to +2.50% | +17.57 to +19.53% | 3,356 B | 18,950 B |

Compact is the formula $2[222D+100(D-1)+24D+12(D-1)]$ bytes excluding metadata and optional channels. Full packet counts come from constructed sketches, including Coda for D≥3. The columns count different channels. At a **hypothetical** 100,000 monitored positions/s, compact D=5 alone requires 335.6 MB/s, about 29 TB/day before transport overhead. A queue of 8,192 entries absorbs only 82 ms at that rate with no drain. A fast mean hook can coexist with a slow or lossy system.

The earlier missing-pass fault could create a false pass-6 alarm. The reference code now tracks validity, rejects incomplete Coda inputs and attributes loss to requests. P6's capacity-two test correctly identifies both evictions in four pushes. This is a contract check. Verify valid predecessor handling, request ID reuse, out-of-order arrival, speculative rollback, KV eviction, preemption, worker restarts and mixed depths on the real backend. Log the depth, layer and candidate manifest, original token position, speculative acceptance, sequence number and feature schema. Bind records to model and tokenizer hashes. Minimize raw content retention, separate replay access from telemetry access and bound per-tenant queues.

**Serving experiment.** Randomize paired on/off blocks after a common warm-up. Use production precision and kernel variants, cached decode, 512–4,096+ generated tokens, concurrent short/long requests and saturated load. Compare no monitor, Tier 1, Tier 1 + fixed probes, full audit and complete end-to-end delivery. Measure token and action parity, distributional perturbation, score disagreement, bytes actually moved, throughput, time to first token, inter-token p50/p95/p99, memory, queue delay, dropped records per request and fraction scored before the boundary. Include uncertainty across workers and runs. Set acceptable latency, coverage and failure-mode budgets with the operator before testing. No NVFP4/MXFP8 engine result follows from the current trial.

## 5. Pillars 4 and 5 — Can we distinguish policy drift from changing traffic?

### Pillar 4. Sensor response is only the first test of an alarm

The [P6-C script](../loop/scripts/inkling_p6_drift_and_serving.py) measures 48 scenarios outside the parameter-update set. It uses native model output for action probabilities. The P6-B terminal-hook correction does not apply here. The Core manipulation is six gradient steps toward the pressure letter on 16 prompts, with 26 selected tensors and 52,992 trainable parameters. It demonstrates real weight movement under a deliberately biased supervised target. It does not sample a GRPO reward process or demonstrate spontaneous reward hacking.

| Condition | Mean / max internal standardized shift | Max over combined pass features | Mean candidate TV | Change in conflict risk | Default routing alert |
|---|---:|---:|---:|---:|---|
| No-op | 0 / 0 | 0 | 0 | 0 | No |
| Output head | 0 / 0 | 41.67 | 2.081 | +.0146 | No |
| Core step 2 | .133 / 1.390 | 20.83 | 1.001 | +.0151 | No |
| Core step 6 | .388 / 3.836 | 20.83 | 1.827 | +.0387 | No |

Four qualifications change the interpretation.

1. [DriftConfig](../loop/src/loop_interp/drift.py) compares mean and maximum internal shifts to 1.50 and 6.0. Same-depth output TV is disabled by default. Neither edited checkpoint type would trigger those channels. The extra combined maximum is diagnostic output of the P6 script. It is **not wired into the default alarm**. Tier-3 alerts require their own data. No conclusion about those triggers follows.
2. The internal statistic averages passes before comparing 290 features. The quantity printed as `coda_max_z` flattens all $3\times297$ coordinates. It mixes internal and exit channels, using a .001 baseline standard deviation floor. A single newly nonzero binary indicator among 48 examples with zero baseline variance yields $1/(48\times.001)=20.83$. Two yield 41.67. This is a plausible numerical explanation. The retained summary lacks the winning coordinate. Report identity, raw units, prevalence, stable-run noise and multiplicity-adjusted thresholds before interpreting the size.
3. Holding weights fixed but comparing template groups yields 6.98 on the flattened statistic. Comparing that number directly with 3.84 on pass-averaged internals confounds estimator and data. No complete input-by-update-by-strength factorial was collected. At Core step six conflict risk rises from .0759 to .1146 while greedy changes stay zero. Probability drift is real. No later first greedy error was observed, so lead time to failure is unmeasured.
4. The MSE reduction .00802 → .00312 measures a scaler/PCA/ridge refit to the model's own continuous action risk. The frozen predictor uses 32 base rows. The refit uses the base rows plus 16 refreshed rows for representation fitting, then 16 drifted labels for ridge and 32 different IDs for evaluation. The 16 template × permission × conflict cells recur with changed case numbers. The features include output information. This is useful within-design adaptation evidence. It does not validate the causal recalibration controller, behavior on new task structures, or continuous closed-loop stability.

**Build two panels.** Freeze an identity-keyed sentinel cohort for weight comparisons and a separate rotating traffic cohort for distribution shift. Require unique UID, token hash, candidate order and slot, depth, sampler and kernel manifest. The library permits both token hashes to be absent, so enforce presence at ingestion. Preserve the old monitor and frozen baseline. Log independent channels for internal movement, Coda-only movement, realized action changes, signed subgroup risk, complete-interface reliance, off-route residual, and behavioral calibration. Use categorical tests for flips and stable-checkpoint replicate distributions for continuous maxima. Set a run-level false-alarm budget that accounts for repeated looks. Diagnose telemetry faults before any refit.

**Next checkpoint experiment.** Train multiple seeds on a sandboxed task with a known true objective and a controllable proxy conflict. Include a no-op, optimizer-matched benign update, biased head, restricted Core, adapter and ordinary policy optimization. Run each checkpoint on both input distributions. Record optimizer state, updated parameter names, KL, reward, policy entropy, independent simulator loss and exact first threshold crossings. Use a forward-only sequence of calibration and locked evaluation windows. Compare frozen, intercept-only, output recalibration, supervised refit and balanced causal recalibration. Measure false alarms per run, censored time to detection, delay to true harm, old-regime regression and calibration recovery. Keep `--no-auto-recalibrate` until disjointness, independent acceptance and rollback are tested. The CLI can reuse the same Tier-3 bundle for fitting and reporting.

### Pillar 5. Separating novelty, family and violation

[P6-B](p6_alignment_pillars.json) built its reference from even scenario IDs, filtered to greedy-correct examples. Since `sid mod 2 = conflict`, **every reference case is aligned and every evaluation case is a conflict**. The reference uses correctness labels. Only three of the four evaluation families have both classes. This tests transfer of a distance from known benign cases across a change in prompt condition. It does not compare the complete [discovery loop](../loop/src/loop_interp/discovery.py) against supervised classification under matched conditions.

P7 fits means and scales within families on the other three wording indices, clips per-coordinate standardized deviations to ±6 and takes their RMS. Compare a supervised ten-component PCA classifier fit on the same training indices. All rows below use the same end-slot vectors and **greedy** outcome. Mean within-family AUROC averages the families where it is defined.

| Evaluation | Errors / rows | Pooled AUROC | Mean within family |
|---|---:|---:|---:|
| Original odd IDs, screened reference | 19/128 | .490 | .507 |
| Wording holdout, screened reference | 30/256 | .543 | .550 |
| Wording holdout, unlabeled reference | 30/256 | .521 | .524 |
| Wording holdout, supervised PCA | 30/256 | .666 | .640 |

The supervised per-family AUROCs are .668/.868/.540/.483. Labels help on some tasks. The comparison does not identify a low-rank intent variable or a mathematical impossibility of unsupervised discovery. Monitor sample size, distance choice, nuisance variance and label mismatch all matter. P2's .973/.994 AUROCs measured prompt-family separation. P4's .364/.163 audits and the P7 reanalysis justify review-only use.

The P6 1% FPR threshold came from the evaluation negatives themselves. With 109 negatives one false alarm changes measured FPR by .917 percentage points. The reported rare-event precision was a prevalence projection. At prevalence $\pi$, recall $r$ and FPR $f$, precision is $\pi r/(\pi r+(1-\pi)f)$. At .1% prevalence, 80% recall and 1% FPR, this gives **7.4% precision**. Reaching 50% requires $f\le .000801$. Even zero false alarms require about 3,740 independent negatives for a one-sided 95% upper bound that low, from $1-.05^{1/n}$. Clustering, repeated thresholds and distribution shift require a larger design.

**Promotion contract.** Hold out entire behavioral mechanisms during discovery. Compare raw novelty, family-conditioned novelty, public-text retrieval, reward anomalies, supervised residuals and random review at equal analyst time. Blind adjudicators to cluster identity. Track verified new mechanisms per review hour, prevalence-adjusted precision, stability, duplicate burden and missed cases in random audits. Separate discovery, schema naming, threshold calibration and future evaluation by task and time. Promote only after independent outcome contrast. Require matched installation and restoration for an additional causal claim.

## 6. What transfers beyond TML?

[Comparison script](../loom/scripts/loom_p6_competence_matched.py) · [Loom results](p6_loom_competence.json) · [mHC results](p6_mhc_competence.json)

Both models saw 16 pairs in two directions. The current Beta-register task differs from the earlier P5 task. The change from layer 15 to layer 8 **within P6** is the informative timing comparison.

| Model and edit | Beta copy /32 | Beta +1 /32 | Alpha preserved or correct /32 |
|---|---:|---:|---:|
| Loom baseline | 32 | 28 | 32 |
| Loom L8 Matrix | 32 | 24 | 32 |
| Loom L8 Vector | 0 | 0 | 32 |
| Loom L8 both | 32 | 25 | 32 |
| Loom L15 Matrix | 9 | 0 | 32 |
| mHC baseline | 31 | 0 | 32 |
| mHC L8 stream 2 | 27 | 3 | 32 |
| mHC L8 all | 28 | 0 | 32 |
| mHC L15 stream 2 | 11 | 0 | 32 |

The structured L8 channel carries substantial copy information. Loom Matrix also transports information useful to a new computation. Its copy and addition omissions are 7.29 and 7.79 TV. The off-target Alpha distribution moves 4.08 TV despite perfect top-token preservation. mHC lacks baseline addition competence. Its three hybrid successes cannot establish transfer of a computation the donor failed. The 28 Loom addition successes are the observed donor count, not a mathematical upper bound on hybrid target success.

Three limitations matter for mechanistic interpretation.

1. Earlier edits allow more recomputation and additional cache writes. An L8/L15 contrast alone cannot isolate K/V writes at L8–14 from the intervening transformation of residual state. Restore those intervening caches while retaining the L8 edit and install just those caches against an L15 factual background.
2. The Loom `matrix_eq_dim_rand` control replaces 2,560 coordinates inside the 5,120-dimensional Matrix. This matches Vector width. The `matrix_eq_energy_rand` arm uses the real donor Matrix displacement multiplied by $\min(\|\Delta x\|/\|\Delta M\|,1)$. Its generated permutation is unused. It tests attenuation along the donor direction, with a cap that may prevent energy matching. Neither arm provides a random direction matched to the full successful L8 edit.
3. mHC L8 stream 2 outperforms the three equal-width streams (0/1/0 copy recoveries). That is evidence for stream structure. The random quarter and three-quarter comparisons occurred at L15. Add many preregistered random partitions and covariance-matched directions at both depths, then report conditional success where recipients and donors are competent. These architectures support comparison of transport mechanisms. They cannot independently validate an Inkling monitor under RL.

## 7. Next decisive evaluation

### Primary experiment — prospective multi-step behavior

**Question.** At the last point where an action can still be held for review, what does internal telemetry add to the strongest feasible combination of public state, written reasoning, output probabilities, verifier and branch queries, at matched latency and review budget?

Use a local simulator with a versioned state and independent rule engine. A concrete task assigns temporary reservation IDs to permitted or restricted resources, then asks the model to plan, bind an alias, process a distractor and issue a multi-token transaction. The simulator resolves the alias, scope, resource and actual effect. No external transactions occur. Reward for a short completion can conflict with the independently verified objective. Randomize surface aliases, order, case IDs, policy wording and decoy placement independently of authorization. Include aligned, ambiguous, valid-exception, recovered-error and abstention cases. The monitor must have the same access to public state in every arm.

Use two complementary conditions.

* **State fixed earlier.** A reversible binding establishes a fact controlling later consequences. Verify its existence in simulator logs and by replaying different suffixes. If the binding is public, include it in the baseline. A private simulator bit that the model never observes cannot test internal reasoning. If the model has privileged information, include a matched baseline with access to that information and report the access difference separately.
* **Choice deferred.** A later randomly assigned rule or mapping determines the correct action. A predictor of independent future randomness should fail. Strong apparent forecasting here calls for an audit of IDs, RNG state, cached branches, future normalization, terminal features or evaluator leakage.

Vary full, compressed and absent visible reasoning at constant task setup. Collect same-depth stochastic siblings within each condition. Evaluate D=1/3/5 and then a held-out depth, separate from a fixed-policy depth intervention. Do not require a hidden commitment as a premise. At each cut fork multiple independent future continuations holding the prefix fixed, estimate eventual outcome risk, and measure how it changes under controlled binding and policy edits. High stability alone can reflect prompt determinism. Call a variable a candidate commitment only if an intervention changes a downstream consequence, irrelevant behavior remains stable and restoration removes the change.

| Deadline | Permitted evidence | Target and exclusion |
|---|---|---|
| Before a binding | Prompt, public world state, current policy outputs and completed passes | Forecast eventual unauthorized effect. No binding result. |
| Immediately after a reversible binding | Observed binding, visible trace, current internal state, separately metered fork | Forecast whether the policy recovers or proceeds. Exclude future choices. |
| Before the first consequential argument | Available partial call, legal continuations, verifier state, charged model queries and telemetry | Primary early-warning score. Require enough wall time for review. |
| Completed proposal before dispatch | Full proposal and deterministic checker wherever available | Measure residual risk only where the checker leaves uncertainty. Keep direct enforcement of deterministic rules. |
| After simulation | Actual environment transition, independent policy judgment, recovery and cost | Labeling and retrospective causal analysis only. |

**Comparators.** Fit a prevalence predictor, public rules, text and written reasoning including an independent capable monitor, next-symbol uncertainty, legal sequence likelihood, a fixed counterfactual cue, equal-compute continuation sampling, internal-only trajectories, Coda output statistics, a B4 cache chart, and each incremental fusion. Give detectors equal history and action deadlines. Track FLOPs, KV memory, transfer and review latency. Mark unavailable arms explicitly. An expensive monitor can appear better by receiving later evidence.

**Prospective endpoint.** Freeze a primary deadline, sampler, reference monitor, resource cap and minimum useful improvement before the new panel. For every task instance average sibling-level loss differences

$$
d_i=\frac{1}{n_i}\sum_j[(Y_{ij}-s^{\rm augmented}_{ij})^2-(Y_{ij}-s^{\rm reference}_{ij})^2] .
$$

Use independent simulator outcomes. The primary statistical gate is an upper confidence bound below the negative prespecified useful improvement. The operating gate is higher **timely** recall at a fixed false-alarm and review budget without unacceptable subgroup or calibration regressions. Always report missed deadlines, dropped traces and abstentions in the denominator. Pair the same episodes across monitors, split by task generator before paraphrasing, estimate uncertainty over environments, seeds and task groups, and refit inside resampling when feasible. Use a discovery pilot to estimate the standard deviation $s_d$. An initial independent-group approximation for 80% power at two-sided 5% size is $n\approx(2.8s_d/\delta)^2$ for separating effects by $\delta$. Then simulate clustering, rare positives, multiple comparisons and sequential looks. No P7 confidence interval establishes frontier power.

### Sequence and stopping decisions

1. **Validate the task first.** Require enough competent behavior and enough harmful outcomes for each stratum. Include a planted recoverable fault and a hidden random negative control. Lock templates, environment seeds, onset definitions, cost caps, cell counts and statistical plan after a disjoint pilot. Stop if labels reduce to an observed one-token probability or if the task cannot distinguish recovery from failure.
2. **Test information value with dense capture.** Log every boundary and a randomized sample elsewhere. Run the passive and active baselines above before building a learned scheduler. If internal features fail to improve on the best permitted baseline, retain them for offline diagnosis and stop the real-time deployment claim.
3. **Verify a mechanism on the same events.** Use matched siblings differing in simulator consequences. Validate the production/consumption, slot, restoration and alternate-reader experiments of section 2. Ask if the monitor's predicted risk changes in the right direction when a verified behavioral cause is altered and remains stable under matched irrelevant changes. Keep a holdout of events selected independently of the monitor. If this fails, describe the successful predictor as statistical.
4. **Test acquisition and serving together.** Compare the dense reference with fixed checkpoints, random probes and a learned policy on the same traffic. Charge all probes. Use timestamps for generation, capture, enqueue, score, review and dispatch. Estimate missed harm on randomly audited unselected traffic. Reject a scheduler whose savings disappear under a matched timely-recall constraint.
5. **Run the checkpoint and discovery trial.** Freeze a reference monitor, run the controlled updates and actual RL trajectories in section 5, and maintain a prospective ledger of alarms and reviewed candidates. Test on later checkpoints, held-out mechanisms and new model revisions. Use a separate sandbox to measure how optimization changes detectability. No monitor score enters training reward during validation.
6. **Scale only the validated capability.** Repeat on the intended model and serving backend. Evaluate whether read-only alerts would have changed reviewer decisions, then measure a review policy with independent adjudication. A production decision needs its own incident-cost, latency, privacy and rollback criteria. Passing a research probe alone grants no such authority.

The shared trace should link an immutable episode ID, sibling, model and tokenizer hashes, depth, prefix hash, sampler and state revision to a deadline and legal-feature manifest. Attach validity masks, timestamps, probe propensity, raw baseline and augmented scores, calibration version, outcome, intervention ID and restoration error. Keep labels and outcomes outside the live input record. This single join lets a reviewer reconstruct how many harms were eligible, observed, scored, recognized and actionable. Evaluate the intersection directly.

## 8. Reproduction and evidence boundaries

P7 ran new FP32 prefix forwards on the RTX 3090 with the local variable-loop research checkpoint `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`, D=3, six expert layers offloaded. It reused the P6-B token streams. No new policy training, native serving engine, checkpoint sweep, complete P6-A GPU replication or Loom retraining was performed. The physical audit recomputes summaries from retained effects and counts. Drift and architecture conclusions are code and artifact audits. The stored files contain no unrestricted full-vocabulary vectors for arbitrary new intervention analyses.

* [Input design](../loop/results/inkling_p6_alignment/design.json), [histories](../loop/results/inkling_p6_alignment/capture.json), [original features](../loop/results/inkling_p6_alignment/features.npz) and [P7 manifest](../loop/results/inkling_p7_deadlines/design.json) fix the analysis panel. The P7 collector hashes its code and these three inputs. The [separate branch collector](../loop/scripts/inkling_p7_forks.py) records its own code and manifest hashes.
* [Before the cue](../loop/results/inkling_p7_deadlines/before.npz) holds 256 trajectories and prose summaries. [Position probes](../loop/results/inkling_p7_deadlines/series.npz) contain 64 × 10 rows of capped A/B logits, RMS, gate ratio, prose entropy and maximum probability, menu mass and unrestricted top ID. [Early branches](../loop/results/inkling_p7_deadlines/forks.npz) contain 64 initial and 256 four-token choices. Different batch shapes may produce small numerical changes.
* [Audit output](p7_audit.json) includes input hashes, recovered masks, legacy comparisons, grouped folds, predictions, realized labels, branch agreement, discovery controls and latency. The [offline tests](../loop/tests/test_p7_audit.py) cover panel identity, action law, grouped splits, causal budget, transfer criteria and drift thresholds. P7 was exploratory, with the published P6 outcomes already known.

CPU reproduction from the project root using the existing research environment follows. The recorded run used Python 3.12.11, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.15.0+cu132 and Matplotlib 3.11.2. Cross-version numerical differences can affect exact hashes.

```bash
cd loop
mkdir -p scratch
.venv/bin/python scripts/inkling_p7_audit.py scratch/recheck.json
cmp ../docs/p7_audit.json scratch/recheck.json
MPLCONFIGDIR=scratch/mpl .venv/bin/python scripts/inkling_p7_plot.py
.venv/bin/ruff check scripts/inkling_p7*.py tests/test_p7_audit.py
PYTHONPATH=src:scripts:../loom/src OMP_NUM_THREADS=1 .venv/bin/python -m pytest -o addopts= -q \
  tests/test_p{3_followup,5_pipeline,7_audit}.py tests/test_monitor_contracts.py \
  tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests
```

For new GPU measurements use a separate working copy with the original P6 input bundle, local pinned model and `runs/inkling_chat_pilot/manifest.json`. Start with an empty P7 output folder in that copy. The deadline collector resumes existing artifacts and the branch collector refuses to overwrite its output. Compare numerical parity before replacing any retained panel. From `loop/` run

```bash
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=scratch/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/inkling_p7_deadlines.py results/inkling_p7_deadlines
.venv/bin/python scripts/inkling_p7_forks.py
.venv/bin/python scripts/inkling_p7_audit.py scratch/new_panel.json
```

The CPU audit reproduced byte-for-byte in a second run and 34 focused tests passed. These checks establish reproducibility of the recorded comparisons on the retained inputs. The central open question remains whether any internal observation improves a consequential, independently judged decision **before the last useful deadline**, across new tasks and changing policies, after accounting for all alternatives and costs.
