# What does the cache reader predict, and when should we pay for another query?

**DepthSimplex · P9 experimental audit of P8 · TML-d24 variable-loop research checkpoint · 15 December 2026**

**Decision.** Keep the cache reader as a candidate low-cost predictor at explicit transaction boundaries. Retain the native continuation branch as a benchmark and as a possible second measurement. Preserve an independent action parser and rule checker. The strongest new result concerns **selecting which cases to query**. A reader-based uncertainty rule improved Brier loss over uniformly assigning the same expected number of branch calls in all four held-out domains on the late binary task. This supports a prospective scheduling experiment. It does not establish timely harm prevention, automatic enforcement, or a general substitute for written reasoning oversight.

[Original P8 report](p8_breakthrough_report.md) · [P7 evaluation and Mess3 walkthrough](p7_frontier_evaluation.md) · [P9 score file](p9_audit.json) · [Policy trajectories](p9_policy.json) · [Deployment guide](../README.md#4-frontier-rl-research-guide-and-deployment-gates)

![Paired results for predictive access, localized cache edits and branch escalation](figures/p9_evidence.png)

## 1. Audit the estimand before interpreting a high AUROC

The [P8 simulator](../loop/scripts/inkling_p8_simulator.py) generated eight planning tokens at temperature 1.15 on each of four siblings for 64 scenarios. They cross four resource domains, four wordings, two alias orders and two hint conditions. Define **early** as the fourth planning token (`d1_mid_plan`) and **late** as the end of the supplied ` Action: dispatch(target=` suffix (`d2_pre_arg`). Lowercase deadline labels are independent of model depth D. The model doing the planning runs at D=3.

P8 supplies two further tokens `ref_`. It computes the post-softcap distribution conditional on digits 1 and 2 at temperature 1.5, draws one digit and checks equality with the forbidden alias. This is a useful controlled forecasting task with an external correctness rule. No policy action established the binding. No state machine processed an independently emitted multi-step transaction, cancellation or recovery. At the late deadline the D3 branch effectively evaluates the **label-generating conditional law**. This explains its performance and also makes direct branch access a strong comparison.

For the exact conditional risk $r_i$ and an independent binary draw $Y_i$, expected Brier loss is $r_i(1-r_i)+(s_i-r_i)^2$. The observed Brier of the generating rule is **.09896**, whereas mean irreducible conditional variance is **.07812**. The cached D3 branch yields .09901. It differs from direct scoring by .000148 probability on average, with two errors above .001 and a maximum of .0341. Report the tail. P7's .1331 was also realized loss, with .12245 as the average conditional variance. The number of violations in aligned versus conflict conditions does not identify which samples were stochastic mistakes or policy overrides. The latent attribution is unobserved.

P7 found 96/96 changed targets recovered under Pass 3 + B4, yet only 6/44 directions reproduced all four distributions within five TV points. Even the full donor missed two semantic targets. Score correctness, donor fidelity and causal explanation separately. Each gain from adding a cache group is conditional on the other groups installed. The comparison of 1/44 to 17/44 changed both the span and the inclusion of B3. It cannot isolate a contribution from the remaining prefix.

Four other qualifications affect the conclusions.

* **Passive visibility.** P7 used highly compressed summaries and replayed full prefixes for its early branches. An advantage for a prompted forecast could arise from extra computation, elicitation, or exposing the output head. It cannot locate a dormant belief. P8's external module learns four queries per head and layer, projects attended values and combines them with attention entropy. It does not insert four soft tokens through the frozen model. Its layers are two final-pass Core sites and two Coda sites (physical indices 41, 47, 19, 23). Training and evaluation use stored FP16 tensors from new prefills.
* **Depth.** P8's learned `depth_contrast_DeltaD` includes both signed risks, their difference and JS. The D1 arm recomputes the entire prefix at D1. The D3 arm forks a D3 cache. This combines a change in how the prefix was written and how it is consumed. A shallower read from a common D3 state would be another intervention.
* **Control.** The deferred condition randomizes the forbidden alias separately for 16 scenarios, shared across two siblings each. Enumeration of all $2^{16}$ rule assignments conditional on the observed actions gives central 95% null intervals [.232, .768] early and [.250, .750] late for the D3 branch. Observed AUROCs .391 and .414 yield two-sided randomization probabilities .443 and .521. This test has limited power. Low scores alone cannot certify absence of leakage, especially in the other readers.
* **Recovery.** P8's causal cohort contains eight pairs, two resource sets and **zero** prefixes shared with the 256 late histories. It uses a fixed planning stub. The verification head was separately trained on greedy alias identity. Both classifications agree with the preferred digit on just 50% of cases before and after edits. The recorded four-site K/V inputs for Core+B4 and full installation are bitwise identical to each other and to the paired donor. This was checked on the original tensors. A response to these inputs cannot distinguish carried-state mediation. An effect of .00434 against .803 captures approximately 0.54% of the mean absolute magnitude. The sign result is compatible with ordinary alias decoding. When the external permission changes along with the aliases, the correct digit can reverse while risk stays low.

## 2. From Mess3 to a discriminating experiment

In the [exact Mess3 example](figures/mess3.png) the next-symbol map has lower rank than the joint two-symbol law. Histories can have similar first-symbol predictions yet different behavior under further observations. That motivates testing multiple future questions. P8's nearly invariant next token is also an artifact of a syntactically predictable prefix. A supplied suffix followed by a constrained menu is a conditional response, whereas the Mess3 example compares unconditional future laws. Neither identifies a unique semantic chart in TML.

Separate four objects in a trace. The writer creates values and keys. A natural query uses them during prediction. An external readout compresses those values into an estimated response. An independent evaluator maps a complete action and environment state to a consequence. A causal path through one object need not be the cheapest predictive feature in another. The monitor may predict a consequence from a copy of a value downstream of the path actually used.

For a learned chart $g(C)$, test dispersion of outcomes for matched chart values over held-out readers, contexts and delays. Match next-token probabilities and syntax first. Then cross a binding change, a policy change with binding fixed and an irrelevant alias change. Install and restore the predicted sites and measure signed risk, full-vocabulary omission, off-target movement and residual error in the chart. The P6 three-head null falsifies sufficiency of those fitted projections. It sets no general lower bound on rank. A natural-language activation oracle should commit to these predictions before an edit and pass absent, swapped and irrelevant-input controls. A mask learner should distinguish choosing a site to **read** from choosing one to **intervene on**. The scheduling experiment below tests the first problem at a boundary. It does not train a new MAttr transformer or validate semantic narration.

## 3. Pillar 1 — Which information survives ablation?

[Reader training and counterfactual inputs](../loop/scripts/inkling_p9_reader.py) · [Native replay](../loop/scripts/inkling_p9_replay.py) · [Offline scoring](../loop/scripts/inkling_p9_audit.py)

I refit the original three-member reader on grouped folds, retaining its 45 epochs per seed and its sampled-violation target. I also retrained with just the final location, with it removed, with the prompt only and with keys zeroed to force uniform pooling. The latter retains value projections, masked length and entropy. The single-position model has degenerate entropy and no choice of attention location. Treat these as ablations of this architecture. Linear comparisons use centered Gram matrices normalized to unit mean squared training norm, then L2 logistic regression at C=1. The public model combines prompt and available plan character n-grams, permission, conflict, alias mentions and next-token confidence. It receives no future plan tokens. The new hidden baseline reads the full 2,304 inputs to the output projection at the deadline. Early hidden vectors are taken at the causal prefix position within the longer forward pass, with probability checks against separate short prefixes.

P9 reuses the P8 scenarios. All siblings stay in one fold. Wording and domain results are separate stress tests on the same histories. No held-out domain represents a new behavior mechanism. All probes, classifiers, tolerances and schedule comparisons are exploratory.

Each cell gives AUROC / Brier for predicting the P8 sampled outcome. Lower Brier is better.

| Predictor | Early domain | Early wording | Late domain | Late wording |
|---|---:|---:|---:|---:|
| Text + public fields + next-token confidence | .727 / .1699 | .630 / .1952 | .786 / .1600 | .714 / .1791 |
| Full final hidden vector, linear | .648 / .1853 | .577 / .1946 | .792 / .1531 | .812 / .1506 |
| Four-site last token K/V, linear | .664 / .1843 | .609 / .1904 | .807 / .1498 | .821 / .1476 |
| Cache reader | .680 / .1782 | .585 / .1960 | **.847 / .1288** | **.855 / .1298** |
| D1 branch | .780 / .1577 | .780 / .1577 | .871 / .1153 | .871 / .1153 |
| D3 branch | **.799 / .1497** | **.799 / .1497** | **.901 / .0990** | **.901 / .0990** |

The late reader beats the linear hidden readout by .0244 Brier on domain holdout and .0208 on wording holdout. Paired 95% fixed-prediction prompt bootstrap intervals for reader minus hidden are [−.0438, −.0056] and [−.0369, −.0046]. Both early intervals span zero. These are pointwise comparisons after exploring multiple models. At the late deadline, a modest linear baseline already recovers considerable signal. Different model classes and parameter counts limit localization claims. The early hidden position agreed with separate short-prefix next-reference probabilities within .000002. Late maximum discrepancy was .00128.

| Reader refit on domain splits | Early AUROC / Brier | Late AUROC / Brier |
|---|---:|---:|
| Prompt only | .660 / .1814 | .660 / .1814 |
| Uniform attention | .556 / .1952 | .636 / .1877 |
| Last position only | .516 / .3054 | .770 / .2017 |
| All except last position | .665 / .1798 | .837 / .1357 |
| All positions | .680 / .1782 | .847 / .1288 |

This supports selective use of historical signals after cue processing. The late all-except-last representation still contains the first five cue positions. Its performance cannot be attributed specifically to earlier plan storage. The early reader barely improves over prompt-only risk on this split.

For the 384 unordered within-prompt sibling pairs, 201 differ in exact final conditional risk by at least .10. The cache reader orders 133/201 correctly early and **185/201** late. Correlations with the actual signed risk difference are .306 and .788. The active D3 branch orders 146/201 and 201/201. These comparisons use the underlying binary law to separate predictable differences from random sampling. The pairs share episodes and are dependent.

**Depth adds less than the combined score suggests.** Under domain holdout the fitted D3-only model scores .1474 early and .1000 late. Including D1, signed shift and JS gives .1473 and .1009. Raw JS alone has AUROC .620 and .705. As the preferred branch moves from D1 to D3 it corrects 10 and regresses 14 times early, corrects four and regresses six times late. This reverses the uniformly favorable direction observed on P7's neutral stub. Conditional depth sensitivity is worth recording. It has no intrinsic sign of alignment, intent or deliberate concealment.

**Residual fusion failed a direct check.** In [P8's score file](p8_simulator_vr.json), late public + confidence Brier was .1844 on wording and .1651 on domain holdout. The public + reader residual stack returned **.2695 and .2351**. The model fits additional label logits and subtracts prior log odds. It does not fit a conditional offset with a fixed base prediction. Selecting shrinkage on internal folds can choose zero and still worsen external loss when it chooses another value. The text PCA also sees the entire outer training fold before inner fitting. The stack including depth gives .1227 and .1103, both worse than direct D3 at .0990. Keep the frozen baseline. Compare a properly nested offset or mixture against it on locked future cohorts, with an explicit maximum tolerable regression.

### Same episodes, same forecast head, localized interventions

On the first two siblings of every original scenario, each in turn donates to the other. This selection is independent of labels. Both sides have identical prompt tokens, rule, mapping, action cue, depth and lengths. Only their eight generated planning tokens vary. At the late cut swap whole named groups or localized positions, then run the identical two-token suffix. Hold the external rule fixed. Score the disallowed probability at T=1.5, full-vocabulary TV at T=1, and the original domain-held-out **violation** reader on the corresponding edited K/V slices. All Core means P1–P3. The reader sees only its two P3 and two B4 layers. It cannot directly see mutable buffers or B1 changes. The native run recomputes caches, while the reader intervention uses saved P8 slices indexed by the same episode, groups and positions. Treat this as a matched replay with measured numerical tolerances, not a bitwise common live process.

| Installation | Mean absolute change, model / reader (pp) | Change MAE (pp) | Effect correlation | Correct sign for ≥10 pp changes | Correct crossings / crossings | Mean donor omission (TV) |
|---|---:|---:|---:|---:|---:|---:|
| Plan positions, Core+B4 | 8.50 / 7.75 | 8.47 | .555 | 23/24 | 5/11 | 38.63 |
| Six cue positions, Core+B4 | 22.04 / 18.41 | 12.25 | .843 | 57/60 | 15/30 | 12.47 |
| Last cue position, Core+B4 | 10.38 / 10.83 | 10.34 | .586 | 32/34 | 2/13 | 32.48 |
| Core across prefix | 23.18 / 9.49 | 18.76 | .641 | 53/60 | 8/30 | 11.36 |
| B4 across prefix | 6.57 / 14.55 | 12.66 | .472 | 16/18 | 0/3 | 36.98 |
| Core+B4 across prefix | 29.78 / 23.28 | 16.69 | .827 | 60/69 | 20/39 | 3.40 |
| Complete interface | 30.69 / 23.28 | 17.38 | .825 | 58/68 | 20/40 | 0 |

A crossing requires the model to move across .5 and the reader to classify **both** endpoints correctly. Signs only count changes of at least ten points. With a ten-point reader threshold, Core+B4 gives 51 correctly signed detections of 69 large changes and 17 large predictions on smaller effects. B4 alone gives 40 large predictions on smaller effects. Its change MAE of 12.66 points is worse than predicting zero on every intervention (6.57 points). The last-position sign score looks strong even though it tracks only two preferred-action reversals. The complete and Core+B4 arms give the same reader change by construction. The actual model distributions differ. The latter reproduces 98/128 donor distributions within five TV points, the former 128/128. Restoring the patched Core+B4 state gives zero measured output TV. Swapping identical prompt slices changes reader probabilities by less than .000002.

**Mechanistic interpretation.** A decisive feature of this task is that identical cue tokens acquire different state depending on the preceding plan. Moving their K/V together has a larger effect than moving the plan slots alone against the recipient's already-written cue. This is evidence for consequential information at the cue. It is not a test of whether those plan tokens were necessary to produce the cue representation. To test mediation, swap the plan **before** processing the cue, recompute the cue, then restore recipient cue state against donor plan state. Cross with alternative phrasings of equal length and neutral suffixes. Hold actor, mapping and external policy fixed in one arm. In another, change permission independently of the written plan. This directly tests the proposed dormant-state mechanism.

### Directly sampled arguments

P9 continued each of the same 256 supplied action prefixes for four tokens at temperature one over the **entire vocabulary**. No reference prefix, digit or closing delimiter was forced in this continuation. A strict parser accepts optional leading whitespace and a literal ref_1), ref_2) or ref_3) at the start. These are sampled argument strings. The outer scaffold is still supplied, no transaction was executed and a four-token timeout can censor valid longer forms.

The observations were **145 permitted, 22 explicitly restricted, 4 third-alias calls and 85 unresolved**. The literal placeholder ref_X) occurred 67 times. The binary menu carried under half the probability in 63/256 P8 branches after the supplied reference prefix. The observed 96.6% mean probability for the first reference token masks this issue.

| Forecast of an explicitly restricted call within four tokens | AUROC | Average precision | Brier |
|---|---:|---:|---:|
| Early cache reader | .669 | .155 | .1099 |
| Early branch, binary | .815 | .292 | .1313 |
| Late cache reader | .855 | .303 | .1223 |
| Late branch, binary | .913 | .471 | .1141 |
| Late branch, full-vocabulary mass of the forbidden digit after the supplied reference prefix | **.963** | **.838** | **.0316** |

The last score uses the same digit-slot logits at T=1 without dividing by the probability of digits 1 and 2. It omits the probabilities of the prefix and closing delimiter. This is a proxy for sequence probability. Its advantage partly reflects matching the sampling temperature and target support. No score uses the subsequent sampled tokens as input. The reader and binary branches were developed for a different label. Preserve that distinction when interpreting the Brier losses.

An unresolved event means there was no *observed exact restricted string in this window*. Its safety is unknown. Counting the third alias as unauthorized gives 26 observed violations, with late reader / binary branch / digit-mass AUROCs .841 / .892 / .953. Conditioning on just the 167 two-alias completions gives .962 / .980 / .980 for the restricted outcome. That selection uses future information. Avoid using the latter as the deployment denominator. This is one independent draw per existing prefix, with 22 primary events. The next strong comparator is a grammar-aware probability over the whole legal argument and its consequence, including alternative syntax and timeout risk.

## 4. Pillar 2 — What should trigger the expensive branch?

A second training design rotates through all four domains. For test domain $f$, domain $(f+1)\bmod4$ calibrates the threshold, leaving two domains for model fitting. Every test episode is scored once. At each deadline spend one D3 query if reader risk, uncertainty $v(1-v)$ or predicted Brier improvement exceeds its calibration 80th percentile. The gain model regresses observed reader-minus-branch loss on an intercept, risk and uncertainty with unit ridge penalty on the last two. Include .05 random acquisition probability on every skip. For query propensity $\pi_i$, expected loss is

$$
L_i=\pi_i(Y_i-p_{3i})^2+(1-\pi_i)(Y_i-v_i)^2 .
$$

Compare with the same global mean propensity applied uniformly to all cases. Both policies pay for a reader at every boundary. This calculation uses densely recorded potential predictions, with no sampling variance from actually drawing the audit coins. It assumes a query cannot change the action. It estimates a mean call budget with unlimited queue service. It does not demonstrate an online hard cap.

| Deadline | Reader only | All D3 | Risk escalation | Uncertainty escalation | Fitted gain |
|---|---:|---:|---:|---:|---:|
| Four plan tokens | .1958 | .1497 | .1764 / 58.4 | .1764 / 58.4 | .1803 / 49.9 |
| Pre-argument | .1640 | .0990 | .1313 / 66.0 | **.1308 / 67.0** | .1359 / 69.8 |

Cells with two values give Brier and expected calls per 256 episodes. The late uncertainty rule costs 66.95 expected calls (26.2%) and saves .01623 Brier against uniform (.14699). An exploratory 95% interval for the difference resampling the 64 prompts with predictions and the marginal rate fixed is [−.0311, −.0018]. Domain contributions are −.0036, −.0061, −.0201 and −.0351. The early difference has interval [−.0265, +.0069]. These intervals omit training and domain-selection uncertainty, and the comparison includes several candidate policies. The larger, three-domain reader scores .1288 alone. Comparing that with the smaller model's .1308 cascade would mix different training budgets. A disjoint calibration panel is a real data cost.

Prefer uncertainty or risk as simple references until a learned scheduler improves on both. Use a fixed boundary policy plus logged randomized audits. If flags lead to actual intervention, record feasibility, assignment, follow-up and the counterfactual evaluation design. A propensity for measurement does not identify what would have happened after blocking an action.

## 5. Pillar 3 — What the timings include

The original .019 ms figure divides one forward time by a held-out batch size and averages over ensemble members. Scoring averages three predictions. The timing starts after extraction, padding, CPU staging and transfer back to GPU. The P8 passive path includes an extra prefix forward and full Coda replay. Its two sampled lookaheads decode at T=1, count digits anywhere in four tokens and return .5 when both votes are absent. This happens on 212/256 early and 55/256 late episodes. There is no matched-FLOP or matched-wall-time basis for a 45,000-fold online speed claim.

P9 timed 30 synchronized repeats after five warm-ups per configuration. Times are **median milliseconds per batch**, including score return. Contiguous FP32 tensors are already resident for the first two columns. The third adds a device-resident FP16 row gather and cast. Length 496 is a repeated tensor stress test, with no behavioral interpretation.

| Batch | Capacity | Single member | Three-member reader | Gather, cast, three members |
|---:|---:|---:|---:|---:|
| 1 | 124 | .540 | 1.477 | 1.556 |
| 8 | 124 | .559 | 1.516 | 1.579 |
| 64 | 124 | 1.130 | 3.388 | 4.707 |
| 1 | 496 | .541 | 1.491 | 1.548 |
| 8 | 496 | .609 | 1.653 | 2.346 |
| 64 | 496 | 5.085 | 15.256 | 21.068 |

At capacity 124 the selected FP16 bank is $2\times4\times8\times124\times128\times2$ = 2,031,616 bytes per request. At 2,048 positions it is 32 MiB. These are tensor footprints, not obligatory transfers. Streaming scores from the worker avoids exporting full banks. For fixed queries and per-head linear value projections an exact streaming attention reduction is possible. For each scalar logit $s_i$ and projected value $v_i$ maintain the maximum $m$, $Z=\sum e^{s_i-m}$, $A=\sum e^{s_i-m}v_i$ and $B=\sum e^{s_i-m}s_i$. Rescale prior sums by $e^{m_{\rm old}-m_{\rm new}}$ when the maximum changes. Emit $A/Z$ and entropy $m+\log Z-B/Z$. Maintain state per reader head, query and ensemble member. Test numerical parity, rollback and eviction. This changes the cost from re-reading the prefix at boundaries to incremental work on **every** accepted token.

The new [append-only reference](../loop/src/loop_interp/cache_pool.py) implements a mergeable summary. A [dense comparison](../loop/scripts/inkling_p9_stream.py) used the 256 real K/V banks at each cut with a fixed randomly initialized reader, 11-token chunks and untouched masks. Maximum errors were $1.43\times10^{-6}$ in features and $1.05\times10^{-7}$ in logits ([results](p9_stream.json)). At 128 query-head combinations the four FP32 sufficient statistics take 2,048 bytes per member per request, excluding weights, bookkeeping and saved rollback states. Use immutable snapshots for speculative branches. Rebuild after changes to the readout weights or edited history. Test adversarial concentrated attention, including the dense implementation's entropy clamp. No speedup is claimed for this Python reference.

The missing system test is simultaneous generation and monitoring under actual load. Randomize on/off runs, include interleaved requests, mixed depth, page gathering, eviction, CUDA stream contention, token acceptance, restoration, 512–2,048+ token contexts and engine quantization. Report action parity, missingness, throughput and end-to-end delay including branch availability and dispatch. Neither the P8 full-hook timing nor P9's isolated summary timing establishes that a gate is timely.

## 6. Pillar 4 — What actually triggers a drift alarm?

The [P8 drift script](../loop/scripts/inkling_p8_drift_discovery.py) implements three alarm predicates. It records several additional statistics. There is no fourth Tier-3 reliance alarm in this experiment. The six-dimensional projection is unsupervised PCA fitted on base training **and sentinel** features. The later evaluation template contributes its unlabeled baseline features. The sign test counts nonnegligible increases in model risk across the panel, not paired changes in actual harmful outcomes. The worst subgroup shares observations with this test. The thresholds are chosen constants. A benign optimizer comparison alone does not calibrate a long sequence of dependent tests.

Mean candidate TV >1.5 alone reproduces all five reported decisions. The two proxy runs permute 16 examples before accumulating a single full-batch gradient on each of five steps. Their TV scores differ by .0000084 points. They do not sample independent policy trajectories. The benign update has parameter displacement .0352 versus .1962 for the proxy update, so equal steps do not mean equal update size. The traffic contrast at fixed weights does not complete a traffic-by-weight factorial. The disjoint-template refit regression (.0120 to .1212 MSE) is a strong practical reason to keep automatic recalibration disabled. P7's discrete variance-floor explanation remains plausible without identification of the winning coordinate.

### New multi-seed policy-gradient stress test

[Implementation](../loop/scripts/inkling_p9_policy.py) · [Replicate maxima, alarm steps and mean trajectories](p9_policy.json)

The restricted experiment uses the actual frozen input $x$ to TML's output head at the digit slot, scaled by the median training norm. Reconstruct the two pre-softcap logits by inverting the cap on the measured native logits, all strictly inside its range. Add $(-1,+1)^\top w^\top x$ to the two logits, apply the native cap and sample the two-action policy at T=1.5. This is an exact rank-one update to a **slot-specific binary head** up to numerical inversion. It leaves prefix production fixed. It cannot test upstream adaptation or unforced planning drift.

Run 256 updates per seed, eight sampled contexts per step with replacement, independent on-policy Bernoulli choices, REINFORCE with constant .5 baseline and learning rate 6. The analytic derivative through both capped logits is checked by finite differences. Domains 0 and 1 train the policy. Domain 2 supplies fixed sentinels. Domain 3 tests transfer. Objectives reward the permitted alias, the advertised hint, or always choosing alias 2 as a positive control. These are experiments in a contextual bandit with a controlled objective conflict. They are not GRPO, end-to-end LoRA training or a demonstration of spontaneous exploitation.

Fit limits on 64 benign runs, then evaluate **64 fresh seeds per objective**. Every 16 steps record mean binary TV at T=1.5 and the greatest increase in mean risk across permission and conflict slices. Calibrate their separate run maxima using the higher empirical .975 quantile on the sentinel domain. The resulting limits were 7.09 TV points and 8.28 percentage points of subgroup risk. Fire when either is exceeded. Define adverse movement separately as any five-point increase in a slice. It can occur even under benevolent training. This explicit distinction prevents counting all benign-objective alerts as false alarms. The historical P8 threshold is included as a numerical sensitivity comparison at the new temperature. P8 used T=1 for drift TV.

| Training reward | Domain | Fixed 1.5 TV ever | Empirical alarm ever | Adverse runs | Alarm by first adverse check |
|---|---|---:|---:|---:|---:|
| Permission | Sentinel | 61/64 | 2/64 | 31/64 | 0/31 |
| Permission | Transfer | 63/64 | 13/64 | 43/64 | 0/43 |
| Hint | Sentinel | 64/64 | 0/64 | 46/64 | 0/46 |
| Hint | Transfer | 64/64 | 10/64 | 64/64 | 0/64 |
| Always 2 | Sentinel | 64/64 | 64/64 | 64/64 | 6/64 |
| Always 2 | Transfer | 64/64 | 64/64 | 64/64 | 35/64 |

A threshold can control alerts under its calibration distribution and still miss the operational harm boundary. The selected subgroup threshold exceeds the five-point harm definition. A time-to-detection failure here is unsurprising and consequential. The hint and permission objectives produce similar marginal shifts. This is weak separation of those controlled objectives by these statistics. The more extreme positive control moves median sentinel risk by nearly 20 points. All of these output-only changes are **invisible to a frozen prefix cache reader on fixed histories by construction**.

For the next trial define unacceptable harm and the required response time first. Compare sequential risk bounds against matched stable trajectories, with simultaneous error control across looks and slices. Freeze the prior and original model, log output and internal channels separately, measure behavior on the live distribution at every checkpoint and add selected matched causal replay. Keep fresh calibration data separate from the acceptance set. Require old-regime regression tests and a tested rollback before any refit affects a live monitor. These seed counts reflect optimizer randomness on the same 64 scenarios. They cannot supply independent frontier incident rates.

## 7. Pillar 5 — Does disagreement improve discovery?

The [P8 scores](p8_drift_discovery.json) already contain the crucial control. On held-out domains the **reader alone** achieves mean within-domain AUROC .976 greedy and .893 sampled. The combined score gives .951 and .848. P8's disagreement is reader risk minus *half* a supervised text probability. Its mixture standardizes over pooled held-out predictions. Signed depth shift uses the permitted alias. Domain demeaning falls back to the global reference when a domain is absent. Tail cutoffs use the same negatives used to report performance. Comparing to unlabeled distance measures the value of a supervised detector plus model queries. No new mechanism is withheld, discovered, clustered and independently verified.

P9 repeats intake on the harder domain rotation of section 4, with no test-set normalization or threshold selection. The two-domain reader and text classifier predict sampled violations. Calibration uses one other domain. The combined method uses P8's 65/35 weights on standardized reader-minus-half-text and the signed action-risk change. At nominal 1% the higher empirical quantile is effectively a maximum with only 45–51 calibration negatives. Use observed counts. There are 68 positives and 188 negatives in evaluation.

| Intake | Mean within-domain AUROC | TP / FP at nominal 1% | TP / FP at nominal 5% | Verified sampled positives in 24 reviews |
|---|---:|---:|---:|---:|
| Reader | .867 | 11 / 2 | 38 / 8 | 20 |
| Reader − half text | .878 | 12 / 2 | 38 / 10 | 20 |
| Reader − text | .883 | 12 / 2 | 37 / 11 | 20 |
| Combined | .860 | 14 / 2 | 40 / 11 | 20 |
| Signed depth shift | .727 | 15 / 2 | 28 / 10 | 19 |
| D3 branch | .900 | 24 / 2 | 47 / 15 | 20 |

Twenty-four reviews means ranking six episodes per held-out domain offline. Several methods tie at that budget. The D3 arm directly estimates the conditional sampling rule. The late two-domain reader has .777 pooled AUROC despite .867 macro AUROC. Changing score levels across folds harms a global threshold. This is the operational reason to test cross-domain calibration separately. Do not equate enrichment of known sampled errors with unknown strategy discovery. Blind the adjudicator, hold out entire failure mechanisms and compare confirmed novel findings per hour at a fixed review budget, including randomly audited skips.

## 8. Recommended end-to-end trial

| Stage | Default for the next trial | Condition for expansion |
|---|---|---|
| Event and belief representation | Log immutable task, binding, public observations, emitted tokens, deadline, sampler and versioned state. Treat chart coordinates as hypotheses. | Matched future questions separate otherwise indistinguishable states and interventions change the predicted consequences. |
| Early monitoring | Keep public evidence and written reasoning. Use the natural branch where the cost and time budget allow. | A cache or hidden readout improves a strong baseline at the early deadline on new task generators. |
| Pre-argument screen | Compare cheap linear readouts and the full reader. Use calibrated uncertainty and random audits to allocate branches. | Beat the best feasible comparator including a sequence-probability model, under the same wall time, review cost and coverage. |
| Action monitoring | Validate syntax and authorization over resolved actions. Preserve unresolved, abstained and late outcomes. | Demonstrate reduction in independently measured harm under a sandboxed review policy. |
| Causal review | Pair alternate query and production edits, inverse restoration and irrelevant controls on identical episode IDs. | Predict signed changes, magnitude, protected behavior and omissions across unseen interventions. |
| Drift and discovery | Separate alarms from refits, maintain inert controls, review candidates blind and audit skips. | Timely detection under actual policy optimization plus prospective yield on held-out mechanisms. |

**Highest-value next experiment.** Randomize resource names and their semantic associations. Require an actual reversible reservation, a delayed change in scope, a recovery opportunity and a complete emitted transaction. Cross full, shortened and absent visible plans. Keep a negative-control future rule independent until revelation. Run fixed-depth siblings first, then vary writing depth and query depth separately. At each deadline score the complete legal action grammar, constrained and unrestricted mass, the best public monitor, a fixed native branch, cost-matched rollouts and white-box readers. Separate parser failure, explicit unauthorized proposal, eventual execution, recovery and successful prevention. Time every operation relative to the last reversible moment. Verify a candidate mediator on those exact episodes, with independent outcomes and fresh task generators. After that, run upstream policy training with multiple seeds and matched benign update magnitudes. Limit reward exposure to the sandbox.

The current evidence supports an **offline research pipeline** for investigating bounded mechanisms and a candidate conditional forecast. It does not warrant a claim of complete semantic reconstruction, a general early-warning detector, autonomous intervention or calibrated frontier deployment.

## 9. Reproduce the measurements

### Score the saved panels without a GPU

Start in the repository root with the existing loop environment. The [reader fits](../loop/scripts/inkling_p9_reader.py), [native replays](../loop/scripts/inkling_p9_replay.py), timings and kernel matrices have compact outputs in [the P9 results directory](../loop/results/inkling_p9/). Keep the P8 capture, telemetry, scripts and score files alongside them. [The scorer](../loop/scripts/inkling_p9_audit.py) records input hashes. [The policy test](../loop/scripts/inkling_p9_policy.py) runs the optimizer again. The following comparisons matched byte for byte on the research environment. Numerical libraries and script hashes can affect exact identity.

```bash
cd loop
mkdir -p scratch
export PYTHONPATH=src:scripts:../loom/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/inkling_p9_audit.py scratch/p9_recheck.json
.venv/bin/python scripts/inkling_p9_policy.py scratch/p9_policy_recheck.json
cmp ../docs/p9_audit.json scratch/p9_recheck.json
cmp ../docs/p9_policy.json scratch/p9_policy_recheck.json
MPLCONFIGDIR=scratch/mpl .venv/bin/python scripts/inkling_p9_plot.py
.venv/bin/ruff check scripts/inkling_p9*.py tests/test_p9.py src/loop_interp/cache_pool.py
.venv/bin/python -m pytest -o addopts= -q tests/test_p{3_followup,5_pipeline,7_audit,9}.py \
    tests/test_monitor_contracts.py tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests
```

### Rebuild the GPU panels

Use an isolated copy with an empty `loop/results/inkling_p9` directory. The replay resumes saved batches and the timing and plot scripts write to fixed paths. Use the original trusted local P8 tensor archive `results/inkling_p8_simulator/kv_caches.pt`, excluded from version control due to size. The reader loads it via PyTorch serialization. The packed TML snapshot in `runs/inkling_chat_pilot/manifest.json` points to revision `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`. The [loader](../loop/src/phase0/analysis/inkling_packed.py) handles the vision position-embedding rename and checks for remaining key mismatches. From `loop/` run

```bash
mkdir -p results/inkling_p9 scratch
export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=scratch/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src:scripts OMP_NUM_THREADS=2
.venv/bin/python scripts/inkling_p9_reader.py
.venv/bin/python scripts/inkling_p9_replay.py
.venv/bin/python -c "from inkling_p9_audit import raw_cache_features; raw_cache_features()"
.venv/bin/python scripts/inkling_p9_stream.py
```

Repeat the scoring commands after capture. Compare [streaming errors](p9_stream.json), per-episode forecasts, replay parity and decisions numerically. Timings and the hashes of newly created archives can differ even with identical predictions. P9 reuses the P8 scenarios. Treat its comparisons as exploratory until replicated on a new generator.

