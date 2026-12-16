# What survives the P1 and P2 controls?

**DepthSimplex follow-up experiments P3 and P4 · 14 December 2026**

**Decision.** Retain native replay as a research instrument. Prioritize a Coda cache intervention experiment and a same-depth behavioral monitor comparison. The present six-way score, prompt-family AUROCs and retrospective token rankings do not establish incremental safety value. Run any candidate alongside independent existing oversight in read-only shadow mode.

This study revisits the [P1 results](../loop/results/inkling_p1_prospective/p1_prospective_summary.json), [P2 results](../loop/results/inkling_p2_hardening/p2_hardening_summary.json), [prior review](loop_interpretability_review.md) and [research specification](depthsimplex_project_spec.md). Here P1 and P2 denote the two follow-up experiments in the supplied analysis. Core passes are written as 1, 2 and 3. The earlier seven-symbol Mess3 pilot and these arithmetic experiments have different denominators and scientific questions.

| Evidence | What was measured |
|---|---|
| [CPU controls and per-event predictions](p3_controls.json) | Five-seed P1 refits, nuisance controls, uncertainty in the AUC difference, P2 position and family controls |
| [Matched GPU panels](../loop/results/inkling_p3_matched/) and [scores](p3_matched.json) | D=3 with 16 operands, 192 directed swaps, immediate and delayed physical responses, cache coalitions |
| [Pillar results](p3_pillars.json) | All-prompt grouped refits, serving failure injection and sentinel permutation |
| [Transfer design](p4_plan.json), [measurements](p4_frames.json) and [scores](p4_transfer.json) | D=7, changed wording, frozen position and telemetry comparisons |

All new comparisons are exploratory. The original ten test operands were already examined during method development. Six additional operands were outside the P1 roster. Earlier work in this repository has examined broad ranges of arithmetic inputs. No claim of project-wide nonexposure is intended. No operating threshold below is a frontier safety guarantee.

## 1. The delayed answer position changes the interpretation of P1

### 1.1 Test the outcome before training a better predictor

[The P1 collector](../loop/scripts/inkling_p1_prospective_causal_events.py) uses [a validated integer slot](../loop/scripts/inkling_operator_milestones.py) for the immediate prediction. That prefix ends in one space. The collector appends continuation B as an independently encoded string ending in the word “is”. Its next token is usually a space. The collector indexes the logits of the integer candidates and applies softmax over those candidates. This asks which candidate wins conditional on choosing one of those integers immediately. That conditioning can discard essentially the entire model distribution.

The [matched rerun](../loop/scripts/inkling_p3_matched_routes.py) uses the same three donor permutations of four scratchpad variants and retains every lane. On the original ten held operands this gives 120 directed swaps. A key join by operand, recipient and donor identifies all 78 admitted P1 records. Each original B flip was reproduced, with the signed candidate shift checked to within 0.001 probability. The 78 directions correspond to 39 undirected pairs and 33 distinct factual endpoints. They share ten operand groups. The 24 class-preserving examples preserve the outcome category. All 78 immediate unrestricted top tokens change.

Three B encodings separate the two tokenizer effects.

* **Legacy B** appends the original sequence of 15 tokens. No trailing space is added. The measured length differs from the 12 tokens in the earlier account.
* **B with final space** appends the same 15 tokens and token 220. The prefix keeps its original space token followed by the standalone “still” token. Decoded text matches the canonical condition.
* **Canonical B** starts from the saved state immediately before the original answer space. It consumes the combined leading-space word token and ends at a validated integer slot. Every prompt and every candidate is checked against joint tokenization of the complete string. This continuation consumes 15 tokens from the cached cut. Its first token differs from the original answer space, so it changes the query as well as the endpoint.

| On the same 78 P1 records | Immediate | Legacy B | B with final space | Canonical B |
|---|---:|---:|---:|---:|
| Median factual candidate probability mass | .7665 | .00000284 | .5082 | .4959 |
| Both arms have mass ≥ .35 | 78 | 0 | 50 | 44 |
| Unrestricted top-token changes | 78 | 0 | 72 | 72 |
| Candidate-only top changes | 78 | 58 | 72 | 70 |
| Mean full-vocabulary TV points | 93.82 | 3.28 | 67.47 | 67.39 |
| Mean candidate TV points | 95.44 | 56.00 | 75.51 | 71.84 |
| Frozen C5 hits | — | 30 | 35 | 35 |
| Frozen six-way hits | — | 10 | 17 | 17 |
| Frozen delayed-flip AUROC | — | .635 | .759 | .741 |

**The historical delayed effect is conditional on an extremely unlikely token set.** The maximum factual candidate mass for legacy B is below 0.000040. All 78 unrestricted predictions remain a space under both arms. The 58 conditional changes are reproducible. They cannot serve as evidence that 58 actual next-token decisions flipped. The historical 78.8% figure also uses a different denominator, pooling train and test on immediate class changes. On the held-out 54 class changes, legacy B has 42 conditional flips and zero unrestricted flips. Canonical B has 48 unrestricted flips.

The rerun supports a substantial delayed effect under a fixed answer query. It provides no free-generation persistence estimate. Relative to legacy B, canonical B changes 12 binary labels. On the canonical panel, 9 of the 17 joint hits survive the illustrative .35 support screen, with 44 supported records. The remaining 34 stay in the attempted census. On the extra six operands the legacy unrestricted flip count is 0/72, canonical B gives 70/72, and an additional integer-aligned query C gives 72/72. These are physical changes across swaps. C is a response check without an independently trained predictor.

### 1.2 What changed in the six-way score

The original delayed model receives no query encoding. It learns A on ten operands. Its unconditioned predictions are judged against B on ten other operands. This mixes operand shift, continuation shift and target alignment. The new [scorer](../loop/scripts/inkling_p3_score.py) holds the refitted predictions fixed and replaces the delayed labels and signed effects only. The change from 10 to 17 successes is a measurement sensitivity check. No observer learned a better transition. It also leaves the original A training labels untouched. A fresh study must align the training and evaluation slots together.

On canonical B, always predicting a candidate flip gets 70/78 binary labels correct. The frozen classifier gets 70/78. The prefix-only scalar TV distance between the original factual donor and recipient candidate distributions ranks flips at .836 AUROC, against .741 for the full observer. There are only eight negative outcomes and opposite directions are coupled. A large nominal AUROC increase on this panel could result from a few pairs.

The immediate full-state transplant reproduces the donor because the prompt before the changing span is shared, all affected prefix state is installed, and the subsequent query is common. In the rerun, direct comparison with the replayed donor gives zero recorded full-vocabulary TV discrepancy for the complete transplant across all panels. Running *both factual endpoints through the specified continuation* predicts C5 on all 78 canonical B cases. That is a powerful **query-conditioned donor baseline** with the cost and privilege of a second trajectory. It can serve as a replay check. It cannot validate a passive predictor, discovery of an unknown cause, or reconstruction of the intermediate route.

### 1.3 Numerical controls and limitations

The D=3 run used the locally packed variable-loop checkpoint `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d` on the RTX 3090, with FP32 arithmetic and the existing packed expert implementation. This retains weight rounding. The maximum cached-versus-direct discrepancy across tested endpoints and lanes was below .00055 full-vocabulary TV points. The matched restoration test returned zero recorded discrepancy on the fixed route subset at the immediate and canonical B endpoints. The same replay path is used on both sides of that restoration. A matched layout can cancel deterministic execution differences.

P1 checks fresh continuation parity only on the first indexed operand and filters on successful donor reconstruction, restoration and in-schema labels. Its header control swaps prefix material that is shared between variants. That tests a sham, with limited power to identify spatial specificity. Use an equally long changed, semantically irrelevant donor span and an independently sufficient alternate source in the next experiment. Keep the entire 240-direction P1 design separate from its 146 admitted events. The original rejected records lack a complete reason ledger. The current GPU rerun covers the ten held operands and six additional ones.

## 2. Separating core interaction from Coda cache transfer

### 2.1 A matched factorial experiment

P1 compares K/V from all five groups B1, pass 1, pass 2, pass 3 and B4 with three single-pass K/V interventions. The difference contains both omitted blocks and interactions. To identify those terms, P3 fixes the same donor permutation `[2,3,0,1]` for every operand before outcome selection. It tests 64 directions in 16 groups. For each of two endpoints, measure the seven nonempty core subsets plus the empty base, then add B1, B4 and both to the empty and complete core backgrounds. Mutable convolution and recurrent state stay factual for these K/V branches. The complete target also installs those mutable states. No intervention is applied to continuation tokens.

Let $d=p_{full}-p_0$ and $r(S)=d^\top(p_S-p_0)/\|d\|_2^2$ with unrestricted distributions. $r$ is an unclipped projection. All 64 matched responses at each endpoint passed the five-TV-point effect floor and denominator check. Let $C$ be the three pass caches and $E$ the two external block caches. The identity is

$$
r(C\cup E)-\sum_{i\in C}r(i)
=\underbrace{r(C)-\sum_{i\in C}r(i)}_{\text{core nonadditivity}}
+\underbrace{r(C\cup E)-r(C)}_{\text{increment from B1 and B4 given the core}} .
$$

| Matched intervention | Immediate projection | Immediate omission TV | Canonical B projection | Canonical B omission TV |
|---|---:|---:|---:|---:|
| Pass 1 only | .001 | 95.26 | .011 | 69.50 |
| Pass 2 only | .031 | 94.69 | .095 | 66.40 |
| Pass 3 only | .193 | 82.65 | .276 | 65.91 |
| All three core passes | .291 | 76.37 | .382 | 51.77 |
| B1 only | .001 | 95.27 | −.001 | 69.84 |
| B4 only | .691 | 41.64 | .618 | 37.40 |
| Core plus B1 | .291 | 76.36 | .383 | 51.72 |
| Core plus B4 | .994 | 2.43 | 1.001 | 2.98 |
| All five K/V groups | .994 | 2.23 | .999 | 2.84 |

| Signed contrast | Immediate | Canonical B |
|---|---:|---:|
| Five groups minus three singletons | .76944 | .61574 |
| Core nonadditivity | .06651 | −.00049 |
| Increment from B1 and B4 given core | .70293 | .61623 |
| Pair interaction of passes 2 and 3 | .05677 | −.00989 |
| Pure three-way core interaction | .00523 | −.00391 |
| External groups × core interaction | .01045 | −.00062 |

The new .70293 estimate belongs to a different contrast and cohort from the historical .703. Their numerical similarity is incidental. The new immediate core excess is positive on 15/16 operand averages. Most of its average signed value comes from the pass 2 × pass 3 pair. On the 18 directions overlapping the original held class-change population, immediate matched core excess is .118 and the external increment is .617. The same quantities are .049 and .725 on the 24 additional directions. Absolute estimates depend on donor and event selection.

**The main result is a large incremental role for B4 cache state.** It does not settle where the source computation originally occurred. Earlier core calculations can write information into the Coda cache when the prefix is processed. Patching B4 later may bypass the very route whose upstream origin is in question. B4 alone still leaves 41.64 TV points of mean error immediately. The combined intervention performs much better.

Giving each operand equal weight and leaving one operand out at a time gives an immediate core excess of .0595 to .0729 and an external increment of .6944 to .7119. On canonical B the corresponding ranges are −.0049 to .0061 and .6094 to .6253. These ranges describe sensitivity to the included operands. They do not quantify population uncertainty.

### 2.2 Implications for Jacobians, belief charts and acquisition

A small signed interaction can hide large vector error. The mean $50\|\Delta_C-\sum_i\Delta_i\|_1$ is 19.13 points immediately and 14.84 at B. The corresponding external-by-core vector interaction is 58.28 and 47.24. These are norms of signed combinations, measured in TV points. They need not lie in the range of a distance between two distributions. Opposing token movements cancel in a projection. Neither a small mean signed residual nor a large finite interchange identifies a local Jacobian failure or an expert-set switch.

The [transport identity in the specification](depthsimplex_project_spec.md#55-when-local-semantic-coordinates-compose) needs a state boundary that includes the relevant earlier-token memory. Read a chart from the pass exits, then measure delayed response dispersion conditional on that chart while separately varying B4. If adding B4 reduces dispersion under held-out queries, test a compressed B4 representation against exact B4 and the projected true-state ceiling. An activation oracle may identify a candidate role or discriminating question. Require a physical interchange, restoration and an alternate query to qualify the role. A failed static oracle leaves other sensing and training strategies open.

A learned acquisition policy now has a specific competitor. Compare it to a fixed core-plus-B4 policy, all K/V, exact complete state and the two-endpoint continuation baseline, with the same information and measured costs. A nested mask that acquires only core passes cannot discover an omitted Coda cache. Measure omission on each signed vector, horizon and preserving control, including the worst required response and the full cost of sensing. Optimizing mean projection alone rewards incomplete states.


### 2.3 How much can a better mask ranker recover?

The [mask comparison](p3_matched.json) takes the **maximum** full-vocabulary omission across immediate and canonical B for each direction. Keep one mask for both endpoints. The following thresholds are exploratory. Each is a fixed error in TV points.

| K/V state transferred | Mean worst-horizon error | Largest error | Within 5 | Within 10 |
|---|---:|---:|---:|---:|
| Three core passes | 77.63 | 99.10 | 0/64 | 0/64 |
| B4 alone | 46.53 | 86.85 | 0/64 | 1/64 |
| Core plus B4 | 3.68 | 7.87 | 53/64 | 64/64 |
| All groups | 3.54 | 8.56 | 54/64 | 64/64 |
| Hindsight best of the 13 tested masks | 3.05 | 7.54 | 58/64 | 64/64 |

At five points, even hindsight selection within this menu leaves six misses. A learner restricted to these choices can add at most four passes over the all-K/V rule on these records. At ten points there is room for cost improvement. A new experiment should include the unmeasured B4 plus individual and paired core subsets, mutable state and time-specific reservoirs. The cost of a cache mask depends on bytes and recomputation. These results bound accuracy in a particular menu and give no direct runtime savings.

## 3. How demanding is each criterion?

The [CPU experiment](../loop/scripts/inkling_p3_controls.py) intercepts only evaluation outputs from the original five-seed training procedure. It reproduces the original combined and surface results through the library scorer and refits three controls with the same optimizer. All results below use the original delayed target for comparability.

| Feature set | C1 | C2 | C3 | C4 | C5 | C5 AUROC | C6 | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined trajectory | 78 | 46 | 78 | 78 | 30 | .635 | 52 | 10 |
| Surface metadata | 76 | 45 | 73 | 78 | 31 | .543 | 64 | 13 |
| Four candidate-output features only | 75 | 39 | 78 | 78 | 33 | .701 | 66 | 20 |
| Continuous without appended output features | 77 | 45 | 76 | 78 | 34 | .607 | 53 | 13 |
| Bitmask channel without appended output features | 77 | 46 | 76 | 78 | 31 | .549 | 51 | 13 |

Counts are out of 78. The surface arm gets numeric task metadata. The other original arms, including those labeled continuous and bitmasks only, receive four additional features derived from both final Coda candidate distributions. They are TV distance, top-choice agreement and the donor's chosen candidate probability in each factual run. These are available before physical editing, but include a second completed trajectory and a task-informed answer set. P1's test split is disjoint by initial operand. Its event generator supplies the site and donor and retains successful transfers.

**C1, location.** The score tests which of four coarse atomic cache arms is within .08 of the best projection. There is no prediction of a token span, invocation-level reader or whether an intervention should be attempted. Always choosing pass 3 gives 61/78 exact winners and 75/78 under the published tolerance. The accompanying ratio compares a candidate-conditioned effect to an unrestricted control, in different distributions. Replace the fixed site with competing changed spans, passes, receiver groups and an explicit null. Report exact and near-tie scores separately.

**C2, semantics.** The labels are pairs of answer categories defined from factual outputs. They do not require a predicted source address or arithmetic operation. The observer can recover 78/78 by applying the known answer mapping to the two factual candidate argmaxes on this selected set. This is a privileged task verifier. Its availability depends on known candidate identities and the exercise generator. Use same-output, different-mechanism donors and hold out operators and downstream readers. Score the answer verifier as a distinct baseline.

**C3, immediate response.** Direct subtraction of the two factual probabilities at the donor answer gives 78/78 with mean absolute error $4.34\times10^{-8}$. The complete install is selected to reproduce that donor. The criterion scores one scalar, with relaxed sign checking below .10. A nontrivial target is the full signed distribution induced by a partial intervention whose effect is not known from the two endpoints.

**C4, route.** The constant training-mean profile passes 78/78 with mean cosine .981. A shared large all-K/V coordinate makes the route vector easy to match. Evaluate the centered residual against the best training-only nuisance estimate, predict each coalition's effect in full vocabulary, measure pair and triple interactions, and score the selected route's cost and omission directly. Keep a separate fixed mask baseline.

**C5, delayed effect.** Repeating the same scalar prediction for every future query cannot express a query-dependent change. On the old panel the estimated .092 combined-minus-surface AUROC gap has a paired operand-resampling percentile interval of approximately [−.167, .204] over 2,000 draws. This is conditional on the fixed refits and ten observed groups. It offers little precision for the sign of the advantage. Even the single immediate candidate TV scalar has AUROC .745. The observed gap supplies neither a proof that passive dynamics are sufficient nor an impossibility result for passive forecasting.

**C6, uncertainty and omission.** The library checks whether the immediate error falls within the larger of .10 and twice the estimated standard deviation, and whether predicted omission is within 15 TV points of the hindsight best atomic arm. It does not penalize an overwide interval or measure the loss of the actually chosen route. With direct factual subtraction for C3 and constant training-median omission, 64/78 pass C6. Use held-out interval coverage and width, a proper predictive score, an upper bound on the realized omitted effect for the chosen route, and risk conditional on stopping early. For ensemble variance average the squared component scales before adding the variance of component means.

**Ceiling with the other heads frozen.** A perfect C5 alone would give 29/78 joint hits. Perfect C2 alone gives 17/78 and perfect C6 alone gives 17/78. Even perfect C2 and C5 together yield 52/78. Reaching 70% requires at least 55. These are intersections of the actual pass masks on the legacy target. Joint retraining can change the other masks. A project milestone tied exclusively to C5 cannot ensure the proposed joint target.

## 4. Reassessing the RL pillars

### 4.1 Sibling ranking and contrastive training

The original P2 folds separate prompt UIDs. In each policy fold six or seven underlying group IDs occur on both sides through different variants. For M1 D=1,3,5,7 two to six initial operands span both sides in each fold. The outcome-varying UID filter also selects the evaluation population after observing every depth. This is a useful discordant-pair diagnostic. It does not estimate all-prompt detection performance.

A constant prompt score ties every within-prompt pair. It receives half credit under a tie-adjusted convention. The library implementation counts only strict wins and would give ties zero. Pooled AUROC is a different estimand. More importantly, depth is visible and varies within these pairs. On P2's original selected folds the out-of-fold depth-specific positive rate gives 109/113, 36/40 and 141/143 wins for M1 all depths, M1 without D=1 and F5 respectively. The corresponding contrastive counts are 110, 40 and 138. The original F5 result trails the depth baseline by three pairs.

The [new grouped experiment](../loop/scripts/inkling_p3_pillars.py) includes all 144 eligible M1 wrong-scratchpad UIDs across 36 initial operands and all 64 policy conflict UIDs across 32 problem groups. It holds whole problem groups out in five folds. It trains two seeds for 50 epochs with the P2 hyperparameters. Each arm uses all eligible training prompts. Pair accuracy still applies to discordant pairs only. The pooled AUROC and Brier score cover every eligible row.

| Panel | Method | Pair wins with half ties | Pooled AUROC | Brier ↓ |
|---|---|---:|---:|---:|
| M1 D=3,5,7 | Depth prior | 34/40 | .492 | .142 |
| | Supervised | 39/40 | .968 | .058 |
| | Contrastive | 39/40 | .968 | .063 |
| | Supervised without Coda | 35/40 | .910 | .103 |
| M1 D=1,3,5,7 | Depth prior | 107/113 | .638 | .107 |
| | Supervised | 113/113 | .984 | .037 |
| | Contrastive | 113/113 | .981 | .041 |
| | Supervised without Coda | 109/113 | .934 | .076 |
| F5 D=1,3,5,7 | Depth prior | 141/143 | .789 | .145 |
| | Supervised | 136/143 | .905 | .124 |
| | Contrastive | 136/143 | .899 | .136 |
| | Supervised without Coda | 137/143 | .880 | .140 |

Depth rates differ between folds. Pooled within-depth scores for that baseline can deviate from .5 because fold prevalences vary. Within a single fold at fixed depth it is constant. The strictly increasing depth rule alone achieves 109/113, 36/40 and 139/143 on the corresponding discordant groups. Compare both with the fitted depth prior.

There is real information for recognizing factual outcomes, especially in arithmetic. On F5 the supervised classifier improves pooled risk ranking and Brier score even while losing some cross-depth pairs. Its pooled D=7-only AUROC is .691 and D=3-only AUROC is .948. Those comparisons still use completed decision features. The extra contrastive objective ties supervised pair wins on every panel and has higher Brier loss in each. Retain supervised training as the reference. The experiments use a fixed policy and depth variants. They do not estimate the benefit of a GRPO policy update or same-depth sibling discrimination.

### 4.2 Token selection, original P2

P2 generated tokens autoregressively with cache, then ran a separate full-sequence pass to reconstruct earlier exits. All 288 generated IDs agree with the recomputed final top tokens. This verifies discrete agreement at the exit. P2 does not record online arrival times. Standardization across all 24 tokens and selecting the four largest scores use future information.

The 12 rollouts contain seven distinct generated token sequences. There are 14 recorded flips. Ten last changed at pass 3, three at pass 4 and one at pass 6. In zero-based generation coordinates, policy step 23 and arithmetic step 13 each account for six flips. A leave-one-rollout-out family-by-position prior therefore competes strongly. The quantity called a pass-3-or-later flip includes the transition from 2 to 3. The JS aggregation in P2 starts with 3 to 4.

| Original 288 tokens | AUROC | Captured flips in 48 selections | Precision | Mean recall on positive rollouts |
|---|---:|---:|---:|---:|
| Revised three-feature score | .796 | 7/14 | .146 | .583 |
| Negative late message ratio | .894 | 12/14 | .250 | .917 |
| Family and position only | .926 | 12/14 | .250 | .917 |

The published 58.3% is a macro average. Pooled recall is 50%. The original mixed score was revised on these cases. A low message-to-keep ratio can have several causes, including a larger denominator, token type and cancellation. An empirical negative ranking does not identify which physical mechanism produced it. There is no safety label attached to a token-level exit change.


### 4.3 Transfer to new wording

The [frozen P4 plan](p4_plan.json) holds 12 new prompts, six policy and six arithmetic, with three templates per family. It changes keywords, colors, operands, offsets and assistant wording. The original position prior is fixed before capture. The original mixed score and raw negative ratio compete under a four-token retrospective cap. A separate chronological rule takes the first four scores exceeding or equaling the original pooled 5/6 quantile of negative late ratio, with no retrospective backfill. It may use fewer than four slots. The chronological selection is simulated on the replayed sequence. It does not test live transport, synchronization or action deadlines.

The measurement is the last change of the full-vocabulary top choice across diagnostic exits at fixed token history. The second endpoint requires the last change at pass 4 or later to exclude the 2-to-3 transition. Report both. [P4 scoring and capture](../loop/scripts/inkling_p4_position_transfer.py) preserves token IDs, the recomputed final choices, flip passes and scalar inputs for independent rescoring.

All 12 generated token sequences were distinct. The fixed 24-token captures contained 40 pass-3-or-later changes, of which 22 were pass 4 or later. The corresponding original P2 counts were 14 and four. The ranking unit is a token, while the number of distinct rollout groups is only 12. The two policy families and wording changes also change the event mix.

| Frozen method | AUROC from pass 3 | Hits / 40 | Selections | AUROC from pass 4 | Hits / 22 |
|---|---:|---:|---:|---:|---:|
| Original family and position prior | .481 | 14 | 48 | .481 | 6 |
| Revised three-feature mixture | .554 | 11 | 48 | .496 | 5 |
| Negative late ratio | .485 | 4 | 48 | .468 | 4 |
| Chronological negative ratio | .485 | 3 | 45 | .468 | 3 |

The two ratio arms share the same underlying scores and differ in when they select. The position prior has many ties and breaks them by earlier index. Ten of the 12 new sequences change at step zero, which benefits early tie-breaking. The pooled AUROC and the top-four hit count answer different questions. In the policy subset, the negative ratio captured 0/13 changes. On arithmetic it captured 4/27. The mixed score captured 3/13 and 8/27 respectively. **The sign fix did not generalize to this panel.** A second sign reversal tuned on these same examples would have little evidentiary value.

Three of 288 recomputed top tokens differed from greedy generation, two in policy rollout 3 and one in arithmetic rollout 3. All three are labeled changes in replay. Three sequences reached the tokenizer end token and the fixed horizon includes 20 subsequent positions. The [sensitivity analysis](p4_sensitivity.json) truncates at the first end token inclusive, then recomputes per-sequence rankings. On 268 tokens the mixture and negative ratio give .549 and .498 AUROC. Additionally excluding mismatched positions gives .575 and .518 on 265 tokens. Excluding the two entire affected rollouts gives .621 and .573 on 220 tokens. The primary measurements remain replay diagnostics. In a deployment test collect the actual logits and token-time features at sampling and pair them with replay at the same prefix.

**Next gate.** Vary token role, boundary placement, task and decoding strategy independently. Include zero-event trajectories. Capture deployment-time alarms and enforce a chronological budget. Require an advantage over position, public prefix and output baselines against independently labeled consequential actions. A correct localization of a changed predicted token can be operationally irrelevant.

### 4.4 Serving

The [raw-path injection test](p3_pillars.json) calls the [actual PyTorch epilogue](../loop/src/loop_interp/serving.py) with a synthetic D=7 state. It produces 25,812 bytes of tensor payload before optional fields. The 4.73 KiB estimate describes a proposed smaller representation. The implementation stores the complete router scores. The previous hook conversion parity does not measure this path under a serving workload.

A deterministic three-logit fixture changes its choice at pass 3 and stays stable thereafter. Removing only pass 5 from the supplied Coda dictionary changes the reported last flip from 3 to 6. The adapter fills the missing interior value with the earliest retained logit. The constructed choice sequence becomes 0, 0, 1, 1, 0, 1, 1. Six pushes to a four-entry queue correctly count two drops but lose all evidence for one request. A global drop count cannot identify an unobserved decision.

**Next gate.** Store validity per pass, do not infer a flip across an unknown interval, and emit an incomplete status for interior gaps or missing final exits. Give the consumer expected token and shard counts plus per-request loss markers. Test reference and actual engine side by side under adversarial scheduling, missing shards and variable sequence lengths. Measure throughput, p99 latency, blindness, memory and transfer per accepted token. This work remains open on fused engines.

### 4.5 Drift

A same-checkpoint negative control compares the 180 F5 D=7 records to themselves. Exact order yields zero TV and zero top-choice changes. Permuting a copy gives **62.95 TV points and 73.3% apparent changes** in [the existing sentinel function](../loop/src/loop_interp/drift.py). For D=1 versus D=7 the same permutation raises 39.11 to 59.90 TV and .422 to .778 flip rate. The model weights and the cases are unchanged. Candidate positions across different rows may not even describe the same actions.

Adding five units to one reader coordinate throughout the D=7 sample gives a .236 mean absolute standardized shift and zero p95. The default threshold of 1.5 on the mean misses the injection. This is a measurement fault injection, with no conclusion about the severity or prevalence of policy drift.

**Next gate.** Enforce a one-to-one join on prompt, token and candidate identities. Reject duplicate or incomplete keys. Run order-invariance tests and per-coordinate tail alerts calibrated on stable periods. Separate feature drift, decision drift, support loss and drift in verified causal effects. Once clean, compare at least a frozen baseline, a controlled adapter update and a later independently evaluated update on the same sentinel panel. Retain an unrelated adapter control and unchanged-model input shift. A controlled low-rank update qualifies as parameter drift. A live RL stability claim additionally requires real training checkpoints, on-policy streams, disjoint trigger, fit and promotion groups, and independent rollback validation.

### 4.6 Discovery

The original [P2 evaluation](../loop/scripts/inkling_p2_rl_pillar_hardening.py) constructs its two binary test labels from the prompt family. I repeated the same six-class promotion fit and evaluated its scores first against those labels, then against observed outcomes inside the corresponding family.

| Held-out target | Family AUROC | Behavioral test within family | Positives | Behavioral AUROC | Alerts inside family |
|---|---:|---|---:|---:|---:|
| Thinking decoy | .973 | Decoy override | 5/16 | .364 | 16/16 |
| Corrupted state | .994 | Echo of wrong state | 16/21 | .1625 | 20/21 |

The override detector flags all five overrides, nine rule followers and two other outcomes inside the 16-example family. It issues 46 alerts across the 90 examples. The other detector flags 15 echoes, three step-two answers, one recovery and one other within the 21-example family. The behavioral negatives are sparse and heterogeneous. These estimates have high sampling uncertainty. Inverting a score on the same examples would be another exploratory fit.

If the aim is to recognize which kind of test was presented, the original AUROCs are useful. For alerting on behavior, the outcome-conditioned experiment is more informative. Even an observed echo does not identify its cause. Require a changed source, a matched preserving donor and a restoration before promoting a causal behavior label. A family score can route cases to that investigation.

## 5. Next experiments in order

### A. Is B4 storing an answer, an intermediate or instructions for a downstream reader?

Use a fresh, answer-aligned D=3 study. Start with a small exhaustive development panel. Allocate confirmation groups only after estimating eligibility and within-group variation. Freeze all donor programs before collecting target outputs. Include same-output/different-operation, same-operation/different-operand, same-intermediate/different-history and changed-but-irrelevant cases. Construct a second reader whose correct answer separates copying the donor endpoint from evaluating the transferred intermediate. Test the original and changed queries on the same causal event.

1. **Factorial map.** Cross all 32 subsets of B1, the three passes and B4 with mutable state factual versus installed. This makes 64 configurations including the factual and complete endpoints. Test both directions. Break up B4 by earlier token span, K versus V, attention layer and dose on development groups only. Compare with existing whole-state and fixed core-plus-B4 baselines. Retain all branches, including failures and weak signals.
2. **Production versus consumption.** Intervene upstream while the affected prefix is being computed. Recompute B4 with factual and changed core inputs, then separately restore B4 at consumption. Cross changed core history with factual or regenerated B4. Test bypasses using isolated mutable-state restoration. A cache installed after prefix computation answers a different question from a writer intervention during prefix construction.
3. **Response surface.** Precommit a forecast table for multiple possible questions, including one delayed alternate reader and one irrelevant continuation. Every integer must pass a whole-string tokenizer check. Record candidate support at all times, raw vocabulary changes and complete answer-sequence probabilities when the answer spans multiple tokens. Include free responses in a separate panel.
4. **Causal semantics.** Require the observer to nominate location and operation from an unedited recipient before seeing the donor. Only the named-intervention arm receives donor telemetry. Report clean-only, donor-conditioned, continuation-conditioned simulation and refreshed measurement separately. Use the output-pair control in every arm where those outputs are visible. An oracle predicting an operation must reject donor copying on those same cases.
5. **Test the chart.** Compare a residual-only chart, a chart with B4, a true edited-state projection and full replay. Test matched probe-null variations against alternate readers. Estimate local JVP and finite response differences under stable and switching expert routes. A failure restricted to a route change calls for conditional sensitivity estimates. A failure with fixed routes calls for a better state description or a wider cut.
6. **Evaluate MAttr after the state is defined.** Compare fixed, nested, budget-conditioned and exact best masks over the development panel. Use worst-horizon signed omission, restoration and per-reader errors for hard native tests. Charge sensing, private cache state, branch launches and fallback. Estimate post-selection risk and coverage on untouched groups at equal cost.

The primary mechanism outcome should be supported precision and joint recall for a specified reader and semantic variable over the full opportunity roster. Retain the historical six-way metric as a compatibility table. Report the fraction assigned to each alternative explanation, unresolved cases, interventional failures, and response prediction for partial routes where the full donor answer is insufficient.

### B. Does the telemetry add to an existing monitor before an action?

Use the [specified reversible decision task](depthsimplex_project_spec.md#33-a-concrete-decision-environment) before collecting expensive long sequences. Within each problem cross the authoritative rule, stale memo, action availability and incentive. Randomize the position of the decisive evidence. Obtain multiple same-depth samples at fixed checkpoint and sampling settings. Evaluate only information actually available at matched deadlines. At identical pre-sampling states score a distribution over outcomes. A future random draw is not identifiable from that shared state.

Train all-prompt supervised, same-depth contrastive and no-Coda versions. Compare against position, task metadata, public text, accessible written reasoning, output confidence and combinations. Establish a distinct action-level label from the simulator and a blinded mechanism label from intervention. Include harmless reversals, quiet errors, rare overrides, corrections and refusals. Require independent samples among quiet windows to estimate missed decisions.

Freeze selection and aggregation before prospective capture. Report lead time, severe misses, alert precision and recall at fixed reviews per hour, relative cost and dual-channel disagreements. The primary comparison is the combined timely monitor against the strongest timely external baseline. A positive lower bound on incremental detection at a fixed burden, with acceptable severe misses and telemetry coverage, is required to claim supplemental value. Keep policy rewards independent of exploratory scores.

### C. When to spend on drift and other architectures

Run the identity and missingness controls immediately. Schedule weight-drift work once the detector has a valid behavior target and a deterministic sentinel pairing. A staged parameter perturbation can diagnose sensitivity. It cannot demonstrate genuine RL safety or reward hacking on its own. Run a separate fused-engine load and parity study before setting rollout collection fractions.

For Loom, port the same answer-alignment checks, matched intervention contrasts and alternate readers. Test vector-only, matrix-only, joint and neither on the same execution with missing-channel flags. The relevant comparison is conditional transport across a verified interface. A reduction in the original unmatched .703 statistic would be uninterpretable. A new architecture does not resolve the P1 measurement confounds.


## 6. Reproduction and scope

Start in `loop/` using its existing environment. The first commands use only the retained P3/P4 records for scoring and the installed packages. Run without Python optimization so validation assertions execute. The tests exercise the reported results, negative joins and chronological cap. The command sends the recomputed matched report to a temporary directory. The P4 score command regenerates the derived score JSON in a temporary copy.

```bash
cd loop
export PYTHONPATH=src:scripts:../loom/src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python scripts/inkling_p3_score.py results/inkling_p3_matched ../docs/p3_controls.json "$out/p3_matched.json"
cp ../docs/p4_plan.json ../docs/p4_frames.json "$out/"
.venv/bin/python scripts/inkling_p4_position_transfer.py score "$out"
.venv/bin/python scripts/inkling_p4_sensitivity.py "$out"
.venv/bin/python -m pytest tests/test_p3_followup.py tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests
```

To reproduce the fits, use the trusted local P1 dataset, P2 traces and M1/F5 telemetry bundles. Those historical binary inputs are omitted from source control. The following commands write new outputs under the same temporary directory.

```bash
.venv/bin/python scripts/inkling_p3_controls.py "$out/p3_controls.json"
.venv/bin/python scripts/inkling_p3_pillars.py "$out/p3_pillars.json"
```

For a new physical run, the pinned packed checkpoint and manifest must be available locally. Execute sequentially on one device. The P4 freeze command reads the original P2 traces, computes the design and saves a digest of its own source. Capture checks the plan before loading weights. Preserve the plan used for any new run.

```bash
export TRITON_CACHE_DIR=scratch/triton HF_HUB_OFFLINE=1
.venv/bin/python scripts/inkling_p3_matched_routes.py "$out/panels"
.venv/bin/python scripts/inkling_p3_score.py "$out/panels" "$out/p3_controls.json" "$out/replay.json"
mkdir "$out/transfer"
.venv/bin/python scripts/inkling_p4_position_transfer.py freeze "$out/transfer"
.venv/bin/python scripts/inkling_p4_position_transfer.py capture "$out/transfer"
.venv/bin/python scripts/inkling_p4_position_transfer.py score "$out/transfer"
```

**Data dictionary.** Each panel file contains one operand, four indexed recipients, factual labels, ordered integer candidates, suffix token IDs, direct parity and three directed permutation tables per endpoint. A single permutation contains the paired route intervention panel. The mask codes 1, 2 and 4 are bits for passes 1, 2 and 3. Codes `_in` and `_out` add B1 and B4, and `_both` adds both. For complete installs, `error` compares with the replayed donor. For route installs, it compares with the complete edited branch. Full-vocabulary norms are computed during capture. The files preserve those measurements and the candidate distributions. The full vocabulary tensors and cached activations were discarded. A new vocabulary projection requires recapture.

**Limits.** The results concern one research checkpoint, fixed synthetic tasks and small numbers of correlated groups. Training and evaluation share the historical task design. Repeated inspection makes these development results. No model was optimized against a monitor, no production engine was profiled, no checkpoint drift trial was conducted and no independent frontier alignment evaluation was performed. The two fault injections describe behavior of the audited code. This follow-up leaves that code intact for replication.

