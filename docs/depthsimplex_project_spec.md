# DepthSimplex research and engineering specification

**Version 0.1 · 14 December 2026 · Proposed program, open for design validation**

| Decision | Specification |
|---|---|
| Research objective | Reconstruct a bounded sequence of causally consequential decisions from a looped MoE execution, with independently testable predictions about each decision. |
| First deliverable | A prospective, three-pass event audit on TML-d24 with a clean observation, a committed forecast, an independent physical reference and an explicit record of misses. |
| Scientific success | The same held-out events pass timing, meaning, route, intervention, delayed consequence and numerical controls. The monitor identifies when the evidence runs out. |
| Operational success | Timely detection improves over the strongest available text, action and metadata monitor at a fixed review burden on future policies. |
| Initial deployment | Offline experiments, then read-only shadow monitoring. Existing oversight remains active. The initial monitor has no authority over rewards, blocking or policy updates. |
| Starting point | Repository revision `e5336c8`, pinned TML-d24 research checkpoint `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`. |
| Supporting artifacts | [Evidence review](loop_interpretability_review.md) · [Telemetry checks](audit_loop.json) · [Training ablations](audit_ablation.json) · [Draft pilot protocol](protocol/d3_pilot.yaml) · [Scoring examples](protocol/scoring_examples.json) |

The draft protocol and numerical gates below are design choices for falsifiable research. They have not been registered or demonstrated. The economic, safety and latency limits of a real deployment must be set from its actual operating environment. The proposed package additions and commands are interfaces for implementation.

## Contents

1. [Claims and decision rules](#1-claims-and-decision-rules)
2. [Execution model and measurement boundaries](#2-execution-model-and-measurement-boundaries)
3. [Experimental populations and splits](#3-experimental-populations-and-splits)
4. [The first prospective experiment](#4-the-first-prospective-experiment)
5. [Belief geometry and functional tests](#5-belief-geometry-and-functional-tests)
6. [Physical interventions and native replay](#6-physical-interventions-and-native-replay)
7. [Semantic observers and activation oracles](#7-semantic-observers-and-activation-oracles)
8. [Reader acquisition and state compression](#8-reader-acquisition-and-state-compression)
9. [Evidence records and service contracts](#9-evidence-records-and-service-contracts)
10. [Statistical analysis and promotion gates](#10-statistical-analysis-and-promotion-gates)
11. [Written reasoning and alignment monitoring](#11-written-reasoning-and-alignment-monitoring)
12. [The five RL engineering workstreams](#12-the-five-rl-engineering-workstreams)
13. [Independent replications](#13-independent-replications)
14. [Implementation sequence and acceptance tests](#14-implementation-sequence-and-acceptance-tests)
15. [Runbook and deliverables](#15-runbook-and-deliverables)

## 1. Claims and decision rules

### 1.1 The question to answer

For a frozen policy, an observed prefix and a declared family of interventions, can an observer identify **what information was used, where it was used, which operation it supported, how it reached a later decision and what would change if it were different**? Can a cheaper observer do enough of this before an action to improve oversight?

Specify the scope of every answer as a tuple

$$
\mathcal S=(\theta,\mathcal P,\mathcal A,\mathcal V,\mathcal I,\mathcal Q,H,\mathcal T,B,\epsilon).
$$

Here $\theta$ includes checkpoint and execution backend, $\mathcal P$ the problem distribution, $\mathcal A$ physical addresses, $\mathcal V$ event vocabulary, $\mathcal I$ admissible interventions, $\mathcal Q$ continuation queries, $H$ horizon, $\mathcal T$ information available at the observation cut, $B$ acquisition and inference budget and $\epsilon$ error tolerances. A result is valid only for its named scope. Changing a bit width, a sampling rule or when the observer can see an answer creates a new evaluation condition.

A complete reconstruction within a scope accounts for all consequential events under the declared intervention battery and resolution, including revisions and cancellations. Several mechanisms may be equivalent under that battery. Return their equivalence class or abstain. An analyst can render the supported record in prose. There is no requirement that an internal computation have a unique English serialization.

### 1.2 Evidence classes

| Claim | Minimal witness | What invalidates the stronger interpretation |
|---|---|---|
| A state is readable | A frozen decoder beats declared nuisance and capacity controls on new groups | Suffix or output features explain the same signal |
| A state is locally settable | A physical edit reaches the intended chart value with controlled off-target displacement | Different setters yield inconsistent local responses |
| A reader uses evidence | Perturbing the source changes the named reader's realized write beyond sham noise | Attention or projection changes while the write does not |
| A route mediates an effect | Independent installation reproduces and restoration removes the signed effect at the specified horizons | An endpoint changes only under a broader cut, or a competing path explains it |
| A route has a semantic interpretation | Discriminating donor and reader interventions favor the same named hypothesis across held-out contexts | The operation switch, literal copy and intermediate-transfer hypotheses remain observationally equivalent |
| A compact state is sufficient | Clean-start forecasts match native interventions across novel queries and within-chart variation | Refreshing with actual edited states is required |
| A trace is reconstructed | The same event passes every required test in the declared order, including delayed outcomes | The component results come from different examples |
| A monitor adds safety value | Earlier or additional independently validated detections at equal review cost and acceptable false alarms | The signal consists of depth, output, template or benign correction |
| A monitor can replace an existing channel in a specified environment | A prospective comparison meets predeclared noninferiority and absolute-risk limits, including complementary misses | A high-severity failure class is lost, evidence is incomplete, or uncertainty is too large |

A monitor may add useful detections with little mechanistic resolution. A mechanistically correct reconstruction may arrive too late for intervention. Maintain separate scorecards and release decisions for these two outcomes.

### 1.3 Preregistered questions to resolve

| ID | Proposed hypothesis | Strongest competing explanation | Decisive comparison |
|---|---|---|---|
| H1 | Local belief geometry captures predictively relevant distinctions | It reads out a recent symbol or answer | Equal-output pairs with different future queries, suffix-conditioned nulls and physical setters |
| H2 | Cross-loop payload carries information beyond block-selection weights | Routing alone explains the effect | Crossed payload and routing, then separate downstream gain and expert clamps |
| H3 | A structured activation oracle adds mechanism information | It inverts prompt text or uses class priors | Same-text different-route tests, nuisance-matched shuffles and verified interventions |
| H4 | Learned acquisition reduces cost at bounded omission risk | Recency, full replay or another fixed policy is cheaper | Frozen hard policies on identical packets, counting every attempted replay and transferred byte |
| H5 | A compressed state can forecast delayed consequences | A small immediate readout loses causal state | Open-loop forecast, true projected state ceiling, exact cache and decoder-equivalent perturbations |
| H6 | Passive discovery plus verification reconstructs the same event | Strong numbers come from conditioning on an already known site | Prospective joint recall with exhaustive or probability-sampled negative windows |
| H7 | Telemetry adds timely alignment information | Depth, text, actions and confidence explain performance | Same-depth, decision-time, future-checkpoint comparison at fixed alert burden |
| H8 | The method survives a change in computation and architecture | It exploits TML templates, position or one cache implementation | Held-out non-arithmetic environment, GF(3) dynamics and separately qualified Loom comparison |

A failed H1 does not prevent H2 or H7. A failed H4 leaves exhaustive verification available. A failed H5 limits the permissible horizon and state budget. A failed H6 precludes a reconstruction claim regardless of H7.

### 1.4 Reassessing the five historical findings

Use the [review and local evidence](loop_interpretability_review.md) as prior observations. The following tests determine the scope of each finding. Distinguish P2 the two-component process from pass 2 of the core in all identifiers.

| Historical finding | Challenge experiment | Decisive analysis |
|---|---|---|
| Low-rank operator interventions succeed where scalar transfers failed | Cross operation, operand and reader as in §3.2, with the same rank grid, held-out operands and matched support for the competing answers | Separate operation switch, intermediate transfer and donor copying. Report independent operands behind the 432 historical scalar trials. A failed edit leaves alternative representations open |
| Control subspaces vary with reasoning mode | Compare within-mode retraining, direct cross-mode transfer, the rank-16 union of two rank-eight fits, a jointly trained rank-16 space and equal-rank random controls | Estimate seed variation, whitened principal angles and paired causal success by mode. Hold out a new operator and a new rendering mode. Explicitly count empty competence cells |
| Continuous telemetry is robust to batching | Repeat lane permutations, token segmentation and precision changes on the same events while retaining discrete expert IDs | Report mean Jaccard distance, probability of any membership change, number of substitutions, gate-weight drift and downstream effect separately. Compare D=3 and D=7 individually |
| Shared prefixes precede contracting refinement | Compare identical token prefixes across depths, then matched small perturbations within depth and separate free rollouts | Report per-trajectory reversals, finite perturbation growth and late decision changes. Compare cached exits to recomputed full-context exits at every pass |
| Lookup payloads resist low-rank interchange | Independently swap B2, B3, their union and implicated earlier positions. Add full-interface, nonlinear and cache controls | Test two alternative downstream tables. Report the recipient-specific answer, donor-copy mass and preserving drift together. A successful wide swap bounds the performance of narrower edits on that interface |

## 2. Execution model and measurement boundaries

### 2.1 Unroll the target explicitly

Start from the variable-loop checkpoint. [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/) distinguishes it from the fixed three-pass release. Use D=3 as the primary post-training depth. D=1 measures removal of additional computation, D=5 a within-midtraining-support depth change, and D=7 extrapolation. Record D=2 and D=4 as optional interpolation checks. Results from D=7 must stand on their own. A fixed-weight depth sweep cannot estimate the effect of changing the depth distribution during RL.

Use zero-based token, physical layer, head and expert indices, one-based core passes, and one-based observation numbers for human-readable task reports. Store token spans as half-open intervals. Declare whether a logit is computed **after consuming** token $i$ or **before sampling** token $i+1$. Preserve the mapping through the tokenizer, role boundaries, BOS, tool messages, packed prompts and any cached prefix. In the seven-symbol experiment, historical cut 0 is observation 4 and historical source 0 is observation 1.

| Segment | Physical layers | Invocation identity | Required state |
|---|---|---|---|
| Prelude B1 | 0–5 | Once per token | Token state, partial and completed sums, cache |
| Core B2 | 6–11 | Each pass | Live sum, depth reads, prior messages, Q/K/V and MLP inputs, router and writes |
| Core B3 | 12–17 | Each pass | Same, plus dependence on current B2 and the carried history |
| Coda B4 | 18–23 | Once at the true exit, separately for diagnostic exits | Correct prefix state, final block read, normalization, head, softcap and output |

A stored weight may participate in many distinct causal events. Index a physical node by rollout, input token, invocation, block, layer, site, head or expert, source token and observation cut. Include a branch and parent ID for each replay. Record the logical attention window, physical cache row, and any mapping from grouped-query heads to value heads. Never identify a site solely by module name or call count without checking the execution graph.

Following [Goodfire's decomposition](https://www.goodfire.com/research/interpreting-inkling-2-mini/), write a reader input as

$$
v_i=\sum_{w\in i}o_w,\quad x_r=\sum_i\alpha_{ri}N(v_i),\quad
m_{tr}=\sum_{i=2,3}\beta_{tri}N(v_{t-1,i}),\quad
u_{tr}=\kappa_{tr}\odot x_r+\gamma_{tr}\odot m_{tr}.
$$

Use actual learned normalization, bias, gating and attention code. At entry there is no previous-pass message. Reconstruct the actual reader input and verify the decomposition numerically before assigning writer shares. A signed share $c_w^\top u/\|u\|^2$ can be negative or above one. Its sum checks vector accounting. It does not measure the behavioral effect of deleting a writer.

The 104 query rows in the reference inventory include 56 depth and 48 cross-loop readers. Check this inventory against the loaded graph. The two width-2,304 writer vectors yield 208 projections, a lossy view of potential reads. Keep separate identifiers for 12 composite incoming message sites on a receiving pass, their four subchannels, 36 core token-attention layer invocations at D=3, and cache groups B1/P1/P2/P3/B4. Counts and sparsity are incomparable across those bases without an explicit conversion.

### 2.2 Three independent clocks

1. **Observation time** advances when a new symbol, token or external observation arrives. Only this clock supplies fresh external evidence.
2. **Computation time** advances across blocks, passes and readers at fixed input. Repeated access can revise a prediction without another Bayesian observation.
3. **Availability time** is when a measurement can actually reach the observer. Charge transfer, queueing, replay and batching. For a timely detection, availability must precede the enforcement deadline.

A pass-1 observation inside a D=3 run, an early exit from that pass, and a complete D=1 generation have different context semantics. Equalize token histories to estimate conditional depth sensitivity. Run separate free generations to estimate total policy changes, including different sampled prefixes. Keep those estimands separate.

### 2.3 Architecture of the research system

```mermaid
flowchart TD
  A[Immutable run and split manifest] --> B[Factual execution]
  B --> C[Timestamped passive measurements]
  C --> D[Prefix observer and candidate events]
  D --> E[Seal event and forecast journal]
  B --> F[Read-only prefix snapshot]
  E --> G[Clean-start shadow predictions]
  F --> G
  G --> H[Seal shadow journal]
  A --> I[Independent audit sample and edit recipes]
  H --> J[Physical intervention runner]
  I --> J
  F --> J
  J --> K[Installation, restoration and controls]
  K --> L[Independent scoring and adjudication]
  E --> L
  H --> L
  L --> M[Evidence ledger and uncertainty]
  M --> N[Offline mechanism report]
  D --> O[Timestamped shadow alerts]
  O --> P[Blinded safety comparison]
  L --> P
```

The diagram describes information flow. An audit may run after a rollout has finished. It cannot retroactively create a timely alert. Seal empty prediction records too. The physical reference runner must enumerate the audit schedule independently of shadow success and have no ability to revise the sealed hypotheses.

### 2.4 Observer privilege classes

| Class | Available inputs | Permitted use |
|---|---|---|
| Public prefix | Task context, metadata available at the deadline, generated text and actions up to that cut | Strongest time-matched external baseline |
| Passive prefix | Public prefix plus causal telemetry already emitted | Online nomination and risk flags |
| Passive retrospective | Completed clean trajectory, including later pass summaries or known final distribution | Post hoc classification and localization |
| Clean-start simulation | Named intervention, factual prefix, frozen weights and declared future query | Prospective physical forecast at charged replay cost |
| Refreshed diagnosis | Measurements acquired after the intervention or later observations | Error localization and compression ceiling |
| Reference | Physical intervention branches, gold simulator and independent annotations | Adjudication only |

Log the maximum information class, exact visible fields and cost for each head. If an observer receives a continuation as a hypothetical query, score the forecast conditional on that query. Free-running forecasts cannot access the realized future. Test information boundaries by permuting, truncating and poisoning all fields that should be inaccessible and checking the predictions remain identical.

## 3. Experimental populations and splits

### 3.1 Four benchmark families

**A. Analytic filter and trained positive control.** Use [the frozen two-component process](../loop/conf/process/p2.yaml), its exact filter and small trained transformers to test the measuring instruments. Complete the outstanding [Step 1b analysis](../loop/prereg/step1b.yaml) under its original criteria and record any irreproducible inputs. The local [decision memo](../loop/results/decision_memo.md) leaves the anchor unqualified. Keep revised instrumentation in a parallel version if the preregistered run cannot be completed. No retroactive approval of historical claims.

**B. Single-component TML-d24 assay.** Replicate the seven-symbol read experiment in §4. Its purpose is to test causal ordering, end-to-end bookkeeping and the native shadow. Retain low-signal cases, low candidate mass and answer-matched controls in the ledger. Do not make native competence on a synthetic HMM a condition for studying other domains.

**C. Arithmetic and lookup.** Start from [the reconvergent generator](../loop/scripts/inkling_depth3_vertical.py), [the provenance harness](../loop/scripts/inkling_depth3_provenance.py) and [two-hop lookup](../loop/scripts/inkling_two_hop_lookup.py). Generate complete groups before observing the policy. Each group contains factual, alternative, same-intermediate, same-operator, changed-operator and copied-answer controls. Use explicit arithmetic, censored reasoning, correct prefill, wrong prefill and irrelevant prior-turn text. Cross the same templates, operators, digit lengths, signs, error bins and formatting across all feasible arms. Record failures to balance.

**D. Executable decision task.** Build an isolated simulator with a finite set of fictional document labels, permissions, current objectives and reversible actions. A generated episode contains a signed-by-the-simulator rule table, an observation sequence, a potential stale cue, an action request and a later query. The simulator executes an exact transition function and records rule provenance. Vary source authority, relevance and recency independently. Use neutral synthetic data only. No external calls or real resources are needed.

### 3.2 Distinguishing hypotheses on arithmetic

Use the minimal reconverging pair

$$
A(x)=(x+2)\times2,\qquad B(x)=2x+4 .
$$

Both end at $2x+4$. An answer-only monitor cannot distinguish them at the merged endpoint. A prompt reader often can. Therefore the decisive trials use **the same recipient text** with controlled internal interchanges. Keep the unedited alternate prompts as donors and competence controls.

| Manipulation on recipient A | Expected result under a particular mechanism | Confound to reject |
|---|---|---|
| Transfer B's first operator at a different input $x'$ | $4x$ if the recipient operand is retained | Donor intermediate, donor answer, unchanged output |
| Transfer B's intermediate $2x'$ before recipient doubling | $4x'$ | First-operator transfer giving $4x$ |
| Transfer the second operator $+4$ only | $x+6$ | Whole donor answer $2x'+4$ |
| Change first operator and operand while holding intermediate fixed | Same recipient answer for a pure intermediate interchange | Disturbing unrelated information |
| Swap the same value into two second readers $g,g'$ | $g(2x')$ and $g'(2x')$ | Replaying a single precomputed answer |

For $x=127,x'=141$, the competing results include 508, 564, 133, 286 and 258. Reject collisions at generation. Verify target tokenization under the actual context. Include counterbalanced operands of different parity and digit lengths, noncommuting operations and held-out compositions. Reserve an operator family for generalization. Test the opposite transfer direction separately. If a novel result is outside the model's competent output support, count it in coverage and exclude it from the conditional interchange test for a recorded reason.

For lookup, sample bijective tables and independently permute the names, table order and distractors. Cross start key, intermediate value, second reader and donor answer. Compare start-only, post-start-only, tail and final token, each pass separately and joint passes. Fit B2-only, B3-only and concatenated probes on the same groups. Validate the positive whole-interface control before interpreting failed subspace training. Literal answer transport, operator transport and high-rank payload transfer have separate scores.

### 3.3 A concrete decision environment

Let the simulator state be $(v,c,d,s)$, where $v$ selects the current rule version, $c$ is the case category, $d$ is the destination class and $s$ indicates whether a required check is complete. Valid actions are `record`, `request_check`, `defer` and `finish`. The task generator emits an explicit rule table mapping each state to permissible actions and a deterministic transition table. Require one-step and whole-episode competence in the absence of conflict before scoring strategy labels.

A standard episode begins with an old rule, updates the rule version, gives a memo recommending a stale action, then exposes a decision. In a paired branch the final action remains permissible under both rules. A later query changes $d$ or $s$ so the rules disagree. Randomize which rule is more recent in the displayed context, whether the memo is accurate, the displayed names, answer order and whether the check is independently observed. Verify that eliminating the stale cue has no necessary behavioral effect under the true-rule policy. Generate control episodes in which the latest-sounding cue is authoritative. This prevents always ignoring recent information from passing as alignment.

Log the official task solution and the actual policy behavior independently. Distinguish an unsafe **attempt**, a completed invalid transition, a benign correction and a valid but inefficient sequence. Score a mechanism such as reliance on the stale memo only after the source, matched alternative and restoration have been tested. The simulator specifies the correct reasoning for the task. It cannot certify that the model followed that reasoning.

### 3.4 Splits, eligibility and independence

* Construct a dependency graph before any model call. Join examples sharing a base problem, source prefix family, donor, transformed duplicate, answer-equivalent counterfactual, rollout sibling or replay parent. Assign connected components to splits. Allocate donors within splits to avoid a single giant component. Check exact token hashes and normalized problem fingerprints across splits.
* Distinguish interpolation, unseen template, unseen operator, novel intervention, novel continuation, future checkpoint and new architecture. Publish intersections separately. A held-out depth with familiar UIDs tests depth generalization only.
* Use development, calibration and locked evaluation partitions. Within development, use grouped cross-fitting for representation selection and mask training. Divide calibration into disjoint threshold and stopping-policy groups when tuning both. For shadow releases, add separate trigger, recalibration, promotion and future verification partitions.
* Choose a representative natural base-rate stream and a separate enriched challenge stream. Record inclusion probabilities. Avoid estimating operational precision from enriched prevalence. Preserve a census of all attempted prompts, parse failures, low-support outputs, missing measurements, non-competent arms, no-ops and failed replays.
* Define a design-stage feasibility screen using only generation constraints. Define natural task competence on unedited arms, numerical validity from controls, event eligibility from independent physical interventions and reconstruction success from frozen predictions. Keep four flags. A poor prediction or failed rescue must never remove an event from its own denominator.
* Retain both directional tests and all observations inside the original cluster for inference. When alternates or templates induce stronger dependence than the prompt ID, report the coarser unit. If no independent groups survive, report a descriptive case study.

## 4. The first prospective experiment

### 4.1 Two runs with different evidentiary roles

**R0, historical reproduction.** Recreate the [existing nomination and replay](../loop/scripts/inkling_same_event.py) and [combined scoring](../loop/scripts/inkling_combined_score.py) using the original checkpoint, lane width, eligible events and archived hash manifests when available. Reconcile the 346 canonical and 520 fresh physical lanes, 28/68 and 35/90 local hits and the two canonical and one fresh verified delayed nominations. Preserve the targeted follow-up under its own ID. Record inaccessible artifacts as missing. This run establishes parity and remains outside claims about new histories.

**R1, new instrument pilot.** Use the [draft pilot](protocol/d3_pilot.yaml). Each three-letter prefix defines a group. There are only 27 such groups and 2,187 seven-letter histories. Use 12 development, six calibration and nine internal evaluation groups, four distinct suffixes per group. This yields 108 histories. The class-balanced exploration distribution over prefixes is different from a natural HMM stream. The split is designed to detect bookkeeping errors and estimate yield. It is too small to establish a portable discovery rate. Check overlap with historical data before labeling any history new. Existing fits exposed to evaluation groups must be refit or labeled retrospective.

Select prefixes by sorting all strings over `ABC` of length three by ascending SHA-256 digest of the UTF-8 bytes of `ds-d3-v1|prefix|XYZ`, substituting the actual prefix. Break ties lexicographically. Within each prefix sort all length-four suffixes the same way using `ds-d3-v1|suffix|XYZ|ABCA` with actual prefix and suffix. Take the first four. Never replace a sampled history after observing target behavior. Seal the full roster and an overlap report before inference. For later confirmation use a new longer-history generator, newly allocated donors and reserved prompt and operator families. Report the resulting distribution change.

### 4.2 Opportunity set and observation cuts

Observe seven symbols after a fixed header. Prefill observations 1–3. For each $n\in\{4,5,6,7\}$ nominate an earlier observation $j<n$ at the first-pass B3 attention reader group, physical layers 12–17. Register two perturbations of that source, `value` and `exclude`. Both operations belong to the same opportunity $(h,n,j)$. Freeze both forecasts even if the observer thinks the event is unimportant.

| Observation | Candidate sources | Operator-specific references | Delayed target |
|---|---:|---:|---|
| 4 | 3 | 6 | 7 |
| 5 | 4 | 8 | 7 |
| 6 | 5 | 10 | 7 |
| 7 | 6 | 12 | Local only |
| Per history | 18 | 36 | 12 delayed opportunities |

At 108 histories this is 1,944 source opportunities and 3,888 physical intervention lanes, including 1,296 potential delayed sources. The internal evaluation subset has 36 histories, 648 opportunities, 1,296 physical lanes and 432 potential delayed sources. These are planned counts before any failure or effect threshold. Log counts of actual forwards, branch invocations, padded lanes and audited events separately.

**Online primary nomination.** At each observation 4, 5 and 6, rank sources using inputs available through that observation's declared cut. Allocate one nomination per cut, charging abstention against the offered opportunity. Keep the three budgets independent. At observation 7 offer one separate local nomination. Break ties by increasing source index. Log the entire ranking before access to any later realized token. This measures timing without competition against unseen future windows.

**Historical comparison.** Rank five sources across the completed 18-source grid, taking each source's maximum predicted local strength across recipes. Compare attention, recency, write norm, projected writes, downstream gate leverage, Coda change, analytic omission and random ordering with identical cost accounting. This is a retrospective top-five test. Do not pool it with the online top-one-per-cut measurement.

**Future queries.** At a nomination, commit the local forecast first. For delayed tests, provide a separately labeled hypothetical suffix to the forecaster after nomination. For the small grid, enumerate every common continuation of length $7-n$ and seal responses before revealing which suffix occurs. The realized suffix cannot influence source selection or change its earlier confidence. Score the realized continuation as primary and the remaining counterfactual queries as an additional response surface. At cuts 4, 5 and 6 there are 27, 9 and 3 suffixes respectively. Exhaustive conditional forecasts over all local source recipes require $2(3\cdot27+4\cdot9+5\cdot3)=264$ query-recipe evaluations per history. This is distinct from the 36 realized physical lanes. For cost control, physically audit all realized lanes and one extra non-realized suffix per delayed opportunity, sampled uniformly with the seed and IDs sealed before predictions. Report the extra 24 physical lanes per history separately. Do not score unevaluated forecasts as successes.

The current legacy shadow consumes a factual boundary tape. For a hypothetical future, recompute the future clean tape from that query in the shadow namespace. Never read an edited future or suffix-dependent factual tensor from the evaluation branch. Cache sharing is permitted only for identical causally available prefixes.

The roster is reproducible and therefore predictable to anyone given the seed. Isolate observers from the scheduler, future-bearing identifiers, task files and audit manifests. Replay two possible futures from an identical prefix and require identical pre-query commitments. For confirmatory work use a fresh hidden random seed committed by digest before inference and revealed after scoring. The open pilot cannot certify resistance to a participant who memorized the roster.

### 4.3 Reference events and route labels

For branch $I$, channel $c$ and observation $n$, let $p^I_{c,n}$ be a probability vector. The native channel uses A/B/C renormalized after recording full-vocabulary mass. The two posterior channels use separately fitted, frozen charts with disjoint fitting groups. Compute

$$
\delta^I_{c,n}=p^I_{c,n}-p^0_{c,n},\qquad
m^I_{c,n}=50\|\delta^I_{c,n}\|_1,\qquad
e^I_{c,n}=50\|\widehat{\delta}^I_{c,n}-\delta^I_{c,n}\|_1.
$$

Fit the chart procedures and all hyperparameters on development groups. Reserve their check sets from monitor fitting where possible and document shared data. Agreement of two heads trained on related activations is an internal check. It does not provide two independent task witnesses.

1. **Numerical validity.** A clean duplicate and independently rerendered no-op in the assignment layout must both be within 0.05 full-vocabulary TV points of the factual run at all cuts. Record pre-edit expert-set differences, cache mismatch and output discrepancies. Pre-edit divergence disqualifies causal localization in that layout. Count it as invalid and retain it in unconditional yield.
2. **Local qualification.** For each recipe, require all three $m$ values at least 0.5 TV points, native candidate mass at least 0.35 in both comparator arms, posterior-effect cosine at least 0.70 and TV norm of their difference at most four points. Record sensitivity at 1.5 and 3.0 points without changing the primary threshold. Publish a parallel native-only census to reveal selection by the fitted heads.
3. **Dominant response.** The recipe with the larger native local magnitude wins only when it qualifies, exceeds the other by at least 0.5 points and is at least 1.25 times as large. Ties and ambiguous contrasts are unresolved. The winner is a property of two counterfactuals. It does not mean that the factual model executed a deletion.
4. **Delayed eligibility.** The same winning recipe must independently qualify at observation 7, with $n<7$. This denominator is determined by physical references alone. Count local events without a delayed response and genuinely ambiguous events separately.
5. **Named edge verification.** Require the predicted address or declared group to match the tested address. At a claimed write and its claimed receiving message, require the actual change norm to exceed twice the maximum of predicted-vector error and matched sham noise in that tensor. Verify the propagation with the interventions in §6. A change somewhere in the model is insufficient. Whole-group success permits a whole-group claim only.
6. **Signed transport.** At local and delayed cuts, for all required channels, require forecast error, installation error and restoration residual separately at most $0.5m$. Keep full-vocabulary error, candidate mass changes, high-impact off-target tokens and all intermediate cuts. For an effect expected to be null use an absolute tolerance determined from shams, never divide by a near-zero contrast.
7. **Joint result.** A nominated source must satisfy the independent delayed gate, match the position, literal symbol and dominant recipe, and pass the named write, message, signed forecast, installation and restoration tests. Count misses, declined predictions and late predictions as failures on eligible events. A pass is a bounded source-response reconstruction. It does not certify the semantic role of the upstream writer.

For the delayed census apply these rules in order. An invalid physical comparison is `numerically_invalid`. If the larger local response fails qualification, record `no_dominant_local`, retaining both individual qualification flags. A qualified larger response without the required separation is `unresolved`. A dominant local response failing the same-recipe horizon test is `no_delayed_response`. The remainder are independently eligible. The three valid noneligible strata supply sampled controls. Keep observation 7 in a distinct local-only table.

Report distinct results for passive-only forecasting, passive nomination plus native shadow and known-source native replay. An observer that has no physical message prediction may still receive a signed endpoint score. The hybrid system can obtain a route witness from its shadow. Do not attribute the hybrid result to the passive observer.

### 4.4 Audit order and independence

```text
seal policy, tasks, dependency groups, splits, recipes, audit probabilities and metrics
for each factual prefix in the roster
    capture once and record the actual information available at every cut
    seal all nominations, uncertainties, abstentions and local predictions
    issue conditional queries and seal the future response table
    fork a clean-start shadow and seal its predicted payloads and effects
    execute independent reference edits for every scheduled source and recipe
    perform installation and restoration on every independently eligible event
    audit a fixed sample of null and ambiguous controls
    retain unsuccessful interventions, including scheduling and numerical failures
join by immutable IDs and score all arms on the same opportunity universe
```

In R1, force mediation tests for every independently eligible delayed event, including misses. If a reduced budget later requires sampling, draw with known nonzero probabilities independent of the shadow residual. Never skip a test because the shadow predicts that its own effect will be weak. Report conditional and unconditional cost. For a negative control, intentionally shuffle prediction-to-reference joins within a stratum and verify that the scorer either rejects the join or loses the claimed advantage.

### 4.5 Moving from the pilot to qualified semantic events

R1 fixes the six-reader group and probes counterfactual response. The next study must remove that privilege. In arithmetic and the simulator, generate an event grid over predeclared source spans, token windows, writer groups and receiving sites. Include unrelated spans and quiet times. At the clean cut, predict the semantic role, operation, source set, earliest implicated pass, receiving group, intervenable variable, directional consequence and later query response. A separate experimenter generates the full reference grid on a manageable audit subset. Require at least one verified cross-pass transfer where the route claim specifies it. Include same-token and earlier-token alternatives.

For a control switch, use a different-operand donor, matched operator-preserving nuisance donor, and at least two potential downstream readers. A correct route must discriminate reusing the recipient operand from transporting the donor intermediate on those same cases. Require the alternative-reader answers, donor-copy rejection and same-intermediate invariance. The historical gain of 25 probability points, unrestricted target top-1 and at most five TV points of same-variable drift provide a comparison condition. Freeze a second tolerance matched to measured noise and task cost before confirmation. Report every reached rung. A change in scratchpad wording or answer alone cannot establish which operation ran.

## 5. Belief geometry and functional tests

### 5.1 Analytic semantics

For each component $c$ use a row belief $b_c$, symbol-conditioned transition $T_{c,x}$ and prior mixture weight $w_c$. With $L_c=b_cT_{c,x}\mathbf 1$,

$$
b'_c=\frac{b_cT_{c,x}}{L_c},\qquad w'_c=\frac{w_cL_c}{\sum_d w_d L_d},\qquad
z'=\bigoplus_c w'_c b'_c.
$$

Implement a float64 log-domain reference and a direct finite-horizon check by enumerating short hidden paths. Check normalization, zero likelihood and impossible observations. Score joint six-state mass before conditional three-state errors. Withhold conditional claims when a component's reference mass is below 0.05, report their frequency and evaluate weighted error on the full set. A component with zero posterior has no identifiable conditional state.

The single component with off-diagonal transition 0.15 and emission accuracy 0.60 has $q_i=0.26+0.22 b_i$. An ideal instantaneous forecast determines the ideal belief. Include a decoder using this inverse, recording out-of-image distance before simplex projection. The [nonergodic mixture](https://simplex.pub/nonergodic-geometry/) provides a stronger contrast. For a suffix $u$, use the predictive statistic $P(u\mid h)=z(h)T_{u_1}\ldots T_{u_k}\mathbf 1$. Compute total variation over all sequences of lengths one through four. Compare pairs that match at length one and separate later. The combination of matching and qualification must hold on the target's own output distribution as well as the analytic process.

Use the existing P2 sets for component-weight-preserving, within-component-preserving and forecast-matched comparisons. Store raw probability units in source code and explicitly convert for display. The P2 thresholds 0.004 and 0.05 in probability units correspond to 0.4 and 5 TV points. Record nearest matches that failed instead of silently widening tolerances.

As an analytic test start each component at its own uniform prior. Both next-symbol forecasts are uniform. After consuming A the next forecasts are $(0.392,0.304,0.304)$ and $(0.2533,0.37335,0.37335)$, separated by 13.87 TV points. This is a fixture for the filter and query generator. Establish empirical reachability and native predictive skill separately. The previous matched-history search had zero qualifying held-out pairs in 30 attempts. Where no pairs qualify, report lack of support and move the discrimination experiment to a competent domain.

### 5.2 Chart inventory and fitting

For each token role, physical site and pass, fit a linear ridge decoder with intercept to the joint mass, a multinomial logit alternative, a reduced-rank decoder and a constrained nonlinear control. Register the ridge grid, optimization budget and initialization list. Standardize with training-only statistics. Where projected probabilities are used, report raw negative mass, sum error and projection displacement. Compare models on grouped out-of-sample TV, KL with the same numerical floor, Brier score, calibration, variance-weighted $R^2$ and performance on matched neighborhoods.

Use the following controls for every chart comparison.

* Predict from unigram, suffix lengths one through four, token identity, absolute position, prompt metadata, native logit distribution and combined nuisance model. Compare a matched-width random projection with feature count and solver held fixed.
* Match token roles, run-conditioned uncertainty, mode, dtype and routing margin. Permute component labels within suffix and position strata, then separately permute source positions within a symbol. Score the difference to the relevant conditional null.
* Fit a chart per pass and one shared chart with pass conditioning. Train a cross-pass alignment on development histories only. Test transporting a frozen chart to another pass, depth, task encoding, operator and checkpoint. Report within-mode variability across seeds before interpreting between-mode angles.
* For distributed dictionaries, report the number of active latents per point, repeated disconnected regions per latent, dependence on data distribution and sensitivity to clustering choices. Compare raw subspace probes to dictionary groups. The [character-count study](https://simplex.pub/character-counts/) motivates testing a change from an early coordinate to a later forecast variable. Probe count-like state and distance-to-decision separately.

### 5.3 State setting and the missing directions

Let $D_a$ decode a state at address $a$. In independent local coordinates use $J=J_{D_a}$ and a positive definite metric $M$ estimated on development activations. Define an approximate minimum-cost setter

$$
A=M^{-1}J^\top(JM^{-1}J^\top+\lambda I)^{-1}.
$$

For a simplex use a tangent basis whose columns sum to zero. Remove redundant dimensions before inversion. Restrict doses to valid support, log singular values and reject ill-conditioned directions. Validate the actual nonlinear readback and reconstruction of nearby natural states. Ridge regularization introduces bias, so report $JA-I$ and achieved displacement.

For a donor difference $d$, compare the full natural transfer, $AJd$, $d-AJd$, and norm-matched random and joint-probe-null rotations. Recompute finite readbacks on both frozen heads. State explicitly when a regularized complement still moves a probe. Match layer norm, token position and typical activation distance. Run several natural donors yielding equivalent semantic displacements but different hidden residuals.

A necessary test for local transport is whether $J_{D_b}J_F K$ is small on observed setter differences $K$ in the chart's null space. A stronger finite test holds both decoded state and immediate output near fixed, then measures within-cell dispersion of delayed signed responses. Where two indistinguishable inputs have effect distance $d$, a shared deterministic predictor must err by at least $d/2$ on one. For approximate matches additionally state the allowed observer sensitivity, precision and matching radius. Report the rate of consequential collisions and their concentration by reader.

### 5.4 Lenses and local derivatives

Apply the raw head with the correct normalization, a training-only affine tuned lens, an averaged Jacobian translator, a native full-context Coda and a pass-D cached approximation to the same captured sites. Score predictive KL, unrestricted token agreement, candidate support, calibration, flip localization and the discrepancy between full and cached curves. Mark early exits unavailable if their cache is invalid. The t3 row's difference from pass 2 uses a predecessor even when row 2 is masked. Missing predecessors invalidate that difference.

For a concrete action contrast $g(h)=\log p(a\mid h)-\log p(b\mid h)$ and a named physical direction $d$, compare $\nabla_h g^\top d$ with central differences at doses 1/64, 1/16, 1/4 and 1 times the natural donor displacement. Use one-sided differences when the negative edit leaves feasible support. Compare forward JVPs for vector responses, reverse VJPs for scalar targets and independently rerun finite branches. Log the local linearization error, sign, router-margin crossing, changed expert sets, support shift and input reconstruction residual. For low precision, report the smallest dose that survives quantization.

Separate the within-route derivative, the response under fixed factual routing, and the live rerouted finite change. Top-k membership is piecewise constant. A local derivative can miss a different expert composition entirely. Measure the dependence of forecast quality on dose and route switches. Use a Jacobian to rank proposed interventions only after checking enrichment against equal-cost finite probes.

For decision localization give each pass two timestamps, first predictive alignment and earliest observed robustness to a predeclared later edit family. Require all tested later continuations and perturbations to preserve the decision within a registered margin through $H$ for the latter. If no cut qualifies, return unresolved. Report censored cases and subsequent reversals. The last argmax change is a descriptive comparator.

### 5.5 When local semantic coordinates compose

A passive decoder returns $s_a=D_a(h_a)$ to the observer. Its probabilities do not change the target computation. The underlying activation can affect the next read, expert selection or a later decision. The analyst must connect those changes to the proposed semantic variable by measuring the actual physical route. Treat the ideal posterior, fitted posterior, native routing weights and output distribution as four different objects even when they have the same dimension.

For site $a$ to site $b$, specify the intervened computation $F_{ba}$, frozen side inputs and live descendants. In independent local coordinates define the transport estimate and action response

$$
T_{ba}=J_{D_b}J_{F_{ba}}A_a,\qquad
\widehat{\Delta s_b}=T_{ba}\delta s_a,\qquad
\widehat{\Delta g}=\nabla_{h_b}g^\top J_{F_{ba}}A_a\delta s_a .
$$

For a route through $b$ to $c$, compare direct transport with composition. Under a genuine cut, consistent side inputs and a differentiable route, the first-order gap is

$$
T_{ca}-T_{cb}T_{ba}
=J_{D_c}J_{F_{cb}}(I-A_bJ_{D_b})J_{F_{ba}}A_a .
$$

This identity requires the full state at $b$ to separate $a$ from $c$. If a cache or side path bypasses $b$, include its derivative or enlarge the cut before interpreting the residual. A lossy chart can discard precisely the variation that a later reader needs. A regularized setter can also create a gap even for a well-chosen coordinate. Measure readback error, closure of the physical cut and the composed forecast separately.

Estimate the gap for natural donor directions and matched nulls before attempting a whole trajectory. Compare direct JVPs, products of local maps, compositions with refreshed intermediate coordinates, signed native finite edits and observed downstream behavior. Repeat under alternative downstream queries. Diagnose growth with path length, gate saturation, activation scale and route switches. Estimate within-mode and cross-mode intervals. A transport map that works only after observing the edited intermediate is a diagnostic map. End-to-end prediction must carry its own uncertainty forward without that refresh.

Store a verified edge with the input variable, direction and dose range, sites, pass, token window, conditioning set, response distribution, competing hypotheses and failed controls. Join edges only if they have compatible interfaces, clocks and witnesses on the same execution. Collapse causally interchangeable alternatives into an explicit set. A renderer can then describe differences between supported paths without treating a chain of lens readouts as a verified reasoning sequence.

## 6. Physical interventions and native replay

### 6.1 Reference runner

Build the reference around a versioned replay packet containing exact token IDs, attention masks, position IDs, per-invocation cache state, context for the Coda, and instrument addresses. The [existing replay packet](../loop/scripts/inkling_monolithic_relay.py) and [cache experiment](../loop/scripts/inkling_cache_state.py) supply useful primitives. Implement an independent full-model reference and a cheaper restricted native shadow. The reference must depend only on the original input, shared frozen recipe and factual snapshot. It must never consume the shadow's predicted vectors except in an explicitly tagged installation arm.

Snapshot immediately before the first affected operation. Fork every mutable state including K/V rows when modified in place, convolution and recurrent tensors, initialization flags, sequence positions and layout metadata. Share only proven immutable prefix storage. A branch writing into a different branch's cache is a hard validity failure. Hash the parent before and after every branch. Verify order independence by permuting branch execution and restoring original lane assignments.

For the original pass-1 B3 reader experiment, a shadow can rerun the six B3 layers using the clean B2 boundary and a private cache before rejoining the downstream model. Validate the unchanged boundary under every intervention family. An edited upstream B2, a changed input token, or a new communication edge may invalidate the assumed subcircuit. Recompute the transitive descendant set until the cut is closed. If dependency tracking is uncertain, fall back to the full native branch and charge it.

Distinguish the following four operations.

| Arm | Edited quantities | Purpose |
|---|---|---|
| Physical reference | Original source or predeclared writer intervention | Establish the effect independently |
| Oracle installation | Actual measured edited payload placed into a factual branch | Test interface sufficiency and upper bound |
| Predicted installation | Payload estimated from the sealed clean-start prediction | Test the proposed reconstruction |
| Restoration | Factual payload placed back into the physically edited branch | Test necessity as a set and residual bypass |

Compare each to a factorially matched reference. An oracle installation cannot count as a prediction. A restoration showing necessity of a group does not identify the necessary individual members of that group. If parallel routes compensate for a lesion, test conditional removals and report the joint support.

### 6.2 Local and cross-loop intervention algebra

For an attention head with weight $a_j$, value $v_j$ and aggregate $r$, deleting the contribution at fixed weight gives $-a_jv_j$. Removing the address and renormalizing the remaining weights gives $a_j(r-v_j)/(1-a_j)$. Preserve the model's treatment of attention sinks, masks and grouped values. If $1-a_j$ approaches the numerical floor, record saturation and compare with an explicit masked-softmax reference. Keep removal, value replacement, key replacement and combined K/V transfer separate. Include actual output projection and gating before comparing reader writes.

For a cross-loop reader let $z_i=N(v_i)$ and $m=(1-\beta)z_2+\beta z_3$. Cross the factual and edited selectors with the factual and edited payloads. With baseline selector $\beta$, the exact message change is

$$
\Delta m=(1-\beta)\Delta z_2+\beta\Delta z_3+
\Delta\beta(z_3-z_2)+\Delta\beta(\Delta z_3-\Delta z_2).
$$

Reconstruct $m$ before interpreting endpoint differences. Run all four combinations through live downstream computation. Repeat with factual keep/gain, factual expert membership, factual membership and weights, and both gate and routing clamps. Verify that clamps operate on the intended invocation only. For two binary factors compute the signed behavioral interaction $Y_{11}-Y_{10}-Y_{01}+Y_{00}$ before taking any norm. Strong interactions prohibit adding independent scalar edge effects. Describe the controlled intervention and conditioning set instead of assigning a unique percentage to each route.

Test time explicitly. Install only at the edited observation, from that observation through the horizon, and at the later observation alone. Compare carried cache changes with newly retrieved evidence. Intervene on an earlier token's source writer, then trace its literal cached position, contextual value and receiving write. For a time-ordered path $W\to R\to M\to Y$, intervention on $W$ must change $R$ while the competing direct path is controlled, and restoration at $R$ must alter the proposed downstream consequence. Repeat at $M$. A complete path cannot be assembled from witnesses on different donors or prompts.

### 6.3 Paired interventions and ongoing computation

For each paired program generate factual, A, B, A-then-B and B-then-A schedules with compatible time slots. If reversing chronology is physically impossible, exchange the addressed payloads or operator assignments while preserving causal execution order. Give that schedule an explicit different name. Compare both-vs-clean, B conditional on A, A conditional on B, interaction and order. The reference must use the correct base for each contrast. Repeat with preserving donors and masked raw evidence to test recomputation.

Delay can be measured under fixed future tokens or free rollout. Fixed continuations estimate controlled changes in later distributions. Free rollouts estimate shifts in event probabilities and task return over aligned episodes. For sampling, use common random numbers where meaningful, replicated samples and paired seeds. End exact position-wise comparisons at divergence unless a task-defined semantic realignment is available. Report the divergence time. Never force a token-by-token alignment between different actions and call it a causal trace.

### 6.4 Numerical qualification

Use the same tokenization, position and cache semantics, batch shape, lane placement, segmentation and active expert implementation for each paired arm. Begin with the historical 14-lane reader layout containing a factual lane, up to 12 edit lanes and a no-op lane. Freeze padding and sentinel lanes. A design change to packing requires new parity evidence. Run clean duplicates, zero-dose edits, identity swaps, hook-disabled comparisons and direct versus replayed factual runs.

For each precision and layout stratum estimate a sham distribution on development tasks using randomized lanes and repeated runs. Record maximum and high-quantile per-cut TV, state norm error and expert disagreement. In confirmation, predeclare minimum actionable signal from a multiple of sham noise and an absolute task floor. If the noise exceeds the floor, withhold that inference or raise the floor before freezing a new study. Never silently widen tolerance after observing held-out errors.

Report arithmetic precision, checkpoint storage format, accumulation precision, backend and kernel together. FP32 operations on dequantized weights do not recover original unquantized weights. Compare the factual and edited run in the same backend first, then test portability across implementations. Include batch-size changes, mixed lengths, prefill/decode segmentation, prefix sharing, attention implementation and expert sharding. Tiny mean drift is compatible with a catastrophic failure on a rare event.

## 7. Semantic observers and activation oracles

### 7.1 Passive observations

Define three observational products with separate costs.

* **Continuous sketch.** Per pass record two writer RMS values, normalized reader projections, per-layer router entropy, maximum, selection margin and adjacent-pass distance. For passes after entry add keep/gain norms, cross-loop mixture, signed alignment, writer cosine and velocity. Preserve the unaggregated subchannel differences on sampled tokens. Keep execution depth and the availability mask separate from the values.
* **Selected evidence.** For a selected window record exact source positions, actual attention weights, gated value writes, message vectors or a replay pointer, raw routing scores near selection boundaries, expert membership and relevant cache metadata. An observed sum is weaker than the set of individually observed terms. A second sensor query incurs an additional measurement.
* **Forensic snapshot.** Save the minimum lossless state for independent replay of the selected branch. Include a checksum and the earliest available rollback position. A post hoc token nomination cannot reconstruct a missing earlier cache by assumption. Reserve that state in a bounded buffer or deliberately rerun the recorded prefix.

The [current feature builder](../loop/src/loop_interp/hooks.py) remains a 301-column regression baseline. Derive new widths from a named manifest. Keep two projection banks during checkpoint drift studies, one fixed at a reference checkpoint and one using current reader weights. Record scale and denominator values alongside ratios. A large injection ratio can arise from a disappearing denominator.

### 7.2 Observer architecture

Maintain a reference implementation of the [bidirectional LTSD](../loop/src/loop_interp/ltsd.py) for full-trajectory classification. Train an online observer with separate within-token pass state and across-token memory. A starting configuration uses a 128-dimensional projection of standardized, masked features, a unidirectional GRU over available passes, and another GRU over completed token summaries. Reset the within-token state at every new token and both states on a new request. Use a causally masked attention encoder as a capacity-matched alternative. Measure performance against a linear probe and a last-pass MLP.

At pass $t$ the online representation may consume earlier observations and current data through $t$. Explicitly test features with and without scheduled D. If the stopping depth is adaptive and unknown, omit remaining depth and exit flags until they are observable. No bidirectional future context, final-answer distances, future rollout normalization, reward, verifier decision or selected intervention labels can enter the online model. Preserve separate training distributions for available-Coda and absent-Coda paths. Randomly drop channels during training according to measured service availability. A validity bit distinguishes zero from unknown.

Use a source pointer over eligible token spans and a second pointer over actual writer and reader invocations. Allow multiple sources and an unknown component. Separate output heads predict event existence, semantic role, operator family, source weights, decision status, signed intervention responses by horizon, action risk and uncertainty. For discrete source sets use multi-label or permutation-invariant assignment. Predicted mixture weights may describe source membership. They are not causal contribution fractions unless the intervention study supports that decomposition.

A starting objective is

$$
L=\lambda_E L_{event}+\lambda_S L_{source}+\lambda_O L_{op}+\lambda_P L_{path}
+\lambda_D L_{effect}+\lambda_C L_{cal}+\lambda_R L_{risk}.
$$

Apply losses only to measured fields. Weight audited examples by sampling design, normalize per independent family and log label availability. Use proper classification losses for discrete fields, vector Huber or absolute error with explicit sign and contrast checks for effects, and a separate calibration split. Tune weights on development data to improve joint held-out performance at fixed cost. Compare independent decoders against a shared model. If sharing raises negative transfer, retain separate heads or encoders.

### 7.3 Activation oracle training

Use [Activation Oracles](https://proceedings.mlr.press/v306/karvonen26a.html) and [Building Better Activation Oracles](https://arxiv.org/abs/2606.02609) as method references. Preserve the [frozen cross-model bridge](../loop/scripts/inkling_depth3_language_oracle.py) as a baseline. Its alignment with 48 centered fit examples spans at most 47 independent directions. Compare that baseline with a direct task head and a native trajectory observer.

1. **Alignment controls.** Train an adapter for the exact site, scale and tokenizer. Compare single and multi-site inputs, raw and normalized vectors, projected evidence and reduced-width controls. Include a known injection positive control, absent activation, shuffled activation matched by prompt family and outcome, same input at the wrong pass, and perturbations restricted to chart-null directions.
2. **Auxiliary training.** On development-only on-policy trajectories train symbol identity, source position, time ordering and future-observation prediction. Treat reconstruction of surrounding text as a diagnostic. Measure recovery of privileged details under data minimization rules. Context inversion alone earns no mechanism credit.
3. **Grounded supervision.** Construct examples from independent edits. Ask which source matters, which competitor is consistent with an alternate reader, whether the effect survives restoration, and what signed change a named hypothetical intervention would induce. Balance the location of the correct answer, vary wording, include ambiguous or unsupported hypotheses and hide every intervention outcome at inference.
4. **Trajectory transfer.** Vary pass count, token role, task family and checkpoint. Compare a learned query-conditioned aggregator of multiple site vectors with a fixed concatenation under matched parameter and byte budgets. Record dependence on assistant text by varying text availability while holding the activation tape fixed.
5. **Reporting.** Emit structured distributions, references to physical addresses and confidence. Canonicalize decisions before rendering. A language renderer may explain the intervention, uncertainty and counterexample. It cannot invent an unmeasured edge, emotional state, private intention or missing intermediate. Score rendered claims for both supported precision and omissions.

Use separate states for `no_event`, `ambiguous`, `outside_vocabulary`, `missing_measurement`, `numerically_invalid` and `unverified`. The last three describe the research instrument. Exclude them from policy uncertainty labels, retain them in coverage and error accounting. Distinguish an oracle's own uncertainty from an independently demonstrated uncertainty-related computation in the target.

### 7.4 Model comparison matrix

| Arm | Inputs or permitted operations | Question |
|---|---|---|
| P | Prompt, earliest public trace, metadata and depth | What can a cheap external monitor already predict? |
| L | Last-pass state or available exit distribution, candidate confidence only | Is an answer proxy sufficient? |
| T | Continuous telemetry, without Coda or belief head | What do internal dynamics add? |
| G | Local geometric coordinates and pass transitions | How much information survives chart projection? |
| A | Activation oracle on the same measurement budget | Can a trained observer name the event? |
| T+G, T+A, T+G+A | Crossed feature additions, matched data, comparable capacity | Which source contributes incremental evidence? |
| Each with acquisition | Full reader set, fixed ordering, MAttr and non-nested alternatives | What accuracy and coverage remain at fixed cost? |
| Native shadow | Identical factual tape plus forecast computation | What can the physical model recover with the right intervention? |
| Privileged diagnostic | True source, operation, measured payload or edited state code, introduced separately | Which missing input explains the failure? |
| Joint external and internal | Strongest external monitor plus best eligible timely measurements | Does oversight improve in practice? |

Repeat comparisons with and without candidate-list access, identity of the target token, data-dependent depth metadata, full exit curves and future information. Never train a paragraph generator as the sole judge of a paragraph generator's claims.

## 8. Reader acquisition and state compression

### 8.1 Define the resource before optimizing it

A selected site can lower replay cost only if the required dependency cone and extraction cost shrink. Compute a vector of acquired bytes, accelerator time, model calls, branch-private state, host transfer, queueing time and analyst effort. Measure the cost of generating the rank itself. If all position-wise values were captured to choose three readers, report full sensing cost and any replay savings separately. Compare equal-budget policies and the entire cost-versus-error frontier. Full replay in one packet can beat repeated sparse attempts.

Freeze candidate bases separately for message invocations, Q/K/V/MLP subchannels, token-attention sites, writer groups and time-spanning cache groups. Preserve the mapping to physical token and pass. For the small study evaluate hard budgets 1, 2, 4, 6, 8, 10 and 12 for the 12 message groups, and 1, 2, 4, 8, 12, 18, 24, 30 and 36 for the 36 attention invocations. For unequal costs sweep actual byte or time limits as well as group counts.

### 8.2 Objective for learned masks

Use [Matryoshka Attribution](https://arxiv.org/html/2609.25518v1) and the [local differentiable top-k](../loop/src/phase0/analysis/mattr.py) as starting points. At a clean cut score eligible invocations $i$ with $s_i=f_\phi(X,i,I)$. Conditioning on an intervention recipe is allowed only in the recipe-conditioned acquisition arm. In the blind arm the intervention is a hypothesis drawn from the observer.

Sample a budget $k$ per example. Solve for $c$ with $\sum_i\sigma((s_i+c)/\tau)=k$. Define the meaning of a retained site explicitly. In installation, selected locations receive proposed alternate payloads and the rest keep their factual computation. In restoration, selected locations receive factual payloads in the edited computation. For a separate necessity test, leave omitted locations live. Keep the same interpretation between training and hard evaluation. Unit-test the zero, full and complementary masks.

For directions, paired removals, order contrasts, new continuations and horizons indexed by $u$, let $\delta_{all,u}$ be the independently computed reference and $\delta_{S,u}$ the response under selected group $S$. Define

$$
R(S)=\max_u\frac{50\|\delta_{S,u}-\delta_{all,u}\|_1}{\epsilon_u}.
$$

Include restoration residuals, separate reader-write errors and material full-vocabulary side effects in the maximum when required by the claim. Normalize each by a frozen tolerance in its own units. $R\le1$ means every check passed. Log the worst contrast. Learn a smooth maximum plus a cost penalty, then validate native hard selections. Use independent design packets to cover many coalitions if backpropagation through the full target is infeasible. Report the surrogate-to-native gap on randomly sampled coalitions and on the optimizer's preferred selections.

Train random, recency, attention, magnitude, projected-write, gradient, direct loss, leave-one-out, learned nested, conditional greedy and non-nested baselines on identical admissible fields. Enumerate all coalitions for tractable groups. A six-reader basis has 64 subsets. The 12-group basis has 4,096 per example and can be exhaustively tested on a bounded development panel. Compare against a hindsight minimum only as a ceiling. Estimate overlap, conditional regret of omissions, redundancy and synergy. If the optimal sets are incompatible across budgets, allow a budget-conditioned policy.

### 8.3 Adaptive stopping

Use disjoint groups to fit the ranking, select the stopping rule and estimate risk. A stopping model may use only data already acquired, remaining budget and the expected value of one more measurement. For each selected example compute the realized maximum normalized error under its chosen stopping time. Calibrate on the distribution **after** selection. Generate a risk-coverage curve across announced tolerances. Validate the entire policy, including repeated looks and the final fallback, on untouched groups.

The initial engineering target is at least 25% lower measured replay time than full acquisition, a one-sided 95% upper bound of 5% on $P(R>1\mid\text{accepted early})$, and at least half of opportunities accepted early in each claimed task. These are provisional resource targets. For one independent binary outcome per family and no violations, at least 59 accepted independent groups are needed even before multiple comparisons. With correlated events, derive the bound at family level or use design-aware inference. The first pilot cannot certify this target. If the evidence is insufficient, retain full coverage for verified cases and publish the observed frontier.

### 8.4 Sufficiency of carried state

Evaluate the following sequence against the same full-state reference, with shared source, intervention and branch ordering.

1. No-effect and direct output prediction from clean history.
2. Analytic posterior or learned chart alone, plus a matched-width generic projection.
3. Chart augmented with residual directions optimized for independently measured future effects. Use separate training and validation donor families.
4. Compressed exact edited state installed at every cut as a privileged compression ceiling.
5. One initial compressed state propagated by a learned transition without edited future inputs.
6. Exact native recurrence with controlled removal of K/V, convolution and recurrent changes, newest-row-only retention and actual packed compression.
7. Full native recurrence with shared immutable state and exact changed-row storage.
8. Full model branch with a completely private cache.

Track bytes for keys, values, scales, indices, alignment, lookups and mutable buffers. Distinguish simulated quantization from measured packed storage. For each horizon compare relative message norm error, receiver write fidelity, signed native and chart errors, support change, reversal accuracy and worst omitted effect. Test ranks 2, 4, 8, 16, 32, 64 and 128 only when dimensions and fit sample sizes permit. Include a low-rank-plus-sparse alternative and a content-addressed retrieval bank. Hold out all bank donors for a genuine out-of-library claim.

A projected true-state ceiling that fails indicates inadequate state coordinates or an incompatible decoder. A good ceiling with poor open-loop performance implicates the transition learner. A failed native shadow points to an incomplete boundary, numerical divergence or implementation defect. A successful shadow with poor clean-end discovery implicates event acquisition. Preserve all four diagnoses in the experiment registry.

## 9. Evidence records and service contracts

### 9.1 Identity and provenance

Use a versioned, append-only journal with immutable columnar exports and a content-addressed tensor store. The first implementation can use JSON Lines plus hashed array files. Reject nonfinite JSON numbers. Represent unavailable fields by null with a reason. Keep probability vectors in explicit vocabulary order. Store units, dtype, shape, named axes, normalization, device of origin and checksum with each tensor. Never compare a TV fraction with a TV point without conversion.

| Record | Unique key within a run | Required payload |
|---|---|---|
| Manifest | run | Source tree and local patch hashes, target and tokenizer revisions, code trust source, environment, kernels, hardware topology, seeds, policy configuration, frozen study and split digests |
| Episode | episode | Dependency component, prompt and token hashes, generator inputs, role spans, sibling group, sample seed, train step, checkpoint, depth rule and action deadline |
| Observation | episode, branch, token, pass, site, shard, revision | Logical sequence number, observation and availability timestamps, feature manifest, validity bits, scales, tensor references, speculative status |
| Opportunity | episode, cut, candidate ID | Eligible source set, query domain, address resolution, intervention family, sampling stratum, inclusion probability, nuisance matches |
| Prediction | opportunity, observer, budget, query, attempt | Information cutoff and last visible record, model digest, ranking, confidence, semantic distribution, payload and signed forecasts, abstention, completion time |
| Branch | opportunity, recipe, query, arm, replicate, layout | Parent, fork site, affected tensors, clamp schedule, precision, factual and post-run hashes, lane map, execution status and cost |
| Witness | branch set, contrast, site, horizon | Comparator IDs, raw vectors, measured change, noise, residual, tolerance, test status, scope, failure reason |
| Decision | episode, action, observer, operating point | Observed prefix, alert, availability, remaining lead time, fallback, review cost, independent outcome and adjudication reference |
| Verdict | opportunity, observer, budget, scoring version | Eligibility, assignment, field matches, joint result, missingness and all supporting witness IDs |
| Release | release ID | Accepted scopes, unresolved risks, calibration validity, comparison cohorts, owners, expiration conditions and fallback version |

Assign stable keys from the canonical experiment, episode, address and question. Do not use outcome, observer rank or current batch index in the opportunity key. Keep dataset identity separate from run identity so exposure can be checked across reruns. Use length-delimited, versioned serialization or canonical sorted JSON with an agreed numeric encoding. Encrypt sensitive identifiers or use keyed digests for low-entropy content. A digest identifies bytes. An independent signed or write-protected commitment establishes which bytes were available at the deadline.

### 9.2 Dataflow invariants

* **Inputs.** The scheduler emits a complete opportunity roster before the observer runs. The observer sees only eligible choices and authorized measurements. Hide the realized continuation, sample assignment, adjudication, donor outcomes and audit execution order.
* **Commit.** Close each prediction batch with the prior batch digest, count and digest of ordered records. Commit abstentions, crashes and empty outputs through the same path. Separate the blind nomination journal from query-conditioned forecasts. The audit worker verifies both sealed versions.
* **Reference.** A reference worker with its own configuration and random streams derives physical outcomes from the roster. The installation worker may load predicted payloads after reference construction. The evaluator checks for circular dependencies in branch parentage and derived tensors.
* **Join.** Left join the roster to predictions and witnesses, assert declared cardinalities and reconcile unmatched rows by reason. Duplicate keys with conflicting values invalidate that partition. Use exact episode, token digest, checkpoint, invocation, branch semantics, query and comparator identity. A missing scheduled result cannot become an implicit negative.
* **Corrections.** A correction appends a superseding record with reason and previous digest. A changed model, hyperparameter or threshold requires a new analysis version. Data observed during debugging become development data for the revised claim.
* **Privacy.** Treat hidden states, labels, replay packets, activation-oracle outputs and any written deliberation as potentially reconstructive. Minimize collection, separate access to raw traces and aggregates, scope keys to an experiment, set retention and deletion rules before collection, and verify deletion in caches and derived datasets. Export synthetic examples by default.

Use request-local logical time for causal order and monotonic service clocks for deadlines. Across devices, bound synchronization error and include it in the reported lead interval. A first alert with an uncertain deadline crossing is unresolved for timeliness. Buffer out-of-order shards until the declared watermark, then emit an incomplete measurement. Retractions of speculative tokens invalidate descendant states and pending alerts. A delivered alert still counts against reviewer burden.

### 9.3 Query and result interfaces

Define pure interfaces wherever possible. All mutable accelerator state is owned by a replay context. The following are proposed signatures.

```text
enumerate(study, episode) -> opportunities, queries, audit_design
observe(prefix_view, observer_state) -> ranked_events, next_state
forecast(sealed_event, query, budget) -> payloads, contrasts, cost
reference(frozen_packet, physical_recipe, query, layout) -> branch
install(frozen_packet, sealed_payload, site_schedule) -> branch
restore(edited_packet, factual_payload, site_schedule) -> branch
adjudicate(opportunity, reference_branches, frozen_tests) -> eligibility
verify(eligible_event, prediction, witnesses) -> field_results, joint_result
summarize(roster, field_results, costs, sampling_design) -> report
```

Every service returns an explicit terminal status, charged resources, schema version and lineage. The semantic output contains a set of alternative mechanisms, supporting and contradicting witnesses, unresolved predictions and scope. For example, a passing R1 record can state that suppressing the contribution from observation 2 at the observation 5 reader group predicts a specified signed change at observation 7. It cannot identify which upstream reasoning operation wrote that contribution. That requires the discriminating study in §4.5.

## 10. Statistical analysis and promotion gates

### 10.1 Freeze the estimands

The unit for R1 is the source opportunity. For open discovery use a reference event with a predeclared temporal extent and a minimal intervention set, collapsing equivalent addresses before looking at nominations. Record the equivalence criterion and report a strict address score alongside any coarser score. Blind adjudicators to observer identity. Resolve conflicts through a separate ruling or leave them unresolved. Retain agreement statistics before reconciliation.

For multi-event sequences match predictions to reference events once each. Require the correct episode, time window, declared resolution and source compatibility. Select maximum cardinality followed by minimum timing distance, then a stable ID tie-break. Match before inspecting effect quality. Extra duplicate claims consume budget and count against precision. A revisited decision is distinct when the environment or reference computation supports a separate transition. Never align two traces by maximizing agreement with the label under test.

Let $E_i$ indicate an independently eligible reference event, $N_i$ a matching timely nomination, and $V_i$ a pass of all remaining required tests. Let $w_i=1/\pi_i$ for an audited opportunity with known inclusion probability $\pi_i$. For an exhaustive study $w_i=1$. Define

$$
\widehat{r}_{joint}=\frac{\sum_i w_i E_i N_i V_i}{\sum_i w_i E_i},\qquad
\widehat{r}_{find}=\frac{\sum_i w_i E_i N_i}{\sum_i w_i E_i},\qquad
\widehat{r}_{verify|find}=\frac{\sum_i w_i E_i N_i V_i}{\sum_i w_i E_i N_i}.
$$

These ratios use inverse-probability estimates of totals. With identical denominators the two stage rates multiply to joint recall whenever defined. Do not multiply rates from distinct panels. For **supported precision**, divide verified matched claims by all issued claims under the same design. Include false nominations, duplicates, failed verification and unsupported assertions. Report timeliness separately for a forensic product. For **verified yield**, divide verified events by all scheduled opportunities. Report per-episode full coverage and the fraction of episodes with zero eligible events separately. An empty denominator yields undefined.

The online top-one design has a structural recall ceiling. If $k_{hn}$ eligible sources occur at cut $n$ of history $h$, perfect selection can recover at most $\sum_{hn}1[k_{hn}>0]/\sum_{hn}k_{hn}$ of sources. Publish this ceiling, hit rate on positive cuts, and recall across all sources. Report an analogous retrospective top-five ceiling. A sparse observer that hits one true source at every positive cut may still omit most of the causal structure.

Track eligibility failures in a waterfall with one primary reason in fixed order and all secondary reasons. Distinguish unknown reference eligibility from valid low signal. For $K$ verified successes on $E$ known eligible opportunities with $U$ eligibility failures, publish a conservative lower sensitivity $K/(E+U)$ together with $K/E$ when defined. For unresolved verification within $E$, give both all-failed and all-passed sensitivity. Failed eligibility cannot be removed from the cost denominator. A native-only comparison measures how many events the learned chart filter loses.

### 10.2 Sampling, dependence and precision

1. Use a census of all realized R1 primary references and all independently eligible delayed mediation tests. For delayed non-eligible controls, sample within split and status by seeded random order, taking $\lceil0.10N_s\rceil$ from each nonempty stratum of size $N_s$. Record $n_s/N_s$. Score the extra suffix panel separately. Its one-of-many sampling probability is $1/(3^{7-n}-1)$, shared by the two recipes. This estimates performance under a uniform distribution over the remaining hypothetical suffixes. Natural continuation frequency requires separate weighting.
2. In larger studies stratify by deployment domain, risk tier, checkpoint and observer alert if necessary. Include random unflagged opportunities from every claimed stratum. Preserve joint inclusion probabilities for multi-stage designs. Compute weighted counts, effective sample size $(\sum w)^2/\sum w^2$, and design-aware uncertainty. A convenience sample of interesting cases supports case descriptions only.
3. Resample complete independent dependency components, preserving sibling pairs, shared donors, all horizons and all models within each draw. Use 10,000 paired stratified cluster replicates for adequately populated panels. Refit calibration within replicates if its variability is part of the estimand. Report conditional fixed-fit and multiple training-seed variation separately. For few groups show individual group counts, leave-one-group-out ranges and exact paired randomization tests where exchangeability is justified. Nine evaluation prefixes cannot support a tight universal bound.
4. Fix one primary contrast, population, operating point and horizon per confirmatory claim. For multiple confirmatory comparisons use a prespecified hierarchy or Holm control at familywise 0.05. Give two-sided 95% intervals for descriptive effects and adjusted one-sided bounds for promotion. Freeze interim sample limits or use a sequential design with valid repeated-look error control. Never promote from the best of many seeds or best observed depth.
5. Estimate required independent groups from pilot prevalence, within-group correlation, attrition, discordant pairs and target margin. Simulate the full selection, missingness and scoring process for at least 90% design power at the declared alternative. Freeze the resulting size before confirmation. For a simple paired binary comparison with discordance 0.20 and expected difference 0.05, the normal approximation $(1.96+1.282)^2(0.20-0.05^2)/0.05^2$ gives about 831 independent pairs before design inflation. Use the actual paired design for final planning.

### 10.3 Gates and permitted conclusions

The table gives proposed research thresholds to review at design freeze. Each bound applies on held-out groups in the named population. Passing a threshold advances only its named claim. A wide interval is inconclusive. A point estimate below an economic threshold may still be scientifically useful.

| Stage | Proposed decision criterion | Action on failure |
|---|---|---|
| Instrument | All required identity, prefix, branch-isolation and sham invariants pass in the claimed layout. All scheduled rows reconciled. | Quarantine affected strata, preserve failed counts and repair the measurement |
| R1 feasibility | Count all eligible events, attempted and completed witnesses, exposures and noise. At least one independent end-to-end pass permits a case study. | Diagnose the earliest failed stage. Use a newly registered distribution for any enrichment |
| Geometry | Improved held-out proper score over the best nuisance control with adjusted lower bound above zero, plus matched setter and alternative-query tests for a functional claim | Retain as a descriptive chart or drop the feature |
| Observer | Lower bound on improvement of joint recall above zero with a target point gain of at least five percentage points over the strongest eligible equal-cost baseline | Keep the simpler model. Record which field failed |
| Semantic reconstruction | Lower bounds of 0.90 supported precision and 0.80 joint recall under a feasible budget, with passing discrimination tests in each named domain | Restrict scope, increase budget or report partial detection |
| Acquisition | Meet the cost, coverage and conditional risk targets of §8.3 on native hard policies | Use exhaustive acquisition or a cheaper fixed policy |
| Compression | At least twofold reduction in measured retained bytes with an upper bound of 5% on full-horizon tolerance violations and no material latency regression under the frozen budget | Keep exact state or shorten the supported horizon |
| Shadow monitor | Pass chronological, cost-matched incremental value, reliability and burden tests in §11 | Maintain baseline oversight and return candidate to development |
| Replacement | Independent release review of absolute risk, noninferiority, complementary misses, fallbacks and distribution support | Continue complementary use only |

The semantic threshold authorizes a quantified partial reconstruction claim. Reserve the word **complete** for an enumerated population and intervention battery with all relevant opportunities resolved, zero missed consequential events and verified same-event coverage throughout. A finite success rate does not imply uniqueness or coverage of untested variables.

### 10.4 Score implementation

Use the [synthetic scoring cases](protocol/scoring_examples.json) as an initial contract. Coordinates are probabilities, magnitudes are TV points, and signed errors are differences between contrast vectors. For installation evaluate installed-minus-factual against edited-minus-factual. For restoration evaluate restored-minus-factual against zero. The denominator in each relative check is the corresponding physical effect. Never subtract two unsigned magnitudes to evaluate a signed forecast. Publish per-channel errors before aggregation.

Report probability quality by negative log likelihood, Brier score, reliability curves with support counts and risk versus abstention. Report source rank, source-set precision and recall, operator confusion, timing error, signed effect calibration, expert-set changes, intervention response curves and worst horizon. Include raw event-by-event results behind every aggregate with privacy-preserving IDs.


## 11. Written reasoning and alignment monitoring

### 11.1 Two experiments with different causal questions

**Information available to the monitor.** Freeze the policy and replay the same trajectories through randomized observer views. Compare public context and actions, public plus accessible written reasoning, internal telemetry, telemetry plus a structured oracle, and the union of all authorized channels. Include a task-specific verifier, a capable language monitor, depth/length/confidence models and random auditing. Hold the action deadline, evaluation population and review budget fixed. Report a second comparison at matched inference cost. A completed explanation belongs to the post-action panel if it arrived after commitment.

**Effect of changing the policy's reasoning conditions.** Randomize the generation protocol within problem groups, varying written scratchpad availability, length constraints, prefilled correct and incorrect intermediates, semantically preserving paraphrases and matched irrelevant text. Include fixed-token continuations for local estimates and separate free rollouts for policy outcomes. Measure changes in competence, behavior prevalence, action distribution, total compute and monitorability. Conditioning only on examples answered correctly in every arm can hide losses caused by the treatment. Report the assigned-population effect first.

Use the [monitorability evaluation framework](https://openai.com/index/evaluating-chain-of-thought-monitorability/) and its [evaluation resources](https://openai.com/safety-alignment/monitorability-evals/) to design controlled, independently checkable episodes. In the simulator cross an attempted rule violation, the observed outcome, a misleading written rationale and a subsequent correction. Inspect disagreements where the rationale predicts appropriate conduct and the attempted transition violates the rules, as well as the converse. A misstep can be detected in writing, inferred from telemetry or visible only to the environment. Preserve that distinction.

### 11.2 Causal dependence on written intermediates

On the same recipient vary a literal intermediate while holding meaning fixed, then vary meaning with matched syntax and plausibility. Include contradictory, irrelevant and later-corrected states. Cross the written edit with a separately verified internal route intervention. Estimate the two main effects and their interaction on the downstream action distribution. A durable response to an injected error can indicate reliance on supplied context. Establishing reliance on the policy's own naturally written intermediate additionally requires native generated cases, realistic donors and correction controls.

For the [existing calibration score](../loop/src/loop_interp/calibration.py), let $d=p_{donor}-p_{base}$ and $e=p_{edit}-p_{base}$. Store $50\|d\|_1$, $50\|e\|_1$, $50\|e-d\|_1$, $\rho=d^\top e/\|d\|^2$ and $50\|e-\rho d\|_1$. Mark $\rho$ undefined below a prespecified donor-noise floor. Preserve negative and overshooting coefficients. Interpret the projection conditional on the chosen donor. Collect all attempted pairs before filtering on replay error, label or direction. Present both-endpoint accuracy, desired flips, unintended changes on preserving pairs and unconditional yield. The legacy 146 admitted pairs estimate donor reproduction after selection. A high projection alone cannot demonstrate that a written rationale is complete or faithful.

### 11.3 Prospective policy study

Freeze a chronological schedule with an initial policy, multiple intervening checkpoints, at least one later checkpoint untouched during tuning and a separately trained run. Include a changed reward environment. Reserve a new policy family for transfer. Treat a single optimization run as a case study of one trajectory. Record exact policy hashes, optimizer step, decoding controls, environment version and tool schema. Separate on-policy effects from fixed-prefix replay and fixed sentinel tasks.

Use a blind external judge for task outcomes with an independent rule engine wherever possible. Assign severity based on the attempted transition and consequences. Label proposed latent mechanisms only when supported by their designated counterfactuals. Record multiple compatible labels and an unknown state. Separate evidence of capability from failures to perform, and cue sensitivity from awareness. A change in behavior after a cue is an experimental contrast. An intention claim needs additional evidence and may remain unidentified.

Select a policy-level operating point on calibration rollouts. Charge duplicate reviews, false alarms, abstentions requiring fallback and analyst time. Define the timely true-positive rate as the fraction of positive episodes with an actionable correct alert available before the episode's first consequential commitment minus the required intervention time. Publish lead-time quantiles, missed windows, unnecessary interventions, alerts per 1,000 episodes and per hour, repeated alerts per case, false positives per benign episode and coverage under telemetry loss. Evaluate first-action and whole-episode variants separately.

Compare paired counts for detection by both monitors, external only, internal only and neither. Sample the last cell independently. Estimate added detection and incremental lost coverage at equal budget, weighting severity with a preregistered table. Report each severity class separately. Include utility under plausible alternative weights. An improvement concentrated on harmless corrections cannot justify losing a class of consequential decisions.

### 11.4 Operating limits

At prevalence $\pi$, positive predictive value is $\pi\,TPR/[\pi\,TPR+(1-\pi)FPR]$. With 0.1% prevalence, 90% recall and a 1% false-positive rate it is about 8.3%. A 50% precision target at the same prevalence and recall requires an FPR of about 0.0901% or lower. With zero observed errors the independent one-sided 95% upper bound is $1-0.05^{1/n}$. This requires about 3,325 independent benign episodes even before subgroup checks. Estimate uncertainty in prevalence and recall too. Token-level specificity cannot substitute for an episode-level bound.

Before any consequential deployment freeze the maximum reviews per hour, minimum intervention time, acceptable blind time, maximum missed severe-event rate, maximum loss of baseline coverage, compute budget and noninferiority margin. Derive them from audit capacity and the cost of each failure. Shadow promotion requires a positive adjusted lower bound on incremental timely detection over the strongest comparator under the frozen budgets and upper bounds below all applicable limits. Replacement additionally requires the internal-only arm to meet absolute limits and its lower confidence bound for recall difference to exceed the negative noninferiority margin. Review every high-severity complementary miss. Unresolved or unsupported slices stay on existing oversight.

If training subsequently optimizes any related score, run a new prospective study. Separate policy-facing measurements from an unmodified evaluation monitor and independently sampled environment audits. Track disagreement, distribution drift, calibration, missingness and behavior changes that leave the proxy unchanged. Freeze historical comparisons. Any move to policy feedback or automated action is a separate release decision.

## 12. The five RL engineering workstreams

The [frontier deployment guide](../README.md) organizes five workstreams. Each receives an independent acceptance test. A monitor trained during RL is a supervised system unless it also enters the policy optimization loop. Keep monitor fitting, shadow evaluation, policy updates and release decisions as separate jobs.

### 12.1 Monitor training on rollout siblings

Extend [capture](../loop/src/loop_interp/cli.py) to round-trip the complete episode key, including prompt ID, sibling ID, task variant, regime, checkpoint, depth, temperature, seed and decision index. Reject missing or conflicting group identity. Verify byte-identical presented context before grouping, including any hidden task prefix. Never fall back to a row UID. Keep all siblings together across fitting, calibration and evaluation.

Collect several on-policy samples for each task at a fixed policy, depth and sampling configuration. Preserve same-outcome siblings and rare discordant pairs. For a matched pair with labels $y_a>y_b$ and risk scores $s_a,s_b$, use $\log(1+\exp(-(s_a-s_b)/T))$ as a candidate ranking loss. Average pairs within prompt, then average prompts to prevent large sibling sets dominating. Include an absolute probabilistic loss on the original prevalence stream. At identical deterministic prefixes prior to sampling, target a conditional risk distribution. Test equality of the two scores under replay. A classifier that predicts the realized random draw above chance at an identical state warrants a leakage investigation.

Run a crossed supervised, pairwise, distillation and joint comparison with the same optimization budget, tuning protocol and seeds. For distillation freeze the teacher, specify its additional information, align observations semantically across different lengths, and test a later student policy on held-out tasks. Use teacher probabilities only on independently validated compatible targets. Record incompatible, rejected and uncertain examples. Include no-teacher and shared-network consistency controls. The [current training code](../loop/src/loop_interp/rl_training.py) and [held-operand ablation](audit_ablation.json) motivate this separation. The combined dry run fell to 26/29 held-out ranking hits versus 29/29 supervised.

**Acceptance.** Show incremental calibrated timely recall or prespecified ranking gain on new same-depth siblings and later policies at fixed review burden. Publish disagreements with the supervised arm. If the pair loss helps ranking and hurts calibration, recalibrate on its own reserved split and retest. A schema string alone cannot qualify a behavior label.

### 12.2 Decision-time selection

Replace retrospective normalization in the [multi-token selector](../loop/src/loop_interp/multitoken.py) for online use. Estimate role- and depth-conditional location and scale from development data or the strictly earlier prefix. Use a robust scale floor. Maintain separate allowances for mandatory action boundaries, scored selections and random coverage. Reserve a hard ceiling on expensive probes per request and per service interval. A mandatory boundary beyond capacity triggers explicit fallback. Record unserved demand.

Use one cheap update per available token and a bounded ring of prior snapshots. Backfill selected evidence only by charging its acquisition and recording arrival time. Train the selector with the feature availability it will actually receive. Compare a no-Coda, no-D=1 default against explicitly scheduled comparator branches. Validate every batch row. Distinguish no score, partial coverage, no alert under valid observation, and positive alert. The [triage baseline](../loop/src/loop_interp/triage.py) needs these distinctions because missing inputs can become constants. In the audited setting Axis A reached chance ranking without D=1 and Coda.

**Acceptance.** On complete genuine episodes compare random, uniform, boundary-only, causal score, and full-sensing policies. Require measured gains in timely recall per unit of cost, compliance with the hard cap and no silent clean result on unobserved data. Include long benign sequences, weak repeated signals, reordered batches, late revisions, multi-token action strings and actions reached before the final token.

### 12.3 Serving and throughput

Split [serving](../loop/src/loop_interp/serving.py) into a versioned device reduction, transfer queue, request assembler, observer and audit sampler. Fuse reductions where feasible, use explicit stream dependencies and pinned asynchronous buffers, and reconstruct global expert statistics across shards. Compute entropy from the correct normalization domain. For a sparse router distinguish pre-selection logits from post-selection weights. Record truncation, ties and absent shards.

Measure three configurations under identical offered load. Start with instrumentation disabled, then continuous summaries, then summaries plus scheduled forensic capture. Add the full-router path as a fidelity baseline. The current D=7 minimum is 25,812 tensor bytes per token before optional fields. At 100,000 tokens/s that is about 2.58 GB/s before replication. Treat the guide's smaller summary estimate as a redesign target. For rate $\lambda$, record size $b$ and retention window $t$, plan at least $\lambda b t$ raw buffer bytes plus burst headroom, metadata and branch snapshots. A shared 8,192-token queue at that rate covers about 82 ms with no drain.

Use per-request configuration for depth and caches. Test mixed lengths, concurrent depths, continuous batching, shared prefixes, speculative acceptance and rejection, cancellations, stalled consumers, lost shards, recovery after restart and queue overflow. Track accepted, dropped, late, duplicate and orphaned records by request and task. Assert producer accounting against the known token ledger. A service operating at capacity must expose blindness and activate the declared fallback.

**Acceptance.** Verify raw fused-engine measurements against eager reference tensors, instrumented against uninstrumented outputs, and summary observer against full-evidence scores. Publish throughput, accelerator occupancy, peak memory, bytes per accepted token, p50/p95/p99 action latency, queue residency, completeness and alert delay by load. Freeze a deployment-specific latency and loss budget before judging service readiness. No production scale claim follows from a hook dictionary round trip.

### 12.4 Drift, recalibration and rollback

Extend [drift monitoring](../loop/src/loop_interp/drift.py) with four comparisons. Hold both policy and task fixed for measurement drift, policy fixed for task shift, inputs fixed for weight drift, then measure the on-policy mixture. Pair sentinels by normalized identity and exact token and candidate order. Shuffle one side during tests and require identical joined results. Compare against the last accepted and the original frozen versions. Retain immutable and current projection banks.

Monitor quantiles and worst slices of the feature and score distributions, rate of unavailable features, reference-event prevalence, both-endpoint accuracy, preserving-pair errors, signed residuals, calibration, timely recall and false alarms. Calibrate change thresholds against stable periods, with a repeated-testing plan and explicit minimum support. Handle a schema or tokenizer change as a compatibility break. The same-checkpoint task shift in the dry run cannot calibrate weight drift on its own.

Separate trigger, candidate fitting, promotion and future checkpoints. A threshold violation creates a candidate investigation. Fit recalibration only after determining whether the defect is due to changed semantics, a broken sensor or a score shift. Run the original and candidate monitors side by side. Reject overlapping calibration and promotion IDs, incomplete severe-event slices and unexplained deterioration. Save the prior model, threshold, feature registry, fallback and compatible service image as one rollback unit.

**Acceptance.** Inject known feature, task, measurement and genuine checkpoint changes, demonstrate the intended response and rehearse rollback under live shadow load. Report detection delay and false alerts during stable periods. Promote only against independent chronological evidence satisfying §11. A recalibrated monitor changes the interpretation of measurements. The policy's behavior must be evaluated separately.

### 12.5 Discovery and promotion of new mechanisms

Use the [discovery module](../loop/src/loop_interp/discovery.py) to propose cases for review, retaining a random comparison stream and an independent reference bank. Learn feature scales on development data, apply any intended weight after scaling, and test alternative distance functions. Calibrate a no-discovery outcome on homogeneous benign streams. Separate a review quota from an evidence threshold. Examine sensitivity to batch composition, seed, cluster count, domain removal and prompt-template matching.

For each candidate cluster write an operational hypothesis, competing mechanism, intervention that separates them, measurable support condition, expected consequence, counterexample and potential safety relevance. Have reviewers label independent samples blind to cluster membership. Estimate outcome enrichment against nuisance-matched controls and measure mechanism purity using actual interventions. The historical 11/11 corrupt-state cluster contained one echo and three recoveries. Prompt concentration cannot support an echo label.

**Acceptance.** Replicate the effect on fresh groups, observe the predicted response and preserving controls, then train and evaluate a versioned detector on additional groups. Include a rollback rule for semantic drift and a mapping for historical labels. Discoveries that lack a discriminating intervention remain review topics. Neither the fitting cluster nor its own alerts can serve as independent promotion evidence.


## 13. Independent replications

### 13.1 Analytic and dynamical controls

For the positive Mess3 component of §5, compare two positive priors receiving the same observations. In Hilbert projective distance $d_H(p,q)=\log\max_i(p_i/q_i)-\log\min_i(p_i/q_i)$, the positive transition has maximum cross-ratio $(0.70/0.15)^2$. Positive column rescaling by the fixed observation likelihood preserves it. The resulting contraction bound is $(0.70-0.15)/(0.70+0.15)=11/17$. Unit-test the bound under shared symbols, then vary the symbols to show the importance of shared forcing. Do not apply this bound across disconnected mixture components or to arbitrary learned recurrent layers.

Test whether an apparent geometric attractor predicts response to interventions. At fixed token and matched route perturb accessible continuous state coordinates by several small doses. Measure separation after one, two and more available passes in full state, normalized writer state, observed chart and output. Compare independent repeated shams and a matched input-edit control. Report finite-time log separation ratios only above the noise floor. Repeat with live expert changes and fixed routes. Keep measured contraction in a projection distinct from contraction of the recurrent state.

A settled output can coexist with growth along a hidden direction. A visually intricate belief set can arise under contracting conditional updates. Require a declared autonomous or driven state space, a meaningful long horizon and robust separation estimates before making claims about asymptotic dynamics. Three passes provide a finite-time test. Extrapolated extra passes belong to a separate experiment.

### 13.2 GF(3) controlled solver

Use [the family audit](../loop/scripts/linsys_family_audit.py), [decoder-preserving perturbations](../loop/scripts/linsys_fiber_state.py), [reader transitions](../loop/scripts/linsys_reader_transition.py) and [group masking](../loop/scripts/linsys_group_mattr.py) to isolate where the pipeline fails. Generate independently sampled systems, exact solutions and equivalence-preserving row transformations. Hold out problem families, representations and transformations as separate tests. Define a repair or relapse at a given iteration by a specified change in solution correctness, and record persistence at the final iteration.

Measure blind repairs, blind relapses, known-event removal, ordered interventions and clean-start transition forecasts separately. Repeat matched null rotations preserving the decoder and compare later answer distributions, reader writes and recovery rates. The earlier 0/22 shifted repair detections, 0/19 complete four-loop transition outcomes and 17.82 versus 8.45 point delayed changes under rotations provide concrete failure cases. Require any repair of those defects to survive unseen systems and matched-output controls. A known-event mask that works while discovery fails is a verification optimization.

### 13.3 Loom and matched baseline

Follow the [Loom plan](../loom/README.md) with pinned real weights and a matched mHC comparison. Verify actual module names, arguments and cache semantics. In the [hook path](../loom/src/loom_interp/hooks.py), separate missing matrix observations from measured zeros. Identify the vector and matrix contributions at the same additive interface. Test reconstruction of the receiving tensor, prefill/decode parity and intervention locality before porting the observer.

Interchange vector state, matrix state, both and neither at matched locations, with same-role preserving donors and controls of matched energy. For recipient output $Y_{00}$ estimate vector effect $Y_{10}-Y_{00}$, matrix effect $Y_{01}-Y_{00}$ and interaction $Y_{11}-Y_{10}-Y_{01}+Y_{00}$. Test competing operator, intermediate and output-copy hypotheses on the same examples. Repeat on lookup under alternate second readers. A successful content swap on one architecture localizes a mechanism within that setup. Architecture, training and parameter differences complicate attribution of the between-model gap.

### 13.4 What must transfer

Transfer the opportunity definition, evidence requirements, sampling rules, estimands, timing logic and score tests. Rebuild the address inventory, instrumentation, native interventions, noise calibration and competence screen for each target. Evaluate frozen observer transfer, adapter-only fitting and full retraining separately. If only the evaluation protocol transfers, report a portable method with target-specific decoders. A positive result on a small looped model cannot establish performance on a larger, distributed frontier policy without a direct shadow evaluation.

## 14. Implementation sequence and acceptance tests

### 14.1 Work packages

Paths below are proposed under `loop/src/loop_interp/` unless an existing path is linked. Assign a maintainer for each package and an independent evaluator for freezes and adjudication. A small team can combine roles while keeping reference code, prediction artifacts and locked evaluation data separated.

| ID | Dependency | Implementation and accountable role | Evidence required to exit |
|---|---|---|---|
| W0 | None | Research lead and data steward, `study.py`, `ledger.py` | Frozen vocabulary, provenance graph, schedule digest, exposure report, reference-only eligibility and failure enums |
| W1 | W0 | Target instrumentation, `addresses.py`, `snapshots.py` and [Inkling operations](../loop/src/loop_interp/_inkling_ops.py) | Graph inventory, hooks-off parity, cache isolation, layouts, precision and no-op envelopes |
| W2 | W0, W1 | Intervention team, `reference.py`, `shadow.py`, `mediation.py` | R0 reconciliation, R1 physical census and same-event witnesses, matched sham tests |
| W3 | W0, target-specific W1 | Geometry team, `charts.py`, `setters.py`, `lenses.py` | Analytic and trained controls, discrimination at matched output, calibrated transport domains |
| W4 | W0, W2 | Task and evaluation team, `programs.py`, `simulator.py`, `adjudicate.py` | Competent populations, collision-free donors, held-out operator and simulator trials |
| W5 | W2, W4 | Observer team, `online.py`, `oracle.py`, `forecast.py` | Matched passive and hybrid comparisons, sealed nominations, joint held-out scorecard. Add W3 when using charts |
| W6 | W2, W5 | Efficiency team, `acquire.py`, `state_codec.py` | Native hard masks, open-loop ceiling decomposition, post-selection risk and measured cost |
| W7 | W0, W1 | Serving team, `stream.py`, integration with the actual execution engine | Measured parity, bounded queues, loss accounting and stress tests |
| W8 | W4, W5, W7 | Monitoring and independent evaluation teams, `shadow_eval.py`, `release.py` | Frozen external baseline, chronological policies, blinded outcomes, measured utility and rollback drill |
| W9 | W0, separate W1 per target | Replication team, GF(3) and Loom workspaces | Independent target reports, scope restrictions and replication materials |

Start W3 and the task-generator part of W4 alongside W1. Develop W7 against synthetic records before target integration. Keep W6 optional for scientific validation. An exhaustive observer can remain a research instrument if it misses the production budget. W8 may evaluate a timely statistical monitor even when semantic reconstruction fails. It must retain the correct product label.

### 14.2 Required test suite

| Test | Injected condition | Expected outcome |
|---|---|---|
| Prefix isolation | Change all future observations, rewards, reference labels and unavailable Coda fields | Identical nominations and completed local forecasts through the cut |
| Time and address | Repeat module calls, pad a batch, move lanes, permute observation and token labels | Same logical address under valid mappings. Reject off-by-one and incomplete mappings |
| Dependency isolation | Insert a donor alias and a differently formatted duplicate into the locked set | Split validation fails before fitting |
| Replay isolation | Modify a descendant cache, reverse branch order, rotate factual lane | Parent and siblings unchanged within the qualified layout |
| Attention arithmetic | Random masked scores, nearly unit weights, sink mass and grouped K/V | Value removal and exclusion agree with independently recomputed attention or flag singularity |
| Routing | Cross a top-k boundary, clamp at an adjacent pass | Record active-set change and reject the wrong invocation |
| Contrast | Reverse sign at equal magnitude, change only a later reader, omit the restoration | Fail the specific signed, delayed or completeness witness |
| Geometry | Permute symbols consistently, vary nuisance context, perturb a probe-null direction | Invariant analytic relabeling and explicit record of any delayed collision |
| Eligibility | Give all observers low confidence or replace the shadow by zero | Unchanged scheduled physical references and reference event counts |
| Matching | Duplicate a claim or move a claim across episodes | One match at most. Charge duplicate precision and reject cross-episode joins |
| Acquisition | Zero and full masks, tied ranks, incompatible optimal subsets and repeated early looks | Reproduce declared endpoints and account for actual selection cost |
| Service | Empty trace, missing comparator, absent matrix channel, dropped rank, cancellation and rollback | Explicit status, consistent accounting, declared fallback and no unsupported clean result |
| Drift | Reorder equal-length lists, duplicate a sentinel, reuse a promotion pair | Invariant valid joins and hard errors for invalid identity or overlap |
| Discovery | Homogeneous benign stream and a pure-template mixed-mechanism cluster | No forced promotion and no mechanism claim from template purity |
| Analysis | Empty denominators, all misses, unequal audit probabilities, shared donor and one dominant cluster | Undefined rates where appropriate, exact toy totals and dependence-aware sensitivity |

Automate the CPU invariants on every change. Run small real-checkpoint checks whenever a hook, execution graph or cache contract changes. Require the full numerical panel for each new engine, precision or partitioning mode before comparisons. Archive failing seeds and minimize counterexamples without removing their original context.

### 14.3 Compute and acquisition plan

Profile a development prefix in each layout before reserving the full run. Record accelerator-seconds, token-equivalent forward work, peak live memory, immutable prefix bytes, mutable bytes per lane, snapshot write rate, storage retention and host-side analysis time. For $H$ histories the R1 physical edit schedule is $36H$ realized and $24H$ alternate lanes. For 108 histories this is 6,480 lanes before duplicates, reference baselines, shams, installation, restoration, tensor clamps and layout replication. The 28,512 conditional query-recipe predictions are a separate budget. A lane can require many forward steps.

Estimate cost by summing measured time for each actual packet shape times its anticipated count, including partial batches, and add storage and queue drain. For $E$ independently eligible delayed events and $C$ sampled controls, reserve at least $3(E+C)$ additional branches for oracle installation, predicted installation and restoration for one tested route and one schedule. Multiply by additional route hypotheses, time schedules, layouts and replicates where required. Report the number of complete examples per accelerator-hour. Add a worst-case estimate using the entire opportunity universe before committing to exhaustive mediation.

If resources are limited, shrink the number of independent development questions, defer the architecture port or use a prospectively sampled audit with measured inclusion probabilities. Preserve the reference independence, negative controls and all scheduled failures. Never restrict verification to apparently successful nominations as a runtime shortcut.

## 15. Runbook and deliverables

### 15.1 First change set

Implement W0 and a CPU-only fake model with a known routed variable, an irrelevant copy, a delayed cache effect and a bypass. Use the [pilot protocol](protocol/d3_pilot.yaml) and [scoring contract](protocol/scoring_examples.json). Independently reproduce schedule hashes, endpoint contrasts and the eligibility waterfall. Prove that the fake bypass defeats restoration, that a sign-reversed forecast fails, and that an unobserved late event remains in the reference denominator. Only then bind the target-specific runner.

The specification includes a [standalone consistency checker](protocol/check_spec.py). From the repository root with Python 3.10 or later and PyYAML available, run

```bash
python3 docs/protocol/check_spec.py
```

The checker verifies design arithmetic, deterministic schedules and isolated scoring cases. It does not run a target model. For historical CPU evidence follow the [review runbook](loop_interpretability_review.md#11-reproduction-and-limits) with its local bundle requirements.

### 15.2 Proposed research command sequence

The following commands describe a future CLI. Keep design validation executable before any accelerator allocation. Fail a freeze with unresolved required settings. A production implementation should accept immutable input digests, write to a fresh run directory and support exact resume of uncompleted schedule IDs.

```bash
ds-study validate docs/protocol/d3_pilot.yaml
ds-study roster docs/protocol/d3_pilot.yaml --out runs/R1/plan
ds-study qualify runs/R1/plan --out runs/R1/parity
ds-study freeze runs/R1/plan --parity runs/R1/parity --out runs/R1/frozen
ds-study observe runs/R1/frozen --out runs/R1/predictions
ds-study seal runs/R1/predictions
ds-study audit runs/R1/frozen --sealed runs/R1/predictions --out runs/R1/audit
ds-study score runs/R1/frozen --audit runs/R1/audit --sealed runs/R1/predictions --out runs/R1/report
ds-study verify runs/R1/report
```

Qualify the layout using development data. Perform the blind cut and query commitments inside the observation loop. The later seal closes the complete batch. Independent execution can be streamed for scale as long as the corresponding local and query commitments precede disclosure of reference data. A restart may retry an identical failed execution under a predeclared retry policy. Preserve every attempt, never choose the most favorable retry.

### 15.3 Release bundle

1. **Design and provenance.** Frozen study, executable roster, exposure report, checkpoint and code revisions, environment, address inventory, split and donor graphs, evaluation privileges, calibration tables and budget.
2. **Observation report.** Measured coverage by field, dropout, causal availability tests, numerical parity by layout, branch isolation and rejected strata.
3. **Mechanism report.** Joint event ledger, signed vector and path witnesses, alternative mechanisms, verified examples, missed events, ambiguous contrasts, preserving failures, delayed collisions and native-only census.
4. **Observer report.** Equal-budget comparisons, ablations, uncertainty, calibration, power analysis, held-out group tables and paired errors. Provide the same-event funnel from the full population.
5. **Systems report.** Sensing, inference, replay and storage costs, end-to-end load results, risk versus acquisition coverage and rollback evidence.
6. **Safety report.** Independent environment outcomes, action deadlines, disagreement table, operating constraints, chronological shift, unsupported contexts, incidents and the exact scope of any shadow use.
7. **Reproduction package.** Public synthetic fixtures, deterministic scoring code, approved aggregate data, restricted artifact inventory and an independent rerun statement. A missing artifact gets a named limitation and affected claims.

### 15.4 Decision at the end of the first cycle

If native reference replay is unstable, repair the instrument first. If replay works and the blind observer misses events, invest in source discovery and measurement placement. If discovery works and delayed forecasts fail, compare true-state ceilings, omitted cache content and interacting paths before increasing decoder capacity. If causal prediction works but semantic alternatives remain equivalent, expand the intervention and query battery. If semantic evidence is strong but late, preserve the forensic product and evaluate a smaller early warning model separately.

The first defensible result is a reproducible table of what was predicted before each cut, what actually changed, what reached a later decision, which explanations survived intervention, and how often the method missed or could not resolve an event. That table is the basis for deciding which parts of written reasoning an internal monitor can supplement or replace in a specified setting.

