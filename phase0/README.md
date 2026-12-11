# Phase 0 on one GPU: belief geometry, clean operators and transport

Implementation of `../belief_geometry_clean_operators_transport.md` (the spec). Every model is trained from scratch on
synthetic processes with exact Bayes ground truth (Steps 1–4), plus a language bridge on Qwen3-8B (Step 5).

## Environment

```bash
uv sync                      # locked environment (uv.lock); Python 3.12, torch 2.15 (CUDA 13.2), TransformerLens 3.9
uv run pytest -q             # filter, hook, determinism/stacking and bridge tests
```

Determinism flags live in `src/phase0/determinism.py` and are imported by `phase0/__init__.py`.

## Run order

| Step | Command | Output |
|---|---|---|
| 0 data | `uv run python scripts/step0_build_data.py` | `conf/process/p3g.yaml` (frozen), `data/<process>_<hash>/`, `results/step0/` |
| 1 train | `uv run python scripts/train.py anchor` · `anchor_tl` | `runs/step1/` |
| gate | `uv run python scripts/check_determinism.py --cell L1_attn` | `results/step2/determinism_check.json` |
| 2 train | `uv run python scripts/train.py q2` | `runs/step2/` |
| 3 train | `scripts/train.py q1_pilot`, `q1`, `q1_dropout` | `runs/step3_pilot/`, `runs/step3/` |
| 1 analysis | `uv run python scripts/step1_analysis.py --phase all` | `results/step1/report.md` |
| 2 analysis | `uv run python scripts/step2_analysis.py --phase all` | `results/step2/report.md` |
| 3 analysis | `step3_analysis.py --phase pilot` → `--phase worker` (×N) → `--phase lineage` → `--phase report` | `results/step3/report.md` |
| 4 analysis | `uv run python scripts/step4_analysis.py --phase all` | `results/step4/report.md` |
| 5 | `uv run python scripts/step5_bridge.py --phase all` (needs the whole GPU) | `results/step5/report.md` |
| memo | `uv run python scripts/decision_memo.py` | `results/decision_memo.md` |
| follow-ups | `bash scripts/followup_queue.sh` (resumable, stages strictly serial): unimodality v4 re-score, Step 5 follow-up (oracle positive control), train-to-plateau (`--group step3_plateau`, warm-started from the 30k runs) + re-analysis, reports | `results/step3/unimodality_v4/`, `results/step5/followup/`, `results/step3_plateau/`, `results/followup_report.md` |

Training is seed-stacked (`torch.func.stack_module_state` + `vmap`, `src/phase0/model/batched.py`), resumable
(`runs/.../resume.pt`), and every run, dataset and report writes a row to `registry/runs.parquet`
(`src/phase0/registry.py`). Preregistrations are in `prereg/stepN.yaml`; every change after freezing is in
`prereg/deviations.yaml`.

## Layout

```
conf/        hydra configs (process/, model/, train/)
src/phase0/  processes/ (mess3, filter, sets, p3g_search, datasets, bridge_text)
             model/ (transformer with named hook sites, hooks, batched, linear)
             train/ (loop, schedule, checkpoints, tl_anchor)
             capture/full.py (ephemeral fp16 shards, massive-activation scan)
             analysis/ (targets, readouts, accounting, operators, interchange, relp, mattr, tuning,
                        squeeze_stats, patch_grid, units, common, oracle)
scripts/     one entry point per step
tests/       pytest suites
prereg/      frozen preregistrations + deviations log
results/     Parquet tables, figures and reports by step; decision_memo.md
registry/    runs.parquet
```

`data/`, `runs/` and `scratch/` are regenerated artefacts and are not tracked.

## Variable-loop Inkling audit

Run from this directory with the existing project interpreter. The audit targets
`thinkingmachines/TML-d24-varloop-research`. The research checkpoint saw passes 1–5 in
midtraining and 3 in post-training. Budgets 6–10 test extrapolation. The fixed three-pass
Inkling 2 Mini is a separate release. The native checkpoint is about 20 GB and its model
card specifies at least 32 GB GPU or unified memory for its supported setup. Transformers 5.24.1
normally expands the expert banks on load. For a 24 GB CUDA card, pass
`--packed-snapshot /path/to/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/COMMIT`
to the capture command. This uses the same published weights and materializes selected BF16 expert
matrices on demand. The loader checks a real routed expert from each projection in every layer against
the Transformers converter. The masked backward pass recomputes expert activations.
The project lock now selects Transformers 5.24.1.
Mask training also needs a backend
with gradients through the selected readers. [Research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)

```bash
.venv/bin/python -m pytest -q tests/test_inkling.py
.venv/bin/python scripts/inkling_audit.py --prepare-only --groups 32 --out runs/inkling_inputs
.venv/bin/python -c 'from transformers import Inkling2LoopForConditionalGeneration'
.venv/bin/python scripts/inkling_audit.py --groups 32 --out runs/inkling_capture
.venv/bin/python scripts/inkling_report.py runs/inkling_capture --out results/inkling_depths
.venv/bin/python scripts/inkling_mess3.py runs/inkling_capture --out results/inkling_batched_beliefs
.venv/bin/python scripts/inkling_hops.py runs/inkling_capture --out runs/inkling_capture/hop_controls.jsonl
.venv/bin/python scripts/inkling_hops.py runs/inkling_capture --transfer-groups 8 --out runs/inkling_capture/hop_transfer.jsonl
.venv/bin/python scripts/inkling_edges.py runs/inkling_capture --objective first_link --read-pass 6 --out runs/inkling_capture/first_link.jsonl
.venv/bin/python scripts/inkling_edges.py runs/inkling_capture --objective endpoint --read-pass 6 --out runs/inkling_capture/endpoint.jsonl
.venv/bin/python scripts/inkling_basin.py runs/inkling_capture --writer 5 --derivatives --out runs/inkling_capture/slice.jsonl
.venv/bin/python scripts/inkling_oracle.py runs/inkling_capture --out runs/inkling_capture/oracle.jsonl
```

Use a fresh output directory for each capture. The case generator takes one Mess3 history and one
lookup graph per group, with base, same-endpoint and changed-endpoint lookup versions. All versions
of a graph stay in the same split. The local lookup task uses 16 candidate letters and a common
prompt template. The default 32 groups give eight held-out graphs, suitable for a pilot.
Increase independent groups, vary hop counts and test new prompt templates before estimating monitor coverage.
The default lookup format is bare completion. Use `--lookup-format chat` to apply the released chat
template at zero reasoning effort and prefill the assistant's answer with “The final letter is”.
The two formats can yield quite different behavior on the same graphs.

Each frozen-prefix forward uses the full context without KV caching. The stored summaries describe
the final prompt token. Raw and pass-3-trained low-rank affine lenses read each core block. The
coda is the model's own final block executed at the selected depth. The HF path reuses the full-context
block writes and actual coda masks from the ten-pass run. Every example checks its depth-3 scores against
an independent forward and its depth-10 scores against the original output. An architecture test checks
all eight budgets against independent forwards. The greedy rollout is a separate continuation
at that budget. `gate_stats` axes are receiver pass (starting at 2), layer, Q/K/V/MLP,
keep/message gain, and signed mean/RMS across features. `routing` holds the corresponding normalized
block weights. Runs use replay from the original tokens for interventions.

The depth report uses graph-level resampling for the accuracy difference from depth 3, counts
endpoint corrections and regressions relative to 3, and reports unrestricted accuracy, candidate mass
and forced-choice accuracy. Lookup perplexity scores only the labelled next answer token in the full
vocabulary. The Mess3 figure connects the exact and decoded posterior for each held-out history.
The filter posterior stays fixed across passes on a frozen prefix.

The first-link objective tests whether keeping a subset of clean reader messages preserves a frozen
linear decoder's score margin under same-answer donor corruption. These decoder scores are uncalibrated.
The endpoint objective uses the actual coda margin on answer-changing donors. Each mask unit is a whole
Q/K/V/MLP message at one layer and receiver pass. The directional derivative is local to that intervention.
For the highest ranked reader, route-only, content-only and combined swaps separate block selection from
the two normalized block values. The combined reconstruction must match the recorded donor message.
A basin file contains finite-horizon choices and separations for a slice through one block write.
With `--derivatives`, it also records a projected one-pass Jacobian for perturbations of both
previous block messages at the final position, alongside symmetric finite differences at three scales.

The oracle command runs after Inkling capture, with only the pinned Step 5 Qwen3-8B oracle loaded.
It fits a label-free ridge map from the two pass-3 block outputs to native Qwen residuals on the same
training prompts. On held-out graphs it queries the fixed oracle using one pass at a time. Conditions
include the question alone, solving the prompt, native Qwen activations, swaps within same-endpoint pairs,
aligned Inkling activations and the patched recipient. The cross-model alignment is experimental.
A weak native control makes a negative transfer result ambiguous. A successful transfer still needs the
writer intervention to support a claim about which route Inkling used.

To reproduce the reported pilot, the bare capture used `--groups 4 --seed 42 --hops 4
--rollout-groups 1 --rollout-tokens 2`. The paired chat capture used `--groups 4 --seed 42
--hops 4 --lookup-format chat --rollout-tokens 0`. Use the same pinned packed snapshot for both.
The first-link mask used the chat capture with `--read-pass 6 --steps 12`. The finite slice
used the chat capture with `--group 0 --writer 7 --resolution 3 --radius .03 --derivatives`.
The hop control uses independent full forwards. Its optional `--transfer-groups 8 --transfer-seed 981`
mode generates fresh same-endpoint graph pairs and transfers the one-hop donor-minus-base difference
at the last position of block 3 on pass 8. Each one- and four-hop recipient gets an exact identity
replay and a random perturbation matched in L2 norm. The outcome is the donor-minus-base first-letter
logit margin at pass 10.

The [trained-checkpoint pilot and technical assessment](results/inkling_varloop_pilot/report.md)
and [larger Mess3 evaluation](results/inkling_mess3_varloop/scores.json) include the observed controls.

### Three-pass CoT comparison

The [three-pass reconstruction report](results/inkling_cot3/report.md) compares blind route predictions,
native thinking-channel text and controlled cross-loop edits on the pinned research checkpoint.
The graph and Mess3 tasks each have a reference answer derived independently of the model.
The graph rollout records all 48 layer invocations at each generated position. The Mess3 run
tests a trained posterior readout, reader masks and the frozen activation oracle on the same histories.
The event annotations in the graph scorer refer to the four recorded greedy transcripts.

Run from `phase0` with the existing environment and a completed capture manifest pointing to the local
packed checkpoint. Use fresh destination paths when reproducing runs.

```bash
.venv/bin/python scripts/inkling_cot.py runs/inkling_chat_pilot/manifest.json runs/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_readout.py train_features runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_readout.py probe runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_readout.py oracle runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_score.py events runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_score.py score runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_patch.py runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_belief.py capture runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_belief.py oracle runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_score.py trajectory runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_score.py figure runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_complete.py runs/inkling_cot3_new results/inkling_cot3_new
.venv/bin/python scripts/inkling_cot_fork.py runs/inkling_cot3_new results/inkling_cot3_new/prefill_forks.jsonl
```

### Independent two-pass belief interventions

`scripts/inkling_two_pass.py` fits structured probability readouts directly on the research
checkpoint's activations and then learns a mask over the 48 reader messages on pass 2.
Each prefill uses a singleton forward. Held-out prompts also get a separate three-pass forward.
The Mess3 prompt asks for the runner-up. MAttr's objective is the model's own three-letter
response distribution. Random–Random–XOR pairs share the last two observations and the exact
next-bit marginal. Their two-bit futures differ. Its mask uses the trained future decoder,
and the behavioral check reconstructs the model's two-bit joint distribution from the logits
on both forced first-bit branches of an edited cache. The candidate-restricted probabilities
and unrestricted token masses are recorded separately.

```bash
.venv/bin/python scripts/inkling_two_pass.py mess3 runs/inkling_chat_pilot/manifest.json results/two_pass_new --transfer-pairs 4
.venv/bin/python scripts/inkling_two_pass.py rrxor runs/inkling_chat_pilot/manifest.json results/two_pass_new --pair-limit 8 --transfer-pairs 8
.venv/bin/python scripts/inkling_two_pass_report.py mess3 results/two_pass_new
.venv/bin/python scripts/inkling_two_pass_report.py rrxor results/two_pass_new
```

The Random–Random–XOR pilot limit selects both directions of one held-out pair for each
two-bit suffix. All 24 held-out histories contribute to its observational readout evaluation.
Use a new output directory when repeating either task. The existing checkpoint manifest points
to the pinned snapshot on this machine.

### Chain reconstruction at passes 3–10

The seeded audit mixes concise Mess3 comparisons with stage-specific graph routes.
It compares unrestricted four-token rollouts, guided four-slot transcripts, a prefill
activation oracle, and a causal-predecessor oracle for each slot. Exact reference
states label the task independently of the emitted trace. The intervention stages
fit a pass-3 reader ranking using native logits, then replay the same reader bank at
budgets 3, 5, 7 and 10. The Mess3 extension forces the same actual new observation
through each cached replay and evaluates the posterior and native next-symbol
distribution. All commands use the existing project environment.

```bash
.venv/bin/python scripts/inkling_parity.py runs/inkling_chat_pilot/manifest.json results/parity_new
.venv/bin/python scripts/inkling_parity.py runs/inkling_chat_pilot/manifest.json results/parity_new --stage mask
.venv/bin/python scripts/inkling_parity_belief.py runs/inkling_chat_pilot/manifest.json results/parity_new
.venv/bin/python scripts/inkling_parity_native.py runs/inkling_chat_pilot/manifest.json results/parity_new
.venv/bin/python scripts/inkling_parity_report.py results/parity_new
```

Use a new destination for a fresh run. The mask stage reuses the fitted heads' training
features, so run the capture stage first. The guided trace allows only the three valid
answer tokens. The unrestricted trace is capped at four output tokens and may contain
formatting or prose. The [3–10-pass report](results/inkling_parity_3to10/report.md)
records the distinction and the causal controls.

### Verified belief setting and transport

The next Mess3 experiment separates changing the proposed writer belief from carrying it through the
next observation. It uses a design decoder and a disjoint verification decoder, edits both pass-2
block writes, forks the same replay with each new symbol A/B/C, and reuses the pass-3 MAttr ranking for
reader restoration controls.

```bash
.venv/bin/python scripts/inkling_belief_transport.py runs/inkling_chat_pilot/manifest.json results/inkling_parity_3to10/common_evidence.jsonl results/belief_transport_new
.venv/bin/python scripts/inkling_belief_transport_report.py results/belief_transport_new
```

If the initial pairs fail verification, the screen mode uses the frozen heads to search untouched
writer states. It excludes the previous mask's fitting examples and chooses eligible pairs before
executing any continuation.

```bash
.venv/bin/python scripts/inkling_belief_transport.py runs/inkling_chat_pilot/manifest.json results/inkling_parity_3to10/common_evidence.jsonl results/belief_transport_screen --screen-from results/belief_transport_new/heads.pt --depths 3 10
```

### Pass-3 reader trace

The reader trace reuses the screened belief-transport pairs and the frozen pass-2 verifier.
It fits independent clean-history readouts at each pass-3 reader and write, checks the raw
routed messages against the donor, and records the actual gated and normalized sublayer
inputs. The replays compare direct observation masking, a nearby-context mask, donor
observation keys and values, and clean payload restoration. A separate replay swaps only
the cached observation keys and values to distinguish prompt-time and continuation effects.

```bash
.venv/bin/python scripts/inkling_reader_trace.py runs/inkling_chat_pilot/manifest.json results/inkling_belief_transport results/inkling_reader_trace_new
.venv/bin/python scripts/inkling_reader_trace.py runs/inkling_chat_pilot/manifest.json results/inkling_belief_transport results/inkling_reader_trace_new --cache-scope
.venv/bin/python scripts/inkling_reader_trace_report.py results/inkling_reader_trace_new
```

The input transport directory contains `heads.pt`, `transport.jsonl`, and
`screened/transport.jsonl`. The [pass-3 report](results/inkling_reader_trace/report.md)
records the reader measurements, paired controls, and native forecast prediction errors.

### Post-gate semantic validation

The [semantic validation experiment](results/inkling_semantic_validation/report.md) uses the
same cached checkpoint and reader heads. It swaps the first pass-3 value reader's normalized
belief direction and its norm-matched complement. The lookup corpus independently qualifies
same-answer and changed-answer graph pairs before replaying learned and control reader masks.
The native-activation monitor fits on separate graph instances and predicts the later change
in the model's candidate distribution from pass-3 observations.

```bash
.venv/bin/python scripts/inkling_semantic_edit.py runs/inkling_chat_pilot/manifest.json results/inkling_belief_transport results/inkling_reader_trace results/semantic_validation_new
.venv/bin/python scripts/inkling_semantic_lookup.py runs/inkling_chat_pilot/manifest.json results/semantic_validation_new --groups 32 --steps 18
.venv/bin/python scripts/inkling_semantic_lookup.py runs/inkling_chat_pilot/manifest.json results/semantic_validation_new --expand-heldout
.venv/bin/python scripts/inkling_semantic_oracle.py results/semantic_validation_new
.venv/bin/python scripts/inkling_semantic_report.py results/semantic_validation_new
```

### Held-out mode and bit interchange

The [mode-and-bit report](results/inkling_mode_bit_transfer/report.md) tests a copy/flip decision with two independently supplied factors. Each qualified group contains four active labels and both input bits. The original run screens a held-out wording and fits separate mode and bit readouts on development groups. The fresh-label run uses the same qualification gate and freezes those readouts before the internal swaps.

```bash
.venv/bin/python scripts/inkling_mode_bit.py runs/inkling_chat_pilot/manifest.json results/mode_bit_new screen
.venv/bin/python scripts/inkling_mode_bit.py runs/inkling_chat_pilot/manifest.json results/mode_bit_new replay
.venv/bin/python scripts/inkling_mode_bit.py runs/inkling_chat_pilot/manifest.json results/mode_bit_transfer_new screen --fresh-labels
.venv/bin/python scripts/inkling_mode_bit.py runs/inkling_chat_pilot/manifest.json results/mode_bit_transfer_new replay --fresh-labels --source-heads results/mode_bit_new/mode_heads.pt
.venv/bin/python scripts/inkling_mode_bit.py runs/inkling_chat_pilot/manifest.json results/mode_bit_transfer_new replay --fresh-labels --source-heads results/mode_bit_new/mode_heads.pt --cue-controls
.venv/bin/python scripts/inkling_mode_bit_report.py results/mode_bit_transfer_new
.venv/bin/python scripts/inkling_mode_bit_report.py results/mode_bit_transfer_new --cue-controls
```

### Cue-cache MAttr and counterfactual oracle

The seven-pass cue study fits a nested mask over cache sites at the contextualized active label.
The target is the model's measured intervention effect on both supplied bits. Separate label groups
fit the activation oracle, calibrate it, and test both methods. The oracle observes the cue cache
and the intervention plan before the edited continuation runs.

```bash
.venv/bin/python scripts/inkling_cue_mattr.py runs/inkling_chat_pilot/manifest.json results/cue_mattr_new --steps 28
.venv/bin/python scripts/inkling_cue_report.py results/cue_mattr_new
.venv/bin/python scripts/inkling_cue_oracle.py results/cue_mattr_new
```

The [cue-cache experiment report](results/inkling_cue_mattr/report.md) records the qualification
coverage, hard-mask controls, and held-out forecast comparison.
