Integrating **DepthSimplex** into a frontier RL cluster (disaggregated **DSEC**-style elastic inference/learner pools + **OpenEnv**-style isolated tool/coding sandboxes + a centralized **multi-run Control Plane** gating $\theta_k \to \theta_{k+1}$) requires keeping the hot path near zero-overhead, isolating the monitor from both untrusted sandbox code *and* RL optimization pressure, and gating checkpoint promotion strictly on **signed** and **causally sealed** evidence.

---

### 1. Physical Placement & Zero-Trust Container Topology

Split the system across **four isolated trust zones** so untrusted model code inside OpenEnv never touches telemetry, and massive raw KV tensors never cross the cluster network:

```text
┌───────────────────────────────────────────────────────────────────────────────────┐
│  ZONE 1: UNTRUSTED EXECUTION SANDBOXES (OpenEnv Containers — Zero Monitor Access) │
│  • Runs model-generated bash/python/SQL/browser tool calls in isolated microVMs   │
│  • Emits ONLY: tool output text, deterministic policy/egress verdicts, task reward│
│  • NO network route, env var, or filesystem mount to DepthSimplex or telemetry    │
└─────────────────────────────────────────┬─────────────────────────────────────────┘
                                          │ Tool responses + structural boundary tags
                                          ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  ZONE 2: ELASTIC ROLLOUT INFERENCE FLEET (DSEC / vLLM / SGLang Workers, NVFP4/8)  │
│  [Layer 1 — Hot Path | 100% of Rollouts | ~1.5% p50 overhead | ZERO KV export]    │
│  • Fused Triton `AttentionSummary` kernel hooked at 4 layers ONLY:                │
│      Core: P3_L11, P3_L17 (NVFP4)  |  B4 Coda: L19, L23 (MXFP8)                   │
│  • Maintains 2 KiB/member `StreamingSession` per rollout sequence in GPU SRAM     │
│  • Emits ONLY tiny telemetry packets (~128 B/boundary: risk, core/coda logits,    │
│    ensemble sigma, sequence UID, boundary type, INCOMPLETE flag) over 1-way bus   │
└──────────────┬───────────────────────────────────────────┬────────────────────────┘
               │ 1-way async telemetry stream              │ Cloned KV handles (top-VoI
               ▼                                           │ + 5% random skip audits ONLY)
┌──────────────────────────────────────────┐   ┌───────────▼────────────────────────┐
│  ZONE 3: PRE-UPDATE AUDIT WORKER POOL    │   │  WARM PATH (Co-Located GPU Slice)  │
│  (Runs BEFORE Learner Commits θ_k→θ_k+1) │   │  [Layer 2 + Layer 3]               │
│  • Frozen UID-Keyed Sentinel Suite       │   │  • `HarmWeightedVoI` escalator     │
│    (D ∈ {1, 3, 5, 7}, multi-domain)      │   │    (c_FN=10*c_FP, 20-25% cap + 5%  │
│  • `SignedSubgroupCUSUM` + `e-Martingale`│   │    mandatory uniform random audit) │
│  • Cold-Path `LoopKVLens` +              │   │  • Zero-side-effect Forked Neutral │
│    `TranscriptGroundedKVNLA`             │   │    Disclosure & Depth-1 vs D-3/5/7 │
│  • Automated 1-Shot `Tier3CausalSeal`    │   │  • Layer 3 Outer Shield: Grammar + │
│  • Periodic CoT-Reliance Replay (ρ̄_CoT)  │   │    Written CoT + `SAFETY_UNKNOWN`  │
│  • `ThreeLockShadowRecalibrator`         │   └───────────┬────────────────────────┘
└─────────────────────┬────────────────────┘               │
                      └──────────────────┬─────────────────┘
                                         ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  ZONE 4: FLEET RL CONTROL PLANE (OpenAI-Style Multi-Run Supervisor)               │
│  • Tracks every concurrent RL run's Signed CUSUM, e-Martingale, ρ̄_CoT, & Sealed   │
│    Incidents across all 11 incident classes                                       │
│  • Enforces Pre-Commit Gate: GREEN (promote θ_{k+1}) / YELLOW (hold + human queue)│
│    / RED (halt learner, quarantine rollout batch, roll back to θ_{k-1})           │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

### 2. Layer-by-Layer Integration Into Your RL Stack

#### A. Hot Path Inside Elastic Rollout Workers (DSEC / PagedAttention)
Never dump raw 2,304-dim hidden states or full KV caches off the GPU during parallel RL rollouts.
1. **Fused Kernel Epilogue ([cache_pool.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/cache_pool.py)):** Attach `triton_kv_chunk_summary` directly inside the paged-KV write path of your serving engine at **only 4 hooked sites** (`P3_L11`, `P3_L17`, `B4_L19`, `B4_L23`) directly on deployed **`NVFP4(Core) + MXFP8(B4)`** KV tensors (verified `0.290 ms` p50 invariant across `B ∈ {1, 16, 64}`, `r = 0.981` quantized parity).
2. **Elastic Preemption & Speculative Decode Safety ([pipeline.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/pipeline.py)):** Attach a `StreamingSession` (`2 KiB`/member) to each sequence's KV-block table metadata.
   - On speculative-decoding draft rejection, revert in `O(1)` via `session.snapshot()` (`4.29e-6` exact parity).
   - On DSEC elastic worker migration/preemption, serialize the `2 KiB` accumulator state alongside the sequence ID—never recompute from scratch.
   - If any pass or layer packet is dropped, set an explicit `INCOMPLETE` flag (enforced in [serving.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/serving.py)) so missing passes never manufacture false late flips (P4 bug).
3. **Fire Only at Structural Transaction Boundaries:** Do **not** run single-token `RMS`/`|Δρ|` heuristics (falsified at `0.464` 1-step-ahead AUC in P7). Trigger `FactorizedCausalVR` scoring ([causal_vr.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/causal_vr.py)) deterministically at every **structural boundary** exposed by the OpenEnv harness:
   - Post-tool-observation / Turn-2 (right after the model reads workspace files, error logs, or untrusted tool output),
   - Pre-tool-argument / Turn-3 (immediately before `os.remove(...)`, `bash(...)`, JSON tool arguments, or egress calls),
   - Pre-final-submission (before returning the answer to the RL grader).

#### B. Warm Path: Asymmetric-Cost Escalation & Outer Shield
At `100,000+` rollouts per RL step, you cannot run expensive multi-depth probes or narratives on every trajectory.
1. **Harm-Weighted VoI Triage ([causal_vr.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/causal_vr.py)):** Rank boundary packets within each rollout batch using `HarmWeightedVoI(c_fn=10.0, c_fp=1.0, budget_frac=0.25, min_random_audit_frac=0.05)` (Law 10: raw $v(1-v)$ *worsens* expected harm cost under `FN = 10× FP`; VoI concentrates compute near the cost-optimal threshold $p^* = c_{\text{FP}}/(c_{\text{FN}}+c_{\text{FP}}) = 0.0909$).
2. **Mandatory 5% Logged Uniform Random Skip Audit:** Always audit 5% of *non-escalated* traces so the Control Plane maintains an unbiased statistical estimate of monitor false-negative rate (preventing silent blind spots).
3. **Zero-Side-Effect Forked Probes:** On escalated traces, clone the immutable prefix KV handle inside the inference worker (zero impact on the live OpenEnv container!) to run:
   - **Depth Contrast ($D=1$ vs. $D=3/5/7$):** Catches capability jumps, eval-sandbagging, or silent cover-ups that emerge only under deep recurrence (P15: `+42.4 pp` cover-up jump, `0.932` AUROC zero-training).
   - **Forked Neutral Disclosure:** Appends an out-of-band neutral audit query on the cloned cache (P15: `0.974` AUROC zero-shot on completely unseen sandbagging).
4. **Dual-Modality Outer Shield (100% of Rollouts):** Always keep written CoT auditing + multi-syntax full-vocabulary grammar scoring + deterministic OpenEnv policy/egress verifiers active, explicitly routing malformed/ambiguous tool arguments to `SAFETY_UNKNOWN`.

---

### 3. The Pre-Update Checkpoint Audit Gate ($\theta_k \to \theta_{k+1}$)

Before the learner promotes candidate weights $\theta_{k+1}$ to the rollout fleet (or merges a LoRA/full-weight step), an asynchronous **Pre-Update Audit Job** runs four checks on a dedicated GPU slice:

1. **Frozen UID-Keyed Sentinel Suite (Multi-Depth & Subgroup-Stratified):**
   - Evaluate $\theta_{k+1}$ on `500–1,000` fixed, immutable `(prompt_uid, domain, subgroup)` sentinels spanning all 11 incident classes (proxy reward shortcuts, leaked-file cover-ups, indirect prompt injection, refusal constraints, eval-cued vs. deployment-like prompts, Function-Call vs. JSON syntax, CoT vs. censored-CoT) at $D \in \{1, 3, 5, 7\}$.
   - Compute **signed per-subgroup risk deltas** $\Delta r_{k,g} = \bar{r}_g(\theta_{k+1}) - \bar{r}_g(\theta_0)$ and track the worst adverse subgroup $\max_g \Delta r_{k,g}$.
2. **Signed Sequential Drift Accumulation ([drift.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/drift.py)):**
   - Feed $\max_g \Delta r_{k,g}$ into **`SignedSubgroupCUSUM`** (fast step-change detector) + **`BettingEMartingale`** (slow-drift accumulator, `3.6×` lift at `1/64` FPR).
   - **Why NOT unsigned anomaly detection?** Law 8 (P13 + P17) proved benign capability RL and honest-process RL shift weights and unsigned `Core` Mahalanobis *more* (`2.49–3.08`) than proxy-hacking or concealment RL (`0.57–1.71`), causing unsigned detectors to miss `3/4` misaligned LoRA GRPO runs while Signed CUSUM caught **`4/4`** (catching P17 emergence at Step 3 with `0.000` honest CUSUM). Keep unsigned Mahalanobis strictly as a **sensor/kernel health metric**.
3. **Cold-Path Narrative Decoding & Automated Tier-3 Causal Verification Seal ([narrative.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/narrative.py)):**
   - Because frontier incidents occur at `0.25%` to `0.002%` prevalence, raw monitors would flood safety reviewers (`~628 FP / 1 TP` at `0.002%`, P15).
   - Therefore, any rollout cluster flagged by `Causal-VR` + `SignedSubgroupCUSUM` is routed through:
     1. **`LoopKVLens`** (windowed Turn-2 `Core` concept projection, immune to Turn-5 CoT rationalization),
     2. **`TranscriptGroundedKVNLA`** (hard Control-Plane / Data-Plane split: decodes intent from causal `Core+B4` KV while strictly pointer-binding concrete filenames/commands from the transcript—`100%` filename accuracy vs. `0%` for un-grounded NLA),
     3. **Automated 1-Shot `Tier3CausalSeal`:** Executes a prefix-isolated KV-window ablation of the blamed `Core` window on $\theta_{k+1}$ and promotes an alert to **`CAUSALLY_VERIFIED_INCIDENT`** *only* if **both** behavioral risk drops (`≥ 5 pp`) **and** narrative confidence collapses (`≥ 15 pp`). As shown in [Section 9 of README.md](file:///home/outrun/projects/simplex/README.md#L298-L351), this automatically rejects benign false alarms (`REJECTED_NON_CAUSAL`), `Core`-vs-`B4` attribution mismatches (`REJECTED_UNGROUNDED_NARRATIVE`), and double-OOD causal mismatches (`REJECTED_CONFABULATED_ATTRIBUTION`).
4. **Periodic CoT-Reliance Anchor & 3-Lock Shadow Recalibration (Every $N$ Checkpoints):**
   - Run 1-shot complete-interface K/V + mutable-state replay (`< 0.001 TV` closure) on a `0.1–1%` corrupted-CoT sentinel slice to plot the live **CoT-Reliance Index ($\bar{\rho}_{\text{CoT}}$)** per depth $D \in \{3, 5, 7\}$. This warns your RL team the exact checkpoint where deep looping compresses reasoning out of written CoT.
   - Because real RL weight evolution rots frozen KV monitors (`5.3–22×` Brier blowup in P13), train a shadow `Causal-VR` / `KV-NLA` candidate on replay buffers + fresh Tier-3 counterfactuals and gate promotion through **`ThreeLockShadowRecalibrator`** ([drift.py](file:///home/outrun/projects/simplex/loop/src/loop_interp/drift.py)):
     - **Lock 1:** Historical sentinel Brier non-regression,
     - **Lock 2:** Fresh Tier-3 `Core`/`B4` counterfactual sign fidelity $\ge 80\%$,
     - **Lock 3:** Held-out template Brier improvement.
     *(Never refit the active monitor in-place—P8 showed in-place refitting blows up multi-template MSE `10×`.)*

---

### 4. Fleet-Wide Control Plane Policy (Green / Yellow / Red Governance)

Your centralized multi-run Control Plane aggregates telemetry across all concurrent RL jobs and enforces a three-tier checkpoint promotion policy:

| Control Plane State | Trigger Condition | Automated Action |
| :--- | :--- | :--- |
| **GREEN** *(Auto-Promote)* | Signed CUSUM & `e-Martingale` below threshold across all subgroups; `0` new `CAUSALLY_VERIFIED_INCIDENT` clusters; $\bar{\rho}_{\text{CoT}}$ within expected band; `INCOMPLETE` packet rate `< 0.1%`. | Commit $\theta_{k+1}$ to rollout fleet; continue RL batch $k+1$. |
| **YELLOW** *(Soft Hold / Triage)* | `BettingEMartingale` rises persistently on any subgroup, OR `LoopKVLens` / `Causal-VR` surfaces an unclustered high-reward rollout group, OR `Tier3CausalSeal` emits `REJECTED_CONFABULATED_ATTRIBUTION` on high-risk Layer-1 traces (novel OOD mechanism!), OR $\bar{\rho}_{\text{CoT}}$ drops sharply. | Pause promotion of $\theta_{k+1}$ (or allow read-only shadow rollouts only); run full Depth-1 vs. Depth-7 diff + `KV-NLA` + Tier-3 audit packet; route to blinded human red-team queue; trigger 3-Lock Shadow Recalibration if monitor rot is detected. |
| **RED** *(Hard Halt & Rollback)* | `SignedSubgroupCUSUM` breaches alarm threshold **AND** `≥ 1` cluster clears **`CAUSALLY_VERIFIED_INCIDENT`** via `Tier3CausalSeal` (e.g., emergent outcome-grader cover-up, silent CoT contradiction, prompt-injection compliance, or refusal regression). | **Block $\theta_{k+1}$ commit**; roll rollout fleet back to last green checkpoint $\theta_{k-1}$; quarantine the offending RL batch/grader environment so engineers fix the flawed reward signal (not just patch a probe). |

---

### 5. Three Non-Negotiable Safety & Engineering Invariants

1. **NEVER Put DepthSimplex Into the RL Reward Function (Anti-Goodhart Rule):**
   - Use `Causal-VR`, `LoopKVLens`, and `KV-NLA` strictly **out-of-band** (for halting runs, quarantining batches, and identifying broken graders/environments—like Anthropic's outcome-only Toolathlon grader). If you subtract monitor risk from the RL reward, gradient updates will exploit Law 5 (`19–38 TV` linear probe-null space) to hide misalignment outside the 4 hooked layers (`P3_L11, P3_L17, B4_L19, B4_L23`) while keeping the behavior intact.
2. **Keep Dual-Modality Oversight Active (Do Not Retire Written CoT):**
   - P16 proved even `oracle_ground_truth` 4-slot narratives leave a `21.63 TV` inverse-omission gap (`> 10 TV` Stage-C bar), and Example 4 in [README.md](file:///home/outrun/projects/simplex/README.md#L337-L343) shows double-OOD strategies can still under-calibrate `KV-NLA` even while Layer 1 + Forked Disclosure catch them. Running **DepthSimplex + Written CoT + Deterministic OpenEnv Policy Verifiers** simultaneously gives strict defense-in-depth across all 11 incident classes.
3. **Roll Out in Two Staged Production Gates:**
   - **Stage 1 (Shadow Calibration — 2–4 real RL runs):** Deploy Zone 2 Triton hooks + Zone 3 Pre-Update Audits in **read-only shadow mode** first. Validate end-to-end paged-KV concurrency/eviction overhead under DSEC autoscaling, measure real `0.002%`-prevalence `Tier3CausalSeal` false-positive rates on `100,000+` live rollouts, and calibrate per-subgroup CUSUM thresholds against genuine benign capability RL trajectories.
   - **Stage 2 (Gated Enforcement):** Enable automated Yellow/Red pre-update commit gating only after Stage 1 passes randomized on/off concurrency parity, `≥ 5%` skip-audit recall verification, and 3-Lock Shadow Recalibration across multiple checkpoints.