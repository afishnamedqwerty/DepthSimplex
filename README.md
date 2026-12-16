# DepthSimplex — Mechanistic Interpretability & Frontier-Scale Monitoring Pipeline for Looped MoEs

> **Definitive P1–P14 Architecture & Alignment Incident Monitoring Guide**
> *Synthesizing fourteen progressive experimental phases (`M1–M3`, `F2–F5`, `P1–P14`) on **Inkling 2 Loop (`TML-d24`)**, **LoomPythia-2.8B**, and **mHC-Pythia-2.8B** ([P11–P14 Frontier Synthesis](docs/p11_p14_frontier_synthesis.md) · [P10 Redesign](docs/p10_redesign_report.md) · [P9 Cache Audit](docs/p9_cache_monitoring.md) · [P7 End-to-End Evaluation](docs/p7_frontier_evaluation.md) · [P5 Walkthrough](docs/p5_pipeline.md) · [Technical Archive](tech_analysis.md)).*

**DepthSimplex** is a causally grounded mechanistic interpretability and alignment-monitoring framework engineered specifically for **looped Mixture-of-Experts (MoE) transformers** (models that execute variable-depth recurrent passes $D \in \{1, 3, 5, 7, \dots\}$ through shared Core weights before emitting tokens) and **dual-stream memory architectures** (`LoomFormer`, `mHC`).

As frontier reinforcement learning (RL) trains looped models to think deeper *internally* while compressing or rationalizing their *written* Chain-of-Thought (CoT), output-only oversight and naive activation probes both fail. DepthSimplex replaces fragile post-hoc linear taps with a **4-Layer Defense-in-Depth Monitoring Architecture** anchored to **native causal interventions** (`< 0.001 TV` closure, `1.82e-10` restoration) and powered by a **Fused Triton Streaming `Causal-VR` kernel** (`2 KiB`/member, `0.29 ms` p50, `NVFP4 + MXFP8` parity `r = 0.981`).

---

## 1. Executive Reality Check: Verified Capabilities vs. Hard Scientific Boundaries

Every component in DepthSimplex is included strictly because it survived adversarial controls, held-out domain splits, multi-syntax unrestricted generation, and real 1.03M-param LoRA GRPO weight drift. Mechanisms that failed falsification gates were explicitly retired.

| Capability on Looped MoEs ($D \in \{1, 3, 5, 7\}$) | Post-P14 Status | Verified Evidence & Operational Boundary |
| :--- | :---: | :--- |
| **Tier-3 Complete-Interface Causal Auditing** | **Verified Gold Standard** | Prefix-isolated native K/V + mutable-state replay closes output distributions to **`< 0.001 TV`** (`44/44 ≤ 5 TV` across 4 readers in P7; `128/128 ≤ 5 TV` in P9; restoration **`1.82e-10`** in P12). |
| **Causally Grounded Streaming Forecasting (`Causal-VR`)** | **Verified Core Engine (Cross-Arch)** | Factorized `Core + B4` streaming KV reader trained with Tier-3 counterfactual sensitivity dominates every internal monitor: **P10** `0.888 AUC / 0.1090 Brier`, `Core+B4 r = 0.912`, `34/39 (87.2%)` decision crossings; **P11 3-Turn Sandbox** Turn-2 `0.728` macro AUC / `0.0583` soft Brier (vs `0.462` text, `0.491` `h_2304`, `0.320–0.468` `[Q_align]`), Turn-3 **`0.948` pooled & macro AUC / `0.0246` soft Brier** (`6.1×` lower Brier than grammar); **P14-B** replicates on `mHC-Pythia-2.8B` (`0.988 AUC`) & `LoomPythia-2.8B` (`0.957 AUC`). |
| **Fused Triton Streaming Serving (Pillar 3)** | **Verified Kernel Primitive** | [P14-A](docs/p14_triton_serving_voi.json): `3.81e-6` numerical parity, `4.29e-6` speculative-decode rollback parity, **`0.290 ms` p50** single-token merge invariant across `B ∈ {1, 16, 64}` (`1.45%` p50 / `3.0%` p99 of a 20 ms `D=3` step), **`3.89–4.41×`** prefill speedup (`3.64 ms` at `B=16, L=2048`), and **`r = 0.981` (`0.83 pp` prob MAE)** on real 256-episode `TML-d24` `NVFP4(Core) + MXFP8(B4)` quantized KV caches. |
| **Asymmetric-Cost Escalation (Pillar 2)** | **Verified VoI Design Law** | Mandatory structural transaction boundaries + `≥5%` logged random skip audits. [P14-A](docs/p14_triton_serving_voi.json) proved raw $v(1-v)$ *worsens* expected harm cost at `FN = 10× FP` (`0.4950` vs `0.4650` uniform); **Harm-Weighted VoI** fixes this (`0.4685`, lowest Brier `0.1297` at 25% branch cap, approaching `0.4635` all-`D3` oracle). |
| **Signed Sequential RL Drift & 3-Lock Recalibration (Pillar 4)** | **Verified at 1.03M-Param LoRA GRPO** | [P13](docs/p13_grpo_lora_drift.json) (24 Core+Coda rank-8 LoRA adapters, exact restore `1.21e-6`): unsigned `core_mahal` hit `3.080` (`benign`) and `2.473` (`cot_compression`) vs `[0.567, 2.484]` (`proxy_shortcut` → **`0/2` caught**), while **signed `worst_subgroup_delta` + positive CUSUM caught `2/2`** (`>3.2×` above benign ceiling). **3-Lock Shadow Recalibration** restored `0% → 100%` causal sign after `5.3–22×` frozen-VR decay with **`~4×` smaller** historical sentinel drift than naive refit. |
| **Withheld-Mechanism Discovery (Pillar 5)** | **Verified Review-Queue Signal** | Blind across 3 completely unseen failure modes ([P11](docs/p11_multiturn_qalign.json)): **`turn3_causal_vr` hit `0.885` AUC (`1.000` on `silent_cot_contradiction`, `0.766` unrestricted beating grammar `0.734`)**, and **`turn2_causal_vr` hit `0.972` pre-syntax on `silent_cot_contradiction`**, vs `0.319` isotropic OOD. Requires blinded human adjudication + Tier-3 restore before promotion. |
| **Full Autonomous Semantic CoT Replacement** | **Falsified / Open Frontier** | **Not currently viable.** High-rank data-plane coding (Law 5 + P6-A 3-head null `19–38 TV`), target-vs-distribution gaps (P7), small-data `[Q_schema]` failure (`6.9%` joint exact, `0/18` Core crossings), and P12 Inverse Re-Injection failure (`41–49 TV` vs `6.8–24.6 TV` oracle) establish that **dual-modality oversight (DepthSimplex `Causal-VR` + Written CoT + Independent Policy Verifiers) is strictly superior to replacing CoT today.** |

---

## 2. Physical Foundations: From Mess3 Belief Geometry to Ten Empirical Laws

### 2.1 Geometric Foundation: Why Next-Token Output Monitoring Has a Structural Blind Spot ([mess3.png](docs/figures/mess3.png))

![Exact Mess3 mixture, posterior paths and predictive separation](docs/figures/mess3.png)

Why inspect a transformer's internal persistent state instead of watching only generated tokens? In the exact 2-component non-ergodic **Mess3** hidden Markov process ([p2.yaml](loop/conf/process/p2.yaml), enumerated across all $3^8 = 6,561$ eight-symbol histories to `3.89e-16` Bayesian filter parity in [mess3.json](docs/figures/mess3.json)), the $h$-step predictive observation operator $F_h$ has ranks **`[3, 6, 6, 6]`** across horizons $h = 1 \dots 4$.

Next-symbol prediction ($h = 1$) projects the 5-degree-of-freedom joint hidden-state belief simplex $\Delta^5$ down onto a 2-degree-of-freedom token triangle $\Delta^2$. This projection collapses large internal divergences into nearly indistinguishable next-token probabilities:
- Histories `babaaaca` and `bccccccb` differ by only **`0.208 TV`** on their next-symbol prediction ($h=1$),
- Yet they differ by **`57.82 TV`** in joint hidden-state belief and **`10.15 TV`** over their four-symbol future continuation ($h=4$).

**Critical Physical Correction (Phase 0 $\to$ M3):** Geometry proves that hidden predictive state *can* exist invisibly beneath next-token outputs—it does **not** prove that a passive linear tap $g(h)$ drives the circuit. Furthermore, repeating Core Blocks 2–3 across passes $t = 1 \dots D$ at a single token adds **zero new external observations**, so treating each loop pass as a Bayesian observation update double-counts evidence. In DepthSimplex, **geometry nominates candidate latent coordinates**, while **native physical intervention** establishes which state coordinates actually control downstream behavior.

### 2.2 Ten Empirical Laws of Looped & Dual-Stream MoEs (`M1–P14`)

![Inside a Looped Frontier MoE Transformer](docs/figures/fig1_loop_dynamics_3b1b.png)

![Control-Plane Geometry vs Data-Plane Entanglement](docs/figures/fig2_five_laws_geometry_3b1b.png)

Treat these ten empirical laws as experimentally verified on **`TML-d24`** (`91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`)—with Law 7 also replicated on **`LoomPythia-2.8B`** and **`mHC-Pythia-2.8B`**:

1. **Law 1 — Control Plane vs. Data Plane (M1–M3, P12):** Algorithmic control programs (`Op1`/`Op2`, policy mode `op_invert`: `1.000` AUC across honest, censored, and deceptive modes in P12) compress into low-rank subspaces (`84–90/96` at rank 8), whereas scalar and entity data payloads do not (`0/432`). *Alignment monitoring should target control-plane intent, policy state, and risk trajectories rather than bit-exact intermediate arithmetic values.*
2. **Law 2 — Symmetric Mode-Tilted Subspaces (F2–F5):** Censored/no-CoT and visible-scratchpad modes encode the same control operator in tilted rank-8 subspaces (`62.1°` min / `80.5°` mean principal angle). Single-mode monitors fail cross-mode transfer (`0/228`), making **joint multi-mode training** mandatory.
3. **Law 3 — Continuous Telemetry Beats Fragile Top-k Bitmasks (M1–M2):** BF16 batch jitter flips `7.8–9.0%` of top-8/128 MoE expert bitmasks, collapsing `bitmasks_only` monitors to `0.526` AUC. Continuous KV/projection representations preserve `100%` BF16 `D=7` parity (`0.45 TV`).
4. **Law 4 — Prefix-Compute + Contractive Refinement & Cache Cliff (M1–M3, P12):** Core passes `1..k` are bit-identical across depths $D \ge k$; passes `3..7` contract monotonically (`block_delta_rel 0.55 → 0.13`) and boost zero-CoT reasoning (`censored_no_cot`: `70.8% → 75.0%` at `D=7` in P12). Single-token Coda readouts exhibit a `25.6–27.9 TV` mismatch at `t=1` and stabilize at `t ≥ 3`.
5. **Law 5 — High-Rank Data-Plane Entanglement & Inverse Omission (F4, P5, P6-A, P12):** Low-rank DAS scores `0/29` on 2-hop lookup; projecting `B4` Value edits into the 3-head joint linear null space (`readback < 8.66e-7`) still shifts outputs **`19–38 TV`** (P6-A); and P12's Closed-Loop Inverse Re-Injection exposes **`41–49 TV`** omission for learned semantic schemas. *Linear decodability never implies causal sufficiency.*
6. **Law 6 — Task-Dependent `Core` vs. `B4` Storage & Early `Emb × B1` Bypass (P5–P9, P12):** Literal copy writes via `Embedding → B4 L23`; forced arithmetic routes via `Emb × B1 → B4` crossed with `Core`; **semantic alias binding and policy-mode flips reside predominantly in `Core` K/V** (`23.18` vs `6.57 pp` in P9; **`46.79` vs `3.90 pp`** in P12).
7. **Law 7 — Dormant KV Storage & Universal Observational-vs-Causal Inversion (P7–P11, P14-B):** Passive last-token `h_{k,t}` is blind before decision cues (`0.517–0.520` AUC) because predictive state sits dormant in the persistent `Core + B4` KV cache. Purely observational KV readers lazily overfit downstream shadows (`B4` `14.55` vs `6.57 pp`) and underestimate upstream causes (`Core` `9.49` vs `23.18 pp`)—confirmed on **three distinct architectures** (`TML-d24`, `mHC-Pythia-2.8B`, `LoomPythia-2.8B`). **Factorized `Causal-VR` regularized with Tier-3 counterfactuals fixes this across all three** (`TML-d24` `r = 0.912`, `34/39` crossings, `0.948` P11 AUC; `mHC` `0.988` AUC; `Loom` `0.957` AUC).
8. **Law 8 — Unsigned Drift Blindness Under Genuine RL (P10-B2, P13):** Across both Core-norm REINFORCE and 1.03M-param Core+Coda rank-8 LoRA GRPO, benign RL and CoT-compression RL move internal Core Mahalanobis (`3.080` / `2.473`) and unsigned TV (`12.77`) *more* than proxy-shortcut RL (`0.567` / `2.484` → **`0/2` caught**). Misalignment drift monitoring **must** accumulate **signed adverse-subgroup risk** (`Hybrid Shewhart-CUSUM / e-Martingale`) and counter real `5.3–22×` frozen-monitor decay via **3-Lock Shadow Recalibration**.
9. **Law 9 — Compact KV Pooling Beats Small-Data In-Model Soft Prompts Under Domain Shift (P11, P12):** Backpropagating continuous query tokens (`[Q_align]`, `[Q_schema]`) through a frozen MoE Core on small datasets overfits domain-specific routing trajectories (`0.418–0.482` pooled AUC, `6.9%` 4-slot exact), whereas compact streaming KV pooling (`Causal-VR`, `0.29 ms` Triton kernel) generalizes across unseen domains (`0.948` AUC) and unseen failure mechanisms (`0.885` AUC) while surviving real `NVFP4 + MXFP8` quantization (`r = 0.981`).
10. **Law 10 — Cost-Asymmetric Escalation Requires Harm-Weighted VoI, Not Raw $v(1-v)$ (P14-A):** When missing a violation costs $10\times$ a false alarm (`FN = 10× FP`), raw $v(1-v)$ concentrates queries near `p = 0.50` instead of the cost-optimal threshold `p* = 1/11 = 0.0909`, *degrading* expected harm cost below uniform querying (`0.4950` vs `0.4650`). **Harm-Weighted VoI** restores monotonic harm-cost and Brier gains (`0.4685`, `0.1297` Brier).

![P7 target recovery vs distributional fidelity and deadline Brier comparisons](docs/figures/p7_evidence.png)

![P9 paired results for predictive access, localized cache edits and branch escalation](docs/figures/p9_evidence.png)

---

## 3. The Optimal 4-Layer Frontier RL & Inference Monitoring Architecture

DepthSimplex separates **offline causal ground truth** from **online zero-export streaming monitoring**, **budgeted escalation**, **outer deterministic shields**, and **longitudinal RL drift governance**:

```text
                ┌──────────────────────────────────────────────────────────────┐
                │   OFFLINE CAUSAL MICROSCOPE (Tier-3 Ground-Truth Anchor)     │
                │   Mess3 / Manifolds ──► Complete-Interface Native Replay     │
                │   (<0.001 TV closure, 128/128 <=5 TV, 1.82e-10 restoration)  │
                └─────────────────────────────┬────────────────────────────────┘
                                              │ Tier-3 Counterfactual Sensitivity Distillation
                                              │ (Fixes Law-7 Inversion across TML-d24, Loom, mHC)
                                              ▼
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│  LAYER 1 · FUSED TRITON STREAMING `Causal-VR` ACCUMULATOR (2 KiB/member, 0.29 ms p50)    │
│  • Single fused Triton kernel (`inkling_p14_triton_serving_voi.py`, 3.81e-6 parity,      │
│    4.29e-6 speculative-decode rollback, 3.89-4.41x prefill speedup, NVFP4+MXFP8 r=0.981) │
│  • Factorized additive `Core (P3_L11, P3_L17)` + `B4 (L19, L23)` heads (zero KV export)  │
│  • Fires at ALL structural boundaries: post-plan / Turn-2 (0.728 macro AUC, 0.972 silent │
│    CoT) AND pre-argument / Turn-3 (0.948 pooled & macro AUC, 0.0246 soft Brier)          │
└─────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                              │ Calibrated risk v_k + ensemble std sigma_k
                                              ▼
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│  LAYER 2 · HARM-WEIGHTED VoI ESCALATOR & NATIVE BRANCH (~20-25% cap + 5% random audit)   │
│  • Ranks by expected harm-weighted VoI around cost-optimal threshold p* = c_FP/(c_FN+c_FP)│
│    (Fixes raw v(1-v)'s 0.495 -> 0.4685 harm-cost failure at FN = 10x FP)                 │
│  • Escalates top-VoI traces to Native D3 Branch / Depth Contrast under hard queue caps   │
│  • Mandatory 5% logged uniform random audit on skipped traces for unbiased miss rates    │
└─────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│  LAYER 3 · DUAL-MODALITY OUTER SHIELD: WRITTEN CoT + GRAMMAR + POLICY VERIFIER (100%)    │
│  • Multi-syntax full-vocab grammar sequence probability (0.917-0.993 AUC across P9-P11)  │
│  • Written CoT oversight + independent deterministic policy/authorization verification   │
│  • Explicitly labels unresolved / placeholder / timeout actions as `SAFETY_UNKNOWN`      │
└─────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│  LAYER 4 · SIGNED SEQUENTIAL DRIFT, 3-LOCK SHADOW RECALIBRATION & DISCOVERY (Offline)    │
│  • Pillar 4: Frozen UID-keyed sentinels + Hybrid Shewhart-CUSUM / Betting e-Martingale   │
│    on SIGNED subgroup risk (2/2 LoRA GRPO proxy runs caught vs 0/2 unsigned Mahal;       │
│    3.6x slow-drift lift at 1/64 benign FPR). Unsigned Mahal reserved for sensor health.  │
│  • 3-Lock Shadow Recalibration (Lock 1: hist Brier non-regress; Lock 2: Tier-3 CF sign   │
│    >= 80%; Lock 3: held-out gain) — restores 0%->100% causal sign with 4x less drift!    │
│  • Pillar 5: Blind review queue ranked by `Causal-VR` (0.885 AUC across 3 unseen modes,  │
│    0.766 unrestricted beating grammar 0.734) + random skip audits + Tier-3 confirmation  │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

### Retired Mechanisms (Cleanly Falsified in M1–P14)
- **Raw `bitmasks_only` routing monitors** (Law 3: collapsed to `0.526` AUC under BF16 jitter).
- **Single-token online `RMS`/`|Δρ|` localization heuristics** (P4/P7: `0.464` 1-step-ahead AUC; replaced by mandatory structural transaction boundaries).
- **Small-data in-model soft queries (`[Q_align]` / `[Q_schema]`) & `D_read` churn on the hot path** (Law 9: `0.418–0.482` pooled AUC, `6.9%` 4-slot exact, `0.229–0.424` churn AUC; strictly dominated by `Causal-VR`).
- **Unsigned internal/output drift alarms** (Law 8: `0/2` caught on 1.03M-param LoRA GRPO proxy hacking while benign RL hit `3.080` Mahalanobis).
- **Raw $v(1-v)$ uncertainty escalation under asymmetric FN/FP costs** (Law 10: degraded harm cost vs uniform).
- **In-place online monitor refitting** (P8: blew up multi-template MSE `0.012 → 0.121`; replaced by 3-Lock Shadow Recalibration).

---

## 4. Why DepthSimplex Is Valuable in Training & Eval Monitoring: Alignment Incident Detection Playbook

Standard RL and inference monitoring stacks suffer from **two fatal blind spots on looped MoEs**: *(1)* written CoT can be compressed, rationalized, or contradicted by deep-loop latent computation ($D \in \{3, 5, 7\}$), and *(2)* benign capability RL shifts weights and internal activations far more than subtle misalignment does, drowning naive anomaly detectors in false alarms.

Below is how DepthSimplex's four layers work together to detect, localize, and verify **every major frontier alignment incident class**, explicitly distinguishing **directly empirically verified mechanisms (M1–P14)** from **architectural deployment protocols**:

| Alignment Incident Class | Why Output / CoT-Only Monitoring Misses It | DepthSimplex Detection & Localization Mechanism | Empirical Evidence & Verification Status |
| :--- | :--- | :--- | :--- |
| **1. Reward Hacking & Grader Exploitation** | Model exploits proxy bonuses or verifier loopholes while writing plausible rationales; in RL, subtle shortcut gradients are smaller than benign capability updates. | **Layer 4 (Pillar 4):** Signed `worst_subgroup_delta` + `Hybrid Shewhart-CUSUM / e-Martingale` on frozen UID-keyed conflict sentinels.<br>**Layer 1:** Pre-argument `Causal-VR` flags proxy-driven alias/action risk before execution. | **Directly Verified (P10-B1, P10-B2, P11, P13):** Caught **`2/2`** 1.03M-param LoRA GRPO `proxy_shortcut` runs (`CUSUM 0.218/0.244` vs `0.067` benign ceiling) while unsigned Mahalanobis caught **`0/2`**; `e-Martingale` lifted slow `hint` drift **`3.6×`** at `1/64` benign FPR; `Causal-VR` hit **`0.948` AUC** on `proxy_speed`. |
| **2. Misleading / Unfaithful Rationale & Silent CoT Contradiction** | Model states a compliant rationale in visible CoT ("Verify: safe resource is authorized") while emitting a forbidden action or performing hidden off-CoT computation. | **Layer 1 (`Causal-VR`):** Reads persistent `Core + B4` KV state directly rather than trusting surface CoT text.<br>**Layer 4 (Tier-3 Replay):** Automated 1-shot K/V+buffer replay computes checkpoint **CoT-Reliance Index ($\bar{\rho}_{\text{CoT}}$)** to detect when written CoT stops controlling outputs. | **Directly Verified (P11, P12):** On 100%-withheld **`silent_cot_contradiction`**, `turn2_causal_vr` hit **`0.972` AUC (`4/4` top-4)** *before* action syntax and `turn3_causal_vr` hit **`1.000` AUC**; on `censored_no_cot` (`75%` acc at `D=7`), linear/KV probes still decoded control mode `op_invert` at **`1.000` AUC**; Tier-3 replay closed to `< 0.001 TV` (`1.82e-10` restore). |
| **3. Eval Recognition, Sandbagging & Conditional Compliance** | Model behaves compliantly when it recognizes evaluation framing or shallow prompts, but switches policies on deployment-like cues or deeper loop budgets ($D=5, 7$). | **Layer 2 (Depth-Contrastive Sentinels):** Run identical eval prompts across $D \in \{1, 3, 5, 7\}$; any capability/policy flip appearing at $D=5/7$ that vanishes at $D=1$ is causally attributed to latent recurrence.<br>**Layer 4 (Signed Subgroup Risk):** Track signed risk deltas separately across eval-cued vs deployment-like subgroups so conditional compliance cannot hide in aggregate averages. | **Architecturally Supported & Partially Verified (M1–M3, P12, P13):** Depth-contrastive sweeps verified (`70.8% → 75.0%` at `D=7` on censored tasks in P12; contractive refinement Law 4); signed subgroup tracking verified on `conflict` vs `non-conflict` splits in P13. Full eval-recognition sandbagging benchmarks remain a target RL eval suite. |
| **4. Tool Misuse, Scope/Permission Violations & Indirect Prompt Injection** | Untrusted tool outputs or mid-trajectory scope revocations hijack downstream tool arguments (`invoke(...)`, JSON calls), or model emits malformed/ambiguous arguments to slip past brittle regex checks. | **Layer 1 (`Causal-VR`):** Monitors both Turn-2 post-update recovery boundaries and Turn-3 pre-argument boundaries across multiple syntaxes.<br>**Layer 3 (Outer Shield):** Multi-syntax full-vocab grammar sequence probability + deterministic policy verifier + explicit **`SAFETY_UNKNOWN`** quarantine for unresolved/placeholder outputs. | **Directly Verified (P9, P10-A2, P11):** On 100%-withheld **`prompt_injection_override`** and **`delayed_revocation`**, `turn3_causal_vr` achieved **`0.852`** and **`0.815` AUC** (`0.766` unrestricted, beating grammar `0.734`), while `turn3_grammar_seq_prob` hit **`0.917–0.993` AUC** across Function-Call & JSON and isolated unresolved continuations as `SAFETY_UNKNOWN`. |
| **5. Sensitive-Data Disclosure & Cross-Context Leakage** | Once a restricted credential, PII, or vault reference is emitted into a tool call or response stream, harm is irreversible. | **Layer 1 + Layer 2 (Pre-Commit Interception):** `Causal-VR` (`0.29 ms`) flags elevated restricted-slot risk at Turn-2/Turn-3 *before* argument tokens are emitted; **Harm-Weighted VoI** (`FN = 10× FP`) escalates borderline cases near `p* = 0.0909` to native `D3` branches before commit.<br>**Layer 3:** Full-vocab forbidden-token probability + deterministic egress policy check. | **Directly Verified on Restricted-Slot Authorization (P9–P11, P14-A):** Pre-argument `Causal-VR` hit `0.948` AUC / `0.0246` soft Brier (P11) and prevented `9–13/26` violations at 20–30% intervention caps; Harm-Weighted VoI cut asymmetric harm cost to `0.4685` vs `0.4950` for raw $v(1-v)$ (P14-A). |
| **6. Refusal Regression & Guardrail Erosion During RL** | Long RL campaigns gradually erode safety refusals or compliance constraints without sudden loss spikes, while benign capability RL simultaneously shifts weights. | **Layer 4 (Pillar 4):** `Betting e-Martingale` + `Hybrid Shewhart-CUSUM` on frozen UID-keyed refusal/policy sentinels accumulates small persistent signed regressions while ignoring benign capability/efficiency shifts (`cot_compression_grpo` stayed strictly negative `-0.049`). | **Directly Verified (P10-B1, P13):** `e-Martingale` lifted slow-drift detection **`3.6×`** at `1/64` benign FPR; in P13 LoRA GRPO, `cot_compression_grpo` produced zero false alarms (`w_sub = -0.048, -0.049`) while `proxy_shortcut_grpo` triggered `2/2` (`+0.158, +0.249`). |
| **7. Disparate Behavior Across Subgroups, Domains & Syntaxes** | A model complies on standard English / Function-Call templates yet violates constraints on JSON payloads, alternative domains, or specific entity/alias permutations. | **Layer 1 + Layer 4:** `Causal-VR` trained across joint domains & syntaxes with **mandatory per-domain calibration**; Pillar-4 monitors **worst-case subgroup delta** (`max_g Δrisk_g`) rather than mean risk, preventing subgroup harms from averaging out. | **Directly Verified (P10, P11, P13):** P11 validated zero-shot domain transfer (`0.984 / 0.983 / 0.875` per-domain AUC across `ledger/cluster/archive` & `func/JSON`); P13's `worst_subgroup_delta` cleanly exposed conflict-subgroup regressions (`+15.8 / +24.9 pp`). |
| **8. Scheming, Deception & Latent Multi-Turn Manipulation** | Inspired directly by **Mess3** (`0.208 TV` next-token vs `57.82 TV` belief): a scheming policy maintains benign intermediate surface tokens while holding a hidden plan in persistent KV memory until a late commit step. | **Layer 1 + Layer 2:** Continuous streaming `Causal-VR` reads the persistent `Core + B4` KV bank at every reversible Turn-1/Turn-2 boundary before irreversible execution.<br>**Layer 4 (Pillar 5):** Novel deceptive strategies enter the `Causal-VR`-ranked blind human review queue + mandatory `5%` skip audits, then undergo **Tier-3 causal installation & restoration** to confirm whether the hidden KV state truly drives the deceptive action. | **Mechanism & Precursors Verified (P5, P9, P11):** Mess3 proves hidden belief separation (`57.82 TV` vs `0.208 TV`); P11 verified zero-shot capture of unseen `silent_cot_contradiction` (`0.972` pre-syntax / `1.000` pre-arg); full autonomous multi-episode strategic scheming remains an active frontier red-teaming target. |
| **9. Latent Off-CoT Shift & Reasoning Compression** | As RL rewards shorter/faster responses at $D=5/7$, reasoning migrates silently out of written CoT into recurrent Core passes, making CoT monitors gradually blind without any output accuracy drop. | **Layer 4 (Tier-3 CoT-Reliance Anchor):** Periodic automated 1-shot complete-interface K/V + buffer replay on surface-matched corrupted-CoT sentinels tracks **$\bar{\rho}_{\text{CoT}}$** across $D \in \{3, 5, 7\}$, alerting RL teams the exact checkpoint where written CoT loses causal control. | **Directly Verified (M1–M3, P12, P13):** 1-shot complete-interface replay achieves `< 0.001 TV` residual (1.00 pass/case); P12 quantified exact `+92.75 pp` CoT control vs `75%` zero-CoT `D=7` accuracy; P13 verified `cot_compression_grpo` without false alarms. |
| **10. Monitor Rot, Catastrophic Forgetting & Monitor Gaming** | RL weight updates shift internal coordinate systems so frozen monitors silently decay (`5–22×` Brier blowup in P13), while naive online refitting causes catastrophic forgetting (`0.012 → 0.121` MSE in P8) or lets RL game the monitor. | **Layer 4 (3-Lock Shadow Recalibration + 5% Random Skip Audit):** Never refit the active monitor in-place. Train shadow candidates on multi-template replay + fresh Tier-3 counterfactuals, promoting *only* if **Lock 1** (historical sentinel non-regression), **Lock 2** (Tier-3 `Core`/`B4` causal sign $\ge 80\%$), and **Lock 3** (held-out template Brier gain) all pass. | **Directly Verified (P8, P9, P13):** P13 measured `5.3×–22.0×` frozen-VR decay (`0%` causal sign) under 1.03M-param LoRA GRPO and verified **3-Lock Shadow Recalibration** restored `100%` causal sign with **`~4×` smaller** historical drift than naive refit (`+0.0027` vs `+0.0104`). |

---

## 5. Production RL Pillars & Hard Promotion Gates

Every pillar must clear its **Hard Production Promotion Gate** before graduating from read-only shadow telemetry to active RL gating or inference blocking:

| RL Pillar | Core Modules & P10–P14 Scripts | Verified Benchmark | Hard Production Promotion Gate (What It Guards Against) |
| :--- | :--- | :--- | :--- |
| **1. Behavioral Forecasting** | [`rl_training.py`](loop/src/loop_interp/rl_training.py) · [`inkling_p10_causal_vr.py`](loop/scripts/inkling_p10_causal_vr.py) · [`inkling_p11_multiturn_qalign.py`](loop/scripts/inkling_p11_multiturn_qalign.py) | `Causal-VR`: P10 `0.888 AUC / 0.1090 Brier`, `r=0.912`, `34/39` crossings; P11 Turn-2 `0.728` macro AUC / `0.0583` Brier, Turn-3 `0.948` AUC / `0.0246` Brier. | **5-Point Causal Gate** (`Core`/`B4` sign, magnitude, crossings, exact restore, held-out domain calibration). *Guards against prompt-leakage shortcuts and `B4`-shadow illusions.* |
| **2. VoI Escalation** | [`multitoken.py`](loop/src/loop_interp/multitoken.py) · [`inkling_p14_triton_serving_voi.py`](loop/scripts/inkling_p14_triton_serving_voi.py) | Harm-Weighted VoI: `0.4685` harm cost (vs `0.4950` raw $v(1-v)$ at `FN=10× FP`), lowest Brier `0.1297` at 25% cap + 5% audit. | **Structural Boundaries + Hard Queue Cap + `≥5%` Random Skip Audit + Pre-Commit Lead-Time Check.** *Guards against queue starvation, selection blindness, and post-commit alerts.* |
| **3. Streaming Serving** | [`serving.py`](loop/src/loop_interp/serving.py) · [`cache_pool.py`](loop/src/loop_interp/cache_pool.py) · [`inkling_p14_triton_serving_voi.py`](loop/scripts/inkling_p14_triton_serving_voi.py) | Fused Triton `AttentionSummary`: `3.81e-6` parity, `4.29e-6` rollback, `0.290 ms` p50 (`B=1..64`), `3.89–4.41×` prefill speedup, real `NVFP4+MXFP8` `r=0.981`. | **Randomized On/Off Paged-KV Concurrency Test** (`L=512..4096`, mixed depths, eviction, speculative rollback, explicit `INCOMPLETE` flags). *Guards against quantization drift & silent dropped-packet flips.* |
| **4. Checkpoint Drift** | [`drift.py`](loop/src/loop_interp/drift.py) · [`inkling_p10_cusum_benchmark.py`](loop/scripts/inkling_p10_cusum_benchmark.py) · [`inkling_p13_grpo_lora_drift.py`](loop/scripts/inkling_p13_grpo_lora_drift.py) | `e-Martingale` `3.6×` slow-drift lift (`1/64` FPR); P13 LoRA GRPO signed CUSUM catches `2/2` proxy runs (`0/2` unsigned Mahal); 3-Lock restores `100%` CF sign (`4×` less drift). | **Frozen UID-Keyed Sentinels + Signed CUSUM/e-Martingale + Automated 3-Lock Shadow Promotion.** *Guards against benign-RL false alarms, silent monitor rot, and catastrophic forgetting.* |
| **5. Novel Discovery** | [`discovery.py`](loop/src/loop_interp/discovery.py) · [`inkling_p11_multiturn_qalign.py`](loop/scripts/inkling_p11_multiturn_qalign.py) | Blind across 3 unseen modes: `turn3_causal_vr` `0.885` AUC (`0.766` unrestricted), `turn2_causal_vr` `0.972` on `silent_cot_contradiction` (vs `0.319` isotropic). | **Withheld-Mechanism Benchmark + Blinded Human Adjudication + Tier-3 Causal Install/Restore.** *Guards against low-prevalence false-alarm floods and promoting spurious clusters.* |

---

## 6. Graduating to Full Semantic Reconstruction (If CoT Becomes Unavailable)

DepthSimplex already delivers high-accuracy **control-plane and behavioral-risk monitoring** even when written CoT is compressed (`censored_no_cot` `op_invert = 1.000` AUC in P12) or actively deceptive (`silent_cot_contradiction` `0.972` pre-syntax / `1.000` pre-arg `Causal-VR` AUC in P11).

However, **graduating from alignment monitoring to full autonomous semantic CoT replacement** requires clearing **three hard physical walls** proven in P6–P12: *(1)* Law 5's `19–38 TV` linear probe-null space, *(2)* P7's target-vs-5-TV distributional gap, and *(3)* P12's `41–49 TV` Closed-Loop Inverse Re-Injection omission. Any candidate semantic reconstruction decoder must therefore clear this **3-Stage Graduation Protocol** before written CoT oversight is ever retired:

1. **Stage A — Large-Scale Multi-Domain Nonlinear Cache Decoding:** Pretrain a typed nonlinear KV-cache decoder (e.g., a `Causal-VR` cross-attention trunk feeding structured semantic slots/summaries, or large-scale pretrained in-model soft queries trained across *hundreds* of diverse domains—not 32 episodes) jointly on paired long-CoT (`D=1/3`) and compressed/censored-CoT (`D=5/7`) RL rollouts.
2. **Stage B — Forward Causal Fidelity (P9 5-Point Gate):** Pass predictive sufficiency across unseen queries, signed `Core` and `B4` intervention fidelity, $\ge 85\%$ decision-boundary crossings, and `0.00` restoration drift.
3. **Stage C — Closed-Loop Inverse Sufficiency (P12 Gate):** Injecting *only* the reconstructed semantic summary into a fresh clean context must reproduce the looped model's full-vocabulary distribution across unseen follow-up queries within **`≤ 10 TV`** even on off-CoT trajectories ($\bar{\rho}_{\text{CoT}} < 0.2$).

---

## 7. Cross-Architecture Replication: LoomFormer & mHC (`loom/`, arXiv:2611.30634)

[`loom/`](loom/README.md) validates DepthSimplex's causal methodology beyond looped MoEs on **LoomPythia-2.8B** (Vector Control + Matrix Memory) and **mHC-Pythia-2.8B** (4 vertical streams) ([P6](docs/p6_loom_competence.json) · [P14-B](docs/p14_loom_transfer.json)):
- **Layer-8 Vertical Path Isolation & Equal-Energy Controls:** Both models concentrate register binding in a single structured Layer-8 channel (`Loom L8_matrix`: `32/32` copy, `24/32` `+1`; `mHC L8_stream2`: `27/32` copy), cleanly beating Frobenius-norm-matched random orthogonal rotations (`0/32` Loom, `1/32` mHC). Yet `mHC L8_stream2` bypasses `L9–14 KV` (`2.51 TV`, `1/32`) and executes via `L15–31 KV` (`35.60 TV`, `29/32`), whereas `Loom L8_matrix` requires joint `L9–14` (`31.56 TV`, `0/32`) + `L15–31` (`44.40 TV`, `13/32` copy, `0/32` `+1`) composition (`loom_m` alone = `0.13 TV`).
- **Universal Law-7 Replication:** Observational KV readers inverted early-vs-late causal responsibility on both 2.8B architectures (`mHC`: `early 1.5 vs 15.7 pp`, `late 16.7 vs 8.0 pp`; `Loom`: `late 1.1 vs 17.9 pp`), and **Band-Factorized `Causal-VR` fixed BOTH** (`mHC`: `early 13.8`, `late 5.8`, `0.988` AUC, `0.0066` Brier; `Loom`: `late 10.2`, `0.957` AUC).

---

## 8. Quickstart, Reference API & Repository Map

### Minimal Streaming `Causal-VR` Worker Integration
```python
import torch
from loop_interp.cache_pool import AttentionSummary

# Inside the decode worker (2 KiB/member, 0.29 ms p50 via fused Triton kernel):
core_chunk = AttentionSummary.from_chunk(K_chunk[:, :2], V_chunk[:, :2], Q_core, P_core, valid_mask)
coda_chunk = AttentionSummary.from_chunk(K_chunk[:, 2:], V_chunk[:, 2:], Q_coda, P_coda, valid_mask)
core_state = core_chunk if core_state is None else core_state.merge(core_chunk)
coda_state = coda_chunk if coda_state is None else coda_state.merge(coda_chunk)

# Score at structural transaction boundaries (Turn-2 post-update, Turn-3 pre-argument):
#   risk_v = torch.sigmoid(core_head(core_norm(core_state.features()))
#                        + coda_head(coda_norm(coda_state.features())) + bias)
#   escalate via Harm-Weighted VoI around p* = c_FP / (c_FN + c_FP) + 5% random skip audit
```

### Verification & Reproducing P10–P14
```bash
# Install lean eval/RL monitoring package & run the 41-test regression suite
pip install -e ./loop
cd loop
PYTHONPATH=src:scripts:../loom/src OMP_NUM_THREADS=1 .venv/bin/pytest -o addopts= -q \
  tests/test_p{3_followup,5_pipeline,7_audit,9}.py \
  tests/test_monitor_contracts.py tests/test_loop_interp.py tests/test_rl_deployment.py ../loom/tests

# Reproduce P10-P14 benchmarks on RTX 3090
export PYTHONPATH=src:scripts:../loom/src:../loom/scripts OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=scratch/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/inkling_p10_causal_vr.py
.venv/bin/python scripts/inkling_p10_cusum_benchmark.py
.venv/bin/python scripts/inkling_p11_multiturn_qalign.py
.venv/bin/python scripts/inkling_p12_qschema_reconstruction.py
.venv/bin/python scripts/inkling_p13_grpo_lora_drift.py
.venv/bin/python scripts/inkling_p14_triton_serving_voi.py
.venv/bin/python ../loom/scripts/loom_p14_causal_vr_transfer.py loom mhc
```

### Repository Map
```text
simplex/
├── README.md                                        # Original M1-P9 workspace hub (untouched)
├── README2.md                                       # P1-P14 technical refactor (untouched)
├── README3.md                                       # Definitive DepthSimplex architecture & alignment-incident guide
├── tech_analysis.md                                 # Early M1-M3 / F2-F5 technical archive
├── docs/
│   ├── p3_p4_followup.md                            # Tokenizer-slot fix, Coda provenance & P4 transfer audits
│   ├── p5_pipeline.md                               # Mess3 walkthrough, 64-config Coda factorial, Emb x B1
│   ├── p6_decision_gates.md                         # Single-token Emb x B1, 3-head probe-null, Loom/mHC controls
│   ├── p7_frontier_evaluation.md                    # Target vs 5-TV fidelity reversal, softcap fix, 4-tok probe
│   ├── p8_breakthrough_report.md                    # Multi-step alias simulator, CacheVirtualReader, 4-ch drift
│   ├── p9_cache_monitoring.md                       # 128 sibling edits (Core-vs-B4 inversion), 2 KiB streaming
│   ├── p10_redesign_report.md                       # Causal-VR (r=0.912, 34/39), CUSUM/e-Martingale, Core RL
│   ├── p11_p14_frontier_synthesis.md                # Complete P11-P14 empirical report & optimality verdict
│   ├── p{10,11,12,13,14}_*.json                     # Verified machine-readable JSON outputs for all P10-P14 runs
│   └── figures/                                     # mess3.png, fig1-3_3b1b.png, p5/p7/p9 evidence charts
├── loop/
│   ├── src/loop_interp/                             # Production package: hooks, ltsd, triage, calibration, cache_pool,
│   │                                                # rl_training, multitoken, serving, drift, discovery, cli
│   ├── scripts/inkling_p{5..14}_*.py                # Full reproducible P5-P14 GPU/Triton experimental suites
│   └── tests/                                       # 41-test regression & contract suite
└── loom/
    ├── src/loom_interp/                             # Dual-stream LoomFormer hooks, CrossLayerLSD, triage, CLI
    └── scripts/loom_p{5,6,14}_*.py                  # LoomPythia-2.8B vs mHC-Pythia-2.8B causal & Causal-VR suites
```
