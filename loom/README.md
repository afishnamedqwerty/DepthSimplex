# `loom-interp` — Mechanistic Interpretability & Monitoring for LoomFormer (`arXiv:2611.30634`)

Companion mechanistic interpretability workspace to [`../loop/`](../loop/README.md), adapting the validated **3-Tier Control-Plane Monitoring Stack** to **LoomFormer** ([*Rewirable Circuits in Transformers with Loom Attention*](https://arxiv.org/pdf/2611.30634), Da Xiao et al.; open checkpoints [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) and matched baseline [`Caiyun-AI/mHC-Pythia-2.8B`](https://huggingface.co/Caiyun-AI/mHC-Pythia-2.8B)).

## Why LoomFormer Is the Exact Next Scientific Test

In [`loop/`](../loop/README.md) (`TML-d24` / Inkling 2 Loop), control and data shared a single residual stream across recurrent passes $t = 1 \dots D$, giving rise to our Five Empirical Laws — notably that control programs are low-rank & mode-tilted (**Laws 1–2**) while non-compilable data payloads remain high-rank entangled (**Law 5**).

**LoomFormer** explicitly separates the residual stream into two coupled channels interwoven at every attention head:
1. **Vector Stream (Control / Routing):** Standard residual vector guiding circuit routing.
2. **Per-Token Matrix Memory Stream (Content):** Secondary residual matrix storing compressed outputs of earlier heads, read/written via gated vertical linear attention (`MShift`, `MRead`, `MWrite`) to dynamically rewire internal circuits per token.

### Primitive Mapping: `loop/` $\leftrightarrow$ `loom/`

| Architectural Axis | `loop/` (`TML-d24` Inkling 2 Loop) | `loom/` (`LoomPythia-2.8B`, arXiv:2611.30634) |
| :--- | :--- | :--- |
| **Trajectory Index** | Recurrent loop passes $t = 1 \dots D$ | Depth layers $\ell = 1 \dots L$ (with vertical circuit rewiring) |
| **Control vs. Content Split** | Implicit inside $\mathbb{R}^{4608}$ (entangled) | **Explicit dual stream**: Vector ($h_\ell$) + Matrix Memory ($M_\ell$) |
| **Latent Compute Ratio** | $\rho_{\text{loop}} = \|\gamma \odot m\| / \|\kappa \odot x\|$ | $\rho_{\text{loom}} = \|\Delta_{\text{matrix}\to\text{head}}\| / \|\Delta_{\text{vec}\to\text{head}}\|$ |
| **Circuit Rewiring Telemetry** | Continuous MoE router L1 + 104 reader projections | Continuous vertical attention `MRead`/`MWrite` gate L1 + Matrix velocity $\Delta M_\ell / \|M_\ell\|_F$ |
| **Native Contrastive Baseline** | Identical prompt across depths $D=1$ vs. $D=7$ | Identical prompt across **LoomPythia-2.8B vs. mHC-Pythia-2.8B** + shallow vs. deep layer exits |
| **Tier-2 Semantic Decoder** | `CrossPassLTSD` (`tier1_plus_coda_t3`) | `CrossLayerLSD` (`dual_stream_plus_exit` vs. `vector_only` vs. `matrix_only`) |
| **Tier-3 Causal Factorization** | Complete-interface K/V + carried buffer replay | **Factorized Dual-Stream Replay:** Vector-only vs. Matrix-only vs. Joint (`Vec + Mat`) transplant |

## Hardened Research Roadmap & Falsification Gates (M0–M3)

- **M0 — Architecture Introspection & Zero-Perturbation Parity (`scripts/loom_m0_arch_probe.py`):**
  - Download `Caiyun-AI/LoomPythia-2.8B` and `Caiyun-AI/mHC-Pythia-2.8B` (`trust_remote_code=True`), map exact `MShift`/`MRead`/`MWrite` and dual-stream hooks, and assert `< 1e-5 TV` zero-perturbation parity + BF16 batching stability (`b1 vs b4`).
- **M1 — Dual-Stream Telemetry & Control/Content Localization:**
  - Port the identical M1 + F5 prompt suites (2-op arithmetic, corrupted scratchpad, policy-conflict thinking decoy, symbolic code-state) to `LoomPythia-2.8B` vs. `mHC-Pythia-2.8B`.
  - Measure whether Loom's vertical rewiring exhibits contractive suffix refinement (Law 4) and identify the exact safe early-exit layer cutoff.
- **M2 — Non-Compilable 2-Hop Lookup (`Map2[Map1[x]]`) Matrix-Memory Disentanglement Test (Law 5 Stress Test):**
  - Directly test whether LoomFormer's explicit per-token Matrix Memory breaks Law 5: can Hop-1 intermediate values be cleanly swapped via **Matrix-Only** causal interchange (or low-rank DAS inside $M_\ell$) without perturbing Vector-Stream control?
- **M3 — Cross-Layer LSD, Dual-Stream Tier-3 Calibration & Directional Triage:**
  - Train `CrossLayerLSD` (`dual_stream_plus_exit` vs. `vector_only` vs. `matrix_only`), run **Factorized Tier-3 Dual-Stream Recalibration** (`dual_stream_cot_reliance`), and benchmark `LoomDirectionalTriage` (Axis A vertical override vs. Axis B shallow vector shortcut) against naive isotropic $\|z\|_2$.

## Installation & Quickstart

```bash
# Lean install (or share loop/.venv during local development)
pip install -e ./loom
# Full research + dev extras
pip install -e "./loom[research,dev]"

# Verify package & unit tests (CPU-only, no checkpoint required)
pytest loom/tests/test_loom_interp.py

# Once network/HF access is enabled, run M0 architecture probe on LoomPythia-2.8B:
loom-interp inspect-model --model-id Caiyun-AI/LoomPythia-2.8B --out-json loom/results/m0_arch_map.json
```
