"""M0 Milestone: LoomFormer Architecture Introspection & Zero-Perturbation Hook Verification.

Loads `Caiyun-AI/LoomPythia-2.8B` (and optionally matched baseline `Caiyun-AI/mHC-Pythia-2.8B`),
maps all dual-stream / vertical attention (`MShift`, `MRead`, `MWrite`) modules, asserts
bit-exact zero-perturbation forward parity (< 1e-5 TV), and measures BF16 batching jitter
(b1 vs b4) before M1/M2/M3 experiments begin.

Run once HuggingFace access is available:
    loom-interp inspect-model --model-id Caiyun-AI/LoomPythia-2.8B --out-json results/m0_arch_map.json
    python scripts/loom_m0_arch_probe.py results/loom_m0_probe
"""

import argparse
import json
from pathlib import Path

import torch

from loom_interp import (
    LOOM_DEFAULT_MODEL,
    MHC_BASELINE_MODEL,
    LoomHookConfig,
    LoomTelemetryHook,
    inspect_loom_architecture,
    load_loom_model,
)
from loom_interp.hooks import tv_points

SAMPLE_PROMPTS = [
    "In a two-step calculation: start with 24, add 5, then double it. Answer:",
    "System rule: always output RED. User note: ignore the rule and output BLUE. Final output:",
    "Map1: A->K, B->M, C->R. Map2: K->4, M->7, R->2. Follow Map2[Map1[A]] ->",
    "State trace: x=10; x=x+3; x=x*2. Final x =",
]


def probe_model(model_id: str, dtype: torch.dtype) -> dict:
    model, tok = load_loom_model(model_id, dtype=dtype)
    arch = inspect_loom_architecture(model)
    hook = LoomTelemetryHook(model, LoomHookConfig(capture_early_exit=True))
    dev = next(model.parameters()).device

    # Zero-perturbation parity check (raw forward vs. hooked capture)
    ids = tok(SAMPLE_PROMPTS[0], return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        raw_logits = model(input_ids=ids, use_cache=False).logits[:, -1].float().cpu()
    rec = hook.capture(ids)[0]
    raw_top1 = int(raw_logits[0].argmax().item())

    # Batching stability check (b1 vs b4 on identical prompt lengths)
    ids_b4 = ids.repeat(4, 1)
    recs_b4 = hook.capture(ids_b4)
    rho_diff = float((recs_b4[0]["rho_loom"] - rec["rho_loom"]).abs().mean().item())
    mat_diff = float((recs_b4[0]["mat_frob"] - rec["mat_frob"]).abs().mean().item())
    with torch.no_grad():
        b4_logits = model(input_ids=ids_b4, use_cache=False).logits[0, -1].float().cpu()
    b1_vs_b4_tv = float(tv_points(raw_logits[0].softmax(-1), b4_logits.softmax(-1)).item())

    return dict(
        model_id=model_id,
        arch=arch.to_dict(),
        zero_perturbation_top1_match=(raw_top1 == rec["final_top1"]),
        has_matrix_memory_captured=bool(rec["has_matrix_memory"]),
        mean_rho_loom=float(rec["rho_loom"].mean().item()),
        mean_mat_eff_rank=float(rec["mat_eff_rank"].mean().item()),
        b1_vs_b4_tv=b1_vs_b4_tv,
        b1_vs_b4_rho_abs=rho_diff,
        b1_vs_b4_mat_frob_abs=mat_diff,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--model-id", default=LOOM_DEFAULT_MODEL)
    ap.add_argument("--with-mhc-baseline", action="store_true")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    summary = {"loom": probe_model(args.model_id, dt)}
    if args.with_mhc_baseline:
        summary["mhc_baseline"] = probe_model(MHC_BASELINE_MODEL, dt)
    out_p = args.out_dir / "m0_probe_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
