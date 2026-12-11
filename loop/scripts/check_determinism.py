"""Determinism gate before Step 2 and the stacked-vs-unstacked equivalence check.

1. One Q2 cell is trained twice from scratch (the registered run in runs/step2/<cell> and a replica in
   runs/determinism/<cell>); every checkpoint must be bit-identical.
2. The same cell's seeds are trained unbatched for ``--unbatched-steps`` steps and compared with the stacked
   checkpoint at that step within floating-point tolerance.

  uv run python scripts/check_determinism.py --cell L1_attn
"""
from __future__ import annotations

import argparse

import torch
from safetensors.torch import load_file

import phase0  # noqa: F401
from phase0.analysis.common import save_json
from phase0.config import compose
from phase0.registry import register
from phase0.train.checkpoints import ckpt_path, list_checkpoints, manifest, run_dir
from phase0.train.loop import train_cell, train_unbatched_reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="L1_attn")
    ap.add_argument("--unbatched-steps", type=int, default=200)
    a = ap.parse_args()
    cfg = compose([], model="q2_depth", train="default")
    mc, tc = cfg["model"], {**cfg["train"], **cfg["model"]["train_overrides"]}
    L = int(a.cell[1])
    mcfg = dict(n_layers=L, d_model=mc["d_model"], n_heads=mc["n_heads"], d_head=mc["d_head"],
                d_mlp=mc["mlp"][0] if a.cell.endswith("mlp") else 0, context=mc["context"], vocab=mc["vocab"],
                init_std=mc["init_std"])
    seeds = mc["seeds"]
    ref = run_dir("step2", a.cell)
    if not manifest(ref).get("final_step"):
        train_cell("step2", a.cell, "p2", mcfg, tc, seeds)
    rep = run_dir("determinism", a.cell)
    if not manifest(rep).get("final_step"):
        train_cell("determinism", a.cell, "p2", mcfg, tc, seeds, register_run=False)
    mismatches, compared = [], 0
    for s in seeds:
        for step in list_checkpoints(ref, s):
            x = load_file(str(ckpt_path(ref, s, step)))
            y = load_file(str(ckpt_path(rep, s, step)))
            compared += 1
            for k in x:
                if not torch.equal(x[k], y[k]):
                    mismatches.append({"seed": s, "step": step, "param": k})
    # stacked vs unstacked
    eq = []
    probe_step = max(st for st in list_checkpoints(ref, seeds[0]) if st <= a.unbatched_steps)
    for s in seeds:
        sd = train_unbatched_reference("determinism", a.cell, "p2", mcfg, tc, s, probe_step)
        x = load_file(str(ckpt_path(ref, s, probe_step)))
        diff = max(float((x[k].cuda() - sd[k]).abs().max()) for k in x)
        rel = max(float((x[k].cuda() - sd[k]).norm() / x[k].norm().clamp(min=1e-12)) for k in x)
        eq.append({"seed": s, "step": probe_step, "max_abs_diff": diff, "max_rel_l2": rel, "within_tol": rel < 1e-3})
    out = {"cell": a.cell, "checkpoints_compared": compared, "bit_identical": not mismatches,
           "mismatches": mismatches[:20], "stacked_vs_unstacked": eq,
           "stacked_vs_unstacked_ok": all(e["within_tol"] for e in eq)}
    save_json(out, "step2", "determinism_check")
    register("train", f"determinism/{a.cell}", {"check": "determinism", "cell": a.cell}, process="p2",
             status="completed" if out["bit_identical"] else "failed", extra=out)
    print(out)
    if mismatches:
        raise SystemExit("determinism check FAILED: checkpoints differ; the run order is blocked")


if __name__ == "__main__":
    main()
