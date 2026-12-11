"""Training entry point for every grid in the run order.

  uv run python scripts/train.py anchor            # custom anchor, 5 seeds stacked
  uv run python scripts/train.py anchor_tl         # TransformerLens anchor, 1 seed
  uv run python scripts/train.py q2 [--only L2_mlp]
  uv run python scripts/train.py q1_pilot
  uv run python scripts/train.py q1 [--only dm8_dmlp256]
  uv run python scripts/train.py q1_dropout
Hydra-style overrides: --set train.steps=100 model.seeds=[0]
"""
from __future__ import annotations

import argparse
import json
import time

import phase0  # noqa: F401
from phase0.config import compose
from phase0.train.checkpoints import manifest, run_dir
from phase0.train.loop import train_with_restarts


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def done(group, name):
    m = manifest(run_dir(group, name))
    return bool(m) and "final_step" in m


def q2_cells(mc):
    for L in mc["depths"]:
        for d_mlp in mc["mlp"]:
            yield f"L{L}_{'mlp' if d_mlp else 'attn'}", dict(n_layers=L, d_model=mc["d_model"], n_heads=mc["n_heads"],
                                                              d_head=mc["d_head"], d_mlp=d_mlp, context=mc["context"],
                                                              vocab=mc["vocab"], init_std=mc["init_std"])


def q1_cell(mc, dm, dmlp, dropout=0.0):
    return dict(n_layers=mc["n_layers"], d_model=dm, n_heads=mc["n_heads"], d_head=mc["d_head"], d_mlp=dmlp,
                context=mc["context"], vocab=mc["vocab"], init_std=mc["init_std"], dropout=dropout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--only", default=None)
    ap.add_argument("--group", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if a.grid in ("anchor", "anchor_tl"):
        cfg = compose(a.set, model="anchor", train="default")
        mc, tc = cfg["model"], cfg["train"]
        mcfg = {k: mc[k] for k in ("n_layers", "d_model", "n_heads", "d_head", "d_mlp", "context", "vocab", "init_std")}
        group = a.group or "step1"
        if a.grid == "anchor":
            if not done(group, "anchor"):
                train_with_restarts(group, "anchor", "p2", mcfg, tc, mc["seeds"], log=log)
        else:
            from phase0.train.tl_anchor import train_tl_anchor

            if not done(group, "anchor_tl"):
                train_tl_anchor(group, "anchor_tl", mcfg, tc, seed=0, log=log)
    elif a.grid == "q2":
        cfg = compose(a.set, model="q2_depth", train="default")
        mc, tc = cfg["model"], {**cfg["train"], **cfg["model"]["train_overrides"]}
        for name, mcfg in q2_cells(mc):
            if a.only and name not in a.only.split(","):
                continue
            if not done(a.group or "step2", name):
                train_with_restarts(a.group or "step2", name, "p2", mcfg, tc, mc["seeds"], log=log)
    elif a.grid in ("q1", "q1_pilot", "q1_dropout"):
        cfg = compose(a.set, model="q1_grid", train="p3g")
        mc, tc = cfg["model"], cfg["train"]
        if a.grid == "q1_pilot":
            cells = [(dm, mc["pilot"]["d_mlp"], 0.0) for dm in mc["pilot"]["d_models"]]
            seeds, group = mc["pilot"]["seeds"], a.group or "step3_pilot"
        elif a.grid == "q1_dropout":
            da = mc["dropout_arm"]
            cells = [(dm, da["d_mlp"], da["dropout"]) for dm in da["d_models"]]
            seeds, group = mc["seeds"], a.group or "step3"
        else:
            # Largest-first ordering keeps the long jobs early; the control column is trained first.
            cells = [(dm, dmlp, 0.0) for dmlp in sorted(mc["d_mlps"], reverse=True) for dm in sorted(mc["d_models"], reverse=True)]
            seeds, group = mc["seeds"], a.group or "step3"
        for dm, dmlp, p in cells:
            name = f"dm{dm}_dmlp{dmlp}" + (f"_drop{p}" if p else "")
            if a.only and name not in a.only.split(","):
                continue
            if not done(group, name):
                tcc = dict(tc)
                # Re-plan from measured throughput (deviation logged): the plateau extension to max_steps is applied
                # only to the cells the Q1 rule and Step 4 depend on; other cells stop at the planned length and
                # record their plateau status.
                if dmlp != 256 and name not in mc.get("extend_cells", []):
                    tcc["max_steps"] = tcc["steps"]
                train_with_restarts(group, name, "p3g", q1_cell(mc, dm, dmlp, p), tcc, seeds, log=log)
    else:
        raise SystemExit(f"unknown grid {a.grid}")
    log(json.dumps({"finished": a.grid}))


if __name__ == "__main__":
    main()
