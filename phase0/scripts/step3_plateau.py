"""Train-to-plateau follow-up for Step 3/4.

The d_mlp = 256 column (d_model 4..64) and the four Step 4 cells are retrained in group step3_plateau with the
spec's plateau rule (30k planned; extend to 60k unless every seed's excess moved < 1e-5 over the last 5k steps).
The LR is constant and data/initialisation are seeded per step, so the first 30k steps reproduce the original runs
(checked here: 30k checkpoint hashes vs the original final checkpoints). The plateaued models are then re-scored:

  analyze      Step 3 per-model analysis (readouts, nonlinear probe, tuning maps, Set C four-way, Set D; no MAttr)
  unimodality  frozen v4 parametric unimodality test + Q1 rule on the plateau models
  step4        Step 4 corridor grid + registered mechanism-change rule on the plateau models
  logdomain    log-domain readouts on the plateau models
  report       30k vs plateau comparison -> results/step3_plateau/report.md

  uv run python scripts/step3_plateau.py --phase analyze|unimodality|step4|logdomain|report|all
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import step3_analysis as s3  # noqa: E402
import step3_logdomain as ld  # noqa: E402
import step3_unimodality_v2 as uv  # noqa: E402
import step4_analysis as s4  # noqa: E402

import phase0  # noqa: E402,F401
from phase0 import RESULTS  # noqa: E402
from phase0.prereg import load  # noqa: E402
from phase0.processes.datasets import analysis_set  # noqa: E402
from phase0.processes.mess3 import load_process  # noqa: E402
from phase0.processes.sets import load_meta  # noqa: E402
from phase0.train.checkpoints import load_model, manifest, run_dir  # noqa: E402

GROUP = "step3_plateau"
OUT = RESULTS / GROUP
CELLS = [f"dm{d}_dmlp256" for d in (4, 6, 8, 12, 24, 64)] + ["dm64_dmlp32", "dm8_dmlp32"]
SEEDS = [0, 1, 2, 3, 4]
UNI = "unimodality_v4"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def trained(cell):
    return bool(manifest(run_dir(GROUP, cell)).get("final_step"))


def phase_analyze(proc, an):
    s3.CELL_DIR = OUT / "cells"
    s3.CELL_DIR.mkdir(parents=True, exist_ok=True)
    thr = load("step3")["pilot"]["four_way_thresholds"]
    for cell in CELLS:
        if not trained(cell):
            log(f"{cell} not trained yet; skipped")
            continue
        for s in SEEDS:
            # v1 fractal-support null is superseded (failed planted validation): 50 draws only, not used
            s3.analyze_model(cell, s, proc, an, steps_mattr=0, n_draws=50, group=GROUP, do_mattr=False, thr=thr)
            log(f"analyzed {cell} s{s}")


def phase_unimodality():
    uv.CELLS = OUT / "cells"
    uv.OUT = OUT / UNI
    uv.VERSION = f"{uv.VERSION}_plateau"
    uv.OUT.mkdir(parents=True, exist_ok=True)
    for f in ("planted.json", "planted.parquet"):  # same supports and frozen test: the gate result carries over
        shutil.copy(RESULTS / "step3" / UNI / f, uv.OUT / f)
    uv.phase_score()
    uv.phase_report()


def phase_step4(proc, an):
    s4.GROUP, s4.STEP = GROUP, "step4_plateau"
    W = int(load_meta(proc, "wprobe")["W"])
    s4.grid(proc, an, W)
    s4.report(proc)


def phase_logdomain(proc, an):
    ld.OUT = OUT / "logdomain"
    ld.OUT.mkdir(parents=True, exist_ok=True)
    for cell in CELLS:
        for s in SEEDS:
            p = ld.OUT / f"p3g_{cell}_s{s}.parquet"
            if p.exists() or not trained(cell):
                continue
            m = load_model(run_dir(GROUP, cell), s)
            for q in m.parameters():
                q.requires_grad_(False)
            df = pd.DataFrame(ld.score_model(m, an, proc.n_comp))
            df["process"], df["cell"], df["seed"], df["d_model"], df["d_mlp"] = "p3g", cell, s, m.cfg.d_model, m.cfg.d_mlp
            df.to_parquet(p.with_suffix(".tmp"), index=False)
            p.with_suffix(".tmp").replace(p)  # atomic against crashes
            log(f"logdomain {cell} s{s}")
    ld.report(None)


def plateau_status(cell, seed, window=5000, tol=1e-5):
    """Excess change over the last `window` steps of the run (from metrics.jsonl)."""
    rows = [json.loads(x) for x in (run_dir(GROUP, cell) / "metrics.jsonl").read_text().splitlines()]
    h = {r["step"]: r["excess"] for r in rows if r["seed"] == seed}
    end = max(h)
    prev = h.get(end - window)
    return end, h[end], (prev is not None and abs(h[end] - prev) < tol)


def phase_report():
    rows = []
    for cell in CELLS:
        mo, mp = manifest(run_dir("step3", cell)), manifest(run_dir(GROUP, cell))
        for s in SEEDS:
            j0 = json.loads((RESULTS / "step3" / "cells" / f"{cell}_s{s}.json").read_text())
            j1 = json.loads((OUT / "cells" / f"{cell}_s{s}.json").read_text())
            end, ex_end, plat_end = plateau_status(cell, s)
            h0 = mo["checkpoints"][str(s)].get(str(mo["final_step"]))
            h1 = mp["checkpoints"][str(s)].get("30000")
            rows.append({"cell": cell, "seed": s, "final_step": end, "excess_30k": j0["excess"], "excess_end": ex_end,
                         "plateau_at_30k": mo["plateau_status_at_planned_end"].get(str(s)), "plateau_at_end": plat_end,
                         # warm-started cells copy the original 30k files: identity there is not evidence
                         "ckpt30k_identical": (h0 == h1) if (h0 and h1 and not mp.get("warm_start")) else None,
                         "lin_r2_b_30k": j0["lin_r2_b"], "lin_r2_b_end": j1["lin_r2_b"],
                         "nonlin_r2_b_30k": j0["nonlin_r2_b"], "nonlin_r2_b_end": j1["nonlin_r2_b"],
                         **{f"setc_{k}_30k": v for k, v in j0["four_way"]["fractions"].items()},
                         **{f"setc_{k}_end": v for k, v in j1["four_way"]["fractions"].items()}})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "comparison.parquet", index=False)
    by_cell = df.groupby("cell").agg(final_step=("final_step", "max"), excess_30k=("excess_30k", "mean"),
                                     excess_end=("excess_end", "mean"), plateau_30k=("plateau_at_30k", "sum"),
                                     plateau_end=("plateau_at_end", "sum"), lin_30k=("lin_r2_b_30k", "mean"),
                                     lin_end=("lin_r2_b_end", "mean"), nonlin_30k=("nonlin_r2_b_30k", "mean"),
                                     nonlin_end=("nonlin_r2_b_end", "mean"))
    setc = df.groupby("cell")[[c for c in df.columns if c.startswith("setc_")]].mean()
    u30 = json.loads((RESULTS / "step3" / UNI / "answer.json").read_text())
    uend = json.loads((OUT / UNI / "answer.json").read_text())
    q30 = pd.read_parquet(RESULTS / "step3" / UNI / "scores.parquet")
    qend = pd.read_parquet(OUT / UNI / "scores.parquet")
    uni = (q30[q30.cell.isin(CELLS) & (q30.dropout == 0)].groupby("cell").unimodal_v2.mean().rename("unimodal_30k")
           .to_frame().join(qend.groupby("cell").unimodal_v2.mean().rename("unimodal_end"), how="outer"))
    s4a = json.loads((RESULTS / "step4" / "answer.json").read_text())
    s4b = json.loads((RESULTS / "step4_plateau" / "answer.json").read_text())
    ident = df.ckpt30k_identical.dropna()
    lines = ["# Train-to-plateau follow-up (Step 3/4 decision column)", "",
             f"Cells: {', '.join(CELLS)}; seeds 0-4; plateau rule from the spec (extend 30k -> 60k unless every seed "
             "moved < 1e-5 over the last 5k steps).", "",
             f"Determinism: the 30k checkpoint of the retrained run is bit-identical to the original final checkpoint "
             f"for {int(ident.sum())}/{len(ident)} seed-runs recomputed from step 0. Warm-started cells "
             f"({', '.join(c for c in CELLS if manifest(run_dir(GROUP, c)).get('warm_start')) or 'none'}) continue "
             "from the original 30k weights with Adam moments re-estimated by a 1k-step lr = 0 pass "
             "(prereg/deviations.yaml).", "",
             "## Training and readouts (mean over seeds; plateau counts are seeds)", "", by_cell.round(4).to_markdown(), "",
             f"## Unimodality (frozen {UNI} test)", "", uni.round(3).to_markdown(), "",
             f"Q1 ({UNI} rule): 30k **{u30['q1']}** -> plateau **{uend['q1']}**.", "",
             "## Set C four-way diagnosis (fractions; pilot-frozen thresholds)", "", setc.round(3).T.to_markdown(), "",
             "## Step 4 mechanism-change rule", "", f"30k: {json.dumps(s4a['mechanism_change_w'])}", "",
             f"plateau: {json.dumps(s4b['mechanism_change_w'])}", "",
             "Log-domain readouts on the plateau models: `results/step3_plateau/logdomain/report.md`."]
    (OUT / "report.md").write_text("\n".join(lines))
    (OUT / "answer.json").write_text(json.dumps({
        "q1_30k": u30["q1"], "q1_plateau": uend["q1"], "planted_passed": uend.get("planted_passed"),
        "mechanism_change_w_30k": s4a["mechanism_change_w"], "mechanism_change_w_plateau": s4b["mechanism_change_w"],
        "seeds_plateaued_end": int(df.plateau_at_end.sum()), "seed_runs": int(len(df)),
        "ckpt30k_identical": f"{int(ident.sum())}/{len(ident)}"}, indent=1))
    log("report written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    a = ap.parse_args()
    proc = load_process("p3g")
    an = analysis_set(proc, 4096)
    if a.phase in ("analyze", "all"):
        phase_analyze(proc, an)
    if a.phase in ("unimodality", "all"):
        phase_unimodality()
    if a.phase in ("step4", "all"):
        phase_step4(proc, an)
    if a.phase in ("logdomain", "all"):
        phase_logdomain(proc, an)
    if a.phase in ("report", "all"):
        phase_report()


if __name__ == "__main__":
    main()
