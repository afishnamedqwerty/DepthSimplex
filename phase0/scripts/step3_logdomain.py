"""Log-domain readout test (exploratory follow-up to Step 3).

Hypothesis: w is aggregated from per-column log-likelihood ratios, so the residual stream carries log-domain regime
coordinates and the probability-domain belief is a softmax of them. Then linear probability-domain readouts must
degrade with the number of components (8 in P3-G, 2 in P2) while linear log-domain readouts do not.

For every P3-G grid model (and the P2 L2_mlp models as a 2-component contrast), at every residual site, ridge
readouts (fit on analysis sequences 0..2047, scored on 2048..4095, positions 1..T-1) of
  prob domain : w, b
  log domain  : clr(w) = log w - mean log w,  clr(b),  per-component logit(w_c)   (probabilities floored at FLOOR)
  composed    : softmax(linear clr(w) prediction) scored against w; softmax(linear clr(b)) scored against b
R² is variance-weighted over output dims.

  uv run python scripts/step3_logdomain.py [--only dm8_dmlp256]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import phase0  # noqa: F401
from phase0 import RESULTS
from phase0.analysis.common import DEV, capture_sites, fit_site_readout
from phase0.analysis.readouts import r2
from phase0.processes.datasets import analysis_set
from phase0.processes.mess3 import load_process
from phase0.train.checkpoints import load_model, run_dir

N_FIT = 2048
FLOORS = (1e-3, 1e-6)
OUT = RESULTS / "step3" / "logdomain"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def targets(belief: np.ndarray, n_comp: int, floor: float) -> dict[str, torch.Tensor]:
    b = belief.astype(np.float64)
    w = b.reshape(*b.shape[:-1], n_comp, 3).sum(-1)
    lw = np.log(np.maximum(w, floor))
    lb = np.log(np.maximum(b, floor))
    wc = np.clip(w, floor, 1 - floor)
    t = {"w": w, "b": b, "clr_w": lw - lw.mean(-1, keepdims=True), "clr_b": lb - lb.mean(-1, keepdims=True),
         "logit_w": np.log(wc) - np.log1p(-wc)}
    return {k: torch.as_tensor(v, dtype=torch.float32, device=DEV) for k, v in t.items()}


def score_model(m, an, n_comp) -> list[dict]:
    """One residual site captured at a time (the GPU is shared with training)."""
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, len(an["tokens"]))
    Ts = {floor: targets(an["belief"][:, 1:], n_comp, floor) for floor in FLOORS}
    ev_t = torch.as_tensor(ev, device=DEV)
    rows = []
    for s in m.residual_sites():
        X = capture_sites(m, an["tokens"], [s])[s]
        for floor in FLOORS:
            T = Ts[floor]
            w_ev = T["w"][ev_t].reshape(-1, n_comp)
            b_ev = T["b"][ev_t].reshape(-1, T["b"].shape[-1])
            rec = {"site": s, "floor": floor}
            for name in ("w", "b", "clr_w", "clr_b", "logit_w"):
                if floor != FLOORS[0] and name in ("w", "b"):
                    continue  # probability-domain targets do not depend on the floor
                _, score, pred = fit_site_readout(X, T[name], fit, ev)
                rec[f"lin_{name}"] = score
                if name == "clr_w":
                    rec["softmax_clr_w_vs_w"] = r2(pred.double().softmax(-1), w_ev)
                if name == "clr_b":
                    rec["softmax_clr_b_vs_b"] = r2(pred.double().softmax(-1), b_ev)
                del pred
            rows.append(rec)
        del X
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in sorted((RESULTS / "step3" / "cells").glob("*_s[0-9].json")):
        meta = json.loads(p.read_text())
        if meta["dropout"] == 0:
            jobs.append(("p3g", "step3", meta["cell"], meta["seed"], meta["d_model"], meta["d_mlp"]))
    jobs += [("p2", "step2", "L2_mlp", s, None, None) for s in range(5)]
    procs = {k: load_process(k) for k in ("p3g", "p2")}
    ans = {k: analysis_set(procs[k], 4096) for k in procs}
    for pk, group, cell, seed, dm, dmlp in jobs:
        if a.only and a.only not in cell:
            continue
        out_p = OUT / f"{pk}_{cell}_s{seed}.parquet"
        if out_p.exists():
            continue
        m = load_model(run_dir(group, cell), seed)
        for q in m.parameters():
            q.requires_grad_(False)
        rows = score_model(m, ans[pk], procs[pk].n_comp)
        df = pd.DataFrame(rows)
        df["process"], df["cell"], df["seed"], df["d_model"], df["d_mlp"] = pk, cell, seed, dm or m.cfg.d_model, dmlp or m.cfg.d_mlp
        df.to_parquet(out_p.with_suffix(".tmp"), index=False)
        out_p.with_suffix(".tmp").replace(out_p)  # atomic against crashes
        fin = df[(df.site == m.residual_sites()[-1]) & (df.floor == FLOORS[0])].iloc[0]
        log(f"{pk} {cell} s{seed}: final lin_w {fin.lin_w:.3f} lin_clr_w {fin.lin_clr_w:.3f} "
            f"softmax(clr_w)->w {fin.softmax_clr_w_vs_w:.3f} | lin_b {fin.lin_b:.3f} softmax(clr_b)->b {fin.softmax_clr_b_vs_b:.3f}")
        del m
    report()


def report(cells_table: Path | None = RESULTS / "step3" / "cells.parquet"):
    df = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("*_s[0-9].parquet"))], ignore_index=True)
    df.to_parquet(OUT / "logdomain.parquet", index=False)
    # final residual site = last resid_post.<l>
    fin_site = df.groupby(["process", "cell", "seed"]).site.transform(
        lambda s: max((x for x in s.unique() if x.startswith("resid_post")), key=lambda x: int(x.split(".")[1])))
    f = df[(df.site == fin_site)]
    cols = ["lin_w", "lin_clr_w", "lin_logit_w", "softmax_clr_w_vs_w", "lin_b", "lin_clr_b", "softmax_clr_b_vs_b"]
    hi = f[f.floor == FLOORS[0]].copy()
    lo = f[f.floor == FLOORS[1]][["process", "cell", "seed", "lin_clr_w", "softmax_clr_w_vs_w", "lin_clr_b",
                                  "softmax_clr_b_vs_b"]]
    hi = hi.merge(lo, on=["process", "cell", "seed"], suffixes=("", "_floor1e-6"))
    tab = hi.groupby(["process", "d_model", "d_mlp"])[cols + ["lin_clr_w_floor1e-6", "softmax_clr_w_vs_w_floor1e-6"]].mean()
    cells = pd.read_parquet(cells_table) if cells_table is not None and cells_table.exists() else None
    if cells is not None and "nonlin_r2_b" in cells:
        nl = cells[cells.dropout == 0].groupby(["d_model", "d_mlp"]).nonlin_r2_b.mean()
        tab = tab.join(nl.rename("nonlin_r2_b (Step 3 MLP probe)"), on=["d_model", "d_mlp"])
    by_site = df[(df.floor == FLOORS[0]) & df.site.str.startswith("resid_post")].groupby(
        ["process", "d_model", "d_mlp", "site"])[["lin_w", "lin_clr_w", "softmax_clr_w_vs_w"]].mean()
    lines = ["# Log-domain readout test (exploratory)", "",
             f"Final residual site; probabilities floored at {FLOORS[0]} for log targets (columns *_floor1e-6 use "
             f"{FLOORS[1]}). R² held-out, variance-weighted. `softmax_clr_*` = softmax of the linear clr prediction, "
             "scored against the probability-domain target.", "", tab.round(3).to_markdown(), "",
             "## By residual site (floor 1e-3)", "", by_site.round(3).to_markdown()]
    (OUT / "report.md").write_text("\n".join(lines))
    log("report written")


if __name__ == "__main__":
    main()
