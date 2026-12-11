"""Step 3, repaired unimodality test (parametric; v4): re-score the existing Q1 models without retraining.

History: v2 (48 H1 bin centres) failed its planted gate on the 209-bin support; v3 (96 bin centres, planted bump
centres jittered within the bin) failed on the small supports (misfit of off-lattice bumps). v4 = sub-bin centre
lattice, and a support-level gate: only supports that pass the planted check enter the neuron-level test.
Columns named *_v2 hold the parametric statistic of the version being run (v1 = the failed fractal-support null).

Phases (run in order; each is resumable):
  prereg   freeze prereg/step3_unimodality_<VERSION>.yaml (rule + code hash) before any real map is scored
  planted  planted-neuron validation on every real component support (gate: 95% / 95% at sample SD 1)
  score    per model: parametric test on every saved act tuning map (layers 2-3, all components)
  report   Q1 rule, dropout arm, results/step3/unimodality_<VERSION>/{report.md, answer.json}
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import phase0  # noqa: F401
from phase0 import RESULTS
from phase0.analysis import unimodal_v2 as U
from phase0.analysis.squeeze_stats import dissimilar_modes
from phase0.prereg import freeze, load
from phase0.processes.mess3 import load_process
from phase0.registry import prereg_hash, register

VERSION = "v4"
PREREG = f"step3_unimodality_{VERSION}"
OUT = RESULTS / "step3" / f"unimodality_{VERSION}"
CELLS = RESULTS / "step3" / "cells"
CODE = ["scripts/step3_unimodality_v2.py", "src/phase0/analysis/unimodal_v2.py",
        "src/phase0/analysis/squeeze_stats.py"]
N_BOOT = 400
ALPHA = 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def supports():
    z = np.load(CELLS / "dm64_dmlp256_s0_maps.npz")
    return {int(k.split("c")[-1]): z[k] for k in z.files if k.startswith("counts")}


def phase_prereg():
    doc = freeze(PREREG, {
        "purpose": "Replace the v1 tuning-map null (failed its planted validation: 0% two-bump detection) with a "
                   "parametric one-bump vs two-bump test, then re-score the existing Step 3 models (no retraining). "
                   "v4 supersedes v2 and v3 (prereg/step3_unimodality_v2.yaml, _v3.yaml), whose all-support planted "
                   "gates failed; their partial scoring was stopped (results kept, not used).",
        "test": {"families": "see src/phase0/analysis/unimodal_v2.py docstring (H0: affine + one bump/ridge atom; "
                             "H1: affine + two separated positive bumps)",
                 "statistic": "T = (SSE0 - SSE1) / SSE1, count-weighted",
                 "null": f"parametric bootstrap from the H0 fit, sigma from min(SSE0, SSE1)/(n-7), {N_BOOT} draws",
                 "map_multimodal": f"p < alpha_map and H1 smaller/larger peak ratio >= {U.RATIO_MIN}",
                 "neuron_unimodal": "no multimodal map on any validated support; alpha_map = 0.05 / number of "
                                    "testable supports (fixed, Bonferroni)",
                 "tested_maps": f"act channel, layers 2-3 (indices 1, 2), components whose support has >= "
                                f"{U.MIN_BINS} occupied bins (n_b >= 30) AND passes the planted gate"},
        "planted_gate": {"supports": "the real component supports of the analysis set",
                         "shapes_unimodal": "Gaussian, anisotropic Gaussian, sigmoid ramp, ReLU ramp (+ affine); "
                                            "bump centres jittered within their bin",
                         "shapes_two_bump": "two Gaussians (s 0.06/0.1), separation >= 0.35, height ratio 0.5-1",
                         "sample_sd_primary": 1.0, "sample_sd_reported": [0.3, 3.0], "n_per_shape": 100,
                         "rule": "per support at sample SD 1 and alpha_map: unimodal shapes called unimodal >= 0.95 "
                                 "AND two-bump called multimodal >= 0.95 -> support validated",
                         "minimum": "Q1 is 'not measured' unless >= 4 supports are validated"},
        "q1_rule_v2": {
            "unimodal_fraction": "fraction of (layer, neuron) units in layers 2-3 called unimodal",
            "yes": "every d_model <= 12, d_mlp = 256 cell (non-learning excluded): in >= 4 of 5 seeds, unimodal "
                   "fraction >= the same-seed d_model = 64 control's minus 0.10 and nonlinear belief R2 >= 0.9 x "
                   "the control's (R2 unchanged from v1)",
            "no": "some such cell: mean unimodal fraction > 0.20 below the control's and > 0.5 of its multimodal "
                  "neurons have their extra modes on dissimilar components",
            "absolute_0.8": "reported, not judged",
            "gate": "fewer than 4 validated supports -> Q1 stays 'not measured'"},
        "dropout_arm": "mean over seeds of unimodal(dropout) - unimodal(no dropout), d_model 8 and 64, d_mlp 256",
    }, CODE)
    log("frozen", doc["analysis_code_sha256"][:16])


def phase_planted(n_each=100):
    OUT.mkdir(parents=True, exist_ok=True)
    sup = supports()
    n_testable = sum(int((c >= 30).sum() >= U.MIN_BINS) for c in sup.values())
    a = ALPHA / n_testable
    rows = []
    for sd in (1.0, 0.3, 3.0):
        rng = np.random.default_rng(int(sd * 1000))
        for c, cnt in sup.items():
            des = U.Designs(cnt)
            if not des.testable:
                rows.append({"sample_sd": sd, "component": c, "n_bins": des.n, "tested": False})
                continue
            maps, kinds = U.planted_maps(cnt, rng, n_each=n_each, sample_sd=sd)
            r = U.test_maps(des, maps, n_boot=N_BOOT, seed=c)
            mm = U.map_multimodal(r, a)
            one = kinds != "two_bump"
            row = {"sample_sd": sd, "component": c, "n_bins": des.n, "tested": True,
                   "one_bump_called_unimodal": float((~mm[one]).mean()),
                   "two_bump_called_multimodal": float(mm[~one].mean()) if (~one).any() else np.nan}
            row.update({f"unimodal_{k}": float((~mm[kinds == k]).mean()) for k in np.unique(kinds[one])})
            rows.append(row)
            log(row)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "planted.parquet", index=False)
    prim = df[(df.sample_sd == 1.0) & df.tested]
    valid = [int(r.component) for r in prim.itertuples()
             if r.one_bump_called_unimodal >= 0.95 and np.isfinite(r.two_bump_called_multimodal)
             and r.two_bump_called_multimodal >= 0.95]
    passed = len(valid) >= 4
    (OUT / "planted.json").write_text(json.dumps({"passed": passed, "alpha_map": a, "n_testable_supports": n_testable,
                                                  "validated_supports": valid}, indent=1))
    log("planted gate passed:", passed, "validated supports:", valid)


def score_model(path, sup, designs):
    stem = path.stem  # e.g. dm8_dmlp256_s0
    out_p = OUT / "models" / f"{stem}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    z = np.load(CELLS / f"{stem}_maps.npz")
    rows = []
    for key in z.files:
        if not key.startswith("L"):
            continue
        layer, comp = int(key[1]), int(key.split("_c")[1])
        if comp not in designs:  # support not validated by the planted gate
            continue
        des = designs[comp]
        r = U.test_maps(des, z[key], n_boot=N_BOOT, seed=1000 * layer + comp)
        for j in range(z[key].shape[0]):
            rows.append({"layer": layer, "neuron": j, "component": comp, "tested": bool(r["tested"][j]),
                         "T": r["T"][j], "p": r["p"][j], "ratio": r["ratio"][j]})
    df = pd.DataFrame(rows)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_p)  # atomic: a killed run never leaves a truncated cache file
    return df


def neuron_table(df, valid, alpha_map):
    out = []
    for layer, g in df[df.component.isin(valid)].groupby("layer"):
        res = {c: {"tested": gg.sort_values("neuron").tested.values, "p": gg.sort_values("neuron").p.values,
                   "ratio": gg.sort_values("neuron").ratio.values} for c, gg in g.groupby("component")}
        uni, n_t = U.neuron_unimodal(res, alpha_map)
        out.append(pd.DataFrame({"layer": layer, "neuron": np.arange(len(uni)), "unimodal": uni, "n_tested": n_t}))
    return pd.concat(out, ignore_index=True)


def phase_score(only=None):
    # Thread cap (env UNI_THREADS, default 14): concurrent full-CPU scoring + GPU work coincided with three host resets.
    torch.set_num_threads(int(os.environ.get("UNI_THREADS", "14")))
    sup = supports()
    designs = {c: U.Designs(cnt) for c, cnt in sup.items()}
    gate = json.loads((OUT / "planted.json").read_text())
    valid, alpha_map = gate["validated_supports"], gate["alpha_map"]
    proc = load_process("p3g")
    rows = []
    want = set(only.split(",")) if only else None  # comma-separated cell names; None = every model
    paths = sorted(p for p in CELLS.glob("*_s[0-9].json"))
    for p in paths:
        cell = p.stem.rsplit("_s", 1)[0]
        cached = (OUT / "models" / f"{p.stem}.parquet").exists()
        if want is not None and cell not in want and not cached:
            continue  # not requested and never scored: left out of scores.parquet
        t0 = time.time()
        meta = json.loads(p.read_text())
        df = score_model(p, sup, {c: d for c, d in designs.items() if c in valid})
        nt = neuron_table(df, valid, alpha_map)
        sel = np.load(CELLS / f"{p.stem}_selectivity.npy")
        multi = ~nt.sort_values(["layer", "neuron"]).unimodal.values
        diss = dissimilar_modes(sel, proc)
        rows.append({"cell": meta["cell"], "seed": meta["seed"], "d_model": meta["d_model"], "d_mlp": meta["d_mlp"],
                     "dropout": meta["dropout"], "non_learning": meta["non_learning"],
                     "nonlin_r2_b": meta.get("nonlin_r2_b"), "unimodal_v1": meta.get("unimodal_frac_act"),
                     "unimodal_v2": float(nt.unimodal.mean()),
                     "frac_multimodal_on_dissimilar_v2": float((multi & diss[: len(multi)]).sum() / max(multi.sum(), 1)),
                     "frac_maps_significant": float((df.tested & (df.p < alpha_map)).mean())})
        if not cached:
            log(p.stem, f"v1 {rows[-1]['unimodal_v1']:.3f} -> v2 {rows[-1]['unimodal_v2']:.3f}", f"{time.time() - t0:.0f}s")
    pd.DataFrame(rows).to_parquet(OUT / "scores.parquet", index=False)
    log(f"scores.parquet: {len(rows)} models")


def phase_report():
    pre = load(PREREG)
    planted = json.loads((OUT / "planted.json").read_text())
    pl = pd.read_parquet(OUT / "planted.parquet")
    sc = pd.read_parquet(OUT / "scores.parquet")
    main = sc[sc.dropout == 0]
    ctrl = main[(main.d_model == 64) & (main.d_mlp == 256)].set_index("seed")
    q1_rows = []
    for dm in (4, 6, 8, 12):
        c = main[(main.d_model == dm) & (main.d_mlp == 256)].set_index("seed")
        excluded = bool(c.non_learning.mean() > 0.5)
        ok = (c.unimodal_v2 >= ctrl.unimodal_v2 - 0.10) & (c.nonlin_r2_b >= 0.9 * ctrl.nonlin_r2_b)
        ok_uni = c.unimodal_v2 >= ctrl.unimodal_v2 - 0.10
        drop = float(ctrl.unimodal_v2.mean() - c.unimodal_v2.mean())
        q1_rows.append({"d_model": dm, "excluded_non_learning": excluded, "seeds_passing": int(ok.sum()),
                        "seeds_passing_unimodality_only": int(ok_uni.sum()),
                        "unimodal_v2": float(c.unimodal_v2.mean()), "control_unimodal_v2": float(ctrl.unimodal_v2.mean()),
                        "drop": drop, "abs_0.8_seeds": int((c.unimodal_v2 >= 0.8).sum()),
                        "nonlin_r2_b": float(c.nonlin_r2_b.mean()), "control_nonlin_r2_b": float(ctrl.nonlin_r2_b.mean()),
                        "frac_multimodal_on_dissimilar": float(c.frac_multimodal_on_dissimilar_v2.mean()),
                        "cell_yes": bool(ok.sum() >= 4),
                        "cell_no": bool(drop > 0.20 and c.frac_multimodal_on_dissimilar_v2.mean() > 0.5)})
    q1 = pd.DataFrame(q1_rows)
    inc = q1[~q1.excluded_non_learning]
    if not planted["passed"]:
        ans = "not measured"
    else:
        ans = "yes" if len(inc) and inc.cell_yes.all() else ("no" if len(inc) and inc.cell_no.any() else "undecided")
    dr = []
    for cell in sc[sc.dropout > 0].cell.unique():
        base = cell.replace("_drop0.1", "")
        for s in sc[sc.cell == cell].seed:
            a = sc[(sc.cell == cell) & (sc.seed == s)].unimodal_v2.iloc[0]
            b = sc[(sc.cell == base) & (sc.seed == s)].unimodal_v2.iloc[0]
            dr.append({"cell": base, "seed": s, "uni_dropout": a, "uni_no_dropout": b, "diff": a - b})
    dr = pd.DataFrame(dr)
    grid = main.groupby(["d_model", "d_mlp"])[["unimodal_v1", "unimodal_v2", "frac_maps_significant"]].mean()
    answer = {"q1": ans, "planted_passed": planted["passed"], "alpha_map": planted["alpha_map"],
              "control_unimodal_v2": float(ctrl.unimodal_v2.mean()),
              "dropout_diff_mean": float(dr["diff"].mean()) if len(dr) else None,
              "prereg_hash": prereg_hash(PREREG.removeprefix("step")), "version": VERSION}
    (OUT / "answer.json").write_text(json.dumps(answer, indent=1))
    lines = [f"# Step 3, repaired unimodality test ({VERSION})", "",
             f"Prereg `prereg/{PREREG}.yaml` frozen {pre['frozen_at']} (hash `{answer['prereg_hash']}`), "
             "before any real map was scored.", "",
             "## Planted validation on the real supports", "",
             f"Gate (sample SD 1, every testable support, 95% / 95%): **{'pass' if planted['passed'] else 'FAIL'}**; "
             f"per-map α = {planted['alpha_map']:.4f}.", "", pl.round(3).to_markdown(index=False), "",
             "## Q1 rule v2", "", f"Answer: **{ans}**", "", q1.round(4).to_markdown(index=False), "",
             "## Dropout arm (v2 statistic)", "", dr.round(4).to_markdown(index=False) if len(dr) else "(none)", "",
             "## Grid: unimodal fraction v1 (failed null) vs v2", "", grid.round(3).to_markdown(), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    register("squeeze", f"step3/unimodality_{VERSION}", {"step": 3, "test": f"parametric {VERSION}"},
             prereg=answer["prereg_hash"], extra=answer)
    log(answer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["prereg", "planted", "score", "report"])
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    {"prereg": phase_prereg, "planted": phase_planted, "score": lambda: phase_score(a.only),
     "report": phase_report}[a.phase]()


if __name__ == "__main__":
    main()
