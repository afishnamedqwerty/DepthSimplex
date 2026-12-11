"""Step 1b: confirmatory anchor re-run on fresh seeds 5-9, scored against prereg/step1b.yaml.

  uv run python scripts/step1b_analysis.py --phase curves|validation|report|all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import step1_analysis as s1  # noqa: E402

import phase0  # noqa: E402,F401
from phase0.analysis import interchange as ich  # noqa: E402
from phase0.analysis.accounting import direct_path_accounting  # noqa: E402
from phase0.analysis.common import (DEV, capture_sites, fit_site_readout, grid_pairs, out_dir, pair_tensors,  # noqa: E402
                                    save_json, save_table)
from phase0.analysis.mattr import MAttrConfig, MAttrProblem, train_mattr  # noqa: E402
from phase0.analysis.patch_grid import patch_grid  # noqa: E402
from phase0.analysis.units import transition_z  # noqa: E402
from phase0.prereg import load  # noqa: E402
from phase0.processes.datasets import analysis_set, eval_set  # noqa: E402
from phase0.processes.mess3 import load_process  # noqa: E402
from phase0.processes.sets import load_meta  # noqa: E402
from phase0.registry import prereg_hash, register  # noqa: E402
from phase0.train.checkpoints import list_checkpoints, load_model, manifest, run_dir  # noqa: E402

STEP = "step1b"
SEEDS = [5, 6, 7, 8, 9]
N_FIT = s1.N_FIT
FINAL = "resid_post.3"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def curves(proc, an):
    Y = torch.as_tensor(an["belief"][:, 1:]).to(DEV)
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, len(an["tokens"]))
    evs = eval_set(proc)
    ev_tok = torch.as_tensor(evs["tokens"]).long().to(DEV)
    bayes = float(evs["bayes_loss"].mean())
    rows = []
    rdir = run_dir(STEP, "anchor")
    sites = ["resid_pre.0"] + [f"{k}.{l}" for l in range(4) for k in ("resid_mid", "resid_post")]
    for seed in SEEDS:
        for step in list_checkpoints(rdir, seed):
            model = load_model(rdir, seed, step)
            X = capture_sites(model, an["tokens"], sites)
            with torch.no_grad():
                tot = 0.0
                for b0 in range(0, len(ev_tok), 512):
                    tk = ev_tok[b0:b0 + 512]
                    lg = model(tk)
                    tot += float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 4).float(),
                                                                   tk[:, 1:].reshape(-1).long(), reduction="sum"))
                excess = tot / (len(ev_tok) * (ev_tok.shape[1] - 1)) - bayes
            for s in sites:
                _, score, _ = fit_site_readout(X[s], Y, fit, ev)
                rows.append({"run": "anchor", "seed": seed, "step": step, "site": s, "r2": score, "excess": excess})
            log(f"s{seed} step {step}: excess {excess:.2e} r2(final) {rows[-1]['r2']:.4f}")
            del model, X
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    save_table(df, STEP, "readout_curves")
    return df


def falling_slopes(df):
    """OLS of log(1-R²) on log(excess), falling phase only: step >= 1 and excess > 2 x the seed's final excess."""
    rows = []
    for (run, seed, site), g in df.groupby(["run", "seed", "site"]):
        fin = g.loc[g.step.idxmax(), "excess"]
        h = g[(g.step >= 1) & (g.excess > 2 * max(fin, 1e-9)) & (g.r2 < 1)]
        if len(h) < 4:
            continue
        x, y = np.log(h.excess.values), np.log(1 - h.r2.values)
        b = np.polyfit(x, y, 1)
        rows.append({"run": run, "seed": seed, "site": site, "slope": float(b[0]), "n_ckpts": len(h),
                     "r_fit": float(np.corrcoef(x, y)[0, 1])})
    return pd.DataFrame(rows)


def cold_vs_cold(model, proc, rid, kind, Pf, Pe, S_cold, k_star, seed, steps):
    """A second cold MAttr run (different seed) on the same problem -> Spearman with the first (noise ceiling)."""
    zfn = transition_z(rid[model.residual_sites()[-1]], proc, kind)
    decoders = {s: rid[s] for s in [f"resid_post.{l}" for l in range(1, model.cfg.n_layers)]}
    base = torch.cat([Pf["base_t"], Pe["base_t"]])
    src = torch.cat([Pf["src_t"], Pe["src_t"]])
    t = torch.cat([Pf["t_t"], Pe["t_t"]])
    prob = MAttrProblem(model, zfn, decoders, proc, base, src, t)
    S2 = train_mattr(prob, torch.arange(len(Pf["t"]), device=DEV), MAttrConfig(steps=steps, k_dist="uniform",
                                                                                seed=seed + 1000), None)
    k = max(k_star, 10)
    idx = np.array(sorted(set(np.argsort(-S_cold)[:k].tolist()) | set(np.argsort(-S2)[:k].tolist())))
    return {"transition": kind, "rho_cold_cold_topk": float(spearmanr(S_cold[idx], S2[idx]).correlation),
            "rho_cold_cold_all": float(spearmanr(S_cold, S2).correlation)}


def validation(proc, an, mattr_steps):
    per = out_dir(STEP) / "per_seed"
    per.mkdir(parents=True, exist_ok=True)
    W = int(load_meta(proc, "wprobe")["W"])
    A_fit, A_ev = pair_tensors(proc, "A", 0), pair_tensors(proc, "A", 1)
    B_fit, B_ev = pair_tensors(proc, "B", 0), pair_tensors(proc, "B", 1)
    GB = grid_pairs(proc, "B", 1)
    tokens_acc = torch.as_tensor(an["tokens"][N_FIT:N_FIT + 1024]).long().to(DEV)
    for seed in SEEDS:
        done = per / f"seed{seed}.pkl"
        if done.exists():
            continue
        model = load_model(run_dir(STEP, "anchor"), seed)
        for p in model.parameters():
            p.requires_grad_(False)
        rid, eps, r2s = s1.final_readouts(model, an, proc)
        log(f"seed {seed}: final R² " + json.dumps({k: round(v, 4) for k, v in r2s.items()}))
        cc = s1.clamp_consistency(model, rid, eps, an, seed=seed)
        # coupling by path patching (decoded w at the final site + next-token distribution)
        zf = {"w": transition_z(rid[FINAL], proc, "w")}
        unions = [("1..3", [1, 2, 3], "distant"), ("1..3", [1, 2, 3], "all"), ("0..3", [0, 1, 2, 3], "distant")]
        pg = patch_grid(model, zf, GB["base_t"], GB["src_t"], GB["t_t"], W, batch=128, unions=unions)
        pg["seed"] = seed
        cpl = pg[(pg.layer == "1..3") & (pg.cols == "distant")]
        log(f"  coupling (layers 1..3, distant): TF_w {cpl.tf_w.mean():.3f} TF_next {cpl.tf_next.mean():.3f}")
        effects, rows_mattr, cc_rows = {}, [], []
        for kind, (Pf, Pe) in (("w", (B_fit, B_ev)), ("eta", (A_fit, A_ev))):
            zfn = transition_z(rid[FINAL], proc, kind)
            res = ich.interchange_effects(model, zfn, Pe["base_t"], Pe["src_t"], Pe["t_t"])
            tab = ich.effects_table(res)
            effects[kind] = tab.effect.values
            r, sc = s1.mattr_suite(model, proc, rid, kind, Pf, Pe, effects[kind], seed, mattr_steps)
            for x in r:
                x["seed"] = seed
            rows_mattr += r
            k_cold = next(x["k_star"] for x in r if x["init"] == "cold" and x["k_dist"] == "uniform")
            ccv = cold_vs_cold(model, proc, rid, kind, Pf, Pe, sc[f"{kind}/uniform/cold"], k_cold, seed, mattr_steps)
            ccv["seed"] = seed
            cc_rows.append(ccv)
            log(f"  {kind}: cold-vs-cold rho {ccv['rho_cold_cold_topk']:.3f}")
        dpa, dpa_tab = direct_path_accounting(model, rid[FINAL], tokens_acc)
        dpa_tab["seed"] = seed
        log(f"  direct-path accounting rho fraction {dpa['rho_fraction']:.4f}")
        pd.to_pickle({"seed": seed, "r2s": r2s, "clamp": cc, "patch": pg, "mattr": rows_mattr, "cold_cold": cc_rows,
                      "dpa": dpa, "dpa_tab": dpa_tab}, done.with_suffix(".tmp"))
        done.with_suffix(".tmp").replace(done)  # atomic against crashes
        del model
        torch.cuda.empty_cache()


def report():
    od = out_dir(STEP)
    pre = load("step1b")
    cur = pd.read_parquet(od / "readout_curves.parquet")
    parts = [pd.read_pickle(od / "per_seed" / f"seed{s}.pkl") for s in SEEDS]
    fin = cur[cur.step == cur.groupby("seed").step.transform("max")]
    fin_site = fin[fin.site == FINAL].set_index("seed").r2
    best = fin.groupby("seed").r2.max()
    unt = cur[(cur.step == 1) & (cur.site == FINAL)].set_index("seed").r2
    l1 = (fin[fin.site == "resid_post.0"].set_index("seed").r2
          - cur[(cur.step == 1) & (cur.site == "resid_post.0")].set_index("seed").r2).abs()
    man = manifest(run_dir(STEP, "anchor"))
    exc = {s: man["final"][str(s)]["excess"] for s in SEEDS}
    c1 = pd.read_parquet(out_dir("step1") / "readout_curves.parquet")
    tl = c1[(c1.run == "anchor_tl") & (c1.site == FINAL)]
    tl_r2 = float(tl[tl.step == tl.step.max()].r2.iloc[0])
    pg = pd.concat([p["patch"] for p in parts])
    cpl = pg[(pg.layer == "1..3") & (pg.cols == "distant")].groupby("seed")[["tf_w", "tf_next"]].mean()
    mat = pd.DataFrame([r for p in parts for r in p["mattr"]])
    m_ok = []
    for s in SEEDS:
        ms = mat[mat.seed == s]
        ok = True
        for tr in ("w", "eta"):
            mt = ms[ms.transition == tr]
            best_cpr = mt[mt.k_dist.isin(["uniform", "loguniform"])].cpr.max()
            ex_cpr = mt[mt.init == "exhaustive_ranking"].cpr.iloc[0]
            ok &= bool(best_cpr >= ex_cpr - 0.05)
        m_ok.append(ok)
    dpa = pd.Series({p["seed"]: p["dpa"]["rho_fraction"] for p in parts})
    checks = [
        ("Final-site belief R² (resid_post.3)", "≥ 0.975, 5/5 seeds", f"{fin_site.round(4).tolist()}",
         bool((fin_site >= 0.975).all())),
        ("Final excess loss", "≤ 5e-4 every seed", f"{[f'{v:.2e}' for v in exc.values()]}",
         bool(all(v <= 5e-4 for v in exc.values()))),
        ("Untrained R² (step 1, final site)", "0.40–0.50", f"{unt.round(4).tolist()}",
         bool(((unt >= 0.4) & (unt <= 0.5)).all())),
        ("Custom vs TL (final site)", "|mean custom − TL| ≤ 0.01", f"{abs(fin_site.mean() - tl_r2):.4f} (TL {tl_r2:.4f})",
         bool(abs(fin_site.mean() - tl_r2) <= 0.01)),
        ("Layer 1 R² vs untrained", "within 0.05", f"max |Δ| = {l1.max():.4f}", bool(l1.max() <= 0.05)),
        ("Coupling by path patching (layers 1..3, distant)", "TF_w and TF_next ≥ 0.8, 5/5 seeds",
         f"TF_w {cpl.tf_w.round(3).tolist()}, TF_next {cpl.tf_next.round(3).tolist()}",
         bool(((cpl.tf_w >= 0.8) & (cpl.tf_next >= 0.8)).all())),
        ("MAttr faithfulness (best run CPR ≥ exhaustive − 0.05)", "both transitions, ≥ 4/5 seeds",
         f"seeds passing {sum(m_ok)}/5", bool(sum(m_ok) >= 4)),
        ("Direct-path accounting ρ fraction", "≤ 0.05 every seed", f"{dpa.round(4).tolist()}", bool((dpa <= 0.05).all())),
    ]
    tab = pd.DataFrame(checks, columns=["check", "threshold", "observed", "pass"])
    save_table(tab, STEP, "acceptance")
    passed = bool(tab["pass"].all())
    # reported, not judged
    per_layer = fin[fin.site.str.startswith("resid")].pivot_table(index="seed", columns="site", values="r2")
    sl_new = falling_slopes(cur)
    sl_old = falling_slopes(c1)
    sl = pd.concat([sl_new.assign(seeds="5-9 (step1b)"), sl_old.assign(seeds="0-4 / TL (step1, exploratory)")])
    save_table(sl, STEP, "slopes_falling")
    slope_tab = sl[sl.site.str.startswith("resid_post")].groupby(["seeds", "run", "site"]).slope.agg(["mean", "std", "count"])
    cc = pd.DataFrame([r for p in parts for r in p["cold_cold"]])
    rho_ex = mat[(mat.init == "cold") & (mat.k_dist == "uniform")][["seed", "transition", "spearman_topk"]]
    ceil = cc.merge(rho_ex, on=["seed", "transition"])
    ceil["ratio_to_ceiling"] = ceil.spearman_topk / ceil.rho_cold_cold_topk
    clamp = pd.DataFrame([{"seed": p["seed"], **p["clamp"]} for p in parts])
    dpa_tab = pd.concat([p["dpa_tab"] for p in parts]).groupby("sublayer")[["direct_share", "mean_write_l1"]].mean()
    pg_tab = pg.groupby(["layer", "cols"])[["tf_w", "tf_next"]].mean()
    lines = ["# Step 1b report: confirmatory anchor on fresh seeds 5–9", "",
             f"Prereg `prereg/step1b.yaml` frozen {pre['frozen_at']} before training (hash `{prereg_hash('1b')}`).", "",
             f"**Step 1b {'PASSES' if passed else 'FAILS'}.**", "", "## Acceptance", "", tab.to_markdown(index=False), "",
             "## Reported, not judged", "", "### Per-layer belief R² at the final checkpoint", "",
             per_layer.round(4).to_markdown(), "", f"Best site per seed: {best.round(4).tolist()}", "",
             "### Log-log slope of (1 − R²) vs excess, falling phase only (excess > 2 × final)", "",
             slope_tab.round(3).to_markdown(), "", "Published: ≈ 0.6.", "",
             "### MAttr vs exhaustive and screen (mean over seeds)", "",
             mat.groupby(["transition", "k_dist", "init"])[["k_star", "cpr", "compactness", "spearman_topk"]].mean().round(3).to_markdown(),
             "", "### MAttr cold-vs-cold noise ceiling", "", ceil.round(3).to_markdown(index=False), "",
             "### Path-patching grid (Set B, shared decision token; mean over seeds)", "", pg_tab.round(3).to_markdown(), "",
             "### Direct-path shares onto the final decoder (mean over seeds)", "", dpa_tab.round(4).to_markdown(), "",
             "### Residual clamps (exploratory; not a measure of causal use under H_msg)", "",
             clamp.round(4).to_markdown(index=False)]
    (od / "report.md").write_text("\n".join(lines))
    save_json({"acceptance": tab.to_dict("records"), "passed": passed}, STEP, "summary")
    register("readout", "step1b/report", {"step": "1b"}, parent_run=man.get("run_id"), process="p2",
             prereg=prereg_hash("1b"), extra={"passed": passed})
    log(tab.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    ap.add_argument("--mattr-steps", type=int, default=5000)
    a = ap.parse_args()
    proc = load_process("p2")
    an = analysis_set(proc, 4096)
    if a.phase in ("curves", "all"):
        curves(proc, an)
    if a.phase in ("validation", "all"):
        validation(proc, an, a.mattr_steps)
    if a.phase in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
