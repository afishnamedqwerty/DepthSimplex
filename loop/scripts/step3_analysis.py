"""Step 3: clean reads on a superposed residual (P3-G squeeze grid).

  uv run python scripts/step3_analysis.py --phase pilot|cells|lineage|report [--cells dm8_dmlp256,...] [--seeds 0,1]
Per (cell, seed) results are cached under results/step3/cells/ so the analysis is resumable.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import phase0  # noqa: F401
from phase0 import RESULTS
from phase0.analysis import interchange as ich
from phase0.analysis.accounting import accounting
from phase0.analysis.common import DEV, capture_sites, fit_site_readout, out_dir, pair_tensors, save_json, save_table
from phase0.analysis.mattr import (MAttrConfig, MAttrProblem, evaluate_ranking, score_vs_exhaustive, standardize,
                                   train_mattr)
from phase0.analysis.operators import classify_weights, empirical_split, write_directions
from phase0.analysis.readouts import decode_simplex, fit_mlp_probe, multi_horizon_auc, project_simplex, r2
from phase0.analysis.relp import contrastive_screen, relp_scores
from phase0.analysis.squeeze_stats import (cotuning, dissimilar_modes, four_way, mantel, twin_sharing,
                                           twin_sharing_bootstrap, write_interference)
from phase0.analysis.tuning import R, bin_index, planted_validation, tuning_unimodality
from phase0.analysis.units import decision_resid, transition_z
from phase0.model.hooks import capture_hook, hooked
from phase0.prereg import deviation, freeze, load
from phase0.processes.datasets import analysis_set
from phase0.processes.filter import futures
from phase0.processes.mess3 import load_process
from phase0.registry import prereg_hash, register
from phase0.train.checkpoints import list_checkpoints, load_model, manifest, run_dir
from phase0.train.schedule import checkpoint_steps

STEP = "step3"
D_MODELS = [4, 6, 8, 12, 24, 64]
D_MLPS = [16, 32, 64, 256]
SEEDS = [0, 1, 2, 3, 4]
N_FIT = 2048
CELL_DIR = RESULTS / STEP / "cells"
# Registered compute plan (deviation logged): exhaustive interchange for every seed; MAttr (uniform k, 5000 steps) for
# seeds 0-1 with the cold and contrastive-screen initializations (the screen was the strongest in Step 1).
MATTR_SEEDS = (0, 1)
MATTR_INITS = ("cold", "screen")
CODE = ["scripts/step3_analysis.py", "src/phase0/analysis/tuning.py", "src/phase0/analysis/squeeze_stats.py",
        "src/phase0/analysis/readouts.py", "src/phase0/analysis/mattr.py", "src/phase0/analysis/interchange.py",
        "src/phase0/analysis/operators.py", "src/phase0/analysis/accounting.py", "src/phase0/analysis/common.py"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cells(dropout=False):
    out = [f"dm{dm}_dmlp{dmlp}" for dmlp in D_MLPS for dm in D_MODELS]
    if dropout:
        out += ["dm8_dmlp256_drop0.1", "dm64_dmlp256_drop0.1"]
    return out


def prereg_base(proc):
    return {
        "primary": {
            "unimodal_fraction_act": {"cells": "d_model <= 12 and d_mlp = 256", "absolute_min": 0.8,
                                      "max_drop_vs_dm64": 0.10, "layers": [1, 2], "seeds": ">= 4 of 5"},
            "twin_sharing_index": {"cells": "d_mlp <= 32", "rule": "> 0 with 95% CI excluding 0; larger than in d_mlp = 256"},
            "set_d_reproduction": {"statistic": "KL(model || reconstruction) / KL(model || Bayes) on Set D", "max": 0.5},
        },
        "q1_yes": "every d_model <= 12, d_mlp = 256 cell: unimodal act fraction >= threshold and <= 0.10 below the "
                  "d_model = 64 control; nonlinear belief R² >= 0.9 x control's; in >= 4 of 5 seeds",
        "q1_no": "unimodal fraction drops > 0.20 below control and multimodal neurons' extra modes fall on dissimilar "
                 f"components (non-twin pairs with KL rate >= frozen non-twin floor {proc.meta['non_twin_min_kl']:.4f})",
        "coarsening": "twin-sharing > 0 (CI excl. 0) in d_mlp <= 32 cells and larger than in d_mlp = 256 cells",
        "packing": "twin-sharing <= 0 with CI excluding positive values",
        "non_learning": "excess loss > 50% of the unigram-to-Bayes gap -> excluded from the Q1 rule (reported)",
        "tuning": {"contexts": "w_c > 0.8", "grid": f"barycentric 1/{R}", "min_bin_count": 30, "levels": [50, 70, 90],
                   "null": "affine fit + residual bootstrap, 1000 draws, unimodal iff stat <= null 95th pct",
                   "neuron_unimodal": "unimodal on every component map with >= 4 occupied bins"},
        "four_way_thresholds": {"behav_kl": 0.01, "single": 0.5, "linear": 0.025, "nonlinear": 0.025},
        "readouts": {"site": "final residual", "fit": "analysis set 0..2047", "eval": "2048..4095"},
        "mattr": {"inits": list(MATTR_INITS), "seeds": list(MATTR_SEEDS), "k_dist": "uniform", "steps": 5000,
                  "exhaustive_interchange": "all seeds"},
        "four_way_rule": "a gap 'holds' when it exceeds 0.5 x the d_model = 64, d_mlp = 256 pilot control's median gap "
                         "on Set C (thresholds frozen after the pilot)",
        "set_d_readout": "nonlinear probe (primary), linear (reported)",
    }


# ----------------------------------------------------------------------------------------- per-model analysis
def model_readouts(m, an, proc):
    site = m.residual_sites()[-1]
    X = capture_sites(m, an["tokens"], [site])[site]  # [N, T-1, d]
    Y = torch.as_tensor(an["belief"][:, 1:]).to(DEV)
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, len(an["tokens"]))
    rid, score, pred = fit_site_readout(X, Y, fit, ev)
    return site, X, Y, rid, score, pred


def nonlinear_probe(X, Y, seed):
    d = X.shape[-1]
    Xf = X[:N_FIT].reshape(-1, d)
    Yf = Y[:N_FIT].reshape(-1, Y.shape[-1])
    n_tr = int(0.9 * len(Xf))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(Xf), generator=g)[:400_000].to(Xf.device)
    tr, va = perm[: int(0.9 * len(perm))], perm[int(0.9 * len(perm)):]
    _ = n_tr
    pred_fn, _ = fit_mlp_probe(Xf[tr].cpu(), Yf[tr].cpu(), Xf[va], Yf[va], seed=seed)
    Xe = X[N_FIT:].reshape(-1, d)
    pe = torch.cat([pred_fn(Xe[i:i + 200_000]) for i in range(0, len(Xe), 200_000)])
    return pred_fn, pe


def block_metrics(pred, Ytrue, proc, prefix):
    """R² for b, w and active-block η (decoded simplex-aware from the predicted joint belief)."""
    P = pred.detach().cpu().numpy().astype(np.float64)
    T = Ytrue.detach().cpu().numpy().reshape(P.shape).astype(np.float64)
    _, w_hat, eta_hat = decode_simplex(P, proc.n_comp)
    w_true = T.reshape(-1, proc.n_comp, 3).sum(-1)
    eta_true = T.reshape(-1, proc.n_comp, 3) / np.maximum(w_true[..., None], 1e-12)
    act = (w_true > 0.05) & np.isfinite(eta_hat).all(-1)
    return {f"{prefix}_r2_b": r2(torch.as_tensor(P), torch.as_tensor(T)),
            f"{prefix}_r2_w": r2(torch.as_tensor(w_hat), torch.as_tensor(w_true)),
            f"{prefix}_r2_eta_active": r2(torch.as_tensor(eta_hat[act]), torch.as_tensor(eta_true[act]))}


@torch.no_grad()
def neuron_stats(m, tokens, beliefs, proc, layers, chans=("mlp.gate_pre", "mlp.act", "mlp.up"), batch=128, conf=0.8):
    """Stream activations once and accumulate everything the squeeze analyses need (no activation matrix is kept):
      maps[(ch, l)]  sums [C, n_bins, U] of activations by barycentric η_c bin over contexts with w_c > conf
      counts         [C, n_bins]
      sel_sum/sel_n  selectivity sums over confident contexts (act, layers concatenated)
      coact          E|a_i a_j| for act (layers concatenated)
    beliefs: [N, T, S] aligned with tokens (positions 1.. are used)."""
    from phase0.analysis.tuning import R as RES

    C = proc.n_comp
    nb = (RES + 1) ** 2
    U = {l: m.cfg.d_mlp for l in layers}
    maps = {(ch, l): torch.zeros(C, nb, U[l], dtype=torch.float64, device=DEV) for ch in chans for l in layers}
    maps2 = {k: torch.zeros_like(v) for k, v in maps.items()}
    counts = torch.zeros(C, nb, dtype=torch.float64, device=DEV)
    Ut = sum(U.values())
    sel_sum = torch.zeros(C, Ut, dtype=torch.float64, device=DEV)
    sel_n = torch.zeros(C, dtype=torch.float64, device=DEV)
    coact = torch.zeros(Ut, Ut, dtype=torch.float64, device=DEV)
    n_rows = 0
    for b0 in range(0, len(tokens), batch):
        store: dict = {}
        tk = torch.as_tensor(tokens[b0:b0 + batch]).long().to(DEV)
        with hooked(m, [(f"{c}.{l}", capture_hook(store)) for c in chans for l in layers]):
            m(tk)
        bl = beliefs[b0:b0 + batch, 1:].reshape(-1, C, 3)
        w = bl.sum(-1)
        eta = bl / np.maximum(w[..., None], 1e-12)
        acts = {(c, l): store[f"{c}.{l}"][:, 1:].reshape(-1, U[l]).double() for c in chans for l in layers}
        A = torch.cat([acts[("mlp.act", l)] for l in layers], 1)
        Aa = A.abs()
        coact += Aa.T @ Aa
        n_rows += A.shape[0]
        for c in range(C):
            sel = np.nonzero(w[:, c] > conf)[0]
            if len(sel) == 0:
                continue
            st = torch.as_tensor(sel, device=DEV)
            bins = torch.as_tensor(bin_index(eta[sel, c]), device=DEV)
            counts[c].index_add_(0, bins, torch.ones(len(sel), dtype=torch.float64, device=DEV))
            for key, X in acts.items():
                maps[key][c].index_add_(0, bins, X[st])
                maps2[key][c].index_add_(0, bins, X[st] ** 2)
            sel_sum[c] += A[st].sum(0)
            sel_n[c] += len(sel)
    return {"maps": {k: v.cpu().numpy() for k, v in maps.items()}, "maps_sq": {k: v.cpu().numpy() for k, v in maps2.items()},
            "counts": counts.cpu().numpy(),
            "selectivity": (sel_sum / sel_n.clamp(min=1)[:, None]).T.cpu().numpy(),
            "coact": (coact / max(n_rows, 1)).cpu().numpy()}


def tuning_analysis(stats, proc, n_draws=1000, seed=0):
    """Unimodality per (channel, layer, neuron, component) and neuron-level unimodal flags from streamed sums."""
    res_rows = []
    maps_keep = {}
    counts_keep = {}
    for c in range(proc.n_comp):
        cnt = stats["counts"][c]
        if cnt.sum() < 100:
            continue
        for (ch, l), S in stats["maps"].items():
            res = tuning_unimodality(S[c], stats["maps_sq"][(ch, l)][c], cnt, n_draws=n_draws, seed=seed + c)
            if res is None:
                continue
            counts_keep[c] = cnt
            if ch == "mlp.act":
                maps_keep[(l, c)] = res["maps"]
            for j in range(S.shape[-1]):
                res_rows.append({"channel": ch, "layer": l, "neuron": j, "component": c, "stat": int(res["stat"][j]),
                                 "null_p95": float(res["null_p95"][j]), "unimodal": bool(res["unimodal"][j]),
                                 "null_p95_sample": float(res["null_p95_sample"][j]),
                                 "unimodal_sample": bool(res["unimodal_sample"][j]), "n_occupied": res["n_occupied"]})
    df = pd.DataFrame(res_rows)
    neuron = df.groupby(["channel", "layer", "neuron"])[["unimodal", "unimodal_sample"]].all().reset_index()
    return df, neuron, maps_keep, counts_keep


def set_c_four_way(m, proc, rid, probe_fn, thr):
    P = pair_tensors(proc, "C", 1)
    # behaviour at t+2 needs a continuation column t+1 inside the context
    keep_np = P["t"] + 1 < P["base"].shape[1]
    keep = torch.as_tensor(np.nonzero(keep_np)[0], device=DEV)
    P = {k: (v[keep_np] if isinstance(v, np.ndarray) and len(v) == len(keep_np) else v) for k, v in P.items()}
    P["base_t"], P["src_t"], P["t_t"] = P["base_t"][keep], P["src_t"][keep], P["t_t"][keep]
    b, s, t = P["base_t"], P["src_t"], P["t_t"]
    N = len(t)
    idx = torch.arange(N, device=DEV)
    # behavioural KL at t+2: append each continuation token x and compare the model's next-token distributions
    p1 = torch.as_tensor(P["base_next"], device=DEV).float()  # Bayes P(x_{t+1})
    kl = torch.zeros(N, device=DEV)
    for x in range(3):
        bb, ss = b.clone(), s.clone()
        bb[idx, t + 1] = x + 1
        ss[idx, t + 1] = x + 1
        with torch.no_grad():
            lb = m(bb)[idx, t + 1].log_softmax(-1)
            ls = m(ss)[idx, t + 1].log_softmax(-1)
        kl += p1[:, x] * (lb.exp() * (lb - ls)).sum(-1)
    # neuron gaps at the decision column (all layers), normalized by each neuron's std over the batch
    gaps = []
    st_b, st_s = {}, {}
    sites = [f"mlp.act.{l}" for l in range(m.cfg.n_layers)]
    with torch.no_grad(), hooked(m, [(x, capture_hook(st_b)) for x in sites]):
        m(b)
    with torch.no_grad(), hooked(m, [(x, capture_hook(st_s)) for x in sites]):
        m(s)
    for x in sites:
        ab, as_ = st_b[x][idx, t], st_s[x][idx, t]
        sd = torch.cat([ab, as_]).std(0).clamp(min=1e-6)
        gaps.append(((ab - as_).abs() / sd).max(-1).values)
    single = torch.stack(gaps, 1).max(-1).values
    rb, _ = decision_resid(m, b, t)
    rs, _ = decision_resid(m, s, t)
    F2 = lambda bb: futures(proc, project_simplex(bb.detach().cpu().numpy().astype(np.float64)), 2)
    lin = 0.5 * np.abs(F2(rid(rb)) - F2(rid(rs))).sum(-1)
    non = 0.5 * np.abs(F2(probe_fn(rb)) - F2(probe_fn(rs))).sum(-1)
    res = four_way(kl.cpu().numpy(), single.cpu().numpy(), lin, non, thr)
    tw = {frozenset(x) for x in proc.meta["twins"]}
    comp_b = P["base_w"].argmax(-1)
    comp_s = P["src_w"].argmax(-1)
    is_twin = np.array([frozenset((a, c)) in tw for a, c in zip(comp_b, comp_s)])
    res["fractions_twin_pairs"] = pd.Series(res["categories"][is_twin]).value_counts(normalize=True).to_dict() if is_twin.any() else {}
    res["fractions_nontwin_pairs"] = pd.Series(res["categories"][~is_twin & (comp_b != comp_s)]).value_counts(normalize=True).to_dict()
    res.pop("categories")
    auc = multi_horizon_auc(proc, rid(rb).cpu().numpy(), rid(rs).cpu().numpy(), P["base_b"], P["src_b"], k=2)
    auc_nl = multi_horizon_auc(proc, probe_fn(rb).cpu().numpy(), probe_fn(rs).cpu().numpy(), P["base_b"], P["src_b"], k=2)
    raw = {"behav_kl": kl.cpu().numpy(), "single": single.cpu().numpy(), "linear": lin, "nonlinear": non,
           "is_twin": is_twin, "same_comp": comp_b == comp_s,
           "true_fut2_tv": 0.5 * np.abs(P["base_fut2"] - P["src_fut2"]).sum(-1)}
    return res, auc, auc_nl, raw


def _probe_on(X, Y, seqs, seed, n_rows=300_000):
    d = X.shape[-1]
    idx = torch.as_tensor(seqs, device=DEV)
    Xf, Yf = X[idx].reshape(-1, d), Y[idx].reshape(-1, Y.shape[-1])
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(Xf), generator=g)[:n_rows].to(DEV)
    tr, va = perm[: int(0.9 * len(perm))], perm[int(0.9 * len(perm)):]
    fn, _ = fit_mlp_probe(Xf[tr].cpu(), Yf[tr].cpu(), Xf[va], Yf[va], seed=seed)
    return lambda Z: torch.cat([fn(Z[i:i + 200_000]) for i in range(0, len(Z), 200_000)])


def set_d_reproduction(m, an, proc, X, Y, seed=0):
    """Fold-1 readout defines Set D; fold-2 readout reconstructs it. Ratio = KL(model||recon) / KL(model||Bayes).

    Primary readout family: the nonlinear probe (the linear readout cannot calibrate ε_cal in squeezed cells where
    linear R² is low); the linear family is reported alongside.
    """
    from phase0.processes.sets import define_set_d

    d = X.shape[-1]
    n_half = N_FIT // 2
    f1, f2 = np.arange(0, n_half), np.arange(n_half, N_FIT)
    ev = np.arange(N_FIT, len(an["tokens"]))
    Yev = Y[torch.as_tensor(ev, device=DEV)].reshape(-1, Y.shape[-1])
    Xe = X[torch.as_tensor(ev, device=DEV)].reshape(-1, d)
    b_true = Yev.cpu().numpy().astype(np.float64)
    with torch.no_grad():
        lp = []
        for b0 in range(0, len(ev), 256):
            tk = torch.as_tensor(an["tokens"][ev[b0:b0 + 256]]).long().to(DEV)
            lp.append(m(tk)[:, 1:].float().log_softmax(-1)[..., 1:].reshape(-1, 3).cpu())
    p_model = torch.cat(lp).exp().numpy().astype(np.float64)
    p_model /= p_model.sum(-1, keepdims=True)
    p_bayes = futures(proc, b_true, 1)
    kl = lambda p, q: (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(-1)
    model_kl = kl(p_bayes, p_model)
    out = {}
    for fam in ("nonlinear", "linear"):
        if fam == "linear":
            r1 = fit_site_readout(X, Y, f1, f2)[0]
            r2_ = fit_site_readout(X, Y, f2, ev)[0]
        else:
            r1, r2_ = _probe_on(X, Y, f1, seed), _probe_on(X, Y, f2, seed + 1)
        bh2 = r2_(Xe)
        # ε_cal: 95th percentile of fold-2 readout error on in-distribution held-out contexts
        eps_cal = float(torch.quantile((bh2 - Yev).abs().sum(-1)[:500_000], 0.95))
        bh1 = r1(Xe).cpu().numpy().astype(np.float64)
        bh2 = bh2.cpu().numpy().astype(np.float64)
        idx, rec = define_set_d(b_true, bh1, eps_cal, model_kl, count=1000)
        if len(idx) == 0:
            out[fam] = {"n_set_d": 0, **rec}
            continue
        p_rec = futures(proc, project_simplex(bh2[idx]), 1)
        out[fam] = {"n_set_d": int(len(idx)),
                    "ratio_kl_recon_over_kl_bayes": float(kl(p_model[idx], p_rec).mean()
                                                          / max(kl(p_model[idx], p_bayes[idx]).mean(), 1e-12)),
                    "kl_model_recon": float(kl(p_model[idx], p_rec).mean()),
                    "kl_model_bayes": float(kl(p_model[idx], p_bayes[idx]).mean()), **rec}
    return {**out["nonlinear"], "linear": out["linear"]}


def mattr_cell(m, proc, rid_all, kind, steps, seed, inits=("cold", "relp", "screen")):
    setname = "B" if kind == "w" else "A"
    Pf, Pe = pair_tensors(proc, setname, 0), pair_tensors(proc, setname, 1)
    fin = m.residual_sites()[-1]
    zfn = transition_z(rid_all[fin], proc, kind)
    res = ich.interchange_effects(m, zfn, Pe["base_t"], Pe["src_t"], Pe["t_t"])
    tab = ich.effects_table(res)
    effects = tab.effect.values
    base = torch.cat([Pf["base_t"], Pe["base_t"]])
    src = torch.cat([Pf["src_t"], Pe["src_t"]])
    t = torch.cat([Pf["t_t"], Pe["t_t"]])
    nf = len(Pf["t"])
    prob = MAttrProblem(m, zfn, {s: rid_all[s] for s in rid_all if s.startswith("resid_post")}, proc, base, src, t)
    fit_rows, ev_rows = torch.arange(nf, device=DEV), torch.arange(nf, len(t), device=DEV)
    init_scores = {"cold": None}
    if "relp" in inits:
        init_scores["relp"] = standardize(relp_scores(m, zfn, Pf["base_t"], Pf["src_t"], Pf["t_t"]))
    if "screen" in inits:
        init_scores["screen"] = standardize(contrastive_screen(m, Pf["base_t"], Pf["src_t"], Pf["t_t"]))
    rows, scores = [], {}
    for name in inits:
        S = train_mattr(prob, fit_rows, MAttrConfig(steps=steps, seed=seed), init_scores[name])
        ev = evaluate_ranking(prob, S, ev_rows)
        sc = score_vs_exhaustive(S, effects, ev["k_star"])
        rows.append({"transition": kind, "init": name, "k_star": ev["k_star"], "cpr": ev["cpr"],
                     "compactness": ev["compactness"], "n_units": prob.U, **sc})
        scores[name] = S
    ex = evaluate_ranking(prob, np.abs(effects), ev_rows)
    rows.append({"transition": kind, "init": "exhaustive_ranking", "k_star": ex["k_star"], "cpr": ex["cpr"],
                 "compactness": ex["compactness"], "n_units": prob.U})
    scr = init_scores.get("screen")
    if scr is None:
        scr = standardize(contrastive_screen(m, Pf["base_t"], Pf["src_t"], Pf["t_t"]))
    evs = evaluate_ranking(prob, scr, ev_rows)
    rows.append({"transition": kind, "init": "baseline_screen", "k_star": evs["k_star"], "cpr": evs["cpr"],
                 "compactness": evs["compactness"], "n_units": prob.U, **score_vs_exhaustive(scr, effects, evs["k_star"])})
    return rows, scores, tab


def analyze_model(cell, seed, proc, an, steps_mattr, n_draws, group=STEP, do_mattr=True, thr=None):
    out_json = CELL_DIR / f"{cell}_s{seed}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    rdir = run_dir(group, cell)
    man = manifest(rdir)
    if not man.get("final_step"):
        raise RuntimeError(f"{group}/{cell} has not finished training")
    m = load_model(rdir, seed)
    for p in m.parameters():
        p.requires_grad_(False)
    res = {"cell": cell, "seed": seed, "d_model": m.cfg.d_model, "d_mlp": m.cfg.d_mlp, "dropout": m.cfg.dropout}
    fin = man["final"].get(str(seed)) or {}
    res.update({k: fin.get(k) for k in ("excess", "excess_1-16", "excess_17-64", "excess_65+", "belief_r2")})
    gap = man["unigram_loss"] - (fin.get("bayes") or 0)
    res["non_learning"] = bool(fin.get("excess") is None or fin["excess"] > 0.5 * gap)
    # 2. readouts (final residual), linear + nonlinear
    site, X, Y, rid, score, pred = model_readouts(m, an, proc)
    Yev = Y[N_FIT:].reshape(-1, Y.shape[-1])
    res.update(block_metrics(pred, Yev, proc, "lin"))
    probe_fn, pe = nonlinear_probe(X, Y, seed)
    res.update(block_metrics(pe, Yev, proc, "nonlin"))
    # 3. tuning maps (layers 2-3 = indices 1, 2), streamed
    layers = [1, 2]
    stats = neuron_stats(m, an["tokens"][N_FIT:], an["belief"][N_FIT:], proc, layers)
    tdf, neuron, maps, counts = tuning_analysis(stats, proc, n_draws=n_draws, seed=seed)
    for ch in ("mlp.act", "mlp.gate_pre", "mlp.up"):
        res[f"unimodal_frac_{ch.split('.')[1]}"] = float(neuron[neuron.channel == ch].unimodal.mean())
        res[f"unimodal_frac_{ch.split('.')[1]}_sample_null"] = float(neuron[neuron.channel == ch].unimodal_sample.mean())
    tdf["cell"], tdf["seed"] = cell, seed
    tdf.to_parquet(CELL_DIR / f"{cell}_s{seed}_tuning.parquet", index=False)
    np.savez_compressed(CELL_DIR / f"{cell}_s{seed}_maps.npz", **{f"L{l}_c{c}": v for (l, c), v in maps.items()},
                        **{f"counts_c{c}": v for c, v in counts.items()})
    # 4. selectivity, co-tuning, twin sharing (per model; bootstrap pooled over seeds in the report)
    sel = stats["selectivity"]  # [U, C] mean act on confident contexts of each component
    np.save(CELL_DIR / f"{cell}_s{seed}_selectivity.npy", sel)
    keep = np.isfinite(sel).all(1) & (sel.std(1) > 1e-8)
    M = cotuning(sel[keep])
    res["twin_sharing"] = twin_sharing(M, [tuple(t) for t in proc.meta["twins"]])
    res["mantel"] = mantel(M, np.array(proc.meta["kl_rate"]), n_perm=10000, seed=seed)
    multi = ~neuron[neuron.channel == "mlp.act"].unimodal.values
    diss = dissimilar_modes(sel, proc)
    res["frac_multimodal_on_dissimilar"] = float((multi & diss[: len(multi)]).sum() / max(multi.sum(), 1))
    # 6. write interference
    Wd = np.concatenate([m.blocks[l].mlp.W_down.detach().cpu().numpy() for l in layers], 1)
    pref = np.nanargmax(sel, 1)
    res["interference"] = write_interference(stats["coact"], Wd, pref)
    # 5. four-way Set C, multi-horizon AUC
    sites_all = m.residual_sites()
    Xall = capture_sites(m, an["tokens"][:N_FIT], sites_all)
    Ya = Y[:N_FIT]
    rid_all = {s: fit_site_readout(Xall[s], Ya, np.arange(N_FIT // 2), np.arange(N_FIT // 2, N_FIT))[0] for s in sites_all}
    del Xall
    fw, auc, auc_nl, raw = set_c_four_way(m, proc, rid, probe_fn, thr)
    np.savez(CELL_DIR / f"{cell}_s{seed}_setc.npz", **raw)
    res["four_way"], res["set_c_auc_linear"], res["set_c_auc_nonlinear"] = fw, auc, auc_nl
    # 7. operators + accounting alignment
    acc, _ = accounting(m, rid_all, torch.as_tensor(an["tokens"][N_FIT:N_FIT + 256]).long().to(DEV), eps_align=0.1)
    res["accounting"] = acc[["sublayer", "align_l1", "aligned", "rho_frac"]].to_dict("records")
    ops = classify_weights(write_directions(m, rid_all), proc.n_comp)
    res["zero_sum_fraction_mean"] = float(ops.zero_sum_fraction.mean())
    for setname in ("A", "B"):
        P = pair_tensors(proc, setname, 1)
        emp = empirical_split(m, rid_all, P["base_t"][:512], P["t_t"][:512], proc.n_comp)
        res[f"translation_frac_{setname}"] = float(np.nanmean(emp.translation_frac))
    # 9. Set D
    res["set_d"] = set_d_reproduction(m, an, proc, X, Y, seed=seed)
    # 8. exhaustive interchange (all seeds) + MAttr (registered seed subset and initializations)
    if do_mattr:
        mrows = []
        inits = tuple(MATTR_INITS) if seed in MATTR_SEEDS else ()
        for kind in ("w", "eta"):
            rows, scores, tab = mattr_cell(m, proc, rid_all, kind, steps_mattr, seed, inits=inits)
            mrows += rows
            tab.to_parquet(CELL_DIR / f"{cell}_s{seed}_interchange_{kind}.parquet", index=False)
            if scores:
                np.savez(CELL_DIR / f"{cell}_s{seed}_mattr_{kind}.npz", **scores)
        res["mattr"] = mrows
    out_json.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"{cell} s{seed}: excess {res['excess']:.2e} uni(act) {res['unimodal_frac_act']:.3f} nonlinR2b "
        f"{res['nonlin_r2_b']:.3f} twin {res['twin_sharing']:.3f} setD {res['set_d'].get('ratio_kl_recon_over_kl_bayes')}")
    del m, X, Y
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------------------- pilot
def pilot(proc, an, n_draws):
    """Three cells (d_model 8, 24, 64; d_mlp 256) x 2 seeds -> unimodality threshold, min neurons, power, and the
    four-way Set C thresholds (0.5 x the control's median gaps)."""
    global CELL_DIR
    main_dir, CELL_DIR = CELL_DIR, CELL_DIR.parent / "pilot"
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        rows = []
        for dm in (8, 24, 64):
            for s in (0, 1):
                r = analyze_model(f"dm{dm}_dmlp256", s, proc, an, steps_mattr=0, n_draws=n_draws, group="step3_pilot",
                                  do_mattr=False, thr=prereg_base(proc)["four_way_thresholds"])
                rows.append({"d_model": dm, "seed": s, "uni_act": r["unimodal_frac_act"], "nonlin_r2_b": r["nonlin_r2_b"],
                             "excess": r["excess"]})
        df = pd.DataFrame(rows)
        save_table(df, STEP, "pilot")
        # planted-neuron validation of the null on the real reachable support (pilot control, component 0)
        maps = np.load(CELL_DIR / "dm64_dmlp256_s0_maps.npz")
        ck = [k for k in maps.files if k.startswith("counts_c")]
        pv = planted_validation(maps[ck[0]], n_draws=n_draws)
        raw = [np.load(CELL_DIR / f"dm64_dmlp256_s{s}_setc.npz") for s in (0, 1)]
        fw_thr = {k: float(0.5 * np.median(np.concatenate([r[k] for r in raw]))) for k in ("single", "linear", "nonlinear")}
        fw_thr["behav_kl"] = float(0.5 * np.median(np.concatenate([r["behav_kl"] for r in raw])))
    finally:
        CELL_DIR = main_dir
    sd = float(df.groupby("d_model").uni_act.std(ddof=1).mean())
    sd = sd if np.isfinite(sd) and sd > 0 else 0.02
    # power to detect a 0.10 drop with n seeds per arm (two-sample z approximation, alpha 0.05 two-sided)
    from scipy.stats import norm

    def power(n):
        se = sd * np.sqrt(2 / n)
        return float(1 - norm.cdf(1.96 - 0.10 / se))

    ctrl = float(df[df.d_model == 64].uni_act.mean())
    threshold = float(min(0.8, max(0.5, ctrl - 0.10)))
    out = {"between_seed_sd": sd, "power_5_seeds": power(5), "power_8_seeds": power(8), "control_unimodal": ctrl,
           "unimodal_threshold": threshold, "min_neurons_per_test": 2 * 256, "planted_validation": pv,
           "raise_dmlp256_to_8_seeds": bool(power(5) < 0.8), "four_way_thresholds": fw_thr}
    save_json(out, STEP, "pilot_summary")
    return out


# ----------------------------------------------------------------------------------------- report
def report(proc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pre = load(STEP)
    thr_uni = pre.get("pilot", {}).get("unimodal_threshold", 0.8)
    rows = [json.loads(p.read_text()) for p in sorted(CELL_DIR.glob("*_s[0-9].json"))]
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    for r, (i, _) in zip(rows, df.iterrows()):
        df.loc[i, "set_d_ratio"] = r["set_d"].get("ratio_kl_recon_over_kl_bayes", np.nan)
        df.loc[i, "mantel_r"] = r["mantel"]["r"]
        df.loc[i, "set_c_auc"] = r["set_c_auc_linear"]["auc"]
        df.loc[i, "set_c_auc_nonlin"] = r["set_c_auc_nonlinear"]["auc"]
        df.loc[i, "omega_within"] = r["interference"]["omega_within"]
        df.loc[i, "omega_cross"] = r["interference"]["omega_cross"]
        rawp = CELL_DIR / f"{r['cell']}_s{r['seed']}_setc.npz"
        if rawp.exists():  # classification with the pilot-frozen thresholds
            rw = np.load(rawp)
            fwr = four_way(rw["behav_kl"], rw["single"], rw["linear"], rw["nonlinear"], pre["pilot"]["four_way_thresholds"])
            for k, v in fwr["fractions"].items():
                df.loc[i, f"fw_{k}"] = v
            for k in ("behav_kl", "single", "linear", "nonlinear"):
                df.loc[i, f"gap_{k}"] = float(np.median(rw[k]))
                if rw["is_twin"].any():
                    df.loc[i, f"gap_{k}_twin"] = float(np.median(rw[k][rw["is_twin"]]))
                nt = ~rw["is_twin"] & ~rw["same_comp"]
                if nt.any():
                    df.loc[i, f"gap_{k}_nontwin"] = float(np.median(rw[k][nt]))
        if "mattr" in r:
            for mrow in r["mattr"]:
                df.loc[i, f"kstar_{mrow['transition']}_{mrow['init']}"] = mrow["k_star"]
                if "spearman_topk" in mrow:
                    df.loc[i, f"rho_{mrow['transition']}_{mrow['init']}"] = mrow["spearman_topk"]
    df["cell_base"] = df.cell.str.replace("_drop0.1", "", regex=False)
    save_table(df, STEP, "cells")
    main = df[df.dropout == 0]
    # Q1 rule
    ctrl = main[(main.d_model == 64) & (main.d_mlp == 256)].set_index("seed")
    q1_rows = []
    for dm in (4, 6, 8, 12):
        c = main[(main.d_model == dm) & (main.d_mlp == 256)].set_index("seed")
        if c.empty:
            continue
        excluded = bool(c.non_learning.mean() > 0.5)
        ok_seed = ((c.unimodal_frac_act >= thr_uni) & (c.unimodal_frac_act >= ctrl.unimodal_frac_act - 0.10)
                   & (c.nonlin_r2_b >= 0.9 * ctrl.nonlin_r2_b))
        drop = float(ctrl.unimodal_frac_act.mean() - c.unimodal_frac_act.mean())
        q1_rows.append({"d_model": dm, "excluded_non_learning": excluded, "seeds_passing": int(ok_seed.sum()),
                        "unimodal_act": float(c.unimodal_frac_act.mean()), "control_unimodal_act": float(ctrl.unimodal_frac_act.mean()),
                        "drop": drop, "nonlin_r2_b": float(c.nonlin_r2_b.mean()),
                        "control_nonlin_r2_b": float(ctrl.nonlin_r2_b.mean()),
                        "frac_multimodal_on_dissimilar": float(c.frac_multimodal_on_dissimilar.mean()),
                        "cell_yes": bool(ok_seed.sum() >= 4), "cell_no": bool(drop > 0.20 and c.frac_multimodal_on_dissimilar.mean() > 0.5)})
    q1 = pd.DataFrame(q1_rows, columns=["d_model", "excluded_non_learning", "seeds_passing", "unimodal_act",
                                        "control_unimodal_act", "drop", "nonlin_r2_b", "control_nonlin_r2_b",
                                        "frac_multimodal_on_dissimilar", "cell_yes", "cell_no"])
    inc = q1[~q1.excluded_non_learning.astype(bool)]
    q1_answer = "yes" if len(inc) and inc.cell_yes.all() else ("no" if len(inc) and inc.cell_no.any() else "undecided")
    # twin sharing with hierarchical bootstrap (seeds, neurons)
    twins = [tuple(t) for t in proc.meta["twins"]]
    ts_rows = []
    for (dm, dmlp), g in main.groupby(["d_model", "d_mlp"]):
        sels = []
        for s in g.seed:
            p = CELL_DIR / f"dm{dm}_dmlp{dmlp}_s{s}_selectivity.npy"
            x = np.load(p)
            x = x[np.isfinite(x).all(1) & (x.std(1) > 1e-8)]
            if len(x) > 2:
                sels.append(x)
        if not sels:
            continue
        bs = twin_sharing_bootstrap(sels, twins, n_boot=2000)
        ts_rows.append({"d_model": dm, "d_mlp": dmlp, **{k: v for k, v in bs.items() if k != "per_seed"}})
    ts = pd.DataFrame(ts_rows)
    save_table(ts, STEP, "twin_sharing")
    small = ts[ts.d_mlp <= 32]
    big = ts[ts.d_mlp == 256]
    coarsening = bool(len(small) and (small.ci_lo > 0).all() and small["index"].mean() > big["index"].mean())
    packing = bool(len(small) and (small.ci_hi <= 0).all())
    drop = df[df.dropout > 0]
    drop_rows = []
    for _, r in drop.iterrows():
        base = main[(main.d_model == r.d_model) & (main.d_mlp == r.d_mlp) & (main.seed == r.seed)]
        if len(base):
            drop_rows.append({"d_model": r.d_model, "seed": r.seed, "uni_act_dropout": r.unimodal_frac_act,
                              "uni_act_no_dropout": float(base.unimodal_frac_act.iloc[0]),
                              "diff": float(r.unimodal_frac_act - base.unimodal_frac_act.iloc[0])})
    dr = pd.DataFrame(drop_rows)
    setd = main.groupby(["d_model", "d_mlp"]).set_d_ratio.mean()
    answer = {"q1": q1_answer, "coarsening_supported": coarsening, "packing_supported": packing,
              "set_d_reproduced_cells": int((setd <= 0.5).sum()), "set_d_cells": int(setd.notna().sum()),
              "dropout_diff_mean": float(dr["diff"].mean()) if len(dr) else None,
              "unimodal_threshold": thr_uni}
    # figures: unimodal fraction heatmap, twin sharing
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, col, title in ((ax[0], "unimodal_frac_act", "unimodal fraction (act)"), (ax[1], "nonlin_r2_b", "nonlinear R² (b)"),
                          (ax[2], "excess", "excess loss")):
        piv = main.groupby(["d_mlp", "d_model"])[col].mean().unstack()
        im = a.imshow(piv.values, aspect="auto", origin="lower")
        a.set_xticks(range(len(piv.columns)), piv.columns)
        a.set_yticks(range(len(piv.index)), piv.index)
        a.set_xlabel("d_model")
        a.set_ylabel("d_mlp")
        a.set_title(title)
        plt.colorbar(im, ax=a)
    fig.tight_layout()
    od = out_dir(STEP)
    fig.savefig(od / "grid_heatmaps.png", dpi=110)
    gallery(proc, od)
    summ = main.groupby(["d_model", "d_mlp"])[["excess", "lin_r2_b", "nonlin_r2_b", "unimodal_frac_act", "unimodal_frac_gate_pre",
                                               "unimodal_frac_up", "twin_sharing", "mantel_r", "set_c_auc", "set_d_ratio",
                                               "translation_frac_A", "translation_frac_B"]].mean().round(4)
    kcols = [c for c in main.columns if c.startswith("kstar_") or c.startswith("rho_")]
    lines = ["# Step 3 report: clean reads on a superposed residual (P3-G)", "",
             f"Prereg hash `{prereg_hash(3)}`. Unimodality threshold (pilot-frozen): {thr_uni}.", "",
             "## Answers", "", "```json", json.dumps(answer, indent=1), "```", "",
             "## Q1 rule per squeezed cell (d_mlp = 256)", "", q1.round(4).to_markdown(index=False), "",
             "## Coarsening vs packing: twin-sharing index (hierarchical bootstrap)", "", ts.round(4).to_markdown(index=False), "",
             "## Grid summary (mean over seeds)", "", summ.to_markdown(), "",
             "## Four-way Set C diagnosis (fractions, mean over seeds)", "",
             main.groupby(["d_model", "d_mlp"])[[c for c in main.columns if c.startswith("fw_")]].mean().round(3).to_markdown(), "",
             "## MAttr vs exhaustive interchange (k* and Spearman, mean over seeds)", "",
             main.groupby(["d_model", "d_mlp"])[kcols].mean().round(3).to_markdown() if kcols else "(not run)", "",
             "## Dropout arm", "", dr.round(4).to_markdown(index=False) if len(dr) else "(not available)", "",
             "![heatmaps](grid_heatmaps.png)", "", "![gallery](tuning_gallery.png)"]
    lin_p = od / "lineage.parquet"
    if lin_p.exists():
        lin = pd.read_parquet(lin_p)
        lines += ["", "## Lineage (every fifth checkpoint, seed 0): unimodality, twin sharing, MAttr cold-vs-warm Spearman", "",
                  lin.round(3).to_markdown(index=False)]
    pil = od / "pilot_summary.json"
    if pil.exists():
        lines += ["", "## Pilot (frozen thresholds, power, planted-neuron validation of the null)", "", "```json",
                  pil.read_text(), "```"]
    plat = {c: manifest(run_dir(STEP, c)).get("plateau_status_at_planned_end") for c in cells(dropout=True)}
    lines += ["", "## Plateau status at 30k steps (per seed; no extension, see deviations)", "", "```json",
              json.dumps(plat, indent=1), "```"]
    (od / "report.md").write_text("\n".join(lines))
    save_json(answer, STEP, "answer")
    for r in rows:  # one registry row per analysed model, parented to its training run
        tm = manifest(run_dir(STEP, r["cell"]))
        register("squeeze", f"step3/{r['cell']}/s{r['seed']}", {"cell": r["cell"], "seed": r["seed"]},
                 parent_run=tm.get("run_id"), process=f"p3g:{proc.hash}", prereg=prereg_hash(3),
                 seeds={"init": r["seed"], "data": 1000 + r["seed"], "analysis": r["seed"]},
                 bayes_gap=r.get("excess"),
                 extra={k: r.get(k) for k in ("unimodal_frac_act", "nonlin_r2_b", "lin_r2_b", "twin_sharing")})
    register("squeeze", "step3/report", {"step": 3}, process=f"p3g:{proc.hash}", prereg=prereg_hash(3), extra=answer)
    log(answer)
    return answer


def gallery(proc, od, cells_=("dm64_dmlp256", "dm8_dmlp256", "dm8_dmlp32"), n=4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(cells_), n, figsize=(3 * n, 3 * len(cells_)))
    for r, cell in enumerate(cells_):
        p = CELL_DIR / f"{cell}_s0_maps.npz"
        tp = CELL_DIR / f"{cell}_s0_tuning.parquet"
        if not p.exists():
            continue
        maps = np.load(p)
        td = pd.read_parquet(tp)
        td = td[(td.channel == "mlp.act")]
        picks = td.sort_values("stat").drop_duplicates(["layer", "neuron"]).head(n // 2).to_dict("records") + \
            td.sort_values("stat", ascending=False).drop_duplicates(["layer", "neuron"]).head(n - n // 2).to_dict("records")
        for c_, rec in enumerate(picks):
            key = f"L{rec['layer']}_c{rec['component']}"
            ax = axes[r, c_]
            if key in maps.files:
                mp = maps[key][rec["neuron"]].reshape(R + 1, R + 1)
                cnt = maps[f"counts_c{rec['component']}"].reshape(R + 1, R + 1)
                mp = np.where(cnt >= 30, mp, np.nan)
                ax.imshow(mp, origin="lower")
            ax.set_title(f"{cell} L{rec['layer']} n{rec['neuron']} c{rec['component']}\nstat {rec['stat']} null95 {rec['null_p95']:.0f}",
                         fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(od / "tuning_gallery.png", dpi=110)


# ----------------------------------------------------------------------------------------- lineage
def lineage(proc, an, cells_, seeds, n_draws, steps_mattr):
    """Every fifth log-spaced checkpoint: twin-sharing index and act unimodal fraction (neurons forming), and MAttr
    lineage warm start (w transition) vs a cold run on a random 20% of pairs; Spearman cold vs warm."""
    from scipy.stats import spearmanr

    rows = []
    for cell in cells_:
        for s in seeds:
            rdir = run_dir(STEP, cell)
            steps = list_checkpoints(rdir, s)
            sched = [x for x in checkpoint_steps(30000) if x in steps]
            pick = sched[::5] + ([steps[-1]] if steps[-1] not in sched[::5] else [])
            prev = None
            for st in [x for x in pick if x > 0]:  # every fifth log-spaced checkpoint (+ final); deviation logged
                m = load_model(rdir, s, st)
                for p in m.parameters():
                    p.requires_grad_(False)
                row = {"cell": cell, "seed": s, "step": st}
                if st in pick:
                    stats = neuron_stats(m, an["tokens"][N_FIT:N_FIT + 1024], an["belief"][N_FIT:N_FIT + 1024], proc,
                                         [1, 2], chans=("mlp.act",))
                    tdf, neuron, _, _ = tuning_analysis(stats, proc, n_draws=n_draws, seed=s)
                    row["unimodal_frac_act"] = float(neuron.unimodal.mean())
                    sel = stats["selectivity"]
                    keep = np.isfinite(sel).all(1) & (sel.std(1) > 1e-8)
                    row["twin_sharing"] = twin_sharing(cotuning(sel[keep]), [tuple(t) for t in proc.meta["twins"]]) if keep.sum() > 2 else np.nan
                # MAttr lineage (w transition)
                site = m.residual_sites()[-1]
                X = capture_sites(m, an["tokens"][:1024], [site])[site]
                Y = torch.as_tensor(an["belief"][:1024, 1:]).to(DEV)
                rid = fit_site_readout(X, Y, np.arange(512), np.arange(512, 1024))[0]
                zfn = transition_z(rid, proc, "w")
                Pf = pair_tensors(proc, "B", 0)
                prob = MAttrProblem(m, zfn, {site: rid}, proc, Pf["base_t"], Pf["src_t"], Pf["t_t"])
                rows_all = torch.arange(len(Pf["t"]), device=DEV)
                warm = train_mattr(prob, rows_all, MAttrConfig(steps=steps_mattr, seed=s), None if prev is None else standardize(prev))
                g = np.random.default_rng(st)
                sub = torch.as_tensor(np.sort(g.choice(len(rows_all), max(8, len(rows_all) // 5), replace=False)), device=DEV)
                cold = train_mattr(prob, sub, MAttrConfig(steps=steps_mattr, seed=s + 1), None)
                row["spearman_cold_warm"] = float(spearmanr(cold, warm).correlation)
                prev = warm
                rows.append(row)
                log(f"lineage {cell} s{s} step {st}: {row}")
                del m
    df = pd.DataFrame(rows)
    save_table(df, STEP, "lineage")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="cells")
    ap.add_argument("--cells", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--mattr-steps", type=int, default=5000)
    ap.add_argument("--null-draws", type=int, default=1000)
    a = ap.parse_args()
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    proc = load_process("p3g")
    an = analysis_set(proc, 4096)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else SEEDS
    if a.phase == "pilot":
        pl = pilot(proc, an, a.null_draws)
        freeze(STEP, {**prereg_base(proc), "pilot": pl}, CODE)
        if pl["raise_dmlp256_to_8_seeds"]:
            deviation("step3", "seeds for d_mlp = 256 column", "pilot power < 0.8 for a 0.10 drop with 5 seeds", 5, 8)
        log(pl)
    elif a.phase == "cells":
        pre = load(STEP)
        cl = a.cells.split(",") if a.cells else cells(dropout=True)
        for cell in cl:
            for s in seeds:
                if not (run_dir(STEP, cell) / f"seed{s}").exists() or not manifest(run_dir(STEP, cell)).get("final_step"):
                    continue
                analyze_model(cell, s, proc, an, a.mattr_steps, a.null_draws, thr=pre["pilot"]["four_way_thresholds"])
    elif a.phase == "worker":
        # Claim-based worker: several workers can run concurrently; each (cell, seed) is claimed with an atomic
        # mkdir, analysed once its training has finished, and the worker exits when every model is done.
        pre = load(STEP)
        todo = [(c, s) for c in cells(dropout=True) for s in seeds]
        import time as _t

        while True:
            pending = [(c, s) for c, s in todo if not (CELL_DIR / f"{c}_s{s}.json").exists()]
            if not pending:
                break
            progressed = False
            for c, s in pending:
                if not manifest(run_dir(STEP, c)).get("final_step"):
                    continue
                claim = CELL_DIR / f".claim_{c}_s{s}"
                try:
                    claim.mkdir()
                except FileExistsError:
                    continue
                try:
                    analyze_model(c, s, proc, an, a.mattr_steps, a.null_draws, thr=pre["pilot"]["four_way_thresholds"])
                except torch.OutOfMemoryError:
                    # GPU is shared with training: release the claim so this or another worker retries later
                    log(f"OOM on {c} s{s}; releasing claim")
                    torch.cuda.empty_cache()
                    claim.rmdir()
                    _t.sleep(600)
                    continue
                progressed = True
            if not progressed:
                _t.sleep(300)
    elif a.phase == "lineage":
        lineage(proc, an, a.cells.split(",") if a.cells else ["dm64_dmlp256", "dm8_dmlp256", "dm64_dmlp32", "dm8_dmlp32"],
                seeds if a.seeds else [0], a.null_draws, a.mattr_steps)
    elif a.phase == "report":
        report(proc)


if __name__ == "__main__":
    main()
