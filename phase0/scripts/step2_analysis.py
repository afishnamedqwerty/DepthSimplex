"""Step 2: transport on P2 — depth curves, message profiles, read ranges, K/V patching grid, decision rules.

  uv run python scripts/step2_analysis.py --phase depth|profiles|ranges|grid|pyvene|report|all
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

import phase0  # noqa: F401
from phase0.analysis.accounting import head_mass_split
from phase0.analysis.common import (DEV, capture_sites, fit_site_readout, grid_pairs, hierarchical_bootstrap, out_dir,
                                    save_json, save_table)
from phase0.analysis.patch_grid import patch_grid
from phase0.analysis.targets import all_targets
from phase0.analysis.units import transition_z
from phase0.model.hooks import capture_hook, hooked
from phase0.prereg import freeze
from phase0.processes.datasets import analysis_set
from phase0.processes.mess3 import load_process
from phase0.processes.sets import load_meta
from phase0.registry import prereg_hash, register
from phase0.train.checkpoints import load_model, manifest, run_dir

STEP = "step2"
SEEDS = [0, 1, 2, 3, 4]
VARIANTS = [f"L{L}_{m}" for L in (1, 2, 3, 4) for m in ("mlp", "attn")]
N_FIT = 2048
NEAR_BAYES = 1e-3
TARGETS = ["b", "w", "logodds", "eta", "ell", "logratio", "proposal", "fut1", "fut2", "fut3",
           "decay_0.5", "decay_0.8", "decay_0.95", "decay_0.99", "bigram_8", "bigram_32", "bigram_all",
           "suffix_1", "suffix_2", "suffix_3", "suffix_4", "token", "position"]
FAMILY = {"b": "state", "w": "state", "logodds": "state", "eta": "state", "ell": "message", "logratio": "message",
          "proposal": "message", "fut1": "future", "fut2": "future", "fut3": "future", "token": "control",
          "position": "control"}

CODE = ["scripts/step2_analysis.py", "src/phase0/analysis/patch_grid.py", "src/phase0/analysis/units.py",
        "src/phase0/analysis/readouts.py", "src/phase0/analysis/targets.py", "src/phase0/analysis/common.py",
        "src/phase0/model/hooks.py", "src/phase0/model/transformer.py"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def prereg():
    return freeze(STEP, {
        "primary": {"tf_w_msg_minus_par": {
            "definition": "TF_w(l*, distant) - TF_w(0, distant); l* = argmax_{l>=1} TF_w(l, distant) on the Set B fit "
                          "half, statistic on the evaluation half; z = decoded block sums of the final-residual belief",
            "threshold": 0.2, "rule": "95% hierarchical-bootstrap CI excludes 0, >= 4 of 5 seeds, shallowest "
                                      "near-Bayes depth (MLP variant)"}},
        "decision_rules": {
            "H_msg_w": "TF_w(l>=1, distant) >= 0.6 and exceeds TF_w(0, distant) by >= 0.2 (CI excl. 0) in >= 4/5 seeds",
            "H_par": "l = 0 cells carry >= 0.6 and middle-layer cells add < 0.1",
            "H_rec": "column t-1 late-layer cell >= 0.6 and distant cells < 0.1 (L >= 3 only)",
            "mixed": "otherwise; register both message families",
            "eta": "same rules with the recent window replacing distant columns for H_msg (l <= 1, recent)"},
        "near_bayes": {"threshold_nats": NEAR_BAYES, "splits": {"uncertain": "max_c w_c < 0.9",
                                                                 "confident": "max_c w_c > 0.99"}},
        "bootstrap": {"resamples": 10000, "levels": ["seed", "pair"]},
        "window": "W from the P2 W-probe set (fixed before training)",
        "grid_pairs": "pairs whose decision-column token is shared (all Set B pairs; ~28% of Set A), so base and "
                      "source differ only at s < t and the joint patch anchors TF at 1.0",
    }, CODE)


def W_of(proc):
    return int(load_meta(proc, "wprobe")["W"])


# ------------------------------------------------------------------------------------------- 1 depth
def depth_curves(proc, an):
    tokens = torch.as_tensor(an["tokens"][N_FIT:]).long().to(DEV)
    bl = an["bayes_loss"][N_FIT:]  # [N, L] loss of token t given x_<t (positions 1..L)
    w = an["belief"][N_FIT:].reshape(len(bl), -1, proc.n_comp, 3).sum(-1)[:, :-1]  # w at position t-1
    mx = w.max(-1)
    unc, conf = mx < 0.9, mx > 0.99
    rows = []
    for v in VARIANTS:
        for s in SEEDS:
            m = load_model(run_dir(STEP, v), s)
            with torch.no_grad():
                ce = []
                for b0 in range(0, len(tokens), 512):
                    tk = tokens[b0:b0 + 512]
                    lg = m(tk)
                    ce.append(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 4).float(), tk[:, 1:].reshape(-1),
                                                                reduction="none").view(tk.shape[0], -1).cpu().numpy())
            ex = np.concatenate(ce) - bl
            rows.append({"variant": v, "L": int(v[1]), "mlp": v.endswith("mlp"), "seed": s, "excess_all": float(ex.mean()),
                         "excess_uncertain": float(ex[unc].mean()), "excess_confident": float(ex[conf].mean()),
                         "frac_uncertain": float(unc.mean()), "frac_confident": float(conf.mean())})
    df = pd.DataFrame(rows)
    save_table(df, STEP, "depth_curves")
    return df


def shallowest_near_bayes(df, mlp=True):
    out = {}
    g = df[df.mlp == mlp].groupby("L")[["excess_uncertain", "excess_confident", "excess_all"]].mean()
    for split in ("excess_uncertain", "excess_confident", "excess_all"):
        ok = g.index[g[split] <= NEAR_BAYES]
        out[split] = int(ok.min()) if len(ok) else None
    return out


# ------------------------------------------------------------------------------------------- 2 profiles
def message_profiles(proc, an):
    tg = all_targets(proc, an["tokens"])
    rows = []
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, len(an["tokens"]))
    T = an["tokens"].shape[1]
    for v in VARIANTS:
        for s in SEEDS:
            m = load_model(run_dir(STEP, v), s)
            sites = m.residual_sites()
            X = capture_sites(m, an["tokens"], sites, positions=slice(1, None))
            for name in TARGETS:
                Y = torch.as_tensor(tg[name][:, 1:]).float().to(DEV)
                mask = torch.isfinite(Y).all(-1)
                if name == "eta":
                    mask = mask & torch.as_tensor(tg["eta_mask"][:, 1:].any(-1)).to(DEV)
                    Y = torch.where(torch.as_tensor(tg["eta_mask"][:, 1:]).to(DEV), Y, torch.zeros_like(Y))
                for site in sites:
                    rid, score, _ = fit_site_readout(X[site], Y, fit, ev, mask=mask)
                    # position-resolved R² on the evaluation half
                    Xe = X[site][torch.as_tensor(ev, device=DEV)]
                    Ye = Y[torch.as_tensor(ev, device=DEV)]
                    pred = rid(Xe.reshape(-1, Xe.shape[-1])).view(*Ye.shape)
                    me = mask[torch.as_tensor(ev, device=DEV)]
                    sse = (((pred - Ye) ** 2).sum(-1) * me).sum(0)
                    mu = (Ye * me[..., None]).sum((0, 1)) / me.sum()
                    sst = (((Ye - mu) ** 2).sum(-1) * me).sum(0)
                    r2pos = (1 - sse / sst.clamp(min=1e-12)).cpu().numpy()
                    rows.append({"variant": v, "seed": s, "site": site, "target": name,
                                 "family": FAMILY.get(name, "aggregate"), "r2": score,
                                 **{f"r2_pos{p + 1}": float(r2pos[p]) for p in range(0, T - 1, 8)}})
            log(f"profiles {v} s{s} done")
            del X
    df = pd.DataFrame(rows)
    save_table(df, STEP, "message_profiles")
    return df


# ------------------------------------------------------------------------------------------- 3 read ranges
def read_ranges(proc, an, W):
    tokens = torch.as_tensor(an["tokens"][N_FIT:N_FIT + 512]).long().to(DEV)
    T = tokens.shape[1]
    rows = []
    for v in VARIANTS:
        for s in SEEDS:
            m = load_model(run_dir(STEP, v), s)
            sites = m.residual_sites()
            Y = torch.as_tensor(an["belief"][:N_FIT, 1:]).to(DEV)
            Xf = capture_sites(m, an["tokens"][:N_FIT], sites)
            rid = {st: fit_site_readout(Xf[st], Y, np.arange(N_FIT // 2), np.arange(N_FIT // 2, N_FIT))[0] for st in sites}
            del Xf
            hm = head_mass_split(m, rid, tokens, proc.n_comp)
            store: dict = {}
            with torch.no_grad(), hooked(m, [(f"attn.pattern.{l}", capture_hook(store)) for l in range(m.cfg.n_layers)]):
                m(tokens)
            q = torch.arange(T, device=DEV)[:, None]
            k = torch.arange(T, device=DEV)[None, :]
            dist = (q - k).clamp(min=0).float()
            for l in range(m.cfg.n_layers):
                P = store[f"attn.pattern.{l}"][:, :, 16:]  # queries >= 16
                dd = dist[16:]
                ent = -(P * (P + 1e-12).log()).sum(-1).mean((0, 2))
                mean_dist = (P * dd).sum(-1).mean((0, 2))
                in_window = (P * (dd <= W).float()).sum(-1).mean((0, 2))
                prof = torch.zeros(m.cfg.n_heads, 33, device=DEV)
                for dlt in range(33):
                    prof[:, dlt] = (P * (dd == dlt).float()).sum(-1).mean((0, 2))
                for h in range(m.cfg.n_heads):
                    hrow = hm[(hm["layer"] == l) & (hm["head"] == h)].iloc[0]
                    rows.append({"variant": v, "seed": s, "layer": l, "head": h, "entropy": float(ent[h]),
                                 "mean_key_distance": float(mean_dist[h]), "mass_within_W": float(in_window[h]),
                                 "mass_fraction_of_write": float(hrow.mass_fraction), "write_mass_l1": float(hrow.mass_l1),
                                 "write_zero_sum_l1": float(hrow.zero_sum_l1),
                                 **{f"attn_at_d{dlt}": float(prof[h, dlt]) for dlt in range(33)}})
    df = pd.DataFrame(rows)
    save_table(df, STEP, "read_ranges")
    return df


# ------------------------------------------------------------------------------------------- 4 patch grid
def readouts_final(m, an):
    site = m.residual_sites()[-1]
    X = capture_sites(m, an["tokens"][:N_FIT], [site])[site]
    Y = torch.as_tensor(an["belief"][:N_FIT, 1:]).to(DEV)
    return fit_site_readout(X, Y, np.arange(N_FIT // 2), np.arange(N_FIT // 2, N_FIT))[0]


def run_grid(proc, an, W, variants=None, step=STEP, sets=(("B", "w"), ("A", "eta"))):
    rows = []
    for v in variants or VARIANTS:
        for s in SEEDS:
            m = load_model(run_dir(step, v), s)
            rid = readouts_final(m, an)
            zf = {"w": transition_z(rid, proc, "w"), "eta": transition_z(rid, proc, "eta")}
            for setname, var in sets:
                for split in (0, 1):
                    P = grid_pairs(proc, setname, split)
                    g = patch_grid(m, zf, P["base_t"], P["src_t"], P["t_t"], W)
                    g["variant"], g["seed"], g["set"], g["split"], g["var"] = v, s, setname, split, var
                    rows.append(g)
            log(f"grid {v} s{s} done")
    df = pd.concat(rows)
    save_table(df, step, "patch_grid")
    return df


def summarize_grid(df):
    agg = df.groupby(["variant", "set", "split", "layer", "cols"])[["tf_w", "tf_eta", "tf_next"]].mean().reset_index()
    save_table(agg, STEP, "patch_grid_summary")
    return agg


def run_union(proc, an, W, variants=("L2_mlp", "L3_mlp", "L4_mlp")):
    """Union-of-layers K/V patches (exploratory follow-up): at L >= 3 the w aggregation can spread across layers
    1..L-1, so single-layer patches look 'mixed'. Patch every layer >= 1 at once, by column set."""
    rows = []
    for v in variants:
        L = int(v[1])
        unions = [(f"1..{L - 1}", list(range(1, L)), cs) for cs in ("distant", "recent", "t-1", "all")]
        unions += [(f"0..{L - 1}", list(range(L)), cs) for cs in ("distant", "recent")]
        for s in SEEDS:
            m = load_model(run_dir(STEP, v), s)
            rid = readouts_final(m, an)
            zf = {"w": transition_z(rid, proc, "w"), "eta": transition_z(rid, proc, "eta")}
            for setname, var in (("B", "w"), ("A", "eta")):
                P = grid_pairs(proc, setname, 1)
                g = patch_grid(m, zf, P["base_t"], P["src_t"], P["t_t"], W, batch=128, unions=unions,
                               single_layers=False)
                g["variant"], g["seed"], g["set"], g["var"] = v, s, setname, var
                rows.append(g)
            log(f"union {v} s{s} done")
    df = pd.concat(rows)
    save_table(df, STEP, "patch_union")
    agg = df.groupby(["variant", "set", "layer", "cols"])[["tf_w", "tf_eta", "tf_next"]].agg(["mean", "std"]).round(3)
    agg.loc[agg.index.get_level_values("set") == "A", ("tf_w", "mean")] = np.nan  # ill-conditioned on Set A
    agg.loc[agg.index.get_level_values("set") == "A", ("tf_w", "std")] = np.nan
    per_seed = df.groupby(["variant", "set", "layer", "cols", "seed"])[["tf_w", "tf_eta", "tf_next"]].mean()
    lines = ["# Step 2 follow-up: union-of-layers K/V patches", "",
             "Evaluation split of the grid pairs (shared decision token). Layers are patched together, as seen only "
             "by the decision query. TF_w is reported on Set B only (ill-conditioned on Set A).", "",
             agg.to_markdown(), "", "## Per seed (mean over pairs)", "", per_seed.round(3).to_markdown()]
    (out_dir(STEP) / "union_report.md").write_text("\n".join(lines))
    return df


def decide(df, variant, var):
    """Apply the registered decision rules to one variant for z in {w, eta}."""
    setname = "B" if var == "w" else "A"
    col = f"tf_{var}"
    L = int(variant[1])
    d = df[(df.variant == variant) & (df.set == setname)]
    d = d[d.layer != "joint"].copy()
    d["layer"] = d.layer.astype(int)
    fitm = d[d.split == 0].groupby(["layer", "cols"])[col].mean()
    ev = d[d.split == 1]
    region = "distant" if var == "w" else "recent"
    cand = [l for l in range(1, L)] if var == "w" else [l for l in range(0, min(L, 2))]
    out = {"variant": variant, "var": var}
    if var == "w" and L >= 2:
        lstar = max(cand, key=lambda l: fitm.get((l, region), -np.inf))
        out["l_star"] = lstar
        a = [ev[(ev.seed == s) & (ev.layer == lstar) & (ev.cols == region)].sort_values("pair")[col].values for s in SEEDS]
        b = [ev[(ev.seed == s) & (ev.layer == 0) & (ev.cols == region)].sort_values("pair")[col].values for s in SEEDS]
        diff = [x - y for x, y in zip(a, b)]
        bs = hierarchical_bootstrap(diff)
        lvl = hierarchical_bootstrap(a)
        seeds_ok = sum((np.mean(x) >= 0.6) and (np.mean(dx) >= 0.2) for x, dx in zip(a, diff))
        out.update(tf_msg=lvl["estimate"], tf_par_distant=float(np.mean(np.concatenate(b))), diff=bs["estimate"],
                   diff_ci=[bs["ci_lo"], bs["ci_hi"]], seeds_passing=seeds_ok)
        out["H_msg"] = bool(lvl["estimate"] >= 0.6 and bs["estimate"] >= 0.2 and bs["ci_lo"] > 0 and seeds_ok >= 4)
    elif var == "eta":
        lstar = max(cand, key=lambda l: fitm.get((l, "recent"), -np.inf))
        a = [ev[(ev.seed == s) & (ev.layer == lstar) & (ev.cols == "recent")][col].values for s in SEEDS]
        lvl = hierarchical_bootstrap(a)
        out.update(l_star=lstar, tf_msg_recent=lvl["estimate"], tf_msg_ci=[lvl["ci_lo"], lvl["ci_hi"]],
                   seeds_passing=sum(np.mean(x) >= 0.6 for x in a))
        out["H_msg"] = bool(lvl["estimate"] >= 0.6 and out["seeds_passing"] >= 4)
    m = ev.groupby(["layer", "cols"])[col].mean()
    par_cells = [m.get((0, c), np.nan) for c in ("all", "distant", "recent")]
    mid = [m.get((l, "all"), np.nan) - m.get((0, "all"), np.nan) for l in range(1, L)]
    out["H_par"] = bool(np.nanmax(par_cells) >= 0.6 and (len(mid) == 0 or np.nanmax(mid) < 0.1))
    if L >= 3:
        late = max(range(1, L), key=lambda l: m.get((l, "t-1"), -np.inf))
        out["tf_rec"] = float(m.get((late, "t-1"), np.nan))
        out["H_rec"] = bool(out["tf_rec"] >= 0.6 and max(m.get((l, "distant"), 0) for l in range(L)) < 0.1)
    else:
        out["H_rec"] = None
    hyps = [h for h in ("H_msg", "H_par", "H_rec") if out.get(h)]
    out["answer"] = hyps[0] if len(hyps) == 1 else ("mixed" if not hyps else "+".join(hyps))
    jt = ev[ev.cols == "all"]
    out["joint_tf"] = float(df[(df.variant == variant) & (df.set == setname) & (df.layer == "joint") & (df.split == 1)][col].mean())
    _ = jt
    return out


# ------------------------------------------------------------------------------------------- pyvene check
def pyvene_check(proc, an, W, variant="L2_mlp", seed=0, n=128):
    """Hand-check one grid cell against pyvene: at the last layer l = L-1, a K/V path patch for query t at columns S
    equals a pyvene interchange on blocks[L-1].ln1 output at positions S (no later layer reads those columns)."""
    import pyvene as pv

    from phase0.analysis.patch_grid import column_masks
    from phase0.analysis.units import decision_resid, transfer_fraction
    from phase0.model.hooks import collect_kv, kv_patch_spec

    m = load_model(run_dir(STEP, variant), seed)
    L = m.cfg.n_layers
    rid = readouts_final(m, an)
    zf = transition_z(rid, proc, "w")
    P = grid_pairs(proc, "B", 1)
    b, s, t = P["base_t"][:n], P["src_t"][:n], P["t_t"][:n]
    masks = column_masks(t, W, b.shape[1])
    out = {}
    for cs in ("distant", "all"):
        _, kv = collect_kv(m, s)
        _, kvb = collect_kv(m, b)
        store: dict = {}
        fin = f"resid_post.{L - 1}"
        idx = torch.arange(n, device=DEV)
        with torch.no_grad(), hooked(m, [(fin, capture_hook(store))]):
            m(b, kv_patches=kv_patch_spec(kv, [L - 1], masks[cs], t, base_kv=kvb))
        ours = zf(store[fin][idx, t])
        cfg = pv.IntervenableConfig(representations=[pv.RepresentationConfig(
            component=f"blocks[{L - 1}].ln1.output", unit="pos", max_number_of_units=b.shape[1])],
            intervention_types=pv.VanillaIntervention)
        if not hasattr(m, "config"):  # pyvene reads model.config for generic (unregistered) torch models
            from types import SimpleNamespace

            from pyvene.models import modeling_utils as pvu

            m.config = SimpleNamespace(hidden_size=m.cfg.d_model, num_hidden_layers=L, n_layer=L,
                                       num_attention_heads=m.cfg.n_heads, model_type="phase0")
            # components are addressed by module path, so the type maps are empty
            pvu.type_to_module_mapping.setdefault(type(m), {})
            pvu.type_to_dimension_mapping.setdefault(type(m), {})
        im = pv.IntervenableModel(cfg, m)
        im.disable_model_gradients()
        pv_z = []
        for i in range(n):
            pos = torch.nonzero(masks[cs][i]).flatten().tolist()
            st2: dict = {}
            with torch.no_grad(), hooked(m, [(fin, capture_hook(st2))]):
                im({"tokens": b[i:i + 1]}, [{"tokens": s[i:i + 1]}],
                   unit_locations={"sources->base": ([[pos]], [[pos]])})
            pv_z.append(zf(st2[fin][0, t[i]]))
        pv_z = torch.stack(pv_z)
        rb, _ = decision_resid(m, b, t)
        rs, _ = decision_resid(m, s, t)
        tf_ours = transfer_fraction(ours, zf(rb), zf(rs))
        tf_pv = transfer_fraction(pv_z, zf(rb), zf(rs))
        out[cs] = {"max_abs_z_diff": float((ours - pv_z).abs().max()), "tf_ours": float(tf_ours.mean()),
                   "tf_pyvene": float(tf_pv.mean()), "max_abs_tf_diff": float((tf_ours - tf_pv).abs().max())}
    save_json(out, STEP, "pyvene_check")
    log(f"pyvene check: {out}")
    return out


# ------------------------------------------------------------------------------------------- report
def report(proc):
    od = out_dir(STEP)
    depth = pd.read_parquet(od / "depth_curves.parquet")
    grid = pd.read_parquet(od / "patch_grid.parquet")
    grid["layer"] = grid["layer"].astype(str)
    prof = pd.read_parquet(od / "message_profiles.parquet")
    rr = pd.read_parquet(od / "read_ranges.parquet")
    snb = {"mlp": shallowest_near_bayes(depth, True), "attn": shallowest_near_bayes(depth, False)}
    decisions = [decide(grid, v, var) for v in VARIANTS for var in ("w", "eta") if not (var == "w" and v.startswith("L1"))]
    dec = pd.DataFrame(decisions)
    save_table(dec.astype({c: str for c in dec.columns if dec[c].dtype == object}), STEP, "decisions")
    L_star = snb["mlp"]["excess_all"] or 4
    primary_v = f"L{max(L_star, 2)}_mlp"
    prim_w = next(d for d in decisions if d["variant"] == primary_v and d["var"] == "w")
    prim_eta = next(d for d in decisions if d["variant"] == primary_v and d["var"] == "eta")
    eta_label = prim_eta["answer"]
    if prim_eta.get("l_star") == 0 and prim_eta.get("H_msg") and prim_eta.get("H_par"):
        # both registered signatures share the (l = 0, recent window) cell: report what the grid shows
        eta_label = "local recompute (layer-0 K/V of the recent window; matches the shared l = 0 cell of H_msg and H_par)"
    answer = {"w": prim_w["answer"], "eta": eta_label, "eta_rule_label": prim_eta["answer"], "variant": primary_v,
              "shallowest_near_bayes": snb}
    # Message-profile summary: middle-layer per-column log-ratio vs decision-column log-odds
    pv = prof[prof.variant == primary_v].groupby(["site", "target"]).r2.mean().unstack()
    grid_tab = grid[(grid.variant == primary_v) & (grid.split == 1)].groupby(["set", "layer", "cols"])[["tf_w", "tf_eta", "tf_next"]].mean().round(3)
    # TF_w on Set A is ill-conditioned by construction (w is matched, so ||z_s - z_b|| ~ 0): not reported
    grid_tab.loc[grid_tab.index.get_level_values("set") == "A", "tf_w"] = np.nan
    rr_tab = rr[rr.variant == primary_v].groupby(["layer", "head"])[["mean_key_distance", "mass_within_W", "mass_fraction_of_write", "entropy"]].mean().round(3)
    corr = float(np.corrcoef(rr.mass_fraction_of_write, rr.mean_key_distance)[0, 1])
    lines = ["# Step 2 report: transport on P2", "", f"Prereg hash `{prereg_hash(2)}`. Window W = {W_of(proc)}.", "",
             f"## Transport answer (primary variant {primary_v}, the shallowest near-Bayes MLP depth, min 2)", "",
             f"- **w**: {answer['w']}", f"- **η**: {answer['eta']}", "",
             "## Decision-rule evaluation (all variants)", "", dec.round(3).to_markdown(index=False), "",
             "## Depth to near-Bayes (excess nats/token, mean over seeds)", "",
             depth.groupby(["variant"])[["excess_all", "excess_uncertain", "excess_confident"]].mean().to_markdown(), "",
             f"Shallowest near-Bayes depth (≤ {NEAR_BAYES}): {snb}", "",
             f"## Patch grid ({primary_v}, evaluation halves)", "", grid_tab.to_markdown(), "",
             f"## Message profiles ({primary_v}, held-out R², all positions)", "", pv.round(3).to_markdown(), "",
             f"## Read ranges ({primary_v})", "", rr_tab.to_markdown(), "",
             f"Correlation across all heads between write mass fraction and mean key distance: {corr:.3f}", ""]
    pj = od / "pyvene_check.json"
    if pj.exists():
        lines += ["## pyvene hand-check", "", "```json", pj.read_text(), "```"]
    (od / "report.md").write_text("\n".join(lines))
    save_json(answer, STEP, "answer")
    register("patch_grid", "step2/report", {"step": 2}, process="p2", prereg=prereg_hash(2), extra=answer)
    log(answer)
    return answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    a = ap.parse_args()
    prereg()
    proc = load_process("p2")
    an = analysis_set(proc, 4096)
    W = W_of(proc)
    if a.phase in ("depth", "all"):
        depth_curves(proc, an)
    if a.phase in ("profiles", "all"):
        message_profiles(proc, an)
    if a.phase in ("ranges", "all"):
        read_ranges(proc, an, W)
    if a.phase in ("grid", "all"):
        summarize_grid(run_grid(proc, an, W))
    if a.phase == "union":  # exploratory follow-up, not part of the registered 'all'
        run_union(proc, an, W)
    if a.phase in ("pyvene", "all"):
        pyvene_check(proc, an, W)
    if a.phase in ("report", "all"):
        report(proc)
    _ = manifest


if __name__ == "__main__":
    main()
