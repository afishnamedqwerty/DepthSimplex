"""Step 4: joint corridor on squeezed cells — Step 2 patching grid on four Step 3 cells, plus circuit alignment.

  uv run python scripts/step4_analysis.py --phase grid|heads|align|report|all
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
from phase0.analysis.common import DEV, capture_sites, fit_site_readout, grid_pairs, out_dir, save_json, save_table
from phase0.analysis.patch_grid import column_masks, patch_grid
from phase0.analysis.units import LinearZ, decision_resid, transfer_fraction
from phase0.model.hooks import capture_hook, collect_kv, hooked, kv_patch_spec
from phase0.prereg import freeze
from phase0.processes.datasets import analysis_set
from phase0.processes.mess3 import load_process
from phase0.processes.sets import load_meta
from phase0.registry import prereg_hash, register
from phase0.train.checkpoints import load_model, run_dir

STEP = "step4"
GROUP = "step3"  # training group of the analysed models (step3_plateau.py points both at the plateau runs)
CELLS = {"control": "dm64_dmlp256", "residual_squeeze": "dm8_dmlp256", "operator_squeeze": "dm64_dmlp32",
         "joint": "dm8_dmlp32"}
SEEDS = [0, 1, 2, 3, 4]
N_FIT = 2048
CODE = ["scripts/step4_analysis.py", "src/phase0/analysis/patch_grid.py", "src/phase0/analysis/units.py",
        "src/phase0/model/hooks.py"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def prereg(proc):
    return freeze(STEP, {
        "primary": {"mechanism_change": {
            "definition": "grid cell (source layer, column set) with the largest mean TF on the log-odds vector (Set B, "
                          "evaluation half) differs from the control's, in >= 4 of 5 seeds, with TF(new argmax) - "
                          "TF(control's argmax cell) > 0.2 in the squeezed model", "threshold": 0.2}},
        "w_variable": "log-odds log(w_c / w_ref) of the decoded (simplex-projected, floored at 1e-4) block sums; "
                      "ref = component with the largest prior-free mean weight across both histories (per pair)",
        "window": f"W from the P3-G W-probe set: {load_meta(proc, 'wprobe')['W']}",
        "twins": "pairs split by whether base and source dominant components are twins",
        "grid_pairs": "pairs whose decision-column token is shared (as in Step 2)",
        "circuit_alignment": "fraction of MAttr top-k* neurons (w transition, Step 3) with virtual weight into a "
                             "w-carrying head (single-head K/V patch TF_w >= 0.2) above the 90th percentile of all neurons",
    }, CODE)


class LogOddsZ:
    """Log-odds of the decoded component weights against a per-pair reference component."""

    def __init__(self, rid, proc, ref):
        self.rid, self.proc = rid, proc
        self.lin = LinearZ(rid.W, rid.b, np.kron(np.eye(proc.n_comp), np.ones((3, 1))), "w")
        self.ref = ref

    def for_rows(self, a, b):
        return LogOddsZ(self.rid, self.proc, self.ref[a:b])

    def __call__(self, r):
        w = self.lin(r).clamp(min=1e-4)
        w = w / w.sum(-1, keepdim=True)
        lw = w.log()
        idx = torch.arange(len(lw), device=lw.device)
        return lw - lw[idx, self.ref][:, None]


def final_readout(m, an):
    site = m.residual_sites()[-1]
    X = capture_sites(m, an["tokens"][:N_FIT], [site])[site]
    Y = torch.as_tensor(an["belief"][:N_FIT, 1:]).to(DEV)
    return fit_site_readout(X, Y, np.arange(N_FIT // 2), np.arange(N_FIT // 2, N_FIT))[0]


def grid(proc, an, W):
    rows = []
    twins = {frozenset(t) for t in proc.meta["twins"]}
    for role, cell in CELLS.items():
        for s in SEEDS:
            m = load_model(run_dir(GROUP, cell), s)
            rid = final_readout(m, an)
            for setname in ("B", "A"):
                for split in (0, 1):
                    P = grid_pairs(proc, setname, split)
                    ref = torch.as_tensor((P["base_w"] + P["src_w"]).argmax(-1), device=DEV)
                    from phase0.analysis.units import transition_z

                    zf = {"w": LogOddsZ(rid, proc, ref), "eta": transition_z(rid, proc, "eta")}
                    g = patch_grid(m, zf, P["base_t"], P["src_t"], P["t_t"], W, batch=128)
                    cb, cs = P["base_w"].argmax(-1), P["src_w"].argmax(-1)
                    pair_kind = np.where(cb == cs, "same", np.where([frozenset((a, b)) in twins for a, b in zip(cb, cs)],
                                                                    "twin", "non_twin"))
                    g["pair_kind"] = pair_kind[g.pair.values]
                    g["role"], g["cell"], g["seed"], g["set"], g["split"] = role, cell, s, setname, split
                    rows.append(g)
            log(f"grid {role} s{s} done")
    df = pd.concat(rows)
    df["layer"] = df["layer"].astype(str)
    save_table(df, STEP, "patch_grid")
    return df


@torch.no_grad()
def head_tf(proc, an, W):
    """Single-head K/V patches (all s < t) per layer: which heads carry TF_w."""
    rows = []
    for role, cell in CELLS.items():
        for s in SEEDS:
            m = load_model(run_dir(GROUP, cell), s)
            rid = final_readout(m, an)
            P = grid_pairs(proc, "B", 1)
            ref = torch.as_tensor((P["base_w"] + P["src_w"]).argmax(-1), device=DEV)
            zf = LogOddsZ(rid, proc, ref)
            b, src, t = P["base_t"][:256], P["src_t"][:256], P["t_t"][:256]
            zf.ref = ref[:256]
            rb, _ = decision_resid(m, b, t)
            rs, _ = decision_resid(m, src, t)
            _, kv = collect_kv(m, src)
            _, kvb = collect_kv(m, b)
            keys = column_masks(t, W, b.shape[1])["all"]
            fin = m.residual_sites()[-1]
            idx = torch.arange(len(t), device=DEV)
            for l in range(m.cfg.n_layers):
                for h in range(m.cfg.n_heads):
                    k_mix, v_mix = kvb[l][0].clone(), kvb[l][1].clone()
                    k_mix[:, :, h], v_mix[:, :, h] = kv[l][0][:, :, h], kv[l][1][:, :, h]
                    st: dict = {}
                    with hooked(m, [(fin, capture_hook(st))]):
                        m(b, kv_patches=kv_patch_spec({l: (k_mix, v_mix)}, [l], keys, t, base_kv=kvb))
                    tf = transfer_fraction(zf(st[fin][idx, t]), zf(rb), zf(rs))
                    rows.append({"role": role, "cell": cell, "seed": s, "layer": l, "head": h, "tf_w": float(tf.mean())})
    df = pd.DataFrame(rows)
    save_table(df, STEP, "head_tf")
    return df


@torch.no_grad()
def alignment(proc, an, heads):
    rows = []
    cell_dir = RESULTS / "step3" / "cells"
    for role, cell in CELLS.items():
        for s in SEEDS:
            p = cell_dir / f"{cell}_s{s}.json"
            sc = cell_dir / f"{cell}_s{s}_mattr_w.npz"
            if not (p.exists() and sc.exists()):
                continue
            info = json.loads(p.read_text())
            saved = set(np.load(sc).files)
            mrows = [r for r in info.get("mattr", []) if r["transition"] == "w" and r["init"] in saved]
            best = max(mrows, key=lambda r: r.get("spearman_topk", -1))
            S = np.load(sc)[best["init"]]
            k = int(best["k_star"])
            m = load_model(run_dir(GROUP, cell), s)
            # unit order: per layer, neurons then heads (see units.all_units)
            per_layer = m.cfg.d_mlp + m.cfg.n_heads
            order = np.argsort(-S)
            top_neurons = [(int(u // per_layer), int(u % per_layer)) for u in order[:k] if u % per_layer < m.cfg.d_mlp]
            # mean RMS denominators of each attention reader
            st: dict = {}
            tk = torch.as_tensor(an["tokens"][N_FIT:N_FIT + 256]).long().to(DEV)
            with hooked(m, [(f"norm_scale.attn.{l}", capture_hook(st)) for l in range(m.cfg.n_layers)]):
                m(tk)
            rms = {l: float(st[f"norm_scale.attn.{l}"][:, 1:].mean()) for l in range(m.cfg.n_layers)}
            hs = heads[(heads.cell == cell) & (heads.seed == s) & (heads.tf_w >= 0.2)]
            carriers = [(int(r.layer), int(r.head)) for r in hs.itertuples()]
            hits, total = 0, 0
            for (lj, j) in top_neurons:
                total += 1
                hit = False
                for (lh, h) in carriers:
                    if lh <= lj:
                        continue
                    vw = virtual_weights(m, lj, lh, h, rms[lh])  # [d_mlp]
                    if vw[j] > np.percentile(vw, 90):
                        hit = True
                hits += hit
            rows.append({"role": role, "cell": cell, "seed": s, "k_star": k, "n_top_neurons": total,
                         "n_carrier_heads": len(carriers), "alignment": hits / total if total else np.nan,
                         "mattr_init": best["init"]})
    df = pd.DataFrame(rows)
    save_table(df, STEP, "circuit_alignment")
    return df


def virtual_weights(m, l_src, l_head, h, rms):
    """||W_K^h (g ⊙ d_j)|| + ||W_V^h (g ⊙ d_j)|| / reader RMS for every neuron j of layer l_src."""
    D = m.blocks[l_src].mlp.W_down  # [d_model, d_mlp]
    g = m.blocks[l_head].ln1.weight[:, None]
    att = m.blocks[l_head].attn
    dh = m.cfg.d_head
    WK = att.W_K[h * dh:(h + 1) * dh]
    WV = att.W_V[h * dh:(h + 1) * dh]
    x = g * D
    return ((WK @ x).norm(dim=0) + (WV @ x).norm(dim=0)).cpu().numpy() / rms


def report(proc):
    od = out_dir(STEP)
    df = pd.read_parquet(od / "patch_grid.parquet")
    ev = df[(df.split == 1) & (df.layer != "joint")]
    rows = []
    for setname, col in (("B", "tf_w"), ("A", "tf_eta")):
        e = ev[ev.set == setname]
        ctrl = e[e.role == "control"].groupby(["seed", "layer", "cols"])[col].mean()
        ctrl_arg = {s: ctrl.loc[s].idxmax() for s in SEEDS if s in ctrl.index.get_level_values(0)}
        for role in ("residual_squeeze", "operator_squeeze", "joint"):
            g = e[e.role == role].groupby(["seed", "layer", "cols"])[col].mean()
            changes = 0
            detail = []
            for s in SEEDS:
                if s not in g.index.get_level_values(0) or s not in ctrl_arg:
                    continue
                arg = g.loc[s].idxmax()
                diff = float(g.loc[s].max() - g.loc[s].get(ctrl_arg[s], np.nan))
                ch = (arg != ctrl_arg[s]) and diff > 0.2
                changes += ch
                detail.append({"seed": s, "argmax": arg, "control_argmax": ctrl_arg[s], "tf_diff": diff})
            rows.append({"set": setname, "role": role, "seeds_changed": changes, "mechanism_change": changes >= 4,
                         "detail": json.dumps(detail, default=str)})
    dec = pd.DataFrame(rows)
    save_table(dec, STEP, "decisions")
    summ = ev.groupby(["set", "role", "layer", "cols"])[["tf_w", "tf_eta", "tf_next"]].mean().round(3)
    # TF_w on Set A is ill-conditioned by construction (w is matched, so the denominator ~ 0): not reported
    summ.loc[summ.index.get_level_values("set") == "A", "tf_w"] = np.nan
    tw = ev[ev.set == "B"].groupby(["role", "pair_kind", "layer", "cols"]).tf_w.mean().unstack("cols").round(3)
    al_p = od / "circuit_alignment.parquet"
    al = pd.read_parquet(al_p) if al_p.exists() else pd.DataFrame()
    answer = {"mechanism_change_w": {r["role"]: bool(r["mechanism_change"]) for r in rows if r["set"] == "B"},
              "mechanism_change_eta": {r["role"]: bool(r["mechanism_change"]) for r in rows if r["set"] == "A"},
              "circuit_alignment_mean": al.groupby("role").alignment.mean().to_dict() if len(al) else None}
    lines = ["# Step 4 report: transport under pressure", "", f"Prereg hash `{prereg_hash(4)}`.", "",
             "## Decisions", "", dec.drop(columns=["detail"]).to_markdown(index=False), "",
             "## Grid (evaluation halves, mean over seeds and pairs)", "", summ.to_markdown(), "",
             "## Twin vs non-twin Set B pairs (TF on log-odds)", "", tw.to_markdown(), "",
             "## Circuit alignment", "", al.round(3).to_markdown(index=False) if len(al) else "(not available)", ""]
    (od / "report.md").write_text("\n".join(lines))
    save_json(answer, STEP, "answer")
    register("patch_grid", f"{STEP}/report", {"step": 4, "group": GROUP}, process=f"p3g:{proc.hash}",
             prereg=prereg_hash(4), extra=answer)
    log(answer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    a = ap.parse_args()
    proc = load_process("p3g")
    prereg(proc)
    an = analysis_set(proc, 4096)
    W = int(load_meta(proc, "wprobe")["W"])
    if a.phase in ("grid", "all"):
        grid(proc, an, W)
    if a.phase in ("heads", "all", "align"):
        hp = out_dir(STEP) / "head_tf.parquet"
        heads = head_tf(proc, an, W) if (a.phase != "align" or not hp.exists()) else pd.read_parquet(hp)
        if a.phase in ("align", "all"):
            alignment(proc, an, heads)
    if a.phase in ("report", "all"):
        report(proc)


if __name__ == "__main__":
    main()
