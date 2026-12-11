"""Exploratory: why do residual clamps at an intermediate site barely propagate to the final readout?

The Step 1 clamp replaced the decoded-belief subspace (row space of the 6-dim belief readout) at EVERY column <= t
with the source run's value, and the final-site readout matched the source in only 0.8-4% of clamps. This script
decomposes that failure on the Step 1 anchor models (seeds 0-4, exploratory) at resid_post.1 and resid_post.2:

  belief_colt     belief subspace, decision column t only
  belief_all      belief subspace, all columns <= t           (the Step 1 clamp)
  beliefmsg_all   span of belief + message readouts (log-odds, per-column l_c, log-ratio, proposal), all columns <= t
  random_all      random subspace of the same dimension as beliefmsg, all columns <= t (dimension control)
  full_colt       entire residual vector, column t only
  full_all        entire residual vector, all columns <= t (sanity: must reproduce the source exactly)

Reported per condition: fraction of pairs whose final-site belief readout is within eps_final of the source's,
mean transfer fraction of the decoded belief, and mean transfer fraction of the next-token distribution.

  uv run python scripts/clamp_decomposition.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

import phase0  # noqa: F401
from phase0.analysis.common import DEV, capture_sites, fit_site_readout, save_table
from phase0.analysis.targets import state_targets
from phase0.analysis.units import transfer_fraction
from phase0.model.hooks import capture_hook, clamp_hook, hooked, replace_hook
from phase0.processes.datasets import analysis_set
from phase0.processes.mess3 import load_process
from phase0.train.checkpoints import load_model, run_dir

sys.path.insert(0, str(phase0.ROOT / "scripts"))
import step1_analysis as s1  # noqa: E402

N_FIT = s1.N_FIT
MSG_TARGETS = ("logodds", "ell", "logratio", "proposal")


def site_readouts(model, an, tg, site):
    X = capture_sites(model, an["tokens"], [site])[site]
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, len(an["tokens"]))
    W = []
    for name in MSG_TARGETS:
        Y = torch.as_tensor(tg[name][:, 1:]).float().to(DEV)
        mask = torch.isfinite(Y).all(-1)
        Y = torch.nan_to_num(Y)
        rid, _, _ = fit_site_readout(X, Y, fit, ev, mask=mask)
        W.append(rid.W.T)
    return torch.cat(W)  # [k_msg, d]


@torch.no_grad()
def run(model, rid, eps_fin, an, site, Wb, Wm, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ev = np.arange(N_FIT, len(an["tokens"]))
    bi, si = rng.choice(ev, n), rng.choice(ev, n)
    t = torch.as_tensor(rng.integers(16, an["tokens"].shape[1], n), device=DEV)
    base = torch.as_tensor(an["tokens"][bi]).long().to(DEV)
    src = torch.as_tensor(an["tokens"][si]).long().to(DEV)
    fin = model.residual_sites()[-1]
    Wbm = torch.cat([Wb, Wm])
    g = torch.Generator(device="cpu").manual_seed(seed)
    Wr = torch.randn(int(torch.linalg.matrix_rank(Wbm.double())), Wb.shape[1], generator=g).to(DEV)
    rows = []
    for b0 in range(0, n, 250):
        b, s, tt = base[b0:b0 + 250], src[b0:b0 + 250], t[b0:b0 + 250]
        idx = torch.arange(b.shape[0], device=DEV)
        T = b.shape[1]
        colt = torch.arange(T, device=DEV)[None, :] == tt[:, None]
        allc = torch.arange(T, device=DEV)[None, :] <= tt[:, None]
        st_s: dict = {}
        with hooked(model, [(site, capture_hook(st_s)), (fin, capture_hook(st_s))]):
            ls = model(s)[idx, tt].softmax(-1)
        st_b: dict = {}
        with hooked(model, [(fin, capture_hook(st_b))]):
            lb = model(b)[idx, tt].softmax(-1)
        zs, zb = rid(st_s[fin][idx, tt]), rid(st_b[fin][idx, tt])
        conds = {"belief_colt": clamp_hook(Wb, st_s[site], colt), "belief_all": clamp_hook(Wb, st_s[site], allc),
                 "beliefmsg_all": clamp_hook(Wbm, st_s[site], allc), "random_all": clamp_hook(Wr, st_s[site], allc),
                 "full_colt": replace_hook(st_s[site], colt), "full_all": replace_hook(st_s[site], allc)}
        for name, hk in conds.items():
            got: dict = {}
            with hooked(model, [(site, hk), (fin, capture_hook(got))]):
                lp = model(b)[idx, tt].softmax(-1)
            zp = rid(got[fin][idx, tt])
            rows.append(pd.DataFrame({"condition": name, "within_eps": ((zp - zs).abs().sum(-1) <= eps_fin).cpu().numpy(),
                                      "tf_belief": transfer_fraction(zp, zb, zs).cpu().numpy(),
                                      "tf_next": transfer_fraction(lp, lb, ls).cpu().numpy()}))
    df = pd.concat(rows)
    out = df.groupby("condition").agg(frac_within_eps_final=("within_eps", "mean"), tf_belief=("tf_belief", "median"),
                                       tf_next=("tf_next", "median")).reset_index()
    out["k_belief"], out["k_beliefmsg"] = int(Wb.shape[0]), int(torch.linalg.matrix_rank(Wbm.double()))
    return out


def main():
    proc = load_process("p2")
    an = analysis_set(proc, 4096)
    tg = state_targets(proc, an["tokens"])
    res = []
    for seed in s1.SEEDS:
        model = load_model(run_dir("step1", "anchor"), seed)
        rid, eps, _ = s1.final_readouts(model, an, proc)
        fin = model.residual_sites()[-1]
        for site in ("resid_post.1", "resid_post.2"):
            Wm = site_readouts(model, an, tg, site)
            o = run(model, rid[fin], eps[fin], an, site, rid[site].W.T, Wm, seed=seed)
            o["seed"], o["site"] = seed, site
            res.append(o)
            print(o.to_string(index=False), flush=True)
    df = pd.concat(res)
    save_table(df, "step1", "clamp_decomposition")
    print(df.groupby(["site", "condition"])[["frac_within_eps_final", "tf_belief", "tf_next"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
