"""Shared helpers for step analyses: residual capture (custom and TransformerLens), site readouts with
fold discipline, pair-set tensors, hierarchical bootstrap, and result IO.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase0 import RESULTS
from phase0.analysis.readouts import SuffStats, r2
from phase0.model.hooks import capture_hook, hooked
from phase0.processes.sets import load_pairs

DEV = "cuda"


def out_dir(step: str) -> Path:
    d = RESULTS / step
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_table(df: pd.DataFrame, step: str, name: str) -> Path:
    p = out_dir(step) / f"{name}.parquet"
    df.to_parquet(p, index=False)
    return p


def save_json(obj, step: str, name: str) -> Path:
    p = out_dir(step) / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=_json_default))
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ------------------------------------------------------------------------------------------ residual capture
def tl_site(site: str) -> str:
    kind, l = site.split(".")
    return f"blocks.{l}.hook_{kind}"


@torch.no_grad()
def capture_sites(model, tokens, sites: list[str], batch: int = 256, positions=slice(1, None), tl: bool = False,
                  to_cpu: bool = False) -> dict[str, torch.Tensor]:
    """Residual (or any) sites for all sequences, positions ``positions``: {site: [N, P, d]} float32."""
    out = {s: [] for s in sites}
    for b0 in range(0, len(tokens), batch):
        tk = torch.as_tensor(tokens[b0:b0 + batch]).long().to(DEV)
        if tl:
            names = {tl_site(s): s for s in sites}
            _, cache = model.run_with_cache(tk, names_filter=lambda n: n in names)
            for n, s in names.items():
                v = cache[n][:, positions].float()
                out[s].append(v.cpu() if to_cpu else v)
        else:
            store: dict = {}
            with hooked(model, [(s, capture_hook(store, None)) for s in sites]):
                model(tk)
            for s in sites:
                v = store[s][:, positions].float()
                out[s].append(v.cpu() if to_cpu else v)
    return {s: torch.cat(v) for s, v in out.items()}


def fit_site_readout(X: torch.Tensor, Y: torch.Tensor, fit_seqs: np.ndarray, eval_seqs: np.ndarray,
                     mask: torch.Tensor | None = None) -> tuple[object, float, torch.Tensor]:
    """Ridge from X [N, P, d] to Y [N, P, k] fit on sequences ``fit_seqs`` (5-fold CV by sequence), scored on
    ``eval_seqs``. ``mask`` [N, P] selects rows. Returns (ridge, held-out R², eval predictions)."""
    d, k = X.shape[-1], Y.shape[-1]
    P = X.shape[1]
    st = SuffStats(d, k, 5, DEV)
    fs = torch.as_tensor(fit_seqs, device=X.device)
    Xf, Yf = X[fs], Y[fs].to(X.device)
    groups = fs[:, None].expand(-1, P)
    if mask is not None:
        m = mask[fs].to(X.device)
        st.add(Xf[m], Yf[m], (groups[m] * 2654435761) % 5)
    else:
        st.add(Xf.reshape(-1, d), Yf.reshape(-1, k), (groups.reshape(-1) * 2654435761) % 5)
    rid = st.fit()
    es = torch.as_tensor(eval_seqs, device=X.device)
    Xe, Ye = X[es], Y[es].to(X.device)
    if mask is not None:
        m = mask[es].to(X.device)
        pred = rid(Xe[m])
        score = r2(pred, Ye[m])
    else:
        pred = rid(Xe.reshape(-1, d))
        score = r2(pred, Ye.reshape(-1, k))
    return rid, score, pred


# ------------------------------------------------------------------------------------------ pair sets
def pair_tensors(process, name: str, split: int | None = 1) -> dict:
    """Pair set as tensors on the GPU. split: 0 = fit half, 1 = evaluation half, None = all."""
    p = load_pairs(process, name)
    sel = np.ones(len(p["t"]), bool) if split is None else (p["split"] == split)
    out = {k: v[sel] for k, v in p.items()}
    out["base_t"] = torch.as_tensor(out["base"]).long().to(DEV)
    out["src_t"] = torch.as_tensor(out["src"]).long().to(DEV)
    out["t_t"] = torch.as_tensor(out["t"]).long().to(DEV)
    return out


# ------------------------------------------------------------------------------------------ statistics
def hierarchical_bootstrap(values_by_seed: list[np.ndarray], n_boot: int = 10000, seed: int = 0,
                           stat=np.mean) -> dict:
    """Resample seeds, then items within seed; returns point estimate, 95% CI, per-seed statistics."""
    rng = np.random.default_rng(seed)
    vs = [np.asarray(v, dtype=np.float64) for v in values_by_seed if len(v)]
    K = len(vs)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, K, K)
        boots[b] = stat(np.concatenate([vs[i][rng.integers(0, len(vs[i]), len(vs[i]))] for i in pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": float(stat(np.concatenate(vs))), "ci_lo": float(lo), "ci_hi": float(hi),
            "per_seed": [float(stat(v)) for v in vs]}


def grid_pairs(process, name: str, split: int | None = 1) -> dict:
    """Pairs for the K/V corridor grid: restricted to pairs whose decision-column token is shared, so base and
    source differ only at columns s < t and the joint patch (all layers, all s < t) anchors TF at 1.0."""
    P = pair_tensors(process, name, split)
    idx = np.arange(len(P["t"]))
    keep = P["base"][idx, P["t"]] == P["src"][idx, P["t"]]
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()
           if not k.endswith("_t")}
    sel = torch.as_tensor(np.nonzero(keep)[0], device=DEV)
    for k in ("base_t", "src_t", "t_t"):
        out[k] = P[k][sel]
    out["n_total"], out["n_kept"] = int(len(keep)), int(keep.sum())
    return out
