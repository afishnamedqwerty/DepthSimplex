"""Exact analysis targets by family, aligned to model positions 0..T-1 ([N, T, dim] float32).

Families (spec 'Targets by family'):
  state      b, w, logodds (vs reference = last component), eta (per component, masked when w_c <= w_min)
  future     fut1, fut2, fut3          k-step distributions
  message    ell, logratio, proposal   per-column messages of token x_p (NaN at BOS)
  aggregate  decay_{γ}, bigram_{8,32,all}, suffix_{1..4}
  control    token, position
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process

W_MIN = 0.05
GAMMAS = (0.5, 0.8, 0.95, 0.99)
WINDOWS = (8, 32, None)

FAMILIES = {
    "state": ["b", "w", "logodds", "eta"],
    "future": ["fut1", "fut2", "fut3"],
    "message": ["ell", "logratio", "proposal"],
    "aggregate": [f"decay_{g}" for g in GAMMAS] + ["bigram_8", "bigram_32", "bigram_all"]
                 + [f"suffix_{k}" for k in range(1, 5)],
    "control": ["token", "position"],
}


def raw_of(tokens: np.ndarray) -> np.ndarray:
    raw = tokens[:, 1:].astype(np.int64) - 1
    return np.where(raw < 0, 0, raw)


def state_targets(process: Process, tokens: np.ndarray, chunk: int = 1024) -> dict[str, np.ndarray]:
    raw = raw_of(tokens)
    keys = ("b", "w", "logodds", "eta", "eta_mask", "ell", "logratio", "proposal", "loss",
            "fut1", "fut2", "fut3")
    out: dict = {k: [] for k in keys}
    for i in range(0, len(raw), chunk):
        f = run_filter(process, raw[i:i + chunk])
        out["b"].append(f["b"])
        out["w"].append(f["w"])
        out["logodds"].append(f["logw"][..., :-1] - f["logw"][..., -1:])
        out["eta"].append(f["eta"].reshape(*f["eta"].shape[:2], -1))
        out["eta_mask"].append(np.repeat(f["w"] > W_MIN, 3, axis=-1))
        ell = f["ell"]
        out["ell"].append(ell)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["logratio"].append(np.log(ell[..., :-1]) - np.log(ell[..., -1:]))
        out["proposal"].append(f["prop"].reshape(*f["prop"].shape[:2], -1))
        loss = np.concatenate([np.full((f["loss"].shape[0], 1), np.nan), f["loss"]], 1)
        out["loss"].append(loss)  # loss of token at position p given x_<p
        for k in (1, 2, 3):
            out[f"fut{k}"].append(futures(process, f["b"], k))
    return {k: np.concatenate(v).astype(np.float32) if k != "eta_mask" else np.concatenate(v)
            for k, v in out.items()}


def aggregate_targets(tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Decayed histograms, windowed bigram counts and suffix one-hots, aligned to positions (BOS = zeros)."""
    raw = raw_of(tokens)
    N, L = raw.shape
    onehot = np.zeros((N, L + 1, 3), np.float32)
    onehot[:, 1:] = np.eye(3, dtype=np.float32)[raw]
    out = {}
    for g in GAMMAS:
        h = np.zeros((N, L + 1, 3), np.float32)
        for t in range(1, L + 1):
            h[:, t] = g * h[:, t - 1] + onehot[:, t]
        out[f"decay_{g}"] = h
    big = np.zeros((N, L + 1, 9), np.float32)  # bigram ending at position p (x_{p-1}, x_p)
    big[:, 2:] = np.eye(9, dtype=np.float32)[raw[:, :-1] * 3 + raw[:, 1:]]
    cs = np.cumsum(big, axis=1)
    for wdw in WINDOWS:
        if wdw is None:
            out["bigram_all"] = cs
        else:
            shifted = np.zeros_like(cs)
            shifted[:, wdw:] = cs[:, :-wdw]
            out[f"bigram_{wdw}"] = cs - shifted
    for k in range(1, 5):
        code = np.zeros((N, L + 1), np.int64)
        valid = np.zeros((N, L + 1), bool)
        for p in range(k, L + 1):
            c = np.zeros(N, np.int64)
            for j in range(k):
                c = c * 3 + raw[:, p - k + j]
            code[:, p] = c
            valid[:, p] = True
        oh = np.zeros((N, L + 1, 3 ** k), np.float32)
        nn, pp = np.nonzero(valid)
        oh[nn, pp, code[nn, pp]] = 1
        out[f"suffix_{k}"] = oh
    out["token"] = onehot
    out["position"] = np.broadcast_to((np.arange(L + 1, dtype=np.float32) / L)[None, :, None], (N, L + 1, 1)).copy()
    return out


def all_targets(process: Process, tokens: np.ndarray) -> dict[str, np.ndarray]:
    return {**state_targets(process, tokens), **aggregate_targets(tokens)}


def targets_parquet(process: Process, tokens: np.ndarray, path) -> None:
    """Spec storage format: one row per (sequence, position) with weights, states, messages and futures."""
    st = state_targets(process, tokens)
    N, T = tokens.shape
    cols = {"seq": np.repeat(np.arange(N), T), "pos": np.tile(np.arange(T), N),
            "token": tokens.reshape(-1).astype(np.int8)}
    for k in ("w", "logodds", "eta", "ell", "logratio", "proposal", "fut1", "fut2", "fut3", "loss"):
        v = st[k].reshape(N * T, -1)
        for j in range(v.shape[1]):
            cols[f"{k}_{j}"] = v[:, j]
    pd.DataFrame(cols).to_parquet(path, index=False)
