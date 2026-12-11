"""Squeeze statistics for P3-G: selectivity, co-tuning, twin-sharing index, Mantel test, four-way Set C
diagnosis, and write interference.
"""
from __future__ import annotations

import itertools

import numpy as np


def selectivity(acts: np.ndarray, w: np.ndarray, conf: float = 0.8) -> np.ndarray:
    """acts [n, U], w [n, C] -> s [U, C]: mean activation on confident contexts (w_c > conf) of component c."""
    C = w.shape[1]
    out = np.full((acts.shape[1], C), np.nan)
    for c in range(C):
        m = w[:, c] > conf
        if m.sum():
            out[:, c] = acts[m].mean(0)
    return out


def cotuning(s: np.ndarray) -> np.ndarray:
    """M(c, c') = correlation across neurons of s_j(c) and s_j(c')."""
    return np.corrcoef(s.T)


def twin_sharing(M: np.ndarray, twins: list[tuple[int, int]]) -> float:
    C = M.shape[0]
    tw = {frozenset(t) for t in twins}
    pairs = list(itertools.combinations(range(C), 2))
    t_vals = [M[a, b] for a, b in pairs if frozenset((a, b)) in tw]
    n_vals = [M[a, b] for a, b in pairs if frozenset((a, b)) not in tw]
    return float(np.mean(t_vals) - np.mean(n_vals))


def twin_sharing_bootstrap(s_by_seed: list[np.ndarray], twins, n_boot: int = 10000, seed: int = 0) -> dict:
    """Hierarchical bootstrap: resample seeds, then neurons within seed; the index is computed on the pooled
    resampled neurons. Returns the point estimate, 95% CI and per-seed values."""
    rng = np.random.default_rng(seed)
    per_seed = [twin_sharing(cotuning(s), twins) for s in s_by_seed]
    point = twin_sharing(cotuning(np.concatenate(s_by_seed)), twins)
    boots = np.empty(n_boot)
    K = len(s_by_seed)
    for b in range(n_boot):
        ss = [s_by_seed[i] for i in rng.integers(0, K, K)]
        pooled = np.concatenate([x[rng.integers(0, len(x), len(x))] for x in ss])
        with np.errstate(invalid="ignore"):
            boots[b] = twin_sharing(cotuning(pooled), twins)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"index": point, "ci_lo": float(lo), "ci_hi": float(hi), "per_seed": per_seed,
            "n_seeds_positive": int(sum(v > 0 for v in per_seed))}


def mantel(M: np.ndarray, kl: np.ndarray, n_perm: int = 10000, seed: int = 0) -> dict:
    """Correlation of M with exp(-KL rate) (symmetrized) over the 28 off-diagonal pairs; label permutations."""
    rng = np.random.default_rng(seed)
    S = np.exp(-0.5 * (kl + kl.T))
    C = M.shape[0]
    iu = np.triu_indices(C, 1)
    obs = np.corrcoef(M[iu], S[iu])[0, 1]
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(C)
        null[i] = np.corrcoef(M[np.ix_(p, p)][iu], S[iu])[0, 1]
    return {"r": float(obs), "p": float((np.sum(null >= obs) + 1) / (n_perm + 1))}


def write_interference(coact: np.ndarray, W_down: np.ndarray, pref: np.ndarray) -> dict:
    """Ω_ij = E[|a_i a_j|] · cos²(d_i, d_j) over neuron pairs (co-activation weighted by write overlap), split
    into within-component (same preferred component) and cross-component pairs. ``coact`` = E|a_i a_j| [U, U]."""
    co = np.asarray(coact, dtype=np.float64)
    D = W_down / np.maximum(np.linalg.norm(W_down, axis=0, keepdims=True), 1e-12)  # [d, U]
    cos2 = (D.T @ D) ** 2
    Om = co * cos2
    iu = np.triu_indices(len(pref), 1)
    same = pref[iu[0]] == pref[iu[1]]
    vals = Om[iu]
    return {"omega_within": float(vals[same].mean()) if same.any() else float("nan"),
            "omega_cross": float(vals[~same].mean()) if (~same).any() else float("nan"),
            "cos2_within": float(cos2[iu][same].mean()) if same.any() else float("nan"),
            "cos2_cross": float(cos2[iu][~same].mean()) if (~same).any() else float("nan")}


def four_way(behav_kl: np.ndarray, single_gap: np.ndarray, lin_gap: np.ndarray, nonlin_gap: np.ndarray,
             thr: dict) -> dict:
    """Classify each Set C pair:
      information loss   — behaviour does not separate the pair and no readout does
      population coding  — linear readout separates, no single neuron does
      nonlinear encoding — only the nonlinear readout separates
      rerouting          — behaviour separates but no residual readout at the decision column does
      single-neuron      — a single neuron separates the pair
    """
    beh = behav_kl > thr["behav_kl"]
    sn = single_gap > thr["single"]
    li = lin_gap > thr["linear"]
    nl = nonlin_gap > thr["nonlinear"]
    cats = np.where(sn, "single_neuron",
                    np.where(li, "population_coding",
                             np.where(nl, "nonlinear_encoding",
                                      np.where(beh, "rerouting", "information_loss"))))
    vals, counts = np.unique(cats, return_counts=True)
    frac = {v: float(c) / len(cats) for v, c in zip(vals, counts)}
    return {"fractions": frac, "categories": cats, "means": {"behav_kl": float(behav_kl.mean()),
                                                              "single_gap": float(single_gap.mean()),
                                                              "linear_gap": float(lin_gap.mean()),
                                                              "nonlinear_gap": float(nonlin_gap.mean())}}


def dissimilar_modes(sel_mat, proc, frac=0.5):
    """Per neuron: components where selectivity exceeds frac x its max (above the cross-component mean); flag if
    they include a non-twin pair with KL >= the frozen non-twin floor."""
    twins = {frozenset(t) for t in proc.meta["twins"]}
    K = np.array(proc.meta["kl_rate"])
    floor = proc.meta["non_twin_min_kl"]
    flags = []
    for s in sel_mat:
        z = s - np.nanmean(s)
        top = np.nonzero(z > frac * np.nanmax(z))[0] if np.nanmax(z) > 0 else []
        bad = any(frozenset((a, c)) not in twins and min(K[a, c], K[c, a]) >= floor - 1e-9
                  for i, a in enumerate(top) for c in top[i + 1:])
        flags.append(bad)
    return np.array(flags)
