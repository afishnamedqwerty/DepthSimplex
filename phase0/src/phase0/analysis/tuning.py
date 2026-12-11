"""Simplex tuning maps with the fractal-support null.

For neuron j and component c: contexts with w_c > 0.8, η_c binned on a barycentric grid of resolution 1/R
(R = 20), bins with >= 30 samples kept, mean activation per bin (gate_pre, up, act separately).
Statistic: number of connected components of superlevel sets at the 50/70/90th percentiles of the map
(summed). Null: best affine fit in η on the occupied bins + residual-bootstrap noise, 1,000 draws. Unimodal iff
statistic <= null 95th percentile. Connectivity is the triangular-lattice 6-neighbourhood.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

R = 20
LEVELS = (50, 70, 90)
STRUCT = np.zeros((3, 3, 3), dtype=int)
STRUCT[1] = [[0, 1, 1], [1, 1, 1], [1, 1, 0]]  # 6-neighbourhood on the (i, j) barycentric lattice, no cross-map links
BRIDGE = 0  # gap-bridging dilation steps (set by the pilot planted-neuron validation)


def bin_index(eta: np.ndarray) -> np.ndarray:
    """Barycentric bin (i, j) with i, j = floor(R * η_0), floor(R * η_1) -> flat index i*(R+1)+j."""
    i = np.clip(np.floor(eta[..., 0] * R).astype(int), 0, R)
    j = np.clip(np.floor(eta[..., 1] * R).astype(int), 0, R)
    return i * (R + 1) + j


def accumulate_maps(acts: torch.Tensor, bins: torch.Tensor, n_bins: int = (R + 1) ** 2):
    """acts [n, U] for contexts of one component, bins [n] -> (sum [n_bins, U], count [n_bins])."""
    U = acts.shape[1]
    s = torch.zeros(n_bins, U, dtype=torch.float64, device=acts.device)
    s.index_add_(0, bins, acts.double())
    cnt = torch.bincount(bins, minlength=n_bins).double()
    return s, cnt


def count_components(maps: np.ndarray, occ: np.ndarray, bridge: int | None = None) -> np.ndarray:
    """maps [M, n_bins] values (only occupied bins meaningful), occ [n_bins] bool -> components summed over
    the percentile levels, per map [M]. ``bridge`` k > 0 joins superlevel bins within 2k lattice steps (dilate by k,
    label, count labels touching the original set), so gaps of the fractal support itself do not split a mode."""
    bridge = BRIDGE if bridge is None else bridge
    M = maps.shape[0]
    total = np.zeros(M, dtype=np.int64)
    vals = maps[:, occ]
    for q in LEVELS:
        thr = np.percentile(vals, q, axis=1)
        sup = np.zeros((M, (R + 1) ** 2), dtype=bool)
        sup[:, occ] = vals >= thr[:, None]
        img = sup.reshape(M, R + 1, R + 1)
        grown = ndimage.binary_dilation(img, structure=STRUCT, iterations=bridge) if bridge else img
        lab, n = ndimage.label(grown, structure=STRUCT)
        if n == 0:
            continue
        lab = np.where(img, lab, 0)  # count only labels that contain original superlevel bins
        flat = lab.reshape(M, -1)
        rows = np.repeat(np.arange(M), flat.shape[1])[flat.reshape(-1) > 0]
        labs = flat.reshape(-1)[flat.reshape(-1) > 0]
        first = np.zeros(n + 1, dtype=np.int64) - 1
        first[labs[::-1]] = rows[::-1]
        total += np.bincount(first[1:][first[1:] >= 0], minlength=M)
    return total


def affine_null(maps: np.ndarray, occ: np.ndarray, centers: np.ndarray, counts: np.ndarray, se: np.ndarray | None,
                n_draws: int, rng, chunk: int = 64) -> np.ndarray:
    """Null 95th percentile of the component statistic per map: best (count-weighted) affine function of η on the
    occupied bins plus bootstrap noise.

    se is None -> residual bootstrap of the affine fit's bin residuals (the spec's null; primary).
    se given   -> sample-level bootstrap of each bin mean, N(0, se_b²) with se_b = within-bin SD / sqrt(n_b)
                  (exploratory variant; it tests departure from affinity rather than unimodality).
    """
    X = np.c_[centers[occ, 0], centers[occ, 1], np.ones(occ.sum())]
    wts = np.sqrt(counts[occ])
    Y = maps[:, occ].T  # [n_occ, M]
    coef, *_ = np.linalg.lstsq(X * wts[:, None], Y * wts[:, None], rcond=None)
    fit = X @ coef  # [n_occ, M]
    resid = Y - fit
    M = maps.shape[0]
    p95 = np.zeros(M)
    n_occ = occ.sum()
    for m0 in range(0, M, chunk):
        mm = slice(m0, min(M, m0 + chunk))
        k = mm.stop - mm.start
        if se is None:
            idx = rng.integers(0, n_occ, size=(n_draws, n_occ))
            draws = fit[None, :, mm] + resid[:, mm][idx]
        else:
            draws = fit[None, :, mm] + se[:, occ].T[None, :, mm] * rng.standard_normal((n_draws, n_occ, k))
        full = np.zeros((n_draws * k, (R + 1) ** 2))
        full[:, occ] = draws.transpose(0, 2, 1).reshape(n_draws * k, n_occ)
        stats = count_components(full, occ).reshape(n_draws, k)
        p95[mm] = np.percentile(stats, 95, axis=0)
    return p95


def bin_centers() -> np.ndarray:
    ii, jj = np.meshgrid(np.arange(R + 1), np.arange(R + 1), indexing="ij")
    return np.stack([(ii.reshape(-1) + 0.5) / R, (jj.reshape(-1) + 0.5) / R], 1)


def tuning_unimodality(sums: np.ndarray, sqsums: np.ndarray, counts: np.ndarray, min_count: int = 30,
                       n_draws: int = 1000, seed: int = 0):
    """sums, sqsums [n_bins, U], counts [n_bins] -> per-neuron statistic, null p95 (primary bin-residual null and
    exploratory sample-level null), unimodal flags, and maps."""
    occ = counts >= min_count
    if occ.sum() < 4:
        return None
    n = np.maximum(counts, 1)[:, None]
    mean = sums / n
    var = np.maximum(sqsums / n - mean ** 2, 0.0)
    maps = mean.T  # [U, n_bins]
    se = np.sqrt(var / n).T
    stat = count_components(maps, occ)
    rng = np.random.default_rng(seed)
    p95 = affine_null(maps, occ, bin_centers(), counts, None, n_draws, rng)
    p95s = affine_null(maps, occ, bin_centers(), counts, se, min(n_draws, 200), rng)  # exploratory: 200 draws
    return {"stat": stat, "null_p95": p95, "unimodal": stat <= p95, "null_p95_sample": p95s,
            "unimodal_sample": stat <= p95s, "occupied": occ, "maps": maps, "n_occupied": int(occ.sum())}


def planted_validation(counts: np.ndarray, min_count: int = 30, n_each: int = 100, sample_sd: float = 1.0,
                       n_draws: int = 1000, seed: int = 0) -> dict:
    """Synthetic one-bump and two-bump neurons on the real reachable support (bump height 1, per-sample noise SD
    ``sample_sd``, bin means over the real bin counts); the null must call them correctly at >= 95%."""
    rng = np.random.default_rng(seed)
    occ = counts >= min_count
    C = bin_centers()
    pts = C[occ]
    se = sample_sd / np.sqrt(np.maximum(counts, 1))
    maps, labels = [], []
    for kind in (1, 2):
        for _ in range(n_each):
            m = np.zeros(len(C))
            centers = pts[rng.choice(len(pts), kind, replace=False)]
            if kind == 2:  # ensure the two bumps are well separated
                while np.linalg.norm(centers[0] - centers[1]) < 0.35:
                    centers = pts[rng.choice(len(pts), 2, replace=False)]
            for c in centers:
                m += np.exp(-((C - c) ** 2).sum(1) / (2 * 0.06 ** 2))
            maps.append(m + se * rng.standard_normal(len(C)))
            labels.append(kind)
    maps, labels = np.array(maps), np.array(labels)
    stat = count_components(maps, occ)
    out = {"n_occupied": int(occ.sum()), "sample_sd": sample_sd}
    for name, s in (("bin_residual", None), ("sample_level", np.broadcast_to(se, maps.shape))):
        uni = stat <= affine_null(maps, occ, C, counts, s, n_draws, rng)
        out[name] = {"one_bump_called_unimodal": float(uni[labels == 1].mean()),
                     "two_bump_called_multimodal": float((~uni[labels == 2]).mean())}
    out["one_bump_called_unimodal"] = out["bin_residual"]["one_bump_called_unimodal"]
    out["two_bump_called_multimodal"] = out["bin_residual"]["two_bump_called_multimodal"]
    return out
