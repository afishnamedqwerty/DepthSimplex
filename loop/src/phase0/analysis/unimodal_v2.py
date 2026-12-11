"""Repaired unimodality test (Step 3, v4): parametric one-bump vs two-bump fits with a parametric bootstrap.

A tuning map is the vector of bin means y_b over the occupied barycentric bins b (counts n_b >= 30); bins are
weighted by n_b (bin-mean variance ∝ 1/n_b). Candidate bump centres lie on a 3 x 3 sub-bin lattice inside the
occupied bins (farthest-point subsets of H0_CENTERS / MAX_CENTERS).

H0 (unimodal):  y = a + β·η + h·g(η),  g one atom from (h any sign)
                  - isotropic Gaussian bumps exp(-|η-μ|²/2s²), s in WIDTHS
                  - anisotropic Gaussian bumps, 6 orientations, (σ_major, σ_minor) in ANISO
                  - sigmoid ridges σ((u·η - τ)/s), u on 12 directions, τ at 19 quantiles of u·η, s in RIDGE_S
                  - ReLU ridges max(0, ±(u·η - τ)), same u and τ
H1 (two modes): y = a + β·η + h1·φ(μ1, s) + h2·φ(μ2, s), h1, h2 > 0, one width s in WIDTHS for both bumps,
                |μ1 - μ2| >= max(SEP_FACTOR·s, SEP_MIN) (separated peaks).
Each family is fit by exhaustive search over its atoms with weighted least squares for the linear coefficients.

Statistic T = (SSE0 - SSE1) / SSE1. Null: parametric bootstrap y* = ŷ0 + σ̂·ε/√n_b, ε ~ N(0, 1), with
σ̂² = min(SSE0, SSE1) / (n - 7), refitting both families on every draw. p = (1 + #{T* >= T}) / (1 + B).
A map is multimodal iff p < α_map AND the best H1 fit's smaller peak is >= RATIO_MIN x its larger peak (effect
size: a second mode, not a small correction absorbing H0 misfit). α_map = 0.05 / (number of testable supports)
(Bonferroni over a neuron's maps). Supports with fewer than MIN_BINS occupied bins are not testable; supports
whose planted gate fails are not used (see scripts/step3_unimodality_v2.py).
"""
from __future__ import annotations

import numpy as np
import torch

from phase0.analysis.tuning import R as R_GRID
from phase0.analysis.tuning import bin_centers

WIDTHS = (0.04, 0.06, 0.1, 0.15)
ANISO = ((0.1, 0.04), (0.15, 0.05), (0.25, 0.08))
N_ORIENT = 6
RIDGE_S = (0.02, 0.03, 0.05, 0.07, 0.1, 0.15)
N_DIRS = 12
TAU_Q = tuple(np.linspace(0.05, 0.95, 19))
SEP_FACTOR = 3.0
SEP_MIN = 0.2
RATIO_MIN = 0.3
MIN_BINS = 10
MAX_CENTERS = 128  # H1 centre budget (v2: 48 bin centres; v3: 96 bin centres)
H0_CENTERS = 400


def _candidate_centers(pts: np.ndarray, k: int | None = None) -> np.ndarray:
    """All occupied bin centres, or a farthest-point subset of k (default MAX_CENTERS) of them when larger."""
    k = MAX_CENTERS if k is None else k
    if len(pts) <= k:
        return pts
    idx = [int(np.argmin(((pts - pts.mean(0)) ** 2).sum(1)))]
    d = ((pts - pts[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, ((pts - pts[j]) ** 2).sum(1))
    return pts[idx]


class Designs:
    """Precomputed weighted projections for every atom of H0 and H1 on one support (occupied bins)."""

    def __init__(self, counts: np.ndarray, min_count: int = 30, device="cpu", dtype=torch.float64):
        occ = counts >= min_count
        self.occ = occ
        self.n = int(occ.sum())
        self.testable = self.n >= MIN_BINS
        if not self.testable:
            return
        pts = bin_centers()[occ]
        self.pts = pts
        sw = np.sqrt(counts[occ].astype(np.float64))
        self.sw = sw
        A = np.c_[np.ones(self.n), pts] * sw[:, None]  # affine basis, weighted
        Qa, _ = np.linalg.qr(A)
        self.Qa = Qa

        def orth(cols):  # [n, ...] weighted extra columns -> orthogonalised against the affine basis
            cols = cols * sw.reshape((-1,) + (1,) * (cols.ndim - 1))
            flat = cols.reshape(self.n, -1)
            flat = flat - Qa @ (Qa.T @ flat)
            return flat.reshape(cols.shape)

        # candidate centres: a 3 x 3 sub-bin lattice inside every occupied bin (offsets ±1/3 bin), so true bump
        # centres anywhere in a bin are within 1/6 bin of a candidate; farthest-point subsets cap the budget
        off = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]) / (3.0 * R_GRID)
        sub = (pts[:, None, :] + off[None]).reshape(-1, 2)
        cen = _candidate_centers(sub)
        d2 = ((pts[:, None, :] - cen[None, :, :]) ** 2).sum(-1)  # [n, C]
        bumps = np.stack([np.exp(-d2 / (2 * s * s)) for s in WIDTHS], -1)  # [n, C, S]
        cen0 = _candidate_centers(sub, H0_CENTERS)
        diff = pts[:, None, :] - cen0[None, :, :]  # [n, C0, 2]
        d20 = (diff ** 2).sum(-1)
        atoms = [np.exp(-d20 / (2 * s * s)) for s in WIDTHS]
        for th in np.arange(N_ORIENT) * np.pi / N_ORIENT:
            a1 = diff[..., 0] * np.cos(th) + diff[..., 1] * np.sin(th)
            a2 = -diff[..., 0] * np.sin(th) + diff[..., 1] * np.cos(th)
            for sM, sm in ANISO:
                atoms.append(np.exp(-0.5 * ((a1 / sM) ** 2 + (a2 / sm) ** 2)))
        ang = np.arange(N_DIRS) * np.pi / N_DIRS
        U = np.stack([np.cos(ang), np.sin(ang)], 1)
        proj = pts @ U.T  # [n, D]
        ridges = []
        for di in range(N_DIRS):
            for q in TAU_Q:
                tau = np.quantile(proj[:, di], q)
                for s in RIDGE_S:
                    ridges.append(1.0 / (1.0 + np.exp(-(proj[:, di] - tau) / s)))
                ridges.append(np.maximum(proj[:, di] - tau, 0.0))
                ridges.append(np.maximum(tau - proj[:, di], 0.0))
        h0_cols = np.concatenate([np.concatenate(atoms, 1), np.stack(ridges, 1)], 1)  # [n, D0]
        h0 = orth(h0_cols)
        nrm = np.linalg.norm(h0, axis=0)
        keep0 = nrm > 1e-6 * max(nrm.max(), 1e-12)
        self.h0_unit = h0[:, keep0] / nrm[keep0]  # [n, D0]; 1-column projections
        self.h0_raw_scale = nrm[keep0]
        # H1: pairs of separated centres with a shared width
        B = orth(bumps)  # [n, C, S]
        pairs = []
        for si, s in enumerate(WIDTHS):
            sep = max(SEP_FACTOR * s, SEP_MIN)
            dc = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
            ii, jj = np.nonzero(np.triu(dc >= sep, 1))
            for i, j in zip(ii, jj):
                pairs.append((i, j, si))
        pairs = np.array(pairs, dtype=np.int64).reshape(-1, 3)
        X1 = np.stack([B[:, pairs[:, 0], pairs[:, 2]], B[:, pairs[:, 1], pairs[:, 2]]], -1)  # [n, P, 2]
        X1 = np.transpose(X1, (1, 0, 2))  # [P, n, 2]
        # weighted 2-column least squares via QR per pair: coefficients = R^-1 Q^T y, SSE reduction = |Q^T y|²
        Q, Rm = np.linalg.qr(X1)  # Q [P, n, 2], R [P, 2, 2]
        ok = np.abs(np.diagonal(Rm, axis1=1, axis2=2)).min(1) > 1e-8
        self.n_pairs = int(ok.sum())
        self.Q1 = Q[ok]
        self.Rinv1 = np.linalg.inv(Rm[ok])
        self.device, self.dtype = device, dtype
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=dtype)  # noqa: E731
        self.t_sw, self.t_Qa, self.t_h0 = t(sw), t(Qa), t(self.h0_unit)
        self.t_Q1, self.t_Rinv1 = t(self.Q1), t(self.Rinv1)

    def fit(self, Y: torch.Tensor, chunk: int = 4096):
        """Y [n, M] unweighted bin means -> SSE0, SSE1, H1 peak ratio min(h)/max(h) [M], fitted H0 [n, M]."""
        Yw = Y * self.t_sw[:, None]
        Yr = Yw - self.t_Qa @ (self.t_Qa.T @ Yw)
        tot = (Yr ** 2).sum(0)
        s0 = self.t_h0.T @ Yr  # [D0, M]
        best0, arg0 = (s0 ** 2).max(0)
        sse0 = tot - best0
        # fitted H0 (weighted): affine projection + best atom
        fit0w = (Yw - Yr) + self.t_h0[:, arg0] * s0.gather(0, arg0[None])[0][None, :]
        fit0 = fit0w / self.t_sw[:, None]
        del s0
        sse1 = tot.clone()  # no valid two-peak design -> H1 degenerates to the affine fit
        ratio = torch.zeros_like(tot)
        M = Y.shape[1]
        cols = torch.arange(M, device=Y.device)
        for p0 in range(0, self.n_pairs, chunk):
            Q = self.t_Q1[p0:p0 + chunk]  # [P, n, 2]
            proj = torch.einsum("pnk,nm->pkm", Q, Yr)  # [P, 2, M]
            coef = torch.einsum("pjk,pkm->pjm", self.t_Rinv1[p0:p0 + chunk], proj)  # bump heights (FWL)
            red = (proj ** 2).sum(1)  # [P, M]
            red = torch.where((coef > 0).all(1), red, torch.zeros((), dtype=red.dtype, device=red.device))
            rmax, ridx = red.max(0)
            better = tot - rmax < sse1
            h = coef[ridx, :, cols]  # [M, 2]
            r = h.min(1).values / h.max(1).values.clamp_min(1e-300)
            sse1 = torch.where(better, tot - rmax, sse1)
            ratio = torch.where(better, r, ratio)
            del proj, coef, red
        return sse0.clamp_min(0), sse1.clamp_min(0), ratio, fit0


def test_maps(des: Designs, maps: np.ndarray, n_boot: int = 400, seed: int = 0, chunk_maps: int = 64) -> dict:
    """maps [M, n_bins] (full grid; occupied bins used) -> T, p-value and H1 peak ratio per map."""
    M = maps.shape[0]
    if not des.testable:
        return {"T": np.full(M, np.nan), "p": np.full(M, np.nan), "ratio": np.full(M, np.nan),
                "tested": np.zeros(M, bool)}
    g = torch.Generator(device=des.device).manual_seed(seed)
    Tall, pall, rall = np.zeros(M), np.zeros(M), np.zeros(M)
    for m0 in range(0, M, chunk_maps):
        Y = torch.as_tensor(maps[m0:m0 + chunk_maps][:, des.occ].T, device=des.device, dtype=des.dtype)  # [n, k]
        k = Y.shape[1]
        sse0, sse1, ratio, fit0 = des.fit(Y)
        T = (sse0 - sse1) / sse1.clamp_min(1e-300)
        sig = torch.sqrt(torch.minimum(sse0, sse1) / max(des.n - 7, 1))
        eps = torch.randn((des.n, k, n_boot), generator=g, device=des.device, dtype=des.dtype)
        Ys = fit0[:, :, None] + sig[None, :, None] * eps / des.t_sw[:, None, None]
        b0, b1, _, _ = des.fit(Ys.reshape(des.n, k * n_boot))
        Ts = ((b0 - b1) / b1.clamp_min(1e-300)).reshape(k, n_boot)
        p = (1 + (Ts >= T[:, None]).sum(1)) / (1 + n_boot)
        Tall[m0:m0 + k] = T.cpu().numpy()
        pall[m0:m0 + k] = p.cpu().numpy()
        rall[m0:m0 + k] = ratio.cpu().numpy()
    return {"T": Tall, "p": pall, "ratio": rall, "tested": np.ones(M, bool)}


def map_multimodal(res: dict, alpha_map: float | np.ndarray) -> np.ndarray:
    """Significant (p < α_map) and a real second peak (ratio >= RATIO_MIN); untested maps -> False."""
    return res["tested"] & (res["p"] < alpha_map) & (res["ratio"] >= RATIO_MIN)


def neuron_unimodal(res_by_comp: dict[int, dict], alpha_map: float) -> tuple[np.ndarray, np.ndarray]:
    """res_by_comp {component: test_maps result over U neurons}, restricted by the caller to validated supports ->
    (unimodal flag [U], number of tested maps [U]). A neuron is unimodal iff none of its maps is multimodal."""
    tested = np.stack([r["tested"] for r in res_by_comp.values()], 1)  # [U, C]
    multi = np.stack([map_multimodal(r, alpha_map) for r in res_by_comp.values()], 1).any(1)
    return ~multi, tested.sum(1)


def planted_maps(counts: np.ndarray, rng, n_each: int = 100, sample_sd: float = 1.0, min_count: int = 30):
    """Synthetic maps on a real support. Unimodal shapes: Gaussian bumps (s 0.06/0.1/0.15), anisotropic bumps,
    sigmoid ramps and ReLU ramps; two-bump: two Gaussian bumps (s 0.06/0.1), separation >= 0.35, height ratio
    0.5-1. Bump centres are occupied bin centres jittered uniformly within the bin (off the fitting lattice).
    All with a random affine baseline (slopes up to ±1) and bin-mean noise sample_sd / sqrt(n_b)."""
    C = bin_centers()
    occ = counts >= min_count
    pts = C[occ]
    se = sample_sd / np.sqrt(np.maximum(counts, 1))
    maps, kinds = [], []

    def base():
        return rng.uniform(-1, 1) * C[:, 0] + rng.uniform(-1, 1) * C[:, 1]

    def gauss(c, s):
        return np.exp(-((C - c) ** 2).sum(1) / (2 * s * s))

    def jit(c):
        return c + rng.uniform(-0.5 / R_GRID, 0.5 / R_GRID, size=2)

    one_kinds = ["bump", "aniso", "sigmoid", "relu"]
    for kind in one_kinds:
        for _ in range(n_each):
            if kind == "bump":
                m = gauss(jit(pts[rng.integers(len(pts))]), rng.choice([0.06, 0.1, 0.15]))
            elif kind == "aniso":
                c = jit(pts[rng.integers(len(pts))])
                th = rng.uniform(0, np.pi)
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                z = (C - c) @ R
                m = np.exp(-0.5 * ((z[:, 0] / 0.15) ** 2 + (z[:, 1] / 0.05) ** 2))
            else:
                th = rng.uniform(0, 2 * np.pi)
                u = np.array([np.cos(th), np.sin(th)])
                pr = C @ u
                tau = np.quantile(pts @ u, rng.uniform(0.2, 0.8))
                if kind == "sigmoid":
                    m = 1.0 / (1.0 + np.exp(-(pr - tau) / rng.choice([0.03, 0.1])))
                else:
                    m = np.maximum(pr - tau, 0.0)
                    m = m / max(m[occ].max(), 1e-9)
            maps.append(m + base() + se * rng.standard_normal(len(C)))
            kinds.append(kind)
    dd = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    far = np.argwhere(np.triu(dd >= 0.35, 1))
    for _ in range(len(one_kinds) * n_each // 2 if len(far) else 0):  # support too small for separated peaks
        s = rng.choice([0.06, 0.1])
        i, j = far[rng.integers(len(far))]
        a, b = jit(pts[i]), jit(pts[j])
        m = gauss(a, s) + rng.uniform(0.5, 1.0) * gauss(b, s)
        maps.append(m + base() + se * rng.standard_normal(len(C)))
        kinds.append("two_bump")
    return np.array(maps), np.array(kinds)
