"""P3-G construction: max-min anchor search on the (x, α) grid, twin line search, frozen KL-rate matrix.

KL rate between components c, c': expected per-token log-likelihood ratio of sequences from c, scored by the
forward algorithm. The search uses the symmetric minimum min(KL(c||c'), KL(c'||c)); the frozen matrix is the
full asymmetric estimate from 256 sequences of 2,048 tokens with Monte Carlo standard errors.
"""
from __future__ import annotations

import itertools

import numpy as np

from phase0.processes.filter import kl_rate, loglik_components
from phase0.processes.mess3 import Process, mess3_ops, stationary


def kl_matrix(params, n_seq: int, length: int, seed: int):
    K = len(params)
    M = np.zeros((K, K))
    SE = np.zeros((K, K))
    for c in range(K):
        rate, se, _ = kl_rate(params, c, n_seq, length, np.random.default_rng([seed, c]))
        M[c], SE[c] = rate, se
    return M, SE


def search_anchor_sets(n_x: int = 9, n_a: int = 11, n_seq: int = 64, length: int = 512, seed: int = 0, top: int = 300,
                       log=print):
    """Coarse KL-rate matrix on the registered grid and the ``top`` 4-anchor sets by min pairwise rate."""
    xs = np.linspace(0.05, 0.45, n_x)
    als = np.linspace(0.4, 0.9, n_a)
    grid = [(float(x), float(a)) for x in xs for a in als]
    M, _ = kl_matrix(grid, n_seq, length, seed)
    D = np.minimum(M, M.T)
    np.fill_diagonal(D, np.inf)
    combos = np.array(list(itertools.combinations(range(len(grid)), 4)), dtype=np.int32)
    pairs = list(itertools.combinations(range(4), 2))
    mins = np.concatenate([np.min(np.stack([D[cb[:, a], cb[:, b]] for a, b in pairs], 1), 1)
                           for cb in np.array_split(combos, 8)])
    order = np.argsort(-mins)[:top]
    log(f"anchor search: best max-min {mins[order[0]]:.4f}; top-{top} floor {mins[order[-1]]:.4f}")
    return grid, [combos[i] for i in order], mins[order], {"grid_x": xs.tolist(), "grid_alpha": als.tolist(),
                                                           "search_mc": [n_seq, length]}


def _sym_kl(p, q, n_seq, length, seed):
    m, _ = kl_matrix([p, q], n_seq, length, seed)
    return float(m[0, 1]), float(m[1, 0])


def twin_candidates(anchor, lo: float = 0.02, hi: float = 0.03, n_seq: int = 64, length: int = 1024, seed: int = 1):
    """Line search from ``anchor`` along 8 directions in (x, α); in each, bisection on the offset so the mean directed
    KL rate hits (lo + hi) / 2. Returns every in-band candidate (both directed rates in [lo, hi])."""
    target = 0.5 * (lo + hi)
    x0, a0 = anchor
    out = []
    for k in range(8):
        th = k * np.pi / 4
        ux, ua = np.cos(th), np.sin(th)

        def cand(d, ux=ux, ua=ua):
            return (x0 + ux * d, a0 + ua * d)

        def valid(d):
            x, a = cand(d)
            return 0.01 < x < 0.49 and 0.05 < a < 0.98 and abs(x - 1 / 3) > 0.02

        d_lo, d_hi = 0.0, 0.02
        while valid(d_hi) and d_hi <= 0.5 and np.mean(_sym_kl(anchor, cand(d_hi), n_seq, length // 2, seed)) < target:
            d_lo, d_hi = d_hi, d_hi * 1.6
        if not valid(d_hi) or d_hi > 0.5:
            continue
        for _ in range(14):
            mid = 0.5 * (d_lo + d_hi)
            if np.mean(_sym_kl(anchor, cand(mid), n_seq, length, seed)) < target:
                d_lo = mid
            else:
                d_hi = mid
        d = 0.5 * (d_lo + d_hi)
        t = cand(d)
        k1, k2 = _sym_kl(anchor, t, 2 * n_seq, 2 * length, seed + 7)
        if lo <= k1 <= hi and lo <= k2 <= hi:
            out.append(((round(float(t[0]), 6), round(float(t[1]), 6)),
                        {"direction_deg": k * 45, "offset": float(d), "kl": [k1, k2]}))
    return out


def twin_evidence(params, twins, length: int = 255, n_seq: int = 256, seed: int = 3):
    """Median accumulated log-likelihood ratio between each twin pair after ``length`` tokens (both directions)."""
    ops = np.stack([mess3_ops(*p) for p in params])
    pis = np.stack([stationary(o) for o in ops])
    out = []
    for a, b in twins:
        for src, other in ((a, b), (b, a)):
            pr = Process("src", [params[src]], [1.0], length + 1)
            toks, _ = pr.sample(n_seq, length, np.random.default_rng([seed, src]))
            ll = loglik_components(ops[[src, other]], pis[[src, other]], toks)
            out.append({"src": src, "other": other, "median_llr": float(np.median(ll[:, 0] - ll[:, 1])),
                        "mean_llr": float(np.mean(ll[:, 0] - ll[:, 1]))})
    return out


def build_p3g(log=print, seed: int = 0, floor: float = 0.1) -> dict:
    """Joint objective: four grid anchors plus one in-band twin each, maximizing the minimum KL rate over all
    non-twin pairs (the spec's floor applies between non-twins). Candidate anchor sets are the top max-min sets."""
    grid, sets, set_mins, meta = search_anchor_sets(seed=seed, log=log)
    pts = sorted({int(i) for s in sets for i in s})
    cands = {}
    for i in pts:
        cands[i] = twin_candidates(grid[i], seed=seed + 11 + i)
        log(f"anchor {grid[i]}: {len(cands[i])} twin candidates")
    # KL among all anchors and candidate twins
    nodes = [grid[i] for i in pts] + [c for i in pts for c, _ in cands[i]]
    node_id = {p: j for j, p in enumerate(nodes)}
    M, _ = kl_matrix(nodes, 64, 1024, seed + 5)
    D = np.minimum(M, M.T)
    best = (-1.0, None)
    for s, smin in zip(sets, set_mins):
        if any(not cands[int(i)] for i in s):
            continue
        for choice in itertools.product(*[range(len(cands[int(i)])) for i in s]):
            comps = []
            for i, ch in zip(s, choice):
                comps += [grid[int(i)], cands[int(i)][ch][0]]
            ids = [node_id[c] for c in comps]
            nt = min(D[ids[a], ids[b]] for a in range(8) for b in range(a + 1, 8) if a // 2 != b // 2)
            if nt > best[0]:
                best = (nt, (s, choice, float(smin)))
    if best[1] is None:
        raise RuntimeError("no anchor set admits in-band twins")
    s, choice, smin = best[1]
    comps, twin_meta = [], []
    for i, ch in zip(s, choice):
        comps += [tuple(grid[int(i)]), tuple(cands[int(i)][ch][0])]
        twin_meta.append(cands[int(i)][ch][1])
    twins = [(2 * i, 2 * i + 1) for i in range(4)]
    log(f"chosen components {comps}; coarse non-twin min {best[0]:.4f}")
    M, SE = kl_matrix(comps, 256, 2048, seed + 101)
    nt_min = min(min(M[i, j], M[j, i]) for i in range(8) for j in range(i + 1, 8) if i // 2 != j // 2)
    tw = [[M[a, b], M[b, a]] for a, b in twins]
    if nt_min < floor:
        from phase0.prereg import deviation

        deviation("process", "P3-G non-twin KL floor", "On the registered grid x in [0.05,0.45], alpha in [0.4,0.9] "
                  f"the best 4-anchor max-min KL rate is {set_mins[0]:.4f} nats/token (min of both directed rates), "
                  "so the 0.1 floor between non-twins is infeasible. Anchors + twins are chosen jointly to maximize "
                  f"the non-twin minimum; frozen value {nt_min:.4f}. Wherever the spec refers to 'non-twin pairs with "
                  "KL rate >= 0.1' the frozen non-twin minimum is used instead.", original=floor,
                  revised=round(float(nt_min), 4))
    ev = twin_evidence(comps, twins)
    return {"components": [list(c) for c in comps], "twins": [list(t) for t in twins], "kl_rate": M.tolist(),
            "kl_rate_se": SE.tolist(), "non_twin_min_kl": float(nt_min), "twin_kl": tw, "twin_search": twin_meta,
            "anchor_search": {**meta, "best_anchor_maxmin": float(set_mins[0]), "chosen_anchor_set_min": smin,
                              "floor_registered": floor, "floor_met": bool(nt_min >= floor)},
            "twin_evidence_255": ev, "median_twin_evidence_min": float(min(e["median_llr"] for e in ev))}
