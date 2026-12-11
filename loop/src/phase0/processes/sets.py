"""History sets A, B, C, W-probe (process-level) and the Set D constructor (model-level).

Every pair is stored as two full-context model token arrays plus the decision position ``t`` (the history is
tokens[0..t]; later positions are padding the causal model never sees from column t). Ground truth at t is
recomputed from scratch by ``verify_pairs``. Pairs share t, so column s in base and source line up for
K/V path patching. Sets are split 50/50 into fit/eval halves at the pair level.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial import cKDTree

from phase0.processes.datasets import process_dir
from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process, counter_rng, to_model_tokens

W_MIN = 0.05
SETS_SEED = 4242


# ------------------------------------------------------------------------------------------ truth at t
def truth_at(process: Process, model_tokens: np.ndarray, t: np.ndarray) -> dict:
    """Exact quantities after history tokens[0..t] (model coordinates)."""
    raw = model_tokens[:, 1:].astype(np.int64) - 1
    raw = np.where(raw < 0, 0, raw)
    out = {k: [] for k in ("b", "w", "logw", "eta", "next", "fut2", "fut3")}
    for i in range(0, len(t), 1024):
        tt = t[i:i + 1024]
        f = run_filter(process, raw[i:i + 1024, :int(tt.max())])
        idx = np.arange(len(tt))
        b = f["b"][idx, tt]
        out["b"].append(b)
        out["w"].append(f["w"][idx, tt])
        out["logw"].append(f["logw"][idx, tt])
        out["eta"].append(f["eta"][idx, tt])
        out["next"].append(futures(process, b, 1))
        out["fut2"].append(futures(process, b, 2))
        out["fut3"].append(futures(process, b, 3))
    return {k: np.concatenate(v) for k, v in out.items()}


def _eta_div(ea, eb, wa, wb, w_min=W_MIN):
    """Sum over blocks active (w_c > w_min in either history) of ||Δη_c||_1."""
    act = (wa > w_min) | (wb > w_min)
    return (np.abs(ea - eb).sum(-1) * act).sum(-1)


def _eta_max_active(ea, eb, wa, wb, w_min=W_MIN):
    act = (wa > w_min) | (wb > w_min)
    return np.where(act, np.abs(ea - eb).sum(-1), 0).max(-1)


def tv(a, b):
    return 0.5 * np.abs(a - b).sum(-1)


# ------------------------------------------------------------------------------------------ pools
def history_pool(process: Process, n: int, lengths: list[int], seed: int = SETS_SEED) -> dict:
    """``n`` independent histories, each a fresh sequence cut at a length drawn from ``lengths``."""
    rng = counter_rng(seed, 0, 7)
    L = process.context - 1
    raw, comp = process.sample(n, L, rng)
    t = rng.choice(np.asarray(lengths), size=n)
    tokens = to_model_tokens(raw)
    tr = truth_at(process, tokens, t)
    return {"tokens": tokens, "t": t, "component": comp, **tr}


def _bucket_keys(v: np.ndarray, width: float) -> np.ndarray:
    return np.floor(v[:, :-1] / width).astype(np.int64) if v.shape[1] > 1 else np.zeros((len(v), 1), np.int64)


def pool_pairs(pool: dict, kind: str, count: int, *, w_tol: float, eta_gap: float = 0.35,
               next_tv: float = 0.004, fut_tv: float = 0.05, bucket_width: float = 0.05, seed: int = 0,
               max_neighbors: int = 64):
    """Set A (match w, diverge η) or Set C (match next-token, diverge 2-step future) from a pool.

    Histories are bucketed (same length t; w-grid or next-token grid), searched within buckets with a KD-tree,
    and drawn round-robin across buckets so that pairs cover the matched variable's range. Each history is used
    at most once.
    """
    rng = np.random.default_rng(seed)
    key_var = pool["w"] if kind == "A" else pool["next"]
    radius = w_tol if kind == "A" else 2 * next_tv  # L1 radius (TV = L1 / 2)
    keys = _bucket_keys(key_var, bucket_width)
    groups: dict = {}
    for i in range(len(key_var)):
        groups.setdefault((int(pool["t"][i]),) + tuple(keys[i]), []).append(i)
    used = np.zeros(len(key_var), dtype=bool)
    bucket_list = [np.array(v) for v in groups.values() if len(v) > 1]
    states = []
    for idx in bucket_list:
        tree = cKDTree(key_var[idx])
        order = rng.permutation(len(idx))
        states.append([idx, tree, order, 0])
    pairs = []
    active = list(range(len(states)))
    while len(pairs) < count and active:
        rng.shuffle(active)
        nxt = []
        for s in active:
            idx, tree, order, ptr = states[s]
            found = False
            while ptr < len(order) and not found:
                i = idx[order[ptr]]
                ptr += 1
                if used[i]:
                    continue
                nb = tree.query_ball_point(key_var[i], r=radius, p=1, return_sorted=False)
                nb = [idx[j] for j in nb if not used[idx[j]] and idx[j] != i]
                if not nb:
                    continue
                nb = np.array(nb)
                if len(nb) > max_neighbors:
                    nb = rng.choice(nb, max_neighbors, replace=False)
                if kind == "A":
                    ok = _eta_div(pool["eta"][i], pool["eta"][nb], pool["w"][i], pool["w"][nb]) >= eta_gap
                    ok &= np.abs(pool["w"][i] - pool["w"][nb]).sum(-1) <= w_tol
                else:
                    ok = (tv(pool["next"][i], pool["next"][nb]) <= next_tv) & (tv(pool["fut2"][i], pool["fut2"][nb]) >= fut_tv)
                if ok.any():
                    j = int(rng.choice(nb[ok]))
                    used[i] = used[j] = True
                    pairs.append((i, j))
                    found = True
            states[s][3] = ptr
            if ptr < len(order):
                nxt.append(s)
            if len(pairs) >= count:
                break
        active = nxt
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return pairs


# ------------------------------------------------------------------------------------------ Set B
def _component_ll_step(process, eta, x):
    """Per-component local likelihood and updated η for one token. eta [N, C, 3], x [N]."""
    C = process.n_comp
    Tx = process.comp_ops[np.arange(C)[None, :], x[:, None]]
    p = np.einsum("nci,ncij->ncj", eta, Tx)
    lc = p.sum(-1)
    return lc, p / lc[..., None]


def homing_pairs(process: Process, count: int, *, eta_tol: float = 0.01, evidence_tol: float = 0.2,
                 w_gap: float = 0.35, prefix_range=(16, 64), suffix_range=(6, 40), kappa: float = 4.0,
                 seed: int = SETS_SEED + 1, batch: int = 256, max_batches: int = 4000, log=print):
    """Set B by homing suffix.

    1. Two prefixes of equal length m drive w apart: prefix 1 is sampled from component c1 and prefix 2 from a
       different component c2, so their tokens carry large |log l_c1 / l_c2|.
    2. A shared suffix u is drawn from an evidence-neutral mixture: at each step the next token is sampled from
       the mixture predictive tilted by exp(-kappa * (|LLR_1| + |LLR_2|)), where LLR_h is the suffix's own running
       log-likelihood spread (max - min over blocks active in either history) on history h. The suffix
       synchronizes η.
    3. Accept iff the suffix's own LLR spread is within ±evidence_tol on both histories, η matches within eta_tol
       for every active block, and ||Δw||_1 >= w_gap after the suffix.
    """
    rng = counter_rng(seed, 0, 11)
    C = process.n_comp
    L = process.context - 1
    acc_tokens_a, acc_tokens_b, acc_t, acc_k = [], [], [], []
    tried = 0
    suffix_lengths_tried = []
    for _ in range(max_batches):
        n = batch
        m = int(rng.integers(prefix_range[0], prefix_range[1] + 1))
        k = int(rng.integers(suffix_range[0], suffix_range[1] + 1))
        if m + k > L:
            k = L - m
        c1 = rng.integers(0, C, n)
        c2 = (c1 + rng.integers(1, C, n)) % C
        pa, _ = process.sample(n, m, rng, components=c1)
        pb, _ = process.sample(n, m, rng, components=c2)
        fa, fb = run_filter(process, pa), run_filter(process, pb)
        logw_a, logw_b = fa["logw"][:, -1].copy(), fb["logw"][:, -1].copy()
        eta_a, eta_b = fa["eta"][:, -1].copy(), fb["eta"][:, -1].copy()
        wa0, wb0 = np.exp(logw_a), np.exp(logw_b)
        act = (wa0 > W_MIN) | (wb0 > W_MIN)
        ev_a = np.zeros((n, C))
        ev_b = np.zeros((n, C))
        suffix = np.empty((n, k), dtype=np.uint8)
        # Mixture predictive for the suffix: equal weight over blocks active in either history, at each history's η.
        mix_w = act / act.sum(1, keepdims=True)
        spread = lambda e: np.where(act, e, -np.inf).max(1) - np.where(act, e, np.inf).min(1)  # noqa: E731
        for j in range(k):
            la_all = np.stack([_component_ll_step(process, eta_a, np.full(n, x))[0] for x in range(3)], 1)  # [n,3,C]
            lb_all = np.stack([_component_ll_step(process, eta_b, np.full(n, x))[0] for x in range(3)], 1)
            pred = 0.5 * ((la_all * mix_w[:, None]).sum(-1) + (lb_all * mix_w[:, None]).sum(-1))  # [n,3]
            pen = np.stack([spread(ev_a + np.log(la_all[:, x])) + spread(ev_b + np.log(lb_all[:, x]))
                            for x in range(3)], 1)
            logits = np.log(pred) - kappa * pen
            pr = np.exp(logits - logits.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            x = (rng.random(n)[:, None] > np.cumsum(pr, 1)).sum(1).clip(0, 2)
            suffix[:, j] = x
            la, eta_a = _component_ll_step(process, eta_a, x)
            lb, eta_b = _component_ll_step(process, eta_b, x)
            ev_a += np.log(la)
            ev_b += np.log(lb)
        logw_a = logw_a + ev_a
        logw_a -= np.logaddexp.reduce(logw_a, 1, keepdims=True)
        logw_b = logw_b + ev_b
        logw_b -= np.logaddexp.reduce(logw_b, 1, keepdims=True)
        wa, wb = np.exp(logw_a), np.exp(logw_b)
        ok = (spread(ev_a) <= evidence_tol) & (spread(ev_b) <= evidence_tol)
        ok &= _eta_max_active(eta_a, eta_b, wa, wb) <= eta_tol
        ok &= np.abs(wa - wb).sum(1) >= w_gap
        tried += n
        suffix_lengths_tried.append(k)
        sel = np.nonzero(ok)[0]
        if len(sel):
            pad = process.sample(len(sel), L - m - k, rng)[0] if L - m - k > 0 else np.zeros((len(sel), 0), np.uint8)
            acc_tokens_a.append(np.concatenate([pa[sel], suffix[sel], pad], 1))
            acc_tokens_b.append(np.concatenate([pb[sel], suffix[sel], pad], 1))
            acc_t.append(np.full(len(sel), m + k))
            acc_k.append(np.full(len(sel), k))
        if sum(len(a) for a in acc_t) >= count:
            break
    if not acc_t:
        return None, {"accepted": 0, "tried": tried, "acceptance_rate": 0.0}
    A = np.concatenate(acc_tokens_a)[:count]
    B = np.concatenate(acc_tokens_b)[:count]
    t = np.concatenate(acc_t)[:count]
    ks = np.concatenate(acc_k)[:count]
    n_acc = sum(len(a) for a in acc_t)
    stats = {"accepted": int(n_acc), "tried": int(tried), "acceptance_rate": n_acc / tried,
             "suffix_length_hist": {int(v): int(c) for v, c in zip(*np.unique(ks, return_counts=True))},
             "eta_tol": eta_tol, "evidence_tol": evidence_tol}
    log(f"Set B: accepted {n_acc}/{tried} ({stats['acceptance_rate']:.4f}) eta_tol={eta_tol} ev_tol={evidence_tol}")
    return (to_model_tokens(A), to_model_tokens(B), t), stats


# ------------------------------------------------------------------------------------------ W-probe
def w_probe(process: Process, per_lag: int = 500, max_lag: int = 32, seed: int = SETS_SEED + 2, thresh: float = 0.01):
    """Flip one token at lag k = 1..max_lag and recompute η; W_c = smallest k with mean ||Δη_c,t||_1 < thresh."""
    rng = counter_rng(seed, 0, 13)
    L = process.context - 1
    rows = []
    base_all, flip_all, lag_all = [], [], []
    for k in range(1, max_lag + 1):
        raw, _ = process.sample(per_lag, L, rng)
        t = L
        flipped = raw.copy()
        flipped[:, t - k] = (raw[:, t - k] + rng.integers(1, 3, per_lag)) % 3
        f0, f1 = run_filter(process, raw), run_filter(process, flipped)
        d_eta = np.abs(f0["eta"][:, t] - f1["eta"][:, t]).sum(-1)  # [n, C]
        d_w = np.abs(f0["w"][:, t] - f1["w"][:, t]).sum(-1)
        rows.append({"lag": k, **{f"d_eta_c{c}": float(d_eta[:, c].mean()) for c in range(process.n_comp)},
                     "d_w": float(d_w.mean())})
        base_all.append(raw)
        flip_all.append(flipped)
        lag_all.append(np.full(per_lag, k))
    W_c = []
    for c in range(process.n_comp):
        ks = [r["lag"] for r in rows if r[f"d_eta_c{c}"] < thresh]
        W_c.append(int(min(ks)) if ks else None)
    W = max(W_c) if all(v is not None for v in W_c) else None
    return {"rows": rows, "W_c": W_c, "W": W}, (to_model_tokens(np.concatenate(base_all)),
                                                to_model_tokens(np.concatenate(flip_all)), np.concatenate(lag_all))


# ------------------------------------------------------------------------------------------ verification
def verify_pairs(process, base_tokens, src_tokens, t, kind, tol: dict) -> dict:
    """Recompute ground truth from scratch and check the set's tolerances. Returns pass fractions."""
    tb, ts = truth_at(process, base_tokens, t), truth_at(process, src_tokens, t)
    dw = np.abs(tb["w"] - ts["w"]).sum(-1)
    out = {"n": int(len(t)), "dw_l1_max": float(dw.max()), "dw_l1_min": float(dw.min())}
    if kind == "A":
        div = _eta_div(tb["eta"], ts["eta"], tb["w"], ts["w"])
        ok = (dw <= tol["w_tol"] + 1e-12) & (div >= tol["eta_gap"])
        out.update(eta_div_min=float(div.min()))
    elif kind == "B":
        em = _eta_max_active(tb["eta"], ts["eta"], tb["w"], ts["w"])
        ok = (em <= tol["eta_tol"] + 1e-12) & (dw >= tol["w_gap"])
        out.update(eta_max=float(em.max()))
    elif kind == "C":
        n1, n2, n3 = tv(tb["next"], ts["next"]), tv(tb["fut2"], ts["fut2"]), tv(tb["fut3"], ts["fut3"])
        ok = (n1 <= tol["next_tv"] + 1e-12) & (n2 >= tol["fut_tv"])
        out.update(next_tv_max=float(n1.max()), fut2_tv_min=float(n2.min()), fut3_tv_mean=float(n3.mean()),
                   fut3_tv_min=float(n3.min()))
    else:
        raise ValueError(kind)
    out["pass_fraction"] = float(ok.mean())
    return out


def save_pairs(process: Process, name: str, base_tokens, src_tokens, t, meta: dict, seed: int = 0):
    """Write data/<process>/sets/<name>.npz with truth for both sides and a 50/50 fit/eval split."""
    d = process_dir(process) / "sets"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng([seed, len(name)])
    split = np.zeros(len(t), dtype=np.int8)
    split[rng.permutation(len(t))[len(t) // 2:]] = 1  # 0 = fit, 1 = eval
    tb, ts = truth_at(process, base_tokens, t), truth_at(process, src_tokens, t)
    np.savez(d / f"{name}.npz", base=base_tokens, src=src_tokens, t=t, split=split,
             **{f"base_{k}": v for k, v in tb.items()}, **{f"src_{k}": v for k, v in ts.items()})
    (d / f"{name}.json").write_text(json.dumps(meta, indent=1, default=float))


def load_pairs(process: Process, name: str) -> dict:
    return dict(np.load(process_dir(process) / "sets" / f"{name}.npz"))


def load_meta(process: Process, name: str) -> dict:
    return json.loads((process_dir(process) / "sets" / f"{name}.json").read_text())


# ------------------------------------------------------------------------------------------ Set D
def define_set_d(b_true: np.ndarray, b_hat_fold1: np.ndarray, eps_cal: float, model_kl: np.ndarray,
                 count: int = 1000, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Set D: contexts where the fold-1 decoded belief departs from Bayes (> 3 eps_cal, L1) AND the model's
    next-token KL to Bayes exceeds its 95th percentile. Inputs are held-out contexts only; Set D is never fit on.
    Returns indices into the candidate arrays (at most ``count``) and the definition record.
    """
    err = np.abs(b_hat_fold1 - b_true).sum(-1)
    kl95 = float(np.percentile(model_kl, 95))
    cand = np.nonzero((err > 3 * eps_cal) & (model_kl > kl95))[0]
    rng = np.random.default_rng(seed)
    if len(cand) > count:
        cand = np.sort(rng.choice(cand, count, replace=False))
    return cand, {"eps_cal": float(eps_cal), "kl_95th": kl95, "n_candidates": int(len(cand)),
                  "definition_fold": 1, "scoring_fold": 2}
