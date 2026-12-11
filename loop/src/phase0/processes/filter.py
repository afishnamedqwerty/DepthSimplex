"""Exact float64 forward filter, Bayes loss and k-step futures, vectorized over sequences.

Position convention (model coordinates): position p holds token p (p = 0 is BOS). The belief the model
should carry at position p is b_p, the posterior after raw tokens x_1..x_p; it is used to predict x_{p+1}.
Per-column messages at position p >= 1 are the local likelihoods of token x_p.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .mess3 import Process, mess3_ops, stationary


def run_filter(process: Process, raw: np.ndarray) -> dict[str, np.ndarray]:
    """Run the exact filter on raw tokens [N, L]. All outputs are aligned to positions 0..L.

    Returns
    -------
    b      [N, L+1, S]   joint belief
    w      [N, L+1, C]   component weights
    logw   [N, L+1, C]   log component weights (exact in log domain)
    eta    [N, L+1, C, 3] component-conditional states (defined for every component)
    loss   [N, L]        Bayes loss -log P(x_t | x_<t) for t = 1..L
    ell    [N, L+1, C]   local likelihood l_c(x_p) (position 0: NaN)
    prop   [N, L+1, C, 3] proposal eta_{c,p-1} T_c^{(x_p)} (unnormalized; position 0: NaN)
    """
    raw = np.asarray(raw)
    N, L = raw.shape
    C = process.n_comp
    ops = process.comp_ops  # (C, 3, 3, 3)
    eta = np.empty((N, L + 1, C, 3))
    logw = np.empty((N, L + 1, C))
    ell = np.full((N, L + 1, C), np.nan)
    prop = np.full((N, L + 1, C, 3), np.nan)
    loss = np.empty((N, L))
    eta[:, 0] = process.comp_pi[None]
    logw[:, 0] = np.log(process.prior)[None]
    cidx = np.arange(C)
    for t in range(L):
        x = raw[:, t].astype(np.int64)
        Tx = ops[cidx[None, :], x[:, None]]  # (N, C, 3, 3)
        p = np.einsum("nci,ncij->ncj", eta[:, t], Tx)  # proposal
        lc = p.sum(-1)  # (N, C)
        prop[:, t + 1] = p
        ell[:, t + 1] = lc
        eta[:, t + 1] = p / lc[..., None]
        lw = logw[:, t] + np.log(lc)
        z = logsumexp(lw, axis=1)
        loss[:, t] = -z
        logw[:, t + 1] = lw - z[:, None]
    w = np.exp(logw)
    b = (w[..., None] * eta).reshape(N, L + 1, 3 * C)
    return {"b": b, "w": w, "logw": logw, "eta": eta, "loss": loss, "ell": ell, "prop": prop}


def filter_joint_naive(process: Process, raw: np.ndarray) -> np.ndarray:
    """Textbook joint-belief recursion b_t = b_{t-1}T/Z, used only to cross-check run_filter."""
    N, L = raw.shape
    b = np.empty((N, L + 1, process.n_states))
    b[:, 0] = process.b0
    for t in range(L):
        v = np.einsum("ni,nij->nj", b[:, t], process.T[raw[:, t]])
        b[:, t + 1] = v / v.sum(1, keepdims=True)
    return b


def closed_form_belief(process: Process, seq: np.ndarray) -> np.ndarray:
    """b_0 T^(x1) ... T^(xt) / Z for one sequence (no renormalization until the end)."""
    v = process.b0.copy()
    for x in seq:
        v = v @ process.T[int(x)]
    return v / v.sum()


@lru_cache(maxsize=32)
def _future_ops(process_hash: str, k: int, T_bytes: bytes, S: int) -> np.ndarray:
    T = np.frombuffer(T_bytes).reshape(3, S, S)
    ones = np.ones(S)
    cols = []
    for s in itertools.product(range(3), repeat=k):
        v = ones
        for x in reversed(s):
            v = T[x] @ v
        cols.append(v)
    return np.stack(cols, 1)  # (S, 3^k), lexicographic order over (x_{t+1}, ..., x_{t+k})


def future_matrix(process: Process, k: int) -> np.ndarray:
    return _future_ops(process.hash, k, process.T.tobytes(), process.n_states)


def futures(process: Process, b: np.ndarray, k: int) -> np.ndarray:
    """k-step future distribution P(x_{t+1:t+k} | b) for beliefs b[..., S] -> [..., 3^k]."""
    return b @ future_matrix(process, k)


def exact_conditional_entropy(process: Process, t_max: int) -> np.ndarray:
    """H(X_t | X_<t) for t = 1..t_max by exhaustive enumeration (exact up to float64)."""
    H_joint = [0.0]
    for t in range(1, t_max + 1):
        seqs = np.array(list(itertools.product(range(3), repeat=t)), dtype=np.int64)
        out = run_filter(process, seqs)
        logp = -out["loss"].sum(1)
        H_joint.append(float(-(np.exp(logp) * logp).sum()))
    return np.diff(np.array(H_joint))


def unigram_loss(process: Process) -> float:
    """Loss of the best context-free (unigram) predictor: entropy of the marginal token distribution."""
    p = futures(process, process.b0[None], 1)[0]
    return float(-(p * np.log(p)).sum())


def kl_rate(params: list[tuple[float, float]], src: int, n_seq: int, length: int,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monte Carlo KL rate from component ``params[src]`` to every component in ``params``.

    Sequences of ``length`` tokens are drawn from the source; the forward algorithm scores them under
    every component. Returns (rate[K], stderr[K], per-sequence total log-likelihood ratio [n_seq, K]).
    """
    ops = np.stack([mess3_ops(*p) for p in params])
    pis = np.stack([stationary(o) for o in ops])
    src_proc = Process("src", [params[src]], [1.0], length + 1)
    toks, _ = src_proc.sample(n_seq, length, rng)
    ll = loglik_components(ops, pis, toks)  # (n_seq, K)
    llr = ll[:, src:src + 1] - ll
    per_seq = llr / length
    return per_seq.mean(0), per_seq.std(0, ddof=1) / np.sqrt(n_seq), llr


def loglik_components(ops: np.ndarray, pis: np.ndarray, toks: np.ndarray) -> np.ndarray:
    """log P_c(x_1..x_L) for every component c (forward algorithm). ops (K,3,3,3) -> [N, K]."""
    N, L = toks.shape
    K = ops.shape[0]
    eta = np.broadcast_to(pis[None], (N, K, 3)).copy()
    ll = np.zeros((N, K))
    kidx = np.arange(K)
    for t in range(L):
        Tx = ops[kidx[None, :], toks[:, t].astype(np.int64)[:, None]]
        p = np.einsum("nki,nkij->nkj", eta, Tx)
        z = p.sum(-1)
        ll += np.log(z)
        eta = p / z[..., None]
    return ll
