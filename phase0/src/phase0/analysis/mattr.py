"""Semantic Matryoshka attribution (MAttr) over MLP neurons + attention heads.

Run on the base input; unit u's mechanism becomes α_u F_u + (1 - α_u) h_u(s) with α = σ(S + c_k), Σα = k
(sigmoid top-k, c_k by bisection with its implicit gradient). Top-k units keep their base mechanism; the rest take
source values. Loss (decision column):
  λ_y KL(p_base || p̂) + Σ_ℓ λ_ℓ ||D_ℓ(r̂_ℓ) - D_ℓ(r_ℓ^(b))||² + λ_η Σ_c 1[w_c > w_min] ||η̂_c - η_c^(b)||_1
Faithfulness of a hard top-k mask on the transition variable z:  Faith(k) = 1 - E||z(k)-z_b|| / E||z(0)-z_b||.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import spearmanr

from phase0.analysis.units import all_units, decision_resid, final_site, source_activations, unit_sites
from phase0.model.hooks import capture_hook, hooked

CPR_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


@dataclass
class MAttrConfig:
    steps: int = 5000
    lr: float = 0.05
    eps: float = 1e-2
    k_dist: str = "uniform"  # or "loguniform"
    batch: int = 32
    lam_y: float = 1.0
    lam_dec: float = 1.0
    lam_eta: float = 1.0
    w_min: float = 0.05
    seed: int = 0


def sigmoid_topk(S: torch.Tensor, k: float, iters: int = 60) -> torch.Tensor:
    """σ(S + c_k) with Σ = k; c_k by bisection, gradient via the implicit function theorem."""
    with torch.no_grad():
        lo = -S.max() - 30.0
        hi = -S.min() + 30.0
        for _ in range(iters):  # branch-free: no host sync per iteration
            mid = 0.5 * (lo + hi)
            over = torch.sigmoid(S + mid).sum() > k
            hi = torch.where(over, mid, hi)
            lo = torch.where(over, lo, mid)
        c0 = 0.5 * (lo + hi)
        sp = torch.sigmoid(S + c0)
        sp = sp * (1 - sp)
    c = c0 - (sp * (S - S.detach())).sum() / sp.sum().clamp(min=1e-12)
    return torch.sigmoid(S + c)


class MAttrProblem:
    """Contrast pairs + decoders for one transition on one model checkpoint."""

    def __init__(self, model, zfn, decoders: dict, process, base, src, t, w_min: float = 0.05):
        self.model, self.zfn, self.decoders, self.process = model, zfn, decoders, process
        self.w_min = w_min
        self.base, self.src, self.t = base, src, t
        self.sites = unit_sites(model)
        self.units = all_units(model)
        self.U = len(self.units)
        self.offsets = {}
        off = 0
        for s, n in self.sites.items():
            self.offsets[s] = (off, off + n)
            off += n
        # Source activations are recomputed per minibatch (one extra no-grad forward) instead of being stored for
        # every pair, which keeps GPU and host memory flat for large unit bases.
        self.fin = final_site(model)
        self.dec_sites = list(decoders)
        N = base.shape[0]
        idx = torch.arange(N, device=base.device)
        with torch.no_grad():
            store: dict = {}
            with hooked(model, [(s, capture_hook(store)) for s in self.dec_sites]):
                logits = model(base)
            self.logp_base = logits[idx, t].log_softmax(-1)
            self.dec_base = {s: decoders[s](store[s][idx, t]) for s in self.dec_sites}
            b_fin = self.dec_base[self.fin] if self.fin in self.dec_base else decoders[self.fin](store[self.fin][idx, t])
            self.eta_base, self.wmask = self._eta(b_fin)
            rb, _ = decision_resid(model, base, t)
            rs, _ = decision_resid(model, src, t)
            self.zb, self.zs = zfn(rb), zfn(rs)

    def _eta(self, b):
        C = self.process.n_comp
        blk = b.view(b.shape[0], C, 3)
        w = blk.sum(-1)
        eta = blk / w.clamp(min=1e-6)[..., None]
        return eta, (w > self.w_min).float()

    def hooks(self, alpha: torch.Tensor, rows: torch.Tensor, reps: int = 1):
        hs = []
        acts = source_activations(self.model, self.src[rows])
        for s, (a, b) in self.offsets.items():
            src = acts[s]
            if reps > 1:
                src = src.repeat(reps, *([1] * (src.dim() - 1)))
            al = alpha[..., a:b]  # [U_s] or [reps*B, U_s]

            def fn(x, name, src=src, al=al):
                aa = al
                if aa.dim() == 1:
                    aa = aa[None, None, :]
                else:
                    aa = aa[:, None, :]
                if x.dim() == 4:
                    aa = aa[..., None]
                return aa * x + (1 - aa) * src.to(x.dtype)

            hs.append((s, fn))
        return hs

    def loss(self, alpha: torch.Tensor, rows: torch.Tensor, cfg: MAttrConfig) -> torch.Tensor:
        store: dict = {}
        cap = [(s, capture_hook(store)) for s in self.dec_sites]

        def keep(x, name):  # capture without detaching (gradient must flow)
            store[name] = x
            return None

        cap = [(s, keep) for s in self.dec_sites]
        with hooked(self.model, self.hooks(alpha, rows) + cap):
            logits = self.model(self.base[rows])
        idx = torch.arange(len(rows), device=rows.device)
        tt = self.t[rows]
        logp = logits[idx, tt].log_softmax(-1)
        lb = self.logp_base[rows]
        loss = cfg.lam_y * (lb.exp() * (lb - logp)).sum(-1).mean()
        for s in self.dec_sites:
            d = self.decoders[s](store[s][idx, tt])
            loss = loss + cfg.lam_dec * ((d - self.dec_base[s][rows]) ** 2).sum(-1).mean()
        eta_hat, _ = self._eta(self.decoders[self.fin](store[self.fin][idx, tt]))
        l1 = (eta_hat - self.eta_base[rows]).abs().sum(-1)
        loss = loss + cfg.lam_eta * (l1 * self.wmask[rows]).sum(-1).mean()
        return loss

    @torch.no_grad()
    def z_under_masks(self, masks: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """masks [M, U] (hard or soft) -> z [M, N, dz] for pairs ``rows``."""
        from phase0.analysis.units import row_budget

        N = len(rows)
        per = max(1, row_budget(self.model, self.base.shape[1]) // N)
        outs = []
        for m0 in range(0, masks.shape[0], per):
            mk = masks[m0:m0 + per]
            R = mk.shape[0]
            alpha = mk.repeat_interleave(N, 0)  # [R*N, U]
            r, _ = decision_resid(self.model, self.base[rows].repeat(R, 1), self.t[rows].repeat(R),
                                  self.hooks(alpha, rows, reps=R))
            outs.append(self.zfn(r).view(R, N, -1))
        return torch.cat(outs)


def k_grid(U: int) -> np.ndarray:
    g = set(np.unique(np.round(np.geomspace(1, U, 48)).astype(int)).tolist())
    g |= {int(math.floor(p * U)) for p in CPR_GRID}
    g |= {0, U}
    return np.array(sorted(g))


def evaluate_ranking(prob: MAttrProblem, scores: np.ndarray, rows: torch.Tensor, target: float = 0.9) -> dict:
    """Hard top-k faithfulness curve, k*, CPR, IIA-based compactness for a unit ordering."""
    U = prob.U
    order = np.argsort(-scores, kind="stable")
    ks = k_grid(U)
    masks = torch.zeros(len(ks), U, device=prob.base.device)
    for i, k in enumerate(ks):
        masks[i, torch.as_tensor(order[:k].copy(), device=prob.base.device)] = 1.0
    z = prob.z_under_masks(masks, rows)  # [K, N, dz]
    zb, zs = prob.zb[rows], prob.zs[rows]
    dist_b = (z - zb[None]).norm(dim=-1)  # [K, N]
    dist_s = (z - zs[None]).norm(dim=-1)
    d0 = dist_b[0].mean()
    faith = (1 - dist_b.mean(1) / d0.clamp(min=1e-12)).cpu().numpy()
    iia = (dist_b < dist_s).float().mean(1).cpu().numpy()
    fk = dict(zip(ks.tolist(), faith.tolist()))
    hit = [k for k, f in zip(ks, faith) if f >= target]
    k_star = int(hit[0]) if hit else int(U)
    # CPR: trapezoid over proportions with k_i = floor(p_i U)
    ps = np.array(CPR_GRID)
    fp = np.array([fk[int(math.floor(p * U))] for p in ps])
    cpr = float(np.sum(0.5 * (ps[1:] - ps[:-1]) * (fp[1:] + fp[:-1])))
    # Compactness: log-k trapezoid of IIA over k >= 1
    kk = ks[ks >= 1]
    ii = iia[ks >= 1]
    lk = np.log(kk)
    comp = float(np.sum((lk[1:] - lk[:-1]) * 0.5 * (ii[1:] + ii[:-1])) / (lk[-1] - lk[0]))
    return {"k_grid": ks.tolist(), "faith": faith.tolist(), "iia": iia.tolist(), "k_star": k_star, "cpr": cpr,
            "compactness": comp, "faith_at_kstar": float(fk[k_star]) if k_star in fk else float("nan")}


def null_curves(prob: MAttrProblem, k_star: int, rows: torch.Tensor, scores_norm: np.ndarray, n_draws: int = 20,
                seed: int = 0) -> dict:
    """Faithfulness at k* for random units, norm-matched random units, and random residual directions."""
    rng = np.random.default_rng(seed)
    U = prob.U
    dev = prob.base.device
    order_norm = np.argsort(scores_norm)
    ranks = np.empty(U, int)
    ranks[order_norm] = np.arange(U)
    zb = prob.zb[rows]
    d0 = None
    out = {"random_units": [], "norm_matched_units": [], "random_directions": []}
    m0 = torch.zeros(1, U, device=dev)
    z0 = prob.z_under_masks(m0, rows)[0]
    d0 = (z0 - zb).norm(dim=-1).mean()
    for _ in range(n_draws):
        m = torch.zeros(2, U, device=dev)
        m[0, torch.as_tensor(rng.choice(U, k_star, replace=False), device=dev)] = 1
        m[1, torch.as_tensor(_norm_matched(rng, ranks, k_star, U), device=dev)] = 1
        z = prob.z_under_masks(m, rows)
        f = (1 - (z - zb[None]).norm(dim=-1).mean(1) / d0).cpu().numpy()
        out["random_units"].append(float(f[0]))
        out["norm_matched_units"].append(float(f[1]))
    # random residual directions: restore base along k' random directions of the final residual
    with torch.no_grad():
        r0, _ = decision_resid(prob.model, prob.base[rows], prob.t[rows], prob.hooks(torch.zeros(U, device=dev), rows))
        rb, _ = decision_resid(prob.model, prob.base[rows], prob.t[rows])
        d = r0.shape[-1]
        kd = max(1, int(round(k_star / U * d)))
        for _ in range(n_draws):
            Q, _ = torch.linalg.qr(torch.randn(d, kd, device=dev, generator=torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30)))))
            r = r0 + (rb - r0) @ Q @ Q.T
            out["random_directions"].append(float(1 - (prob.zfn(r) - zb).norm(dim=-1).mean() / d0))
    return {k: {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95))} for k, v in out.items()} | {"k_dirs": kd}


def _norm_matched(rng, ranks, k, U, width: int = 50):
    """Draw k units uniformly within ±width rank of each top unit's activation-norm rank... approximated by
    sampling from the same norm-rank decile distribution as the reference set (the top-k by norm-rank order)."""
    # Bins of activation-norm rank; sample k units with the same bin histogram as a random top-k reference.
    bins = np.minimum(ranks * 10 // U, 9)
    ref = rng.choice(U, k, replace=False)
    out = []
    for b in bins[ref]:
        pool = np.nonzero(bins == b)[0]
        out.append(int(rng.choice(pool)))
    return np.unique(out)


def train_mattr(prob: MAttrProblem, fit_rows: torch.Tensor, cfg: MAttrConfig, init: np.ndarray | None = None,
                log_every: int = 0, log=print) -> np.ndarray:
    dev = prob.base.device
    S = torch.zeros(prob.U, device=dev) if init is None else torch.as_tensor(init, dtype=torch.float32, device=dev).clone()
    S.requires_grad_(True)
    opt = torch.optim.Adam([S], lr=cfg.lr, eps=cfg.eps)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    for p in prob.model.parameters():
        p.requires_grad_(False)
    for step in range(cfg.steps):
        if cfg.k_dist == "uniform":
            k = int(rng.integers(1, prob.U))
        else:
            k = int(round(math.exp(rng.uniform(0, math.log(prob.U - 1)))))
        rows = fit_rows[torch.randint(len(fit_rows), (min(cfg.batch, len(fit_rows)),), generator=g).to(dev)]
        alpha = sigmoid_topk(S, k)
        loss = prob.loss(alpha, rows, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and step % log_every == 0:
            log(f"mattr step {step} k={k} loss={float(loss):.4g}")
    return S.detach().cpu().numpy()


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-12)


def score_vs_exhaustive(scores: np.ndarray, effects: np.ndarray, k_star: int, floor: int = 10) -> dict:
    """Spearman between MAttr ranking and exhaustive single-unit effects, over the union of both top-k* sets
    (k* floored at ``floor``), plus over all units."""
    k = max(k_star, floor)
    a = set(np.argsort(-scores)[:k].tolist()) | set(np.argsort(-np.abs(effects))[:k].tolist())
    idx = np.array(sorted(a))
    rho_top = spearmanr(scores[idx], np.abs(effects[idx])).correlation
    rho_all = spearmanr(scores, np.abs(effects)).correlation
    return {"spearman_topk": float(rho_top), "spearman_all": float(rho_all), "n_compared": int(len(idx))}
