"""Linear (ridge) readouts from sufficient statistics, simplex-aware decoding, MLP probes, Set C AUC.

Ridge is fit from per-fold sufficient statistics (X^T X, X^T Y, Y^T Y, sums, counts) accumulated shard by
shard, so no full design matrix needs to be held. Alpha is chosen by 5-fold CV over 1e-6 .. 1e3. The
intercept is unpenalized (data are centered with fold-complement means).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

ALPHAS = np.logspace(-6, 3, 10)


class SuffStats:
    """Per-fold sufficient statistics for multi-output ridge. Rows are assigned to folds by group id."""

    def __init__(self, d_in: int, d_out: int, n_folds: int = 5, device="cuda"):
        kw = dict(dtype=torch.float64, device=device)
        self.k = n_folds
        self.XX = torch.zeros(n_folds, d_in, d_in, **kw)
        self.XY = torch.zeros(n_folds, d_in, d_out, **kw)
        self.YY = torch.zeros(n_folds, d_out, **kw)  # diagonal only (per-output SSE)
        self.sx = torch.zeros(n_folds, d_in, **kw)
        self.sy = torch.zeros(n_folds, d_out, **kw)
        self.n = torch.zeros(n_folds, **kw)

    def add(self, X: torch.Tensor, Y: torch.Tensor, fold: torch.Tensor):
        X = X.to(self.XX.device, torch.float64)
        Y = Y.to(self.XX.device, torch.float64)
        fold = fold.to(self.XX.device)
        for f in range(self.k):
            m = fold == f
            if not bool(m.any()):
                continue
            x, y = X[m], Y[m]
            self.XX[f] += x.T @ x
            self.XY[f] += x.T @ y
            self.YY[f] += (y * y).sum(0)
            self.sx[f] += x.sum(0)
            self.sy[f] += y.sum(0)
            self.n[f] += m.sum()

    def _agg(self, idx):
        return (self.XX[idx].sum(0), self.XY[idx].sum(0), self.YY[idx].sum(0), self.sx[idx].sum(0),
                self.sy[idx].sum(0), self.n[idx].sum())

    @staticmethod
    def _solve(XX, XY, sx, sy, n, alpha):
        mx, my = sx / n, sy / n
        C = XX - n * torch.outer(mx, mx)
        Cxy = XY - n * torch.outer(mx, my)
        d = C.shape[0]
        scale = torch.diagonal(C).mean().clamp(min=1e-12)  # alpha relative to mean feature variance*n
        W = torch.linalg.solve(C + alpha * scale * torch.eye(d, dtype=C.dtype, device=C.device), Cxy)
        b = my - mx @ W
        return W, b

    @staticmethod
    def _sse(XX, XY, YY, sx, sy, n, W, b):
        # sum over rows of ||y - xW - b||^2, per output
        t1 = YY
        t2 = -2 * ((XY * W).sum(0) + b * sy)
        t3 = (W * (XX @ W)).sum(0) + 2 * b * (sx @ W) + n * b * b
        return t1 + t2 + t3

    def fit(self, alphas=ALPHAS) -> "Ridge":
        folds = list(range(self.k))
        cv = []
        for a in alphas:
            sse = 0.0
            for f in folds:
                tr = [g for g in folds if g != f]
                XX, XY, _, sx, sy, n = self._agg(tr)
                W, b = self._solve(XX, XY, sx, sy, n, a)
                XXf, XYf, YYf, sxf, syf, nf = self._agg([f])
                sse = sse + self._sse(XXf, XYf, YYf, sxf, syf, nf, W, b).sum()
            cv.append(float(sse))
        best = float(alphas[int(np.argmin(cv))])
        XX, XY, YY, sx, sy, n = self._agg(folds)
        W, b = self._solve(XX, XY, sx, sy, n, best)
        return Ridge(W.float(), b.float(), best, np.array(cv))


@dataclass
class Ridge:
    W: torch.Tensor  # [d_in, d_out]
    b: torch.Tensor  # [d_out]
    alpha: float
    cv_sse: np.ndarray

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X.to(self.W.device, self.W.dtype) @ self.W + self.b

    def to(self, device):
        return Ridge(self.W.to(device), self.b.to(device), self.alpha, self.cv_sse)

    def state(self) -> dict:
        return {"W": self.W.cpu().numpy(), "b": self.b.cpu().numpy(), "alpha": self.alpha}


def fit_ridge(X, Y, n_folds: int = 5, groups=None, alphas=ALPHAS, device="cuda", chunk: int = 1 << 18) -> Ridge:
    """Convenience: fit from in-memory arrays. ``groups`` (e.g. sequence ids) keep folds leakage-free."""
    X = torch.as_tensor(X)
    Y = torch.as_tensor(Y)
    if Y.dim() == 1:
        Y = Y[:, None]
    N = X.shape[0]
    if groups is None:
        groups = torch.arange(N)
    groups = torch.as_tensor(groups)
    fold = (groups * 2654435761) % n_folds  # deterministic hash-assignment of groups to folds
    st = SuffStats(X.shape[1], Y.shape[1], n_folds, device)
    for i in range(0, N, chunk):
        st.add(X[i:i + chunk], Y[i:i + chunk], fold[i:i + chunk])
    return st.fit(alphas)


def r2(pred: torch.Tensor, Y: torch.Tensor, multioutput: str = "variance_weighted") -> float:
    pred = torch.as_tensor(pred, dtype=torch.float64)
    Y = torch.as_tensor(Y, dtype=torch.float64, device=pred.device)
    if Y.dim() == 1:
        Y, pred = Y[:, None], pred.reshape(-1, 1)
    sse = ((Y - pred) ** 2).sum(0)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    if multioutput == "variance_weighted":
        return float(1 - sse.sum() / sst.sum().clamp(min=1e-30))
    keep = sst > 1e-12
    return float((1 - sse[keep] / sst[keep]).mean())


# ------------------------------------------------------------------------- simplex-aware decoding
def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of rows onto the probability simplex (Duchi et al.)."""
    v = np.asarray(v, dtype=np.float64)
    n = v.shape[-1]
    u = np.sort(v, axis=-1)[..., ::-1]
    css = np.cumsum(u, axis=-1) - 1
    ind = np.arange(1, n + 1)
    cond = u - css / ind > 0
    rho = n - 1 - np.argmax(cond[..., ::-1], axis=-1)
    theta = np.take_along_axis(css, rho[..., None], -1) / (rho[..., None] + 1)
    return np.maximum(v - theta, 0)


def decode_simplex(b_hat: np.ndarray, n_comp: int, w_min: float = 0.05):
    """From a decoded joint belief, derive w_c (block sums) and eta_c (block / w_c); NaN when w_c < w_min.

    Blocks are never normalized before fitting (that would erase w); decoding projects onto the simplex.
    """
    b = project_simplex(b_hat)
    blocks = b.reshape(*b.shape[:-1], n_comp, 3)
    w = blocks.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        eta = blocks / w[..., None]
    eta[w < w_min] = np.nan
    return b, w, eta


# ------------------------------------------------------------------------- nonlinear probe
def fit_mlp_probe(Xtr, Ytr, Xva, Yva, hidden: int = 256, lr: float = 1e-3, max_epochs: int = 200,
                  patience: int = 10, batch: int = 4096, seed: int = 0, device="cuda"):
    """2-layer MLP probe with early stopping on a validation split. Returns (predict_fn, best_val_mse)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xtr, Ytr = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Ytr, dtype=torch.float32)
    Xva, Yva = torch.as_tensor(Xva, dtype=torch.float32).to(device), torch.as_tensor(Yva, dtype=torch.float32).to(device)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, Ytr.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    mu_d, sd_d = mu.to(device), sd.to(device)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        perm = torch.randperm(Xtr.shape[0], generator=g)
        net.train()
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x = (Xtr[idx].to(device) - mu_d) / sd_d
            loss = ((net(x) - Ytr[idx].to(device)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net((Xva - mu_d) / sd_d) - Yva) ** 2).mean())
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    @torch.no_grad()
    def predict(X):
        X = torch.as_tensor(X, dtype=torch.float32).to(device)
        return net((X - mu_d) / sd_d)

    return predict, best


# ------------------------------------------------------------------------- multi-horizon AUC
def multi_horizon_auc(process, b_hat_base, b_hat_src, b_true_base, b_true_src, k: int = 2) -> dict:
    """Set C: push decoded beliefs (projected to the simplex) through the exact operators to k-step futures.

    A pair is correct when each history's prediction is closer in TV to its own true future than to its
    partner's. AUC over pairs uses the margin  (TV(own, partner) - TV(own, own))  summed over both sides,
    scored against the label-swapped ordering; we report the accuracy and the AUC of the margin vs 0.
    """
    from sklearn.metrics import roc_auc_score

    from phase0.processes.filter import futures

    pb = futures(process, project_simplex(b_hat_base), k)
    ps = futures(process, project_simplex(b_hat_src), k)
    tb = futures(process, b_true_base, k)
    ts = futures(process, b_true_src, k)
    tv = lambda a, c: 0.5 * np.abs(a - c).sum(-1)  # noqa: E731
    own_b, cross_b = tv(pb, tb), tv(pb, ts)
    own_s, cross_s = tv(ps, ts), tv(ps, tb)
    correct = (own_b < cross_b) & (own_s < cross_s)
    # AUC: positive scores = distance to the wrong future, negative = distance to the right one.
    scores = np.concatenate([cross_b, cross_s, own_b, own_s])
    labels = np.concatenate([np.ones(len(pb) * 2), np.zeros(len(pb) * 2)])
    return {"accuracy": float(correct.mean()), "auc": float(roc_auc_score(labels, scores)),
            "n_pairs": int(len(pb))}
