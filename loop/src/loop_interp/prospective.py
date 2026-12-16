"""Prospective 6-Criterion Causal Event Reconstruction & Strict Intersection Scoring.

Implements the formal prospective causal verification protocol for looped MoE transformers:
before observing any physical intervention on a held-out event `(base, donor)`, a strictly passive
model predicts six coupled quantities:
  C1. Event position, loop pass & dominant physical reader/route
  C2. Semantic source & operation (`src_class -> dst_class` + flip vs. preserving)
  C3. Signed immediate effect (`delta_p_imm`, `imm_tv`)
  C4. Continuous cross-loop transmission route profile (`P1, P2, P3, KV_all, Buffer`)
  C5. Delayed effect under a previously unseen multi-token continuation (zero suffix edits)
  C6. Calibrated uncertainty (`sigma_imm`) & expected single-route omission error (`eps_omit` TV)

Then scores every criterion individually AND the strict simultaneous 6-of-6 intersection on the
common held-out cohort against independent installation, restoration, competing-route, matched
preserving-control, and unseen-continuation replays.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTE_NAMES: tuple[str, ...] = ("P1_only", "P2_only", "P3_only", "KV_all", "Buffer_only")
ATOMIC_ROUTES: tuple[str, ...] = ("P1_only", "P2_only", "P3_only", "Buffer_only")


@dataclass
class ProspectiveThresholds:
    """Falsification thresholds for scoring each of the six prospective criteria."""

    c1_max_rho_gap: float = 0.08
    c1_min_spatial_ratio: float = 5.0
    c3_max_imm_dp_err: float = 0.20
    c4_min_route_cosine: float = 0.85
    c4_max_route_mae: float = 0.20
    c5_max_delayed_dp_err: float = 0.20
    c6_max_omission_tv_err: float = 15.0
    c6_sigma_mult: float = 2.0
    c6_min_sigma_floor: float = 0.10


class ProspectiveEventNet(nn.Module):
    """Multi-head passive prospective causal event predictor (trained strictly without intervention leaks)."""

    def __init__(self, in_dim: int, n_classes: int = 3, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_dom_route = nn.Linear(hidden, len(ATOMIC_ROUTES))
        self.head_src = nn.Linear(hidden, n_classes)
        self.head_dst = nn.Linear(hidden, n_classes)
        self.head_imm = nn.Linear(hidden, 3)  # delta_p, tv_norm, log_sigma
        self.head_routes = nn.Linear(hidden, len(ROUTE_NAMES))
        self.head_del_flip = nn.Linear(hidden, 2)
        self.head_del_dp = nn.Linear(hidden, 1)
        self.head_omit = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.enc(x)
        imm = self.head_imm(h)
        return dict(
            dom_route=self.head_dom_route(h),
            src=self.head_src(h),
            dst=self.head_dst(h),
            delta_p_imm=torch.tanh(imm[:, 0]),
            imm_tv=torch.sigmoid(imm[:, 1]) * 100.0,
            sigma_imm=F.softplus(imm[:, 2]) + 0.02,
            routes=self.head_routes(h),
            del_flip=self.head_del_flip(h),
            del_dp=torch.tanh(self.head_del_dp(h).squeeze(-1)),
            omit_tv=F.softplus(self.head_omit(h).squeeze(-1)) * 100.0,
        )


def score_prospective_intersection(
    events: list[dict],
    predictions: dict[str, np.ndarray],
    thresholds: ProspectiveThresholds | None = None,
) -> dict:
    """Score all six prospective criteria individually and as a strict 6-of-6 intersection.

    `predictions` must provide numpy arrays aligned with `events`:
      `dom_p [N, 4]`, `src_p [N, C]`, `dst_p [N, C]`, `dp_hat [N]`, `sigma_tot [N]`,
      `routes_hat [N, 5]`, `del_p [N, 2]`, `del_dp_hat [N]`, `omit_hat [N]`.
    """
    th = thresholds or ProspectiveThresholds()
    c1, c2, c3, c4, c5, c6 = [], [], [], [], [], []
    imm_errs, route_cos, route_mae, del_errs, omit_errs = [], [], [], [], []

    for i, e in enumerate(events):
        pred_dom = int(predictions["dom_p"][i].argmax())
        pred_rname = ATOMIC_ROUTES[pred_dom]
        best_rho = max(e["route_rhos"][r] for r in ATOMIC_ROUTES)
        c1_ok = (pred_dom == e["dom_atomic_idx"] or (best_rho - e["route_rhos"][pred_rname]) <= th.c1_max_rho_gap) and (
            e["imm_tv"] < 5.0 or e["imm_tv"] > th.c1_min_spatial_ratio * max(0.5, e["ctrl_span_tv"])
        )
        c1.append(bool(c1_ok))

        c2_ok = (int(predictions["src_p"][i].argmax()) == e["src_idx"]) and (
            int(predictions["dst_p"][i].argmax()) == e["dst_idx"]
        )
        c2.append(bool(c2_ok))

        err_imm = abs(float(predictions["dp_hat"][i]) - e["delta_p_imm"])
        imm_errs.append(err_imm)
        sign_ok = (abs(e["delta_p_imm"]) < 0.10) or (np.sign(predictions["dp_hat"][i]) == np.sign(e["delta_p_imm"]))
        c3.append(bool(sign_ok and err_imm <= th.c3_max_imm_dp_err))

        true_r = np.array([e["route_rhos"][r] for r in ROUTE_NAMES], dtype=np.float32)
        pred_r = predictions["routes_hat"][i]
        rcos = float(np.dot(pred_r, true_r) / (np.linalg.norm(pred_r) * np.linalg.norm(true_r) + 1e-8))
        rmae = float(np.mean(np.abs(pred_r - true_r)))
        route_cos.append(rcos)
        route_mae.append(rmae)
        c4.append(bool(rcos >= th.c4_min_route_cosine and rmae <= th.c4_max_route_mae))

        err_del = abs(float(predictions["del_dp_hat"][i]) - e["del_b_delta_p"])
        del_errs.append(err_del)
        c5.append(bool(int(predictions["del_p"][i].argmax()) == e["del_b_flip"] and err_del <= th.c5_max_delayed_dp_err))

        err_omit = abs(float(predictions["omit_hat"][i]) - e["best_atomic_omit_tv"])
        omit_errs.append(err_omit)
        unc_ok = err_imm <= max(th.c6_min_sigma_floor, th.c6_sigma_mult * float(predictions["sigma_tot"][i]))
        c6.append(bool(unc_ok and err_omit <= th.c6_max_omission_tv_err))

    inter = [a and b and c and d and e_ and f for a, b, c, d, e_, f in zip(c1, c2, c3, c4, c5, c6)]
    y_del = np.array([e["del_b_flip"] for e in events])
    del_auc = float(roc_auc_score(y_del, predictions["del_p"][:, 1])) if len(set(y_del)) == 2 else float("nan")
    omit_true = np.array([e["best_atomic_omit_tv"] for e in events])
    omit_rho = (
        float(spearmanr(predictions["omit_hat"], omit_true).statistic) if np.std(omit_true) > 1e-6 else float("nan")
    )

    return dict(
        n_events=len(events),
        c1_position_pass_reader_rate=float(np.mean(c1)),
        c2_semantic_source_op_rate=float(np.mean(c2)),
        c3_signed_immediate_effect_rate=float(np.mean(c3)),
        c3_immediate_dp_mae=float(np.mean(imm_errs)),
        c4_cross_loop_route_rate=float(np.mean(c4)),
        c4_route_mean_cosine=float(np.mean(route_cos)),
        c4_route_mae=float(np.mean(route_mae)),
        c5_unseen_delayed_cont_rate=float(np.mean(c5)),
        c5_unseen_delayed_flip_auc=del_auc,
        c5_unseen_delayed_dp_mae=float(np.mean(del_errs)),
        c6_uncertainty_and_omission_rate=float(np.mean(c6)),
        c6_omission_tv_mae=float(np.mean(omit_errs)),
        c6_omission_spearman=omit_rho,
        strict_6of6_intersection_rate=float(np.mean(inter)),
        strict_6of6_intersection_hits=int(sum(inter)),
    )
