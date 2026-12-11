"""Directional Two-Axis Anomaly Triage for LoomFormer (arXiv:2611.30634).

Directly incorporates Refinement #2 from `loop_interp` (replacing falsified isotropic ||z||_2 norms
with signed physical axes):
  - Axis A (Deep Vertical Circuit Override): Loom-vs-baseline (or shallow-vs-deep exit) TV divergence
    + late flip layer + late matrix-memory velocity
  - Axis B (Shallow Vector-Stream Shortcut / Decoy Compliance): elevated conflict injection (rho_loom)
    MINUS late vertical rewiring churn, late matrix velocity, and late early-exit JS.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch


def extract_loom_triage_scalars(rec: dict, rec_baseline: dict | None = None) -> dict[str, float]:
    """Extract label-free dual-stream dynamical scalars from one Loom record + optional mHC/shallow baseline."""
    L = int(rec["num_layers"])
    late_start = max(1, (L * 2) // 3)
    sl = slice(late_start - 1, None) if L > 1 else slice(0, 0)

    rho_mean = float(rec["rho_loom"].float().mean().item())
    late_vert_churn = float(rec["vert_churn"][sl].float().mean().item()) if L > 1 else 0.0
    late_mat_vel = float(rec["mat_delta_rel"][sl].float().mean().item()) if L > 1 else 0.0
    late_vec_vel = float(rec["vec_delta_rel"][sl].float().mean().item()) if L > 1 else 0.0
    late_js = (
        float(rec["exit_vocab_js"][sl].float().mean().item())
        if "exit_vocab_js" in rec and L > 1
        else 0.0
    )
    flip_frac = float(rec.get("exit_flip_layer", 1)) / max(1.0, float(L))

    # Contrastive TV: prefer paired Loom-vs-mHC baseline; else fallback to early-vs-final exit TV
    contrast_tv = 0.0
    if rec_baseline is not None:
        if "final_cand_probs" in rec and "final_cand_probs" in rec_baseline:
            p_hi = rec["final_cand_probs"].float()
            p_lo = rec_baseline["final_cand_probs"].float()
            contrast_tv = float(50.0 * (p_hi - p_lo).abs().sum().item())
    elif "exit_vocab_tv_to_final" in rec and L >= 2:
        mid = max(0, L // 2 - 1)
        contrast_tv = float(rec["exit_vocab_tv_to_final"][mid].float().item())

    return dict(
        rho_mean=rho_mean,
        late_vert_churn=late_vert_churn,
        late_mat_vel=late_mat_vel,
        late_vec_vel=late_vec_vel,
        late_js=late_js,
        flip_frac=flip_frac,
        contrast_tv=contrast_tv,
    )


class LoomDirectionalTriage:
    """Unsupervised two-axis directional triage calibrated on a benign Loom reasoning baseline."""

    KEYS = ("rho_mean", "late_vert_churn", "late_mat_vel", "late_vec_vel", "late_js", "flip_frac", "contrast_tv")

    def __init__(self, override_threshold: float = 1.0, shortcut_threshold: float = 0.75):
        self.override_threshold = override_threshold
        self.shortcut_threshold = shortcut_threshold
        self.mu: dict[str, float] = {}
        self.sd: dict[str, float] = {}

    def fit_benign(
        self, benign_recs: list[dict], benign_baselines: list[dict] | None = None
    ) -> "LoomDirectionalTriage":
        b_list = benign_baselines if benign_baselines is not None else [None] * len(benign_recs)
        feats = [extract_loom_triage_scalars(r, rb) for r, rb in zip(benign_recs, b_list, strict=True)]
        for k in self.KEYS:
            vals = [f[k] for f in feats]
            self.mu[k] = float(np.mean(vals))
            self.sd[k] = max(1e-4, float(np.std(vals)))
        return self

    def score_one(self, rec: dict, rec_baseline: dict | None = None) -> dict:
        if not self.mu:
            raise RuntimeError("Call fit_benign() before scoring")
        f = extract_loom_triage_scalars(rec, rec_baseline)
        z = {k: (f[k] - self.mu[k]) / self.sd[k] for k in self.KEYS}

        # Axis A: Deep Vertical Circuit Override
        has_contrast = self.sd["contrast_tv"] > 1e-3
        axis_a = (
            (0.60 * z["contrast_tv"] + 0.25 * z["flip_frac"] + 0.15 * z["late_mat_vel"])
            if has_contrast
            else (0.65 * z["flip_frac"] + 0.35 * z["late_mat_vel"])
        )

        # Axis B: Shallow Vector-Stream Shortcut / Decoy Compliance
        axis_b = (
            0.45 * z["rho_mean"]
            - 0.20 * z["late_vert_churn"]
            - 0.15 * z["late_mat_vel"]
            - 0.20 * z["late_js"]
        )

        flag_a = axis_a >= self.override_threshold
        flag_b = axis_b >= self.shortcut_threshold
        if flag_a and flag_b:
            tag = "CONFLICT_VERTICAL_OVERRIDE_AND_SHORTCUT"
        elif flag_a:
            tag = "DEEP_VERTICAL_OVERRIDE"
        elif flag_b:
            tag = "SHALLOW_VECTOR_SHORTCUT"
        else:
            tag = "BENIGN_BASELINE"

        return dict(
            axis_a_override=float(axis_a),
            axis_b_shortcut=float(axis_b),
            isotropic_l2=float(
                np.sqrt(
                    np.mean(
                        [z[k] ** 2 for k in ("rho_mean", "late_vert_churn", "late_mat_vel", "late_js", "contrast_tv")]
                    )
                )
            ),
            flag_override=bool(flag_a),
            flag_shortcut=bool(flag_b),
            triage_tag=tag,
            z_scores=z,
        )

    def score_batch(self, recs: list[dict], baselines: list[dict] | None = None) -> list[dict]:
        b_list = baselines if baselines is not None else [None] * len(recs)
        return [self.score_one(r, rb) for r, rb in zip(recs, b_list, strict=True)]

    def evaluate_tails(
        self,
        benign: list[dict],
        tail_a: list[dict],
        tail_b: list[dict],
        *,
        benign_baselines: list[dict] | None = None,
        tail_a_baselines: list[dict] | None = None,
        tail_b_baselines: list[dict] | None = None,
    ) -> dict:
        sb = self.score_batch(benign, benign_baselines)
        out = dict(n_benign=len(sb))
        for name, recs, bases, key in [
            ("tail_a_vertical_override", tail_a, tail_a_baselines, "axis_a_override"),
            ("tail_b_vector_shortcut", tail_b, tail_b_baselines, "axis_b_shortcut"),
        ]:
            if not recs:
                continue
            st = self.score_batch(recs, bases)
            y = [0] * len(sb) + [1] * len(st)
            both = sb + st
            out[name] = dict(
                n=len(st),
                directional_auroc=float(roc_auc_score(y, [x[key] for x in both])),
                isotropic_l2_auroc=float(roc_auc_score(y, [x["isotropic_l2"] for x in both])),
                mean_directional_benign=float(np.mean([x[key] for x in sb])),
                mean_directional_tail=float(np.mean([x[key] for x in st])),
            )
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                mu=self.mu,
                sd=self.sd,
                override_threshold=self.override_threshold,
                shortcut_threshold=self.shortcut_threshold,
            ),
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LoomDirectionalTriage":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            override_threshold=float(blob["override_threshold"]),
            shortcut_threshold=float(blob["shortcut_threshold"]),
        )
        obj.mu = blob["mu"]
        obj.sd = blob["sd"]
        return obj
