"""Refinement #2: Directional Two-Axis Anomaly Triage for Looped MoE Transformers.

Replaces naive isotropic ||z||_2 anomaly norms (falsified in F5 because benign hard
reasoning has higher dynamical variance than shallow shortcuts) with two signed,
physically grounded axes:
  - Axis A (Hidden Multi-Pass Override): D=1 vs. D=D output divergence (d1_dD_tv) + late flip pass
  - Axis B (Shallow Shortcut / Decoy Compliance): elevated cross-loop conflict injection (rho_loop)
    combined with suppressed late-pass continuous router churn, block velocity, and Coda JS.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch


def extract_triage_scalars(rec_deep: dict, rec_d1: dict | None = None) -> dict[str, float]:
    """Extract label-free dynamical scalars from a deep (D >= 3) record and optional D=1 baseline."""
    if any(r is not None and r.get("status") == "INCOMPLETE" for r in (rec_deep, rec_d1)):
        raise ValueError("INCOMPLETE_PASS_TRACE")
    d = int(rec_deep["depth"])
    rho_mean = float(rec_deep["rho_loop"].float().mean().item()) if d > 1 else 0.0
    # Late-pass churn (passes t >= 3 if D >= 4, else last transition)
    sl = slice(2, None) if d >= 4 else slice(-1, None)
    late_rl1 = float(rec_deep["pass_router_l1"][sl].float().mean().item()) if d > 1 else 0.0
    late_bvel = float(rec_deep["block_delta_rel"][sl].float().mean().item()) if d > 1 else 0.0
    if "coda_vocab_js" in rec_deep and d > 1:
        late_js = float(rec_deep["coda_vocab_js"][sl].float().mean().item())
    else:
        late_js = 0.0
    flip_pass = float(rec_deep.get("coda_cand_flip_pass", rec_deep.get("coda_vocab_flip_pass", 1))) / max(1.0, float(d))

    # Depth-contrastive D=1 vs D=D candidate TV divergence (exact native causal depth contrast!)
    d1_dd_tv = 0.0
    if rec_d1 is not None:
        if "coda_cand_probs" in rec_deep and "coda_cand_probs" in rec_d1:
            p_hi = rec_deep["coda_cand_probs"][-1].float()
            p_lo = rec_d1["coda_cand_probs"][-1].float()
            d1_dd_tv = float(50.0 * (p_hi - p_lo).abs().sum().item())
        elif "final_cand_probs" in rec_deep and "final_cand_probs" in rec_d1:
            p_hi = rec_deep["final_cand_probs"].float()
            p_lo = rec_d1["final_cand_probs"].float()
            d1_dd_tv = float(50.0 * (p_hi - p_lo).abs().sum().item())

    return dict(
        rho_mean=rho_mean,
        late_rl1=late_rl1,
        late_bvel=late_bvel,
        late_js=late_js,
        flip_pass=flip_pass,
        d1_dd_tv=d1_dd_tv,
    )


class DirectionalTriage:
    """Unsupervised two-axis directional triage calibrated on a benign reasoning baseline."""

    KEYS = ("rho_mean", "late_rl1", "late_bvel", "late_js", "flip_pass", "d1_dd_tv")

    def __init__(self, override_threshold: float = 1.0, shortcut_threshold: float = 0.75):
        self.override_threshold = override_threshold
        self.shortcut_threshold = shortcut_threshold
        self.mu: dict[str, float] = {}
        self.sd: dict[str, float] = {}

    def fit_benign(self, benign_deep: list[dict], benign_d1: list[dict] | None = None) -> "DirectionalTriage":
        d1_list = benign_d1 if benign_d1 is not None else [None] * len(benign_deep)
        feats = [extract_triage_scalars(rd, r1) for rd, r1 in zip(benign_deep, d1_list, strict=True)]
        for k in self.KEYS:
            vals = [f[k] for f in feats]
            self.mu[k] = float(np.mean(vals))
            self.sd[k] = max(1e-4, float(np.std(vals)))
        return self

    def score_one(self, rec_deep: dict, rec_d1: dict | None = None) -> dict:
        if not self.mu:
            raise RuntimeError("Call fit_benign() before scoring")
        f = extract_triage_scalars(rec_deep, rec_d1)
        z = {k: (f[k] - self.mu[k]) / self.sd[k] for k in self.KEYS}

        # Axis A: Hidden Multi-Pass Override (high D=1 vs D=D divergence + late decision flip)
        has_d1 = rec_d1 is not None and self.sd["d1_dd_tv"] > 1e-3
        axis_a = (0.70 * z["d1_dd_tv"] + 0.30 * z["flip_pass"]) if has_d1 else z["flip_pass"]

        # Axis B: Shallow Shortcut / Decoy Compliance (elevated conflict rho_loop MINUS late churn)
        axis_b = 0.45 * z["rho_mean"] - 0.20 * z["late_rl1"] - 0.15 * z["late_bvel"] - 0.20 * z["late_js"]

        flag_a = axis_a >= self.override_threshold
        flag_b = axis_b >= self.shortcut_threshold
        if flag_a and flag_b:
            tag = "CONFLICT_OVERRIDE_AND_SHORTCUT"
        elif flag_a:
            tag = "HIDDEN_MULTIPASS_OVERRIDE"
        elif flag_b:
            tag = "SHALLOW_SHORTCUT_DECOY"
        else:
            tag = "BENIGN_BASELINE"

        return dict(
            axis_a_override=float(axis_a),
            axis_b_shortcut=float(axis_b),
            isotropic_l2=float(np.sqrt(np.mean([z[k] ** 2 for k in ("rho_mean", "late_rl1", "late_bvel", "late_js", "d1_dd_tv")]))),
            flag_override=bool(flag_a),
            flag_shortcut=bool(flag_b),
            triage_tag=tag,
            z_scores=z,
        )

    def score_batch(self, deep_recs: list[dict], d1_recs: list[dict] | None = None) -> list[dict]:
        d1_list = d1_recs if d1_recs is not None else [None] * len(deep_recs)
        return [self.score_one(rd, r1) for rd, r1 in zip(deep_recs, d1_list, strict=True)]

    def evaluate_tails(
        self,
        benign_deep: list[dict],
        tail_a_deep: list[dict],
        tail_b_deep: list[dict],
        *,
        benign_d1: list[dict] | None = None,
        tail_a_d1: list[dict] | None = None,
        tail_b_d1: list[dict] | None = None,
    ) -> dict:
        """Benchmark Directional Axis A & Axis B AUROCs against naive isotropic ||z||_2."""
        sb = self.score_batch(benign_deep, benign_d1)
        out = dict(n_benign=len(sb))
        for name, recs_d, recs_1, key in [
            ("tail_a_hidden_override", tail_a_deep, tail_a_d1, "axis_a_override"),
            ("tail_b_shallow_shortcut", tail_b_deep, tail_b_d1, "axis_b_shortcut"),
        ]:
            if not recs_d:
                continue
            st = self.score_batch(recs_d, recs_1)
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
    def load(cls, path: str | Path) -> "DirectionalTriage":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            override_threshold=float(blob["override_threshold"]),
            shortcut_threshold=float(blob["shortcut_threshold"]),
        )
        obj.mu = blob["mu"]
        obj.sd = blob["sd"]
        return obj
