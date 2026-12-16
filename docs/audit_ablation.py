"""Out-of-fold checks for F5 policy and M1 using the local telemetry bundles.
Run from loop/ with PYTHONPATH=src. No model downloads or checkpoint writes.
"""

import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
import torch

from audit_loop import records
from loop_interp import (
    LTSDEnsemble,
    build_grpo_contrastive_pairs,
    evaluate_within_prompt_ranking,
    fit_rl_contrastive,
)


class Ablation(LTSDEnsemble):
    def __init__(self, classes, subset):
        super().__init__(classes)
        self.subset = subset

    def _featurize(self, rows):
        features = super()._featurize(rows)
        if self.subset == "t3_coda_and_pos":
            return [x[:, 290:] for x in features]
        if self.subset == "core_first_two_no_pos":
            return [x[:2, :290] for x in features]
        if self.subset == "final_sorted_candidate_stats":
            return [x[-1:, 294:297] for x in features]
        if self.subset == "full":
            return features
        raise ValueError(self.subset)


def pairs(rows, classes):
    return build_grpo_contrastive_pairs(
        rows, [classes.index(r["classification"]) for r in rows], [r["uid"] for r in rows]
    )


def check(data, classes, group_key, mode, subset, objective="supervised"):
    def group(r):
        return r["meta"].get(group_key) if r["family"].startswith("lookup") else r["meta"][group_key]

    def y(rows):
        return [classes.index(r["classification"]) for r in rows]

    eligible = {
        d: [r for r in data[d].values() if r["mode"] == mode and r["classification"] in classes]
        for d in (3, 5, 7)
    }
    groups = sorted({group(r) for r in eligible[3]})
    assert all(group(r) in groups for r in eligible[5])
    actual, probs, hits, total = [], [], 0, 0
    for i in range(4):
        held = set(groups[i::4])
        pool = eligible[3] + eligible[7]
        train = [r for r in pool if group(r) not in held]
        test = [r for r in eligible[5] if group(r) in held]
        model = Ablation(classes, subset)
        if objective != "supervised":
            distill = [
                (data[3][u], r)
                for u, r in data[7].items()
                if r["mode"] == "censored"
                and r["forced_correct"]
                and data[3][u]["forced_correct"]
                and group(r) not in held
                and group(data[3][u]) not in held
            ]
            fit_rl_contrastive(
                model,
                train,
                y(train),
                grpo_pairs=pairs(train, classes) if objective in ("pair", "rl") else None,
                mode_distill_pairs=distill if objective in ("distill", "rl") else None,
                epochs=60,
                seeds=(0, 1, 2),
            )
        else:
            model.fit(
                train,
                y(train),
                seeds=(0, 1) if mode == "conflict" else (0, 1, 2),
                epochs=80 if mode == "conflict" else 60,
            )
        if mode != "conflict":
            score = evaluate_within_prompt_ranking(
                model, pairs([r for r in pool if group(r) in held], classes)
            )
            hits += score.get("hits", 0)
            total += score["n_pairs"]
        actual.extend(y(test))
        probs.extend(model.predict_proba(test))
    p = np.array(probs, dtype=float)
    p /= p.sum(1, keepdims=True)
    auc = roc_auc_score(actual, p[:, 1] if len(classes) == 2 else p, multi_class="ovr")
    return dict(
        classes=classes,
        n=len(actual),
        auc=float(auc),
        balanced_accuracy=float(balanced_accuracy_score(actual, p.argmax(1))),
        confusion_true_rows=confusion_matrix(actual, p.argmax(1)).tolist(),
        d37_pair_hits=hits,
        d37_pairs=total,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    f = records("inkling_f5_multitask", "f5")
    m = records("inkling_m1_telemetry", "m1")
    results = {}
    for subset in ("full", "core_first_two_no_pos", "t3_coda_and_pos", "final_sorted_candidate_stats"):
        results[subset] = check(f, ["decoy_override", "rule_follow"], "group_id", "conflict", subset)
    for objective in ("supervised", "pair", "distill", "rl"):
        results["m1_" + objective] = check(
            m, ["echo", "step2", "recovery"], "initial", "wrong_scratchpad", "full", objective
        )
    print(json.dumps(results, indent=2))
