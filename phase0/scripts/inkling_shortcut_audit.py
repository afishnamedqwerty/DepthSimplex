"""Measure held-out operator information in the archived Query-1 readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(rows):
    target = np.repeat([int(r["first_answer"] == "B") for r in rows], 2)
    member = [x for r in rows for x in r["immediate"]]
    conditional = np.asarray([x["probabilities"] for x in member])
    mass = np.asarray([x["mass"] for x in member])
    probs = np.column_stack((conditional * mass[:, None], 1 - mass))
    logits = np.log(probs.clip(min=1e-12))
    return {
        "conditional_log_odds": logits[:, [0]] - logits[:, [1]],
        "answer_confidence_and_mass": np.column_stack((conditional[np.arange(len(target)), target], mass)),
        "three_bucket_log_probabilities": logits,
        "three_bucket_plus_answer": np.column_stack((logits, target, conditional[np.arange(len(target)), target])),
    }


def audit(rows, replicates=5000):
    groups = np.repeat([r["group"] for r in rows], 2)
    y = np.tile((0, 1), len(rows))
    folds = list(GroupKFold(n_splits=8).split(y, y, groups))
    unique = np.unique(groups)
    selections = np.random.default_rng(726494).integers(len(unique), size=(replicates, len(unique)))
    by_group = [np.flatnonzero(groups == g) for g in unique]
    out = {}
    for name, x in features(rows).items():
        predicted = np.empty(len(y))
        for train, test in folds:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=0))
            clf.fit(x[train], y[train])
            predicted[test] = clf.predict_proba(x[test])[:, 1]
        resample_auc = []
        for draw in selections:
            take = np.concatenate([by_group[i] for i in draw])
            resample_auc.append(roc_auc_score(y[take], predicted[take]))
        signs = predicted[1::2] - predicted[::2]
        out[name] = dict(
            auc=float(roc_auc_score(y, predicted)),
            group_bootstrap_95=np.quantile(resample_auc, [0.025, 0.975]).tolist(),
            paired_mode_accuracy=float(np.mean((signs > 0) + 0.5 * (signs == 0))),
            fold_aucs=[float(roc_auc_score(y[test], predicted[test])) for _, test in folds],
        )
    immediate_mass = [min(x["mass"] for x in r["immediate"]) for r in rows]
    desired = [int(r["first_answer"] == "B") for r in rows]
    confidence_gap = [100 * (r["immediate"][0]["probabilities"][i] - r["immediate"][1]["probabilities"][i])
                      for r, i in zip(rows, desired, strict=True)]
    return dict(
        pairs=len(rows), groups=len(unique), methods=out,
        median_immediate_tv=float(np.median([r["immediate_tv"] for r in rows])),
        immediate_top1_agreement=sum(
            int(np.argmax(r["immediate"][0]["probabilities"]) == np.argmax(r["immediate"][1]["probabilities"]))
            for r in rows
        ),
        median_lower_immediate_answer_mass=float(np.median(immediate_mass)),
        median_copy_minus_flip_correct_probability_tv=float(np.median(confidence_gap)),
        copy_more_confident=sum(gap > 0 for gap in confidence_gap),
        counts_by_drift_and_mass={str(floor): {str(mass): sum(
            r["immediate_tv"] <= floor and value >= mass for r, value in zip(rows, immediate_mass, strict=True)
        ) for mass in (0.35, 0.85, 0.90)} for floor in (1, 5, 10)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.archive.read_text())["cases"]
    with args.out.open("x") as sink:
        json.dump(dict(
            competent=audit([r for r in cases if r["all_correct"]]),
            all_pairs=audit(cases),
            readout="Archived probabilities for A, B and aggregate non-answer mass",
            uncertainty="Percentile bootstrap of held-out predictions resampled by tag group",
        ), sink, indent=2)


if __name__ == "__main__":
    main()
