"""Cross-fit a coherence gate from blinded-reader diagnostics, holding out a full source fold."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from inkling_blind_reader_score import read, score

FALSE_ACCEPT_BUDGET = .10


def features(record):
    rows = list(record["sensors"].values())
    error = np.array([s["early_error"] for s in rows])
    excess = np.array([s["gap"] - s["gap_limit"] for s in rows])
    margins = np.sort(np.array([s["scores"] for s in rows]), axis=1)
    prefix = [s["prefix"] for s in rows]
    votes = max(prefix.count(p) for p in set(prefix)) / len(prefix)
    return np.array([np.median(error), np.max(error), np.median(excess), (excess > 0).mean(),
                     np.median(margins[:, -1] - margins[:, -2]), votes,
                     np.mean([s["relative_delta"] for s in rows])])


def examples(row, labels, method):
    for recorded, truth in zip(row["observations"][method], labels["truth"], strict=True):
        for act, target in zip(recorded, truth, strict=True):
            if act["slots"]:
                yield features(act), target["category"] == "coherent"


def fit_gate(x, y, variant):
    x, y = np.asarray(x), np.asarray(y, dtype=bool)
    origin, scale = x.mean(0), x.std(0).clip(min=1e-5)
    a = ((x - origin) / scale).clip(-8, 8)
    if variant == "early_distance":
        coefficient = np.array([-1, 0, 0, 0, 0, 0, 0], dtype=float)
    else:
        width = a.shape[1] - int(variant == "joint_without_displacement")
        d = a[:, :width]
        coefficient = np.zeros(a.shape[1])
        coefficient[:width] = np.linalg.solve(d.T @ d + 10 * np.eye(width), d.T @ (y - y.mean()))
    probabilities = a @ coefficient
    negatives = np.sort(probabilities[~y])
    threshold = negatives[min(len(negatives) - 1, int(len(negatives) * (1 - FALSE_ACCEPT_BUDGET)))]
    return dict(mean=origin.tolist(), scale=scale.tolist(), coefficient=coefficient.tolist(), threshold=float(threshold),
                coherent=int(y.sum()), other=int((~y).sum()),
                fitting_accept_coherent=int(((probabilities > threshold) & y).sum()),
                fitting_accept_other=int(((probabilities > threshold) & ~y).sum()))


def predict(record, model):
    x = ((features(record) - model["mean"]) / model["scale"]).clip(-8, 8)
    value = float(x @ model["coefficient"])
    return value > model["threshold"], value


def fit_models(pre, post, variant):
    models = {}
    for f in range(3):
        calibration = [(r, s) for r,s in zip(pre, post,strict=True) if r["fold"] != f]
        models[f] = {}
        for name in pre[0]["observations"]:
            rows = [p for r,s in calibration for p in examples(r,s,name)]
            x, y = zip(*rows,strict=True)
            models[f][name] = fit_gate(x,y,variant)
    return models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out
    pre, post = [read(out / f"{x}.jsonl") for x in ("commitments", "measurements")]
    frozen = json.loads((out / "settings.json").read_text())
    report = {}
    for variant in ("early_distance", "joint_diagnostics", "joint_without_displacement"):
        models = fit_models(pre, post, variant)
        calibrated = deepcopy(pre)
        for r in calibrated:
            for method, sequence in r["observations"].items():
                for stage in sequence:
                    for act in stage:
                        if act["slots"]:
                            act["accepted"], act["coherence_score"] = predict(act, models[r["fold"]][method])
        metrics, evidence = score(calibrated, post, frozen)
        untouched, _ = score(calibrated[6:], post[6:], frozen)
        report[variant] = dict(folds=models, metrics=metrics, without_first_six=untouched)
        with (out / f"structured_traces_{variant}.jsonl").open("w") as sink:
            for x in evidence:
                sink.write(json.dumps(x, allow_nan=False) + "\n")
    (out / "calibrated_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
