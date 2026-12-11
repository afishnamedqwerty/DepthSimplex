"""Fit reader acquisition and separate evidence-confidence gates on earlier blind records."""

import math

import numpy as np

from inkling_blind_reader_calibration import features

BUDGETS = (3, 4, 5, 6)
RISK = {"adaptive_05": .05, "adaptive_15": .15}
METHODS = ("fixed3", "fixed4", "fixed5", "all", *RISK)
READERS = tuple(range(36, 42))


def aggregate(sensors):
    slots = sorted(map(int, sensors))
    rows = list(sensors.values())
    if not rows:
        return dict(slots=[], source=None, sensors={})
    prefixes = [r["prefix"] for r in rows]
    prefix = max(sorted(set(prefixes)), key=prefixes.count)
    score = np.sum([r["scores"] for r in rows], axis=0)
    return dict(slots=slots, source=prefix + "ABC"[int(score.argmax())], sensors=sensors)


def restrict(record, order):
    return aggregate({str(s): record["sensors"][str(s)] for s in order if str(s) in record.get("sensors", {})})


def signature(record):
    return len(record["slots"])


def confidence_features(record):
    rows = list(record["sensors"].values())
    labels = [q["prefix"] + "ABC"[int(np.argmax(q["scores"]))] for q in rows]
    majority = max(labels.count(s) for s in set(labels)) / len(labels)
    local_scores = np.sort(np.sum([q["scores"] for q in rows], axis=0))
    margin = (local_scores[-1] - local_scores[-2]) / len(rows)
    return np.r_[features(record), majority, margin]


def linear_score(x, y, risk):
    x, y = np.asarray(x), np.asarray(y, dtype=bool)
    center = x.mean(0)
    scale = x.std(0).clip(min=.001)
    a = ((x - center) / scale).clip(-8, 8)
    w = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    values = a @ w
    negatives = np.sort(values[~y])
    idx = min(len(negatives) - 1, math.floor((1 - risk) * len(negatives)))
    return dict(mean=center.tolist(), scale=scale.tolist(), weight=w.tolist(), threshold=float(negatives[idx]),
                train_positive=int(y.sum()), train_negative=int((~y).sum()))


def mask_order(fold, setting, mask_rows):
    masks = [tuple(x) for x in mask_rows[0]["masks"]]
    fit = [x for x in mask_rows if x["fold"] != fold]
    quality = np.asarray([x["errors"] for x in fit]).mean(axis=(0, 2))
    start = list(setting["selected"][str(fold)]["masks"]["causal3"])
    rest = []
    for s in READERS:
        if s not in start:
            marginal = min(
                y for m, y in zip(masks, quality, strict=True) if s in m and len(set(start) & set(m)) == 2
            )
            rest.append((marginal, s))
    return start + [s for _, s in sorted(rest)]


def fit_policy(commits, measured, setting, mask_rows):
    fit = {}
    for fold in range(3):
        order = mask_order(fold, setting, mask_rows)
        rows = [(x, y) for x,y in zip(commits, measured, strict=True) if x["fold"] != fold]
        training = []
        for before, after in rows:
            assert before["receiver"] == after["receiver"]
            for frame, truth in zip(before["observations"]["all"], after["truth"], strict=True):
                training.extend(zip(frame, truth, strict=True))
        tables, gates = {}, {}
        for k in BUDGETS:
            subset = order[:k]
            categories = [[0,0] for _ in range(k+1)]
            features_by_type = {"coherence": ([], []), "identity": ([], [])}
            for frame, truth in training:
                r = restrict(frame, subset)
                group = signature(r)
                categories[group][0] += int(bool(set(truth["slots"]) - set(subset)))
                categories[group][1] += 1
                if not r["slots"]:
                    continue
                x = confidence_features(r)
                coherent = truth["category"] == "coherent"
                features_by_type["coherence"][0].append(x)
                features_by_type["coherence"][1].append(coherent)
                if coherent:
                    features_by_type["identity"][0].append(x)
                    features_by_type["identity"][1].append(r["source"] == truth["source"])
            tables[str(k)] = categories
            gates[str(k)] = {name: linear_score(x, y, .10) for name,(x,y) in features_by_type.items()}
        fit[str(fold)] = dict(order=order, training_receivers=[x["receiver"] for x,_ in rows], tables=tables, gates=gates)
    return fit


def risk_for(frozen, k, frame):
    failures, n = frozen["tables"][str(k)][signature(frame)]
    return (failures + 1) / (n + 2) if k < 6 else 0.


def stop_budget(method, frozen, frame_at):
    if method == "all":
        return 6
    if method.startswith("fixed"):
        return int(method[-1])
    for k in BUDGETS:
        if risk_for(frozen, k, frame_at(k)) <= RISK[method]:
            return k
    raise RuntimeError("Full acquisition must have zero omitted-reader risk")


def confidence(record, frozen, k):
    if not record["slots"]:
        return dict(coherence=False, identity=False, coherence_score=None, identity_score=None)
    out = {}
    x = confidence_features(record)
    for name, fit in frozen["gates"][str(k)].items():
        a = ((x - fit["mean"]) / fit["scale"]).clip(-8, 8)
        score = float(a @ fit["weight"])
        out[name] = score > fit["threshold"]
        out[f"{name}_score"] = score
    return out
