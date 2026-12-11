"""Fit omission-effect prediction on earlier physical removal and reversal replays."""

import numpy as np

from inkling_adaptive_policy import BUDGETS, risk_for
from inkling_adaptive_reader import COHERENT
from inkling_blind_reader_score import tv

REFERENCE = (0, 2, 3, 4)
POINT_POLICIES = {"effect_point": .5, "effect_screen": 1.0, "effect_guarded": .5}
POLICIES = ("fixed3", "fixed4", "fixed5", "all", "presence", *POINT_POLICIES)


def signature(frames, k):
    state = []
    for f in frames:
        rows = list(f["sensors"].values())
        movement = [r["relative_delta"] for r in rows]
        state.extend((len(rows), sum(movement), max(movement, default=0.)))
    return np.array([k, *state], dtype=float)


def effect_omission(full, partial):
    """Maximum signed contrast disagreement in TV points, per scheduled lane."""
    f, p = (np.stack(a[1], axis=2) for a in (full, partial))
    contrast = (f[1:2] - f[list(REFERENCE)]) - (p[1:2] - p[list(REFERENCE)])
    return 100 * tv(contrast).max(axis=(0, 2))


def training_rows(records, fold):
    result = []
    for r in records:
        if r["fold"] != fold:
            continue
        full = r["replay"]["all"]
        for k in BUDGETS[:-1]:
            name = f"fixed{k}"
            errors = effect_omission(full, r["replay"][name])
            for j, mode in enumerate(COHERENT):
                frames = [l[mode] for l in r["decisions"][name]]
                result.append((r["receiver"], signature(frames, k), float(errors[j])))
    return result


def effect_predict(fit, frames, k):
    if k == 6:
        return 0.
    raw = (signature(frames, k) - fit["mean"]) / fit["scale"]
    return max(float(np.expm1(np.clip(raw, -8, 8) @ fit["weight"] + fit["offset"])), 0.)


def fit_effect(records, fold):
    # Use one source fold to fit, the other to calibrate simultaneous early-stop residuals.
    fit_fold, cal_fold = (fold + 1) % 3, (fold + 2) % 3
    train, cal = training_rows(records, fit_fold), training_rows(records, cal_fold)
    x = np.array([z[1] for z in train])
    y = np.log1p([z[2] for z in train])
    center, scale = x.mean(0), x.std(0).clip(min=.01)
    a = ((x - center) / scale).clip(-8, 8)
    w = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[-1]), a.T @ (y - y.mean()))
    cluster_errors = {}
    for identity, features, actual in cal:
        val = np.clip((features - center) / scale, -8, 8)
        predicted = max(float(np.expm1(val @ w + y.mean())), 0.)
        cluster_errors[identity] = max(cluster_errors.get(identity, 0.), actual - predicted)
    residual = sorted(cluster_errors.values())
    # For nine clusters the finite-sample 90% rank is the maximum.
    index = int(np.ceil(.9 * (len(residual) + 1))) - 1
    assert index < len(residual)
    return dict(mean=center.tolist(), scale=scale.tolist(), weight=w.tolist(), offset=float(y.mean()),
                residual=float(residual[index]), fit_fold=fit_fold, calibration_fold=cal_fold,
                calibration_residuals=cluster_errors, fit_rows=len(train), calibration_rows=len(cal))


def budgets_for(frames, fit, presence):
    predictions = {k: effect_predict(fit,frames[k],k) for k in BUDGETS}
    choices = {f"fixed{k}": k for k in BUDGETS[:-1]}
    choices["all"] = 6
    choices["presence"] = next(k for k in BUDGETS if max(risk_for(presence,k,f) for f in frames[k]) <= .15)
    for m,tol in POINT_POLICIES.items():
        extra = fit["residual"] if m == "effect_guarded" else 0.
        choices[m] = next(k for k in BUDGETS if k == 6 or predictions[k] + extra <= tol)
    return dict(depths=choices, predicted=predictions)


def empirical_stop_fit(records, effect):
    """Choose among fixed score cutoffs using observed old stopping outcomes."""
    cases = []
    for row in records:
        if row["fold"] != effect["calibration_fold"]:
            continue
        errors = {k:effect_omission(row["replay"]["all"],row["replay"][f"fixed{k}"]) for k in BUDGETS[:-1]}
        for j,mode in enumerate(COHERENT):
            predictions = {}
            for k in BUDGETS[:-1]:
                frames = [stage[mode] for stage in row["decisions"][f"fixed{k}"]]
                predictions[k] = effect_predict(effect,frames,k)
            cases.append((row["receiver"],predictions,{k:v[j] for k,v in errors.items()}))
    candidates = []
    for threshold in (0.,.15,.25,.35,.5,.6,.75,.9,1.,1.25,1.5):
        depth = [next((k for k in BUDGETS[:-1] if p[k]<=threshold),6) for _,p,_ in cases]
        stops = [j for j,k in enumerate(depth) if k<6]
        harm = sum(cases[j][2][depth[j]]>.5 for j in stops)
        clusters = len({cases[j][0] for j in stops})
        viable = clusters>=3 and len(stops)>=5 and harm<=.10*len(stops)
        candidates.append(dict(threshold=threshold, early=len(stops), harmful=int(harm),
                               recipients=clusters, mean_reads=float(np.mean(depth)), viable=bool(viable)))
    best = min((c for c in candidates if c["viable"]),key=lambda z:z["mean_reads"],default=None)
    return dict(selection=best, grid=candidates)
