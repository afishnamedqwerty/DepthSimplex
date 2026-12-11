"""Fit and score frozen GF(3) event observers and open-loop surrogate transitions."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

N, P, PROB = 8, 3, 24
FEATURES = {
    "public": ("public",),
    "lens": ("public", "lens"),
    "latent": ("public", "lens", "latent"),
    "read": ("public", "lens", "read"),
    "all": ("public", "lens", "latent", "read"),
}
FORECASTERS = ("frozen_cut", "simplex", "augmented")
HORIZONS = (1, 4, 8)
EVENT_HORIZONS = (1, 4)
BRANCHES = ("identity", "rhs_joint", "rhs_answers", "equiv_joint")


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(x) for x in f]


def fit_ridge(x, y, penalty):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.01)
    a = ((x - center) / scale).clip(-8, 8)
    offset = y.mean(0)
    w = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[-1]), a.T @ (y - offset))
    return {"mean": center.tolist(), "scale": scale.tolist(), "weight": w.tolist(), "offset": offset.tolist()}


def predict(model, x):
    z = ((np.asarray(x) - model["mean"]) / model["scale"]).clip(-8, 8)
    return z @ np.asarray(model["weight"]) + model["offset"]


def event_features(row, method):
    return sum((row[k] for k in FEATURES[method]), [])


def event_scores(entries, frozen, rng):
    # Before outcomes, these baseline scores are available on every clean window.
    symbolic = [e["change"] + 0.01 * max(e["lens"][-3:]) for e in entries]
    out = {"symbolic": symbolic, "random": rng.random(len(entries)).tolist()}
    if frozen is None:
        out["all"] = symbolic
    else:
        for name, control in frozen["events"].items():
            out[name] = predict(control["fit"], [event_features(r, name) for r in entries]).tolist()
    return out


def make_event_rows(systems):
    for s in systems:
        for audit in s.get("audit", []):
            e = s["events"][audit["index"]]
            # Fit and calibrate on repairs and quiet gaps. Keep relapse outcomes
            # outside both fitting and threshold selection.
            if e["change"] >= 0:
                yield e, float(audit["horizons"]["4"]["positive"]["joint"]), s["id"]


def probabilities(z):
    x = np.maximum(np.asarray(z).reshape(-1, N, P), 1e-5)
    return x / x.sum(-1, keepdims=True)


def constraint_beliefs(p, a, b):
    """Each row residue distribution with a factorized slot-marginal closure."""
    p = np.asarray(p).reshape(-1, N, P)
    a, b = np.asarray(a), np.asarray(b)
    ans = np.zeros((len(p), N, P))
    ans[..., 0] = 1
    for j in range(N):
        dist = np.stack([p[:, j], p[:, j, [0, 2, 1]], np.broadcast_to([1, 0, 0], (len(p), P))], 1)
        incoming = dist[:, np.choose(a[:, j], [2, 0, 1])]
        ans = sum(np.roll(ans, k, axis=-1) * incoming[..., k, None] for k in range(P))
    return np.take_along_axis(ans, (np.arange(P)[None, None] + b[None, :, None]) % P, axis=2)


def transition_features(state, a, b, descriptions, lag, method):
    state = np.asarray(state)
    z = state[:, :PROB] if method == "simplex" else state
    rows = [d["row"] for d in descriptions]
    kind = [BRANCHES.index(d["branch"]) for d in descriptions]
    context = np.c_[
        np.eye(N)[rows], np.eye(len(BRANCHES))[kind],
        [((d["t"] + lag) / 32) for d in descriptions],
    ]
    mats = np.broadcast_to(np.r_[np.asarray(a).flatten(), np.asarray(b)] / 2, (len(z), N * (N + 1)))
    row_beliefs = constraint_beliefs(probabilities(z[:, :PROB]), a, b).reshape(-1, PROB)
    return np.c_[z, mats, context, row_beliefs]


def transition_data(systems, method):
    features, labels = [], []
    for s in systems:
        traces = s.get("traces", [])
        if not traces:
            continue
        z = np.array([x["states"] for x in traces])
        for t in range(z.shape[1] - 1):
            features.append(transition_features(z[:, t], s["a"], s["b"], traces, t, method))
            dim = PROB if method == "simplex" else z.shape[-1]
            labels.append(z[:, t + 1, :dim] - z[:, t, :dim])
    if not features:
        raise ValueError("No forecast fitting traces")
    return np.concatenate(features), np.concatenate(labels)


def rollout(name, first, a, b, descriptions, frozen, depth, start=0):
    size = PROB if name in ("frozen_cut", "simplex") else first.shape[1]
    z = np.array(first[:, :size], dtype=float, copy=True)
    path = [z.copy()]
    for t in range(start, start + depth):
        if name != "frozen_cut":
            spec = frozen["transitions"][name]
            z += predict(spec["fit"], transition_features(z, a, b, descriptions, t, name))
            z[:, :PROB] = probabilities(z[:, :PROB]).reshape(-1, PROB)
            if size > PROB:
                z[:, PROB:] = z[:, PROB:].clip(-spec["latent_limit"], spec["latent_limit"])
        path.append(z.copy())
    return np.stack(path, 1)


def forecast_all(first, a, b, descriptions, frozen, depth, start=0):
    return {name: rollout(name, first, a, b, descriptions, frozen, depth, start)[..., :PROB]
            for name in FORECASTERS}


def fit(fitting, calibration):
    train = list(make_event_rows(fitting))
    cal = list(make_event_rows(calibration))
    if not any(t[1] for t in train) or not cal:
        raise ValueError("Positive fitting events and independent calibration are needed")
    artifact = {
        "fitting_ids": [s["id"] for s in fitting], "calibration_ids": [s["id"] for s in calibration],
        "fitting_events": [int(sum(e[1] for e in train)), len(train)],
        "calibration_events": [int(sum(e[1] for e in cal)), len(cal)],
        "events": {}, "transitions": {},
    }
    for name in FEATURES:
        spec = fit_ridge([event_features(e[0], name) for e in train], [e[1] for e in train], 35)
        estimates = predict(spec, [event_features(e[0], name) for e in cal])
        # Set a common operating rule using only independently calibrated
        # verified negatives. Top-k results remain independent of this cutoff.
        negatives = estimates[np.array([x[1] == 0 for x in cal])]
        artifact["events"][name] = dict(fit=spec, threshold=float(np.quantile(negatives, .95, method="higher")))
    for name in FORECASTERS[1:]:
        x, y = transition_data(fitting, name)
        artifact["transitions"][name] = dict(fit=fit_ridge(x, y, 50), latent_limit=5.0, transitions=len(y))
    return artifact


def tv(x, y):
    return np.abs(x - y).reshape(-1, N, P).sum(-1).mean(-1) / 2


def average_precision(y, scores):
    rank = np.argsort(-np.asarray(scores), kind="stable")
    labels = np.asarray(y)[rank]
    if not labels.any():
        return None
    return float((labels.cumsum() / (np.arange(len(labels)) + 1))[labels].mean())


def summarize_events(systems, commits, artifact):
    s = [r for r in systems if r["audited"]]
    info = dict(audited_systems=len(s), windows=sum(len(r["events"]) for r in s))
    for h in EVENT_HORIZONS:
        rows = [(r, v, r["events"][v["index"]]) for r in s for v in r["audit"]]
        def measured(row):
            return row[1]["horizons"][str(h)]

        outcomes = {}
        for change, name in ((1, "repair"), (-1, "relapse"), (0, "quiet")):
            same = [r for r in rows if r[2]["change"] == change]
            opts = [measured(r) for r in same]
            outcomes[name] = dict(
                audited=len(opts), eligible=sum(x["eligible"] for x in opts),
                specificity_gate=sum(x["specific"] for x in opts),
                **{mode: sum(o["positive"][mode] for o in opts)
                   for mode in ("joint", "answers", "equation", "single")},
                raw_joint=sum(o["same_row"]["identity"] != o["same_row"]["joint"] for o in opts),
                raw_shams=[sum(o["same_row"]["identity"] != o["same_row"][k] for o in opts)
                           for k in ("sham0", "sham1")],
                joint_positive_also={k: sum(o["positive"]["joint"] and o["positive"][k] for o in opts)
                                     for k in ("answers", "equation", "single")},
            )
        methods = {}
        for name in (*FEATURES, "symbolic", "random"):
            hits = defaultdict(int)
            ap_labels, ap_score = [], []
            alarm = defaultdict(int)
            cut = artifact["events"].get(name, {}).get("threshold", np.inf)
            for r in s:
                entries = r["events"]
                scores = commits[r["id"]]["scores"][name]
                best = set(np.argsort(-np.asarray(scores), kind="stable")[:5])
                gold = {p["index"] for p in r["audit"] if p["horizons"][str(h)]["positive"]["joint"]}
                group = {c: [i for i in gold if entries[i]["change"] == c] for c in (1, -1)}
                for c, category in ((1, "repair"), (-1, "relapse")):
                    hits[category] += len(best & set(group[c]))
                    alarm[category + "_hits"] += sum(scores[i] > cut for i in group[c])
                alarm["flags"] += sum(v > cut for v in scores)
                # Compute AP over all 128 windows with complete labels for this
                # operational event; quiet edits are independently spot checked.
                ap_labels += [i in gold and entries[i]["change"] == 1 for i in range(len(entries))]
                ap_score += scores
            methods[name] = dict(hits=dict(hits), alarm=dict(alarm), nominations=5 * len(s),
                                 repair_ap=average_precision(ap_labels, ap_score))
        info[str(h)] = dict(outcomes=outcomes, methods=methods)
    # Horvitz-Thompson estimates use known random quiet-window inclusion rates.
    estimated_quiet = {
        str(h): sum(
            (v["horizons"][str(h)]["same_row"]["joint"] != v["horizons"][str(h)]["same_row"]["identity"])
            / v["probability"]
            for r in s for v in r["audit"] if r["events"][v["index"]]["change"] == 0
        )
        for h in EVENT_HORIZONS
    }
    info["quiet_joint_changes_estimated"] = estimated_quiet
    edges = [r for row in s for r in row.get("edge", [])]
    info["edge_replay"] = {}
    for h in EVENT_HORIZONS:
        for selector in ("nominated", "quiet"):
            candidates = [e for e in edges if e["horizon"] == h and e["selection"] == selector]
            subsets = ("equation_to_answer", "answer_to_equation", "both", "sham")
            info["edge_replay"][f"{h}/{selector}"] = dict(
                n=len(candidates),
                raw_changed={k: sum(e["values"][k] != e["values"]["identity"] for e in candidates) for k in subsets},
                specifically_changed={k: sum(e["values"][k] != e["values"]["identity"] and
                                             e["values"]["identity"] == e["values"]["sham"]
                                             for e in candidates) for k in subsets},
            )
    return info


def bootstrap_interval(errors, labels):
    by_group = defaultdict(list)
    for err, group in zip(errors, labels, strict=True):
        by_group[group].append(err)
    if len(by_group) < 2:
        return None
    sums = np.array([sum(v) for v in by_group.values()])
    counts = np.array([len(v) for v in by_group.values()])
    rng = np.random.default_rng(341299)
    sample = rng.integers(len(sums), size=(2000, len(sums)))
    return (100 * np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [.025, .975])).tolist()


def summarize_branches(systems, commits, artifact):
    by_method = defaultdict(list)
    basis = defaultdict(list)
    measures = defaultdict(list)
    for s in systems:
        traces = s.get("traces", [])
        if not traces:
            continue
        z = np.array([x["states"] for x in traces])
        lookup = {(r["index"], r["branch"]): i for i, r in enumerate(traces)}
        open_y = {m: np.array([commits[s["id"], r["index"], r["branch"]]["open"][m] for r in traces])
                  for m in FORECASTERS}
        fresh = forecast_all(z[:, 1], s["a"], s["b"], traces, artifact, 7, start=1)
        for i, r in enumerate(traces):
            if r["branch"] == "identity":
                continue
            reference = lookup[r["index"], "identity"]
            for t in HORIZONS:
                true = z[i, t, :PROB]
                base = z[reference, t, :PROB]
                effect = true - base
                size = tv(effect, np.zeros_like(effect))[0]
                basis[r["branch"], t].append(float(size))
                measures[r["branch"], t].append((
                    s["id"], bool(r["donor_solved"]), r["decoded"][t] == traces[reference]["decoded"][t],
                    r["decoded"][t] == s["solution"],
                ))
                for m in FORECASTERS:
                    pairs = [("open", open_y[m], t)]
                    if t > 1:
                        pairs.append(("refresh_one", fresh[m], t - 1))
                    for timing, pred, h in pairs:
                        y = pred[i, h] - pred[reference, h]
                        error = tv(y, effect)[0]
                        absolute = tv(pred[i, h], true)[0]
                        by_method[r["branch"], t, m, timing].append((size, error, absolute))
    out = {}
    for (branch, t), sizes in basis.items():
        key = f"{branch}/{t}"
        info = measures[branch, t]
        names, solved, same_answer, exact = zip(*info, strict=True)
        out[key] = dict(n=len(sizes), substantial=sum(v >= .05 for v in sizes),
                        mean_effect_points=100 * float(np.mean(sizes)), competent_donor=sum(solved),
                        same_native_as_control=sum(same_answer), correct_original_answer=sum(exact),
                        zero_effect_baseline_error_points=100 * float(np.mean(sizes)))
        for m in FORECASTERS:
            for timing in ("open", "refresh_one"):
                edges = np.asarray(by_method[branch, t, m, timing])
                if not edges.size:
                    continue
                keep = edges[:, 0] >= .05
                out[key][f"{m}/{timing}"] = dict(
                    error_points=100 * float(edges[:, 1].mean()), absolute_points=100 * float(edges[:, 2].mean()),
                    significant_error_points=100 * float(edges[keep, 1].mean()) if keep.any() else None,
                    pass_at_half_effect=int((keep & (edges[:, 1] <= edges[:, 0] / 2)).sum()),
                )
                if timing == "open" and m != "frozen_cut":
                    null = np.asarray(by_method[branch, t, "frozen_cut", timing])
                    out[key][f"{m}/{timing}"]["improvement_over_cut_95pct_points"] = bootstrap_interval(
                        null[:, 1] - edges[:, 1], names
                    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("fit")
    train.add_argument("fitting", type=Path)
    train.add_argument("calibration", type=Path)
    train.add_argument("artifact", type=Path)
    score = sub.add_parser("score")
    score.add_argument("heldout", type=Path)
    score.add_argument("artifact", type=Path)
    args = p.parse_args()
    if args.mode == "fit":
        result = fit(read_jsonl(args.fitting / "systems.jsonl"), read_jsonl(args.calibration / "systems.jsonl"))
        args.artifact.write_text(json.dumps(result, allow_nan=False) + "\n")
        return
    metadata = json.loads((args.heldout / "settings.json").read_text())
    if hashlib.sha256(args.artifact.read_bytes()).hexdigest() != metadata["observer_sha256"]:
        raise ValueError("Results do not use this frozen observer")
    systems = read_jsonl(args.heldout / "systems.jsonl")
    artifact = json.loads(args.artifact.read_text())
    event_commits = {r["id"]: r for r in read_jsonl(args.heldout / "event_commits.jsonl")}
    branch_commits = {(r["id"], r["index"], r["branch"]): r
                      for r in read_jsonl(args.heldout / "branch_commits.jsonl")}
    if set(event_commits) != {s["id"] for s in systems if s["audited"]}:
        raise ValueError("Mismatched event commits")
    if set(branch_commits) != {(s["id"], b["index"], b["branch"]) for s in systems for b in s.get("traces", [])}:
        raise ValueError("Mismatched branch commits")
    groups = defaultdict(list)
    for s in systems:
        groups[s["family"]].append(s)
    result = {}
    for name, rows in [("all", systems), *groups.items()]:
        result[name] = dict(
            n=len(rows), competent=[sum(s["competence"][t] for s in rows) for t in range(3)],
            qualified_core=sum(bool(s["core"]) and s["competence"][-1] for s in rows),
            events=summarize_events(rows, event_commits, artifact),
            branches=summarize_branches(rows, branch_commits, artifact),
        )
    (args.heldout / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
