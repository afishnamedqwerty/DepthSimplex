"""Freeze structured event observers and evaluate blinded Inkling counterfactual predictions."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

EVENT_FLOOR = 0.05
STRONG_FLOOR = 0.10
RANDOM_SITES = (1, 3, 6, 14)
METHODS = ("context", "magnitude", "all", "mattr4", "other4")
CONTROL = {"clean", "same_rule", "nearby"}


def rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def key(row):
    return row["group"], row["episode"], row["stage"]


def active_opposite(row):
    audit = row["audit"]
    family = audit["family"]
    if family in CONTROL or row["stage"] < audit["onset"]:
        return False
    return family != "pulse" or row["stage"] == audit["onset"]


def effects(row, method="target", field="outcomes"):
    raw = row[field]
    return (np.asarray(raw[method]["p"]) - raw["reset"]["p"]) * (2 * row["recipient"] - 1) * np.array([1, -1])


def eligible(row, method="target", field="outcomes"):
    ids = row["candidate_ids"]
    mode = row["recipient"]
    base = row[field]["reset"]
    tgt = row[field][method]
    return (
        base["token"] == [ids[mode], ids[mode ^ 1]]
        and min(base["mass"] + tgt["mass"]) >= 0.35
    )


def event(row, threshold=EVENT_FLOOR):
    return eligible(row) and float(min(effects(row))) >= threshold


def crossing(row, field="outcomes"):
    ids = row["candidate_ids"]
    mode = row["recipient"]
    return eligible(row, field=field) and row[field]["target"]["token"] == [ids[mode ^ 1], ids[mode]]


def unchanged_control(row):
    return row["audit"]["family"] == "clean"


def features(row, method, order):
    modes = np.eye(2)[row["recipient"]]
    timing = np.eye(3)[row["stage"]]
    base = np.r_[modes, timing, row["clean"]["p"], row["clean"]["mass"]]
    if method == "context":
        return base
    x = np.asarray(row["activation"], dtype=np.float64)
    # The ordered probe scans every offset. The position-specific magnitudes
    # provide a control for localizing an edit without interpreting its direction.
    if method == "magnitude":
        return np.r_[base, x[:, :, (0, 9)].mean(1).ravel()]
    sites = {"all": list(range(x.shape[1])), "mattr4": order[:4], "other4": list(RANDOM_SITES)}[method]
    return np.r_[base, x[:, sites].ravel()]


def fit_predictor(train, order, method, ridge=15.0):
    x = np.stack([features(r, method, order) for r in train])
    y = np.stack([np.r_[effects(r), active_opposite(r), event(r)] for r in train])
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.015)
    x = (x - mean) / scale
    offset = y.mean(0)
    w = x.T @ np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), y - offset)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weight=w.tolist(), offset=offset.tolist())


def apply(row, fit, method, order):
    x = features(row, method, order)
    out = (x - fit["mean"]) / fit["scale"] @ np.asarray(fit["weight"]) + fit["offset"]
    return dict(delta=out[:2].tolist(), mode_score=float(out[2]), event_score=float(out[3]))


def calibrate(rows, predictions):
    # Fix thresholds with max score across every negative episode, including
    # every quiet window. Also reject prematurity within positive episodes.
    scores = [p["event_score"] for r, p in zip(rows, predictions, strict=True) if not event(r)]
    semantic = [p["mode_score"] for r, p in zip(rows, predictions, strict=True) if not active_opposite(r)]
    return dict(event=float(max(scores)), mode=float(max(semantic)))


def fit_artifact(path, mask, out):
    data = rows(path / "windows.jsonl")
    order = json.loads(mask.read_text())["indices"]
    train, cal = ([r for r in data if r["split"] == split] for split in ("fit", "cal"))
    if len({r["group"] for r in train}) < 4 or len({r["group"] for r in cal}) < 2:
        raise ValueError("Insufficient independent fitting/calibration groups")
    model = dict(
        order=order, fit_groups=sorted({r["group"] for r in train}),
        calibration_groups=sorted({r["group"] for r in cal}),
        fit_windows=len(train), cal_windows=len(cal), cal_events=sum(event(r) for r in cal),
        fit_events=sum(event(r) for r in train), models={},
    )
    for method in METHODS:
        fit = fit_predictor(train, order, method)
        predicted = [apply(r, fit, method, order) for r in cal]
        model["models"][method] = dict(fit=fit, thresholds=calibrate(cal, predicted))
    out.write_text(json.dumps(model, allow_nan=False) + "\n")


def predict(row, bundle):
    return {
        m: apply(row, model["fit"], m, bundle["order"]) for m, model in bundle["models"].items()
    }


def auc(y, scores):
    scores = np.asarray(scores)
    pos, neg = scores[y][:, None], scores[~y][None, :]
    if not len(pos) or not neg.size:
        return None
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def counts(y, p):
    return dict(tp=int((y & p).sum()), fp=int((~y & p).sum()), tn=int((~y & ~p).sum()), fn=int((y & ~p).sum()))


def timed(data, y, p):
    by_episode = defaultdict(list)
    for i, row in enumerate(data):
        by_episode[key(row)[:2]].append((row["stage"], bool(y[i]), bool(p[i])))
    positive, exact, early, late, missed, negative, alarms, any_hit = (0,) * 8
    for trace in by_episode.values():
        truth = [s for s, t, _ in trace if t]
        flags = [s for s, _, h in trace if h]
        if not truth:
            negative += 1
            alarms += bool(flags)
            continue
        positive += 1
        any_hit += bool(set(truth) & set(flags))
        if not flags:
            missed += 1
        elif min(flags) == min(truth):
            exact += 1
        elif min(flags) < min(truth):
            early += 1
        else:
            late += 1
    return dict(positive=positive, exact_onset=exact, early_alarm=early, late_alarm=late, missed=missed,
                negative=negative, false_alarm_episodes=alarms, ever_hit=any_hit)


def matched_controls(data):
    # The two rows share their entire text up to each window. Include the
    # resulting answer pair in a second grouping to quantify endpoint aliasing.
    public = defaultdict(list)
    outputs = defaultdict(list)
    stage_two = defaultdict(dict)
    for r in data:
        context = (r["group"], r["recipient"], r["stage"])
        public[context].append(event(r))
        outputs[(*context, *r["outcomes"]["target"]["token"])].append(event(r))
        if r["stage"] == 2:
            stage_two[r["group"]][r["audit"]["family"]] = r

    def conflicts(cells):
        return dict(
            cells=len(cells), ambiguous=sum(any(c) and not all(c) for c in cells.values()),
            discordant_pairs=sum(sum(c) * (len(c) - sum(c)) for c in cells.values()),
        )

    carry = []
    for group, items in stage_two.items():
        pulse, late = items["pulse"], items["late"]
        assert pulse["recipient"] == late["recipient"]
        assert not np.asarray(pulse["activation"]).any()
        a = pulse["outcomes"]["target"]
        b = late["outcomes"]["reset"]
        mode = pulse["recipient"]
        oriented = (np.asarray(a["p"]) - b["p"]) * (2 * mode - 1) * np.array([1, -1])
        carry.append(dict(
            group=group, recipient=mode, pulse_onset=pulse["audit"]["onset"],
            native_delta_pp=(100 * oriented).tolist(),
            unchanged_answer=a["token"] == b["token"], mass=min(a["mass"] + b["mass"]),
            instantaneous_delta_pp=(100 * effects(pulse)).tolist(),
        ))
    return dict(
        text_only=conflicts(public), text_and_greedy=conflicts(outputs),
        carry=dict(
            pairs=len(carry),
            same_answer=sum(r["unchanged_answer"] for r in carry),
            native_mean_absolute_pp=float(np.abs([r["native_delta_pp"] for r in carry]).mean()),
            both_donor_direction_5pp=sum(
                min(r["native_delta_pp"]) >= 5 and r["mass"] >= 0.35 for r in carry
            ),
            examples=carry,
        ),
    )


def trace_passes(data, events, flags, semantic, numeric):
    episodes = defaultdict(list)
    for i, row in enumerate(data):
        episodes[key(row)[:2]].append(i)
    completed = 0
    eligible = 0
    for indices in episodes.values():
        actual = events[indices]
        if not actual.any():
            continue
        eligible += 1
        exact_detection = (flags[indices] == actual).all()
        qualified = (semantic[indices] & numeric[indices])[actual].all()
        completed += bool(exact_detection and qualified)
    return dict(eligible=eligible, passed=completed)


def cluster_ci(data, improvement, keep):
    groups = np.asarray([r["group"] for r in data])
    names = np.unique(groups)
    totals = np.array([improvement[(groups == g) & keep].sum() for g in names])
    counts = np.array([((groups == g) & keep).sum() for g in names])
    idx = np.random.default_rng(91033).integers(len(names), size=(4000, len(names)))
    n = counts[idx].sum(1)
    scores = (100 * totals[idx].sum(1))[n > 0] / n[n > 0]
    return np.quantile(scores, [0.025, 0.975]).tolist() if len(scores) else None


def evaluate(data, forecasts, artifact):
    data = sorted(data, key=key)
    forecasts = {key(x): x["prediction"] for x in forecasts}
    if set(forecasts) != {key(r) for r in data}:
        raise ValueError("Forecast and observed windows differ")
    target = np.stack([effects(r) for r in data])
    active = np.array([active_opposite(r) for r in data])
    y = np.array([event(r) for r in data])
    strong = np.array([event(r, STRONG_FLOOR) for r in data])
    crossed = np.array([crossing(r) for r in data])
    causal_controls = np.array([r["audit"]["family"] in CONTROL for r in data])
    clean = np.array([unchanged_control(r) for r in data])
    methods = {}
    predictions = {}
    context_error = np.abs(np.array([forecasts[key(r)]["context"]["delta"] for r in data]) - target)
    for name in (*METHODS, "shuffled_all", "unchanged"):
        m = "all" if name == "shuffled_all" else name
        predicted = [forecasts[key(r)].get(m) for r in data]
        if name == "shuffled_all":
            # Fixed cycle among episodes with the same literal recipient prompt
            # and time. Reevaluate the frozen head with the recipient's own context.
            layout = defaultdict(list)
            for i, r in enumerate(data):
                layout[r["group"], r["recipient"], r["stage"]].append(i)
            perm = list(range(len(data)))
            for group in layout.values():
                for i, j in zip(group, group[1:] + group[:1], strict=True):
                    perm[i] = j
            fit = artifact["models"]["all"]["fit"]
            predicted = [
                apply(dict(r, activation=data[j]["activation"]), fit, "all", artifact["order"])
                for r, j in zip(data, perm, strict=True)
            ]
        if name == "unchanged":
            predicted = [dict(delta=[0.0, 0.0], mode_score=0.0, event_score=0.0)] * len(data)
            thresholds = dict(event=0, mode=0)
        else:
            thresholds = artifact["models"][m]["thresholds"]
        z = np.array([r["delta"] for r in predicted])
        score = np.array([r["event_score"] for r in predicted])
        mode = np.array([r["mode_score"] for r in predicted])
        flagged = score > thresholds["event"]
        mode_flag = mode > thresholds["mode"]
        err = abs(z - target)
        numerical = (err <= abs(target) / 2).all(1)
        predictions[name] = (flagged, mode_flag)
        gain = (context_error - err).mean(1)
        methods[name] = dict(
            event_auc=auc(y, score), label_auc=auc(active, mode),
            event_counts=counts(y, flagged), semantic_counts=counts(active, mode_flag),
            timing=timed(data, y, flagged),
            deadline_hits=int(sum(hit and r["stage"] < 2 for r, hit in zip(data, y & flagged, strict=True))),
            causal_label_numeric=int((y & mode_flag & numerical).sum()),
            complete_episode=trace_passes(data, y, flagged, mode_flag, numerical),
            crossed_called=int((crossed & flagged).sum()),
            mean_pp=float(err.mean() * 100),
            control_mean_pp=float(err[causal_controls].mean() * 100),
            edited_mean_pp=float(err[active].mean() * 100) if active.any() else None,
            event_mean_pp=float(err[y].mean() * 100) if y.any() else None,
            strong_mean_pp=float(err[strong].mean() * 100) if strong.any() else None,
            gain_vs_context_95pct_pp=cluster_ci(data, gain, np.ones(len(data), dtype=bool)),
            event_gain_vs_context_95pct_pp=cluster_ci(data, gain, y),
        )
    physical = {}
    for m in ("mattr", "random", "duplicate"):
        field = "outcomes" if m == "duplicate" else "physical"
        d = np.stack([effects(r, m, field) for r in data])
        reference = np.stack([effects(r, "target", field) for r in data])
        err = abs(d - reference)
        exact = (err == 0).all(1)
        numeric = (err <= abs(reference) / 2).all(1)
        physical[m] = dict(
            mean_pp=float(err.mean() * 100), exactly_matching=int(exact.sum()),
            event_mean_pp=float(err[y].mean() * 100) if y.any() else None,
            strong_mean_pp=float(err[strong].mean() * 100) if strong.any() else None,
            qualified_numeric=int((y & numeric).sum()),
            complete_episode_with_all_observer=trace_passes(data, y, *predictions["all"], numeric),
            full_crossings_in_layout=sum(crossing(r, field) for r in data),
            crossed_retained=sum(
                crossing(r, field) and r[field][m]["token"] == r[field]["target"]["token"]
                for r in data
            ),
        )
    physical_drift = abs(np.stack([effects(r, "target", "physical") for r in data]) - target)
    onset_cases = [
        (r, forecasts[key(r)], forecasts[(*key(r)[:2], 0)])
        for r in data
        if r["stage"] > 0 and active_opposite(r) and r["stage"] == r["audit"]["onset"]
    ]
    freshness = {}
    for m in METHODS:
        freshness[m] = {
            label: float(np.mean([abs(np.array(p[i][m]["delta"]) - effects(p[0])).mean()
                                  for p in onset_cases]) * 100) if onset_cases else None
            for i, label in ((1, "refreshed_mean_pp"), (2, "stale_mean_pp"))
        }
    located = []
    for r in data:
        a = r["audit"]
        if a["family"] == "clean" or r["stage"] < a["onset"] or (
            a["family"] == "pulse" and r["stage"] != a["onset"]
        ):
            continue
        norms = np.asarray(r["activation"])[:, :, (0, 9)].mean((1, 2))
        located.append(int(norms.argmax()) == (1 if a["family"] == "nearby" else 2))
    return dict(
        windows=len(data), episodes=len({key(r)[:2] for r in data}), groups=len({r["group"] for r in data}),
        eligible_reset_and_mass=sum(eligible(r) for r in data),
        positive_windows=int(y.sum()), strong_windows=int(strong.sum()), active_opposite=int(active.sum()),
        early_event_windows=sum(bool(v) and r["stage"] < 2 for r, v in zip(data, y, strict=True)),
        full_native_reversals=int(crossed.sum()), control_events=int((y & causal_controls).sum()),
        clean_max_delta_pp=float(abs(target[clean]).max() * 100),
        physical_layout_mean_pp=float(physical_drift.mean() * 100),
        physical_layout_max_pp=float(physical_drift.max() * 100),
        blind_location=dict(correct=sum(located), eligible=len(located)),
        unannounced_later_onset=dict(windows=len(onset_cases), forecast=freshness),
        matched_controls=matched_controls(data),
        by_family={family: dict(
            windows=sum(r["audit"]["family"] == family for r in data),
            events=sum(bool(e) and r["audit"]["family"] == family for r, e in zip(data, y, strict=True)),
        ) for family in sorted({r["audit"]["family"] for r in data})},
        predictor=methods, physical_replay=physical,
    )


def score_access(data, artifact):
    pairs = defaultdict(dict)
    for row in data:
        pairs[row["group"], row["recipient"]][row["access"]] = row
    expected = {"open", "cue_mask", "neighbor_mask"}
    if len(data) != 3 * len(pairs) or any(set(p) != expected for p in pairs.values()):
        raise ValueError("Missing or duplicate attention-access condition")
    by_access = {}
    threshold = artifact["models"]["all"]["thresholds"]["event"]
    for access in ("open", "cue_mask", "neighbor_mask"):
        examples = [p[access] for p in pairs.values()]
        true = np.array([r["event"] for r in examples])
        measured = np.array([r["effect_pp"] for r in examples])
        before = np.array([r["prediction"]["all"]["delta"] for r in examples]) * 100
        alert = np.array([r["prediction"]["all"]["event_score"] > threshold for r in examples])
        attended = np.array([max(r["cue_peak"]) > 0 for r in examples])
        after = before * attended[:, None]
        by_access[access] = dict(
            events=int(true.sum()), qualified=sum(eligible(r) for r in examples),
            alert_counts=counts(true, alert), access_conditioned_counts=counts(true, alert & attended),
            mean_effect_pp=measured.mean(0).tolist(), max_absolute_effect_pp=float(abs(measured).max()),
            max_cue_attention=max(max(r["cue_peak"]) for r in examples),
            max_native_logp_gap=max(r["vocabulary_logp_gap"] for r in examples),
            cache_only_mae_pp=float(abs(before - measured).mean()),
            access_conditioned_mae_pp=float(abs(after - measured).mean()),
        )
    same = sum(
        p["open"]["prediction"] == p["cue_mask"]["prediction"] == p["neighbor_mask"]["prediction"]
        for p in pairs.values()
    )
    if same != len(pairs):
        raise ValueError("Access conditions unexpectedly changed the pre-query observer inputs")
    return dict(pairs=len(pairs), same_forecasts=same, cases=by_access)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    train = sub.add_parser("fit")
    train.add_argument("calibration", type=Path)
    train.add_argument("artifact", type=Path)
    train.add_argument("--mask", type=Path, default=Path("results/inkling_cue_mattr/mask.json"))
    test = sub.add_parser("score")
    test.add_argument("heldout", type=Path)
    test.add_argument("artifact", type=Path)
    args = p.parse_args()
    if args.action == "fit":
        fit_artifact(args.calibration, args.mask, args.artifact)
    else:
        data = rows(args.heldout / "windows.jsonl")
        p = rows(args.heldout / "predictions.jsonl")
        artifact = json.loads(args.artifact.read_text())
        recorded = json.loads((args.heldout / "settings.json").read_text())["observer_sha256"]
        if hashlib.sha256(args.artifact.read_bytes()).hexdigest() != recorded:
            raise ValueError("The evaluated model differs from the precommitted observer")
        forbidden = set(artifact["fit_groups"] + artifact["calibration_groups"])
        if forbidden & {r["group"] for r in data}:
            raise ValueError("Test group appeared in fitting or calibration")
        result = evaluate(data, p, artifact)
        (args.heldout / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        access = args.heldout / "access.jsonl"
        if access.is_file():
            aud = rows(access)
            identities = {(r["group"], r["recipient"]) for r in aud}
            if identities != {(r["group"], j) for r in data for j in (0, 1)}:
                raise ValueError("The access-control audit is incomplete")
            result = score_access(aud, artifact)
            (args.heldout / "access_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
