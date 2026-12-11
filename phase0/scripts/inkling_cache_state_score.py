"""Score frozen cache policies and prospective candidate reader events."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inkling_native_ledger_score import clean_belief, discovery, gate, ordered, row_files, tv
from inkling_open_loop_score import effects, read_cases, report, scoring

BASE = 3
STEPS = 4
EVENTS = [(t, j) for t in range(STEPS) for j in range(BASE + t)]
POLICIES = ("none", "conv", "kv", "recent", "int4", "full")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def profiles(rows):
    errors, budgets = {}, {}
    for key, row in rows.items():
        q = np.array(row["outputs"])
        errors[key] = {}
        for i, (mode, schedule) in enumerate(row["labels"]):
            if schedule == 0:
                paired = np.asarray(row["references"].get(mode, {"outputs": q[:5]})["outputs"])
                reference = effects(paired[0], paired[1:5])
                errors[key][mode] = float(tv(effects(paired[0], q[i + 1 : i + 5]) - reference).max())
        budgets[key] = {m: v for m, v in row["budgets"].items()}
    states = {}
    for mode in budgets[next(iter(rows))]:
        usage = np.array([r[mode] for r in budgets.values()])
        states[mode] = float(usage[..., 0].sum() / usage[..., 1].sum())
    return errors, states


def cache_score(root, frozen):
    cal = read_cases(root / "calibrate.jsonl")
    test = read_cases(root / "test.jsonl")
    roles = {"calibrate": (cal, ("both",)), "test": (test, ("both", "crossed"))}
    for role, (rows, families) in roles.items():
        expected = {(row["history"], family) for row in frozen["plan"][role] for family in families}
        if set(rows) != expected:
            raise ValueError(f"Incomplete frozen cache cohort for {role}")
    cal_errors, state_fraction = profiles(cal)
    test_errors, _ = profiles(test)
    operating = {}
    for cutoff in frozen["floors"]:
        cost_order = sorted(POLICIES, key=state_fraction.__getitem__)
        candidates = [m for m in cost_order if all(e[m] <= cutoff for e in cal_errors.values())]
        mode = candidates[0] if candidates else "full"
        operating[str(cutoff)] = dict(
            chosen=mode,
            calibration_violations=sum(e[mode] > cutoff for e in cal_errors.values()),
            held_out={
                f: dict(
                    eligible=sum(f == g for _, g in test_errors),
                    violations=sum(e[mode] > cutoff for (_, g), e in test_errors.items() if f == g),
                    maximum=max(e[mode] for (_, g), e in test_errors.items() if f == g),
                )
                for f in roles["test"][1]
            },
        )
    names = row_files(Path("results/inkling_writer_groups"), "test_nominations")
    scores, traces = {}, []
    for mode in (*POLICIES, "recent_teacher"):
        paired = {}
        for key, row in test.items():
            i = row["labels"].index([mode, 0])
            ref = row["references"][mode]
            paired[key] = dict(
                outputs=ref["outputs"] + row["outputs"][i + 1 : i + 5],
                mass=ref["mass"],
                labels=row["labels"][:4] + row["labels"][i : i + 4],
                message_elements=row["message_elements"][:4] + row["message_elements"][i : i + 4],
            )
        raw, records = scoring(paired, names)
        for family, stats in report(raw).items():
            scores.setdefault(family, {})[mode] = stats[mode]
        traces.extend(
            dict(
                history=r["history"],
                family=r["family"],
                method=mode,
                full_effect=r["full_effect"],
                passive_source_hypotheses=r["passive_source_hypotheses"],
                forecast=r["forecasts"][mode],
            )
            for r in records
        )
    dump(
        root / "cache_summary.json",
        dict(
            controls={
                role: dict(
                    profiles=len(rows),
                    clean_writer_max_l2=max(
                        max(v)
                        for r in rows.values()
                        for k, v in r["clean_controls"].items()
                        if k != "recent_teacher"
                    ),
                    clean_duplicate_max_tv=max(r["identity"] for r in rows.values()),
                    full_writer_max_abs=max(r["full_writer_max_abs"] for r in rows.values()),
                    reference_max_layout_spread=float(
                        max(
                            tv(np.asarray(a["outputs"]) - np.asarray(r["outputs"][:5])).max()
                            for r in rows.values()
                            for a in r["references"].values()
                        )
                    ),
                )
                for role, (rows, _) in roles.items()
            },
            nominal_cache_retention=state_fraction,
            calibration=operating,
            calibration_profile_maxtv=cal_errors_to_rows(cal_errors),
            protocols=scores,
        ),
    )
    with (root / "cache_traces.jsonl").open("w") as out:
        for row in traces:
            out.write(json.dumps(row, allow_nan=False) + "\n")


def cal_errors_to_rows(errors):
    return [dict(history=w, family=f, errors=e) for (w, f), e in errors.items()]


def event_score(root, frozen):
    commits = row_files(root, "event_commits")
    audits = row_files(root, "event_test")
    if set(audits) != set(commits) or set(audits) != {n["history"] for n in frozen["plan"]["test"]}:
        raise ValueError("Incomplete prospective test cohort")
    result, trace = {}, []
    signed_prediction = {}
    response_signal = {}
    update = np.repeat([t for t, _ in EVENTS], 2)
    earlier = update < STEPS - 1
    prior = json.loads((Path("results/inkling_writer_groups") / "frozen.json").read_text())
    training = prior["pools"]["fit"]
    symbol_mean = {
        (j, symbol): np.mean([clean_belief(w[: j + 1]) for w in training if w[j] == symbol], axis=0)
        for j in {j for _, j in EVENTS}
        for symbol in "ABC"
    }
    source_tv, source_correct, source_baseline_tv = [], [], []
    for word, row in commits.items():
        for i, (_, j) in enumerate(EVENTS):
            reference = clean_belief(word[: j + 1])
            source_tv.append(float(tv(np.asarray(row["source_beliefs"][2 * i]) - reference)))
            source_baseline_tv.append(float(tv(symbol_mean[j, word[j]] - reference)))
            source_correct.append(row["names"][2 * i] == word[j])
    for floor in frozen["floors"]:
        rng = np.random.default_rng(12871)
        summary = {}
        diagnostics = response_signal[str(floor)] = Counter()
        for word, a in audits.items():
            forecasts = {k: np.asarray(v) for k, v in commits[word]["forecasts"].items()}
            truth = np.asarray(a["target"])
            if floor == frozen["floors"][0]:
                rows = np.arange(len(truth))
                for name, prediction in {**forecasts, "zero": np.zeros_like(truth)}.items():
                    err = tv(prediction - truth)
                    values = signed_prediction.setdefault(name, [])
                    values.append([err[rows, update].mean(0).tolist(), err[earlier, -1].mean(0).tolist()])
            mass = np.stack((a["mass"], a["baseline_mass"]), axis=1)
            local = np.array([tv(truth[2 * i : 2 * i + 2, t]) for i, (t, _) in enumerate(EVENTS)])
            qualifies = np.array(
                [
                    [gate(truth[2 * i + b, t], mass[2 * i + b], (0, 1), t, floor) for b in (0, 1)]
                    for i, (t, _) in enumerate(EVENTS)
                ]
            )
            native = local[..., 0] >= floor
            magnitude = np.all(local >= floor, axis=-1)
            diagnostics.update(
                native_local=int(native.sum()),
                all_readouts_local=int(magnitude.sum()),
                agreement_and_mass_local=int(qualifies.sum()),
            )
            final = np.array(
                [
                    [
                        t < STEPS - 1
                        and gate(truth[2 * i + b, -1], mass[2 * i + b], (0, 1), STEPS - 1, floor)
                        for b in (0, 1)
                    ]
                    for i, (t, _) in enumerate(EVENTS)
                ]
            )
            dominant = local[:, :, 0].argmax(1)
            ixs = np.arange(len(EVENTS))
            win = local[ixs, dominant, 0]
            lose = local[ixs, 1 - dominant, 0]
            resolved = qualifies[ixs, dominant] & (win >= 1.25 * lose) & (win - lose >= 0.5)
            source = [commits[word]["names"][2 * i] == word[j] for i, (_, j) in enumerate(EVENTS)]
            oracle = [
                tv(clean_belief(word[: BASE + t + 1]) - clean_belief(word[: BASE + t + 1], omitted=j))
                for t, j in EVENTS
            ]
            methods = {m: np.array(v).reshape(-1, 2) for m, v in commits[word]["scores"].items()}
            methods["task_filter"] = np.repeat(np.asarray(oracle)[:, None], 2, axis=1)
            methods["random"] = np.repeat(rng.random((len(EVENTS), 1)), 2, axis=1)
            for label, values in methods.items():
                forecast = forecasts.get(label, forecasts["learned"])
                s = summary.setdefault(label, dict(count=Counter(), ap=[], local_error=[], last_error=[]))
                c = s["count"]
                ranks = ordered(values.max(axis=1))
                k, ap = discovery(ranks, qualifies.any(axis=1))
                s["ap"].extend([] if ap is None else [ap])
                c.update(
                    histories=1,
                    identifiable_histories=int(ap is not None),
                    source_candidates=len(EVENTS),
                    eligible_sources=int(qualifies.any(1).sum()),
                    top5_hits=k,
                    top1_hit=int(qualifies[ranks[0]].any()),
                    identifiable_operator=int(resolved.sum()),
                    identifiable_full_trace=int((resolved & final[ixs, dominant]).sum()),
                )
                for i in np.flatnonzero(resolved & final[ixs, dominant]):
                    t, _ = EVENTS[i]
                    index = 2 * i + dominant[i]
                    exact = truth[index, [t, STEPS - 1]]
                    error = tv(forecast[index, [t, STEPS - 1]] - exact)
                    recovered = error <= 0.5 * tv(exact)
                    c.update(
                        oracle_position_operator_local=int(recovered[0].all()),
                        oracle_position_operator_final=int(recovered[1].all()),
                        oracle_position_operator_both=int(recovered.all()),
                    )
                nominated = []
                for i in ranks[:5]:
                    t, j = EVENTS[i]
                    b = int(values[i].argmax())
                    idx = 2 * i + b
                    pred = forecast[idx]
                    actual = truth[idx]
                    err = tv(pred - actual)
                    local_ok = bool(np.all(err[t] <= 0.5 * tv(actual[t])))
                    last_ok = bool(np.all(err[-1] <= 0.5 * tv(actual[-1])))
                    right_op = bool(b == dominant[i])
                    eligible_joint = bool(resolved[i] and final[i, dominant[i]])
                    joint = eligible_joint and right_op and source[i] and local_ok and last_ok
                    c.update(
                        top5_operator_comparisons=int(resolved[i]),
                        top5_correct_operator=int(resolved[i] and right_op),
                        top5_naming_comparisons=int(qualifies[i].any()),
                        top5_correct_name=int(qualifies[i].any() and source[i]),
                        top5_eligible_delayed=int(eligible_joint),
                        top5_joint=int(joint),
                        top5_slot_qualified=int(qualifies[i, b]),
                        top5_local_effect=int(qualifies[i, b] and local_ok),
                        top5_slot_delayed=int(qualifies[i, b] and final[i, b]),
                        top5_delayed_effect=int(qualifies[i, b] and final[i, b] and last_ok),
                    )
                    if qualifies[i, b]:
                        s["local_error"].append(err[t].tolist())
                        if final[i, b]:
                            s["last_error"].append(err[-1].tolist())
                    nominated.append(
                        dict(
                            update=BASE + t + 1,
                            source=j + 1,
                            name=commits[word]["names"][idx],
                            candidate_operator=("value", "exclude")[b],
                            eligible=bool(qualifies[i, b]),
                            source_label_verified=bool(source[i]),
                            dominant_response_verified=bool(resolved[i] and right_op),
                            local_effect_predicted=local_ok,
                            final_effect_predicted=last_ok and bool(final[i, b]),
                            joint=joint,
                            signed_forecast=pred.tolist(),
                            signed_measured=actual.tolist(),
                            source_belief=commits[word].get("source_beliefs", [None] * len(truth))[idx],
                        )
                    )
                if label == "learned":
                    trace.append(
                        dict(
                            history=word,
                            floor=floor,
                            clean_readouts=commits[word]["clean_readouts"],
                            top5=nominated,
                        )
                    )
        result[str(floor)] = {
            m: dict(
                **s["count"],
                mean_average_precision=float(np.mean(s["ap"])) if s["ap"] else None,
                mean_local_error=np.mean(s["local_error"], axis=0).tolist() if s["local_error"] else None,
                mean_final_error=np.mean(s["last_error"], axis=0).tolist() if s["last_error"] else None,
            )
            for m, s in summary.items()
        }
    dump(
        root / "event_summary.json",
        dict(
            duplicate_control=max(a["identity"] for a in audits.values()),
            source_probe=dict(
                candidates=len(source_correct),
                correct=sum(source_correct),
                mean_belief_tv=float(np.mean(source_tv)),
                observed_symbol_mean_belief_tv=float(np.mean(source_baseline_tv)),
            ),
            signed_tv_on_all_candidates={
                name: dict(
                    mean_local_tv=np.mean(values, axis=0)[0].tolist(),
                    mean_final_tv=np.mean(values, axis=0)[1].tolist(),
                )
                for name, values in signed_prediction.items()
            },
            response_signal=response_signal,
            thresholds=result,
        ),
    )
    with (root / "event_traces.jsonl").open("w") as out:
        for row in trace:
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("experiment", choices=("cache", "events"))
    a = p.parse_args()
    cfg = json.loads((a.root / "frozen.json").read_text())
    (cache_score if a.experiment == "cache" else event_score)(a.root, cfg)
