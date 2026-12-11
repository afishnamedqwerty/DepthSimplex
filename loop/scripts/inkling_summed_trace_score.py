"""Score fresh suffix counterfactuals and the independent Mess3 evidence readout."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_summed_trace import CONTRASTS, MINIMUM, PATHS, SCAN, SCHEDULES
from inkling_transition_cases import MESS3
from phase0.processes.filter import futures, run_filter

ROLE = {name: i for i, name in enumerate(SCHEDULES)}
REPLAY = ("ordered", "persistent", "mosaic", "complement")


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def magnitude(diff):
    return np.abs(diff).reshape(*diff.shape[:-1], 2, 3).sum(-1) / 2


def endpoint_qualification(target, aux, mass, main, other, minimum):
    first, second = ROLE[main], ROLE[other]
    y = target[first] - target[second]
    v = aux[first] - aux[second]
    vn = np.linalg.norm(v, axis=-1)
    yn = np.linalg.norm(y[..., 3:], axis=-1)
    agree = (v * y[..., 3:]).sum(-1) / np.maximum(vn * yn, 1e-10)
    discrepancy = np.abs(v - y[..., 3:]).sum(-1) / 2
    return ((magnitude(y) >= minimum).all(-1) & (np.abs(v).sum(-1) / 2 >= minimum)
            & (agree >= .7) & (discrepancy <= .04) & (np.minimum(mass[first], mass[second]) >= .35))


def chart_scores(records):
    output = {}
    for method in records[0]["charts"]:
        counts = Counter()
        belief_errors = defaultdict(list)
        for e in records:
            chart = e["charts"][method]
            for i, name in enumerate(SCAN[:4]):
                positions = [row["nearest_prefix"][i] for row in chart]
                true = [row["true_prefix"][i] for row in chart]
                symbols = [row["symbol"][i] for row in chart]
                true_symbols = [u[-1] for u in true]
                field = "source" if name in ("first", "second") else name
                counts[field, "count"] += 1
                counts[field, "whole_history"] += positions[-1] == true[-1]
                counts[field, "all_position_prefixes"] += positions == true
                counts[field, "all_symbols"] += symbols == true_symbols
                for t, row in enumerate(chart):
                    counts[field, f"symbol_{t + 1}"] += symbols[t] == true_symbols[t]
                    counts[field, f"prefix_{t + 1}"] += positions[t] == true[t]
                    p, q = np.array(row["estimated_belief"][i]), np.array(row["true_belief"][i])
                    belief_errors[field, t + 1].append(100 * np.abs(p - q).sum() / 2)
            for i, mode in ((0, "home"), (1, "source"), (2, "source"), (3, "mosaic"), (4, "complement")):
                candidate = [row["nearest_prefix"][i] for row in chart]
                counts[mode, "position_disagreement"] += any(not candidate[t + 1].startswith(candidate[t]) for t in (0, 1))
                if mode == "complement":
                    counts[mode, "count"] += 1
        output[method] = {name: {**{k: v for (a, k), v in counts.items() if a == name},
                                 **{f"mean_tv_{t}": float(np.mean(v))
                                    for (a, t), v in belief_errors.items() if a == name}}
                          for name in ("home", "source", "mosaic", "complement")}
    return output


def source_status(chart):
    outcomes = []
    for lane in (1, 2):
        truth = [r["true_prefix"][lane] for r in chart]
        prefixes = [r["nearest_prefix"][lane] for r in chart]
        symbols = "".join(r["symbol"][lane] for r in chart)
        outcomes.append(dict(true=truth[-1], symbols=symbols, nearest=prefixes,
                             symbols_correct=symbols == truth[-1], chart_correct=prefixes == truth))
    return outcomes


def filter_only(receiver, sources):
    """Use an exact HMM on the locally named source and given suffix at each cut."""
    result = np.zeros((2, len(SCHEDULES), len(PATHS), 6))
    names = [receiver[:3], *sources]
    for j, (label, schedule) in enumerate(SCHEDULES.items()):
        if label in ("mosaic", "complement"):
            continue
        for t, source in enumerate(schedule):
            strings = [names[source] + receiver[-1] + path[:t + 1] for path in PATHS]
            indices = np.array([["ABC".index(c) for c in s] for s in strings])
            p = run_filter(MESS3, indices)["b"][:, -1]
            result[t, j] = np.concatenate((futures(MESS3, p, 1), p), axis=1)
    return result


def score(records, measured):
    entries = Counter()
    errors = defaultdict(list)
    examples, traces = defaultdict(list), []
    for pre, post in zip(records, measured, strict=True):
        assert pre["id"] == post["id"]
        y = np.asarray([n["endpoints"] for n in post["targets"]])
        primary = np.asarray([n["primary_posterior"] for n in post["targets"]])
        masses = np.asarray([n["raw_candidate_mass"] for n in post["targets"]])
        predictions = {k: np.array(x) for k, x in pre["forecasts"].items()}
        source = {m: source_status(chart) for m, chart in pre["charts"].items()}
        target_gates = np.asarray([n["eligible"] for n in post["targets"]])
        for label, src, field in (("exact_filter", "direct", "true"), ("decoded_filter", "rank12", "symbols")):
            source[label] = source[src]
            predictions[label] = filter_only(pre["receiver"], [x[field] for x in source[label]])
        for g, cutoff in enumerate(MINIMUM):
            key = f"{100 * cutoff:.1f}"
            for mode in REPLAY:
                valid = target_gates[:, ROLE[mode], :, g]
                for name, forecast in predictions.items():
                    if mode in ("mosaic", "complement") and name.endswith("_filter"):
                        continue
                    z = forecast[:, ROLE[mode]] - forecast[:, ROLE["identity"]]
                    actual = y[:, ROLE[mode]] - y[:, ROLE["identity"]]
                    error = magnitude(z - actual)
                    size = magnitude(actual)
                    ok = (error <= size / 2).all(-1)
                    entries[key, mode, name, "both_eligible"] += int(valid.all(0).sum())
                    entries[key, mode, name, "both_pass"] += int((valid & ok).all(0).sum())
                    for j in range(2):
                        entries[key, mode, name, f"stage{j + 1}_pass"] += int((valid & ok)[j].sum())
                        entries[key, mode, name, f"stage{j + 1}_eligible"] += int(valid[j].sum())
                    if name in ("rank12", "head") and g == 0:
                        for j in np.flatnonzero((ok & valid).all(0)):
                            examples[mode].append(dict(method=name, id=pre["receiver"], path=PATHS[j],
                                measured=(100 * size[:, j]).tolist(), error=(100 * error[:, j]).tolist()))
                    if g == 0:
                        errors[mode, name].extend((100 * error).tolist())
            comparisons = [endpoint_qualification(y[1], primary[1], masses[1], "ordered", other, cutoff)
                           for other in CONTRASTS.values()]
            substantial = np.stack(comparisons)
            eligible = substantial.sum(0) >= 2
            for name, forecast in predictions.items():
                passed = []
                for i, (label, other) in enumerate(CONTRASTS.items()):
                    actual = y[1, ROLE["ordered"]] - y[1, ROLE[other]]
                    pred = forecast[1, ROLE["ordered"]] - forecast[1, ROLE[other]]
                    error = magnitude(pred - actual)
                    good = (error <= magnitude(actual) / 2).all(-1)
                    entries[key, label, name, "eligible"] += int(substantial[i].sum())
                    entries[key, label, name, "passed"] += int((substantial[i] & good).sum())
                    if g == 0:
                        errors[label, name].extend((100 * error).tolist())
                    passed.append(good)
                ok = (np.stack(passed) | ~substantial).all(0)
                entries[key, "composition", name, "eligible"] += int(eligible.sum())
                entries[key, "composition", name, "passed"] += int((eligible & ok).sum())
                entries[key, "composition", name, "systems_eligible"] += bool(eligible.any())
                entries[key, "composition", name, "systems_passed"] += bool((eligible & ok).any())
                symbols = all(r["symbols_correct"] for r in source[name])
                chart = all(r["chart_correct"] for r in source[name])
                entries[key, "composition", name, "both_source_symbol_traces"] += int((eligible & ok).sum()) * symbols
                entries[key, "composition", name, "both_source_geometric_traces"] += int((eligible & ok).sum()) * chart
                if g == 0:
                    offsets = np.stack(passed, 1)
                    for j in np.flatnonzero(eligible):
                        traces.append(dict(
                            receiver=pre["receiver"], fold=pre["fold"], path=PATHS[j], method=name,
                            source=source[name], substantial=dict(zip(CONTRASTS, substantial[:, j].tolist(), strict=True)),
                            within_tolerance=dict(zip(CONTRASTS, offsets[j].tolist(), strict=True)),
                            numerical_pass=bool(ok[j]), labelled_pass=bool(ok[j]) and symbols,
                            predicted={k: forecast[:, v, j].tolist() for k, v in ROLE.items()},
                            measured={k: y[:, v, j].tolist() for k, v in ROLE.items()},
                        ))
    totals = {}
    for (gate, episode, method, metric), value in entries.items():
        totals.setdefault(gate, {}).setdefault(episode, {}).setdefault(method, {})[metric] = value
    means = {mode: {m: np.asarray(v).reshape(-1, 2).mean(0).tolist()
                    for (key, m), v in errors.items() if key == mode} for mode in (*REPLAY, *CONTRASTS)}
    return dict(thresholds=totals, mean_error_points=means, worked=examples), traces


def diagnostics(records):
    cond = []
    residuals, payloads = defaultdict(list), defaultdict(list)
    for result in records:
        for site in result["sensors"].values():
            cond.extend(site["condition"])
            for name, errors in site["residual"].items():
                for key, idx in (("source", [1, 2]), ("mosaic", [3]), ("complement", [4])):
                    residuals[name, key].extend(errors[j] for j in idx)
            for name, errors in site["relative_payload_error"].items():
                for key, idx in (("source", [1, 2]), ("mosaic", [3]), ("complement", [4])):
                    payloads[name, key].extend(errors[j] for j in idx)
    def quantiles(store):
        return {f"{m}/{k}": np.quantile(v, [.1, .5, .9]).tolist() for (m, k), v in store.items()}
    return dict(head_condition_number=np.quantile(cond, [.1, .5, .9, 1]).tolist(),
                projected_residual=quantiles(residuals), relative_payload_error=quantiles(payloads))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--additional-query", type=Path)
    args = p.parse_args()
    records = read(args.out / "commitments.jsonl")
    measured = read(args.out / "measurements.jsonl")
    suffix = ""
    if args.additional_query is not None:
        suffix = "_augmented"
        extra = read(args.additional_query / "semantics.jsonl")
        for a, b in zip(records, extra, strict=True):
            assert a["id"] == b["id"]
            for m, forecast in b["forecasts"].items():
                a["forecasts"][m] = forecast
                a["charts"][m] = b["evidence"][m]["baseline"]
    controls, traces = score(records, measured)
    summary = dict(n=len(records), n_paths=len(PATHS), controlled=controls,
                   evidence=chart_scores(records), diagnostics=diagnostics(records))
    (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (args.out / f"structured_traces{suffix}.jsonl").open("w") as file:
        for r in traces:
            file.write(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
