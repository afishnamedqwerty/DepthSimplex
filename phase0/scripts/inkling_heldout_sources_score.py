"""Score source recovery, rejection, and held-out physical replay by branch and receiver."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

CONTROL = {"identity", "identity_repeat"}
OOD = {"complement", "mosaic"}


def accepted(read, maximum, ratio):
    residual = read.get("geometric_residual", read["residual"])
    return residual <= maximum and read["ratio"] <= ratio


def mean_errors(rows, method):
    if not rows:
        return None
    return (100 * np.asarray([r["error"][method] for r in rows]).mean(0)).tolist()


def auc(clean, anomalous):
    if not clean or not anomalous:
        return None
    b = np.asarray(anomalous)[:, None]
    a = np.asarray(clean)[None, :]
    return float((b > a).mean() + 0.5 * (b == a).mean())


def success(trace, method, maximum, ratio, timing):
    errors = [r["error"][f"{method}.{'refresh' if i == 0 else timing}"] for i, r in enumerate(trace)]
    if method.endswith("true_label"):
        labels = True
    else:
        reads = [r["read"][method] for r in trace]
        if timing == "open":
            second = trace[1]["receiver"][:3] if trace[1]["mode"] == "carry" else reads[0]["code"]
            labels = (
                reads[0]["code"] == trace[0]["source"] and second == trace[1]["source"]
                and accepted(reads[0], maximum, ratio)
            )
        else:
            labels = all(
                a["code"] == r["source"] and accepted(a, maximum, ratio) for a, r in zip(reads, trace, strict=True)
            )
    return bool(labels and (np.asarray(errors) <= 0.5 * np.asarray([r["effect_tv"] for r in trace])).all())


def summarize(records):
    active = [
        r for r in records if r["in_family"] and r["mode"] not in CONTROL and r["source"] != r["receiver"][:3]
    ]
    grouped = defaultdict(list)
    for r in records:
        if r["mode"] not in CONTROL | OOD:
            grouped[r["receiver"], r["path"], r["mode"]].append(r)
    traces = [sorted(trace, key=lambda r: r["stage"]) for trace in grouped.values()]
    if not all([r["stage"] for r in trace] == [1, 2] for trace in traces):
        raise ValueError("Incomplete trace")
    result = dict(
        endpoints=len(records), recipients=len({r["receiver"] for r in records}),
        held_out_edit_endpoints=len(active), held_out_distinct_sources=len({r["source"] for r in active}),
        same_greedy_final=sum(trace[1]["native_same"] for trace in traces), traces=len(traces),
        by_method={}, eligible={},
    )
    for m in records[0]["read"]:
        a = [r["read"][m] for r in active]
        known = [r["read"][m] for r in records if r["mode"] == "identity"]
        score = lambda entry: entry.get("geometric_residual", entry["residual"])
        result["by_method"][m] = dict(
            forced_correct=sum(v["code"] == r["source"] for v, r in zip(a, active, strict=True)),
            forced_by_position=[
                sum(v["code"][i] == r["source"][i] for v, r in zip(a, active, strict=True)) for i in range(3)
            ],
            heldout_mean_refreshed_error_tv_points=mean_errors(active, f"{m}.refresh"),
            fixed_gate_table={
                str(x): dict(
                    heldout_accepted=sum(accepted(v, x, 0.4) for v in a),
                    heldout_correct_accepted=sum(accepted(v, x, 0.4) and v["code"] == r["source"]
                                                 for v, r in zip(a, active, strict=True)),
                    identity_accepted=sum(accepted(v, x, 0.4) for v in known),
                    ood_accepted={
                        mode: sum(accepted(r["read"][m], x, 0.4) for r in records if r["mode"] == mode)
                        for mode in sorted(OOD)
                    },
                )
                for x in (0.02, 0.05, 0.1, 0.2)
            },
            residual_ood_auc={
                mode: auc([score(v) for v in a], [score(r["read"][m]) for r in records if r["mode"] == mode])
                for mode in sorted(OOD)
            },
        )
    for gate_index, floor in enumerate(("0.5", "1.5")):
        result["eligible"][floor] = {}
        for mode in ("persistent", "carry", "switch"):
            qualifying = [p for p in traces if p[0]["mode"] == mode and all(r["eligible"][gate_index] for r in p)]
            result["eligible"][floor][mode] = dict(
                count=len(qualifying),
                recipients=len({p[0]["receiver"] for p in qualifying}),
                by_method={
                    m: {
                        t: {
                            "forced": sum(success(p, m, np.inf, np.inf, t) for p in qualifying),
                            "original_gate": sum(success(p, m, 0.02, 0.4, t) for p in qualifying),
                        }
                        for t in (("refresh",) if m.endswith("true_label") else ("open", "refresh"))
                    }
                    for m in (*records[0]["read"], "joint_true_label", "exact_true_label")
                },
            )
    result["payload_ceiling"] = {
        m: {
            "mean_error_tv_points": mean_errors(active, f"{m}.refresh"),
            "max_error_tv_points": (100 * np.asarray([r["error"][f"{m}.refresh"] for r in active]).max(0)).tolist(),
        }
        for m in ("joint_true_label", "exact_true_label")
    }
    result["heldout_by_stage"] = {
        str(t): {m: mean_errors([r for r in active if r["stage"] == t], f"{m}.refresh") for m in records[0]["read"]}
        for t in (1, 2)
    }
    result["site_diagnostics"] = {
        "mosaic_passes_first_exact_gate": sum(
            r["diagnostic"]["first_exact"] < 0.02 for r in records if r["mode"] == "mosaic"
        ),
        "ood_count_per_family": {mode: sum(r["mode"] == mode for r in records) for mode in sorted(OOD)},
    }
    return result


def inversion_summary(records):
    categories = {
        "all": records,
        "natural_edit": [r for r in records if r["mode"] not in CONTROL | OOD],
        **{mode: [r for r in records if r["mode"] == mode] for mode in sorted(OOD)},
    }
    result = {}
    for name, rows in categories.items():
        branches = defaultdict(list)
        for row in rows:
            branches[row["receiver"], row["path"], row["mode"]].append(row)
        if any(sorted(r["stage"] for r in pair) != [1, 2] for pair in branches.values()):
            raise ValueError("Incomplete inversion trace")
        methods = rows[0]["errors"]
        summary = {"endpoints": len(rows), "recipients": len({r["receiver"] for r in rows})}
        for metric in ("inverse_value_error", "inverse_write_error"):
            # Columns compare the full-precision observation and its BF16 round-trip.
            errors = np.asarray([x for row in rows for x in row[metric].values()]).reshape(-1, 2)
            summary[metric] = {
                "median": np.median(errors, axis=0).tolist(),
                "p95": np.quantile(errors, 0.95, axis=0).tolist(),
                "max": errors.max(axis=0).tolist(),
            }
        summary["replay"] = {}
        for method in methods:
            error = 100 * np.asarray([r["errors"][method] for r in rows])
            summary["replay"][method] = {
                "exact_endpoints": int((error == 0).all(1).sum()),
                "mean_tv_points": error.mean(0).tolist(),
                "max_tv_points": error.max(0).tolist(),
            }
        summary["numeric_two_update_gate"] = {}
        for i, floor in enumerate(("0.5", "1.5")):
            eligible = [pair for pair in branches.values() if all(r["eligible"][i] for r in pair)]
            counts = {}
            for method in methods:
                counts[method] = sum(
                    all((np.asarray(r["errors"][method]) <= 0.5 * np.asarray(r["effect_tv"])).all() for r in pair)
                    for pair in eligible
                )
            summary["numeric_two_update_gate"][floor] = {"eligible": len(eligible), "passed": counts}
        result[name] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.out / "replays.jsonl").open()]
    summary = summarize(records)
    summary["per_fold"] = {
        str(fold): summarize([r for r in records if r["fold"] == fold])
        for fold in sorted({r["fold"] for r in records})
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    inversion = args.out / "read_inversion.jsonl"
    if inversion.is_file():
        records = [json.loads(line) for line in inversion.open()]
        result = inversion_summary(records)
        (args.out / "inversion_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
