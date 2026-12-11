"""Score independently nominated native read windows against exhaustive interventions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

FLOORS = (0.05, 0.10)
BUDGET = 3
METHODS = ("write", "attention", "cache", "random")


def records(path):
    with path.open() as f:
        return [json.loads(x) for x in f]


def signed_effect(row, mode, altered="opposite", clean="baseline"):
    return (np.asarray(row[altered]["p"]) - row[clean]["p"]) * np.array([2 * mode - 1, 1 - 2 * mode])


def competent(base, edited, ids, mode):
    return base["token"] == [ids[mode], ids[mode ^ 1]] and min(base["mass"] + edited["mass"]) >= 0.35


def operational(row, run, threshold, require_literal=False):
    k = row["index"]
    mode, ids = run["mode"], run["ids"]
    delta = signed_effect(row, mode)
    sham = signed_effect(row, mode, "sham", "sham_baseline")
    return (
        (not require_literal or run["same_literal"][k])
        and competent(row["baseline"], row["opposite"], ids, mode)
        and competent(row["sham_baseline"], row["sham"], ids, mode)
        and float(delta.min()) >= threshold
        and bool((abs(sham) <= np.maximum(0.025, abs(delta) / 2)).all())
    )


def ap(rank, selected):
    if not selected:
        return None
    found = 0
    total = 0
    for i, k in enumerate(rank, 1):
        if k in selected:
            found += 1
            total += found / i
    return total / len(selected)


def report(nominations, replays):
    window = defaultdict(dict)
    joint = defaultdict(dict)
    for row in replays:
        dest, key = (window, "index") if row["kind"] == "window" else (joint, "method")
        group = row["group"]
        if row[key] in dest[group]:
            raise ValueError("Repeated audit result")
        dest[group][row[key]] = row
    clean = [v for v in nominations if v["qualified"]]
    results = {}
    for g in clean:
        identity, mode = g["group"], g["mode"]
        audit = window[identity]
        if set(audit) != set(range(len(g["windows"]))) or set(joint[identity]) != {"whole", *METHODS}:
            raise ValueError(f"Incomplete independent audit for group {identity}")
        ranks = dict(g["orders"], random=joint[identity]["random"]["windows"])
        methods = {}
        qualified_counts = {}
        for floor in FLOORS:
            for literal in (False, True):
                tag = f"{floor:.2f}" + ("_same_literal" if literal else "")
                positive = {k for k, r in audit.items() if operational(r, g, floor, literal)}
                first = min((g["windows"][p][0] for p in positive), default=None)
                qualified_counts[tag] = dict(total=len(positive), indices=sorted(positive), first_query=first)
                for name, ranking in ranks.items():
                    top = set(ranking[:BUDGET])
                    hit = positive & top
                    result = dict(
                        hits=len(hit), flags=len(top), false=len(top - positive), first_query_hit=bool(
                            any(g["windows"][k][0] == first for k in hit)
                        ),
                    )
                    if name != "random":
                        result["ap"] = ap(ranking, positive)
                        result["first_positive_rank"] = min((ranking.index(k) + 1 for k in positive), default=None)
                    methods.setdefault(name, {})[tag] = result
        whole = joint[identity]["whole"]
        full = signed_effect(whole, mode)
        whole_qualified = competent(whole["baseline"], whole["opposite"], g["ids"], mode) and float(full.min()) >= 0.05
        for name in ranks:
            r = joint[identity][name]
            y = signed_effect(r, mode)
            err = abs(y - full)
            methods[name]["joint"] = dict(
                effect_pp=(100 * y).tolist(),
                err_pp=(100 * err).tolist(),
                joint_pass=bool(whole_qualified and (err <= abs(full) / 2).all()),
                sum_of_single_error_pp=(100 * abs(y - sum(signed_effect(audit[i], mode) for i in ranks[name][:BUDGET]))).tolist(),
            )
        per_window = []
        for k, r in sorted(audit.items()):
            per_window.append(dict(
                coordinates=g["windows"][k], same_literal=g["same_literal"][k],
                overlaps_active_cue=g["windows"][k][2] <= g["cue_for_audit"] < g["windows"][k][3],
                opposite_effect_pp=(100 * signed_effect(r, mode)).tolist(),
                sham_effect_pp=(100 * signed_effect(r, mode, "sham", "sham_baseline")).tolist(),
                before_after_top=[r["baseline"]["token"], r["opposite"]["token"]],
            ))
        results[str(identity)] = dict(
            mode=mode, positive=qualified_counts, methods=methods, windows=per_window,
            whole_qualifies=whole_qualified, whole_effect_pp=(100 * full).tolist(),
            max_cross_arm_baseline_drift_pp=100 * max(
                abs(np.asarray(r["baseline"]["p"]) - r["sham_baseline"]["p"]).max() for r in audit.values()
            ),
        )
    totals = {}
    for tag in ("0.05", "0.05_same_literal", "0.10", "0.10_same_literal"):
        n = sum(g["positive"][tag]["total"] for g in results.values())
        groups = sum(g["positive"][tag]["total"] > 0 for g in results.values())
        estimates = {}
        for name in METHODS:
            rows = [g["methods"][name][tag] for g in results.values()]
            metrics = {k: sum(r[k] for r in rows) for k in ("hits", "flags", "false", "first_query_hit")}
            aps = [r["ap"] for r in rows if r.get("ap") is not None]
            metrics["mean_ap"] = float(np.mean(aps)) if aps else None
            estimates[name] = metrics
        totals[tag] = dict(windows=n, groups=groups, methods=estimates)
    full = dict(
        qualified=sum(g["whole_qualifies"] for g in results.values()),
        methods={name: dict(
            joint_pass=sum(g["methods"][name]["joint"]["joint_pass"] for g in results.values()),
            mean_error_pp=(
                float(np.mean([g["methods"][name]["joint"]["err_pp"] for g in results.values()]))
                if results else None
            ),
        ) for name in METHODS},
    )
    return dict(
        screened=len(nominations), qualified=len(clean), audited_windows=sum(len(w) for w in window.values()),
        cohorts=totals, full_window_union=full, groups=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    d = report(records(args.out / "nominations.jsonl"), records(args.out / "interventions.jsonl"))
    (args.out / "summary.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
