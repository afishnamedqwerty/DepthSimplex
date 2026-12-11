"""Summarize downstream-clamp mediation and held-out spectral replay."""

import argparse
import json
from pathlib import Path

import numpy as np


def journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tv(delta):
    return 50 * np.abs(delta).sum(-1)


def score(rows):
    measures = {}
    for row in rows:
        for recipe, arms in row["effects"].items():
            target = np.asarray(arms["live"])
            full = np.asarray(row["chart_orthogonal_full"][recipe])
            t = int(tv(target[:, 0]).argmax())
            strength = float(tv(target[t, 0]))
            for name, effect in arms.items():
                effect = np.asarray(effect)
                item = dict(history=row["history"], recipe=recipe, observation=4 + t, live_native_tv=strength,
                            full_native_tv=float(tv(full[t, 0])), effect_native_tv=float(tv(effect[t, 0])),
                            error_to_live_tv=float(tv(effect[t, 0] - target[t, 0])),
                            error_to_orthogonal_tv=float(tv(effect[t, 0] - full[t, 0])),
                            max_profile_error_to_live_tv=float(tv(effect - target).max()),
                            delayed_eligible=bool(np.all(tv(target[-1]) >= 0.5)),
                            delayed_matches=bool(np.all(tv(effect[-1] - target[-1]) <= 0.5 * tv(target[-1]))))
                measures.setdefault(name, []).append(item)
    result = {}
    for name, rows in measures.items():
        eligible = [r for r in rows if r["live_native_tv"] >= 0.5]
        result[name] = dict(
            total=len(rows), eligible=len(eligible), histories=len({r["history"] for r in eligible}),
            median_live_native_tv=float(np.median([r["live_native_tv"] for r in eligible])) if eligible else None,
            median_effect_native_tv=float(np.median([r["effect_native_tv"] for r in eligible])) if eligible else None,
            median_error_to_live_tv=float(np.median([r["error_to_live_tv"] for r in eligible])) if eligible else None,
            median_error_to_orthogonal_tv=float(np.median([r["error_to_orthogonal_tv"] for r in eligible]))
            if eligible else None,
            within_half_live=sum(r["error_to_live_tv"] <= 0.5 * r["live_native_tv"] for r in eligible),
            delayed_eligible=sum(r["delayed_eligible"] for r in rows),
            delayed_matches=sum(r["delayed_eligible"] and r["delayed_matches"] for r in rows),
            max_profile_error_to_live_tv=max(r["max_profile_error_to_live_tv"] for r in rows),
            maximum_error_to_live_tv=max((r["error_to_live_tv"] for r in eligible), default=None),
            rows=rows,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    result = {}
    clean_payload_reference = {}
    for name in ("test_clamps", "ranks_0", "ranks_1"):
        path = a.root / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = journal(path)
        if len(rows) != 12 or len({r["history"] for r in rows}) != 12:
            raise ValueError(f"Incomplete held-out cohort in {name}")
        anchors = {(r["history"], recipe): np.asarray(arms["live"])
                   for r in rows for recipe, arms in r["effects"].items()}
        if name == "test_clamps":
            clean_payload_reference = anchors
        anchor_error = max((float(tv(a - clean_payload_reference[key]).max()) for key, a in anchors.items()),
                           default=None) if clean_payload_reference else None
        result[name] = dict(
            no_op_max_tv=max(r["no_op_tv"] for r in rows),
            numerical_mix_error=max(r["mix_reconstruction_max_abs"] for r in rows),
            max_chart_drift_tv=max(max(r["chart_drift_tv"].values()) for r in rows),
            live_cross_packet_error_tv=anchor_error,
            arms=score(rows),
        )
    if not result:
        p.error("No completed assay found")
    with (a.root / "evaluation.json").open("x") as sink:
        json.dump(result, sink, indent=2)


if __name__ == "__main__":
    main()
