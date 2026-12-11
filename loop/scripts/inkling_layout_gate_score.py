"""Score paired layout sensitivity, first router-input divergence and selection flips."""

import argparse
from pathlib import Path
import json

import numpy as np


def journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(rows):
    conditions = {}
    for name in sorted({n for r in rows for n in r["outcomes"]}):
        paired = [(r, r["outcomes"][name]) for r in rows if name in r["outcomes"]]
        errors = np.array([np.max(o["effect_error_tv"]) for _, o in paired])
        flips = np.array([o["edited_router"]["changed_sets"] for _, o in paired])
        factual_flips = np.array([o["clean_router"]["changed_sets"] for _, o in paired])
        incidents = errors > .05
        first = []
        for (_, o), incident in zip(paired, incidents, strict=True):
            if incident and o["edited_router"]["flips"]:
                flip = o["edited_router"]["flips"][0]
                first.append(min(flip["margin"]))
        worst_row, worst = paired[int(errors.argmax())]
        conditions[name] = dict(
            cases=len(errors), over_005=int(incidents.sum()), over_01=int((errors > .1).sum()),
            median_tv=float(np.median(errors)), max_tv=float(errors.max()),
            cases_with_router_flip=int((flips > 0).sum()),
            cases_with_clean_router_flip=int((factual_flips > 0).sum()),
            drift_with_router_flip=int((incidents & (flips > 0)).sum()),
            drift_without_router_flip=int((incidents & (flips == 0)).sum()),
            median_first_flip_min_margin=float(np.median(first)) if first else None,
            median_edited_router_flips=float(np.median(flips)),
            max_clean_full_vocab_tv=float(max(np.max(o["factual_full_vocab_error_tv"]) for _, o in paired)),
            max_full_vocab_effect_tv=float(max(np.max(o["full_vocab_effect_error_tv"]) for _, o in paired)),
            unique_histories=len({r["history"] for r, _ in paired}),
            worst=dict(history=worst_row["history"], candidate=worst_row["candidate"],
                       first_input=worst["edited_router"]["first_input"],
                       first_flip=worst["edited_router"]["flips"][:1],
                       first_patched_write_change=worst["first_patched_write_change"]),
        )
    compact = [(r, r["outcomes"]["compact"]) for r in rows
               if "compact" in r["outcomes"] and r["archived_delta"] is not None]
    historic_maximum_error = max((abs(float(np.max(o["effect_error_tv"])) - r["archived_delta"])
                                  for r, o in compact), default=None)
    return dict(conditions=conditions, compact_archived_discrepancy_reproduction_max_tv=historic_maximum_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    expected = json.loads((args.root / "cases.json").read_text())
    reports = {}
    profiles = {}
    for dtype in ("bf16", "fp32"):
        path = args.root / f"{dtype}.jsonl"
        if path.exists():
            rows = journal(path)
            if {(r["history"], tuple(r["candidate"])) for r in rows} != {
                (r["history"], tuple(r["candidate"])) for r in expected
            }:
                raise ValueError(f"Incomplete {dtype} cohort")
            reports[dtype] = score(rows)
            profiles[dtype] = {(r["history"], tuple(r["candidate"])): r for r in rows}
    if len(profiles) == 2:
        anchors = []
        for key, a in profiles["bf16"].items():
            x = np.asarray(a["outcomes"]["canonical"]["signed"])
            y = np.asarray(profiles["fp32"][key]["outcomes"]["canonical"]["signed"])
            anchors.append(50 * np.abs(x - y).sum(-1).max())
        reports["canonical_bf16_to_fp32"] = dict(
            cases=len(anchors), max_tv=float(max(anchors)), median_tv=float(np.median(anchors)),
            over_005=int(sum(e > 0.05 for e in anchors)),
        )
    with (args.root / "evaluation.json").open("x") as out:
        json.dump(reports, out, indent=2)


if __name__ == "__main__":
    main()
