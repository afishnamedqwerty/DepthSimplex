"""Plot measured acquisition error and pass-level causal recovery."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inkling_causal_ledger_score import BUDGETS, budget_signatures, row_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.root / "summary.json").read_text())
    test = row_files(args.root, "test")
    omission = np.array([budget_signatures(r)[0] for r in test.values()])
    fig, (budget, recovery, edges) = plt.subplots(1, 3, figsize=(12.8, 4), layout="constrained")
    for values in omission:
        budget.plot(BUDGETS, values, color="#9cb8c5", alpha=0.27, lw=1)
    budget.plot(BUDGETS, np.median(omission, axis=0), color="#214e67", lw=2, marker="o", label="Median")
    budget.axhline(1.5, color="#9e4d34", linestyle="--", label="1.5-point stopping target")
    budget.set(
        title="Retained-reader error",
        xlabel="Reader sites",
        ylabel="Worst omission (TV points)",
        xticks=BUDGETS,
    )
    budget.legend(frameon=False, fontsize=8)
    scores = summary["joint"]["1.5"]
    order = ("pass1", "pass2", "pass3", "passes23", "clean8", "causal8", "causal18", "causal30")
    labels = (
        "Pass 1",
        "Pass 2",
        "Pass 3",
        "Passes 2–3",
        "Clean mask 8",
        "Effect mask 8",
        "Effect mask 18",
        "Effect mask 30",
    )
    recovery.barh(labels, [scores[k]["eligible"] for k in order], color="#bdcbd0", label="Eligible")
    recovery.barh(labels, [scores[k]["numeric"] for k in order], color="#3c7666", label="Recovered")
    recovery.invert_yaxis()
    recovery.set(title="Joint effect recovery", xlabel="Histories at 1.5 TV points")
    recovery.legend(frameon=False, fontsize=8, loc="lower right")
    adjacent = summary["edges"]["adjacent_passes"]
    chain = summary["edges"]["chain"]
    totals = [adjacent[p]["audited"] for p in ("1", "2")] + [chain["audited"]]
    local = [adjacent[p]["verified_reader_edges"] for p in ("1", "2")] + [chain["verified"]]
    endpoint = [adjacent[p]["verified_endpoint_edges"] for p in ("1", "2")] + [chain["endpoint_verified"]]
    positions = np.arange(3)
    for dx, value, label, color in (
        (-0.24, totals, "Audited", "#bdcbd0"),
        (0, local, "Reader effect", "#3c7666"),
        (0.24, endpoint, "Endpoint agreement", "#214e67"),
    ):
        edges.bar(positions + dx, value, width=0.24, label=label, color=color)
    edges.set(
        title="Writer-path verification",
        xticks=positions,
        xticklabels=("1 → 2", "2 → 3", "1 → 2 → 3"),
        ylabel="Histories",
    )
    edges.legend(frameon=False, fontsize=8)
    for panel in (budget, recovery, edges):
        panel.spines[["right", "top"]].set_visible(False)
    fig.savefig(args.root / "causal_reader_audit.png", dpi=200)


if __name__ == "__main__":
    main()
