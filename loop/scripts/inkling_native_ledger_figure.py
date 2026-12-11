"""Plot the held-out natural reader audit and its independent semantic readouts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.root / "summary.json").read_text())
    floors = summary["floors"]
    widths = np.arange(len(floors))
    figure, (effects, discovery, posterior) = plt.subplots(1, 3, figsize=(13.3, 4.1), layout="constrained")
    effects.bar(
        widths - 0.18,
        [x["native_only_events"] for x in floors.values()],
        width=0.36,
        color="#a4b9d4",
        label="Native threshold",
    )
    effects.bar(
        widths + 0.18,
        [x["total_single_events"] for x in floors.values()],
        width=0.36,
        color="#22577a",
        label="Native and both probes",
    )
    effects.set(
        xticks=widths,
        xticklabels=floors.keys(),
        xlabel="Effect floor (TV points)",
        ylabel="Candidate events",
        title="Physical reader-group removals",
    )
    effects.legend(frameon=False, fontsize=8)
    methods = ("masked", "write", "attention", "recency", "random")
    measures = [next(iter(floors.values()))["discovery"][name]["top5_hits"] for name in methods]
    discovery.barh(["Masked", "Write norm", "Attention", "Recency", "Random"], measures, color="#467e66")
    discovery.invert_yaxis()
    discovery.set(xlabel="Verified events found in top 5", title="Discovery at 1.5 TV points")
    for y, value in enumerate(measures):
        discovery.annotate(
            str(value), (value, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8
        )
    discovery.set_xlim(0, max(measures + [1]) * 1.17)
    clean = summary["clean_belief_tv_by_update"]
    for label, values, color, style in (
        ("Masked", clean["masked"], "#22577a", "-"),
        ("Pass 1", clean["passes"][0], "#bb6d36", "--"),
        ("Pass 2", clean["passes"][1], "#845886", "--"),
        ("Pass 3", clean["passes"][2], "#467e66", "--"),
        ("Last two symbols", clean["last_two_observations"], "#666666", ":"),
    ):
        posterior.plot((4, 5, 6, 7), values, label=label, color=color, ls=style, marker="o", markersize=3)
    posterior.set(
        xlabel="Observation update",
        ylabel="Mean TV to exact belief (points)",
        xticks=(4, 5, 6, 7),
        title="Belief decoded on clean runs",
    )
    posterior.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.49))
    for ax in (effects, discovery, posterior):
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(args.root / "natural_reader_audit.png", dpi=200)


if __name__ == "__main__":
    main()
