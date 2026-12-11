"""Plot payload mismatch and delayed signed effect error on held-out schedules."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.root / "summary.json").read_text())["protocols"]
    figure, panels = plt.subplots(2, 2, figsize=(10.4, 6.4), layout="constrained")
    methods = (
        ("known", "Known edits alone", "#777777"),
        ("simplex", "Simplex GRU", "#aa663b"),
        ("enriched", "Enriched GRU", "#426883"),
        ("ridge", "Enriched prefix ridge", "#85668d"),
        ("rank_oracle", "Rank-32 oracle", "#367c64"),
        ("exact", "Exact message replay", "#191919"),
    )
    x = (4, 5, 6, 7)
    for column, (family, title) in enumerate(
        (("both", "Both block writers"), ("crossed", "Crossed block writers"))
    ):
        upper, lower = panels[:, column]
        for name, label, color in methods:
            data = summary[family][name]
            upper.plot(x, data["relative_message_l2_by_cut"], label=label, color=color, marker="o", ms=3)
            lower.plot(x, data["mean_signed_error_by_cut"], color=color, marker="o", ms=3)
        lower.plot(
            x,
            summary[family]["zero"]["mean_signed_error_by_cut"],
            color="#777777",
            ls=":",
            label="Zero effect",
        )
        upper.set(title=title, xticks=x, ylabel="Relative message L2 error")
        lower.set(xticks=x, xlabel="Observation update", ylabel="Signed effect error (TV points)")
        for axes in (upper, lower):
            axes.spines[["top", "right"]].set_visible(False)
    panels[0, 1].legend(frameon=False, fontsize=8, loc="best")
    panels[1, 1].legend(frameon=False, fontsize=8, loc="best")
    figure.savefig(args.root / "open_loop_audit.png", dpi=200)


if __name__ == "__main__":
    main()
