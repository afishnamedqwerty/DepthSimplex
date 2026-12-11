"""Plot matched trace counts, evidence identity, and inversion conditioning."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run = load(args.root / "run/summary_augmented.json")
    semantic = load(args.root / "followup/summary.json")
    cutoff = run["controlled"]["thresholds"]["0.5"]["composition"]
    entries = ("direct", "head", "head64", "rounded_head", "two_head", "two_head_bf16", "rank12")
    labels = ("Direct tap", "One view, FP32 solve", "One view, FP64 solve", "One view, BF16 sensor",
              "Two views, FP64 solve", "Two views, BF16 sensor", "Projected PCA")
    color = ("#777777", "#35698c", "#4a7baa", "#a0bac8", "#2b7766", "#91b8a9", "#b16a45")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    a, b, c = axes
    y = range(len(labels))
    a.barh(y, [cutoff[m]["passed"] for m in entries], color=color)
    a.set(yticks=list(y), yticklabels=labels, xlabel=f"Passes out of {cutoff['direct']['eligible']} paths",
          title="Order and removal replay")
    a.invert_yaxis()
    chart = semantic["all"]
    names = ("direct", "head64", "two_head", "two_head_bf16", "rank12")
    for j, name in enumerate(names):
        known = run["evidence"][name]["source"]
        b.barh(j - .17, known["all_symbols"], height=.30, color="#88939d", label="Position-wise ridge" if j == 0 else None)
        b.barh(j + .17, chart[name]["belief_interaction"]["source_correct_accepted"], height=.30, color="#28786b",
               label="Belief-conditioned, accepted" if j == 0 else None)
    b.set(yticks=list(range(len(names))), yticklabels=[labels[entries.index(m)] for m in names],
          xlabel=f"Correct out of {known['count']} source occurrences", title="Evidence history")
    b.invert_yaxis()
    b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.39), fontsize=8)
    for j, (name, s) in enumerate((("One view", semantic["measurement"]["head64"]),
                                  ("Two views", semantic["measurement"]["two_head"]))):
        lo, mid, hi, maximum = s["condition"]
        shade = color[(2, 4)[j]]
        c.hlines(j, lo, hi, color=shade, lw=3)
        c.scatter(mid, j, color=shade, s=46, zorder=2)
        c.scatter(maximum, j, edgecolor=shade, facecolor="none", s=44)
    c.set(xscale="log", yticks=[0, 1], yticklabels=["One view", "Two views"],
          xlabel="Condition number (log scale)", title="Sensitivity to measurement error", ylim=(-.55, 1.55))
    c.invert_yaxis()
    c.text(.0, -.28, "10th–90th percentile, median, maximum", fontsize=8, transform=c.transAxes)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(args.root / "findings.png", dpi=200)


if __name__ == "__main__":
    main()
