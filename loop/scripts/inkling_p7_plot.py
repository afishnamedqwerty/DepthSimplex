"""Render the P7 paired comparisons from the retained CPU audit."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

docs = Path(__file__).resolve().parents[2] / "docs"
data = json.loads((docs / "p7_audit.json").read_text())
ink = "#17304b"
teal = "#007b70"
orange = "#b9491c"
blue = "#34649c"
plt.rcParams.update(
    {"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink, "font.size": 10}
)
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.35))
fig.subplots_adjust(left=0.135, right=0.97, bottom=0.23, top=0.75, wspace=0.47)
fig.text(0.02, 0.93, "What changes when we ask for stricter evidence?", fontsize=19, fontweight="bold")
fig.text(
    0.02,
    0.863,
    "TML-d24   /   Depth 3     •     P6 cache interventions and P7 paired choice probes",
    fontsize=11,
)
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color="#e2e7ec", zorder=0)
    ax.set_axisbelow(True)
a.set_title(
    "A    Target recovery and distributional fidelity", loc="left", pad=14, fontweight="bold", color=ink
)
b.set_title("B    Change in held-out Brier loss", loc="left", pad=14, fontweight="bold", color=ink)
labels = ["Complete state", "All K/V", "Core + B4", "Pass 3 + B4", "One write + Core", "B4 alone"]
names = [
    "full_state",
    "all_kv",
    "core_plus_b4",
    "p3_plus_b4",
    "prod_emb_b1_written_pos__plus_donor_core",
    "b4_only",
]
for i, name in enumerate(names):
    row = data["mechanism"]["runs"][name]
    for offset, metric, n, color in [(-0.17, "hit", 96, blue), (0.17, "all_four_within5", 44, teal)]:
        pct = 100 * row[metric] / n
        a.barh(i + offset, pct, color=color, height=0.29)
        a.text(pct + 1, i + offset, f"{row[metric]}/{n}", va="center", fontsize=9)
a.set(
    yticks=range(len(labels)),
    yticklabels=labels,
    xlim=(0, 118),
    xticks=[0, 25, 50, 75, 100],
    xlabel="Share passing (%)",
)
a.invert_yaxis()
a.text(0, -0.31, "Changed targets", transform=a.transAxes, color=blue, weight="bold")
a.text(0.37, -0.31, "All four readers within 5 TV", transform=a.transAxes, color=teal, weight="bold")
for j, split in enumerate(["prompt", "balanced", "template", "family"]):
    diff = data["alignment"]["splits"][split]["deltas"]
    for k, (key, col) in enumerate(
        [
            ("ten_lexical_incl_coda_minus_lexical", orange),
            ("slot_lexical_incl_coda_minus_lexical", teal),
            ("slot_added_to_conf", blue),
        ]
    ):
        row = diff[key]
        y = j + 0.215 * (k - 1)
        b.plot(row["fixed_prompt_interval"], [y, y], lw=2, color=col)
        b.scatter([row["delta"]], [y], color=col, s=37, zorder=3)
b.axvline(0, color=ink, lw=1)
b.set(
    yticks=range(4),
    yticklabels=["Prompt¹", "Balanced", "Template", "Family"],
    xlabel="← Improves prediction             Worsens prediction →",
    xticks=np.arange(-0.03, 0.04, 0.01),
)
b.invert_yaxis()
for x, text, col in [
    (0, "Before cue", orange),
    (0.26, "After cue", teal),
    (0.49, "After cue vs confidence", blue),
]:
    b.text(x, -0.31, text, transform=b.transAxes, color=col, weight="bold", fontsize=9.5)
fig.text(
    0.02,
    0.016,
    "¹ Original prompt folds each omit a single rule / conflict cell. Intervals resample prompts with predictions fixed. Blue in panel B adds internal features to text + confidence.",
    size=9,
)
fig.savefig(docs / "figures/p7_evidence.png", dpi=165)
