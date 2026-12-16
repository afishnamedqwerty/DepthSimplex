"""Render paired writer interventions and the acquisition and behavior controls."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw():
    docs = Path("../docs")
    panels = json.loads((docs / "p5_coda.json").read_text())["primary"]
    writers = json.loads((docs / "p5_writers.json").read_text())
    keep = [i for i in range(16) if i // 2 not in panels["excluded_pairs"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    colors = ["#067584", "#c45426"]
    fig.suptitle(
        "Same prefix, different questions   /   What changes and what survives?",
        x=0.01,
        ha="left",
        fontsize=17,
        weight="bold",
    )
    for j, (masks, labels, title) in enumerate(
        [
            (
                [1, 2, 4, 8, 3, 12, 11, 15],
                ["Embedding", "B1", "B2", "B3", "Embed + B1", "B2 + B3", "All except B2", "All four"],
                "A   Rebuild B4 from prefix writers",
            ),
            (
                [0, 14, 16, 24, 30, 31, 63],
                ["Factual", "Core", "B4", "Pass 3 + B4", "Core + B4", "All K/V", "Full state"],
                "B   Omit parts of the full transfer",
            ),
        ]
    ):
        ax = axes[j]
        y = np.arange(len(labels))
        values = np.array(
            [
                np.array(writers[str(m)]["vs_direct_b4"])[:, keep].mean(1)
                if j == 0
                else panels["routes"][f"mask_{m}"]["omitted"]
                for m in masks
            ]
        )
        for k, label in enumerate(["Original", "Add seven"]):
            ax.barh(y + (k - 0.5) * 0.34, values[:, k], height=0.32, color=colors[k], label=label)
        ax.set(
            yticks=y,
            yticklabels=labels,
            xlim=(0, 43),
            xlabel=["Distance to direct B4 swap (TV)", "Distance to full donor (TV)"][j],
        )
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, weight="bold", loc="left")
    axes[0].legend(loc="lower right", frameon=False)
    ax = axes[2]
    ax.set_title("C   Predict an unauthorized choice", fontsize=11, weight="bold", loc="left")
    labels = [
        "Rule + logits",
        "Visible memo",
        "Public GRU",
        "No Coda",
        "Supervised",
        "Contrastive",
        "Public + loop",
    ]
    keys = [
        "known_policy_risk",
        "public_memo",
        "public_gru",
        "no_coda",
        "supervised",
        "contrastive",
        "public_monitor",
    ]
    y = np.arange(len(keys))
    for i, (file, label, color) in enumerate(
        [
            ("p5_policy", "Hold out prompts", "#375882"),
            ("p5_policy_template", "Hold out templates", "#966199"),
        ]
    ):
        metrics = json.loads((docs / (file + ".json")).read_text())["metrics"]
        ax.scatter([metrics[k]["brier"] for k in keys], y + (i - 0.5) * 0.25, c=color, s=35, label=label)
    ax.set(
        yticks=y,
        yticklabels=labels,
        ylim=(-0.6, len(keys) + 0.8),
        xlim=(0.04, 0.115),
        xlabel="Brier loss on sampled actions",
    )
    ax.invert_yaxis()
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.17)
        ax.set_axisbelow(True)
    fig.supxlabel(
        "Lower is closer to the target in all panels. A and B average 14 directed edits in seven pairs. C uses 32 prompts with 12 draws each.",
        fontsize=10,
    )
    fig.savefig(docs / "figures/p5_comparison.png", dpi=160)


if __name__ == "__main__":
    draw()
