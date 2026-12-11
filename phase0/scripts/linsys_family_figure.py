"""Plot competence, proposal recall, open-loop error, and decoder-preserving interventions."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    test = read(a.out / "test" / "summary.json")
    fiber = read(a.out / "fibers" / "summary.json")["summary"]
    main_result = test["all"]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
    colors = ("#187d8d", "#935ba1", "#bd5348", "#5d676e")
    ax = axs[0, 0]
    for color, family, label in zip(colors, ("cycle", "blocks", "dense"),
                                    ("Cycle", "Two-block", "Dense")):
        r = test[family]
        ax.plot((16, 32, 64), r["competent"], "o-", label=label, color=color)
    ax.set(title="Native solutions on held-out families", xlabel="Loop", ylabel="Systems solved out of 20", ylim=(-1, 21))
    ax.set_xticks([16, 32, 64])
    ax.legend(frameon=False)

    ax = axs[0, 1]
    names = ("symbolic", "latent", "lens", "read", "all", "random")
    labels = ("Symbolic", "Latent", "Lens", "Routed read", "All features", "Random")
    m = main_result["events"]["4"]["methods"]
    i = np.arange(len(names))
    ax.barh(i - .17, [m[k]["hits"]["repair"] for k in names], .32, color=colors[0], label="Repairs, 22 total")
    ax.barh(i + .17, [m[k]["hits"]["relapse"] for k in names], .32, color=colors[1], label="Relapses, 30 total")
    ax.set(title="First five nominations per episode", xlabel="Verified events found")
    ax.set_yticks(i, labels)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")

    ax = axs[1, 0]
    horizons = (1, 4, 8)
    limits = main_result["branches"]
    for color, key, name in zip(colors, ("frozen_cut/open", "simplex/open", "augmented/open", "zero"),
                                ("Persistence", "Simplex recurrence", "Augmented recurrence", "Zero effect")):
        data = [limits[f"rhs_joint/{h}"] for h in horizons]
        scores = [r[key]["error_points"] if key != "zero" else r["mean_effect_points"] for r in data]
        ax.plot(horizons, scores, "o-", label=name, color=color)
    ax.set(title="Fresh RHS transplant forecasts", xlabel="Loops after transplant", ylabel="Effect error (TV points)")
    ax.set_xticks(list(horizons))
    ax.legend(frameon=False, fontsize=8)

    ax = axs[1, 1]
    for color, key, name in zip(colors, ("whole", "decoder_null", "angle_null"),
                                ("Natural joint transplant", "Natural decoder-null", "Angle-matched null")):
        ax.plot(horizons, [fiber[str(h)][key]["mean_effect_points"] for h in horizons],
                "o-", label=name, color=color)
    ax.set(title="Output drift after decoder-null edits", xlabel="Loops after transplant", ylabel="Native effect (TV points)")
    ax.set_xticks(list(horizons))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(a.out / "findings.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
