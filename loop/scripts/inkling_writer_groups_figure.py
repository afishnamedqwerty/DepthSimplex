"""Plot same-packet routing, writer sufficiency, and passive forecast scores."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    s = json.loads((a.root / "summary.json").read_text())
    fig, (route, writer, passive) = plt.subplots(1, 3, figsize=(12.8, 4), layout="constrained")
    labels = ["Event-conditioned 4", "Event-conditioned 8", "Fixed 8", "All 12", "Attention 8"]
    ordered = [
        s["routes"][p][k]
        for p, k in (
            ("a", "dynamic4"),
            ("a", "dynamic8"),
            ("a", "fixed8"),
            ("b", "all12"),
            ("b", "attention8"),
        )
    ]
    pos = np.arange(len(labels))
    route.barh(
        pos - 0.16,
        [o["mean_worst_install_tv"] for o in ordered],
        height=0.31,
        label="Install error",
        color="#37766e",
    )
    route.barh(
        pos + 0.16,
        [o["mean_worst_remaining_tv"] for o in ordered],
        height=0.31,
        label="After restoration",
        color="#274d6a",
    )
    route.set(
        yticks=pos, yticklabels=labels, xlabel="Mean worst error (TV points)", title="Reader-group closure"
    )
    route.invert_yaxis()
    route.annotate("0", (0, 3), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    route.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.30), fontsize=8)
    labels = [
        "Simplex projection",
        "Chart nullspace",
        "Block 2 only",
        "Block 3 only",
        "Sum of projected and null",
    ]
    variants = ("geometry", "fiber", "left_block", "right_block", "geometry_plus_fiber")
    writer.barh(
        labels, [s["matched_geometry"]["masks"][k]["mean_worst_tv"] for k in variants], color="#466889"
    )
    writer.invert_yaxis()
    writer.set(xlabel="Mean worst error (TV points)", title="Same-packet writer controls")
    variants = ("simplex", "writer", "analytic", "zero")
    labels = ["Simplex taps", "Projected writer", "Exact HMM inputs", "Zero effect"]
    passive.barh(
        labels, [s["passive"]["prospective_forecast"][k]["mean_signed_tv"] for k in variants], color="#a46c43"
    )
    passive.invert_yaxis()
    passive.set(xlabel="Mean signed effect error (TV points)", title="Forecast before intervention")
    for axes in (route, writer, passive):
        axes.spines[["right", "top"]].set_visible(False)
    fig.savefig(a.root / "writer_group_audit.png", dpi=200)


if __name__ == "__main__":
    main()
