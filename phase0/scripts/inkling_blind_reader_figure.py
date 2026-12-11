"""Plot the scope, replay, and coherence bottlenecks on held-out cases."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    p = args.out
    data = read(p / "summary.json")
    fitted = read(p / "calibrated_summary.json")
    packed = fitted["joint_diagnostics"]["metrics"]
    names = ("all", "causal3", "early3", "late3", "interleaved3")
    labels = ("All six", "Learned three", "Earliest three", "Latest three", "Interleaved three")
    colors = ("#166b6d", "#b07c39", "#7691a3", "#607892", "#9091a2")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    obs = [data["events"][m]["coherent"] for m in names]
    a.barh(labels, [x["full_scope"] / x["windows"] for x in obs], color=colors)
    a.set(title="Recover the edited readers", xlabel=f"Exact scope out of {obs[0]['windows']} coherent windows",
          xlim=(0,1.05))
    a.set_xticks([0,.25,.5,.75,1], ["0%","25%","50%","75%","100%"])
    a.invert_yaxis()
    totals = [packed["replay"][m]["all"]["0.005"]["composition"] for m in names]
    b.barh(labels, [x["numerical"] for x in totals], color=colors, alpha=.70)
    b.barh(labels, [x["accepted_semantic"] for x in totals], color=colors, edgecolor="white", hatch="///", label="Also labelled and accepted")
    b.set(title="Predict removal and order", xlabel=f"Passes out of {totals[0]['eligible']} qualifying paths")
    b.invert_yaxis()
    b.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0,-.40))
    x = np.arange(3)
    for i,(label, bundle) in enumerate((
        ("Fixed guard", data), ("Distance calibrated", fitted["early_distance"]["metrics"]),
        ("Joint calibrated", packed),
    )):
        cats = bundle["events"]["all"]
        heights = [cats[k]["accepted_active"] / cats[k]["windows"] for k in ("coherent","mosaic","complement")]
        c.bar(x+(i-1)*.24, heights, width=.23, label=label, color=("#8f9a9c","#807458","#166b6d")[i])
    c.set(title="Accept a coherent source", ylabel="Fraction of windows", xticks=x,
          xticklabels=("Coherent","Mosaic","Complement"), ylim=(0,1))
    c.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0,-.43))
    for axes, direction in ((a,"x"),(b,"x"),(c,"y")):
        axes.spines[["right","top"]].set_visible(False)
        axes.grid(axis=direction, alpha=.15)
        axes.set_axisbelow(True)
    fig.savefig(p.parent / "findings.png", dpi=210, bbox_inches="tight", pad_inches=.12)


if __name__ == "__main__":
    main()
