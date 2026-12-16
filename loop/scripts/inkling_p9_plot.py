"""P9 summary of the three distinct comparisons."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[2] / "docs"
data = json.loads((base / "p9_audit.json").read_text())
navy, blue, teal, orange = "#1c3348", "#336997", "#087c71", "#b74420"
plt.rcParams.update(
    {"text.color": navy, "axes.labelcolor": navy, "xtick.color": navy, "ytick.color": navy, "font.size": 10}
)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.1), gridspec_kw=dict(width_ratios=(1.1, 1.15, 1)))
fig.subplots_adjust(left=0.102, right=0.982, top=0.755, bottom=0.245, wspace=0.6)
fig.text(
    0.017, 0.924, "A strong forecast can misread a causal edit", weight="bold", fontsize=19
)
fig.text(
    0.017,
    0.86,
    "TML-d24    /    D = 3    •    256 planning histories    •    64 scenarios    •    Restricted binary action distribution",
    fontsize=11,
)
for ax, title in [
    (a, "A   Forecast loss"),
    (b, "B   Response to cache edits"),
    (c, "C   Late branch allocation"),
]:
    ax.set_title(title, loc="left", color=navy, weight="bold", pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4)
    ax.grid(axis="x", color="#dfebf2")
    ax.set_axisbelow(True)
for ax, labels in (
    (a, ["Text + public", "Last hidden", "Last K/V", "Cache reader", "D3 branch"]),
    (b, ["Plan", "Cue", "Core", "Coda", "Core + Coda"]),
    (c, ["Risk", "Uncertainty", "Fitted gain"]),
):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
for dx, d, col in ((-0.16, "d1", blue), (0.16, "d2", teal)):
    a.scatter(
        [
            data["performance"][d]["domain"]["metrics"][k]["brier"]
            for k in ("text", "hidden", "kv_last", "vr", "D3")
        ],
        np.arange(5) + dx,
        color=col,
        s=60,
    )
a.set(
    xticks=[0.10, 0.12, 0.14, 0.16, 0.18, 0.20], xlim=(0.09, 0.205), xlabel="Brier loss   ·   lower is better"
)
for dx, key, col in ((-0.165, "model_mean_abs", blue), (0.165, "vr_mean_abs", orange)):
    b.barh(
        np.arange(5) + dx,
        [
            data["causal"]["measurements"][k][key] * 100
            for k in ("plan_both", "cue_both", "all_core", "all_coda", "all_both")
        ],
        height=0.27,
        color=col,
    )
b.set(xlim=(0, 32), xlabel="Mean absolute risk change (pp)")
for j, name in enumerate(["risk", "uncertainty", "gain"]):
    item = data["triage"]["d2"]["budget"][name]
    x = item["difference_ci"]
    c.plot(x, [j] * 2, color=teal, lw=2)
    c.scatter([item["brier"] - item["uniform_brier"]], [j], s=60, color=teal)
c.axvline(0, color=navy, lw=1)
c.set(xlabel="Brier difference vs uniform", xticks=[-0.03, -0.02, -0.01, 0, 0.01], xlim=(-0.036, 0.012))
for ax, one, two, col in [
    (a, "Plan token 4", "Pre-argument", teal),
    (b, "Model", "Reader", orange),
    (c, "", "95% prompt interval", teal),
]:
    ax.text(0, -0.30, one, color=blue, weight="bold", transform=ax.transAxes)
    ax.text(0.48 if one else 0.12, -0.30, two, color=col, weight="bold", transform=ax.transAxes)
fig.text(
    0.017,
    0.016,
    "A holds out each domain. B swaps sibling state in 128 directions. C uses separate calibration domains and equal expected branch counts. Negative values favor selection.",
    fontsize=9.5,
)
fig.savefig(base / "figures/p9_evidence.png", dpi=135)
