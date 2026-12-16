"""Exact Mess3 posterior charts for the frozen two-component anchor."""

import itertools
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from phase0.processes.mess3 import load_process
from phase0.processes.filter import run_filter, filter_joint_naive, futures, future_matrix


def example():
    proc = load_process("p2")
    histories = np.array(list(itertools.product(range(3), repeat=8)))
    states = run_filter(proc, histories)
    check = abs(states["b"] - filter_joint_naive(proc, histories)).max()
    b = states["b"][:, -1]
    q = futures(proc, b, 1)
    f = futures(proc, b, 4)
    i, j = cKDTree(q).query_pairs(0.004, output_type="ndarray").T
    near = abs(q[i] - q[j]).sum(1) / 2 <= 0.004
    i, j = i[near], j[near]
    ix = np.argmax(abs(f[i] - f[j]).sum(1))
    pair = np.array([i[ix], j[ix]])

    def diff(a):
        return float(abs(a[pair[0]] - a[pair[1]]).sum() / 2)

    result = dict(
        max_filter_error=float(check),
        histories=len(histories),
        components=proc.components,
        rank_by_length=[int(np.linalg.matrix_rank(future_matrix(proc, k))) for k in range(1, 5)],
        selected=["".join("abc"[a] for a in h) for h in histories[pair]],
        weights=states["w"][pair, -1].tolist(),
        joint=b[pair].tolist(),
        next=q[pair].tolist(),
        tv_joint=diff(b),
        tv_next=diff(q),
        tv_four=diff(f),
        near_pairs=len(i),
    )
    assert check < 1e-12 and result["tv_four"] > 0.05
    return histories, states, q, pair, result


def plot(out):
    histories, states, q, pair, result = example()
    colors = np.array(["#006c80", "#c14d26", "#6653b0"])[histories[:, -1]]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), layout="constrained", height_ratios=[1, 0.77])
    fig.suptitle(
        "Mess3   /   Different histories can agree on the next symbol",
        fontsize=18,
        weight="bold",
        ha="left",
        x=0.02,
    )
    triangle = np.array([[0, 0], [1, 0], [0.5, 3**0.5 / 2]])
    for ax, values, title in zip(
        axes[0],
        [*states["eta"][:, -1].transpose(1, 0, 2), q],
        [
            "A    Conditional state · component 1",
            "B    Conditional state · component 2",
            "C    Next-symbol distribution",
        ],
        strict=True,
    ):
        x, y = (values @ triangle).T
        ax.plot(*triangle[[0, 1, 2, 0]].T, color="#aab7be", lw=1)
        for i, l in enumerate("abc"):
            ax.text(*(1.1 * (triangle[i] - triangle.mean(0)) + triangle.mean(0)), l, ha="center", va="center")
        ax.scatter(x, y, s=3, color=colors, alpha=0.6, lw=0)
        for m, h in zip(["o", "s"], pair, strict=True):
            ax.scatter(
                x[h], y[h], s=85 if m == "o" else 160, marker=m, facecolor="none", edgecolor="#101820", lw=1.3
            )
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set(xlim=(-0.1, 1.1), ylim=(-0.095, 1))
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    for ax in axes[1]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    for i, (h, c, m) in enumerate(zip(pair, ["#214c67", "#ca581d"], ["o", "s"], strict=True)):
        axes[1, 0].plot(states["w"][h, :, 0], color=c, marker=m, label=result["selected"][i])
        axes[1, 1].bar(np.arange(6) + (i - 0.5) * 0.36, states["b"][h, -1], width=0.36, color=c)
    axes[1, 0].legend(fontsize=9, frameon=False)
    axes[1, 0].set(xlabel="Symbols observed", ylim=(0, 1), xticks=[0, 2, 4, 6, 8])
    axes[1, 1].set(
        xticks=np.arange(6), xticklabels=["1a", "1b", "1c", "2a", "2b", "2c"], xlabel="Component and state"
    )
    gap = [
        100 * abs(np.diff(futures(load_process("p2"), states["b"][pair, -1], k), axis=0)).sum() / 2
        for k in range(1, 7)
    ]
    axes[1, 2].plot(range(1, 7), gap, marker="o", color="#006c80")
    axes[1, 2].set(xlabel="Future length in symbols", ylim=(0, max(gap) * 1.15))
    for ax, title in zip(
        axes[1],
        [
            "D    Probability of component 1",
            "E    Joint posterior at step 8",
            "F    Future separation · TV points",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    fig.supxlabel(
        "All 6,561 histories of length 8. Upper colors indicate the last symbol. Outlines mark the selected pair.",
        fontsize=10,
    )
    fig.savefig(out / "mess3.png", dpi=170)
    (out / "mess3.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    out = Path("../docs/figures")
    out.mkdir(exist_ok=True)
    plot(out)
