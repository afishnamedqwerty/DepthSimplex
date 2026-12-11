"""Compare exact Mess3 filter geometry to a known open map with a chaotic saddle."""

import argparse
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process

VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
COLORS = ["#3978a9", "#b45446", "#399171"]


def filter_control(seed, pairs=4096, length=12):
    rng = np.random.default_rng(seed)
    proc = Process("Mess3", [(0.15, 0.6)], [1.0], length + 1)
    s = rng.integers(0, 3, (length, pairs))
    u = rng.dirichlet([0.4] * 3, size=pairs)
    v = rng.dirichlet([0.4] * 3, size=pairs)

    def distance(a, b):
        return np.ptp(np.log(a) - np.log(b), axis=1)

    separated = [distance(u, v)]
    for x in s:
        u, v = (np.einsum("ni,nij->nj", a, proc.T[x]) for a in (u, v))
        u, v = u / u.sum(1, keepdims=True), v / v.sum(1, keepdims=True)
        separated.append(distance(u, v))
    distances = np.stack(separated)
    ratio = distances[1:] / distances[:-1]
    bound = (0.70 - 0.15) / (0.70 + 0.15)
    if ratio.max() > bound + 1e-9:
        raise RuntimeError("Filter violates its analytic contraction bound")
    histories = np.array(list(product(range(3), repeat=8)))
    cloud = run_filter(proc, histories)["b"][:, -1]
    return cloud, histories[:, -1], distances, bound, ratio


def baker_control(depth=9):
    # Each grid cell corresponds to one ternary prefix. Digit 1 sends the
    # orbit to the common absorbing sink. Digits 0/2 expand x by 3 and
    # contract y by 3 until escape. Integer arithmetic avoids boundary roundoff.
    starts = np.arange(3**depth)
    code = starts.copy()
    active = np.ones(len(starts), dtype=bool)
    escape = np.full(len(starts), depth + 1)
    survive = [1.0]
    for t in range(1, depth + 1):
        place = 3 ** (depth - t)
        escaped = active & (code // place == 1)
        escape[escaped] = t
        active[escaped] = False
        code %= place
        survive.append(active.mean())
    np.testing.assert_allclose(survive, (2 / 3) ** np.arange(depth + 1), rtol=1e-12)
    return escape, np.array(survive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cloud, last, distance, bound, ratio = filter_control(812)
    escape, survive = baker_control()
    initial_normalized = distance / distance[0]
    observed = np.quantile(initial_normalized, [0.1, 0.5, 0.9], axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax, bx, cx, dx = axes.flat
    v = VERTICES[[0, 1, 2, 0]]
    ax.plot(*v.T, color="#90979f", linewidth=0.7)
    for i, pnt in enumerate(VERTICES):
        xy = pnt + (pnt - VERTICES.mean(0)) * 0.1
        ax.text(*xy, "ABC"[i], ha="center", va="center")
        ax.scatter(*(cloud[last == i] @ VERTICES).T, s=2.3, color=COLORS[i], linewidths=0)
    ax.margins(0.1)
    ax.set(aspect="equal", title="Exact Mess3 beliefs after eight observations")
    ax.axis("off")

    k = np.arange(len(distance))
    bx.fill_between(k, observed[0], observed[2], color=COLORS[0], alpha=0.18, label="10th–90th percentile")
    bx.plot(k, observed[1], color=COLORS[0], label="Median")
    bx.plot(k, bound**k, "--", color="#333333", label="Analytic upper bound")
    bx.set(yscale="log", xlabel="Shared observations", ylabel="Relative Hilbert distance",
           title="Shared observations contract belief differences")
    bx.legend(frameon=False, fontsize=8)

    zoom = escape[: 3**6]
    im = cx.imshow(np.tile(zoom[None, :], (25, 1)), extent=[0, 1 / 27, 0, 1], origin="lower",
                   aspect="auto", interpolation="nearest", vmin=1, vmax=10, cmap="magma")
    fig.colorbar(im, ax=cx, ticks=[4, 6, 8, 10], label="Escape step (10 denotes >9)")
    cx.set(title="Open ternary baker map, zoom into first 1/27", xlabel="Initial x", ylabel="Initial y")

    t = np.arange(len(survive))
    dx.plot(t, survive, "o", color=COLORS[1], label="Ternary grid")
    dx.plot(t, (2 / 3) ** t, "--", color="#333333", label="Exact survival")
    dx.set(yscale="log", xlabel="Map iterations", ylabel="Fraction still in the map",
           title="Expanding trajectories can share one final sink")
    dx.legend(frameon=False, fontsize=8)
    fig.savefig(a.out / "mess3_and_escape.png", dpi=200)
    plt.close(fig)

    (a.out / "dynamics_controls.json").write_text(json.dumps(dict(
        mess3=dict(pairs=int(distance.shape[1]), steps=int(distance.shape[0] - 1), seed=812,
                   history_support=len(cloud), analytic_hilbert_coefficient=bound,
                   maximum_observed_step_ratio=float(ratio.max()), median_relative=observed[1].tolist()),
        baker=dict(grid=int(len(escape)), survival=survive.tolist(), unstable_multiplier=3,
                   stable_multiplier=1 / 3, escape_rate=float(np.log(1.5))),
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
