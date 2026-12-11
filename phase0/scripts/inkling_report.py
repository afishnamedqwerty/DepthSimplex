"""Summarize a held-out checkpoint capture with graphs as independent sampling units."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase0.analysis.inkling import DEPTHS


def summarize(capture):
    scores = pd.read_json(capture / "scores.jsonl", lines=True)
    coda = scores[(scores.lens == "coda") & (scores.group % 4 == 0)]
    routes = pd.read_json(capture / "route_readout.jsonl", lines=True)
    rng = np.random.default_rng(915)
    curves = []
    for depth in DEPTHS:
        lookup = coda[(coda.depth == depth) & (coda.task == "lookup")]
        baseline = coda[(coda.depth == 3) & (coda.task == "lookup")]
        pair = lookup.merge(baseline, on=["group", "variant"], suffixes=("", "_3"), validate="one_to_one")
        pair["delta"] = pair.unrestricted_correct.astype(float) - pair.unrestricted_correct_3.astype(float)
        delta = pair.groupby("group").delta.mean().to_numpy()
        boot = rng.choice(delta, (2000, len(delta)), replace=True).mean(1)
        route = routes[routes.depth == depth]
        curves.append(dict(depth=depth, heldout_graphs=len(delta),
                           unrestricted_accuracy=float(lookup.unrestricted_correct.mean()),
                           restricted_accuracy=float(lookup.correct.mean()),
                           candidate_mass=float(lookup.candidate_mass.mean()),
                           paired_accuracy_delta_vs_3=float(delta.mean()),
                           graph_bootstrap_ci95=np.quantile(boot, [.025, .975]).tolist() if len(delta)>1 else None,
                           late_corrections=int((pair.delta == 1).sum()), late_regressions=int((pair.delta == -1).sum()),
                           first_link_pair_both_correct=float(((route.base_top1 == route.base_label) &
                                                               (route.same_top1 == route.same_label)).mean()),
                           lookup_ppl=float(np.exp(lookup.target_nll_nats.mean())) if "target_nll_nats" in lookup else None))
    return curves


def plot_beliefs(capture, path):
    rows = pd.read_json(capture / "beliefs.jsonl", lines=True)
    vertices = np.array([[0., 0.], [1., 0.], [.5, np.sqrt(3)/2]])
    fig, axes = plt.subplots(2, len(DEPTHS), figsize=(15, 4.5), layout="constrained")
    for i, block in enumerate((2, 3)):
        for j, depth in enumerate(DEPTHS):
            ax = axes[i, j]
            subset = rows[(rows.block == block) & (rows.depth == depth) & (rows.fit_depth == 3)]
            target, decoded = [np.stack(subset[key]) @ vertices for key in ("belief", "estimate")]
            ax.plot(*vertices[[0, 1, 2, 0]].T, color=".4", lw=.8)
            ax.plot(np.stack((target[:, 0], decoded[:, 0])), np.stack((target[:, 1], decoded[:, 1])),
                    color=".75", lw=.6)
            ax.scatter(*target.T, s=8, color="black")
            ax.scatter(*decoded.T, s=12, color="#b44524", marker="x")
            ax.set_title(f"Block {block}, pass {depth}", fontsize=9)
            ax.set_aspect("equal")
            ax.axis("off")
    fig.suptitle("Held-out Mess3 histories | exact posterior (dot) and pass-3 decoder (cross)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_transient(capture, path):
    """Show the first lookup that becomes correct at an interior budget and finishes incorrectly."""
    cases = {(c["group"], c["variant"]): c for c in map(json.loads, (capture/"cases.jsonl").read_text().splitlines())}
    data = pd.read_json(capture/"scores.jsonl", lines=True)
    lookup = data[(data.lens == "coda") & (data.task == "lookup")]
    for key, rows in lookup.groupby(["group", "variant"], sort=False):
        rows = rows.sort_values("depth")
        correct = rows.unrestricted_correct.to_numpy(bool)
        if correct[0] or correct[-1] or not any(correct):
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
        for hop, node in enumerate(cases[key]["route"]):
            y = [r.candidate_mass*r.candidate_p[ord(node)-65] for r in rows.itertuples()]
            ax.plot(rows.depth, y, "o-", ms=3, label=f"{node} · " + (f"hop {hop}" if hop else "start"))
        ax.set(xlabel="Core passes", ylabel="Full-vocabulary probability", xticks=DEPTHS, ylim=(0, None),
               title="One lookup with a transient correct answer")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(path, dpi=175)
        plt.close(fig)
        return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    manifest = json.loads((args.capture / "manifest.json").read_text())
    if manifest["status"] != "complete":
        p.error("A completed capture is required")
    curves = summarize(args.capture)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "depths.json").write_text(json.dumps(curves, indent=2, allow_nan=False) + "\n")
    plot_beliefs(args.capture, args.out / "beliefs.png")
    plot_transient(args.capture, args.out / "transient_lookup.png")


if __name__ == "__main__":
    main()
