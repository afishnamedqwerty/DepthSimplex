"""Local feed-forward control for the loop audit. Fit and test on independent Mess3 histories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase0.analysis.readouts import fit_ridge, project_simplex
from phase0.model.hooks import run_with_cache
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import load_process, to_model_tokens
from phase0.train.checkpoints import list_checkpoints, load_model, run_dir


def main():
    torch.set_num_threads(2)
    out = Path("results/inkling_geometry_control")
    out.mkdir(parents=True, exist_ok=True)
    proc = load_process("p2")
    rng = np.random.default_rng(260927)
    raw, _ = proc.sample(4096, 32, rng, components=np.zeros(4096, dtype=int))
    # Condition on the generating component. The mixed-process checkpoint only sees the symbols.
    y = run_filter(proc, raw)["eta"][:, -1, 0]
    d = run_dir("step2", "L3_mlp")
    step = list_checkpoints(d, 0)[-1]
    model = load_model(d, 0, step, device="cpu")
    site = "resid_post.2"
    features = []
    for batch in np.array_split(raw, 64):
        _, cache = run_with_cache(model, torch.from_numpy(to_model_tokens(batch)).long(), [site], positions=-1)
        features.append(cache[site])
    X = torch.cat(features)
    n = 3072
    probe = fit_ridge(X[:n], y[:n], device="cpu")
    est = project_simplex(probe(X[n:]).numpy())
    true = y[n:]
    shuffled = est[rng.permutation(len(est))]
    last = np.stack([y[:n][raw[:n, -1] == i].mean(0) for i in range(3)])[raw[n:, -1]]
    suffix2 = np.stack([y[:n][(3*raw[:n,-2]+raw[:n,-1]) == i].mean(0)
                        for i in range(9)])[3*raw[n:,-2]+raw[n:,-1]]
    scores = {key: float(np.abs(p-true).sum(-1).mean()/2) for key, p in
              [("probe", est), ("shuffled", shuffled), ("last_symbol", last), ("last_two_symbols", suffix2)]}
    meta = dict(checkpoint=str(d.relative_to(Path.cwd())), seed=0, step=step, site=site, history_length=32,
                fit_histories=n, test_histories=len(true), component=0, mean_total_variation=scores)
    (out / "scores.json").write_text(json.dumps(meta, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    vertices = np.array([[0., 0.], [1., 0.], [.5, np.sqrt(3)/2]])
    for ax, points, title in zip(axes, [true, est, last], ["Exact filter", "Decoded residual", "Last symbol alone"]):
        ax.plot(*vertices[[0, 1, 2, 0]].T, color=".5", lw=1)
        ax.scatter(*(points @ vertices).T, s=6, alpha=.45, c=raw[n:, -1], cmap="viridis")
        for v, label in zip(vertices, ["S1", "S2", "S3"]):
            ax.annotate(label, v, xytext=(0, 5 if label == "S3" else -12),
                        textcoords="offset points", ha="center")
        ax.set(aspect="equal", title=title, ylim=(-.09, 1.))
        ax.axis("off")
    fig.suptitle("Mess3A conditional beliefs after 32 symbols · color denotes final symbol")
    fig.savefig(out / "beliefs.png", dpi=170)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
