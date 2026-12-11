"""Batched exact-belief benchmark on the pinned Inkling checkpoint and independent Mess3 histories."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge
from transformers import AutoTokenizer

from phase0.analysis.inkling import DEPTHS, MODEL, budget, load_checkpoint
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process, load_process


@torch.no_grad()
def features(model, ids):
    core = model.model.language_model
    end = core.config.loop_layer_index_end
    states = [[], []]
    with budget(model, max(DEPTHS)), ExitStack() as hooks:
        for block, layer in enumerate([end-core.config.n_layers_per_attn_res_block, end]):
            def capture(module, args, out, block=block):
                states[block].append(out[:, -1].detach().cpu())
            hooks.callback(core.layers[layer-1].register_forward_hook(capture).remove)
        model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1)
    return torch.stack([torch.stack(s, dim=1) for s in states], dim=2)


def benchmark(states, raw, truth, n_train, rng, out):
    suffix = 3*raw[:, -2] + raw[:, -1]
    y = truth[n_train:]
    mean = truth[:n_train].mean(0)
    means = [truth[:n_train][suffix[:n_train] == i] for i in range(9)]
    suffix_pred = np.stack([group.mean(0) if len(group) else mean for group in means])[suffix[n_train:]]
    shuffle = rng.permutation(len(y))
    def metrics(p):
        return dict(mean_tv=float(np.abs(p-y).sum(1).mean()/2),
                    mean_kl=float((y*(np.log(y)-np.log(p.clip(1e-30)))).sum(1).mean()))
    scores = dict(mean_baseline=metrics(mean[None]), last_two_symbols=metrics(suffix_pred), readouts=[])
    target = np.log(truth[:n_train])
    target -= target.mean(1, keepdims=True)
    coords = np.array([[0, 0], [1, 0], [.5, .5*3**.5]])
    fig, axes = plt.subplots(2, len(DEPTHS), figsize=(16, 4.6), layout="constrained")
    estimates = {}
    for block in range(2):
        for depth in DEPTHS:
            X = states[:, depth-1, block].float().numpy()
            for fit_depth in sorted({3, depth}):
                fit_X = states[:n_train, fit_depth-1, block].float().numpy()
                decoder = Ridge(alpha=1.).fit(fit_X, target)
                p = softmax(decoder.predict(X[n_train:]), axis=1)
                scores["readouts"].append(dict(block=block+2, depth=depth, fit_depth=fit_depth,
                                               shuffled=metrics(p[shuffle]), **metrics(p)))
                if fit_depth == 3:
                    estimates[f"b{block+2}_t{depth}"] = p
            ax = axes[block, depth-min(DEPTHS)]
            points = estimates[f"b{block+2}_t{depth}"] @ coords
            exact = y @ coords
            ax.plot(*coords[[0, 1, 2, 0]].T, color=".4", lw=.8)
            ax.plot(np.stack((exact[:, 0], points[:, 0])), np.stack((exact[:, 1], points[:, 1])), color=".84", lw=.5)
            ax.scatter(*exact.T, s=4, c="black")
            ax.scatter(*points.T, s=5, c="#a94126")
            ax.set_title(f"Block {block+2} · pass {depth}", fontsize=9)
            ax.set_aspect("equal")
            ax.axis("off")
    fig.suptitle("Held-out Mess3 histories | exact filter (black) and decoder fitted at pass 3 (red)")
    fig.savefig(out/"beliefs.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(out/"heldout.npz", raw=raw[n_train:], truth=y, suffix_prediction=suffix_pred, **estimates)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=192)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=55177)
    args = p.parse_args()
    if min(args.train, args.test, args.batch) < 1:
        p.error("Train, test and batch counts must be positive")
    m = json.loads((args.capture/"manifest.json").read_text())
    model = load_checkpoint(m["commit"], m.get("packed_snapshot"))
    tok = AutoTokenizer.from_pretrained(m.get("packed_snapshot") or MODEL, revision=m["commit"])
    rng = np.random.default_rng(args.seed)
    proc = Process("p2_first_component", [load_process("p2").components[0]], [1], 33)
    raw, _ = proc.sample(args.train+args.test, 32, rng)
    truth = run_filter(proc, raw)["b"][:, -1]
    inputs = [tok.encode("Symbols:"+"".join(" "+"ABC"[s] for s in seq), add_special_tokens=False) for seq in raw]
    states = [None]*len(inputs)
    for length in sorted(set(map(len, inputs))):
        idx = [i for i, tokens in enumerate(inputs) if len(tokens) == length]
        for offset in range(0, len(idx), args.batch):
            group = idx[offset:offset+args.batch]
            result = features(model, torch.tensor([inputs[i] for i in group]))
            for i, x in zip(group, result, strict=True):
                states[i] = x
    args.out.mkdir(parents=True, exist_ok=False)
    scores = benchmark(torch.stack(states), raw, truth, args.train, rng, args.out)
    scores.update(model=MODEL, commit=m["commit"], seed=args.seed, train=args.train, test=args.test,
                  batch=args.batch, condition="p2 first component, 32 symbols", ridge_alpha=1)
    (args.out/"scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
