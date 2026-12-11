"""Fit native-activation counterfactual monitors on disjoint lookup replay instances."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn

from inkling_semantic_lookup import kernel_fit


def tensors(rows, name, edge_sets):
    state = torch.stack([r["state"] for r in rows]).float()
    writes = torch.stack([r["writes"] for r in rows]).float()
    bank = torch.stack([r["bank"] for r in rows]).float()
    context = torch.tensor(
        [
            [
                r["contrast"] == "flip",
                r["condition"] == "identity",
                r["reference_event"],
                r["donor_event"],
                *[float(i == r["reference"]) for i in range(5)],
                *[float(i == r["donor_answer"]) for i in range(5)],
            ]
            for r in rows
        ]
    ).float()
    if name == "prompt":
        return context
    if name == "structured":
        readout = torch.tensor(
            [[r["clean_event_probe"] or 0.0, r["edited_event_probe"] or 0.0] for r in rows]
        )
        return torch.cat((context, readout), dim=1)
    if name == "shuffled":
        # Hold task contrast and intervention condition fixed while swapping the activation observation.
        order = list(range(len(rows)))
        strata = defaultdict(list)
        for i, r in enumerate(rows):
            strata[r["split"], r["contrast"], r["condition"]].append(i)
        for group in strata.values():
            for i, j in zip(group, group[1:] + group[:1], strict=True):
                order[i] = j
        state, writes, bank = state[order], writes[order], bank[order]
    if name in edge_sets:
        keep = torch.zeros(48)
        keep[edge_sets[name]] = 1
        bank = bank * keep[None, :, None]
    training = [i for i, r in enumerate(rows) if r["split"] == "train"]
    blocks = (context, state, writes, bank.flatten(1))
    return torch.cat(
        [
            v / (v[training] - v[training].mean(0)).square().sum(1).mean().sqrt().clamp_min(1e-5)
            for v in blocks
        ],
        dim=1,
    )


def fit_mlp(x, y, x_test):
    # Use only training instances for scales, early stopping settings, and feature compression.
    # The sample-space projection keeps the optimization tractable and shared across arms.
    mx = x.mean(0)
    scale = (x - mx).square().mean().sqrt().clamp_min(1.0e-6)
    x = (x - mx) / scale
    x_test = (x_test - mx) / scale
    q, s, _ = torch.linalg.svd(x @ x.T, full_matrices=False)
    k = min(32, int((s > 0.0001 * s.max()).sum()))
    if k < 1:
        return y.mean(0).expand(len(x_test), -1)
    weights = (x.T @ q[:, :k]) / s[:k].sqrt()
    x, x_test = (x @ weights) / s[:k].sqrt(), (x_test @ weights) / s[:k].sqrt()
    target_scale = y.square().mean().sqrt().clamp_min(1e-6)
    torch.manual_seed(842)
    net = nn.Sequential(nn.Linear(k, 24), nn.Tanh(), nn.Linear(24, y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.025)
    for _ in range(125):
        z = net(x)
        loss = (z - y / target_scale).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net(x_test).detach() * target_scale


def tv(delta):
    return delta.abs().sum(-1) / 2


def opening(row, pred, actual=False):
    """First audited depth with a donor-directed margin crossing on a flip case."""
    clean = torch.tensor([s["p"] for s in row["clean"]])
    clean = clean[1:] if actual else clean[:1].expand_as(pred)
    a, b = row["reference"], row["donor_answer"]
    if a == b:
        return None
    x = clean + pred
    for j, d in enumerate(row["depth"][1:]):
        if int(x[j].argmax()) == b and int(clean[j].argmax()) == a:
            return d
    return None


def analyze(out):
    # The replay script writes this local artifact, including tokenizer and NumPy-derived metadata.
    rows = torch.load(out / "lookup_features.pt", map_location="cpu", weights_only=False)
    supplemental = out / "heldout_pairs/lookup_features.pt"
    if supplemental.exists():
        extra = torch.load(supplemental, map_location="cpu", weights_only=False)
        assert all(r["split"] == "test" for r in extra)
        assert {r["group"] for r in rows}.isdisjoint(r["group"] for r in extra)
        rows.extend(extra)
    maps = json.loads((out / "lookup_masks.json").read_text())
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in test)
    data = train + test
    deltas = torch.tensor(
        [
            [
                [a - b for a, b in zip(ed["p"], cl["p"], strict=True)]
                for cl, ed in zip(r["clean"], r["edited"], strict=True)
            ]
            for r in data
        ]
    )
    y = deltas[:, 1:].flatten(1)
    nt = len(train)
    eval_delta = deltas[nt:, 1:]
    edge_sets = {k + "12": p[:12] for k, p in maps.items()}
    edge_sets["random12"] = torch.randperm(48, generator=torch.Generator().manual_seed(667))[:12].tolist()
    predictions = {
        "unchanged": torch.zeros_like(eval_delta),
        "pass3_coda_persistence": deltas[nt:, :1].expand_as(eval_delta),
    }
    for name in ("prompt", "structured", "all", "shuffled", *edge_sets.keys()):
        x = tensors(data, name, edge_sets)
        if name in ("prompt", "structured"):
            w, b = kernel_fit(x[:nt], y[:nt], penalty=0.15)
            estimates = x[nt:] @ w + b
        else:
            estimates = fit_mlp(x[:nt], y[:nt], x[nt:])
        estimates = estimates.reshape_as(eval_delta)
        predictions[name] = estimates - estimates.mean(-1, keepdim=True)
    scored = {}
    changed = torch.tensor([r["condition"] != "identity" for r in test])
    with (out / "oracle_predictions.jsonl").open("w", buffering=1) as f:
        for name, pred in predictions.items():
            error = tv(pred - eval_delta)
            ref_signal = tv(eval_delta)
            direction = (pred * eval_delta).sum(-1) > 0
            eligible = ref_signal > 1.0e-6
            actual_event = [opening(row, d, actual=True) for row, d in zip(test, eval_delta, strict=True)]
            timing = [opening(row, d) for row, d in zip(test, pred, strict=True)]
            scored[name] = dict(
                mean_tv=float(error.mean()),
                mean_nonidentity_tv=float(error[changed].mean()),
                mean_by_depth=error.mean(0).tolist(),
                direction=int((direction & eligible).sum()),
                eligible=int(eligible.sum()),
                timing_correct=sum(a == b for a, b in zip(timing, actual_event, strict=True)),
                actual_flips=sum(v is not None for v in actual_event),
                predicted_flips=sum(v is not None for v in timing),
                exact_detected=sum(
                    a is not None and a == b for a, b in zip(timing, actual_event, strict=True)
                ),
            )
            for j, row in enumerate(test):
                f.write(
                    json.dumps(
                        dict(
                            group=row["group"],
                            condition=row["condition"],
                            contrast=row["contrast"],
                            monitor=name,
                            depth=row["depth"][1:],
                            predicted_delta=pred[j].tolist(),
                            actual_delta=eval_delta[j].tolist(),
                            error_tv=error[j].tolist(),
                            actual_first_flip=actual_event[j],
                            predicted_first_flip=timing[j],
                        )
                    )
                    + "\n"
                )
    (out / "oracle_summary.json").write_text(
        json.dumps(dict(train=len(train), test=len(test), summary=scored), indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.out)


if __name__ == "__main__":
    main()
