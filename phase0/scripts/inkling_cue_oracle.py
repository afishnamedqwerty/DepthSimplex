"""Predict held-out cue interchange effects from activation data available before either branch."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def fit_oracle(x, y, others, nonlinear=False):
    x = torch.as_tensor(x).float()
    center = x.mean(0)
    spread = x.std(0, unbiased=False).clamp_min(0.05)
    x = (x - center) / spread
    other = [(m - center) / spread for m in others]
    if not nonlinear:
        gram = x.T @ x
        penalty = 0.02 * gram.diag().mean().clamp_min(0.001)
        w = torch.linalg.solve(gram + penalty * torch.eye(x.shape[1]), x.T @ (y - y.mean(0)))
        return [m @ w + y.mean(0) for m in other]
    # All choices and centering statistics are fixed before the held-out outcomes are read.
    scale = y.square().mean().sqrt().clamp_min(0.005)
    estimates = []
    for seed in (29, 73, 127):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 2)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=0.06)
        for _ in range(180):
            loss = (net(x) - y / scale).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        estimates.append([net(m).detach() * scale for m in other])
    return [torch.stack(v).mean(0) for v in zip(*estimates, strict=True)]


def arrays(rows, fit_rows, name, order):
    mask = torch.tensor([r["mask"] for r in rows]).float()
    cue = torch.tensor([r["preanswer_cue"] for r in rows]).float()
    cue[..., 5] = 1 - cue[..., 5]
    cue[..., 11] = 1 - cue[..., 11]
    sign = torch.tensor([1 - 2 * r["recipient_mode"] for r in rows]).float()
    prompt = torch.tensor(
        [
            [
                r["recipient_mode"],
                r["source_mode"],
                r["family"] == "context",
                r["cue_offset"] == -1,
                r["channel"] == "keys",
                r["channel"] == "values",
            ]
            for r in rows
        ]
    ).float()
    recipe = torch.cat((prompt, mask, mask * sign[:, None], mask.mean(-1, keepdim=True)), 1)
    clean = torch.tensor([[*r["clean"], *r["natural_donor"]] for r in rows]).float()
    baseline = torch.cat((recipe, clean), 1)
    if name in ("prompt", "prompt_mlp"):
        return recipe
    if name in ("clean_logits", "clean_logits_mlp"):
        return baseline
    if name == "shuffled":
        grouped = defaultdict(list)
        for i, r in enumerate(rows):
            grouped[r["split"], r["recipient_mode"], r["family"], r["condition"]].append(i)
        ix = list(range(len(rows)))
        for v in grouped.values():
            for a, b in zip(v, v[1:] + v[:1], strict=True):
                ix[a] = b
        cue = cue[ix]
    cue = cue * mask[:, :, None]
    for i, r in enumerate(rows):
        if r["channel"] == "keys":
            cue[i, :, 6:] = 0
        elif r["channel"] == "values":
            cue[i, :, :6] = 0
    if name == "geometry":
        idx = [i for i in fit_rows if rows[i]["condition"] == "full"]
        # The cue's semantic axis comes from clean recipient/donor differences and declared modes.
        # The regression on that axis sees empirical training replay effects separately.
        axis = torch.nn.functional.normalize((cue[idx] * sign[idx, None, None]).mean(0), dim=-1)
        z = (cue * axis).sum(-1)
        return torch.cat((baseline, z, z * sign[:, None]), 1)
    if name in ("selected4", "random4", "selected8", "random8"):
        k = int(name[-1])
        selection = (
            order[:k]
            if name.startswith("selected")
            else torch.randperm(mask.shape[-1], generator=torch.Generator().manual_seed(4913))[:k]
        )
        cue = cue[:, selection]
    context = recipe if name == "activations_no_logits" else baseline
    return torch.cat((context, cue.flatten(1)), 1)


def summarize(out):
    rows = read(out / "hard_replays.jsonl")
    order = torch.tensor(json.loads((out / "mask.json").read_text())["indices"])
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    train = [i for i, r in enumerate(rows) if r["split"] == "oracle_train" and r["group"] not in (16, 19)]
    cal = [i for i, r in enumerate(rows) if r["split"] == "oracle_train" and r["group"] in (16, 19)]
    assert train and cal and test
    grouper = lambda ix: sorted({rows[i]["group"] for i in ix})
    assert not set(grouper(train)) & set(grouper(test))
    base = torch.tensor([r["clean"] for r in rows]).float()
    actual = torch.tensor([r["edited"] for r in rows]).float()
    delta = actual - base
    predictions = {"unchanged": (torch.zeros_like(delta[cal]), torch.zeros_like(delta[test]))}
    methods = (
        "prompt",
        "prompt_mlp",
        "clean_logits",
        "clean_logits_mlp",
        "geometry",
        "all",
        "activations_no_logits",
        "shuffled",
        "selected4",
        "random4",
        "selected8",
        "random8",
    )
    for n in methods:
        design = arrays(rows, train, n, order)
        predictions[n] = fit_oracle(
            design[train],
            delta[train],
            [design[cal], design[test]],
            nonlinear=n not in ("prompt", "clean_logits", "geometry"),
        )
    actual_test = actual[test]
    clean_test = base[test]
    substantial = delta[test].abs() >= 0.05
    truth = (actual_test >= 0.5) != (clean_test >= 0.5)
    valid = torch.tensor([[a in r["ids"] for a in r["greedy"]] for r in (rows[i] for i in test)])
    qualified_mass = torch.tensor([r["mass"] for r in (rows[i] for i in test)]) >= 0.35
    opposite = torch.tensor([rows[i]["source_mode"] != rows[i]["recipient_mode"] for i in test])
    clean_map = {
        (r["group"], r["family"], r["alias"], r["bit"]): r["exact_top"]
        for r in read(out / "qualification.jsonl")
    }
    clean_valid = torch.tensor(
        [
            all(
                clean_map[rows[i]["group"], rows[i]["family"], rows[i]["recipient_mode"] * 2, b]
                for b in (0, 1)
            )
            for i in test
        ]
    )
    complete = truth.all(-1) & valid.all(-1) & qualified_mass.all(-1) & opposite & clean_valid
    scores = {}
    with (out / "oracle_predictions.jsonl").open("w", buffering=1) as sink:
        for name, (cp, ep) in predictions.items():
            # An empirical interval from calibration groups. Repeated arms are dependent, so coverage is descriptive.
            cal_err = ((base[cal] + cp).clamp(0, 1) - actual[cal]).abs().flatten()
            margin = torch.quantile(cal_err, 0.9)
            forecasts = (base[test] + ep).clamp(0, 1)
            errors = (forecasts - actual_test).abs()
            flip = (forecasts >= 0.5) != (clean_test >= 0.5)
            calc = flip.all(-1) & opposite
            certain = (forecasts - 0.5).abs() > margin
            aligned = ((forecasts - clean_test) * delta[test]) > 0
            phase = {
                k: float(errors[torch.tensor([rows[i]["family"] == k for i in test])].mean())
                for k in ("alias", "context")
            }
            scores[name] = dict(
                tv=float(errors.mean()),
                by_family=phase,
                substantial_tv=float(errors[substantial].mean()),
                direction=int((aligned & substantial).sum()),
                direction_count=int(substantial.sum()),
                candidate_flips=int(truth.sum()),
                candidate_flip_true_positive=int((flip & truth).sum()),
                candidate_flip_false_positive=int((flip & ~truth).sum()),
                observed_complete=int(complete.sum()),
                predicted_complete=int(calc.sum()),
                correct_complete=int((calc & complete).sum()),
                calibration_radius=float(margin),
                certainty_coverage=float(certain.float().mean()),
                interval_empirical=float((errors <= margin).float().mean()),
            )
            for j, i in enumerate(test):
                r = rows[i]
                sink.write(
                    json.dumps(
                        dict(
                            method=name,
                            group=r["group"],
                            family=r["family"],
                            recipient_mode=r["recipient_mode"],
                            condition=r["condition"],
                            predicted=forecasts[j].tolist(),
                            actual=r["edited"],
                            clean=r["clean"],
                            predicted_complete=bool(calc[j]),
                            actual_complete=bool(complete[j]),
                        )
                    )
                    + "\n"
                )
    result = dict(
        train_groups=grouper(train),
        calibration_groups=grouper(cal),
        test_groups=grouper(test),
        train_cases=len(train),
        calibration_cases=len(cal),
        test_cases=len(test),
        models=scores,
    )
    (out / "oracle_summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summarize(p.parse_args().out)


if __name__ == "__main__":
    main()
