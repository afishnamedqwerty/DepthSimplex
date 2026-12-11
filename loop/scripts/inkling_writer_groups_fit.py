"""Fit a passive route rank and frozen counterfactual decoders on design prefixes."""

import argparse
import json
from pathlib import Path

import torch

from inkling_native_ledger import references, ridge
from inkling_writer_groups import CONTRASTS, NREADERS, SEED, STEPS


def features(rows):
    # The last three coordinates are source-specific write norm, total attention
    # write norm, and actual attention weight. The slope is shared across sites.
    return rows[..., -3:]


def fit_rank(rows):
    x = torch.stack([features(r["features"]) for r in rows])
    center, scale = x.mean((0, 1, 2)), x.std((0, 1, 2)).clamp_min(0.01)
    dx = (x - center) / scale
    samples, outcomes = [], []
    for i, row in enumerate(rows):
        target = row["groups"]["writer"]
        magnitude = (target.abs().sum(-1) * 50).max().clamp_min(1.0)
        for key, mask in row["mask"].items():
            if mask.all():
                continue
            k = mask.float().mean()
            memberships = mask.float() - k
            static = memberships.mean(0)
            ports = (memberships[..., None] * dx[i]).mean((0, 1))
            nuisance = torch.nn.functional.one_hot(torch.tensor(i), len(rows)).float()
            samples.append(torch.cat((static, ports, torch.stack((k, k.square())), nuisance)))
            delta = row["groups"][key + "_install"] - target
            outcomes.append(torch.log1p((delta.abs().sum(-1) * 50).max() / magnitude))
    a, b = torch.stack(samples), torch.stack(outcomes)
    gram = a.T @ a
    lambdas = torch.tensor([0.7] * NREADERS + [0.04] * dx.shape[-1] + [0.03] * (2 + len(rows)))
    static_columns = torch.ones(a.shape[1], dtype=torch.bool)
    static_columns[NREADERS : NREADERS + dx.shape[-1]] = False
    a0 = a[:, static_columns]
    coeff = torch.linalg.solve(gram + torch.diag(lambdas), a.T @ b)
    fixed = torch.linalg.solve(a0.T @ a0 + torch.diag(lambdas[static_columns]), a0.T @ b)
    return dict(
        center=center,
        scale=scale,
        static=-fixed[:NREADERS],
        dynamic=-coeff[:NREADERS],
        slopes=-coeff[NREADERS : NREADERS + dx.shape[-1]],
    )


def route_scores(x, rank):
    x = (features(x) - rank["center"]) / rank["scale"]
    return dict(
        dynamic=rank["dynamic"] + x @ rank["slopes"],
        fixed=rank["static"].expand(STEPS, -1),
        attention=x[..., -1],
    )


def scope(scores, k):
    return scores.argsort(dim=1, descending=True, stable=True).argsort(dim=1) < k


COHORTS = ((1, 0), (0, 2), (1, 2), (2, 1))


def read_features(case, projection):
    writers, charts = case["writers"], case["charts"]
    words = [case["info"]["history"], *case["info"]["donors"]]
    symbolic = torch.tensor([references(w)[:2].tolist() for w in words])
    model = {name: [] for name in ("simplex", "writer", "analytic")}
    for arrangement in COHORTS:
        x = [[], [], []]
        for t, donor in enumerate(arrangement):
            x[0].append(charts[donor, :, t] - charts[0, :, t])
            x[1].append((writers[donor, t] - writers[0, t]) @ projection)
            x[2].append(symbolic[donor, t] - symbolic[0, t])
        for dst, src in zip(model.values(), x, strict=True):
            dst.append(torch.stack(src).flatten())
    return {k: torch.stack(v) for k, v in model.items()}


def normalize_signed(recipes):
    shape = recipes.reshape(4, STEPS, 3, 3)
    shape = shape - shape.mean(-1, keepdim=True)
    shape[1, 0] = 0
    zero = torch.zeros_like(shape[:1])
    values = torch.cat((zero, shape), dim=0)
    return torch.stack([values[a] - values[b] for a, b in CONTRASTS])


def predict(case, model):
    f = read_features(case, model["projection"])
    return {k: normalize_signed(x @ w + b) for k, x in f.items() for w, b in [model["heads"][k]]}


def fit(root):
    all_rows = torch.load(root / "design.pt", weights_only=True)
    train = [r for r in all_rows if r["role"] == "fit"]
    verify = [r for r in all_rows if r["role"] == "verify"]
    rank = fit_rank(train)
    size = train[0]["writers"].shape[-1]
    projection = torch.randn(size, 6, generator=torch.Generator().manual_seed(SEED)) / size**0.5
    f = [read_features(r, projection) for r in train]
    Y = torch.cat([r["groups"]["writer"][[0, 1, 2, 5]].clone() for r in train])
    # Convert the reversal contrast to the raw fourth recipe against clean.
    y = Y.reshape(len(train), 4, STEPS, 3, 3)
    y[:, 3] = y[:, 2] - y[:, 3]
    y = y.flatten(0, 1).flatten(1)
    signed = dict(projection=projection, heads={p: ridge(torch.cat([m[p] for m in f]), y, 0.2) for p in f[0]})
    stats = {k: [] for k in (*signed["heads"], "zero")}
    for row in verify:
        truth = row["groups"]["writer"]
        forecasts = predict(row, signed) | {"zero": torch.zeros_like(truth)}
        for k, q in forecasts.items():
            stats[k].append((q - truth).abs().sum(-1).mean().item() * 50)
    summary = dict(
        train_histories=len(train),
        verify_histories=len(verify),
        reader_slopes=rank["slopes"].tolist(),
        nominal_reader_order=rank["static"].argsort(descending=True).tolist(),
        verify_signed_tv={k: sum(v) / len(v) for k, v in stats.items()},
    )
    torch.save(dict(rank=rank, signed=signed), root / "fit.pt")
    (root / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    fit(p.parse_args().root)
