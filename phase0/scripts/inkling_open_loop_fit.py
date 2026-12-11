"""Learn unpatched writer dynamics under a known intervention from clean taps."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from inkling_native_ledger import STEPS, p_read, ridge
from inkling_open_loop import SEED, assignments, prior
from inkling_writer_groups import partition_projections

RANK = 32
LATENT = 64
KINDS = ("simplex", "enriched")


class Transition(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.encode = nn.Linear(inputs, LATENT)
        self.recur = nn.GRU(LATENT, LATENT, batch_first=True)
        self.decode = nn.Linear(LATENT, RANK * 2)

    def forward(self, features):
        h, _ = self.recur(self.encode(features).tanh())
        return self.decode(h).unflatten(-1, (2, RANK))


def state_bases(rows, probes):
    residuals, effects = [[], []], [[], []]
    for row in rows:
        state = row["states"]
        for b in range(2):
            values = row["bank"][:, :, b].reshape(-1, state.shape[-1])
            q = probes[b]
            residuals[b].append(values - (values @ q) @ q.T)
            for lane, (family, mode) in enumerate(row["labels"], 1):
                a = assignments(family, mode)
                active = a.ne(0).any(1).cumsum(0).gt(0) & a[:, b].eq(0)
                effects[b].append((state[lane, :, b] - state[0, :, b])[active])
    residual = torch.stack([torch.pca_lowrank(torch.cat(a), q=16, center=True)[2][:, :12] for a in residuals])
    directions = torch.stack(
        [torch.pca_lowrank(torch.cat(a), q=RANK + 8, center=False)[2][:, :RANK] for a in effects]
    )
    return residual, directions


def case_features(row, a, coordinates):
    bank = row["bank"]
    t, j = torch.arange(STEPS)[:, None], torch.arange(2)[None, :]
    clean = bank[0]
    staged = bank[a, t, j]
    charts = []
    for head in coordinates["heads"]:
        for b in range(2):
            p = p_read(clean[:, b], head[b])
            charts.extend((p, p_read(staged[:, b], head[b]) - p))
    clock = torch.eye(STEPS)
    symbols = F.one_hot(torch.tensor(["ABC".index(c) for c in row["info"]["history"][-STEPS:]]), 3).float()
    semantic = torch.cat((*charts, a.ne(0).float(), clock, symbols), dim=1)
    bases = coordinates["residual"]
    clean_fiber = torch.einsum("tbd,bdk->tbk", clean, bases).flatten(1)
    edited_fiber = torch.einsum("tbd,bdk->tbk", staged - clean, bases).flatten(1)
    reader = row["reader"]
    read = torch.cat((reader.norm(dim=-1).log1p(), reader.mean(1)), dim=-1)
    return torch.cat((semantic, clean_fiber, edited_fiber, read), dim=1), semantic.shape[-1]


def prepare(rows, coords):
    items = []
    for r in rows:
        for lane, (family, mode) in enumerate(r["labels"], 1):
            a = assignments(family, mode)
            x, size = case_features(r, a, coords)
            delta = r["states"][lane] - r["states"][0]
            y = torch.einsum("tbd,bdk->tbk", delta, coords["directions"])
            valid = a.ne(0).any(1).cumsum(0).gt(0)[:, None] & a.eq(0)
            items.append((x, y, valid))
    return tuple(torch.stack(v) for v in zip(*items, strict=True)), size


def normalize(x, fit, kind):
    z = (x - fit["mean"]) / fit["scale"]
    if kind == "simplex":
        z[..., fit["semantic_size"] :] = 0
    return z


def linear_inputs(x):
    # At each cut the linear competitor receives the observed prefix only.
    causal = torch.ones(STEPS, STEPS).tril()
    return (x.unsqueeze(-3) * causal[..., None]).flatten(-2)


def train_model(train, verify, inputs, kind, fit):
    x, y, valid = train
    vx, vy, vv = verify
    x = normalize(x, fit, kind)
    vx = normalize(vx, fit, kind)
    p = Transition(inputs)
    opt = torch.optim.AdamW(p.parameters(), lr=0.002, weight_decay=0.025)
    best = float("inf")
    curves = []
    snapshot = None
    for step in range(180):
        ix = torch.randperm(len(x))[:72]
        mask = valid[ix]
        prediction = p(x[ix])
        loss = F.smooth_l1_loss(prediction[mask], (y[ix] / fit["latent_scale"])[mask], beta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 10 == 0:
            with torch.no_grad():
                error = float(((p(vx) * fit["latent_scale"] - vy)[vv]).square().mean())
            curves.append(error)
            if error < best:
                best = error
                snapshot = {name: w.detach().clone() for name, w in p.state_dict().items()}
    return snapshot, curves


def linear(train, fit):
    x, y, valid = train
    inputs = linear_inputs(normalize(x, fit, "enriched"))
    return [
        ridge(inputs[valid[:, :, b]], (y / fit["latent_scale"])[:, :, b][valid[:, :, b]], 0.25)
        for b in range(2)
    ]


def endpoint_fits(rows, fit):
    features, labels, masks = [], [], []
    for r in rows:
        for lane, (family, mode) in enumerate(r["labels"], 1):
            a = assignments(family, mode)
            x, _ = case_features(r, a, fit["coordinates"])
            features.append(x)
            labels.append((r["outputs"][lane] - r["outputs"][0]).flatten(-2))
            masks.append(a.ne(0).any(1).cumsum(0).gt(0))
    x, y, mask = (torch.stack(z) for z in (features, labels, masks))
    return {k: ridge(linear_inputs(normalize(x, fit, k))[mask], y[mask], 0.35) for k in KINDS}


def direct_forecasts(row, family, mode, fit):
    a = assignments(family, mode)
    x, _ = case_features(row, a, fit["coordinates"])
    mask = a.ne(0).any(1).cumsum(0).gt(0)
    predictions = {}
    for k, (w, b) in fit["endpoints"].items():
        q = (linear_inputs(normalize(x, fit, k)) @ w + b).unflatten(-1, (3, 3))
        predictions[k] = (q - q.mean(-1, keepdim=True)) * mask[:, None, None]
    return predictions


def predictors(fit):
    models = {}
    for k in KINDS:
        m = Transition(fit["mean"].numel())
        m.load_state_dict(fit["models"][k])
        models[k] = m.eval().requires_grad_(False)
    return models


@torch.no_grad()
def predict(row, family, mode, fit, models):
    a = assignments(family, mode)
    x, _ = case_features(row, a, fit["coordinates"])
    unknown = a.ne(0).any(1).cumsum(0).gt(0)[:, None] & a.eq(0)
    values = {k: m(normalize(x[None], fit, k))[0] for k, m in models.items()}
    linear_x = linear_inputs(normalize(x, fit, "enriched"))
    values["ridge"] = torch.stack([linear_x @ w + b for w, b in fit["linear"]], dim=1)
    lifted = {
        k: torch.einsum(
            "tbk,bdk->tbd", v * fit["latent_scale"] * unknown[..., None], fit["coordinates"]["directions"]
        )
        for k, v in values.items()
    }
    lifted["known"] = torch.zeros_like(row["bank"][0])
    return lifted


def fit(root):
    torch.manual_seed(SEED)
    rows = torch.load(root / "train.pt", weights_only=True)
    train_rows = [r for r in rows if r["role"] == "fit"]
    verify_rows = [r for r in rows if r["role"] == "verify"]
    _, _, heads = prior()
    residual, bases = state_bases(train_rows, partition_projections(heads["writer"]))
    coordinates = dict(heads=heads["writer"], residual=residual, directions=bases)
    train, dims = prepare(train_rows, coordinates)
    verify, _ = prepare(verify_rows, coordinates)
    x, y, valid = train
    scale = torch.stack([y[:, :, b][valid[:, :, b]].std(0).clamp_min(0.25) for b in range(2)])
    fit = dict(
        mean=x.mean((0, 1)),
        scale=x.std((0, 1)).clamp_min(0.005),
        latent_scale=scale,
        semantic_size=dims,
        coordinates=coordinates,
        models={},
    )
    curves = {}
    for k in KINDS:
        torch.manual_seed(SEED)
        fit["models"][k], curves[k] = train_model(train, verify, x.shape[-1], k, fit)
    fit["linear"] = linear(train, fit)
    fit["endpoints"] = endpoint_fits(train_rows, fit)
    torch.save(fit, root / "model.pt")
    (root / "fit.json").write_text(
        json.dumps(
            dict(
                train_histories=len(train_rows),
                verify_histories=len(verify_rows),
                fit_programs=len(x),
                representation_rank=RANK,
                input_dim=x.shape[-1],
                simplex_input_dim=dims,
                verify_curves=curves,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    fit(p.parse_args().root)
