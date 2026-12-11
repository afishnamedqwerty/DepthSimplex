"""Fit a signed response model to physical reader coalitions, then train a nested mask."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from inkling_causal_ledger import BUDGETS, CONTRASTS, SEED
from inkling_native_ledger import EVENTS, STEPS
from phase0.analysis.mattr import sigmoid_topk


def features(row):
    reads = row["reads"].transpose(0, 1).flatten(1)
    strengths = row["reads"].norm(dim=-1).T.log1p()
    attention = row["attention"].T
    timing = torch.tensor([v for e in row["pair"] for v in EVENTS[e]], dtype=torch.float32) / 4
    return torch.cat((reads, strengths, attention, timing.expand(reads.shape[0], -1)), dim=1)


def support(pair):
    first, second = [EVENTS[e][0] for e in pair]
    onset = torch.tensor([first, second, first, second, first, first])
    return torch.arange(STEPS)[None, :] >= onset[:, None]


class Response(nn.Module):
    def __init__(self, units, inputs):
        super().__init__()
        width = 24
        outputs = len(CONTRASTS) * STEPS * 9
        self.encoder = nn.Linear(inputs, width)
        self.site = nn.Parameter(torch.zeros(units, width))
        self.local_effect = nn.Linear(width, outputs, bias=False)
        self.group_effect = nn.Sequential(
            nn.Linear(3 * (width + 1), 36), nn.Tanh(), nn.Linear(36, outputs, bias=False)
        )

    def forward(self, x, mask, valid):
        batch, readers = mask.shape
        # The additive term estimates signed site effects. The second term uses pooled
        # pass-specific activations to allow responses to depend on the reader coalition.
        state = torch.tanh(self.encoder(x) + self.site)
        local = (self.local_effect(state) * mask[..., None]).sum(1) / readers
        groups = torch.cat((state, torch.ones_like(state[..., :1])), dim=-1)
        groups = (groups * mask[..., None]).reshape(batch, 3, readers // 3, -1).mean(2).flatten(1)
        interaction = self.group_effect(groups) * mask.mean(1, keepdim=True)
        effect = (local + interaction).reshape(batch, len(CONTRASTS), STEPS, 3, 3)
        effect = effect - effect.mean(-1, keepdim=True)
        return effect * valid[..., None, None]


def prepared(rows):
    copies = [len(x["mask"]) for x in rows]
    x = torch.cat([features(r).expand((n, -1, -1)) for r, n in zip(rows, copies, strict=True)])
    valid = torch.cat([support(r["pair"]).expand((n, -1, -1)) for r, n in zip(rows, copies, strict=True)])
    return x, torch.cat([r["mask"] for r in rows]).float(), valid, torch.cat([r["effect"] for r in rows])


def rank_scores(response, x, valid, target, scale):
    # Hard pixel budget in the forward calculation and a sigmoid-top-k gradient.
    # The targets are the actual all-reader replays for these design histories.
    scores = nn.Parameter(torch.linspace(0, 0.02, x.shape[1]))
    opt = torch.optim.Adam([scores], lr=0.03)
    for step in range(360):
        k = BUDGETS[step % (len(BUDGETS) - 1)]
        soft = sigmoid_topk(scores, k, iters=24)
        selected = torch.zeros_like(scores).scatter(0, scores.topk(k).indices, 1.0)
        gate = selected + soft - soft.detach()
        est = response(x, gate.expand(len(x), -1), valid)
        loss = F.smooth_l1_loss(est / scale, target / scale, beta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return scores.detach()


def fit(root):
    torch.manual_seed(SEED)
    rows = torch.load(root / "training.pt", weights_only=True) + torch.load(
        root / "training_singletons.pt", weights_only=True
    )
    prefixes = sorted({x["history"][:3] for x in rows})
    held = set(prefixes[1::5])
    train = [r for r in rows if r["history"][:3] not in held]
    check = [r for r in rows if r["history"][:3] in held]
    X, M, V, Y = prepared(train)
    center, spread = X.mean((0, 1)), X.std((0, 1)).clamp_min(0.015)
    scale = Y.square().mean((0, 1, 2, 4)).sqrt().clamp_min(0.008).view(1, 1, 1, 3, 1)
    x = (X - center) / spread
    model = Response(x.shape[1], x.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.04)
    # Train with history-balanced batches. Each physical packet contributes equally.
    rng = torch.Generator().manual_seed(SEED)
    for step in range(560):
        idx = torch.randperm(len(X), generator=rng)[:64]
        est = model(x[idx], M[idx], V[idx])
        loss = F.smooth_l1_loss(est / scale, Y[idx] / scale, beta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.requires_grad_(False)
    with torch.no_grad():
        cx, cm, cv, cy = prepared(check)
        held_estimate = model((cx - center) / spread, cm, cv)
        held_tv = (held_estimate - cy).abs().sum(-1) * 50
        baseline = (
            cm.mean(1)[:, None, None, None, None]
            * cy.reshape(-1, 7, *cy.shape[1:])[:, 0].repeat_interleave(7, dim=0)
            - cy
        ).abs().sum(-1) * 50
    # Use one all-reader packet per design history. Both physical packets can carry
    # different lane-layout rounding, so the first packet is the frozen rank target.
    first_packet = {}
    for row in train:
        first_packet.setdefault(row["history"], row)
    design = list(first_packet.values())
    dx = (torch.stack([features(r) for r in design]) - center) / spread
    dv = torch.stack([support(r["pair"]) for r in design])
    dy = torch.stack([r["effect"][0] for r in design])
    mask_scores = rank_scores(model, dx, dv, dy, scale)
    order = mask_scores.argsort(descending=True)
    torch.save(
        dict(
            response=model.state_dict(),
            scores=mask_scores,
            order=order,
            center=center,
            spread=spread,
            scale=scale,
        ),
        root / "effect_mask.pt",
    )
    (root / "fit.json").write_text(
        json.dumps(
            dict(
                order=order.tolist(),
                training_histories=len(design),
                surrogate_check_prefixes=sorted(held),
                surrogate_check_histories=len({r["history"] for r in check}),
                surrogate_check_tv=float(held_tv.mean()),
                uniform_fraction_check_tv=float(baseline.mean()),
                trained_effect_rows=len(X),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    fit(p.parse_args().root)
