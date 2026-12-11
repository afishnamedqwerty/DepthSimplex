"""Test stronger open-loop transitions on the same compact physical interventions."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from linsys_event_composition import schedule, select_events
from linsys_family_audit import N, P, WINDOW, write
from linsys_family_fit import predict
from linsys_fiber_replay import PAIR_REFS, code_rotate, physical_pair, select_forecasts
from linsys_fiber_state import (
    Collector, H, K, ROLES, choose_windows, edit, event_vector, fit_transitions, groups, native_rollout, role_frames,
    roll, sham, sources, typed_state,
)
from linsys_natural_repairs import decode

SEED = 220201
DEPTH = 4
PROB = N * P
STATE_WIDTH = PROB + 2 * N * K
STEPS = ("ridge", "dense", "graph")
ARM_SET = ("identity", "row", "answer", "joint", "angle_sham")


@torch.no_grad()
def collect(collector, cases, axes):
    records = []
    for case, h, e, matrix, rhs, entries in cases:
        windows = choose_windows(entries, collector.random)
        roles = sorted({entries[i]["row"] for i in windows})
        if not roles:
            continue
        donor = sources(collector.model, collector.task, case, roles, 1, WINDOW)
        for i in windows:
            t, row = entries[i]["t"], entries[i]["row"]
            base = h[t]
            frames = role_frames(base, donor[row][t], matrix, row, collector.full)
            controls = {r: (loc, sham(frame, collector.full, collector.gen)) for r, (loc, frame) in frames.items()}
            edited = torch.stack([base, edit(base, frames, ["row"], axes), edit(base, frames, ["answer"], axes),
                                  edit(base, frames, ROLES, axes), edit(base, controls, ROLES, axes)])
            traces = native_rollout(collector.model, edited, e, matrix, rhs, max(H))
            records.append(dict(a=matrix, b=rhs, t=t, measured=traces))
    return records


def mlp(fin, hidden, out):
    return nn.Sequential(nn.Linear(fin, hidden), nn.SiLU(), nn.Linear(hidden, out))


def normalize(p):
    p = p.clamp_min(1e-5)
    return p / p.sum(-1, keepdim=True)


def residue_prob(p, a, b):
    uniform = torch.zeros_like(p)
    uniform[..., 0] = 1
    r = uniform
    for j in range(N):
        dist = torch.stack((uniform[:, j], p[:, j], p[:, j, [0, 2, 1]]), dim=1)
        selected = dist.gather(1, a[:, :, j, None].expand(-1, -1, P))
        r = sum(r.roll(k, -1) * selected[..., k, None] for k in range(P))
    targets = (torch.arange(P, device=p.device) + b[..., None]).remainder(P)
    return r.gather(-1, targets)


class Transition(nn.Module):
    def __init__(self, kind, scale):
        super().__init__()
        self.kind = kind
        self.register_buffer("scale", scale)
        if kind == "dense":
            self.dense = mlp(STATE_WIDTH + 2 * N * N + N * P + PROB + 1, 192, STATE_WIDTH)
        else:
            width = 32
            self.row = mlp(K + P + P + 1, width, width)
            self.answer = mlp(K + P + 1, width, width)
            self.update_row = mlp(4 * width, width, width)
            self.update_answer = mlp(4 * width, width, width)
            self.read_row = mlp(4 * width, width, K)
            self.read_answer = mlp(4 * width, width, K + P)

    def forward(self, z, a, b, time):
        p = z[..., :PROB].unflatten(1, (N, P))
        q = residue_prob(p, a, b)
        onehot = F.one_hot(b, P).float()
        t = time[:, None, None].float().expand(-1, N, 1) / 32
        edges = F.one_hot(a, P)[..., 1:].permute(0, 3, 1, 2).float()
        x = z / self.scale
        if self.kind == "dense":
            u = torch.cat((x, edges.flatten(1), onehot.flatten(1), q.flatten(1), t[:, 0]), 1)
            dz = self.dense(u) * self.scale
        else:
            hidden = x[:, PROB:].unflatten(1, (2, N, K))
            row = self.row(torch.cat((hidden[:, 0], q, onehot, t), -1))
            ans = self.answer(torch.cat((hidden[:, 1], p, t), -1))
            def aggregate(h, sender, adj):
                read = adj @ sender[:, None] / adj.sum(-1, keepdim=True).clamp_min(1)
                read1, read2 = read.unbind(1)
                return torch.cat((h, read1, read2, h.mean(1, keepdim=True).expand_as(h)), -1)
            reverse = edges.transpose(-1, -2)
            row = row + self.update_row(aggregate(row, ans, edges))
            ans = ans + self.update_answer(aggregate(ans, row, reverse))
            qrow = self.read_row(aggregate(row, ans, edges))
            qans = self.read_answer(aggregate(ans, row, reverse))
            dz = torch.cat((qans[..., :P].flatten(1), qrow.flatten(1), qans[..., P:].flatten(1)), 1) * self.scale
        proposed = z + dz
        return torch.cat((normalize(proposed[:, :PROB].unflatten(1, (N, P))).flatten(1),
                          proposed[:, PROB:].clamp(-4, 4)), 1)


def tensors(items, axes):
    z = torch.stack([typed_state(r["measured"]["p"], r["measured"]["group"], axes) for r in items])
    p = z[:, :1, 0, :PROB].expand_as(z[:, :, 0, :PROB])
    z = z.clone()
    z[:, :, 0, :PROB] = p
    return z, torch.stack([r["a"] for r in items]), torch.stack([r["b"] for r in items]), torch.tensor([r["t"] for r in items])


def seq(model, z, a, b, t, depth):
    length = z.shape[1]
    a = a.repeat_interleave(length, 0)
    b = b.repeat_interleave(length, 0)
    t = t.repeat_interleave(length)
    nodes = [z]
    for i in range(depth):
        z = model(z.flatten(0, 1), a, b, t + i).unflatten(0, (-1, length))
        nodes.append(z)
    return torch.stack(nodes, 2)


def loss(pred, target, scale):
    pd, td = pred[:, 1:] - pred[:, :1], target[:, 1:] - target[:, :1]
    p = (pred - target)[..., :PROB]
    d = (pd - td)[..., :PROB]
    h = ((pred - target) / scale)[..., PROB:]
    # Optimize signed effects while maintaining a well-defined clean transition.
    return p.square().mean() + 3 * d.square().mean() + .04 * h.square().mean()


def fit_model(kind, fit, cal, epochs):
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    z, a, b, t = fit
    v, va, vb, vt = cal
    model = Transition(kind, z.flatten(0, 2).std(0).clamp_min(.03))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    best = float("inf")
    checkpoints = []
    for epoch in range(epochs):
        for ix in torch.randperm(len(z), generator=gen).split(20):
            start = int(torch.randint(z.shape[2] - DEPTH, (1,), generator=gen))
            target = z[ix, :, start:start + DEPTH + 1]
            estimate = seq(model, target[:, :, 0], a[ix], b[ix], t[ix] + start, DEPTH)
            objective = loss(estimate[:, :, 1:], target[:, :, 1:], model.scale)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        with torch.no_grad():
            pred = seq(model, v[:, :, 0], va, vb, vt, DEPTH)[:, :, 1:, :PROB]
            actual = v[:, :, 1:DEPTH + 1, :PROB]
            error = ((pred[:, 1:] - pred[:, :1]) - (actual[:, 1:] - actual[:, :1])).abs().mean().item()
            checkpoints.append(error)
        if error < best:
            best, saved = error, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    print(kind, "minimum validation signed MAE", best, "epoch", checkpoints.index(best) + 1, flush=True)
    return model, checkpoints


def advance(method, fit, start, a, b, time, steps):
    if method == "ridge":
        return roll(start, a, b, time, {"pca": fit}, "pca", steps)
    z = torch.tensor(start).float()[None]
    t = torch.tensor([time])
    return seq(fit, z, a[None], b[None], t, steps)[0].numpy()


@torch.no_grad()
def bench(collector, cases, axes, methods, frozen, commits, measurements):
    model = collector.model
    for case, h, e, a, b, entries in cases:
        vectors = event_vector(entries, h, e, a, model, collector.rope, {"pca": axes})
        score = predict(frozen["events"]["pca"]["fit"], vectors["pca"])
        pair = select_events(entries, score)
        if not pair:
            continue
        times, rows = ([x[k] for x in pair] for k in ("t", "row"))
        t, second = times
        plans = schedule(rows)
        donor = sources(model, collector.task, case, rows, 2, WINDOW)
        frames = {i: {r: role_frames(h[i], donor[r][i], a, r, collector.full) for r in rows} for i in times}
        _, p = decode(model, h[t], N, P)
        z = typed_state(p, groups(h[t]), axes).numpy().astype(float)
        first_state = np.stack([code_rotate(z, r, frames[t].get(r), axes) for r, _ in plans])
        prediction = {}
        for label, transition in methods.items():
            mid = advance(label, transition, first_state, a, b, t, second - t)[:, -1]
            y = np.stack([code_rotate(x, r, frames[second].get(r), axes) for x, (_, r) in zip(mid, plans, strict=True)])
            prediction[label] = select_forecasts(advance(label, transition, y, a, b, second, max(H)))
        write(commits, dict(id=case["id"], family=case["family"], times=times, rows=rows, predictions=prediction))
        actual = physical_pair(model, h, e, a, b, times, plans, frames, axes)
        write(measurements, dict(id=case["id"], actual=actual))


def summarize(out):
    rows = [x | y for x, y in zip(
        map(json.loads,(out / "commitments.jsonl").read_text().splitlines()),
        map(json.loads,(out / "measurements.jsonl").read_text().splitlines()), strict=True)]
    report = {}
    for family in ("all", *sorted({r["family"] for r in rows})):
        cases = [r for r in rows if family in ("all", r["family"])]
        d = defaultdict(list)
        for r in cases:
            actual = np.asarray(r["actual"]["p"])
            p = {k: np.asarray(v) for k, v in r["predictions"].items()}
            p["zero"] = np.zeros_like(actual)
            for hi, h in enumerate(H):
                for name, pred in p.items():
                    check = []
                    for label, a, b in PAIR_REFS:
                        y, v = actual[a, hi] - actual[b, hi], pred[a, hi] - pred[b, hi]
                        effect, error = np.abs(y).sum(-1).mean() / 2, np.abs(v - y).sum(-1).mean() / 2
                        if effect >= .05:
                            check.append(error <= effect / 2)
                        d[h, name, label].append((effect, error))
                    if len(check) >= 2:
                        d[h, name, "complete"].append(all(check))
        table = {}
        for (h, name, comparison), values in d.items():
            if comparison == "complete":
                row = dict(eligible=len(values), passed=sum(map(int, values)))
            else:
                actual, error = np.asarray(values).T
                substantial = actual >= .05
                row = dict(effect=100 * actual.mean(), error=100 * error.mean(), eligible=int(substantial.sum()),
                           passed=int((substantial & (error <= actual / 2)).sum()))
            table.setdefault(str(h), {}).setdefault(comparison, {})[name] = row
        report[family] = dict(n=len(cases), result=table)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--fit", type=int, default=90)
    parser.add_argument("--test", type=int, default=22)
    args = parser.parse_args()
    from loopscape.linsys import LoopedTransformer, task
    from loopscape.linsys.model import _rope

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.frozen.read_text())
    axes = {r: torch.tensor(q, dtype=torch.float64) for r, q in frozen["basis"]["pca"].items()}
    collector = Collector(LoopedTransformer.from_checkpoint(args.checkpoint), task, _rope, out, seed=SEED)
    (out / "settings.json").write_text(json.dumps(dict(seed=SEED, codec="pca", epochs=args.epochs, fit=args.fit,
        test=args.test, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        codec_sha256=hashlib.sha256(args.frozen.read_bytes()).hexdigest(),
        teacher_modes=ARM_SET, unroll=DEPTH), indent=2) + "\n")
    with ((out / "qualification.jsonl").open("x", buffering=1) as q,
          (out / "commitments.jsonl").open("x", buffering=1) as pre,
          (out / "measurements.jsonl").open("x", buffering=1) as post):
        fit = collect(collector, collector.cases("fit", args.fit, args.fit, q), axes)
        cal = collect(collector, collector.cases("cal", 16, 12, q), axes)
        methods = {"ridge": fit_transitions(fit, {"pca": axes}, ("pca",))["pca"]}
        f, c = tensors(fit, axes), tensors(cal, axes)
        curves = {}
        for method in STEPS[1:]:
            methods[method], curves[method] = fit_model(method, f, c, args.epochs)
        torch.save({"ridge": methods["ridge"], **{m: methods[m].state_dict() for m in STEPS[1:]}}, out / "transitions.pt")
        (out / "fit.json").write_text(json.dumps(dict(training_cuts=len(fit), validation_cuts=len(cal), val=curves)) + "\n")
        del fit, cal
        bench(collector, collector.cases("test", args.test, 14, q), axes, methods, frozen, pre, post)
    summarize(out)


if __name__ == "__main__":
    main()
