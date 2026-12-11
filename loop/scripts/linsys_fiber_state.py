"""Learn predictive coordinates from decoder-equivalent causal pairs in GF(3)."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from linsys_decoder_fibers import decoder_space
from linsys_family_audit import (
    LENGTH, N, P, ROW, WINDOW, audit_panel, attention_features, event_panel, generate,
    public_features, support, trajectory, write,
)
from linsys_family_fit import constraint_beliefs, fit_ridge, predict, probabilities
from linsys_natural_repairs import decode

SEED = 91872
K = 8
H = (1, 4, 8)
METHODS = ("simplex", "random", "pca", "causal")
ROLES = ("row", "answer")


def null(x, basis):
    return x - (x @ basis) @ basis.T


def plane(a, b):
    """Return two unit directions, cosine, and sine; identity for degenerate pairs."""
    a, b = a.double(), b.double()
    u = a / a.norm().clamp_min(1e-20)
    v = b / b.norm().clamp_min(1e-20)
    c = (u @ v).clamp(-1, 1)
    w = v - c * u
    if min(float(a.norm()), float(b.norm()), float(w.norm())) < 1e-9:
        return torch.zeros_like(u), torch.zeros_like(u), 1., 0.
    return u, w / w.norm(), float(c), float(w.norm())


def rotate(x, frame):
    u, w, c, s = frame
    orig = x.double()
    q, r = orig @ u, orig @ w
    return (orig + ((c - 1) * q - s * r)[..., None] * u + (s * q + (c - 1) * r)[..., None] * w).to(x)


def projected(frame, basis):
    u, w, c, s = frame
    # Project source and target rays, keeping the code dimensionality fixed.
    return plane(u @ basis, (c * u + s * w) @ basis)


def sham(frame, full_basis, generator):
    u, _, c, s = frame
    w = null(torch.randn(u.shape, dtype=u.dtype, generator=generator), full_basis)
    w -= (w @ u) * u
    return u, w / w.norm().clamp_min(1e-12), c, s


def groups(x):
    rows = x[..., :N * ROW, :].unflatten(-2, (N, ROW)).mean(-2)
    return torch.cat((rows, x[..., -N:, :]), -2)


def role_frames(base, donor, matrix, row, basis):
    s = support(matrix[row], row)
    eq, ans = s["equation"], s["answers"]
    parts = [(eq, "row"), (ans, "answer")]
    return {kind: (ix, plane(null(base[ix].double().mean(0), basis),
                             null(donor[ix].double().mean(0), basis))) for ix, kind in parts}


def edit(base, frames, modes, codec=None):
    x = base.clone()
    for name in modes:
        idx, frame = frames[name]
        if codec is None:
            x[..., idx, :] = rotate(base[..., idx, :], frame)
        else:
            mat = codec[name]
            z = base[..., idx, :].double() @ mat
            use = projected(frame, mat)
            x[..., idx, :] = (base[..., idx, :].double() + (rotate(z, use) - z) @ mat.T).to(base)
    return x


def typed_state(p, g, basis):
    if basis is None:
        return p.flatten(-2)
    eq = g[..., :N, :].double() @ basis["row"]
    an = g[..., N:, :].double() @ basis["answer"]
    return torch.cat((p.flatten(-2), eq.flatten(-2).to(p), an.flatten(-2).to(p)), -1)


@torch.no_grad()
def native_rollout(model, states, enc, matrix, rhs, depth):
    hidden, ps, candidates, residues = [], [], [], []
    for t in range(depth + 1):
        c, p = decode(model, states, N, P)
        hidden.append(groups(states))
        ps.append(p)
        candidates.append(c)
        residues.append((c @ matrix.T - rhs).remainder(P))
        if t != depth:
            states = model.step(states, enc)
    return {
        "group": torch.stack(hidden, 1), "p": torch.stack(ps, 1),
        "decoded": torch.stack(candidates, 1), "residue": torch.stack(residues, 1),
    }


def input_noise(model, name):
    number = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
    rng = torch.Generator().manual_seed(number)
    x = torch.zeros(1, LENGTH, model.config.n_embd)
    x[:, -N:] = torch.randn((1, N, model.config.n_embd), generator=rng) * model.config.init_std
    return x


def fixture(task, split, count, seed_base=SEED):
    seed = seed_base + {"fit": 0, "cal": 1, "test": 2}[split] * 1000
    for r in generate(task, split, count, seed):
        if r["family"] != "dense":
            r["id"] = "fiber/" + r["id"]
            yield r
    if split != "test":
        return
    rng = np.random.default_rng(seed + 55)
    for i in range(count):
        while True:
            a = np.zeros((N, N), dtype=np.int64)
            a[:4, :4] = rng.integers(0, 3, (4, 4))
            a[4:, 4:] = rng.integers(0, 3, (4, 4))
            a[4 + np.arange(4), rng.integers(0, 4, 4)] = rng.integers(1, 3, 4)
            a = a[rng.permutation(N)][:, rng.permutation(N)]
            if task._rank(a) != N or ((a != 0).sum(1) < 2).any():
                continue
            x = rng.integers(0, P, N)
            b = a @ x % P
            if task.is_test(a, b):
                yield dict(id=f"fiber/test/coupled/{i}", family="coupled", a=a, b=b, x=x)
                break


def choose_windows(entries, rng):
    selected = []
    for first, last in ((1, 4), (5, 8), (9, 12), (13, 16)):
        choices = [j for j, row in enumerate(entries) if first <= row["t"] <= last and row["change"] == 1]
        if choices:
            selected.append(int(rng.choice(choices)))
    return selected


def sources(model, task, case, roles, sign, max_loop):
    a = np.repeat(case["a"][None], len(roles), 0)
    b = np.repeat(case["b"][None], len(roles), 0)
    b[np.arange(len(roles)), roles] = (b[np.arange(len(roles)), roles] + sign) % P
    h, _ = trajectory(model, task, a, b, input_noise(model, case["id"]), loops=max_loop)
    return {r: h[:, j] for j, r in enumerate(roles)}


@torch.no_grad()
def take_training(model, task, case, states, enc, matrix, rhs, entries, null_basis, rng, gen):
    indices = choose_windows(entries, rng)
    if not indices:
        return []
    roles = list(dict.fromkeys(entries[i]["row"] for i in indices))
    donor = sources(model, task, case, roles, 1, WINDOW)
    records = []
    for i in indices:
        t, r = entries[i]["t"], entries[i]["row"]
        base = states[t]
        frames = role_frames(base, donor[r][t], matrix, r, null_basis)
        controls = {k: (v[0], sham(v[1], null_basis, gen)) for k, v in frames.items()}
        x = torch.stack((
            base, edit(base, frames, ["row"]), edit(base, frames, ["answer"]), edit(base, frames, ROLES),
            edit(base, controls, ROLES),
        ))
        check_equal_decoder(model, x)
        measured = native_rollout(model, x, enc, matrix, rhs, max(H))
        role_effect = {}
        for k, name in enumerate(ROLES, 1):
            coords = (x[k] - x[0])[frames[name][0]].mean(0)
            p = measured["p"][k, list(H)] - measured["p"][0, list(H)]
            res = torch.nn.functional.one_hot(measured["residue"][:, list(H)], P).float()
            role_effect[name] = (coords, torch.cat((p.flatten(), (res[k] - res[0]).flatten())))
        records.append(dict(a=matrix, b=rhs, t=t, role_effect=role_effect, measured=measured))
    return records


@torch.no_grad()
def fit_bases(records, full, generator):
    out = {"random": {}, "pca": {}, "causal": {}}
    for role in ROLES:
        x, y = (torch.stack(v).double() for v in zip(*(r["role_effect"][role] for r in records), strict=True))
        x = null(x, full)
        # Ridge response operator, then its leading input singular directions.
        z = x - x.mean(0)
        y = y - y.mean(0)
        penalty = max(float(z.square().sum() / z.shape[1]), 1e-5)
        w = z.T @ torch.linalg.solve(z @ z.T + penalty * torch.eye(len(z), dtype=z.dtype), y)
        u, _, _ = torch.linalg.svd(w, full_matrices=False)
        out["causal"][role] = torch.linalg.qr(null(u[:, :K].T, full).T).Q
        _, _, vh = torch.linalg.svd(z, full_matrices=False)
        out["pca"][role] = torch.linalg.qr(null(vh[:K], full).T).Q
        q = torch.randn((full.shape[0], K), generator=generator, dtype=full.dtype)
        out["random"][role] = torch.linalg.qr(null(q.T, full).T).Q
    return out


def features(z, a, b, time):
    p = probabilities(z[:, :N * P])
    m, v = np.asarray(a), np.asarray(b)
    phase = np.full((len(z), 1), time / 32)
    return np.c_[z, np.broadcast_to(np.r_[m.flatten(), v] / 2, (len(z), N * (N + 1))), phase,
                 constraint_beliefs(p, m, v).reshape(len(z), -1)]


def fit_transitions(records, bases, methods=METHODS):
    result = {}
    for name in methods:
        X, Y, CX, CY = [], [], [], []
        for r in records:
            obs = r["measured"]
            z = typed_state(obs["p"], obs["group"], bases.get(name)).numpy()
            a, b = r["a"].numpy(), r["b"].numpy()
            for t in range(z.shape[1] - 1):
                raw = features(z[:, t], a, b, r["t"] + t)
                target = z[:, t + 1] - z[:, t]
                X.extend(raw)
                Y.extend(target)
                CX.extend(raw[1:] - raw[:1])
                CY.extend(target[1:] - target[:1])
        x, y, dx, dy = map(np.array, (X, Y, CX, CY))
        center, scale = x.mean(0), x.std(0).clip(min=0.01)
        base = ((x - center) / scale).clip(-8, 8)
        contrast = (dx / scale).clip(-8, 8)
        inputs = np.r_[np.c_[base, np.ones(len(x))], np.c_[contrast, np.zeros(len(dx))]]
        labels = np.r_[y, dy]
        coefficient = np.linalg.solve(inputs.T @ inputs + 60 * np.eye(inputs.shape[1]), inputs.T @ labels)
        result[name] = dict(mean=center.tolist(), scale=scale.tolist(), weight=coefficient[:-1].tolist(),
                            offset=coefficient[-1].tolist(), ordinary=len(x), paired=len(dx))
    return result


def roll(z, a, b, time, artifact, method, depth):
    z = np.array(z, dtype=float, copy=True)
    trace = [z.copy()]
    for i in range(depth):
        z += predict(artifact[method], features(z, a, b, time + i))
        z[:, :N * P] = probabilities(z[:, :N * P]).reshape(len(z), -1)
        z[:, N * P:] = z[:, N * P:].clip(-4, 4)
        trace.append(z.copy())
    return np.stack(trace, 1)


def event_vector(entries, states, enc, matrix, model, rope, bases):
    x = {}
    for key, axes in bases.items():
        g = groups(states[:WINDOW + 1])
        zq = g[:, :N].double() @ axes["row"]
        za = g[:, N:].double() @ axes["answer"]
        read, _ = attention_features(model, states, enc, matrix, rope, axes["answer"].float())
        x[key] = []
        for row in entries:
            t, j = row["t"], row["row"]
            incident = matrix[j] != 0
            ans = za[t, incident].mean(0)
            diff = (za[t, incident] - za[t - 1, incident]).mean(0)
            x[key].append(row["public"] + row["lens"] + row["latent"] +
                          [*zq[t, j].tolist(), *(zq[t, j] - zq[t - 1, j]).tolist(),
                           *ans.tolist(), *diff.tolist(), *read[t - 1, j].tolist()])
    x["legacy"] = [row["public"] + row["lens"] + row["latent"] + row["read"] for row in entries]
    x["simplex"] = [row["public"] + row["lens"] for row in entries]
    return x


def example_labels(audit, entries):
    for e in audit:
        i = e["index"]
        if entries[i]["change"] >= 0:
            yield i, int(e["horizons"]["4"]["positive"]["joint"]), e["probability"]


def fit_events(fitting, calibration):
    result = {}
    for name in fitting[0]["x"]:
        x, y = [], []
        for case in fitting:
            for i, target, _ in example_labels(case["audit"], case["entries"]):
                x.append(case["x"][name][i])
                y.append(target)
        f = fit_ridge(x, y, 45)
        scores, weight = [], []
        for case in calibration:
            values = predict(f, case["x"][name])
            for i, label, prob in example_labels(case["audit"], case["entries"]):
                if not label:
                    scores.append(values[i])
                    weight.append(1 / prob)
        index = np.argsort(scores)
        weighted = np.cumsum(np.array(weight)[index])
        threshold = float(np.array(scores)[index][np.searchsorted(weighted, 0.95 * weighted[-1])])
        result[name] = dict(fit=f, threshold=threshold, fitting_positives=sum(y), fitting_rows=len(y),
                            calibration_negatives=len(scores))
    return result


def check_equal_decoder(model, x):
    logits = model.decode(x)
    p = logits.softmax(-1)
    max_tv = float(((p - p[:1]).abs().sum(-1) / 2).max())
    top = int((logits.argmax(-1) != logits[:1].argmax(-1)).sum())
    answer_top = int((logits[..., -N:, :].argmax(-1) != logits[:1, -N:, :].argmax(-1)).sum())
    torch.testing.assert_close(logits, logits[:1].expand_as(logits), atol=8e-5, rtol=5e-5)
    return dict(max_tv_points=100 * max_tv, argmax_changes=top, answer_argmax_changes=answer_top,
                max_logit_difference=float((logits - logits[:1]).abs().max()))


class Collector:
    def __init__(self, model, task, rope, out, seed=SEED):
        self.model, self.task, self.rope, self.out = model, task, rope, out
        self.full = decoder_space(model)
        self.seed = seed
        self.gen = torch.Generator().manual_seed(seed + 5)
        self.random = np.random.default_rng(seed + 5)
        self.read_basis = torch.randn((model.config.n_embd, 6), generator=self.gen) / model.config.n_embd ** 0.5

    @torch.no_grad()
    def cases(self, split, count, maximum, sink):
        seen = defaultdict(int)
        setups = list(fixture(self.task, split, count, self.seed))
        for begin in range(0, len(setups), 8):
            batch = setups[begin:begin + 8]
            a = np.stack([r["a"] for r in batch])
            b = np.stack([r["b"] for r in batch])
            x0 = torch.cat([input_noise(self.model, r["id"]) for r in batch])
            states, enc = trajectory(self.model, self.task, a, b, x0)
            chosen, _ = decode(self.model, states[[16, 32, 64]], N, P)
            for j, case in enumerate(batch):
                qual = (chosen[:, j].numpy() == case["x"]).all(1).tolist()
                audited = bool(qual[-1] and seen[case["family"]] < maximum)
                write(sink, dict(id=case["id"], family=case["family"], competence=qual, audited=audited,
                                 a=case["a"].tolist(), b=case["b"].tolist()))
                if audited:
                    seen[case["family"]] += 1
                    matrix = torch.from_numpy(case["a"])
                    rhs = torch.from_numpy(case["b"])
                    h, e = states[:, j], enc[j:j + 1]
                    entries, _ = public_features(self.model, h, e, matrix, rhs, self.rope, self.read_basis)
                    yield case, h, e, matrix, rhs, entries
            print(split, begin + len(batch), "of", len(setups), dict(seen), flush=True)

    @torch.no_grad()
    def training(self, args):
        records, fitting, calibration = [], [], []
        with (args.out / "qualification.jsonl").open("x", buffering=1) as qualification:
            for case, h, e, a, b, entries in self.cases("fit", args.count, args.audit, qualification):
                panel = event_panel(entries, self.random)
                audit = audit_panel(self.model, h, e, a, b, entries, panel, self.gen)
                records.extend(take_training(
                    self.model, self.task, case, h, e, a, b, entries, self.full, self.random, self.gen
                ))
                fitting.append(dict(id=case["id"], states=h[:WINDOW + 1].clone(), enc=e.clone(), a=a, entries=entries, audit=audit))
            bases = fit_bases(records, self.full, self.gen)
            for c in fitting:
                c["x"] = event_vector(c["entries"], c.pop("states"), c.pop("enc"), c.pop("a"), self.model, self.rope, bases)
            for case, h, e, a, b, entries in self.cases("cal", args.cal_count, args.cal_audit, qualification):
                panel = event_panel(entries, self.random)
                audit = audit_panel(self.model, h, e, a, b, entries, panel, self.gen)
                calibration.append(dict(id=case["id"], entries=entries, audit=audit,
                                        x=event_vector(entries, h, e, a, self.model, self.rope, bases)))
        artifact = dict(
            basis={n: {k: v.tolist() for k, v in b.items()} for n, b in bases.items()},
            transitions=fit_transitions(records, bases), events=fit_events(fitting, calibration),
            training_interventions=len(records), fitting_systems=[r["id"] for r in fitting],
            calibration_systems=[r["id"] for r in calibration], rank=K,
        )
        (args.out / "frozen.json").write_text(json.dumps(artifact, allow_nan=False) + "\n")
        with (args.out / "event_training.jsonl").open("x", buffering=1) as f:
            for name, stage in (("fit", fitting), ("cal", calibration)):
                for rec in stage:
                    write(f, dict(split=name, **rec))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--phase", choices=("fit", "test"), required=True)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--audit", type=int, default=36)
    p.add_argument("--cal-count", type=int, default=20)
    p.add_argument("--cal-audit", type=int, default=14)
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    if args.phase == "test" and args.frozen is None:
        p.error("--phase test requires --frozen")
    from loopscape.linsys import LoopedTransformer, task
    from loopscape.linsys.model import _rope

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "settings.json").write_text(json.dumps(dict(
        seed=SEED, rank=K, phase=args.phase, count=args.count, audit=args.audit,
        fit_rhs_offset=1, test_rhs_offset=2, h=H,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        observer_sha256=hashlib.sha256(args.frozen.read_bytes()).hexdigest() if args.frozen else None,
    ), indent=2) + "\n")
    runner = Collector(LoopedTransformer.from_checkpoint(args.checkpoint), task, _rope, args.out)
    if args.phase == "fit":
        runner.training(args)
    else:
        from linsys_fiber_replay import run
        run(runner, args, json.loads(args.frozen.read_text()))


if __name__ == "__main__":
    main()
