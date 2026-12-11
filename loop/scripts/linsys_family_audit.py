"""Causal discovery and fresh-branch collection for the released GF(3) reasoner."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from linsys_natural_repairs import decode, equations

N = 8
P = 3
ROW = 11
LENGTH = 97
CUTOFF = 64
WINDOW = 16
HORIZONS = (1, 4)
FORECAST = 8
SEED = 683019
FAMILIES = ("cycle", "blocks", "dense")
KINDS = ("identity", "joint", "answers", "equation", "single", "sham0", "sham1")
BRANCHES = ("identity", "rhs_joint", "rhs_answers", "equiv_joint")


def write(sink, data):
    sink.write(json.dumps(data, allow_nan=False) + "\n")


def checkpoint_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(task, split, count, seed):
    """Disjoint official hash cases and structured held-out matrix families."""
    rng = np.random.default_rng(seed)
    families = FAMILIES if split == "test" else ("official",)
    seen = set()
    for family in families:
        for index in range(count):
            while True:
                if family == "official":
                    a, b, x = task.sample_instance(rng, split="test")
                else:
                    if family == "cycle":
                        i = np.arange(N)
                        a = np.zeros((N, N), dtype=np.int64)
                        a[i, i] = rng.integers(1, 3, N)
                        a[i, (i + 1) % N] = rng.integers(1, 3, N)
                        a[i, (i + 3) % N] = rng.integers(0, 3, N)
                    elif family == "blocks":
                        a = np.zeros((N, N), dtype=np.int64)
                        a[:4, :4] = rng.integers(0, 3, (4, 4))
                        a[4:, 4:] = rng.integers(0, 3, (4, 4))
                        if any((a != 0).sum(1) < 2):
                            continue
                    else:
                        a = rng.integers(0, 3, (N, N))
                        if any((a != 0).sum(1) < 5):
                            continue
                    a = a[rng.permutation(N)][:, rng.permutation(N)]
                    if task._rank(a) != N:
                        continue
                    x = rng.integers(0, P, N)
                    b = a @ x % P
                    if not task.is_test(a, b):
                        continue
                key = a.tobytes() + b.tobytes()
                if key not in seen:
                    seen.add(key)
                    yield dict(id=f"{split}/{family}/{index}", family=family, a=a, b=b, x=x)
                    break


def support(row, scope):
    answers = torch.where(row != 0)[0] + LENGTH - N
    index = torch.arange(scope * ROW, (scope + 1) * ROW)
    return dict(joint=torch.cat((index, answers)), equation=index, answers=answers, single=answers[:1])


@torch.no_grad()
def trajectory(model, task, a, b, x0, loops=CUTOFF):
    tokens = torch.tensor([task.encode(aa, bb) for aa, bb in zip(a, b, strict=True)])
    x0 = x0.expand(len(tokens), -1, -1)
    hidden = [x0]
    logits = model(tokens, loops=loops, init_x=x0, on_iter=lambda _, x: hidden.append(x))
    torch.testing.assert_close(logits, model.decode(hidden[-1]), atol=0, rtol=0)
    return torch.stack(hidden), model.wte(tokens)


def block_state(model, states, e):
    return model.block.ln_1(states + e)


def attention_parts(module, state, rope):
    count, length, width = state.shape
    q, k, v = (t.reshape(count, length, module.n_head, -1).transpose(1, 2)
               for t in module.c_attn(state).split(width, dim=2))
    q, k = (rope(y, module.cos, module.sin) for y in (q, k))
    return (q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5).softmax(-1), v


@torch.no_grad()
def attention_features(model, x, e, a, rope, basis):
    """Native clean attention contributions for equation-to-answer routes."""
    module = model.block.attn
    u = block_state(model, x[:WINDOW], e)
    _, length, width = u.shape
    w, v = attention_parts(module, u, rope)
    native = module(u[:1])
    manual = module.c_proj((w[:1] @ v[:1]).transpose(1, 2).reshape(1, length, width))
    torch.testing.assert_close(native, manual, atol=4e-5, rtol=3e-5)
    weights = w[:, :, -N:, :N * ROW].unflatten(-1, (N, ROW))
    values = v[:, :, :N * ROW].unflatten(2, (N, ROW))
    write_by_edge = torch.einsum("bhasj,bhsjd->bsahd", weights, values).flatten(-2)
    read_projector = module.c_proj.weight.T @ basis
    z = write_by_edge @ read_projector
    mask = (a != 0)[None, :, :, None]
    average = (z * mask).sum(2) / mask.sum(2)
    used_mass = (weights.sum(-1).mean(1).transpose(1, 2) * mask[..., 0]).sum(2) / mask[..., 0].sum(2)
    vmax = (z.norm(dim=-1) * mask[..., 0]).max(2).values
    return torch.cat((average, used_mass[..., None], vmax[..., None]), 2).cpu(), float((native - manual).abs().max())


@torch.no_grad()
def public_features(model, states, e, a, b, rope, basis):
    values, p = decode(model, states[:WINDOW + 1], N, P)
    satisfied = equations(a, b, values, P)
    residual = (values @ a.T - b).remainder(P)
    updates = (states[1:WINDOW + 1] - states[:WINDOW]).square().mean(2).sqrt()
    answer_mask = (a != 0).float()
    mean_updates = updates[:, -N:] @ answer_mask.T / answer_mask.sum(1)
    q = updates[:, :N * ROW].unflatten(1, (N, ROW))
    reads, error = attention_features(model, states, e, a, rope, basis)
    d_read = reads - torch.cat((torch.zeros_like(reads[:1]), reads[:-1]))
    entries = []
    for t in range(WINDOW):
        for i in range(N):
            m = answer_mask[i].bool()
            public = [t / WINDOW, float(m.sum()) / N, float(b[i]) / P]
            lens = [float(satisfied[t, i]), float(satisfied[t + 1, i]),
                    float(satisfied[t].float().mean()), float(satisfied[t + 1].float().mean()),
                    float((values[t + 1, m] != values[t, m]).float().mean()),
                    *F.one_hot(residual[t:t + 2, i], P).flatten().tolist(),
                    *p[t, m].mean(0).tolist(), *p[t + 1, m].mean(0).tolist()]
            latent = [float(mean_updates[t, i]), float(q[t, i].mean()), float(q[t, i].max()),
                      float(updates[t, -N:].mean())]
            read = [*reads[t, i].tolist(), *d_read[t, i].tolist()]
            change = int(satisfied[t + 1, i]) - int(satisfied[t, i])
            entries.append(dict(t=t + 1, row=i, change=change, public=public, lens=lens, latent=latent, read=read,
                                previous=values[t].tolist(), candidate=values[t + 1].tolist()))
    return entries, error


def event_panel(entries, rng):
    """Audit all changes, plus a simple random sample of quiet windows."""
    quiet = [j for j, x in enumerate(entries) if not x["change"]]
    size = min(12, len(quiet))
    sample = set(rng.choice(quiet, size=size, replace=False).tolist())
    probability = size / len(quiet) if quiet else 0.0
    return [(j, 1.0 if e["change"] else probability) for j, e in enumerate(entries) if e["change"] or j in sample]


def random_like(delta, rng):
    x = torch.randn(delta.shape, generator=rng)
    return x * (delta.norm() / x.norm().clamp_min(1e-12))


@torch.no_grad()
def audit_panel(model, states, e, a, b, entries, panel, rng):
    out = []
    for start in range(0, len(panel), 24):
        jobs = panel[start:start + 24]
        states_batch = []
        for i, _ in jobs:
            row = entries[i]
            t, equation = row["t"], row["row"]
            present, past = states[t], states[t - 1]
            masks = support(a[equation], equation)
            for kind in KINDS:
                edited = present.clone()
                if kind in masks:
                    ix = masks[kind]
                    if kind == "single":
                        ix = masks["answers"][(present[masks["answers"]] - past[masks["answers"]]).norm(dim=1)
                                                .argmax()].reshape(1)
                    edited[ix] = past[ix]
                elif kind.startswith("sham"):
                    ix = masks["joint"]
                    edited[ix] += random_like(past[ix] - present[ix], rng)
                states_batch.append(edited)
        x = torch.stack(states_batch)
        his = {}
        for h in range(1, max(HORIZONS) + 1):
            x = model.step(x, e)
            if h in HORIZONS:
                dec, _ = decode(model, x, N, P)
                his[h] = equations(a, b, dec, P).reshape(len(jobs), len(KINDS), N)
                base, _ = decode(model, states[[entries[i]["t"] + h for i, _ in jobs]], N, P)
                torch.testing.assert_close(his[h][:, 0], equations(a, b, base, P), atol=0, rtol=0)
        for j, (i, probability) in enumerate(jobs):
            row = entries[i]
            steps = {}
            for h, value in his.items():
                bit = value[j, :, row["row"]]
                expected = row["change"] == 1
                eligible = row["change"] != 0 and bool(bit[0]) == expected
                specific = eligible and bool((bit[-2:] == bit[0]).all())
                steps[str(h)] = dict(
                    eligible=eligible, specific=bool(specific), same_row={k: bool(v) for k, v in zip(KINDS, bit)},
                    changes_other=(value[j] != value[j, :1]).sum(1).tolist(),
                    positive={k: bool(specific and v != bit[0]) for k, v in zip(KINDS, bit)},
                    evidence_rows=value[j].int().tolist(),
                )
            out.append(dict(index=i, probability=probability, horizons=steps))
    return out


@torch.no_grad()
def edge_panel(model, states, e, a, b, entries, rank, rope, rng, sample):
    """Roll only naturally used V payload back one loop on directed attention edges."""
    eligible = [j for j in rank if entries[j]["t"] >= 2 and entries[j]["change"] == 1]
    chosen = eligible[:3]
    quiet = [j for j in range(len(entries)) if entries[j]["t"] >= 2 and entries[j]["change"] == 0]
    random_quiet = sample.choice(quiet, size=min(3, len(quiet)), replace=False).tolist()
    indices = chosen + random_quiet
    if not indices:
        return []
    t = torch.tensor([entries[i]["t"] for i in indices])
    current = states[t - 1]
    u = current + e
    module = model.block.attn
    w, v = attention_parts(module, block_state(model, current, e), rope)
    _, previous = attention_parts(module, block_state(model, states[t - 2], e), rope)
    contrast = previous - v
    native = module(model.block.ln_1(u))
    forward, reverse = torch.zeros_like(u), torch.zeros_like(u)
    out_proj = module.c_proj.weight
    for k, i in enumerate(indices):
        m = support(a[entries[i]["row"]], entries[i]["row"])
        for x, dest, source in (
            (forward, m["answers"], m["equation"]), (reverse, m["equation"], m["answers"])
        ):
            head_write = (w[k, :, dest][:, :, source] @ contrast[k, :, source]).transpose(0, 1).flatten(1)
            x[k, dest] = head_write @ out_proj.T
    both = forward + reverse
    sham = torch.stack([
        random_like(mask, rng) for mask in both
    ])
    # Match the positions as well as the norm of the directed combined edit.
    sham = sham * (both != 0).any(-1, keepdim=True)
    match = both.flatten(1).norm(dim=1) / sham.flatten(1).norm(dim=1).clamp_min(1e-12)
    sham *= match[:, None, None]
    arms = ("identity", "equation_to_answer", "answer_to_equation", "both", "sham")
    attended = u + native + torch.stack((torch.zeros_like(u), forward, reverse, both, sham))
    block = attended + model.block.mlp(model.block.ln_2(attended))
    next_state = model.loop_ln(current + model.config.step_size * (block - u))
    torch.testing.assert_close(next_state[0], states[t], atol=2e-5, rtol=4e-5)
    next_state = next_state.flatten(0, 1)
    result = []
    for h in range(1, max(HORIZONS) + 1):
        next_state = model.step(next_state, e)
        if h in HORIZONS:
            candidates, _ = decode(model, next_state, N, P)
            y = equations(a, b, candidates, P).unflatten(0, (len(arms), len(indices)))
            for j, i in enumerate(indices):
                row = entries[i]["row"]
                result.append(dict(
                    index=i, horizon=h, selection="nominated" if i in chosen else "quiet",
                    values=dict(zip(arms, y[:, j, row].tolist(), strict=True)),
                    changed_rows=(y[:, j] != y[:1, j]).sum(1).tolist(),
                    write_norms=[float(z[j].norm()) for z in (forward, reverse, both, sham)],
                ))
    return result


def packed_state(model, hidden, basis):
    _, p = decode(model, hidden, N, P)
    q = hidden[..., :N * ROW, :].unflatten(-2, (N, ROW)).mean(-2) @ basis
    v = hidden[..., -N:, :] @ basis
    return torch.cat((p.flatten(-2), q.flatten(-2), v.flatten(-2)), -1)


def branch_donors(task, a, b, equation, sign):
    changed = b.copy()
    changed[equation] = (changed[equation] + sign) % P
    alternate = a.copy()
    target = b.copy()
    alternate[equation] = 2 * alternate[equation] % P
    target[equation] = 2 * target[equation] % P
    return np.stack((a, alternate)), np.stack((changed, target))


def branch_windows(entries, rank, rng):
    # Test nominations at two deadlines and one random semantic window.
    selected = [i for i in rank if entries[i]["change"] == 1][:2]
    available = [i for i, r in enumerate(entries) if r["change"] == 1 and i not in selected]
    return selected + rng.choice(available, size=min(2, len(available)), replace=False).tolist()


@torch.no_grad()
def branch_panel(model, task, states, e, x0, a, b, entries, indices, sign, basis, frozen, pre, case):
    if not indices:
        return []
    from linsys_family_fit import forecast_all

    source = [branch_donors(task, a, b, entries[i]["row"], sign) for i in indices]
    donor_a = np.concatenate([group[0] for group in source])
    donor_b = np.concatenate([group[1] for group in source])
    donors, _ = trajectory(model, task, donor_a, donor_b, x0, loops=CUTOFF if frozen else WINDOW)
    answers, _ = decode(model, donors[-1], N, P)
    final_donor_ok = equations(torch.from_numpy(donor_a), torch.from_numpy(donor_b), answers, P).all(1)
    origins = []
    descriptions = []
    for j, i in enumerate(indices):
        ent = entries[i]
        t, row = ent["t"], ent["row"]
        masks = support(torch.from_numpy(a[row]), row)
        for k, kind in enumerate(BRANCHES):
            edited = states[t].clone()
            if k:
                use = masks["answers" if kind == "rhs_answers" else "joint"]
                source_index = 2 * j + int(kind == "equiv_joint")
                edited[use] = donors[t, source_index, use]
            origins.append(edited)
            descriptions.append(dict(
                index=i, t=t, row=row, branch=kind, source_rhs_sign=sign if kind.startswith("rhs") else 0,
                donor_solved=bool(final_donor_ok[source_index]) if k and frozen else None,
            ))
    x = torch.stack(origins)
    first = packed_state(model, x, basis)
    if frozen is not None:
        # The published forecasts are fixed before the first edited solver step.
        all_pred = forecast_all(first.numpy(), a, b, descriptions, frozen, FORECAST)
        for j, d in enumerate(descriptions):
            write(pre, dict(id=case, **d, open={k: v[j].tolist() for k, v in all_pred.items()}))
        pre.flush()
    traces = [first]
    def frame(y):
        z, _ = decode(model, y, N, P)
        return z
    decoded = [frame(x)]
    for _ in range(FORECAST):
        x = model.step(x, e)
        traces.append(packed_state(model, x, basis))
        decoded.append(frame(x))
    traces, decoded = torch.stack(traces, 1), torch.stack(decoded, 1)
    for j, i in enumerate(indices):
        t = entries[i]["t"]
        y = traces[j * len(BRANCHES)]
        ctrl = packed_state(model, states[t:t + FORECAST + 1], basis)
        torch.testing.assert_close(y, ctrl, atol=2e-5, rtol=1e-5)
    return [dict(**d, states=y.tolist(), decoded=v.tolist()) for d, y, v in zip(descriptions, traces, decoded)]


@torch.no_grad()
def collect(model, task, rope, args, frozen):
    seed = SEED + {"fit": 0, "cal": 1, "test": 2}[args.split] * 1000
    rng = np.random.default_rng(seed + 1)
    gen = torch.Generator().manual_seed(seed + 2)
    basis = torch.randn((model.config.n_embd, 6), generator=torch.Generator().manual_seed(SEED + 3))
    basis /= model.config.n_embd ** 0.5
    from linsys_family_fit import event_scores

    cases = list(generate(task, args.split, args.count, seed))
    seen = defaultdict(int)
    with (
        (args.out / "systems.jsonl").open("x", buffering=1) as log,
        (args.out / "event_commits.jsonl").open("x", buffering=1) as commits,
        (args.out / "branch_commits.jsonl").open("x", buffering=1) as forecasts,
    ):
        for j in range(0, len(cases), 8):
            batch = cases[j:j + 8]
            mats = np.stack([r["a"] for r in batch])
            rhs = np.stack([r["b"] for r in batch])
            x0 = torch.zeros(len(batch), LENGTH, model.config.n_embd)
            x0[:, -N:] = torch.randn(x0[:, -N:].shape, generator=gen) * model.config.init_std
            states, enc = trajectory(model, task, mats, rhs, x0)
            y, _ = decode(model, states[[16, 32, 64]], N, P)
            for j2, row in enumerate(batch):
                a, b, solution = [row[k].tolist() for k in ("a", "b", "x")]
                qual = (y[:, j2].numpy() == row["x"]).all(1).tolist()
                itm = dict(id=row["id"], family=row["family"], a=a, b=b, solution=solution, competence=qual,
                           core=int((task.peel_depths(row["a"]) < 0).sum()), audited=False)
                if qual[-1] and seen[row["family"]] < args.audit:
                    seen[row["family"]] += 1
                    x, e = states[:, j2], enc[j2:j2 + 1]
                    matrix, outcome = torch.tensor(a), torch.tensor(b)
                    entries, identity = public_features(model, x, e, matrix, outcome, rope, basis)
                    scores = event_scores(entries, frozen, rng)
                    rank = sorted(range(len(entries)), key=lambda i: (-scores["all"][i], i))
                    write(commits, dict(id=row["id"], scores=scores, top=rank[:5]))
                    commits.flush()
                    audit = audit_panel(model, x, e, matrix, outcome, entries, event_panel(entries, rng), gen)
                    slots = branch_windows(entries, rank, rng)
                    branches = branch_panel(
                        model, task, x, e, x0[j2:j2 + 1], row["a"], row["b"], entries, slots,
                        2 if args.split == "test" else 1, basis, frozen, forecasts, row["id"],
                    )
                    edge = edge_panel(model, x, e, matrix, outcome, entries, rank, rope, gen, rng) if frozen else []
                    itm.update(audited=True, decomposition_error=identity, events=entries, audit=audit, traces=branches,
                               edge=edge)
                    print("Audited", row["id"], len(audit), len(branches), flush=True)
                write(log, itm)
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("fit", "cal", "test"), required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--audit", type=int, default=12)
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    if (args.split == "test") != (args.frozen is not None):
        p.error("The test requires a frozen observer")
    from loopscape.linsys import LoopedTransformer, task
    from loopscape.linsys.model import _rope

    args.out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.frozen.read_text()) if args.frozen else None
    (args.out / "settings.json").write_text(json.dumps(dict(
        seed=SEED, split=args.split, requested_per_family=args.count, audit_per_family=args.audit,
        checkpoint_sha256=checkpoint_hash(args.checkpoint), cutoff=CUTOFF, window=WINDOW, horizons=HORIZONS,
        families=FAMILIES if args.split == "test" else ("official",),
        observer_sha256=checkpoint_hash(args.frozen) if args.frozen else None,
    ), indent=2) + "\n")
    collect(LoopedTransformer.from_checkpoint(args.checkpoint), task, _rope, args, frozen)


if __name__ == "__main__":
    main()
