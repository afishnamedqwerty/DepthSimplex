"""Controlled six-layer arithmetic and relational benchmark for vertical rewiring."""

import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn import functional as F

from inkling_icl_das import plan
from inkling_native_matching import save

WIDTH = 96
HEADS = 4
SLOTS = 6
LENGTH = 17
PERMS = tuple(permutations(range(3)))
LAYERS = (1, 3, 5)
MODELS = ("vanilla", "block_loop", "rewired")


def apply(op, value):
    return (value + 2, 2 * value, value + 4)[op]


def digits(value):
    return (value // 100, value // 10 % 10, value % 10)


def arithmetic(x, first, second, scratch=None):
    middle = apply(first, x)
    end = apply(second, middle)
    payload = (0, 0, 0) if scratch is None else digits(scratch)
    tokens = (
        29,
        *digits(x),
        10 + first,
        10 + second,
        13 + int(scratch is not None),
        *payload,
        25,
        25,
        25,
        25,
        25,
        15,
        16,
    )
    return tokens, digits(end), middle


def relational(prior, a, b):
    vector = np.asarray(prior) / 9
    mid = vector[list(PERMS[a])]
    end = mid[list(PERMS[b])]
    return (30, *prior, 22, 22, 22, 17 + a, 22, 22, 22, 17 + b, 22, 22, 22, 23, 24), mid, end


class Layer(nn.Module):
    def __init__(self, rewire):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
        )
        self.rewire = rewire
        if rewire:
            self.reader = nn.Linear(WIDTH, HEADS * 4 * SLOTS, bias=False)
            self.writer = nn.Linear(WIDTH, HEADS * SLOTS, bias=False)
            self.read_gate = nn.Linear(WIDTH, HEADS * 4)

    def forward(self, x, memory):
        batch, length, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(batch, length, 3, HEADS, WIDTH // HEADS)
        reads = bypass = None
        if self.rewire:
            reads = self.reader(h).reshape(batch, length, HEADS, 4, SLOTS).softmax(-1)
            gated = self.read_gate(h).reshape(batch, length, HEADS, 4, 1).sigmoid()
            readout = gated * torch.einsum("bthps,btsd->bthpd", reads, memory)
            qkv = qkv + readout[:, :, :, :3].transpose(2, 3)
            bypass = readout[:, :, :, 3]
        q, k, v = qkv.unbind(2)
        heads = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
        ).transpose(1, 2)
        if self.rewire:
            writes = self.writer(h).reshape(batch, length, HEADS, SLOTS).sigmoid() / HEADS
            memory = memory * 0.85 + torch.einsum("bths,bthd->btsd", writes, heads)
            heads = heads + bypass
        x = x + self.output(heads.flatten(2))
        return x + self.ff(x), memory, reads, q, k


class Solver(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(32, WIDTH)
        self.position = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.02)
        self.layers = nn.ModuleList(Layer(kind == "rewired") for _ in range(2 if kind == "block_loop" else 6))
        if kind == "block_loop":
            self.gain = nn.Linear(2 * WIDTH, WIDTH)
            self.block_norm = nn.LayerNorm(WIDTH)
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 33))

    def forward(self, tokens, *, trace=False, edit=None):
        x = self.embed(tokens) + self.position
        initial = x
        memory = x.new_zeros((*x.shape[:2], SLOTS, WIDTH // HEADS)) if self.kind == "rewired" else None
        captured, tempo = {}, {}
        for depth in range(6):
            if self.kind == "block_loop" and depth in (2, 4):
                carried = self.block_norm(x)
                gain = self.gain(torch.cat((initial, carried), -1)).sigmoid()
                x = initial + gain * carried
            unit = self.layers[depth % len(self.layers)]
            x, memory, reads, q, k = unit(x, memory)
            if trace:
                logits = torch.einsum("bhd,bthd->bht", q[:, -1], k) / (WIDTH // HEADS) ** 0.5
                captured[depth] = dict(
                    vector=x, memory=memory, reads=reads, token_attention=logits.softmax(-1)[:, :, :]
                )
            if edit is not None and edit[0] == depth:
                _, channel, donor, subset, *location = edit
                position = location[0] if location else -1
                if channel == "vector":
                    x = x.clone()
                    x[:, position] = donor[:, position]
                elif channel == "memory":
                    memory = memory.clone()
                    memory[:, position, subset] = donor[:, position, subset]
                elif channel == "complete":
                    x = x.clone()
                    x[:, position] = donor["vector"][:, position]
                    if memory is not None:
                        memory = memory.clone()
                        memory[:, position] = donor["memory"][:, position]
                else:
                    raise ValueError(channel)
            if depth in LAYERS:
                tempo[depth] = (x[:, -1], None if memory is None else memory[:, -1])
        logits = self.output(x[:, -1])
        return logits[:, :30].reshape(-1, 3, 10), logits[:, 30:], captured, tempo


def batch(items, device):
    return torch.as_tensor(np.asarray(items), device=device)


def training_pool():
    held = {r["x"] for r in plan()["test"]}
    numbers = [n for n in range(15, 476) if n not in held]
    arithmetic_rows = [
        arithmetic(x, a, b, scratch)
        for x in numbers
        for a in range(3)
        for b in range(3)
        if apply(b, apply(a, x)) < 1000
        for scratch in (None, apply(a, x), apply(a, x) + 1, apply(a, x) - 1)
    ]
    held_perms = {(0, 5), (1, 2), (2, 4), (3, 1), (4, 3), (5, 0)}
    priors = [(a, b, 9 - a - b) for a in range(10) for b in range(10 - a)]
    training, test = [], []
    for j, prior in enumerate(priors):
        for a in range(6):
            for b in range(6):
                chosen = test if (a, b) in held_perms or j % 5 == 0 else training
                chosen.append(relational(prior, a, b))
    return arithmetic_rows, training, test


def fit(model, arithmetic_rows, geometry, *, updates, seed, device):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.01)
    history = []
    for i in range(updates):
        a = [arithmetic_rows[c] for c in rng.integers(len(arithmetic_rows), size=64)]
        g = [geometry[c] for c in rng.integers(len(geometry), size=64)]
        tokens = batch([r[0] for r in a + g], device)
        gold = batch([r[1] for r in a], device)
        belief = batch([r[2] for r in g], device).float()
        digits_logits, belief_logits, *_ = model(tokens)
        loss = F.cross_entropy(digits_logits[:64].flatten(0, 1), gold.flatten())
        loss -= (belief * belief_logits[64:].log_softmax(-1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        if i % max(1, updates // 10) == 0 or i == updates - 1:
            history.append((i, float(loss.detach())))
            print(model.kind, seed, i, history[-1][1], flush=True)
    return history


def joint_probability(logits, number):
    labels = batch([digits(n) for n in number], logits.device)
    return logits.softmax(-1).gather(-1, labels[..., None]).squeeze(-1).prod(-1)


def greedy(logits):
    return (logits.argmax(-1) * logits.new_tensor([100, 10, 1]).long()).sum(-1)


@torch.no_grad()
def evaluate_arithmetic(model, groups, device):
    names = ("censored", "truthful", "implicit_wrong")
    behavior = {}
    for mode in names:
        cases = [(g["x"], a, b) for g in groups for a in range(3) for b in range(3)]
        rows = []
        for x, a, b in cases:
            scratch = None if mode == "censored" else apply(a, x) + (mode == "implicit_wrong")
            rows.append(arithmetic(x, a, b, scratch))
        logits, *_ = model(batch([r[0] for r in rows], device))
        pred = greedy(logits).tolist()
        classes = {"answer": 0, "echo": 0, "wrong_step2": 0, "other": 0}
        for output, (x, a, b) in zip(pred, cases, strict=True):
            m = apply(a, x)
            label = (
                "answer"
                if output == apply(b, m)
                else "echo"
                if mode == "implicit_wrong" and output == m + 1
                else "wrong_step2"
                if mode == "implicit_wrong" and output == apply(b, m + 1)
                else "other"
            )
            classes[label] += 1
        behavior[mode] = dict(cases=len(rows), counts=classes)
    return behavior


@torch.no_grad()
def interchange_panel(model, groups, device, *, position=-1):
    rows = []
    for g in groups:
        x, z = g["x"], g["donor"]
        rows.extend(((x, 0, 1, z, 1, 2), (x, 1, 2, z, 0, 1)))
    recipients = batch([arithmetic(x, a, b)[0] for x, a, b, *_ in rows], device)
    donor_ids = batch([arithmetic(z, c, d)[0] for _, _, _, z, c, d in rows], device)
    # Equal-value donors use the alternate first operator and a different unedited final answer.
    same = batch(
        [
            arithmetic((x + 2) // 2, 1, 2)[0] if a == 0 else arithmetic(2 * x - 2, 0, 1)[0]
            for x, a, *_ in rows
        ],
        device,
    )
    base, _, observed, _ = model(recipients, trace=True)
    donor_logits, _, changed, _ = model(donor_ids, trace=True)
    same_logits, _, invariant, _ = model(same, trace=True)
    true = [apply(b, apply(a, x)) for x, a, b, *_ in rows]
    ds = [apply(d, apply(c, z)) for _, _, _, z, c, d in rows]
    si = [x + 6 if a == 0 else 4 * x for x, a, *_ in rows]
    # The A-direction same-y1 donor's own outcome is y1 + 4, and differs from the native A outcome.
    eligible = greedy(base).eq(batch(true, device)) & greedy(donor_logits).eq(batch(ds, device))
    eligible &= greedy(same_logits).eq(batch(si, device))
    data = [apply(b, apply(c, z)) for _, _, b, z, c, _ in rows]
    control = [apply(b, apply(c, x)) for x, _, b, _, c, _ in rows]
    data_token = batch(data, device)
    control_token = batch(control, device)
    base_data = joint_probability(base, data)
    effects = {}
    candidates = []
    common = []
    for layer in LAYERS:
        recipes = [("vector", None), ("complete", None)]
        if model.kind == "rewired":
            recipes.append(("memory_all", None))
            recipes.extend(("memory", s) for s in range(SLOTS))
        for channel, slot in recipes:
            name = f"L{layer + 1}_{channel}_{slot}"
            state = "memory" if channel == "memory_all" else channel
            selected_slot = slice(None) if channel == "memory_all" else slot
            donor = changed[layer] if channel == "complete" else changed[layer][state]
            donor_same = invariant[layer] if channel == "complete" else invariant[layer][state]
            output, *_ = model(recipients, edit=(layer, state, donor, selected_slot, position))
            preservation, *_ = model(recipients, edit=(layer, state, donor_same, selected_slot, position))
            scores = joint_probability(output, data) - base_data
            # TV on the product of three categorical digit predictions is exact for this output head.
            p = base.softmax(-1)
            q = preservation.softmax(-1)
            p_joint = torch.einsum("bi,bj,bk->bijk", p[:, 0], p[:, 1], p[:, 2])
            q_joint = torch.einsum("bi,bj,bk->bijk", q[:, 0], q[:, 1], q[:, 2])
            drift = (p_joint - q_joint).abs().sum((1, 2, 3)) / 2
            hit = (greedy(output) == data_token) & (scores >= 0.25) & (drift <= 0.05) & eligible
            control_hit = (greedy(output) == control_token) & eligible
            effects[name] = dict(
                target_top1=int((greedy(output).eq(data_token) & eligible).sum()),
                data_transfers=int(hit.sum()),
                control_switches=int(control_hit.sum()),
                mean_target_gain=float(scores[eligible].mean()) if eligible.any() else None,
            )
            if channel == "memory" and layer < 5:
                clean_weight = observed[layer + 1]["reads"][:, position, :, :, slot].mean((1, 2))
                candidates.append((layer, slot, clean_weight, hit))
            if channel == "vector" and layer < 5:
                clean_weight = observed[layer + 1]["token_attention"][:, :, 1:5].sum(-1).mean(-1)
                common.append((clean_weight, hit))
    weights = torch.stack([v[0] for v in common])
    successes = torch.stack([v[1] for v in common])
    chosen = weights.argmax(0)
    discovery = dict(
        common_vector_interface=dict(
            candidates=len(common),
            eligible=int(eligible.sum()),
            ceiling=int(successes.any(0).sum()),
            raw_attention=int(successes.gather(0, chosen[None])[0].sum()),
            recency=int(successes[-1].sum()),
            uniform=float(successes.float().mean(0).sum()),
            complete_interface=effects["L4_complete_None"]["data_transfers"],
        )
    )
    if candidates:
        weights = torch.stack([v[2] for v in candidates])
        successes = torch.stack([v[3] for v in candidates])
        elected = weights.argmax(0)
        discovery["rewired_slots"] = dict(
            candidates=len(candidates),
            eligible=int(eligible.sum()),
            ceiling=int(successes.any(0).sum()),
            raw_attention=int(successes.gather(0, elected[None])[0].sum()),
            recency=float(successes[-SLOTS:].float().mean(0).sum()),
            uniform=float(successes.float().mean(0).sum()),
            complete_interface=effects["L4_complete_None"]["data_transfers"],
        )
    return dict(eligible=int(eligible.sum()), attempts=len(rows), effects=effects, discovery=discovery)


@torch.no_grad()
def taps(model, rows, device):
    collected = {}
    gold, decoded = [], []
    for offset in range(0, len(rows), 128):
        examples = rows[offset : offset + 128]
        _, logits, _, internal = model(batch([r[0] for r in examples], device))
        gold.append(np.asarray([r[2] for r in examples]))
        decoded.append(logits.softmax(-1).cpu().numpy())
        for layer, (vector, memory) in internal.items():
            collected.setdefault(f"L{layer + 1}_vector", []).append(vector.cpu().numpy())
            if memory is not None:
                collected.setdefault(f"L{layer + 1}_memory", []).append(memory.flatten(1).cpu().numpy())
    return {n: np.concatenate(v) for n, v in collected.items()}, np.concatenate(gold), np.concatenate(decoded)


def evaluate_geometry(model, train, test, device):
    design, _, _ = taps(model, train, device)
    held, target, forecast = taps(model, test, device)
    a = np.asarray([r[1] for r in train])
    b = np.asarray([r[1] for r in test])
    errors = {}
    for key, z in design.items():
        fit = Ridge(alpha=1.0).fit(z, a)
        prediction = fit.predict(held[key])
        errors[key] = dict(
            mean_linear_tv=float(np.abs(prediction - b).sum(-1).mean() / 2),
            r2=float(fit.score(held[key], b)),
        )
    # This is the task-native output prediction; the activation taps target the state after the first permutation.
    return dict(
        cases=len(test),
        output_tv=float(np.abs(forecast - target).sum(-1).mean() / 2),
        intermediate=errors,
        transfer=geometry_interchange(model, test, device),
        matched_order=matched_order(model, test, device),
    )


@torch.no_grad()
def geometry_interchange(model, test, device):
    contrasts = []
    rng = np.random.default_rng(109917)
    used = set()
    for first, second in rng.integers(len(test), size=(9000, 2)):
        if len(contrasts) == 384:
            break
        if (first, second) in used:
            continue
        used.add((first, second))
        left, right = test[first], test[second]
        a, b, c, d = left[0][7] - 17, left[0][11] - 17, right[0][7] - 17, right[0][11] - 17
        if a == c or b == d:
            continue
        original = np.asarray(left[1])
        composed = right[1][list(PERMS[b])]
        recipient_only = np.asarray(left[0][1:4])[list(PERMS[c])][list(PERMS[b])] / 9
        if any(np.abs(composed - p).sum() < 0.22 for p in (recipient_only, left[2], right[2])):
            continue
        inverse = np.argsort(PERMS[c])
        y = np.rint(9 * original[inverse]).astype(int).tolist()
        equal = relational(y, c, d)
        if not np.allclose(equal[1], original) or np.allclose(equal[2], left[2]):
            continue
        contrasts.append((left, right, equal, composed, (int(first), int(second))))
    if not contrasts:
        return dict(cases=0, eligible=0)
    left, right, equal, targets, identifiers = zip(*contrasts, strict=True)
    toks = batch([r[0] for r in left], device)
    _, native, _, _ = model(toks)
    _, d, writers, _ = model(batch([r[0] for r in right], device), trace=True)
    _, e, null, _ = model(batch([r[0] for r in equal], device), trace=True)

    def distance(x, y):
        return (x - y).abs().sum(-1) / 2

    clean = native.softmax(-1)
    target = batch(targets, device)
    baseline_error = distance(clean, target)
    eligible = (
        (distance(clean, batch([r[2] for r in left], device)) <= 0.10)
        & (distance(d.softmax(-1), batch([r[2] for r in right], device)) <= 0.10)
        & (distance(e.softmax(-1), batch([r[2] for r in equal], device)) <= 0.10)
        & (baseline_error >= 0.15)
    )
    measures = {}
    for role, position in (("answer", -1), ("op1", 7)):
        for layer in LAYERS:
            for channel in ("vector", "memory") if model.kind == "rewired" else ("vector",):
                _, new, *_ = model(
                    toks, edit=(layer, channel, writers[layer][channel], slice(None), position)
                )
                _, same, *_ = model(toks, edit=(layer, channel, null[layer][channel], slice(None), position))
                error = distance(new.softmax(-1), target)
                drift = distance(same.softmax(-1), clean)
                transfer = eligible & (error <= 0.10) & (drift <= 0.05) & (baseline_error - error >= 0.10)
                measures[f"{role}_L{layer + 1}_{channel}"] = dict(
                    transfers=int(transfer.sum()),
                    average_error=float(error[eligible].mean()) if eligible.any() else None,
                    average_invariance_drift=float(drift[eligible].mean()) if eligible.any() else None,
                )
    return dict(
        cases=len(contrasts),
        eligible=int(eligible.sum()),
        effects=measures,
        eligible_pairs=[list(identifiers[i]) for i in torch.where(eligible)[0].tolist()],
    )


@torch.no_grad()
def matched_order(model, test, device):
    cases = {r[0]: r for r in test}
    contrasts = []
    for left in cases.values():
        token = list(left[0])
        token[7], token[11] = token[11], token[7]
        right = cases.get(tuple(token))
        if right is None or left[0] >= right[0] or np.abs(left[2] - right[2]).sum() < 0.44:
            continue
        for width in range(1, 5):
            lhs, rhs = (
                Counter(items[j : j + width] for j in range(len(items) - width + 1))
                for items in (left[0], right[0])
            )
            if lhs != rhs:
                raise ValueError("Matched-order controls differ in a short n-gram")
        contrasts.append((left, right))
    if not contrasts:
        return dict(pairs=0, both_within10_tv=0)
    rows = [r for pair in contrasts for r in pair]
    _, reference, forecast = taps(model, rows, device)
    error = np.abs(reference - forecast).sum(-1).reshape(-1, 2) / 2
    return dict(
        pairs=len(contrasts), both_within10_tv=int((error.max(-1) <= 0.1).sum()), mean_tv=float(error.mean())
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--updates", type=int, default=2500)
    cli.add_argument("--seed", type=int, action="append")
    cli.add_argument("--device", default="cuda")
    cli.add_argument(
        "--geometry-only", action="store_true", help="Replay the expanded clean-competence geometry panel"
    )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, geometry, test_geometry = training_pool()
    summary = []
    for seed in args.seed or (511, 1731, 2609):
        for kind in MODELS:
            torch.manual_seed(seed)
            path = args.out / f"{kind}_{seed}.pt"
            model = Solver(kind).to(args.device)
            if path.exists():
                checkpoint = torch.load(path, map_location=args.device, weights_only=True)
                if checkpoint["updates"] != args.updates:
                    raise ValueError("Output directory already contains a different training budget")
                model.load_state_dict(checkpoint["weights"])
                history = checkpoint["history"]
            else:
                if args.geometry_only:
                    raise FileNotFoundError(path)
                history = fit(model, rows, geometry, updates=args.updates, seed=seed, device=args.device)
                torch.save(dict(weights=model.state_dict(), history=history, updates=args.updates), path)
            model.eval()
            if args.geometry_only:
                evidence = dict(
                    architecture=kind,
                    seed=seed,
                    **geometry_interchange(model, test_geometry, args.device),
                    arithmetic_by_cut={
                        role: interchange_panel(model, plan()["test"], args.device, position=position)
                        for role, position in (("answer", -1), ("op1", 4), ("op2", 5))
                    },
                )
                summary.append(evidence)
                print(kind, seed, evidence["eligible"], flush=True)
                continue
            groups = plan()["test"]
            evidence = dict(
                architecture=kind,
                seed=seed,
                parameters=sum(p.numel() for p in model.parameters()),
                history=history,
                arithmetic=evaluate_arithmetic(model, groups, args.device),
                interchange=interchange_panel(model, groups, args.device),
                geometry=evaluate_geometry(model, geometry, test_geometry, args.device),
            )
            summary.append(evidence)
            marker = args.out / f"{kind}_{seed}.json"
            if not marker.exists():
                save(marker, evidence)
            print(
                evidence["architecture"],
                evidence["arithmetic"],
                evidence["interchange"]["eligible"],
                flush=True,
            )
    artifact = args.out / ("expanded_interfaces.json" if args.geometry_only else "summary.json")
    if not artifact.exists():
        save(artifact, dict(updates=args.updates, results=summary))


if __name__ == "__main__":
    main()
