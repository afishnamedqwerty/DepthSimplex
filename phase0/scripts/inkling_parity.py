"""Audit compact, four-step reasoning traces against activation readouts across loop depths."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from inkling_two_pass import candidate_ids, fit_oracle, read_forward
from inkling_edges import message_hook
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process

DEPTHS = range(3, 11)
LEVELS = "ABC"


def corpus(seed):
    rng = np.random.default_rng(seed)
    symbols = np.array(list(LEVELS))
    variants = np.array(list(product(range(3), repeat=4)))
    proc = Process("single", [(0.15, 0.6)], [1], 6)
    posterior = run_filter(proc, variants)["b"][:, 1:]
    held = ("BBBA", "CCCA", "AAAB", "CCCB")
    rows = []
    available = [i for i, r in enumerate(variants) if "".join(symbols[r]) not in held]
    selected = set(rng.choice(available, 32, replace=False))
    for i, (obs, b) in enumerate(zip(variants, posterior, strict=True)):
        history = "".join(symbols[obs])
        if history not in held and i not in selected:
            continue
        d = b[:, 1] - b[:, 2]
        chain = "".join("A" if abs(x) < 1e-10 else "B" if x > 0 else "C" for x in d)
        prompt = (
            "A hidden state starts uniformly on A, B, C. Before an observation it stays with probability "
            "0.70 and moves to each other state with probability 0.15. The observed symbol matches the new "
            "state with probability 0.60 and is each other symbol with probability 0.20. "
            "Read these observations one at a time: " + " ".join(history) + ". "
            "After EACH observation compare the posterior probabilities of B and C. Write A for tied, "
            "B for B higher, C for C higher. Output the four letters in observation order separated by spaces.\nTrace:"
        )
        rows.append(
            dict(
                id="m_" + history,
                family="mess3",
                train=history not in held,
                group="m_" + min(history, history.translate(str.maketrans("BC", "CB")))
                if history in ("BBBA", "CCCA")
                else "m_alt"
                if history in held
                else "m_" + history,
                prompt=prompt,
                truth=chain,
                posterior=b.tolist(),
            )
        )
    # Each graph has a distinct four-stage table. The first destination differs across the pair.
    fingerprints = set()
    for group in range(18):
        while True:
            table = rng.integers(0, 3, size=(4, 3))
            start = int(rng.integers(3))
            first, other = [int(v) for v in rng.choice(3, 2, replace=False)]
            table[0, start] = first
            table[1, other] = table[1, first]
            alt = table.copy()
            alt[0, start] = other
            keys = {tuple(t.flatten()) + (start,) for t in (table, alt)}
            if not (keys & fingerprints):
                fingerprints.update(keys)
                break
        for j, edges in enumerate((table, alt)):
            cursor = start
            chain = []
            stages = []
            for i, mapping in enumerate(edges, 1):
                stage = ", ".join(f"{LEVELS[key]} to {LEVELS[value]}" for key, value in enumerate(mapping))
                stages.append(f"Step {i}: {stage}")
                cursor = int(mapping[cursor])
                chain.append(LEVELS[cursor])
            prompt = (
                f"Start at {LEVELS[start]}. Update the letter once per step using that step's map. "
                + ". ".join(stages)
                + ". Write the four visited letters after steps 1 to 4, separated by spaces.\nTrace:"
            )
            rows.append(
                dict(
                    id=f"g{group}_{j}",
                    family="graph",
                    train=group >= 2,
                    group=f"g{group}",
                    prompt=prompt,
                    truth="".join(chain),
                )
            )
    return rows


def save(path, record):
    with path.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def prepared(rows, tokenizer, device):
    for row in rows:
        # All traces use the same candidate IDs and whitespace convention.
        ids, candidates = candidate_ids(tokenizer, row["prompt"], LEVELS)
        yield dict(row, tokens=ids.to(device), candidates=candidates)


def rollout(model, items, depth, tokenizer, native):
    """Run a four-step trace. Native samples use unrestricted greedy output."""
    tokens = torch.stack([r["tokens"] for r in items])
    ids = items[0]["candidates"]
    assert all(r["candidates"] == ids for r in items)
    cache = None
    states, outputs, mass, greedy = [], [], [], []
    with budget(model, depth), torch.no_grad():
        for _ in range(4):
            xs, logits, cache = read_forward(model, tokens, cache=cache, use_cache=True)
            z = logits[:, ids]
            choice = logits.argmax(-1)
            tokens = (choice if native else torch.tensor(ids, device=model.device)[z.argmax(-1)])[:, None]
            states.append(xs.cpu())
            outputs.append(tokens[:, 0].tolist())
            greedy.append(choice.tolist())
            mass.append(logits.softmax(-1)[:, ids].sum(-1).tolist())
    emitted = list(zip(*outputs, strict=True))
    by_step = torch.stack(states, 1)
    for i, row in enumerate(items):
        text = tokenizer.decode(emitted[i])
        letters = "".join(LEVELS[ids.index(t)] if t in ids else "?" for t in emitted[i])
        yield (
            dict(
                id=row["id"],
                depth=depth,
                condition="native" if native else "guided",
                emitted=letters,
                tail=text,
                mass=[x[i] for x in mass],
                unforced_tokens=[x[i] for x in greedy],
            ),
            by_step[i],
        )


def batches(rows, size):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["tokens"].shape[0]].append(row)
    for values in grouped.values():
        for offset in range(0, len(values), size):
            yield values[offset : offset + size]


def capture_training(model, rows, size):
    x = {}
    with budget(model, 10), torch.no_grad():
        for index, chunk in enumerate(batches(rows, size), 1):
            tokens = torch.stack([r["tokens"] for r in chunk])
            steps = []
            cache = None
            for step in range(4):
                states, _, cache = read_forward(model, tokens, cache=cache, use_cache=True)
                steps.append(states.cpu())
                tokens = torch.tensor(
                    [[r["candidates"][LEVELS.index(r["truth"][step])]] for r in chunk], device=model.device
                )
            for r, state in zip(chunk, torch.stack(steps, 1), strict=True):
                x[r["id"]] = state
            if index % 4 == 0:
                print("training batches", index, flush=True)
    return x


def calibration(rows, features, device):
    records = {}
    generator = torch.Generator().manual_seed(417)
    for task in ("mess3", "graph"):
        subset = [r for r in rows if r["family"] == task]
        x = torch.stack([features[r["id"]] for r in subset])
        targets = torch.tensor([[LEVELS.index(c) for c in r["truth"]] for r in subset])
        labels = F.one_hot(targets, 3).float()
        if task == "mess3":
            exact = torch.tensor([r["posterior"] for r in subset])
            labels = torch.cat((labels, exact), dim=1)
        for depth in DEPTHS:
            z = x[:, 0, 2 * depth - 2 : 2 * depth].flatten(1)
            records[task, depth, "fit"] = fit_oracle(z, labels, device)
            records[task, depth, "shuffle"] = fit_oracle(
                z, labels[torch.randperm(len(z), generator=generator)], device
            )
            for step in range(4):
                z = x[:, step, 2 * depth - 2 : 2 * depth].flatten(1)
                records[task, depth, f"online_{step}"] = fit_oracle(z, labels[:, step : step + 1], device)
    return records


def observe(row, record, features, models, device):
    depth = record["depth"]
    task = row["family"]
    results = {}
    for name, fit in [
        ("native", models[task, depth, "fit"]),
        ("shuffle", models[task, depth, "shuffle"]),
        ("transfer3", models[task, 3, "fit"]),
    ]:
        logits = fit(features[0, -2:].float().to(device))
        probs = logits.softmax(-1).cpu().numpy()
        results[name] = dict(
            chain="".join(LEVELS[i] for i in probs[:4].argmax(1)),
            confidence=probs[:4].max(1).tolist(),
            probabilities=probs[:4].tolist(),
        )
        if task == "mess3":
            results[name]["posterior"] = probs[4:].tolist()
    online = torch.stack(
        [
            models[task, depth, f"online_{step}"](features[step, -2:].float().to(device))[0].softmax(0).cpu()
            for step in range(4)
        ]
    )
    results["online"] = dict(
        chain="".join(LEVELS[i] for i in online.argmax(1)),
        confidence=online.max(1).values.tolist(),
        probabilities=online.tolist(),
    )
    return results


@contextmanager
def edit_reader(model, at, donor, mask):
    def mix(i, y):
        z = y.clone()
        z[0, -1] = torch.lerp(donor[i].to(y), y[0, -1], mask[i, :, None].to(y))
        return z

    with message_hook(model, at, mix):
        yield


def continue_trace(model, row, output, cache):
    choices = row["candidates"]
    chain = []
    for step in range(4):
        slot = int(output[0, choices].argmax())
        chain.append(LEVELS[slot])
        if step < 3:
            token = torch.tensor([[choices[slot]]], device=model.device)
            _, output, cache = read_forward(model, token, cache=cache, use_cache=True)
    return "".join(chain)


def run_mask(model, rows, directory, steps, models):
    # Timed before the first spoken step. Train on native three-way answer scores only.
    groups = defaultdict(list)
    for r in rows:
        if r["family"] == "graph":
            groups[r["group"]].append(r)
    pairs = [tuple(pair) for pair in groups.values()]
    train = [p for p in pairs if p[0]["train"]][:3]
    test = [p for p in pairs if not p[0]["train"]]
    rng = torch.Generator().manual_seed(742)
    at = 3

    def clean(row, capture=False):
        bank = []
        tokens = row["tokens"][None]
        with (
            torch.no_grad(),
            message_hook(model, at, lambda i, y: bank.append(y[0, -1].detach().clone()) if capture else None),
        ):
            _, z, _ = read_forward(model, tokens)
        return z[0, row["candidates"]], bank

    with budget(model, 3):
        samples = [(a, *clean(a), clean(b, True)[1]) for a, b in train]
        width = len(samples[0][-1])
        score = torch.nn.Parameter(torch.zeros(width, 4, device=model.device))
        opt = torch.optim.Adam([score], lr=0.065)
        for step in range(steps):
            row, target, _, donor = samples[step % len(samples)]
            k = int(torch.randint(1, score.numel(), (), generator=rng))
            mask = sigmoid_topk(score, k)
            with edit_reader(model, at, donor, mask):
                _, z, _ = read_forward(model, row["tokens"][None])
            loss = F.kl_div(z[0, row["candidates"]].log_softmax(0), target.softmax(0), reduction="sum")
            opt.zero_grad()
            loss.backward()
            if not score.grad.isfinite().all():
                raise RuntimeError("Non-finite mask gradient")
            opt.step()
        rank = score.detach().flatten().argsort(descending=True)
    save(directory / "mask.jsonl", dict(condition="fit", trained_at=3, edges=rank.tolist(), steps=steps))
    # Preserve the same edit across depths. Samples at depth 10 are extrapolation.
    for depth in (3, 5, 7, 10):
        with budget(model, depth), torch.no_grad():
            for a, b in test:
                z, bank = clean(b, True)
                _, original_logits, base_cache = read_forward(model, a["tokens"][None], use_cache=True)
                original = original_logits[0, a["candidates"]]
                base_trace = continue_trace(model, a, original_logits, base_cache)
                aidx, bidx = (LEVELS.index(r["truth"][0]) for r in (a, b))
                random = torch.randperm(score.numel(), generator=rng).to(model.device)
                for label, k, order in [
                    ("identity", 48, rank),
                    ("donor", 0, rank),
                    ("learned", 12, rank),
                    ("random", 12, random),
                    ("reverse", 12, rank.flip(0)),
                    ("targeted_donor", 36, rank.flip(0)),
                ]:
                    mask = torch.zeros_like(score).flatten()
                    mask[order[:k]] = 1.0
                    with edit_reader(model, 3, bank, mask.view_as(score)):
                        state, output, cache = read_forward(model, a["tokens"][None], use_cache=True)
                    p = output[0, a["candidates"]]
                    if label == "identity":
                        torch.testing.assert_close(p, original, rtol=0, atol=0)
                    continuation = (
                        continue_trace(model, a, output, cache)
                        if label in ("identity", "donor", "targeted_donor")
                        else None
                    )
                    if label == "identity" and continuation != base_trace:
                        raise RuntimeError("Untouched four-token replay mismatch")
                    decoded = models["graph", depth, "fit"](state[0, -2:].float()).softmax(-1)
                    path = "".join(LEVELS[i] for i in decoded.argmax(-1))
                    save(
                        directory / "mask.jsonl",
                        dict(
                            depth=depth,
                            id=a["id"],
                            donor=b["id"],
                            condition=label,
                            k=k,
                            tv=float((p.softmax(0) - original.softmax(0)).abs().sum() / 2),
                            donor_margin_change=float(
                                (p[bidx] - p[aidx]) - (original[bidx] - original[aidx])
                            ),
                            recipient=LEVELS[int(original.argmax())],
                            donor_best=LEVELS[int(z.argmax())],
                            choice=LEVELS[int(p.argmax())],
                            oracle=path,
                            base_trace=base_trace,
                            continuation=continuation,
                            oracle_probs=decoded.tolist(),
                            unrestricted_id=int(output.argmax()),
                        ),
                    )
        print("mask depth", depth, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=11741)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--mask-steps", type=int, default=12)
    p.add_argument("--stage", choices=("capture", "mask"), default="capture")
    a = p.parse_args()
    if a.batch < 1 or a.mask_steps < 1:
        p.error("Batch and mask steps must be positive")
    m = json.loads(a.manifest.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("corpus.jsonl", "traces.jsonl") if a.stage == "capture" else ("mask.jsonl",):
        if (a.out / name).exists():
            p.error("Use a fresh destination for the requested stage")
    rows = corpus(a.seed)
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    rows = list(prepared(rows, tok, model.device))
    if a.stage == "mask":
        features = torch.load(a.out / "train_features.pt", weights_only=True)
        models = calibration([r for r in rows if r["train"]], features, model.device)
        run_mask(model, rows, a.out, a.mask_steps, models)
        return
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(commit=m["commit"], seed=a.seed, batch=a.batch, depths=list(DEPTHS), trace_slots=4), indent=2
        )
        + "\n"
    )
    for row in rows:
        save(a.out / "corpus.jsonl", {k: v for k, v in row.items() if k != "tokens"})
    train = [r for r in rows if r["train"]]
    test = [r for r in rows if not r["train"]]
    by_id = {r["id"]: r for r in test}
    features = capture_training(model, train, a.batch)
    torch.save(features, a.out / "train_features.pt")
    monitors = calibration(train, features, model.device)
    for depth in DEPTHS:
        for chunk in batches(test, a.batch):
            for native in (True, False):
                for report, x in rollout(model, chunk, depth, tok, native):
                    r = by_id[report["id"]]
                    report["oracle"] = observe(r, report, x, monitors, model.device)
                    save(a.out / "traces.jsonl", report)
        print("rollouts depth", depth, flush=True)


if __name__ == "__main__":
    main()
