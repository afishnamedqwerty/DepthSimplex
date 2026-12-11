"""Measure native same-answer route forks, activation readouts, and targeted cache swaps."""

import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import random
import re

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import extract, fork_cache
from inkling_mode_bit import score, write
from inkling_two_pass import candidate_ids, read_forward
from phase0.analysis.inkling import budget, load_checkpoint

DEPTHS = (3, 5, 7, 10)
SYMBOLS = "ABC"
PREFIXES = tuple(f"The letter after step {i} is" for i in range(1, 4))


def corpus(seed, count):
    rng = random.Random(seed)
    maps = list(permutations(range(3)))
    seen = set()
    for group in range(count):
        while True:
            first = rng.choice(maps)
            second = rng.choice(maps)
            start = rng.randrange(3)
            a = first[start]
            b = rng.choice([x for x in range(3) if x != a])
            endpoint, foil = rng.sample(range(3), 2)
            end = tuple(endpoint if i in (second[a], second[b]) else foil for i in range(3))
            alternate = tuple(b if idx == start else x for idx, x in enumerate(first))
            fingerprint = (tuple(sorted((first, alternate))), second, end, start)
            if fingerprint not in seen:
                seen.add(fingerprint)
                break
        for member, initial in enumerate((first, alternate)):
            route = (initial[start], second[initial[start]], endpoint)
            rows = []
            for i, mapping in enumerate((initial, second, end), 1):
                step = ", ".join(f"{SYMBOLS[j]} to {SYMBOLS[x]}" for j, x in enumerate(mapping))
                rows.append(f"Step {i}: {step}.")
            prompt = (
                "Start with the given letter. Apply one rule from each step, in order. "
                "Give the requested letter.\n" + "\n".join(rows) + f"\nStarting letter: {SYMBOLS[start]}."
            )
            yield dict(group=group, member=member, prompt=prompt, route=route, start=SYMBOLS[start])


def arithmetic(seed, count):
    rng = random.Random(seed)
    seen = set()
    for group in range(count):
        while True:
            start = rng.randint(2, 5)
            adds = rng.sample(range(1, 5), 2)
            subtract = rng.randint(1, 2)
            results = [start + a - subtract for a in adds]
            threshold = rng.choice([min(results) - 1, max(results)])
            key = (start, tuple(sorted(adds)), subtract, threshold)
            if key not in seen:
                seen.add(key)
                break
        for member, add in enumerate(adds):
            first, second = start + add, results[member]
            third = 9 if second > threshold else 1
            prompt = (
                "Follow these three steps. Answer with just the requested digit.\n"
                f"Step 1: Add {add} to the starting number.\n"
                f"Step 2: Subtract {subtract} from the step 1 result.\n"
                f"Step 3: If the step 2 result is greater than {threshold}, "
                "report 9. Otherwise report 1.\n"
                f"Starting number: {start}."
            )
            yield dict(
                group=group,
                member=member,
                prompt=prompt,
                start=str(start),
                route=(first - 1, second - 1, third - 1),
                symbols="123456789",
            )


def chat(tok, row, closing):
    return tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": closing}],
        tokenize=False,
        continue_final_message=True,
        reasoning_effort="none",
    )


def encode_answer(tok, row, closing):
    symbols = row.get("symbols")
    if symbols is None:
        return candidate_ids(tok, chat(tok, row, closing), SYMBOLS)
    prompt = chat(tok, row, closing.replace("letter", "number")) + " "
    prefix = tok.encode(prompt, add_special_tokens=False)
    endings = [tok.encode(prompt + c, add_special_tokens=False) for c in symbols]
    assert all(x[:-1] == prefix and len(x) == len(prefix) + 1 for x in endings)
    return torch.tensor(prefix), [x[-1] for x in endings]


def prepare(tok, rows):
    prepared = []
    for row in rows:
        enc = [encode_answer(tok, row, p) for p in PREFIXES]
        assert all(ids == enc[0][1] for _, ids in enc)
        tokens = torch.stack([t for t, _ in enc])
        cut = int((tokens != tokens[:1]).any(0).nonzero()[0])
        literal = tok.encode(" " + row["start"], add_special_tokens=False)
        cue = int((tokens[0, :cut] == literal[-1]).nonzero()[-1])
        prepared.append(dict(row, prefix=tokens[0, :cut], suffix=tokens[:, cut:], ids=enc[0][1], cue=cue))
    for a, b in zip(prepared[::2], prepared[1::2], strict=True):
        changed = (a["prefix"] != b["prefix"]).nonzero().flatten().tolist()
        assert len(changed) == 1 and changed[0] < a["cue"] == b["cue"]
        assert torch.equal(a["suffix"], b["suffix"])
        a["edge"] = b["edge"] = changed[0]
    return prepared


def batches(rows, pair_count):
    bins = defaultdict(list)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        bins[a["prefix"].numel(), a["suffix"].shape[-1]].extend((a, b))
    for values in bins.values():
        for i in range(0, len(values), 2 * pair_count):
            yield values[i : i + 2 * pair_count]


def follow(model, rows, cache, source):
    dev = model.device
    fork = fork_cache(cache, source.repeat_interleave(3), dev)
    suffixes = torch.cat([r["suffix"] for r in rows]).to(dev)
    states, logits, _ = read_forward(model, suffixes, cache=fork, use_cache=True)
    return states.unflatten(0, (len(rows), 3)).cpu(), logits.unflatten(0, (len(rows), 3))


def measure(row, logits):
    return [score(z, row["ids"], answer) for z, answer in zip(logits, row["route"], strict=True)]


@torch.no_grad()
def capture(model, rows, out, pair_count):
    serialized = []
    with (out / "clean.jsonl").open("x", buffering=1) as sink:
        for depth in DEPTHS:
            for chunk in batches(rows, pair_count):
                tokens = torch.stack([r["prefix"] for r in chunk]).to(model.device)
                with budget(model, depth):
                    pre, _, cache = read_forward(model, tokens, use_cache=True)
                    states, logits = follow(model, chunk, cache, torch.arange(len(chunk)))
                for i, row in enumerate(chunk):
                    rec = dict(
                        group=row["group"],
                        member=row["member"],
                        depth=depth,
                        route=row["route"],
                        steps=measure(row, logits[i]),
                    )
                    write(sink, rec)
                    # Both observations end before any emitted token. Query three asks only for the endpoint.
                    serialized.append(dict(rec, pre=pre[i].cpu(), direct=states[i, 2].clone()))
                print("Native routes", depth, [r["group"] for r in chunk[::2]], flush=True)
    torch.save(serialized, out / "features.pt")


def layer_passes(cfg, depth):
    start, stop = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    width = stop - start
    return (
        [0] * start
        + [1] * width
        + [0] * (cfg.num_hidden_layers - stop)
        + [p for p in range(2, depth + 1) for _ in range(width)]
    )


def edit_fork(model, chunk, original, depth, case):
    idx = torch.arange(len(chunk))
    if case == "donor":
        return follow(model, chunk, original, idx ^ 1)
    cfg = model.model.language_model.config
    cache = fork_cache(original, idx.repeat_interleave(3), model.device)
    assert len(cache.layers) == len(layer_passes(cfg, depth))
    if case != "identity":
        for old, new, p in zip(original.layers, cache.layers, layer_passes(cfg, depth), strict=True):
            if case == "last_pass_cue" and p != depth:
                continue
            for i, row in enumerate(chunk):
                dest = slice(i * 3, i * 3 + 3)
                column = row["edge"] if case == "edge" else row["cue"] - int(case == "neighbor")
                position = extract(old, column, row["prefix"].numel())
                for kind in ("keys", "values") if case == "edge" else ("values",):
                    value = getattr(old, kind)
                    getattr(new, kind)[dest, :, position] = value[i ^ 1, :, position]
    suffixes = torch.cat([r["suffix"] for r in chunk]).to(model.device)
    states, logits, _ = read_forward(model, suffixes, cache=cache, use_cache=True)
    return states.unflatten(0, (len(chunk), 3)).cpu(), logits.unflatten(0, (len(chunk), 3))


def eligible(index, group, depth):
    return all(
        all(step["exact_top"] and step["qualified"] for step in index[group, i, depth]["steps"])
        for i in (0, 1)
    )


@torch.no_grad()
def intervene(model, rows, out, pair_count, train_groups, cap):
    clean = [json.loads(s) for s in (out / "clean.jsonl").read_text().splitlines()]
    index = {(r["group"], r["member"], r["depth"]): r for r in clean}
    captured = []
    with (out / "interventions.jsonl").open("x", buffering=1) as sink:
        for depth in DEPTHS:
            groups = sorted({r["group"] for r in rows if eligible(index, r["group"], depth)})
            fit = [g for g in groups if g < train_groups][:cap]
            test = [g for g in groups if g >= train_groups][:cap]
            subset = [r for r in rows if r["group"] in fit + test]
            for chunk in batches(subset, pair_count):
                tokens = torch.stack([r["prefix"] for r in chunk]).to(model.device)
                with budget(model, depth):
                    original = model(input_ids=tokens, use_cache=True, logits_to_keep=1).cache
                    _, baseline = follow(model, chunk, original, torch.arange(len(chunk)))
                    for arm in ("identity", "donor", "cue", "last_pass_cue", "neighbor", "edge"):
                        states, logits = edit_fork(model, chunk, original, depth, arm)
                        if arm == "identity":
                            torch.testing.assert_close(logits, baseline, atol=0, rtol=0)
                        for i, row in enumerate(chunk):
                            rec = dict(
                                group=row["group"],
                                member=row["member"],
                                depth=depth,
                                arm=arm,
                                route=row["route"],
                                donor_route=chunk[i ^ 1]["route"],
                                steps=measure(row, logits[i]),
                            )
                            write(sink, rec)
                            captured.append(dict(rec, direct=states[i, 2].clone()))
                print("Route edits", depth, [r["group"] for r in chunk[::2]], flush=True)
    torch.save(captured, out / "intervention_features.pt")


@torch.no_grad()
def native_traces(model, tok, rows, out, train_groups, cap, *, max_tokens=14, clean=None):
    records = [json.loads(s) for s in ((clean or out) / "clean.jsonl").read_text().splitlines()]
    index = {(r["group"], r["member"], r["depth"]): r for r in records}
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.add(tok.convert_tokens_to_ids("<|end_message|>"))
    with (out / "native_traces.jsonl").open("x", buffering=1) as sink:
        for depth in DEPTHS:
            ids = sorted({r["group"] for r in rows if r["group"] >= train_groups})
            selected = [g for g in ids if eligible(index, g, depth)][:cap]
            by_length = defaultdict(list)
            for row in rows:
                if row["group"] not in selected:
                    continue
                prompt = row["prompt"].replace(
                    "Answer with just the requested digit.", "Give all three results in order."
                )
                text = chat(tok, dict(row, prompt=prompt), "The three results in order are")
                tokens = tok.encode(text, add_special_tokens=False)
                by_length[len(tokens)].append((row, tokens))
            for chunk in by_length.values():
                cache = None
                sequence = torch.tensor([ids for _, ids in chunk], device=model.device)
                outputs = [[] for _ in chunk]
                finished = [False] * len(chunk)
                with budget(model, depth):
                    for _ in range(max_tokens):
                        result = model(input_ids=sequence, cache=cache, use_cache=True, logits_to_keep=1)
                        cache = result.cache
                        sequence = result.logits[:, -1].argmax(-1, keepdim=True)
                        for i, token in enumerate(sequence[:, 0].tolist()):
                            if not finished[i]:
                                outputs[i].append(token)
                                finished[i] = token in stops
                        if all(finished):
                            break
                for (row, _), emitted in zip(chunk, outputs, strict=True):
                    text = tok.decode(emitted, skip_special_tokens=True)
                    sep = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+)"
                    match = re.match(r"^\s*([1-9])" + sep + r"([1-9])" + sep + r"([1-9])(?!\w)", text)
                    parsed = [int(x) - 1 for x in match.groups()] if match else None
                    write(
                        sink,
                        dict(
                            group=row["group"],
                            member=row["member"],
                            depth=depth,
                            text=text,
                            parsed=parsed,
                            route=row["route"],
                            token_ids=emitted,
                        ),
                    )
            print("Native traces", depth, selected, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=28)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--pairs-per-batch", type=int, default=4)
    p.add_argument("--edit-cap", type=int, default=4)
    p.add_argument("--seed", type=int, default=35261)
    p.add_argument("--task", choices=("graph", "arithmetic"), default="graph")
    p.add_argument("--clean-only", action="store_true")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if not (0 < a.train < a.groups and a.pairs_per_batch > 0 and a.edit_cap > 0):
        p.error("Require nonempty train and test splits and positive batch and edit sizes")
    if a.groups > (96 if a.task == "arithmetic" else 1296):
        p.error("Requested more distinct groups than the corpus can produce")
    if a.trace and a.task != "arithmetic":
        p.error("The unrestricted trace parser currently supports the arithmetic task")
    manifest = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    rows = list((arithmetic if a.task == "arithmetic" else corpus)(a.seed, a.groups))
    prepared = prepare(tok, rows)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "corpus.json").write_text(json.dumps(rows, indent=2) + "\n")
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(
                train=a.train,
                seed=a.seed,
                task=a.task,
                depths=DEPTHS,
                checkpoint=manifest["commit"],
                pairs_per_batch=a.pairs_per_batch,
                edit_cap=a.edit_cap,
            ),
            indent=2,
        )
        + "\n"
    )
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"])
    capture(model, prepared, a.out, a.pairs_per_batch)
    if not a.clean_only:
        intervene(model, prepared, a.out, a.pairs_per_batch, a.train, a.edit_cap)
    if a.trace:
        native_traces(model, tok, prepared, a.out, a.train, a.edit_cap)


if __name__ == "__main__":
    main()
