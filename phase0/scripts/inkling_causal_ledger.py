"""Collect signed physical effects and test reader masks on fresh Mess3 histories."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from inkling_native_ledger import (
    Circuit,
    EVENTS,
    LENGTH,
    STEPS,
    batch_capture,
    pair_for,
    p_read,
    references,
    ridge,
    schedule,
    write,
)
from inkling_parity_belief import PREFIX
from inkling_transition_cases import MESS3
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint

SEED = 88527
WIDTH = 30
BUDGETS = (4, 8, 12, 18, 24, 30, 36)
# Four physical recipes are left, right, both, and reversed. Contrasts retain sign.
CONTRASTS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))


def split():
    rng = np.random.default_rng(SEED)
    prefixes = ["".join(x) for x in product("ABC", repeat=3)]
    rng.shuffle(prefixes)
    groups = dict(fit=prefixes[:7], verify=prefixes[7:13], calibrate=prefixes[13:20], test=prefixes[20:])
    sizes = dict(fit=36, verify=36, calibrate=20, test=24)
    histories = {k: [] for k in groups}
    for k, prefix in groups.items():
        while len(histories[k]) < sizes[k]:
            sampled, _ = MESS3.sample(96, LENGTH, rng)
            for values in sampled:
                w = "".join("ABC"[i] for i in values)
                if w[:3] in prefix and w not in histories[k]:
                    histories[k].append(w)
                if len(histories[k]) == sizes[k]:
                    break
    # Prefix-balanced physical supervision, separate from the calibration and test splits.
    histories["design"] = histories["fit"][:13] + histories["verify"][:13]
    return groups, histories


def load_circuit(cpu_expert_layers=()):
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    prefix, ids = candidate_ids(tok, PREFIX, "ABC")
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=cpu_expert_layers)
    return Circuit(model, prefix[None].to(model.device), ids), settings["commit"]


def nominate(trace, i):
    rank = ("attention", "write", "recency")[i % 3]
    x, a = trace["writes"][i], trace["attention"][i]
    scores = {
        "attention": [float(a[t, :, j].sum()) for t, j in EVENTS],
        "write": [float(x[t, :, j].norm()) for t, j in EVENTS],
        "recency": [j - t for t, j in EVENTS],
    }
    pair = pair_for(scores[rank])
    reads = torch.stack([x[t, :, j] for t, j in (EVENTS[e] for e in pair)])
    attention = torch.stack([a[t, :, j] for t, j in (EVENTS[e] for e in pair)])
    return dict(pair=pair, rank=rank, scores=scores, reads=reads, attention=attention)


def trajectories(out, heads):
    return torch.stack([out["native"], *(p_read(out["h"], h) for h in heads)], dim=2)


def replay(circuit, word, pair, groups, heads):
    if len(groups) > 7:
        raise ValueError("The replay packet has at most seven reader groups")
    masks = torch.zeros((WIDTH, STEPS, len(circuit.sites), LENGTH), dtype=torch.bool)
    for group, sites in enumerate(groups):
        schedule(masks, 1 + 4 * group, pair, sites)
    out = circuit.traverse([word] * WIDTH, edits=masks.to(circuit.model.device))
    z = trajectories(out, heads)
    effects = []
    for group in range(len(groups)):
        effects.append(torch.stack([z[a + 4 * group] - z[b + 4 * group if b else 0] for a, b in CONTRASTS]))
    return dict(
        delta=torch.stack(effects),
        native=out["native"][0],
        mass=out["mass"],
        clean=z[0],
        identity_tv=(z[0] - z[-1]).abs().sum(-1) * 50,
    )


def sample_groups(n, packet, rng):
    full = torch.arange(n)
    if packet == 0:
        first, second, third = torch.tensor_split(full, 3)
        return [
            full,
            first,
            second,
            third,
            torch.cat((second, third)),
            torch.randperm(n, generator=rng)[:8],
            torch.randperm(n, generator=rng)[:24],
        ]
    order = torch.randperm(n, generator=rng)
    return [full, order[:4], order[:8], order[:12], order[:18], order[:24], order[:30]]


def collect(root):
    prefixes, histories = split()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty collection directory: {root}")
    circuit, revision = load_circuit()
    with budget(circuit.model, 3):
        captured = {k: batch_capture(circuit, histories[k]) for k in ("fit", "verify")}
        heads = [
            ridge(
                captured[k]["h"].flatten(0, 1),
                torch.tensor(np.stack([references(w) for w in histories[k]]), dtype=torch.float32)
                .flatten(0, 1)
                .log(),
                0.04,
            )
            for k in captured
        ]
        oracle = captured["fit"]["writes"]
        torch.save(dict(heads=heads, oracle=oracle), root / "semantic_fit.pt")
        (root / "frozen.json").write_text(
            json.dumps(
                dict(
                    checkpoint=revision,
                    seed=SEED,
                    prefixes=prefixes,
                    histories=histories,
                    sites=circuit.sites,
                    budgets=BUDGETS,
                    contrasts=CONTRASTS,
                ),
                indent=2,
            )
            + "\n"
        )
        words = histories["design"]
        observed = {
            k: torch.cat((captured["fit"][k][:13], captured["verify"][k][:13])) for k in captured["fit"]
        }
        rng = torch.Generator().manual_seed(SEED)
        size = len(circuit.sites)
        samples = []
        with (root / "design.jsonl").open("x", buffering=1) as log:
            for i, w in enumerate(words):
                nomination = nominate(observed, i)
                for packet in range(2):
                    groups = sample_groups(size, packet, rng)
                    scan = replay(circuit, w, nomination["pair"], groups, heads)
                    observed_masks = torch.stack([torch.isin(torch.arange(size), g) for g in groups])
                    samples.append(dict(history=w, **nomination, mask=observed_masks, effect=scan["delta"]))
                    write(
                        log,
                        dict(
                            history=w,
                            pair=nomination["pair"],
                            rank=nomination["rank"],
                            packet=packet,
                            groups=[g.tolist() for g in groups],
                            effect=scan["delta"].tolist(),
                        ),
                    )
                print("Physical training packets", w, flush=True)
        torch.save(samples, root / "training.pt")


def collect_singletons(root):
    cfg = json.loads((root / "frozen.json").read_text())
    previous = torch.load(root / "training.pt", weights_only=True)
    unique = list({r["history"]: r for r in previous}.values())[::2]
    semantic = torch.load(root / "semantic_fit.pt", weights_only=True)
    circuit, revision = load_circuit()
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed after the training collection")
    full = torch.arange(len(circuit.sites))
    order = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED + 3)).repeat(4)
    rows = []
    with budget(circuit.model, 3), (root / "singletons.jsonl").open("x", buffering=1) as sink:
        for i, r in enumerate(unique):
            w = r["history"]
            groups = [full, *order[i * 6 : i * 6 + 6].reshape(6, 1)]
            scan = replay(circuit, w, r["pair"], groups, semantic["heads"])
            observed_masks = torch.stack([torch.isin(full, g) for g in groups])
            rows.append(
                dict(
                    **{k: v for k, v in r.items() if k not in ("mask", "effect")},
                    mask=observed_masks,
                    effect=scan["delta"],
                )
            )
            write(
                sink,
                dict(
                    history=w,
                    pair=r["pair"],
                    groups=[g.tolist() for g in groups],
                    effect=scan["delta"].tolist(),
                ),
            )
            print("Physical singleton supervision", w, flush=True)
    torch.save(rows, root / "training_singletons.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--phase", choices=("collect", "singletons", "evaluate", "edges", "direct"), default="collect"
    )
    args = parser.parse_args()
    if args.phase == "collect":
        collect(args.root)
    elif args.phase == "singletons":
        collect_singletons(args.root)
    elif args.phase == "direct":
        from inkling_causal_ledger_direct import evaluate as evaluate_direct

        evaluate_direct(args.root)
    else:
        from inkling_causal_ledger_eval import evaluate

        evaluate(args.root, edges_only=args.phase == "edges")


if __name__ == "__main__":
    main()
