"""Measure a counterfactual Mess3 update under the same next observation across loop depths."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from inkling_parity import batches, corpus, edit_reader, save
from inkling_two_pass import candidate_ids, fit_oracle, read_forward
from inkling_edges import message_hook
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process, load_process

AUDIT_DEPTHS = (3, 5, 7, 10)
PAIRS = (("BBBA", "CCCA"), ("CCCA", "BBBA"))
PREFIX = (
    "A hidden state begins uniformly on A, B, C. Before each symbol it stays with probability 0.70 "
    "and moves to each other state with probability 0.15. Its matching symbol has probability 0.60 "
    "and each other symbol has probability 0.20. Predict the next observed symbol. Observations:"
)


def prepare(tok, rows, device):
    proc = Process("single", [load_process("p2").components[0]], [1], 6)
    result = {}
    for row in rows:
        if row["family"] != "mess3":
            continue
        history = row["id"][2:]
        prompt = PREFIX + " " + " ".join(history)
        tokens, ids = candidate_ids(tok, prompt, "ABC")
        source = np.array([[ord(c) - 65 for c in history + "B"]])
        truth = run_filter(proc, source)["b"][0, -2:]
        result[history] = dict(
            history=history,
            tokens=tokens.to(device),
            ids=ids,
            train=row["train"],
            exact=torch.tensor(truth, dtype=torch.float32),
            new=ids[1],
        )
    return result


def follow(model, row, use_edit=None):
    with torch.no_grad():
        if use_edit is None:
            s, z, cache = read_forward(model, row["tokens"][None], use_cache=True)
        else:
            with edit_reader(model, 3, *use_edit):
                s, z, cache = read_forward(model, row["tokens"][None], use_cache=True)
        event = torch.tensor([[row["new"]]], device=model.device)
        r, w, _ = read_forward(model, event, cache=cache, use_cache=True)
    return s[0], r[0], z[0], w[0]


def capture(model, train, size):
    features = {}
    with budget(model, 10), torch.no_grad():
        for chunk in batches(train, size):
            tokens = torch.stack([r["tokens"] for r in chunk])
            s, _, cache = read_forward(model, tokens, use_cache=True)
            continued = torch.tensor([[r["new"]] for r in chunk], device=model.device)
            w, _, _ = read_forward(model, continued, cache=cache, use_cache=True)
            for i, row in enumerate(chunk):
                features[row["history"]] = torch.stack((s[i], w[i])).cpu()
    return features


def collect_donor(model, row):
    saved = []
    with torch.no_grad(), message_hook(model, 3, lambda i, y: saved.append(y[0, -1].clone())):
        _, logits, _ = read_forward(model, row["tokens"][None])
    return saved, logits[0, row["ids"]]


def fit_mask(model, train, steps):
    by_last = defaultdict(list)
    for row in train:
        by_last[row["history"][-1]].append(row)
    pairs = []
    for rows in by_last.values():
        i = min(rows, key=lambda r: float(r["exact"][0, 1] - r["exact"][0, 2]))
        j = max(rows, key=lambda r: float(r["exact"][0, 1] - r["exact"][0, 2]))
        if i is not j:
            pairs.extend(((i, j), (j, i)))
    with budget(model, 3):
        examples = []
        for a, b in pairs:
            v, _ = collect_donor(model, b)
            _, z = collect_donor(model, a)
            examples.append((a, v, z.softmax(0)))
        width = len(examples[0][1])
        scores = torch.nn.Parameter(torch.zeros(width, 4, device=model.device))
        opt = torch.optim.Adam([scores], lr=0.065)
        rng = torch.Generator().manual_seed(777)
        grads = []
        for i in range(steps):
            a, v, target = examples[i % len(examples)]
            k = int(torch.randint(1, scores.numel(), (), generator=rng))
            with edit_reader(model, 3, v, sigmoid_topk(scores, k)):
                _, z, _ = read_forward(model, a["tokens"][None])
            loss = F.kl_div(z[0, a["ids"]].log_softmax(0), target, reduction="sum")
            opt.zero_grad()
            loss.backward()
            grads.append(float(scores.grad.norm()))
            if not np.isfinite(grads[-1]):
                raise RuntimeError("Non-finite mask gradient")
            opt.step()
    return scores.detach(), grads


def measure(model, rows, fit, rank, out):
    rng = torch.Generator().manual_seed(8271)
    order = rank.flatten().argsort(descending=True)
    for depth in AUDIT_DEPTHS:
        with budget(model, depth), torch.no_grad():
            for recipient, donor in PAIRS:
                a, b = rows[recipient], rows[donor]
                bank, _ = collect_donor(model, b)
                original = follow(model, a)
                rnd = torch.randperm(rank.numel(), generator=rng).to(model.device)
                for name, k, idx in [
                    ("clean", 48, order),
                    ("identity", 48, order),
                    ("donor", 0, order),
                    ("learned", 12, order),
                    ("random", 12, rnd),
                    ("targeted_donor", 36, order.flip(0)),
                ]:
                    mask = torch.zeros_like(rank).flatten()
                    mask[idx[:k]] = 1
                    if name == "clean":
                        s, t, z, w = original
                    else:
                        s, t, z, w = follow(model, a, (bank, mask.view_as(rank)))
                    if name == "identity":
                        for x, y in zip((s, t, z, w), original, strict=True):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                    decoder = fit[depth]
                    p = torch.stack([decoder[j](x[-2:].float())[0].softmax(0) for j, x in enumerate((s, t))])
                    vocab = torch.stack([u[a["ids"]].softmax(0) for u in (z, w)])
                    mass = [float(u.softmax(0)[a["ids"]].sum()) for u in (z, w)]
                    save(
                        out,
                        dict(
                            depth=depth,
                            recipient=recipient,
                            donor=donor,
                            condition=name,
                            recipient_exact=a["exact"].tolist(),
                            donor_exact=b["exact"].tolist(),
                            estimate=p.tolist(),
                            native_next_symbol=vocab.tolist(),
                            candidate_mass=mass,
                        ),
                    )
        print("common evidence depth", depth, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=11741)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    if min(a.steps, a.batch) < 1:
        p.error("Use positive mask steps and batch size")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "common_evidence.jsonl").exists():
        p.error("Use a fresh output directory")
    m = json.loads(a.manifest.read_text())
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    rows = prepare(tok, corpus(a.seed), model.device)
    train = [r for r in rows.values() if r["train"]]
    features = capture(model, train, a.batch)
    x = torch.stack([features[r["history"]] for r in train])
    truth = torch.stack([r["exact"] for r in train])
    fit = {
        d: [
            fit_oracle(x[:, j, 2 * d - 2 : 2 * d].flatten(1), truth[:, j : j + 1], model.device)
            for j in range(2)
        ]
        for d in AUDIT_DEPTHS
    }
    torch.save(
        {d: [m.state_dict() for m in heads] for d, heads in fit.items()}, a.out / "common_evidence_oracle.pt"
    )
    rank, grads = fit_mask(model, train, a.steps)
    path = a.out / "common_evidence.jsonl"
    save(
        path,
        dict(
            condition="fit",
            edges=rank.flatten().argsort(descending=True).tolist(),
            grad_norms=grads,
            new_evidence="B",
            seed=a.seed,
            checkpoint=m["commit"],
            depths=AUDIT_DEPTHS,
        ),
    )
    measure(model, rows, fit, rank, path)


if __name__ == "__main__":
    main()
