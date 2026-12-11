"""Staged arithmetic and Mess3 histories with evidence revealed after a cache boundary."""

from itertools import product
import random

import numpy as np
import torch

from inkling_parity_belief import PREFIX
from inkling_two_pass import candidate_ids
from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process

MESS3 = Process("single", [(0.15, 0.6)], [1], 8)
ARITHMETIC_BRANCHES = ("minus", "reverse", "start", "add", "threshold", "state")
OBSERVATIONS = "ABC"
MESS3_BRANCHES = ("A", "B", "C")


def arithmetic_cases(
    tok,
    seed,
    reverse="What is 10 minus the saved total?",
    threshold="Is the saved total at least 6? Write 1 for yes or 0 for no.",
):
    rng = random.Random(seed)
    cases = [(x, s - x, s) for s in (4, 5, 6, 7, 8, 9) for x in range(1, s)]
    by_sum = {s: [r for r in cases if r[2] == s] for s in range(4, 10)}
    assigned = []
    for values in by_sum.values():
        rng.shuffle(values)
        assigned.extend(
            (x, a, s, ("design", "verify", "test", "test", "effects", "design", "verify", "effects")[i])
            for i, (x, a, s) in enumerate(values)
        )
    questions = (
        "What is the saved total minus 2?",
        reverse,
        "What was the original starting number?",
        "What was the original amount added?",
        threshold,
        "What is the saved total?",
    )
    for x, a, s, role in assigned:
        stem = (
            f"Starting number: {x}. First add {a}. Calculate the total silently and hold it for my next question."
            "\nKeep the total in mind\nReady"
        )
        prompt_boundary = None
        suffixes = []
        for q in questions:
            full = (
                tok.apply_chat_template(
                    [
                        {"role": "user", "content": stem + "\n" + q + " Give one digit."},
                        {"role": "assistant", "content": "The answer is"},
                    ],
                    tokenize=False,
                    continue_final_message=True,
                    reasoning_effort="none",
                )
                + " "
            )
            cut = full.index(stem) + len(stem)
            prefix = tok.encode(full[:cut], add_special_tokens=False)
            tokens = tok.encode(full, add_special_tokens=False)
            endings = [tok.encode(full + d, add_special_tokens=False) for d in "0123456789"]
            if tokens[: len(prefix)] != prefix or any(t[:-1] != tokens for t in endings):
                raise ValueError("Arithmetic tokenizer split moved the intervention boundary")
            if prompt_boundary is not None and prompt_boundary != prefix:
                raise ValueError("Branches do not share their pre-evidence prefix")
            prompt_boundary = prefix
            suffixes.append(torch.tensor(tokens[len(prefix) :]))
        yield dict(
            name=f"{x}+{a}",
            role=role,
            prompt=stem,
            prefix=torch.tensor(prompt_boundary),
            suffix=suffixes,
            ids=[t[-1] for t in endings],
            truth=torch.nn.functional.one_hot(torch.tensor(s), 10).float(),
            goals=torch.tensor([s - 2, 10 - s, x, a, int(s >= 6), s]),
            operands=[x, a],
            value=s,
        )


def mess3_cases(tok, seed):
    rng = random.Random(seed)
    groups = {name: [] for name in OBSERVATIONS}
    for symbols in product(OBSERVATIONS, repeat=4):
        groups[symbols[-1]].append("".join(symbols))
    for histories in groups.values():
        rng.shuffle(histories)
        for i, h in enumerate(histories):
            role = "design" if i < 8 else "verify" if i < 15 else "effects" if i < 21 else "test"
            b = np.array([[OBSERVATIONS.index(x) for x in h + c + "B"] for c in OBSERVATIONS])
            exact = run_filter(MESS3, b)["b"]
            p = torch.tensor(exact[:, -2:], dtype=torch.float32)
            output = torch.tensor(futures(MESS3, exact[:, -2:], 1), dtype=torch.float32)
            tokens, ids = candidate_ids(tok, PREFIX + " " + " ".join(h), OBSERVATIONS)
            yield dict(
                name=h,
                role=role,
                prefix=tokens,
                ids=ids,
                cue=h[-1],
                truth=torch.tensor(exact[0, -3]).float(),
                suffix=[torch.tensor([a, ids[1]]) for a in ids],
                goals=output,
                updated=p,
            )


def paired(rows, task):
    """Use task references only. Different donor provenances are audited without effect-based selection."""
    for role in ("effects", "test"):
        cohort = sorted((r for r in rows if r["role"] == role), key=lambda r: r["name"])
        groups = []
        remaining = {r["name"] for r in cohort}
        for row in cohort:
            if row["name"] not in remaining:
                continue
            if task == "arithmetic":
                peers = [
                    b
                    for b in cohort
                    if b["name"] in remaining
                    and b["name"] != row["name"]
                    and b["value"] != row["value"]
                    and b["goals"][4] == row["goals"][4]
                ]
                key = lambda b: (-abs(b["value"] - row["value"]), b["name"])
            else:
                peers = [
                    b
                    for b in cohort
                    if b["name"] in remaining
                    and b["name"] != row["name"]
                    and b["cue"] == row["cue"]
                    and (b["truth"] - row["truth"]).abs().sum() >= 0.25
                ]
                key = lambda b: (-float((b["truth"] - row["truth"]).abs().sum()), b["name"])
            if peers:
                donor = min(peers, key=key)
                groups.append((role, row, donor))
                remaining.difference_update({row["name"], donor["name"]})
        for split, a, b in groups:
            yield split, a, b
            yield split, b, a


def semantic_follow(task, estimate, row):
    """Predict the two-stage posterior and native Bayes forecasts, or all arithmetic branch answers."""
    if task == "arithmetic":
        p = estimate.new_zeros(6, 10)
        for s, weight in enumerate(estimate):
            targets = ((s - 2) if s >= 2 else 0, min(9, 10 - s), *row["operands"], int(s >= 6), s)
            p[torch.arange(6), torch.tensor(targets)] += weight
        return p, None
    b0 = estimate.double().numpy()
    post = np.stack([b0 @ t for t in MESS3.T])
    post /= post.sum(-1, keepdims=True)
    second = post @ MESS3.T[1]
    second /= second.sum(-1, keepdims=True)
    updates = np.stack((post, second), 1)
    return torch.tensor(futures(MESS3, updates, 1)).float(), torch.tensor(updates).float()
