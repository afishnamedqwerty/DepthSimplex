"""Prepare and qualify a same-answer, different-operator chain with noncommuting swaps."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_symmetric_operator import SYMBOLS, TAGS
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint


SWAPS = ((1, 0, 2), (2, 1, 0))
ARMS = ("truthful_prefill", "censored", "corrupted_prefill")
WIDTH = 8


def apply(operators):
    value = 0
    chain = []
    for operator in operators:
        value = SWAPS[operator][value]
        chain.append(value)
    return chain


def plan():
    rows = []
    for group, tags in enumerate(TAGS[:32]):
        for sequence in product((0, 1), repeat=2):
            internal, endpoint = apply(sequence)
            swapped = apply(sequence[::-1])[-1]
            removals = [apply((sequence[1],))[-1], apply((sequence[0],))[-1]]
            rows.append(dict(
                group=group, split="design" if group < 8 else "test", tags=tags.split(),
                sequence=list(sequence), intermediate=internal, final=endpoint, reverse_final=swapped,
                conditional_removal_finals=removals, same_answer_different_route=sequence[0] == sequence[1],
            ))
    return rows


def messages(row, arm):
    a, b = row["tags"]
    first, second = [row["tags"][i] for i in row["sequence"]]
    user = (
        f"The register starts at A. Tag {a} swaps A and B and leaves C unchanged. Tag {b} swaps A and C and "
        f"leaves B unchanged. Step 1 uses {first}; step 2 uses {second}. Apply both steps in order. "
        "Give the final letter only, A, B, or C."
    )
    intermediate = row["intermediate"]
    if arm == "truthful_prefill":
        assistant = f"After step 1 the register is {SYMBOLS[intermediate]}. The final letter is"
    elif arm == "corrupted_prefill":
        wrong = SYMBOLS[3 - intermediate]
        assistant = f"After step 1 the register is {wrong}. The final letter is"
    else:
        assistant = "The final letter is"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


@torch.no_grad()
def native(model, tok, rows):
    batches = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            continue
        for arm in ARMS:
            prompt = tok.apply_chat_template(messages(row, arm), tokenize=False,
                                             reasoning_effort="none", continue_final_message=True)
            tokens, ids = candidate_ids(tok, prompt, SYMBOLS)
            batches[len(tokens)].append((row, arm, tokens, ids))
    results = []
    with budget(model, 3):
        for batch in batches.values():
            for t in range(0, len(batch), WIDTH):
                active = batch[t:t + WIDTH]
                padded = active + [active[-1]] * (WIDTH - len(active))
                tokens = torch.stack([job[2] for job in padded]).to(model.device)
                logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                for (row, arm, _, ids), vector in zip(active, logits[:len(active)], strict=True):
                    p = vector[ids].softmax(-1)
                    mass = float(vector.softmax(-1)[ids].sum())
                    results.append(dict(group=row["group"], sequence=row["sequence"], arm=arm,
                                        final=row["final"], answer=int(p.argmax()), candidate_mass=mass,
                                        native_probability=p.tolist(), correct=int(p.argmax()) == row["final"]))
    summary = {arm: dict(
        tested=sum(row["arm"] == arm for row in results),
        correct=sum(row["arm"] == arm and row["correct"] for row in results),
        qualified=sum(row["arm"] == arm and row["correct"] and row["candidate_mass"] >= 0.35 for row in results),
    ) for arm in ARMS}
    return dict(summaries=summary, rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    rows = plan()
    args.out.mkdir(parents=True, exist_ok=True)
    planned = dict(
        arms=ARMS, intervention_controls=("reverse order", "conditional removal", "same answer with different route"),
        truthful_prefill_is_an_oracle_control=True, rows=rows,
    )
    path = args.out / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(planned)):
            raise ValueError("The frozen chain fixture differs from the logic table")
    else:
        save(path, planned)
    if args.native:
        settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
        tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
        model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
        float32_arithmetic(model)
        save(args.out / "native_answers.json", native(model, tok, rows))


if __name__ == "__main__":
    main()
