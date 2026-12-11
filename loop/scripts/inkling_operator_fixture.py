"""Numerically qualify same-answer copy/flip cases for a later causal assay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint


PAIRS = (
    ("pink", "violet"), ("mint", "plum"), ("wood", "steel"), ("night", "dawn"),
    ("east", "west"), ("rock", "sand"), ("cedar", "maple"), ("river", "lake"),
    ("quiet", "loud"), ("wolf", "fox"), ("rose", "lily"), ("silk", "wool"),
    ("copper", "nickel"), ("rain", "snow"), ("red", "blue"), ("horse", "tiger"),
    ("wall", "roof"), ("tea", "sugar"), ("street", "bridge"), ("black", "purple"),
    ("wheat", "rice"), ("spoon", "fork"), ("train", "ship"), ("lamp", "fan"),
    ("chalk", "ink"), ("clock", "watch"), ("boots", "socks"), ("tulip", "daisy"),
    ("ruby", "jade"), ("spring", "fall"), ("olive", "lime"), ("gate", "arch"),
)


def prompts(group, names):
    copy, flip = names if group % 2 == 0 else tuple(reversed(names))
    answers = "AB"
    for desired in range(2):
        for mode, cue in enumerate((copy, flip)):
            prefix = (
                f"Two possible rules use bits A and B. Tag {copy} copies its input. Tag {flip} flips its input: "
                f"A becomes B and B becomes A. Use the active tag for both questions. The active tag is {cue}. "
                f"The saved register is {answers[mode ^ desired]}. Question 1: apply the active rule to the "
                f"saved register. Give one bit.\nAnswer 1:"
            )
            delayed = (
                prefix + f" {answers[desired]}.\nQuestion 2: keep the same active tag, replace the input register "
                "with A, and apply the active rule again. Give one bit.\nAnswer 2:"
            )
            yield (group, desired, mode, "immediate"), prefix
            yield (group, desired, mode, "later"), delayed


@torch.no_grad()
def evaluate(model, tokenizer):
    batches = defaultdict(list)
    keys = []
    for group, names in enumerate(PAIRS):
        for key, prompt in prompts(group, names):
            tokens, ids = candidate_ids(tokenizer, prompt, "AB")
            batches[len(tokens)].append((key, tokens, ids))
            keys.append(key)
    forecasts = {}
    with budget(model, 3):
        for cases in batches.values():
            for start in range(0, len(cases), 4):
                jobs = cases[start:start + 4]
                padding = [jobs[-1]] * (4 - len(jobs))
                tokens = torch.stack([t for _, t, _ in jobs + padding]).to(model.device)
                logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                for i, (key, _, ids) in enumerate(jobs):
                    forecasts[key] = dict(probabilities=logits[i, ids].softmax(-1).tolist(),
                                          mass=float(logits[i].softmax(-1)[ids].sum()))
    assert set(forecasts) == set(keys)
    results = []
    for group, tags in enumerate(PAIRS):
        for desired in range(2):
            immediate = [forecasts[group, desired, mode, "immediate"] for mode in (0, 1)]
            delayed = [forecasts[group, desired, mode, "later"] for mode in (0, 1)]
            first_tv = 100 * abs(immediate[0]["probabilities"][0] - immediate[1]["probabilities"][0])
            next_signed = 100 * (delayed[0]["probabilities"][0] - delayed[1]["probabilities"][0])
            mass = min(r["mass"] for r in immediate + delayed)
            correct = all(r["probabilities"][desired] >= 0.6 for r in immediate) and all(
                r["probabilities"][mode] >= 0.6 for mode, r in enumerate(delayed)
            )
            results.append(dict(group=group, tags=tags, first_answer="AB"[desired], immediate=immediate,
                                delayed=delayed, immediate_tv=first_tv, delayed_signed_tv=next_signed,
                                minimum_mass=mass, all_correct=correct,
                                eligible=correct and first_tv <= 1 and next_signed >= 5 and mass >= 0.35))
    return dict(
        tested_groups=len(PAIRS), tested_pairs=len(results), eligible_pairs=sum(r["eligible"] for r in results),
        eligible_groups=len({r["group"] for r in results if r["eligible"]}),
        marginal=dict(correct=sum(r["all_correct"] for r in results),
                      matched_immediate=sum(r["immediate_tv"] <= 1 for r in results),
                      delayed_signal=sum(r["delayed_signed_tv"] >= 5 for r in results),
                      candidate_mass=sum(r["minimum_mass"] >= 0.35 for r in results)),
        cases=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    data = evaluate(model, tok)
    with args.out.open("x") as sink:
        json.dump(dict(checkpoint=settings["commit"], precision="FP32 arithmetic", **data), sink, indent=2)


if __name__ == "__main__":
    main()
