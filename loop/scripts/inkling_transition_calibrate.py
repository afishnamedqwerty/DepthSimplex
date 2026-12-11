"""Choose competent arithmetic query wording using clean design operands only."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import fork_cache
from inkling_transition import DEPTH, prefill, run
from inkling_transition_cases import arithmetic_cases
from phase0.analysis.inkling import budget, load_checkpoint

QUESTIONS = {
    "reverse": (
        "What number added to the saved total would make 10?",
        "How much more does the saved total need to reach 10?",
        "Subtract the sum of the starting number and the added amount from 10.",
        "Take 10 and subtract the entire saved total from it.",
    ),
    "threshold": (
        "Is the sum of the starting number and the amount added at least 6? Output 1 if yes and 0 if no.",
        "If your total is 6 or more, give 1. If it is 5 or less, give 0.",
        "The threshold is 6. Report 0 for a smaller saved total and 1 for a saved total at least 6.",
    ),
}


@torch.no_grad()
def choose(model, tok, seed, path):
    cohort = [r for r in arithmetic_cases(tok, seed) if r["role"] == "design"]
    chosen, results = {}, {}
    with budget(model, DEPTH):
        prefill(model, cohort, 3, 8)
        batches = defaultdict(list)
        for row in cohort:
            batches[id(row["cache"])].append(row)
        for operator, branch in (("reverse", 1), ("threshold", 4)):
            scores = []
            for text in QUESTIONS[operator]:
                alternative = {r["name"]: r for r in arithmetic_cases(tok, seed, **{operator: text})}
                cases = []
                for group in batches.values():
                    cache = fork_cache(
                        group[0]["cache"], torch.tensor([row["index"] for row in group]), model.device
                    )
                    tokens = torch.stack([alternative[row["name"]]["suffix"][branch] for row in group])
                    output = (
                        model(
                            input_ids=tokens.to(model.device), cache=cache, use_cache=True, logits_to_keep=1
                        )
                        .logits[:, -1]
                        .float()
                    )
                    for row, logits in zip(group, output, strict=True):
                        goal = int(row["goals"][branch])
                        mass = logits.softmax(0)[row["ids"]].sum()
                        p = logits[row["ids"]].softmax(0)[goal]
                        correct = int(logits.argmax()) == row["ids"][goal] and float(mass) >= 0.35
                        cases.append([row["name"], correct, float(p)])
                scores.append(dict(text=text, n=sum(r[1] for r in cases), cases=cases))
                print("Clean wording", operator, scores[-1]["n"], "/", len(cases), text, flush=True)
            preferred = max(scores, key=lambda s: (s["n"], sum(c[2] for c in s["cases"])))
            chosen[operator] = preferred["text"]
            results[operator] = scores
    path.write_text(json.dumps(dict(chosen=chosen, clean_design=results), indent=2) + "\n")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reuse-wording", action="store_true")
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    # Assign the folds before comparing wording on this corpus.
    seed = 99167
    selector = a.out / "wording.json"
    if a.reuse_wording:
        wording = json.loads(selector.read_text())["chosen"]
        for name in ("replays.jsonl", "mask_fit.jsonl", "masks.jsonl"):
            path = a.out / name
            if path.exists():
                if path.stat().st_size:
                    p.error(f"Refusing to overwrite recorded trials at {path}")
                path.unlink()
    else:
        a.out.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    if not a.reuse_wording:
        wording = choose(model, tok, seed, selector)
    run(model, tok, "arithmetic", a.out, seed, 9, 8, m["commit"], questions=wording, span=18)


if __name__ == "__main__":
    main()
