"""Measure implicit scratchpad corruption across loop depths and error sizes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_operator_milestones import arithmetic_rows
from inkling_relay_followup_controls import apply, arithmetic, reconvergent
from phase0.analysis.inkling import budget, load_checkpoint


def load_runner(cpu_expert_layers=CPU_EXPERT_LAYERS):
    manifest = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"], cpu_expert_layers=cpu_expert_layers)
    return model, tokenizer


def with_error(row, distance):
    if distance == "small":
        return row
    last = row["sequence"][1]
    options = (row["intermediate"] + delta for delta in (53, 57, 61))
    wrong = next(value for value in options if len({value, row["final"], apply(last, value)}) == 3)
    return dict(row, wrong=wrong, corrupt_final=apply(last, wrong))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = {"two_operator": arithmetic_rows(range(26, 50)), "reconvergent": reconvergent()}
    model, tokenizer = load_runner()
    float32_arithmetic(model)
    reports = []
    recovered = set()
    for depth in (3, 5, 7):
        with budget(model, depth):
            for distance in ("small", "large"):
                for family, examples in cases.items():
                    path = args.out / f"{family}_{depth}_{distance}.json"
                    if path.exists():
                        result = json.loads(path.read_text())
                    else:
                        result = arithmetic(model, tokenizer, [with_error(row, distance) for row in examples],
                                            arms=("wrong_scratchpad",))
                        save(path, result)
                    counts = result["arms"]["wrong_scratchpad"]
                    strict = [row for row in result["records"] if row["greedy_space"]]
                    recovered.update((family, row["initial"], tuple(row["sequence"])) for row in strict
                                     if row["classification"] == "true_answer")
                    record = dict(family=family, depth=depth, corruption=distance, counts=counts,
                                  greedy_space=len(strict), natural_counts=dict(Counter(
                                      row["classification"] for row in strict)))
                    reports.append(record)
                    print(record, flush=True)
    save(args.out / "depth_summary.json", dict(arms=reports, distinct_recoveries=len(recovered)))


if __name__ == "__main__":
    main()
