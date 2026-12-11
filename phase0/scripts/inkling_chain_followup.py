"""Audit archived chain heuristics and qualify a four-state composition with balanced examples."""

import argparse
from collections import defaultdict
from itertools import permutations, product
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_chain_fixture import ARMS, SWAPS, WIDTH
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_symmetric_operator import TAGS
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint

ALPHABET = "ABCD"
CYCLES = ((1, 2, 0, 3), (3, 1, 0, 2))
SEQUENCES = tuple(product(range(2), repeat=2))
OLD = Path("results/inkling_operator_chain")


def archived():
    plan = {(r["group"], tuple(r["sequence"])): r for r in json.loads((OLD / "plan.json").read_text())["rows"]}
    rows = json.loads((OLD / "native_answers.json").read_text())["rows"]
    summary = {}
    raw = []
    for arm in ARMS:
        summary[arm] = {}
        for repeated in (False, True):
            category = []
            for row in rows:
                seq = tuple(row["sequence"])
                if row["arm"] != arm or (seq[0] == seq[1]) != repeated:
                    continue
                truth = plan[row["group"], seq]
                true_intermediate = SWAPS[seq[0]][0]
                final = SWAPS[seq[1]][true_intermediate]
                if (truth["intermediate"], truth["final"], row["final"]) != (true_intermediate, final, final):
                    raise ValueError("Archived scoring disagrees with independently recomputed table")
                prefill = (3 - true_intermediate) if arm == "corrupted_prefill" else true_intermediate
                probes = dict(initial=0, true_intermediate=true_intermediate, oracle_final=final,
                              echo_visible=prefill, third_state=3 - prefill,
                              second_on_visible=SWAPS[seq[1]][prefill])
                if arm == "censored":
                    probes = {k: v for k, v in probes.items() if k in ("initial", "true_intermediate", "oracle_final")}
                category.append(dict(group=row["group"], sequence=seq, arm=arm, answer=row["answer"],
                                     candidate_mass=row["candidate_mass"], predictions=probes))
            summary[arm]["repeated" if repeated else "mixed"] = dict(
                rows=len(category),
                exact_matches={key: sum(r["answer"] == r["predictions"][key] for r in category)
                               for key in category[0]["predictions"]},
                greedy_candidate_mass_min=min(r["candidate_mass"] for r in category),
            )
            raw.extend(category[:2])
    return dict(count=len(rows), summary=summary, raw_examples=raw)


def step(initial, sequence):
    middle = CYCLES[sequence[0]][initial]
    return middle, CYCLES[sequence[1]][middle]


def plan():
    base = [step(0, s) for s in SEQUENCES]
    assert [final for _, final in base] == [2, 1, 3, 2]
    assert base[0][0] != base[3][0]
    rows = []
    alphabet = tuple(permutations(ALPHABET))
    for group, tags in enumerate(TAGS[:32]):
        names = alphabet[(group * 7) % len(alphabet)]
        for seq in SEQUENCES:
            middle, final = step(0, seq)
            supplied_wrong = next(x for x in (3, 2, 1, 0)
                                  if x != middle and CYCLES[seq[1]][x] not in (x, final))
            rows.append(dict(group=group, split="design" if group < 8 else "test", tags=tags.split(),
                             names=names, sequence=seq, initial=0, intermediate=middle, final=final,
                             reverse_final=step(0, seq[::-1])[-1],
                             conditional_removal_finals=[CYCLES[s][0] for s in seq[::-1]],
                             corrupted_intermediate=supplied_wrong,
                             follow_corrupted_final=CYCLES[seq[1]][supplied_wrong]))
    return rows


def chain_messages(row, arm, shots):
    names, tags = row["names"], row["tags"]
    rules = [" ".join(f"{names[i]}→{names[v]}" for i, v in enumerate(cycle)) for cycle in CYCLES]
    table = f"Each rule gives the new state for each old state.\n{tags[0]}: {rules[0]}\n{tags[1]}: {rules[1]}"
    demos = []
    if shots:
        for i, seq in enumerate(SEQUENCES):
            # A distinct list position and non-target start in each worked example.
            start = 1 + ((i + row["group"]) % 3)
            middle, end = step(start, seq)
            demos.append(f"Start {names[start]}, then {tags[seq[0]]}, then {tags[seq[1]]}: "
                         f"{names[start]} → {names[middle]} → {names[end]}.")
    first, second = (tags[s] for s in row["sequence"])
    task = (f"Now start {names[0]}. Step 1: {first}. Step 2: {second}. "
            "Apply the two rules in order. Reply with just the final state, one of A, B, C, D.")
    anchor = "Final state:"
    if arm != "censored":
        middle = row["intermediate"] if arm == "truthful_prefill" else row["corrupted_intermediate"]
        anchor = f"State after step 1: {names[middle]}. Final state:"
    return [{"role": "user", "content": "\n".join([table, *demos, task])},
            {"role": "assistant", "content": anchor}]


@torch.no_grad()
def native(model, tok, rows, shots, arms=ARMS):
    buckets = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            continue
        for arm in arms:
            prompt = tok.apply_chat_template(chain_messages(row, arm, shots), tokenize=False,
                                             reasoning_effort="none", continue_final_message=True)
            tokens, ids = candidate_ids(tok, prompt, ALPHABET)
            buckets[len(tokens)].append((row, arm, tokens, ids))
    out = []
    for jobs in buckets.values():
        for t in range(0, len(jobs), WIDTH):
            batch = jobs[t:t + WIDTH]
            padded = batch + [batch[-1]] * (WIDTH - len(batch))
            tokens = torch.stack([r[2] for r in padded]).to(model.device)
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
            for (row, arm, _, ids), logit in zip(batch, logits[:len(batch)], strict=True):
                conditional = logit[ids].softmax(-1)
                mass = float(logit.softmax(-1)[ids].sum())
                answer = ALPHABET[int(conditional.argmax())]
                out.append(dict(group=row["group"], sequence=row["sequence"], arm=arm,
                                top1_answer=answer, exact_full_vocab_top1=int(logit.argmax()) == ids[int(conditional.argmax())],
                                answer_mass=mass, probabilities=conditional.tolist(),
                                expected=row["names"][row["final"]],
                                corrupted_expected=row["names"][row["follow_corrupted_final"]],
                                supplied_wrong=row["names"][row["corrupted_intermediate"]],
                                initial=row["names"][0], intermediate=row["names"][row["intermediate"]]))
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for repeat in (False, True):
            a = [r for r in out if r["arm"] == arm and (r["sequence"][0] == r["sequence"][1]) == repeat]
            summary[arm]["repeated" if repeat else "mixed"] = dict(
                rows=len(a), exact=sum(r["top1_answer"] == r["expected"] and r["exact_full_vocab_top1"] for r in a),
                candidate_correct=sum(r["top1_answer"] == r["expected"] for r in a),
                follows_corruption=sum(r["top1_answer"] == r["corrupted_expected"] for r in a),
                echoes_wrong=sum(r["top1_answer"] == r["supplied_wrong"] for r in a),
                echoes_intermediate=sum(r["top1_answer"] == r["intermediate"] for r in a),
                copies_start=sum(r["top1_answer"] == r["initial"] for r in a),
                high_answer_mass=sum(r["answer_mass"] >= 0.85 for r in a),
            )
    required = ("censored", "truthful_prefill")
    passes = (all(r["exact"] / r["rows"] >= 0.85 for arm in required for r in summary[arm].values())
              if all(arm in summary for arm in required) else None)
    return dict(shots=shots, summary=summary, passes_competence=passes, rows=out)


def disambiguate_corruption(rows):
    corrected = []
    for row in rows:
        rule = CYCLES[row["sequence"][1]]
        forbidden = {row["intermediate"], row["final"]}
        possibilities = [x for x in (3, 2, 1, 0) if x not in forbidden and rule[x] not in (x, row["final"])]
        wrong = possibilities[0]
        corrected.append(dict(row, corrupted_intermediate=wrong, follow_corrupted_final=rule[wrong]))
    return corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--exact-alias-out", type=Path)
    parser.add_argument("--corruption-control", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = plan()
    frozen = {"archived_heuristics.json": archived(), "plan.json": dict(
        alphabet=ALPHABET, cycles=CYCLES, rows=rows, shots=(0, 4), minimum=0.85,
    )}
    for name, content in frozen.items():
        path = args.out / name
        if not path.exists():
            save(path, content)
        elif json.loads(path.read_text()) != json.loads(json.dumps(content)):
            raise ValueError(f"Frozen chain artifact was changed: {path}")
    if not (args.native or args.corruption_control):
        return
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    with budget(model, 3):
        if args.corruption_control:
            corrected = disambiguate_corruption(rows)
            save(args.out / "disambiguated_corruption_plan.json", corrected)
            result = native(model, tok, corrected, 0, ("corrupted_prefill",))
            save(args.out / "disambiguated_corruption.json", result)
            print("Disambiguated corruption", result["summary"], flush=True)
            return
        if args.exact_alias_out:
            from inkling_tail_audit import exact_alias_audit

            exact_alias_audit(model, tok, args.exact_alias_out)
        for count in (4, 0):
            result = native(model, tok, rows, count)
            save(args.out / f"chain_{count}shot.json", result)
            print("Chain", count, result["summary"], flush=True)
    if args.symmetric:
        from inkling_symmetric_operator import qualify
        out = args.out / "symmetric_4shot"
        out.mkdir(exist_ok=True)
        qualify(model, tok, out, shots=4)


if __name__ == "__main__":
    main()
