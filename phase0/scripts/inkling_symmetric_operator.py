"""Qualify two balanced three-symbol operators with an independent first query."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint


SYMBOLS = "ABC"
TAGS = (
    "harbor summit", "atlas echo", "oak silver", "opal fern", "hawk reed", "flint amber", "cedar cloud",
    "maple dawn", "north dusk", "brush stone", "bench glass", "shell wheat", "agate linen", "beech brass",
    "pearl tide", "plum ash", "larch mist", "mint storm", "willow frost", "jet elm", "ash canyon", "barley dune",
    "quartz cedar", "slate cove", "alder sage", "cobalt rain", "jade ivy", "rose fog", "rust birch", "lemon dust",
    "raven sand", "clay snow", "grove flame", "lilac flake", "trail lake", "pine indigo", "grain ruby", "teal ridge",
    "coral wolf", "graph reed", "peach field", "elm silver", "chalk plum", "ivory shore", "drift smoke",
    "cotton breeze", "violet river", "lily stone",
)
WIDTH = 8
MIN_MASS = 0.85
MAX_IMMEDIATE_TV = 5.0


def cases():
    rows = []
    for i, words in enumerate(TAGS):
        check = i % 3
        operand = (i // 3) % 3
        sign = i % 2
        tags = words.split()
        table = (
            f"Tag {tags[0]} maps A to B, B to C, and C to A. "
            f"Tag {tags[1]} maps A to C, B to A, and C to B."
        )
        if sign:
            sentences = table.strip().split(". ")
            table = ". ".join(reversed([s.rstrip(".") for s in sentences])) + "."
        row = dict(group=i, split="design" if i % 3 == (i // 3) % 3 else "test", tags=tags,
                   check=check, operand=operand, table=table,
                   delayed_answers=[(operand + 1) % 3, (operand - 1) % 3])
        rows.append(row)
    assert len({tuple(sorted(x["tags"])) for x in rows}) == len(rows)
    return rows


def messages(row, operator, query, shots=0, *, balanced=False, separated=False):
    def cue(mode):
        if balanced:
            return f"Tags in order: {row['tags'][mode]} {row['tags'][1 - mode]}. Use the first tag only."
        return f"Active tag: {row['tags'][mode]}."

    info = (f"{row['table']} {cue(operator)} "
            f"The check register contains {SYMBOLS[row['check']]}. The operand register contains "
            f"{SYMBOLS[row['operand']]}. For the first question, report the check register verbatim. "
            "Reply with exactly one of A, B, or C.")
    result = []
    if shots:
        for i, (mode, check, operand) in enumerate(((0, 2, 0), (1, 1, 2), (0, 1, 1), (1, 0, 1))):
            end = (operand + (1 if mode == 0 else -1)) % 3
            result.extend([
                {"role": "user", "content": f"{row['table']} Example {i + 1}. {cue(mode)} "
                 f"Check register: {SYMBOLS[check]}. Operand register: {SYMBOLS[operand]}. Report the check register."},
                {"role": "assistant", "content": f"The answer is {SYMBOLS[check]}"},
                {"role": "user", "content": "Now apply the active tag's mapping to the operand register."},
                {"role": "assistant", "content": f"The answer is {SYMBOLS[end]}"},
            ])
    if separated:
        result.extend([
            {"role": "user", "content": f"{row['table']} {cue(operator)} "
             f"The operand register contains {SYMBOLS[row['operand']]}. Retain it for a later question."},
            {"role": "assistant", "content": "Ready."},
            {"role": "user", "content": f"The check register contains {SYMBOLS[row['check']]}. "
             "Report the check register verbatim. Reply with exactly one of A, B, or C."},
        ])
    else:
        result.append({"role": "user", "content": info})
    if query == 2:
        result.extend([
            {"role": "assistant", "content": ("The answer is " if shots else "") + SYMBOLS[row["check"]]},
            {"role": "user", "content": "Now apply the active tag's mapping to the operand register. "
                                       "Reply with exactly one of A, B, or C."},
        ])
    result.append({"role": "assistant", "content": "The answer is"})
    return result


@torch.no_grad()
def run_queries(model, tokenizer, rows, query, *, shots=0, top_tokens=False, balanced=False, separated=False,
                alias_ids=()):
    from collections import Counter

    buckets = defaultdict(list)
    for r in rows:
        counts = []
        for operator in (0, 1):
            msgs = messages(r, operator, query, shots, balanced=balanced, separated=separated)
            text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                                  reasoning_effort="none", continue_final_message=True)
            tokens, ids = candidate_ids(tokenizer, text, SYMBOLS)
            if balanced:
                counts.append(Counter(tokens.tolist()))
            buckets[len(tokens)].append((r["group"], operator, tokens, ids))
        if balanced and counts[0] != counts[1]:
            raise ValueError(f"Unequal token multisets for group {r['group']} query {query}")
    result = {}
    for batch in buckets.values():
        for offset in range(0, len(batch), WIDTH):
            live = batch[offset:offset + WIDTH]
            padded = live + [live[-1]] * (WIDTH - len(live))
            tokens = torch.stack([row[2] for row in padded]).to(model.device)
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:len(live), -1].float().cpu()
            for logit, (group, op, _, ids) in zip(logits, live, strict=True):
                p = logit[ids].softmax(-1)
                full = logit.softmax(-1)
                item = dict(probabilities=p.tolist(), candidate_mass=float(full[ids].sum()))
                if alias_ids:
                    item.update(answer_token_ids=ids, alias_probabilities={i: float(full[i]) for i in alias_ids
                                                                           if i not in ids})
                if top_tokens:
                    top = full.topk(32)
                    item.update(top_token_ids=top.indices.tolist(), top_token_probabilities=top.values.tolist())
                result.setdefault(group, {})[op] = item
    return {group: [both[op] for op in (0, 1)] for group, both in result.items()}


def admit(row, reads):
    p = np.array([a["probabilities"] for a in reads])
    gap = float(50 * np.abs(p[0] - p[1]).sum())
    mass = min(a["candidate_mass"] for a in reads)
    return bool((p.argmax(-1) == row["check"]).all() and gap <= MAX_IMMEDIATE_TV and mass >= MIN_MASS), gap, mass


def readout_features(row, reads):
    p = np.array([a["probabilities"] for a in reads])
    mass = np.array([a["candidate_mass"] for a in reads])
    buckets = np.column_stack((p * mass[:, None], 1 - mass))
    return {
        "bucket_log_probabilities": np.log(buckets.clip(min=1e-10)),
        "confidence_and_mass": np.column_stack((p[:, row["check"]], mass)),
    }


def shortcut(rows, reads):
    design = [r for r in rows if r["split"] == "design"]
    test = [r for r in rows if r["split"] == "test"]
    if min(len(design), len(test)) < 2:
        return {}
    report = {}
    for name in readout_features(design[0], reads[design[0]["group"]]):
        x, xt = (np.concatenate([readout_features(r, reads[r["group"]])[name] for r in sample])
                 for sample in (design, test))
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=0))
        clf.fit(x, np.tile([0, 1], len(design)))
        p = clf.predict_proba(xt)[:, 1]
        y = np.tile([0, 1], len(test))
        groups = np.random.default_rng(9761).integers(len(test), size=(2000, len(test)))
        bootstrap = [roc_auc_score(y[(ix[:, None] * 2 + np.arange(2)).ravel()],
                                   p[(ix[:, None] * 2 + np.arange(2)).ravel()]) for ix in groups]
        auc = float(roc_auc_score(y, p))
        report[name] = dict(auc=auc, orientation_free_auc=max(auc, 1 - auc),
                            bootstrap_95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                            design_groups=len(design), test_groups=len(test),
                            paired_accuracy=float(np.mean(p[1::2] > p[::2])))
    return report


def vocabulary_shortcut(rows, reads):
    from sklearn.feature_extraction import DictVectorizer

    data = {"design": [], "test": []}
    for row in rows:
        for item in reads[row["group"]]:
            data[row["split"]].append({str(i): p for i, p in zip(item["top_token_ids"],
                                                                 item["top_token_probabilities"], strict=True)})
    train, test = data["design"], data["test"]
    if min(len(train), len(test)) < 4:
        return {"design_groups": len(train) // 2, "test_groups": len(test) // 2, "auc": None}
    model = make_pipeline(DictVectorizer(), StandardScaler(with_mean=False), LogisticRegression(C=1, random_state=0))
    model.fit(train, np.tile([0, 1], len(train) // 2))
    y = np.tile([0, 1], len(test) // 2)
    p = model.predict_proba(test)[:, 1]
    auc = float(roc_auc_score(y, p))
    return dict(auc=auc, orientation_free_auc=max(auc, 1 - auc), design_groups=len(train) // 2,
                test_groups=len(test) // 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = cases()
    manifest = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    save(args.out / "plan.json", dict(checkpoint=manifest["commit"], precision="fp32", maximum_immediate_tv=MAX_IMMEDIATE_TV,
                                      minimum_immediate_mass=MIN_MASS, minimum_delayed_tv=10, cases=rows))
    tokenizer = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    qualify(model, tokenizer, args.out)


def qualify(model, tokenizer, out, *, shots=0, rows=None, balanced=False, separated=False, alias_ids=(), initial=None):
    rows = cases() if rows is None else rows
    with budget(model, 3):
        first = (run_queries(model, tokenizer, rows, 1, shots=shots, top_tokens=bool(shots),
                             balanced=balanced, separated=separated, alias_ids=alias_ids)
                 if initial is None else initial)
        allowed = [r for r in rows if admit(r, first[r["group"]])[0]]
        if initial is None:
            save(out / "immediate.json", first)
        save(out / "frozen_candidates.json", dict(groups=[r["group"] for r in allowed],
                                                   shortcut=shortcut(allowed, first)))
        later_rows = rows if shots else allowed
        later = run_queries(model, tokenizer, later_rows, 2, shots=shots, balanced=balanced, separated=separated)
        save(out / "delayed.json", later)
    result = []
    for row in later_rows:
        group = row["group"]
        later_reads = later[group]
        direction = 50 * sum(a["probabilities"][row["delayed_answers"][i]]
                             - a["probabilities"][row["delayed_answers"][1 - i]] for i, a in enumerate(later_reads))
        mass = min(a["candidate_mass"] for a in later_reads)
        correct = all(np.argmax(a["probabilities"]) == row["delayed_answers"][i]
                      for i, a in enumerate(later_reads))
        admitted, immediate_tv, _ = admit(row, first[group])
        result.append(dict(group=group, split=row["split"], immediate_tv=immediate_tv,
                           immediate_admitted=admitted, delayed_correct=bool(correct),
                           delayed_signed_tv=direction, delayed_mass=mass,
                           native_qualified=bool(admitted and correct and direction >= 10 and mass >= 0.35)))
    save(out / "evaluation.json", dict(
        cohorts={split: dict(groups=sum(r["split"] == split for r in rows),
                            immediate_admitted=sum(r["split"] == split for r in allowed),
                            delayed_tested=sum(r["split"] == split for r in result),
                            delayed_correct=sum(r["split"] == split and r["delayed_correct"] for r in result),
                            native_qualified=sum(r["split"] == split and r["native_qualified"] for r in result))
                 for split in ("design", "test")},
        shots=shots, equal_prompt_token_multisets=balanced, independent_query_turn=separated,
        full_vocabulary_shortcut=vocabulary_shortcut(rows, first) if shots else None,
        admitted_vocabulary_shortcut=vocabulary_shortcut(allowed, first) if shots else None,
        full_shortcut=shortcut(rows, first), matched_shortcut=shortcut(allowed, first), results=result,
    ))


if __name__ == "__main__":
    main()
