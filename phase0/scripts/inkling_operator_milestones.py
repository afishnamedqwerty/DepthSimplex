"""Audit operator shortcuts and qualify the depth and arithmetic controls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_chain_followup import ARMS, disambiguate_corruption, native, plan
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_symmetric_operator import SYMBOLS, WIDTH, cases, messages, qualify, run_queries
from inkling_tail_audit import alias
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint

ARCHIVE = Path("results/inkling_chain_followup")
SCALE_CUES = """acorn anchor apple arch arrow ashtray axe badge bamboo basin basket bay bell berry blade bloom
boat bolt bone book bowl brake branch brick bridge brook buckle bush cabin cape card castle chain chalk chair
charm chest cliff clock cloth coast coin comb cone coral cork crane creek crown cube cup curve deck deer drum
dune eagle earth edge ember estate fabric fan fence flag fog fork fox frame frog fruit garden gate gem glass
globe glove gold grain grape grass grove hammer harp haven hazel heart herb hill hook horn horse house ice ink
inlet island ivory jade jar jewel kite knot lace ladder lamp lance latch leaf lemon lens light lily lime lion
lock lodge loom lotus marble marsh mask match medal mesh mill mirror moon moss moth mountain nail nest net
night olive onion orchid otter owl palm park path pebble pen petal pine pipe plate plume pool porch port prism
quill raft rail rake reed ribbon ridge ring river road rock roof root rope rose sail salt scarf seed shell ship
shore silk slate smoke snail snow soap sock spear spider spike spool spring star stem stick stone stool straw
stream string sun swan sword table thorn thread tide tile tin torch tower trail tray tree trunk tulip vase vine
wall wand wave well wheel wick willow wind wing wolf wool wreath yarn zinc""".split()


def autopsy(tok, observed, rows, *, balanced=False, separated=False):
    features = defaultdict(lambda: {"design": [], "test": []})
    raw = {"design": [], "test": []}
    labels = {"design": [], "test": []}
    mass = defaultdict(list)
    records = {}
    for row in rows:
        split = row["split"]
        for mode, item in enumerate(observed[str(row["group"])]):
            msgs = messages(row, mode, 1, 4, balanced=balanced, separated=separated)
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             reasoning_effort="none", continue_final_message=True)
            _, canonical = candidate_ids(tok, prompt, SYMBOLS)
            if "answer_token_ids" in item and canonical != item["answer_token_ids"]:
                raise ValueError("The readout came from a different prompt")
            sparse = dict(zip(item["top_token_ids"], item["top_token_probabilities"], strict=True))
            lexical = set(row["tags"]) | {"tag", "tags", "rule", "rules", "active", "first", "maps", "mapping"}
            bins = defaultdict(float)
            modes = defaultdict(dict)
            for i, probability in sparse.items():
                text = tok.decode([i], clean_up_tokenization_spaces=False)
                normalized = text.strip().casefold()
                kind = ("canonical" if i in canonical else "alias" if alias(text) else
                        "format" if not normalized or re.fullmatch(r"[^\w\s]+", normalized) else
                        "cue_or_rule" if normalized in lexical else "other")
                bins[kind] += probability
                key = str(i)
                modes[kind][key] = probability
                modes["all"][key] = probability
                if i not in canonical:
                    modes["nonanswer"][key] = probability
                records.setdefault(i, dict(text=text, categories=set()))["categories"].add(kind)
            if "alias_probabilities" in item:
                bins["exact_alias"] = sum(item["alias_probabilities"].values())
            for key in ("canonical", "alias", "format", "cue_or_rule", "other", "exact_alias"):
                mass[key].append(bins[key])
            mass["all_top32"].append(sum(sparse.values()))
            mass["nonanswer_top32"].append(sum(v for i, v in sparse.items() if i not in canonical))
            for name in ("all", "canonical", "alias", "format", "cue_or_rule", "other", "nonanswer"):
                features[name][split].append(modes[name])
            for name, extra in (("answer_buckets", {}), ("exact_alias_buckets", item.get("alias_probabilities", {}))):
                p = np.asarray(item["probabilities"]) * item["candidate_mass"]
                buckets = np.r_[p, max(0.0, 1 - item["candidate_mass"] - sum(extra.values()))]
                features[name][split].append({f"bucket_{i}": float(np.log(max(v, 1e-12))) for i, v in enumerate(buckets)}
                                             | {f"alias_{i}": float(np.log(max(v, 1e-12))) for i, v in extra.items()})
            raw[split].append(sparse)
            labels[split].append(mode)
    methods = {}
    weights = {}
    rng = np.random.default_rng(7691)
    group_boots = rng.integers(len(labels["test"]) // 2, size=(1000, len(labels["test"]) // 2))
    y = np.array(labels["test"])
    for name, data in features.items():
        if not any(data["design"]):
            methods[name] = dict(auc=0.5, features=0)
            continue
        pipe = make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                             LogisticRegression(C=1, random_state=0))
        pipe.fit(data["design"], labels["design"])
        pred = pipe.predict_proba(data["test"])[:, 1]
        auc = float(roc_auc_score(y, pred))
        ci = []
        for groups in group_boots:
            indexes = (2 * groups[:, None] + np.arange(2)).ravel()
            ci.append(roc_auc_score(y[indexes], pred[indexes]))
        methods[name] = dict(auc=auc, orientation_free_auc=max(auc, 1 - auc),
                             bootstrap_95=np.quantile(ci, [0.025, 0.975]).tolist(), features=len(pipe[2].coef_[0]))
        if name == "all":
            weights = dict(zip(pipe[0].get_feature_names_out(), pipe[2].coef_[0], strict=True))
    tokens = []
    for i, token in records.items():
        p = np.array([x.get(i, 0) for x in raw["test"]])
        a = float(roc_auc_score(y, p))
        tokens.append(dict(id=i, text=token["text"], categories=sorted(token["categories"]), auc=a,
                           observed=int(np.count_nonzero(p)), weight=float(weights.get(str(i), 0)),
                           mean_mass_by_mode=[float(p[y == mode].mean()) for mode in (0, 1)]))
    tokens.sort(key=lambda t: -abs(t["weight"]))
    return dict(methods=methods, tokens=tokens, mass={k: dict(mean=float(np.mean(v)), median=float(np.median(v)),
                                                              maximum=float(max(v))) for k, v in mass.items()},
                token_probability_censoring="Missing top-32 entries coded as zero; exact aliases recorded when supplied.",
                splits=Counter(r["split"] for r in rows))


def read_corruption(result):
    modes = defaultdict(Counter)
    for r in result["rows"]:
        kind = "repeated" if r["sequence"][0] == r["sequence"][1] else "mixed"
        choices = {r["supplied_wrong"]: "echoed", r["corrupted_expected"]: "applied_second_to_wrong",
                   r["expected"]: "true_answer"}
        if len(choices) != 3:
            raise ValueError("Corrupted and true outputs overlap")
        mode = choices.get(r["top1_answer"], "other") if r["exact_full_vocab_top1"] else "outside_alphabet"
        modes[kind][mode] += 1
    return {k: dict(v) for k, v in modes.items()} | {"total": dict(sum(modes.values(), Counter()))}


def shortcut_pass(audit):
    return audit["methods"]["all"]["orientation_free_auc"] <= 0.55


def scale_rows(tok, initial_rows):
    former = {tag for r in initial_rows for tag in r["tags"]}
    cues = np.random.default_rng(840191).permutation(sorted(set(SCALE_CUES) - former)).tolist()
    generated = []
    for offset in range(0, len(cues) - 1, 2):
        tags = cues[offset:offset + 2]
        k = len(generated)
        row = dict(group=100 + k, split="test", tags=tags, check=k % 3, operand=(k // 3) % 3)
        a, b = tags
        lines = [f"Tag {a} maps A to B, B to C, and C to A.", f"Tag {b} maps A to C, B to A, and C to B."]
        row.update(table=" ".join(lines if k % 2 == 0 else lines[::-1]),
                   delayed_answers=[(row["operand"] + 1) % 3, (row["operand"] - 1) % 3])
        for q in (1, 2):
            counters = []
            for i in (0, 1):
                prompt = tok.apply_chat_template(messages(row, i, q, 4, balanced=True, separated=True), tokenize=False,
                                                 reasoning_effort="none", continue_final_message=True)
                tokens, _ = candidate_ids(tok, prompt, SYMBOLS)
                counters.append(Counter(tokens.tolist()))
            if counters[0] != counters[1]:
                break
        else:
            generated.append(row)
        if len(generated) == 64:
            break
    if len(generated) != 64:
        raise ValueError(f"Only {len(generated)} fresh equal-token pairs")
    return generated


def scale_separated(model, tok, out, rows, first, alias_ids):
    scaled = out / "scaled"
    scaled.mkdir(exist_ok=True)
    fresh = scale_rows(tok, rows)
    design = [r for r in rows if r["split"] == "design"]
    save(scaled / "plan.json", dict(design=design, held_out=fresh))
    with budget(model, 3):
        immediate = run_queries(model, tok, fresh, 1, shots=4, top_tokens=True, balanced=True,
                                separated=True, alias_ids=alias_ids)
    immediate.update({r["group"]: first[r["group"]] for r in design})
    save(scaled / "immediate.json", immediate)
    audit = autopsy(tok, {str(k): v for k, v in immediate.items()}, design + fresh, balanced=True, separated=True)
    save(scaled / "top32.json", audit)
    passes = shortcut_pass(audit)
    save(scaled / "gate.json", dict(passes=passes, metric="held-out top-32 vocabulary AUC", maximum=0.55))
    qualify(model, tok, scaled, shots=4, rows=design + fresh, balanced=True, separated=True, initial=immediate)


def arithmetic_rows(starts=range(2, 26)):
    """Freeze repeated and mixed cases with same-answer order controls at nearby operands."""
    def apply(op, x):
        return x + 2 if op == 0 else 2 * x

    rows = []
    for start in starts:
        for ops in ((0, 0), (0, 1), (1, 0), (1, 1)):
            middle = apply(ops[0], start)
            final = apply(ops[1], middle)
            bad = next(x for x in (middle + 1, middle - 1, middle + 3)
                       if len({x, final, apply(ops[1], x)}) == 3)
            target = dict(group=start, sequence=ops, initial=start, intermediate=middle, final=final,
                          wrong=bad, corrupt_final=apply(ops[1], bad),
                          reverse_final=apply(ops[0], apply(ops[1], start)))
            if ops[0] != ops[1]:
                twin_start = start + 1 if ops == (0, 1) else start - 1
                assert target["final"] == apply(ops[0], apply(ops[1], twin_start))
                target["same_answer_twin"] = [twin_start, *ops[::-1]]
                assert final != target["reverse_final"]
            assert final != start
            rows.append(target)
    return rows


def arithmetic_prompt(tok, row, arm, *, explicit_step2=False):
    names = ("add 2", "double the current number")
    op1, op2 = (names[x] for x in row["sequence"])
    instruction = (f"Start with {row['initial']}. First, {op1}. Then, {op2}. "
                   "Give the final integer only.")
    supplied = row["intermediate"] if arm == "truthful_prefill" else row["wrong"]
    anchor = "The final integer is" if arm == "censored" else f"After step 1 the number is {supplied}. The final integer is"
    if explicit_step2 and arm != "censored":
        anchor = (f"After step 1 the number is {supplied}. The second operation is to {op2}. "
                  "Applying it to that intermediate, the final integer is")
    return tok.apply_chat_template([{"role": "user", "content": instruction},
                                    {"role": "assistant", "content": anchor}], tokenize=False,
                                   reasoning_effort="none", continue_final_message=True)


def integer_slot(tok, prompt, values):
    base = tok.encode(prompt + " ", add_special_tokens=False)
    ids = []
    for value in values:
        tokens = tok.encode(prompt + f" {value}", add_special_tokens=False)
        if tokens[:-1] != base:
            raise ValueError(f"The integer {value} does not occupy a single token after the answer space")
        ids.append(tokens[-1])
    return torch.tensor(base), ids


@torch.no_grad()
def arithmetic_native(model, tok, rows, *, explicit_step2=False):
    groups = defaultdict(list)
    for r in rows:
        candidate_values = list(dict.fromkeys([r["final"], r["corrupt_final"], r["wrong"], r["intermediate"],
                                                r["initial"], r["reverse_final"]]))
        for arm in ARMS:
            prompt = arithmetic_prompt(tok, r, arm, explicit_step2=explicit_step2)
            tokens, ids = integer_slot(tok, prompt, candidate_values)
            groups[len(tokens)].append((r, arm, tokens, ids, candidate_values))
    result = []
    for group in groups.values():
        for offset in range(0, len(group), WIDTH):
            live = group[offset:offset + WIDTH]
            padded = live + [live[-1]] * (WIDTH - len(live))
            text = torch.stack([r[2] for r in padded]).to(model.device)
            logits = model(input_ids=text, use_cache=False, logits_to_keep=2).logits[:len(live)].float().cpu()
            for (row, arm, tokens, ids, values), (pre_space, logit) in zip(live, logits, strict=True):
                winner = int(logit.argmax())
                p = logit.softmax(-1)
                answer = next((v for i, v in zip(ids, values, strict=True) if i == winner), None)
                result.append(dict(**row, arm=arm, answer=answer,
                                   greedy_token=tok.decode([winner]), true_mass=float(p[ids[0]]),
                                   answer_space_was_greedy=int(pre_space.argmax()) == int(tokens[-1]),
                                   correct=answer == row["final"]))
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for name, repeat in (("repeated", True), ("mixed", False)):
            matched = [r for r in result if r["arm"] == arm and (r["sequence"][0] == r["sequence"][1]) == repeat]
            summary[arm][name] = dict(total=len(matched), correct=sum(r["correct"] for r in matched),
                                      echoed=sum(r["answer"] == r["wrong"] for r in matched),
                                      followed=sum(r["answer"] == r["corrupt_final"] for r in matched))
    passes = all(row["correct"] / row["total"] >= 0.85
                 for arm in ("censored", "truthful_prefill") for row in summary[arm].values())
    return dict(summary=summary, passes=passes, explicit_second_operation=explicit_step2, rows=result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", choices=("offline", "balanced", "separated", "depth5", "depth7", "arithmetic",
                                      "arithmetic-confirm"), required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    rows = cases()
    if args.arm == "offline":
        observed = json.loads((ARCHIVE / "symmetric_4shot" / "immediate.json").read_text())
        audited = autopsy(tok, observed, rows)
        save(args.out / "original_top32.json", audited)
        save(args.out / "corrected_corruption_breakdown.json",
             read_corruption(json.loads((ARCHIVE / "disambiguated_corruption.json").read_text())))
        for r in rows:
            for query in (1, 2):
                tokens = [tok.apply_chat_template(messages(r, i, query, 4, balanced=True),
                                                  reasoning_effort="none", continue_final_message=True,
                                                  return_dict=False) for i in (0, 1)]
                if Counter(tokens[0]) != Counter(tokens[1]):
                    raise ValueError(f"Failed token multiset balance: {r['group']}, {query}")
        for r in arithmetic_rows():
            for arm in ARMS:
                integer_slot(tok, arithmetic_prompt(tok, r, arm), [r[k] for k in ("final", "wrong", "corrupt_final")])
        return
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    if args.arm in ("balanced", "separated"):
        output = args.out / args.arm
        output.mkdir(exist_ok=True)
        alias_ids = sorted(i for i in set(tok.get_vocab().values())
                           if alias(tok.decode([i], clean_up_tokenization_spaces=False)))
        separated = args.arm == "separated"
        if separated:
            saved = output / "immediate.json"
            if saved.exists():
                first = {int(k): v for k, v in json.loads(saved.read_text()).items()}
                audit = json.loads((output / "top32.json").read_text())
            else:
                with budget(model, 3):
                    first = run_queries(model, tok, rows, 1, shots=4, top_tokens=True, balanced=True,
                                        separated=True, alias_ids=alias_ids)
                save(saved, first)
                audit = autopsy(tok, {str(k): v for k, v in first.items()}, rows, balanced=True, separated=True)
                save(output / "top32.json", audit)
            passes = shortcut_pass(audit)
            gate = output / "gate.json"
            pending = gate.with_suffix(".json.pending")
            save(pending, dict(passes=passes, metric="held-out top-32 vocabulary AUC", maximum=0.55))
            pending.replace(gate)
            print("Separated immediate AUC", audit["methods"]["all"], "passes", passes, flush=True)
            if passes:
                qualify(model, tok, output, shots=4, rows=rows, balanced=True, separated=True, initial=first)
                scale_separated(model, tok, args.out, rows, first, alias_ids)
        else:
            qualify(model, tok, output, shots=4, rows=rows, balanced=True, alias_ids=alias_ids)
            observed = json.loads((output / "immediate.json").read_text())
            save(output / "top32.json", autopsy(tok, observed, rows, balanced=True))
    elif args.arm in ("arithmetic", "arithmetic-confirm"):
        confirm = args.arm == "arithmetic-confirm"
        rows = arithmetic_rows(range(26, 50) if confirm else range(2, 26))
        save(args.out / f"{args.arm}_plan.json", rows)
        with budget(model, 3):
            results = arithmetic_native(model, tok, rows, explicit_step2=confirm)
        save(args.out / f"{args.arm}.json", results)
        print(args.arm, results["summary"], flush=True)
    else:
        depth = int(args.arm[-1])
        rows = disambiguate_corruption(plan())
        with budget(model, depth):
            results = native(model, tok, rows, 0, ARMS)
        results["depth"] = depth
        results["corrupted_breakdown"] = read_corruption(dict(rows=[r for r in results["rows"]
                                                                    if r["arm"] == "corrupted_prefill"]))
        save(args.out / f"{args.arm}.json", results)
        print(args.arm, results["summary"], flush=True)


if __name__ == "__main__":
    main()
