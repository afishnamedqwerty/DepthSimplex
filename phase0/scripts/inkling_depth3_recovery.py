"""Measure cross-route numeric decodability and causally audit stable Depth-3 recoveries."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, journal, line_records, render
from inkling_corruption_mediation import setup
from inkling_depth3_peeling import all_state, load_state, outcome, transplant
from inkling_depth3_vertical import call
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import execute
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply, scratchpad_prompt
from phase0.analysis.inkling import budget

STABILITY = Path("results/inkling_depth3_vertical/peeling/class_stability.jsonl")


def probe_rows(tokenizer):
    order = np.random.default_rng(121614).permutation(24)
    design = set(order[:12].tolist())
    rows = []
    for group, n in enumerate(range(52, 100, 2)):
        for value in (2 * n, 4 * n - 4):
            for first, initial in enumerate((value - 2, value // 2, value - 4)):
                for second in range(3):
                    final = apply(second, value)
                    prompt, _ = render(tokenizer, initial, (first, second))
                    tokens, ids = integer_slot(tokenizer, prompt, (final,))
                    rows.append(
                        dict(
                            group=group,
                            design=group in design,
                            initial=initial,
                            first=first,
                            second=second,
                            y1=value,
                            y2=final,
                            tokens=tokens,
                            id=ids[0],
                        )
                    )
    return rows


def quality(guess, truth, rows):
    guess = np.asarray(guess)
    truth = np.asarray(truth)
    error = guess - truth
    correlation = float(np.corrcoef(guess, truth)[0, 1]) if np.std(guess) > 1e-6 else 0.0
    correct = 0
    pairs = 0
    for g in sorted({r["group"] for r in rows}):
        a = [i for i, r in enumerate(rows) if r["group"] == g and r["second"] == 1]
        b = [i for i, r in enumerate(rows) if r["group"] == g and r["second"] == 2]
        for i in a:
            for j in b:
                if rows[i]["y2"] == rows[j]["y2"] and truth[i] != truth[j]:
                    pairs += 1
                    correct += float((guess[i] - guess[j]) * (truth[i] - truth[j]) > 0)
                    correct += 0.5 * float(abs(guess[i] - guess[j]) < 1e-8)
    return dict(
        r2=float(1 - np.mean(error**2) / np.var(truth)),
        mae=float(np.mean(np.abs(error))),
        correlation=correlation,
        exact=float(np.mean(np.round(guess) == truth)),
        matched_final_order=correct / pairs if pairs else None,
        matched_final_pairs=pairs,
    )


def score_probes(rows, acts):
    y = np.array([r["y1"] for r in rows], dtype=float)
    x = np.array([[r["initial"], r["y2"]] for r in rows], dtype=float)
    output = {}
    for a, b in ((0, 1), (1, 0), (0, 2)):
        train = np.array([r["design"] and r["first"] == a and r["native_correct"] for r in rows])
        test = np.array([not r["design"] and r["first"] == b and r["native_correct"] for r in rows])
        exact = [r for i, r in enumerate(rows) if test[i]]
        values = {"x_only": x[:, :1], "y2_only": x[:, 1:], "x_and_y2": x, **acts}
        results = {}
        for key, value in values.items():
            normalizer = StandardScaler().fit(value[train])
            features = normalizer.transform(value)
            # Scale the ridge penalty by dimensionality to compare scalar and activation features.
            reg = Ridge(alpha=max(1e-6, 0.01 * features.shape[1])).fit(features[train], y[train])
            pred = reg.predict(features[test])
            results[key] = quality(pred, y[test], exact)
            if key in acts:
                rng = np.random.default_rng(61310)
                shuffled = reg.predict(features[test][rng.permutation(test.sum())])
                results[key]["shuffled_r2"] = quality(shuffled, y[test], exact)["r2"]
        output[f"{a}_to_{b}"] = dict(train=int(train.sum()), test=int(test.sum()), scores=results)
    return output


def probe(model, tokenizer, out):
    rows = probe_rows(tokenizer)
    acts = {f"write:P{i}B{j}": [] for i in (1, 2, 3) for j in (2, 3)}
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        tokens = torch.stack([r["tokens"] for r in batch]).to(model.device)
        tap = {}
        logits, _ = call(model, tokens, stash=tap)
        for k in acts:
            acts[k].append(tap[k].float().cpu().numpy())
        for row, logit in zip(batch, logits, strict=True):
            row["native_correct"] = int(logit.argmax()) == row["id"]
    acts = {k: np.concatenate(v) for k, v in acts.items()}
    meta = [{k: v for k, v in r.items() if k != "tokens"} for r in rows]
    report = dict(rows=meta, transfer=score_probes(meta, acts))
    save(out / "probe.json", report)
    print("Cross-route probe", len(rows), sum(r["native_correct"] for r in rows), flush=True)


def scratchpad_dose(model, tokenizer, row):
    w = row["wrong"]
    answers = []
    treatment = []
    for delta in (0, -2, -1, 1, 2, -3, 3):
        wrong = w + delta
        if wrong == row["intermediate"] or wrong == row["final"]:
            continue
        variant = dict(row, wrong=wrong)
        text = scratchpad_prompt(tokenizer, variant, "wrong_scratchpad")
        t, ids = integer_slot(tokenizer, text, (row["final"],))
        treatment.append(t)
        answers.append((wrong, ids[0]))
        if len(answers) == 5:
            break
    logits = execute(model, torch.stack(treatment).to(model.device))
    p = logits.softmax(-1)
    return [
        dict(
            value=val,
            true_answer=int(z.argmax()) == aid,
            tv=float(tv(q - p[0])),
            true_mass=float(q[aid]),
            answer=tokenizer.decode([int(z.argmax())]),
        )
        for (val, aid), z, q in zip(answers, logits, p, strict=True)
    ]


def backward(model, tokenizer, row):
    _, _, _, region, prompts = setup(tokenizer, row, row["recipe"])
    tokens = torch.stack(prompts).to(model.device)
    frame, native, gap = load_state(model, tokens)
    order = [1, 0, 3, 2]
    scopes = {
        "input_only": (region["input"],),
        "post_input": ((region["input"][1], frame.prefix),),
        "input_op1_op2": tuple(region[r] for r in ("input", "op1", "op2")),
        "scratch_and_answer_prefix": ((region["scratchpad"][0], frame.prefix),),
        "input_onward": ((region["input"][0], frame.prefix),),
    }
    sites = tuple(i for layers in block_sites(model).values() for i in layers)
    paths = {}
    if gap < 0.001:
        for name, spans in scopes.items():
            paths[name] = {
                "kv": outcome(
                    execute(model, transplant(frame, frame.cache, sites, spans, order)), native, order
                ),
                "with_carried": outcome(
                    execute(model, transplant(frame, frame.cache, sites, spans, order, mutable=True)),
                    native,
                    order,
                ),
            }
        paths["whole"] = all_state(model, frame, native, order)
    return dict(reference_tv=gap, paths=paths)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_runner()
    float32_arithmetic(model)
    with budget(model, 3):
        if not (a.out / "probe.json").exists():
            probe(model, tokenizer, a.out)
        path = a.out / "recovery_audit.jsonl"
        known = {(x["initial"], tuple(x["sequence"])) for x in line_records(path)}
        for row in line_records(STABILITY):
            if row["classification"] != "true_answer" or row["recipe"] is None:
                continue
            key = (row["initial"], tuple(row["sequence"]))
            if key in known:
                continue
            dose = scratchpad_dose(model, tokenizer, row)
            replay = backward(model, tokenizer, row)
            journal(
                path,
                dict(
                    initial=key[0],
                    sequence=key[1],
                    family=row["family"],
                    recipe=row["recipe"],
                    dose=dose,
                    **replay,
                ),
            )
            print(
                "Recovery",
                key,
                "natural doses",
                [(d["true_answer"], round(d["tv"], 2)) for d in dose],
                flush=True,
            )


if __name__ == "__main__":
    main()
