"""Construct analytic equal-forecast and separated-future examples for the two-regime assay."""

import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process


ALPHABET = "ABC"
PERMUTATIONS = tuple(permutations(ALPHABET))
HEADER = (
    "One hidden regime is chosen with equal probability and never changes. The hidden state begins "
    "uniformly on A, B, C. In the sticky regime it stays with probability 0.84 and moves to each other "
    "state with probability 0.08. In the alternating regime it stays with probability 0.08 and moves "
    "to each other state with probability 0.46. After each transition its matching symbol has probability "
    "0.76 and each other symbol has probability 0.12. Predict the next observed symbol. Observations:"
)


def key(*words):
    mapped = [tuple(w.translate(str.maketrans(ALPHABET, "".join(p))) for w in words) for p in PERMUTATIONS]
    return min((tuple(sorted(item[:2])), *item[2:]) for item in mapped)


def arrays():
    length = 8
    words = np.asarray(list(product(range(3), repeat=length)))
    process = Process("sticky_alternating", [(0.08, 0.76), (0.46, 0.76)], [0.5, 0.5], length + 3)
    filtered = run_filter(process, words)
    states = filtered["b"][:, -1]
    mixture = filtered["w"][:, -1]
    immediate = futures(process, states, 1)
    pairs = cKDTree(immediate).query_pairs(0.002, p=1, output_type="ndarray")
    pairs = pairs[np.abs(mixture[pairs[:, 0], 0] - mixture[pairs[:, 1], 0]) >= 0.35]
    names = ["".join(ALPHABET[x] for x in r) for r in words]
    predictions = {}
    for suffix in product(range(3), repeat=2):
        mass = states @ process.T[suffix[0]] @ process.T[suffix[1]]
        probability = mass.sum(-1)
        forecast = futures(process, mass / probability[:, None], 1)
        predictions["".join(ALPHABET[x] for x in suffix)] = (probability, forecast)
    return process, names, pairs, mixture, immediate, predictions


def build():
    process, names, pairs, mixture, immediate, predictions = arrays()
    cases = {}
    for a, b in pairs:
        first, second = names[a], names[b]
        options = []
        for suffix, (probability, forecast) in predictions.items():
            if min(probability[a], probability[b]) < 0.05:
                continue
            effect = float(50 * np.abs(forecast[a] - forecast[b]).sum())
            options.append((effect, suffix, probability, forecast))
        if not options:
            continue
        effect, suffix, probability, forecast = max(options, key=lambda row: row[0])
        if effect < 5:
            continue
        identity = key(first, second)
        candidate = dict(
            histories=[first, second], common_suffix=suffix, prefix_groups=[first[:4], second[:4]],
            sticky_posterior=mixture[[a, b], 0].tolist(), immediate_forecasts=immediate[[a, b]].tolist(),
            immediate_tv=float(50 * np.abs(immediate[a] - immediate[b]).sum()),
            suffix_probabilities=probability[[a, b]].tolist(), delayed_forecasts=forecast[[a, b]].tolist(),
            delayed_tv=effect,
        )
        if identity not in cases or effect > cases[identity]["delayed_tv"]:
            cases[identity] = candidate
    records = sorted(cases.values(), key=lambda row: (-row["delayed_tv"], row["histories"]))
    groups = Counter(prefix for x in records for prefix in x["prefix_groups"])
    return dict(
        process=process.to_dict(), prompt=HEADER, length=8, min_common_suffix_probability=0.05,
        maximum_immediate_tv=0.1, minimum_sticky_posterior_gap=0.35, minimum_delayed_tv=5,
        raw_matched_pairs_before_suffix_qualification=len(pairs),
        unique_pairs_after_symbol_relabeling=len(records), group_counts=groups, cases=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", type=Path, help="Check competence on this frozen analytic fixture")
    args = parser.parse_args()
    result = native_probe(args.native) if args.native else build()
    with args.out.open("x") as sink:
        json.dump(result, sink, indent=2)


def native_probe(path):
    import torch
    from transformers import AutoTokenizer

    from inkling_cache_state import CPU_EXPERT_LAYERS
    from inkling_layout_gate import float32_arithmetic
    from inkling_two_pass import candidate_ids
    from phase0.analysis.inkling import budget, load_checkpoint

    fixture = json.loads(path.read_text())
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    words = {key: list(dict.fromkeys(w + (r["common_suffix"] if key == "delayed" else "")
                                      for r in fixture["cases"] for w in r["histories"]))
             for key in ("immediate", "delayed")}
    forecasts = {}
    for key, cohort in words.items():
        with torch.no_grad(), budget(model, 3):
            for start in range(0, len(cohort), 4):
                chunk = cohort[start:start + 4]
                padded = chunk + [chunk[-1]] * (4 - len(chunk))
                built = [candidate_ids(tok, fixture["prompt"] + " " + " ".join(w), ALPHABET) for w in padded]
                tokens = torch.stack([x for x, _ in built]).to(model.device)
                result = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                for i, word in enumerate(chunk):
                    logits = result[i, built[i][1]]
                    forecasts[word] = (logits.softmax(-1).numpy(), float(result[i].softmax(-1)[built[i][1]].sum()))
    results = []
    for row in fixture["cases"]:
        a, b = row["histories"]
        suffix = row["common_suffix"]
        before = forecasts[a][0] - forecasts[b][0]
        after = forecasts[a + suffix][0] - forecasts[b + suffix][0]
        reference = np.asarray(row["delayed_forecasts"])[0] - row["delayed_forecasts"][1]
        norm = np.linalg.norm(reference) * np.linalg.norm(after)
        cosine = float(reference @ after / norm) if norm else 0.0
        mass = min(forecasts[word][1] for word in (a, b, a + suffix, b + suffix))
        immediate = float(50 * np.abs(before).sum())
        delayed = float(50 * np.abs(after).sum())
        results.append(dict(histories=[a, b], common_suffix=suffix, immediate_tv=immediate,
                            delayed_tv=delayed, delayed_cosine=cosine, minimum_candidate_mass=mass,
                            delayed_signed_error_tv=float(50 * np.abs(after - reference).sum()),
                            zero_effect_error_tv=row["delayed_tv"],
                            eligible=immediate <= 1 and delayed >= 5 and cosine >= 0.7 and mass >= 0.35))
    marginal = dict(
        immediate_match=sum(r["immediate_tv"] <= 1 for r in results),
        delayed_signal=sum(r["delayed_tv"] >= 5 for r in results),
        delayed_direction=sum(r["delayed_cosine"] >= 0.7 for r in results),
        candidate_mass=sum(r["minimum_candidate_mass"] >= 0.35 for r in results),
    )
    return dict(checkpoint=settings["commit"], tested=len(results), eligible=sum(r["eligible"] for r in results),
                precision="FP32 arithmetic with the packed checkpoint's BF16-rounded expert weights", cases=results,
                marginal=marginal, median_native_signed_error_tv=float(np.median([r["delayed_signed_error_tv"] for r in results])),
                median_zero_error_tv=float(np.median([r["zero_effect_error_tv"] for r in results])))


if __name__ == "__main__":
    main()
