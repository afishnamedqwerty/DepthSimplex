"""Audit regime separation in saved clean logits, exact alias buckets, and prefix statistics."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby, product
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
from transformers import AutoTokenizer

from inkling_native_matching import HEADER, save
from inkling_two_pass import candidate_ids
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process

INPUT = Path("results/inkling_nonergodic_four_bucket_matching")
FIELDS = ("sticky", "alternating")


def surface(word, ngrams):
    features = {"longest_run": max(len(list(g)) for _, g in groupby(word)),
                "repetitions": sum(a == b for a, b in zip(word, word[1:])),
                f"first_{word[0]}": 1, f"last_{word[-1]}": 1}
    for n in range(1, ngrams + 1):
        features.update({f"n{n}_{s}": x for s, x in Counter(
            word[i:i + n] for i in range(len(word) - n + 1)).items()})
    return features


def alias(raw):
    cleaned = raw.strip().upper()
    return cleaned if cleaned in "ABC" and len(cleaned) == 1 else None


def log_buckets(values):
    return {f"bucket_{i}": float(np.log(max(p, 1e-10))) for i, p in enumerate(values)}


def source_pool_repeat_counts():
    cases = json.loads((INPUT / "plan.json").read_text())["cases"]
    return {split: {r: dict(sorted(Counter(surface(case["word"], 0)["repetitions"] for case in cases
                                            if case["split"] == split and case["regime"] == r).items()))
                    for r in (0, 1)} for split in ("design", "test")}


def all_prefix_posterior_ranges():
    process = Process("sticky_alternating", [(0.08, 0.76), (0.46, 0.76)], [0.5, 0.5], 11)
    words = np.array(list(product(range(3), repeat=8)))
    posterior = run_filter(process, words)["w"][:, -1, 0]
    repeats = (words[:, 1:] == words[:, :-1]).sum(1)
    ranges = {}
    for k in range(8):
        p = posterior[repeats == k]
        ranges[k] = dict(prefixes=len(p), lower=float(p.min()), upper=float(p.max()),
                         sticky_confident=int((p >= 0.675).sum()), alternating_confident=int((p <= 0.325).sum()))
    return ranges


def audit(pairs, observed, tokenizer):
    families = [frozenset(pair[k]["family"] for k in FIELDS) for pair in pairs]
    examples = [pair[k]["word"] for pair in pairs for k in FIELDS]
    vectors = defaultdict(list)
    masses = defaultdict(list)
    _, answer = candidate_ids(tokenizer, HEADER, "ABC")
    exact_ids = set(answer)
    token_ids = sorted({i for word in examples for i in observed[word]["top_token_ids"]})

    decoded = {i: tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in token_ids}
    exact_aliases = observed[examples[0]].get("extra_token_probabilities")
    alias_vocabulary = exact_aliases if exact_aliases is not None else token_ids
    alias_ids = {i: a for i in alias_vocabulary if i not in exact_ids and
                 (a := alias(tokenizer.decode([i], clean_up_tokenization_spaces=False))) is not None}
    spacing_ids = {i for i in token_ids if i not in exact_ids and not decoded[i].strip()}
    punctuation_ids = {i for i in token_ids if i not in exact_ids and decoded[i].strip()
                       and re.fullmatch(r"[^\w\s]+", decoded[i].strip())}
    ABC_pattern = re.compile(r"[ABC]+(?:\s+[ABC]+)*")
    sequence_ids = {i for i in token_ids if i not in exact_ids and i not in alias_ids
                    and ABC_pattern.fullmatch(decoded[i].strip().upper())}
    formatting_ids = spacing_ids | punctuation_ids

    for word in examples:
        row = observed[word]
        sparse = dict(zip(row["top_token_ids"], row["top_token_probabilities"], strict=True))
        mass = row["candidate_mass"]
        tail = {f"token_{i}": p for i, p in sparse.items() if i not in exact_ids}
        buckets = np.r_[mass * np.array(row["probabilities"]), 1 - mass]
        aggregates = defaultdict(float)
        for i, c in alias_ids.items():
            aggregates[c] += row.get("extra_token_probabilities", sparse).get(i, 0)
        aliases = [aggregates[c] for c in "ABC"]
        formatting = sum(sparse.get(i, 0) for i in formatting_ids)
        sequence_like = sum(sparse.get(i, 0) for i in sequence_ids)
        adjusted = np.r_[buckets[:3], aliases, max(0, 1 - mass - sum(aliases))]
        grouped = np.r_[adjusted[:-1], formatting, sequence_like,
                        max(0, adjusted[-1] - formatting - sequence_like)]
        base = log_buckets(buckets)
        text = surface(word, 3)
        structure = {k: v for k, v in text.items() if not k.startswith(("n1_", "n2_", "n3_"))}
        vectors["four_buckets"].append(base)
        vectors["four_plus_top32"].append(dict(base, **{f"token_{i}": p for i, p in sparse.items()}))
        vectors["tail_only"].append(tail)
        vectors["formatting_tokens_only"].append({f"token_{i}": p for i, p in sparse.items() if i in formatting_ids})
        vectors["nonformatting_tail_only"].append({f"token_{i}": p for i, p in sparse.items()
                                                   if i not in (exact_ids | formatting_ids | sequence_ids | alias_ids.keys())})
        vectors["answer_alias_and_other"].append(log_buckets(adjusted))
        vectors["alias_format_sequence_and_other"].append(log_buckets(grouped))
        vectors["run_summary"].append(structure)
        vectors["prefix_ngrams_and_runs"].append(text)
        vectors["prefix_and_four_buckets"].append(dict(base, **text))
        vectors["prefix_four_buckets_and_tail"].append(dict(base, **text, **tail))
        masses["top32_total"].append(sum(sparse.values()))
        masses["top32_nonanswer"].append(sum(tail.values()))
        masses["observed_alias"].append(sum(aliases))
        masses["observed_formatting"].append(formatting)
        masses["observed_sequence_like"].append(sequence_like)

    y = np.tile([0, 1], len(pairs))
    methods = {}
    folds = {held: (np.flatnonzero(np.repeat([not bool(held & f) for f in families], 2)),
                    np.flatnonzero(np.repeat([held == f for f in families], 2)))
             for held in set(families)}
    for name, items in vectors.items():
        predictions = np.full(len(y), np.nan)
        coefficients = defaultdict(list)
        for held in sorted(folds, key=lambda s: tuple(sorted(s))):
            train, test = folds[held]
            model = make_pipeline(DictVectorizer(), MaxAbsScaler(), LogisticRegression(C=1, random_state=0))
            model.fit([items[i] for i in train], y[train])
            predictions[test] = model.predict_proba([items[i] for i in test])[:, 1]
            if name == "four_plus_top32":
                names = model[0].get_feature_names_out()
                for feature, coefficient in zip(names, model[-1].coef_[0], strict=True):
                    if feature.startswith("token_"):
                        coefficients[int(feature.split("_")[-1])].append((float(coefficient), len(test)))
        auc = float(roc_auc_score(y, predictions))
        difference = predictions[1::2] - predictions[::2]
        methods[name] = dict(auc=auc, orientation_free_auc=max(auc, 1 - auc),
                             paired_accuracy=float(np.mean((difference > 0) + 0.5 * (difference == 0))))
        if name == "four_plus_top32":
            top_coefficients = dict(coefficients)

    token_rows = []
    for i in token_ids:
        vals = np.array([item.get(f"token_{i}", 0) for item in vectors["four_plus_top32"]])
        a = float(roc_auc_score(y, vals))
        weights = top_coefficients.get(i, [])
        med = [float(np.mean(vals[y == j])) for j in (0, 1)]
        token_rows.append(dict(token_id=i, text=decoded[i], canonical=i in exact_ids, alias=alias_ids.get(i),
                               whitespace=i in spacing_ids, punctuation=i in punctuation_ids,
                               observed=int(np.count_nonzero(vals)), auc=a, orientation_free_auc=max(a, 1 - a),
                               mean_probability_by_regime=med,
                               mean_scaled_model_weight=sum(k * n for k, n in weights) / len(y)))
    token_rows.sort(key=lambda r: -abs(r["mean_scaled_model_weight"]))
    return dict(pairs=len(pairs), family_combinations=len(folds), methods=methods,
                protocol="Exploratory family-pair cross-fit; each training set excludes both test families.",
                bucket_measurement=("Exact single-token aliases; formatting and sequence masses are top-32 lower bounds."
                                    if exact_aliases is not None else "Top-32 lower bounds."),
                alias_ids={i: tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in alias_ids},
                source_pool_repeat_counts=source_pool_repeat_counts(),
                analytic_repeat_bins=all_prefix_posterior_ranges(),
                task_alias_auc_clear=methods["answer_alias_and_other"]["orientation_free_auc"] <= 0.55,
                masses={k: dict(mean=float(np.mean(v)), median=float(np.median(v)), maximum=float(max(v)))
                        for k, v in masses.items()}, canonical_ids=answer, tokens=token_rows,
                top32_union_tokens=len(token_rows))


def exact_alias_audit(model, tok, out):
    from inkling_native_matching import forecasts

    pairs = json.loads((INPUT / "frozen_pairs.json").read_text())
    _, answer = candidate_ids(tok, HEADER, "ABC")
    alias_ids = [i for i in sorted(set(tok.get_vocab().values()) - set(answer))
                 if alias(tok.decode([i], clean_up_tokenization_spaces=False))]
    words = sorted({p[k]["word"] for p in pairs for k in FIELDS})
    observed = forecasts(model, tok, words, top_tokens=True, extra_token_ids=alias_ids)
    save(out / "exact_alias_forecasts.json", observed)
    result = audit(pairs, observed, tok)
    save(out / "shortcut_tail_exact_alias.json", result)
    print("Exact alias AUC", result["methods"]["answer_alias_and_other"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    pairs, forecasts = [json.loads((INPUT / f"{name}.json").read_text())
                        for name in ("frozen_pairs", "prefix_forecasts")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit(pairs, forecasts, tok)
    save(args.output, result)
    print(result["methods"], result["masses"])


if __name__ == "__main__":
    main()
