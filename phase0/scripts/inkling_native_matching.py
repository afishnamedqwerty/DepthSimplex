"""Freeze two-regime pairs from clean native prefixes, then open the suffixes."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_cue_mattr import fork_cache
from inkling_layout_gate import float32_arithmetic
from inkling_nonergodic_fixture import ALPHABET, HEADER, key
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process


SEED = 42861
WIDTH = 16


def identifier(word):
    return key(word[:4])[0][0]


def split_for(group):
    return "design" if int.from_bytes(hashlib.sha256(group.encode()).digest()[:2]) % 4 == 0 else "test"


def plans(limit, prior=None):
    process = Process("sticky_alternating", [(0.08, 0.76), (0.46, 0.76)], [0.5, 0.5], 11)
    symbols = np.asarray(list(product(range(3), repeat=8)))
    belief = run_filter(process, symbols)
    words = ["".join(ALPHABET[x] for x in s) for s in symbols]
    former = json.loads(Path("results/inkling_nonergodic_fixture.json").read_text())
    previously_tested = {w for row in former["cases"] for w in row["histories"]}
    if prior is not None:
        previously_tested.update(r["word"] for r in json.loads((prior / "plan.json").read_text())["cases"])
    rng = np.random.default_rng(SEED + int(prior is not None))
    groups = {w: identifier(w) for w in words}
    rows = []
    for label, split in product((0, 1), ("design", "test")):
        design = min(20, limit // 10) if prior is not None else limit // 10
        amount = design if split == "design" else limit - design
        qualifying = [i for i, w in enumerate(words) if belief["w"][i, -1, label] >= 0.675
                      and w not in previously_tested and split_for(groups[w]) == split]
        if len(qualifying) < amount:
            raise ValueError(f"Only {len(qualifying)} {split} prefixes for regime {label}")
        for i in rng.choice(qualifying, amount, replace=False):
            rows.append(dict(word=words[i], regime=label, family=groups[words[i]], split=split,
                             posterior=belief["w"][i, -1].tolist(), belief=belief["b"][i, -1].tolist()))
    return process, rows


@torch.no_grad()
def forecasts(model, tokenizer, words, top_tokens=False, extra_token_ids=()):
    header, ids = candidate_ids(tokenizer, HEADER, ALPHABET)
    head = model(input_ids=header[None].to(model.device), use_cache=True, logits_to_keep=1).cache
    result = {}
    for start in range(0, len(words), WIDTH):
        pack = words[start:start + WIDTH]
        padded = pack + [pack[-1]] * (WIDTH - len(pack))
        tokens = []
        for word in padded:
            encoded, symbols = candidate_ids(tokenizer, HEADER + " " + " ".join(word), ALPHABET)
            if symbols != ids or not torch.equal(encoded[:len(header)], header) or len(encoded) - len(header) != len(word):
                raise ValueError(f"Prefix tokenization changed for {word}")
            tokens.append(encoded[len(header):])
        indices = torch.zeros(WIDTH, device=model.device, dtype=torch.long)
        cache = fork_cache(head, indices, model.device)
        output = model(input_ids=torch.stack(tokens).to(model.device), cache=cache, use_cache=True, logits_to_keep=1)
        logits = output.logits[:len(pack), -1].float().cpu()
        full = logits.softmax(-1)
        masses = full[:, ids].sum(-1)
        conditional = logits[:, ids].softmax(-1)
        for word, p, mass in zip(pack, conditional, masses, strict=True):
            result[word] = dict(probabilities=p.tolist(), candidate_mass=float(mass))
        if extra_token_ids:
            extra = full[:, list(extra_token_ids)]
            for word, probabilities in zip(pack, extra, strict=True):
                result[word]["extra_token_probabilities"] = dict(zip(extra_token_ids, probabilities.tolist(), strict=True))
        if top_tokens:
            top = full.topk(32, dim=-1)
            for word, indices, probabilities in zip(pack, top.indices, top.values, strict=True):
                result[word].update(top_token_ids=indices.tolist(), top_token_probabilities=probabilities.tolist())
        if start % (5 * WIDTH) == 0:
            print(f"Scored {start + len(pack)}/{len(words)} prefixes", flush=True)
    return result


def freeze_pairs(rows, observed, full_buckets=False):
    picked = []
    for split in ("design", "test"):
        left, right = [
            [r for r in rows if r["split"] == split and r["regime"] == k and observed[r["word"]]["candidate_mass"] >= 0.35]
            for k in (0, 1)
        ]
        if not left or not right:
            continue
        distance = 50 * cdist([observed[r["word"]]["probabilities"] for r in left],
                              [observed[r["word"]]["probabilities"] for r in right], metric="cityblock")
        def bucket(group):
            p = np.asarray([observed[r["word"]]["probabilities"] for r in group])
            mass = np.asarray([observed[r["word"]]["candidate_mass"] for r in group])
            return np.column_stack((p * mass[:, None], 1 - mass))

        full_distance = 50 * cdist(bucket(left), bucket(right), metric="cityblock")
        match = (distance <= 1) & (full_distance <= 1) if full_buckets else distance <= 1
        cost = full_distance if full_buckets else distance
        allowed = [(float(cost[i, j]), i, j) for i, j in np.argwhere(match)]
        used_a, used_b = set(), set()
        for _, i, j in sorted(allowed):
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            a, b = left[i], right[j]
            code = hashlib.sha256(f"{SEED}:{a['word']}:{b['word']}:suffix".encode()).digest()
            choices = list(product(ALPHABET, repeat=2))
            suffix = "".join(choices[int.from_bytes(code[:4]) % len(choices)])
            picked.append(dict(split=split, sticky=a, alternating=b, native_immediate_tv=float(distance[i, j]),
                               immediate_four_bucket_tv=float(full_distance[i, j]), common_suffix=suffix))
    return picked


def score(process, pairs, observed):
    scored = []
    for row in pairs:
        a, b = (row[n] for n in ("sticky", "alternating"))
        suffix = row["common_suffix"]
        before = np.asarray([a["belief"], b["belief"]])
        updated = before
        for c in suffix:
            updated = updated @ process.T[ALPHABET.index(c)]
        suffix_p = updated.sum(-1)
        known = futures(process, updated / suffix_p[:, None], 1)
        actual = np.asarray([observed[x["word"] + suffix]["probabilities"] for x in (a, b)])
        reference, measured = known[0] - known[1], actual[0] - actual[1]
        norm = np.linalg.norm(reference) * np.linalg.norm(measured)
        cosine = float(reference @ measured / norm) if norm else 0.0
        delayed, analytic = 50 * np.abs(measured).sum(), 50 * np.abs(reference).sum()
        mass = min(observed[x["word"] + suffix]["candidate_mass"] for x in (a, b))
        scored.append(dict(
            split=row["split"], histories=[a["word"], b["word"]], families=[a["family"], b["family"]],
            common_suffix=suffix, native_immediate_tv=row["native_immediate_tv"], native_delayed_tv=float(delayed),
            immediate_four_bucket_tv=row.get("immediate_four_bucket_tv"),
            analytic_delayed_tv=float(analytic), analytic_delayed_cosine=cosine, delayed_minimum_mass=mass,
            suffix_support=suffix_p.tolist(),
            qualified=bool(delayed >= 10 and analytic >= 5 and cosine >= 0.7 and mass >= 0.35 and min(suffix_p) >= 0.05),
        ))
    summaries = {}
    for split in ("design", "test"):
        rows = [x for x in scored if x["split"] == split]
        qualified = [x for x in rows if x["qualified"]]
        summaries[split] = dict(pairs=len(rows), qualified=len(qualified),
                                qualified_families=len({f for r in qualified for f in r["families"]}),
                                over_10_tv=sum(x["native_delayed_tv"] >= 10 for x in rows))
    return dict(summaries=summaries, pairs=scored)


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def shortcut(pairs, observed):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MaxAbsScaler

    result = {}
    for mode in ("conditional", "four_buckets", "top_tokens"):
        records = {"design": [], "test": []}
        families = []
        for pair in pairs:
            if pair["split"] == "test":
                families.append(frozenset(pair[n]["family"] for n in ("sticky", "alternating")))
            for field in ("sticky", "alternating"):
                r = observed[pair[field]["word"]]
                probs = np.asarray(r["probabilities"])
                if mode != "conditional":
                    mass = r["candidate_mass"]
                    probs = np.r_[mass * probs, 1 - mass]
                item = {str(i): float(np.log(max(p, 1e-10))) for i, p in enumerate(probs)}
                if mode == "top_tokens":
                    item.update({f"token_{i}": p for i, p in zip(r["top_token_ids"], r["top_token_probabilities"], strict=True)})
                records[pair["split"]].append(item)
        a, b = records["design"], records["test"]
        if len(b) < 4:
            continue
        def fit(train, targets, test):
            clf = make_pipeline(DictVectorizer(), MaxAbsScaler(), LogisticRegression(C=1, random_state=0))
            clf.fit(train, targets)
            return clf.predict_proba(test)[:, 1]

        y = np.tile([0, 1], len(b) // 2)
        if len(a) >= 4:
            protocol = "held-out families"
            predictions = fit(a, np.tile([0, 1], len(a) // 2), b)
        else:
            protocol = "exploratory family-pair cross-fit, excluding both families from training"
            predictions = np.full(len(b), np.nan)
            for held in set(families):
                tr = [j for i, group in enumerate(families) if not held & group for j in (2 * i, 2 * i + 1)]
                te = [j for i, group in enumerate(families) if group == held for j in (2 * i, 2 * i + 1)]
                if len(tr) >= 4:
                    predictions[te] = fit([b[j] for j in tr], y[tr], [b[j] for j in te])
        finite = np.isfinite(predictions)
        if not finite.any():
            continue
        auc = float(roc_auc_score(y[finite], predictions[finite]))
        gaps = predictions[1::2] - predictions[::2]
        gaps = gaps[np.isfinite(gaps)]
        result[mode] = dict(auc=auc, protocol=protocol, design_pairs=len(a) // 2, test_pairs=len(gaps),
                            paired_accuracy=float(np.mean((gaps > 0) + 0.5 * (gaps == 0))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--prefixes-per-regime", type=int, default=500)
    p.add_argument("--disjoint-four-bucket-replicate-of", type=Path)
    args = p.parse_args()
    if args.prefixes_per_regime < 10:
        p.error("Use at least ten prefixes per regime")
    prior = args.disjoint_four_bucket_replicate_of
    process, rows = plans(args.prefixes_per_regime, prior)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    save(args.out / "plan.json", dict(checkpoint=manifest["commit"], seed=SEED + int(prior is not None),
                                     full_buckets=prior is not None, process=process.to_dict(),
                                     width=WIDTH, minimum_mass=0.35, maximum_immediate_tv=1,
                                     suffix_rule="Uniform hash-assigned common two-symbol suffix", cases=rows))
    tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    with budget(model, 3):
        prefix = forecasts(model, tok, [r["word"] for r in rows], top_tokens=prior is not None)
        save(args.out / "prefix_forecasts.json", prefix)
        pairs = freeze_pairs(rows, prefix, full_buckets=prior is not None)
        save(args.out / "frozen_pairs.json", pairs)
        if prior is not None:
            save(args.out / "prefix_shortcut_audit.json", shortcut(pairs, prefix))
        suffixes = list(dict.fromkeys(r[n]["word"] + r["common_suffix"] for r in pairs for n in ("sticky", "alternating")))
        delayed = forecasts(model, tok, suffixes)
        save(args.out / "delayed_forecasts.json", delayed)
    save(args.out / "evaluation.json", score(process, pairs, delayed))


if __name__ == "__main__":
    main()
