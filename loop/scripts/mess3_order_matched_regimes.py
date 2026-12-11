"""Construct a ternary mixture with identical unigram and bigram statistics and a delayed regime query."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

ALPHABET = "ABC"
LENGTH = 9
NOISE = 0.12
MIN_POSTERIOR = 0.8


def generated_probabilities(mode):
    """A block draws U and V uniformly, then emits W with noisy U + V + W = mode modulo 3."""
    probs = np.full((3, 3, 3), NOISE / 18)
    for i, j in product(range(3), repeat=2):
        probs[i, j, (mode - i - j) % 3] = (1 - NOISE) / 9
    return probs


def signature(word):
    counts = Counter(zip(word, word[1:]))
    return (word[0], word[-1], *(counts[a, b] for a, b in product(range(3), repeat=2)))


def report():
    generators = np.stack([generated_probabilities(i) for i in (0, 1)])
    for axis in range(3):
        np.testing.assert_allclose(generators.sum(axis=axis + 1), 1 / 9, atol=1e-14)
    groups = defaultdict(lambda: ([], []))
    all_counts = Counter()
    for word in product(range(3), repeat=LENGTH):
        likelihood = np.prod([generators[:, *word[i:i + 3]] for i in range(0, LENGTH, 3)], axis=0)
        b = likelihood / likelihood.sum()
        mode = int(b.argmax())
        if b[mode] >= MIN_POSTERIOR:
            groups[signature(word)][mode].append((word, b))
            all_counts[mode] += 1
    matched = []
    for key, (a, b) in sorted(groups.items()):
        if not a or not b:
            continue
        (factual, belief_f), (donor, belief_d) = a[0], b[0]
        assert Counter(factual) == Counter(donor)
        assert signature(factual) == signature(donor)
        suffix = (0, 1)
        future = generators[:, *suffix] * 9
        after_f, after_d = belief_f @ future, belief_d @ future
        matched.append(dict(histories=["".join(ALPHABET[i] for i in prefix) for prefix in (factual, donor)],
                            common_suffix="AB", transition_signature=key, regime_posteriors=[belief_f.tolist(),
                                                                                           belief_d.tolist()],
                            immediate=[[1 / 3] * 3] * 2, delayed=[after_f.tolist(), after_d.tolist()],
                            delayed_tv=float(50 * np.abs(after_f - after_d).sum())))
    return dict(checked_prefixes=3**LENGTH, confident_prefixes=all_counts, matched_unique_signatures=len(matched),
                stationary_adjacent_pair_probability=1 / 9, adjacent_pairs_marginal_identical=True,
                maximum_immediate_tv=0, min_delayed_tv=min(r["delayed_tv"] for r in matched),
                cases=matched, model_evaluated=False,
                observation="The check cut is a block boundary. The next two symbols carry no regime evidence.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    result = report()
    with args.out.open("x") as sink:
        json.dump(result, sink, indent=2)
    print({k: v for k, v in result.items() if k != "cases"})


if __name__ == "__main__":
    main()
