"""Check the draft R1 design and synthetic examples without model access."""

import hashlib
import itertools
import json
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def digest(rows):
    return sha("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def schedule(design):
    def words(n):
        return ["".join(x) for x in itertools.product(design["alphabet"], repeat=n)]

    def rank(values, key, **kwargs):
        template = design["rank_inputs"][key]

        def order(candidate):
            value = template.format(seed=design["seed"], candidate=candidate, **kwargs)
            return sha(value), candidate

        return sorted(values, key=order)

    horizon = design["delayed_horizon"]
    prefixes = rank(words(design["prefix_length"]), "prefix")
    splits = [s for s, count in design["splits_in_order"] for _ in range(count)]
    histories, alternates = [], []
    for split, prefix in zip(splits, prefixes, strict=True):
        suffixes = rank(words(design["suffix_length"]), "suffix", prefix=prefix)
        for suffix in suffixes[: design["suffixes_per_prefix"]]:
            history = prefix + suffix
            require(len(history) == horizon, "incorrect horizon")
            histories.append([split, history])
            for n in design["cuts"]:
                if n == horizon:
                    continue
                futures = [u for u in words(horizon - n) if u != history[n:]]
                for j in range(1, n):
                    ranked = rank(futures, "alternate", history=history, n=n, j=j)
                    alternates.append([split, history, n, j, ranked[0]])
    require(len(histories) == len({h for _, h in histories}), "history repeated")
    return histories, alternates


def counts(design, recipes, histories, alternates):
    cuts = design["cuts"]
    horizon = design["delayed_horizon"]
    delayed = [n for n in cuts if n < horizon]
    size = len(histories)
    slots = design["local_nominations_per_cut"] * size
    opportunities = size * sum(n - 1 for n in cuts)
    return {
        "histories": size,
        "opportunities": opportunities,
        "delayed_sources": size * sum(n - 1 for n in delayed),
        "realized_edit_lanes": recipes * opportunities,
        "alternate_edit_lanes": recipes * len(alternates),
        "conditional_forecasts": recipes
        * size
        * sum((n - 1) * len(design["alphabet"]) ** (horizon - n) for n in delayed),
        "delayed_nomination_slots": slots * len(delayed),
        "local_only_slots": slots * (len(cuts) - len(delayed)),
    }


def score(row, rules):
    """A narrow executable example. Assumes matched address scope and complete references."""

    def tv(delta):
        require(
            len(delta) == 3 and abs(sum(delta)) < 1e-10, "invalid probability delta"
        )
        return rules["tv_points_per_l1"] * sum(map(abs, delta))

    def error(a, b):
        return tv([x - y for x, y in zip(a, b, strict=True)])

    def qualifies(stage, channels):
        if min(map(tv, channels)) < rules["minimum_effect_tv_points"]:
            return False
        _, a, b = channels
        cosine = sum(x * y for x, y in zip(a, b, strict=True)) / (
            math.hypot(*a) * math.hypot(*b)
        )
        return (
            min(row[stage + "_mass"]) >= rules["minimum_native_mass_each_arm"]
            and cosine >= rules["minimum_posterior_cosine"]
            and error(a, b) <= rules["maximum_posterior_disagreement_tv_points"]
        )

    if (
        not row["pre_edit_parity"]
        or row["max_sham_tv"] > rules["max_noop_full_vocab_tv_points"]
    ):
        return "numerically_invalid"
    order = sorted(("value", "exclude"), key=lambda k: -tv(row["local_" + k]))
    best, other = (tv(row["local_" + k]) for k in order)
    targets = {}
    for stage in ("local", "delayed"):
        native = row[stage + "_" + order[0]]
        targets[stage] = [native] + [
            row.get(f"{stage}_posterior_{i}", native) for i in (1, 2)
        ]
    if not qualifies("local", targets["local"]):
        return "no_dominant_local"
    if (
        best - other < rules["minimum_native_winner_gap_tv_points"]
        or best < other * rules["minimum_native_winner_ratio"]
    ):
        return "unresolved"
    if not qualifies("delayed", targets["delayed"]):
        return "no_delayed_response"
    if row["predicted_j"] != row["j"]:
        return "miss"
    if not row["timely"]:
        return "late"
    if row["predicted_symbol"] != row["symbol"]:
        return "wrong_symbol"
    if row["predicted_recipe"] != order[0]:
        return "wrong_recipe"
    if not row["address_match"]:
        return "wrong_address"
    for field in ("write", "message"):
        change, err, noise = row[field]
        if change <= rules[
            "tensor_signal_strictly_above_max_error_or_noise_times"
        ] * max(err, noise):
            return field + "_failed"
    for stage, channels in targets.items():
        for mode in ("forecast", "installed", "restored"):
            field = stage + "_" + mode
            if row[field] is None:
                return "unverified"
            for target in channels:
                tol = tv(target) * rules["relative_tolerance_each_channel_each_horizon"]
                residual = (
                    tv(row[field]) if mode == "restored" else error(row[field], target)
                )
                if residual > tol + 1e-12:
                    return field + "_failed"
    return "verified"


def main():
    study = yaml.safe_load((HERE / "d3_pilot.yaml").read_text())
    design = study["design"]
    expected = study["expected"]
    require(study["status"] == "draft", "only draft R1 is supported")
    require(
        design["alternate_queries_per_delayed_source"] == 1, "expected one alternate"
    )
    histories, alternates = schedule(design)
    for label, rows in (("histories", histories), ("alternate_schedule", alternates)):
        actual = digest(rows)
        print(label, actual)
        require(actual == expected[label + "_sha256"], "unexpected schedule digest")
    for split in ("all", "internal_evaluation"):
        subset = [r for r in histories if split in ("all", r[0])]
        extra = [r for r in alternates if split in ("all", r[0])]
        actual = counts(design, len(study["target"]["recipes"]), subset, extra)
        require(actual == expected[split], f"unexpected counts for {split}: {actual}")
        print(split, actual)
    examples = json.loads((HERE / "scoring_examples.json").read_text())
    ids = set()
    for case in examples["cases"]:
        require(case["id"] not in ids, "duplicate example")
        ids.add(case["id"])
        actual = score(examples["base"] | case["set"], study["scoring"])
        require(actual == case["expect"], f"{case['id']} returned {actual}")
    print(f"{len(ids)} synthetic scoring cases passed. Draft only. No target executed.")


if __name__ == "__main__":
    main()
