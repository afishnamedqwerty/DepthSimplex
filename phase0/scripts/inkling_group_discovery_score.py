"""Score frozen group discovery, probability-sampled omissions, and nested-mask calibration."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from inkling_coda_localization import read_lines
from inkling_native_matching import save


def population_upper_bound(hits, probability, size):
    """Invert a lower-tail Chernoff bound for negatively associated uniform sample inclusions."""
    for total in range(max(hits, 1), size + 1):
        fraction = hits / total
        if fraction >= probability:
            continue
        binary_kl = (1 - fraction) * math.log((1 - fraction) / (1 - probability))
        if hits:
            binary_kl += fraction * math.log(fraction / probability)
        if -total * binary_kl <= math.log(0.05):
            return total - 1
    return size


def audit(root):
    plan = json.loads((root / "plan.json").read_text())
    commit = read_lines(root / "commitments.jsonl")
    real = read_lines(root / "group_effects.jsonl")
    survivors = read_lines(root / "standalone_bf16.jsonl")
    if len(plan["test"]) != len(commit) or len(commit) != len(real):
        raise ValueError("Prospective scope run is incomplete")
    portable = defaultdict(set)
    for r in survivors:
        if r["survived"]:
            portable[tuple(r["histories"])].add(r["candidate"])
    modes = tuple(commit[0]["top"])
    clusters = defaultdict(list)
    totals = {mode: defaultdict(list) for mode in modes}
    mask_errors = defaultdict(list)
    estimated_population = sampled_hits = total_candidates = sampled_candidates = 0
    pair_counts = scored_local_hits = nominated_portable = 0
    random_inclusion = []
    for p, outcome in zip(commit, real, strict=True):
        if p["histories"] != outcome["histories"]:
            raise ValueError("Commit and physical effect order disagrees")
        row = outcome["candidates"]
        found = portable[tuple(p["histories"])]
        eligible = {k for k in p["top"] if k != "random"}
        nominated = set().union(*(set(p["top"][k]) for k in eligible))
        nominated_portable += len(nominated & found)
        scored_local_hits += sum(k in found and row[k]["read_sites"] == 1 for k in nominated)
        pair_counts += int(any(k in found and row[k]["read_sites"] == 1 for k in nominated))
        deterministic = set().union(*map(set, p["top"].values()))
        estimated_population += len(deterministic & found) + len(set(p["sampled"]) & found) / p["inclusion_probability"]
        sampled_hits += len(set(p["sampled"]) & found)
        sampled_candidates += len(p["sampled"])
        random_inclusion.append(len(p["top"]["random"]) / (len(p["features"]) - 1))
        total_candidates += len(row)
        for mode in modes:
            ks = p["top"][mode]
            totals[mode]["portable"].append(len(set(ks) & found))
            totals[mode]["single_layer"].append(sum(k in found and row[k]["read_sites"] == 1 for k in ks))
            totals[mode]["reader_instances"].append(sum(row[k]["read_sites"] for k in ks))
            totals[mode]["mean_tv"].append(float(np.mean([row[k]["delayed_tv"] for k in ks])))
        clusters[p["families"][0]].append(len(totals[modes[0]]["portable"]) - 1)
        for method, error in outcome["calibrated_errors"].items():
            mask_errors[method].append(error)
    rng = np.random.default_rng(1378)
    indices = list(clusters.values())
    methods = {}
    for mode, values in totals.items():
        diffs = np.array(values["portable"]) - np.array(totals["attention"]["portable"])
        boots = [diffs[[i for j in group for i in indices[j]]].mean()
                 for group in rng.integers(len(indices), size=(5000, len(indices)))]
        methods[mode] = dict(portable_candidates=sum(values["portable"]), portable_single_layer=sum(values["single_layer"]),
                             mean_tv_per_candidate=float(np.mean(values["mean_tv"])),
                             requested_reader_instances=sum(values["reader_instances"]),
                             portable_gain_per_pair_vs_attention=float(diffs.mean()),
                             gain_bootstrap_95=np.quantile(boots, [0.025, 0.975]).tolist())
    calibration = json.loads((root / "design_masks.json").read_text())["frozen_budget"]
    mask_report = {mode: dict(groups_open=calibration[mode], retained_fraction=calibration[mode] / 48,
                              passed_omission=sum(x <= plan["tolerance"] for x in errors),
                              mean_omission_tv=float(np.mean(errors)), max_omission_tv=max(errors))
                   for mode, errors in mask_errors.items()}
    # The conditional sampler reused PRNG seeds. Use the unconditional uniform nominations for the bound.
    uniform_hits = sum(totals["random"]["portable"])
    upper = population_upper_bound(uniform_hits, min(random_inclusion), sum(len(p["features"]) - 1 for p in commit))
    detected = sum(len(v) for v in portable.values())
    recall_lower = min(1.0, nominated_portable / upper) if upper is not None and upper > 0 else None
    return dict(pairs=len(real), test_factual_family_clusters=len(clusters), read_groups_tested=total_candidates,
                independent_pair_coverage=pair_counts, single_layer_portable_nominations=scored_local_hits,
                estimated_portable_population=estimated_population, randomly_sampled_portable_hits=sampled_hits,
                randomly_sampled_groups=sampled_candidates, uniform_groups_tested=sum(len(p["top"]["random"])
                                                                                     for p in commit),
                estimated_portable_population_upper_95=upper,
                nominated_recall_lower_95=recall_lower, observed_bf16_portable_groups=detected,
                approximate_nominated_recall=nominated_portable / estimated_population if estimated_population else None,
                selectors=methods, group_masks=mask_report,
                events_counted_on_shortcut_cleared_cohort=(pair_counts if plan["cohort"] ==
                                                         "Held-out token-balanced operators" else 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    result = audit(args.root)
    target = args.root / "evaluation.json"
    if target.exists():
        pending = target.with_suffix(".json.pending")
        save(pending, result)
        pending.replace(target)
    else:
        save(target, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
