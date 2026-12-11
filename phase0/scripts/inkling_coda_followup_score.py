"""Summarize the archived coda, shortcut and operator-chain gates from completed arms."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inkling_native_matching import save
from inkling_tail_audit import FIELDS, INPUT


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize_ranking(rows, rank_by, key):
    ranking = {}
    for mode in rank_by[tuple(rows[0]["histories"])][key]:
        top = [r for row in rows for r in row["reads"]
               if r["site"] in rank_by[tuple(row["histories"])][key][mode]]
        ranking[mode] = dict(candidates=len(top), hits=sum(r["qualifies"] for r in top),
                             mean_top5_delayed_tv=float(np.mean([r["delayed_tv"] for r in top])))
    return ranking


def summarize_sites(rows):
    replay_checks = [r for row in rows for r in row["reads"] if r["independent_native"]]
    checks = [r for row in rows for r in row["reads"] if r["checked"]]
    return dict(pairs=len(rows), sites=sum(len(r["reads"]) for r in rows),
                delayed_qualifiers=sum(r["qualifying_reads"] for r in rows),
                pairs_with_delayed_qualifiers=sum(r["qualifying_reads"] > 0 for r in rows),
                maximum_delay_tv=max(r["maximum_tv"] for r in rows),
                median_pair_maximum_delay_tv=float(np.median([r["maximum_tv"] for r in rows])),
                independently_replayed_lane_count=len(replay_checks), checked_candidates=len(checks),
                largest_restoration_error_tv=max(r["errors_tv"]["restore"] for r in checks),
                largest_shadow_error_tv=(max(r["errors_tv"]["shadow"] for r in replay_checks)
                                         if replay_checks else None),
                nomination_top5=summarize_ranking(rows, {tuple(r["histories"]): r for r in rows}, "rankings"))


def summarize_factorial(rows):
    counts = Counter(str(mask) for r in rows for mask, v in enumerate(r["conditions"]) if v["qualifies"])
    interaction_totals = {str(mask): [r["interactions"][str(mask)]["delayed_tv"] for r in rows]
                          for mask in (3, 5, 6, 7)}
    return dict(pairs=len(rows), bit_order=rows[0]["bit_order"],
                qualifying_cases_by_mask=[counts.get(str(i), 0) for i in range(8)],
                only_full=sum(all(not r["conditions"][mask]["qualifies"] for mask in range(1, 7)) for r in rows),
                prelude_rescues_full_with_core_and_coda=sum(
                    not r["conditions"][6]["qualifies"] and r["conditions"][7]["qualifies"] for r in rows),
                prelude_alone=sum(r["conditions"][1]["qualifies"] for r in rows),
                core_coda_combo_only_within_those_components=sum(
                    r["conditions"][6]["qualifies"] and not any(r["conditions"][x]["qualifies"] for x in (2, 4))
                    for r in rows),
                interactions={mask: dict(median_tv=float(np.median(v)), max_tv=max(v))
                              for mask, v in interaction_totals.items()},
                largest_reference_error_tv=max(r["full_reference_error_tv"] for r in rows))


def summarize_grouped(rows):
    return {mode: dict(pairs=len(rows), qualifying=sum(r["conditions"][mode]["qualifies"] for r in rows),
                       median_tv=float(np.median([r["conditions"][mode]["delayed_tv"] for r in rows])),
                       maximum_tv=max(r["conditions"][mode]["delayed_tv"] for r in rows))
            for mode in rows[0]["conditions"]}


def summarize_final_layer(groups, precision_checks, single_reads):
    atomic = {tuple(r["histories"]): r["reads"] for r in single_reads}
    errors = []
    for r in groups:
        candidates = [x["signed"][-1] for x in atomic[tuple(r["histories"])]
                      if x["site"][:2] == [1, r["layer"] - 1]]
        if len(candidates) != len(r["positions"]):
            raise ValueError(f"Unexpected number of atomic edits for {r['histories']}")
        difference = np.array(r["signed"][-1]) - np.sum(candidates, axis=0)
        errors.append(float(np.abs(difference).sum() * 50))
    return dict(fp32_tested=len(groups), fp32_qualifying=len(precision_checks),
                bf16_surviving=sum(r["survives"] for r in precision_checks),
                worst_shadow_error_tv=max(r["shadow_error_tv"] for r in groups + precision_checks),
                worst_restore_error_tv=max(r["restore_error_tv"] for r in groups + precision_checks),
                median_error_of_summing_single_edits_tv=float(np.median(errors)),
                maximum_error_of_summing_single_edits_tv=max(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("physical", type=Path)
    p.add_argument("operator", type=Path)
    a = p.parse_args()
    d = a.physical
    coda = load(d / "coda_localized.jsonl")
    pass3 = load(d / "pass3_localized.jsonl")
    factorial = load(d / "factorial.jsonl")
    bf16 = load(d / "localized_bf16.jsonl")
    grouped = load(d / "coda_grouped.jsonl")
    prelude = load(d / "prelude_components.jsonl")
    final_layer = load(d / "coda_final_layer_fp32.jsonl")
    final_layer_bf16 = load(d / "coda_final_layer_bf16.jsonl")
    shortcut = json.loads((d / "shortcut_tail_exact_alias.json").read_text())
    symmetric = json.loads((a.operator / "symmetric_4shot" / "evaluation.json").read_text())
    chain = {str(n): json.loads((a.operator / f"chain_{n}shot.json").read_text()) for n in (0, 4)}
    assert (len(coda), len(pass3), len(factorial), len(grouped), len(prelude)) == (12, 7, 18, 12, 18)
    expected_bf16 = sum(r["qualifying_reads"] for r in coda + pass3)
    if len(bf16) != expected_bf16:
        raise RuntimeError(f"Missing BF16 references: {len(bf16)}/{expected_bf16}")
    if len(final_layer) != len(coda) or len(final_layer_bf16) != sum(r["qualifies"] for r in final_layer):
        raise RuntimeError("The final-layer grouped precision controls are incomplete")
    portable_histories = {tuple(r["histories"]) for r in bf16 if r["survives"]}
    frozen_pairs = json.loads((INPUT / "frozen_pairs.json").read_text())
    shortcut_histories = {tuple(p[k]["word"] for k in FIELDS) for p in frozen_pairs}
    gate = dict(portable_reads=sum(r["survives"] for r in bf16), portable_pair_groups=len(portable_histories),
                portable_pairs_on_shortcut_cohort=len(portable_histories & shortcut_histories),
                enough_same_cohort_events=len(portable_histories & shortcut_histories) >= 25,
                exact_single_token_alias_point_gate=shortcut["task_alias_auc_clear"],
                perfect_surface_separation=shortcut["methods"]["run_summary"]["auc"] == 1,
                chain_competence=chain["4"]["passes_competence"])
    gate["advance_to_tournament"] = (gate["enough_same_cohort_events"] and gate["exact_single_token_alias_point_gate"]
                                     and gate["chain_competence"])
    prelude_needed = [r["conditions"] for r in prelude if not r["conditions"]["core_coda_none"]["qualifies"]]
    last_layer = "layer_24_all_observations_both_cuts"
    result = dict(coda=summarize_sites(coda), pass3=summarize_sites(pass3),
                  factorial=summarize_factorial(factorial), grouped_coda=summarize_grouped(grouped),
                  prelude_components=summarize_grouped(prelude),
                  conditional_prelude_rescues=dict(cases=len(prelude_needed),
                                                   kv=sum(r["core_coda_kv"]["qualifies"] for r in prelude_needed),
                                                   other=sum(r["core_coda_other"]["qualifies"] for r in prelude_needed)),
                  last_coda_layer_qualifiers_without_expert_changes=sum(
                      r["conditions"][last_layer]["qualifies"] and not r["router_changes"][last_layer]["changed_sites"]
                      for r in grouped),
                  final_coda_layer_group=summarize_final_layer(final_layer, final_layer_bf16, coda),
                  coda_factual_only_top5=summarize_ranking(coda, {tuple(r["histories"]): r for r in grouped},
                                                         "factual_only_rankings"),
                  vocabulary=shortcut["methods"], chain={k: a["summary"] for k, a in chain.items()},
                  symmetric={k: symmetric[k] for k in ("cohorts", "full_vocabulary_shortcut",
                                                        "admitted_vocabulary_shortcut")},
                  gate=gate)
    save(d / "followup_evaluation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
