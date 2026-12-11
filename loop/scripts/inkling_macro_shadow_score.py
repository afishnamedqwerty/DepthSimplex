"""Score clean span policies and native cache-scope controls separately."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tv(delta):
    return 50 * np.abs(delta).sum(-1)


def score(root):
    cohort = json.loads((root / "cohort.json").read_text())
    comm = read(root / "commits.jsonl")
    actual = read(root / "physical.jsonl")
    if len(comm) != len(cohort["cases"]) or [r["histories"] for r in comm] != [r["histories"] for r in actual]:
        raise ValueError("Audit and commitment cohorts differ or are incomplete")
    tvs = np.asarray([tv(np.array(r["target"])[:, -1]) for r in actual])
    masks = np.zeros_like(tvs, dtype=bool)
    for i, row in enumerate(actual):
        masks[i, row["qualified"]] = True
    tag_methods = list(comm[0]["selected"])
    pol = {}
    for method in (*tag_methods, "clean_query1_logits_tie"):
        picks = np.array([r["selected"].get(method, [0, 1]) for r in comm])
        effects = tvs[np.arange(len(comm))[:, None], picks]
        hits = masks[np.arange(len(comm))[:, None], picks]
        pol[method] = dict(macro_hits=int(hits.sum()), mean_best_delayed_tv=float(effects.max(1).mean()),
                           maximum_delayed_tv=float(effects.max()))
    output = dict(
        histories=len(actual), audited_interventions=int(tvs.size),
        max_shadow_error_tv=max(r["error_tv"] for r in actual),
        max_full_vocab_error_tv=max(r["full_vocabulary_error_tv"] for r in actual),
        max_message_error=max(r["message_error"] for r in actual), max_no_op_tv=max(r["identity_tv"] for r in actual),
        spans=maxed(tvs[:, :7], masks[:, :7]), whole_values=maxed(tvs[:, 7], masks[:, 7]),
        whole_pass1_block3=maxed(tvs[:, 8], masks[:, 8]), equal_budget_top_two=pol,
        families=len({f for r in cohort["cases"] for f in r["families"]}),
    )
    scopes = root / "cache_scopes.jsonl"
    if scopes.exists():
        observed = read(scopes)
        if [r["histories"] for r in observed] != [r["histories"] for r in actual]:
            raise ValueError("Cache scope cohort is incomplete")
        output["scope_reference"] = dict(
            max_no_op_tv=max(r["no_op_tv"] for r in observed),
            max_full_donor_error_tv=max(r["full_donor_error"] for r in observed),
            scopes={k: dict(
                median_delayed_tv=float(np.median([r["scopes"][k]["delayed_tv"] for r in observed])),
                max_delayed_tv=max(r["scopes"][k]["delayed_tv"] for r in observed),
                directional_10_tv_hits=sum(r["scopes"][k]["delayed_tv"] >= 10 and r["scopes"][k]["cosine"] >= 0.7
                                           for r in observed),
            ) for k in observed[0]["scopes"]},
        )
    survival = root / "bf16_survival.jsonl"
    if survival.exists():
        data = read(survival)
        output["bf16_survival"] = {"tested": len(data), "passed": sum(r["survived"] for r in data)}
    scope_portability = root / "bf16_scope_survival.jsonl"
    if scope_portability.exists():
        data = read(scope_portability)
        output["bf16_scope_survival"] = dict(
            tested=len(data), passed=sum(r["survived"] for r in data),
            by_scope={k: dict(tested=sum(r["scope"] == k for r in data),
                             passed=sum(r["scope"] == k and r["survived"] for r in data))
                      for k in sorted({r["scope"] for r in data})},
        )
    for precision in ("fp32", "bf16"):
        path = root / f"coda_shadow_{precision}.jsonl"
        if path.exists():
            data = read(path)
            output[f"coda_shadow_{precision}"] = dict(
                tested=len(data), passed=sum(r["passed"] for r in data),
                median_delayed_tv=float(np.median([r["delayed_tv"] for r in data])) if data else None,
                max_prediction_error=max((r["errors_tv"]["prediction"] for r in data), default=None),
                max_full_vocab_error=max((r["errors_tv"]["full_vocab"] for r in data), default=None),
                max_restoration_error=max((r["errors_tv"]["restoration"] for r in data), default=None),
                max_keep_gain_delta_l2=max((site["delta_l2"] for r in data for site in r["gate_sites"]), default=None),
                any_expert_set_changes=sum(any(site["expert_changes"] for site in r["router_sites"]) for r in data),
                median_changed_router_calls=float(np.median([
                    sum(bool(site["expert_changes"]) for site in r["router_sites"]) for r in data
                ])) if data else None,
            )
    return output


def maxed(values, labels):
    return dict(max_tv=float(values.max()), median_tv=float(np.median(values)),
                over_10=int((values >= 10).sum()), qualified=int(labels.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.out.open("x") as sink:
        json.dump(score(a.root), sink, indent=2)


if __name__ == "__main__":
    main()
