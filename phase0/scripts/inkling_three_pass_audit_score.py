"""Audit the earlier three-pass failures and score blinded source-conditioned replays."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from inkling_reconstruct_score import diff_tv
from inkling_transition_cases import MESS3
from inkling_transition_factor import ARMS as OLD_ARMS, outcome, qualification
from phase0.processes.filter import run_filter


def source(row, field):
    return row["reads"][field]["evidence"] == row["expected"]


def event(row, threshold, *, open_loop=False):
    error = row["open_error_tv" if open_loop else "error_tv"]
    return (
        row["eligible"][threshold]
        and source(row, "joint_write")
        and all(e <= effect / 2 for e, effect in zip(error, row["effect_tv"], strict=True))
    )


def audit_previous(path):
    original = json.loads(path.read_text())
    counts = {}
    for mode in ("identity", "whole", "flat12", "factored_sparse1024"):
        arm = original["arms"].index(mode)
        misses, slots = Counter(), Counter()
        n = 0
        for case in original["cases"]:
            expected = (case["receiver"] if mode == "identity" else case["donor"])[:3]
            for predictions in case["source_probabilities"][0][arm]:
                found = "".join("ABC"[max(range(3), key=lambda k: p[k])] for p in predictions)
                for j in range(3):
                    slots[j] += int(found[j] == expected[j])
                if expected != found:
                    misses[expected, found] += 1
                n += 1
        counts[mode] = dict(
            n=n,
            correct_by_slot=[slots[j] for j in range(3)],
            mistakes={f"{a}/{b}": c for (a, b), c in sorted(misses.items())},
        )
    gates = {}
    for floor in (0.005, 0.015):
        counts_by_step = torch.zeros(2, 3, dtype=torch.int64)
        joint = 0
        for case in original["cases"]:
            pairs = []
            for step, raw in enumerate(case["endpoint"]):
                node = {k: torch.tensor(v) for k, v in raw.items()}
                y = outcome(node)[OLD_ARMS.index("whole")]
                effect = diff_tv(y) >= floor
                q = qualification(node, floor)
                counts_by_step[step] += torch.stack((effect[:, 0].sum(), effect.all(-1).sum(), q.sum()))
                pairs.append(q)
            joint += int((pairs[0] & pairs[1]).sum())
        gates[str(floor)] = dict(
            by_step=counts_by_step.tolist(),
            joint=joint,
            columns=["native effect alone", "native and verify posterior", "independently qualified"],
        )
    return dict(source_slot_audit=counts, gates=gates)


def filter_error(history, row):
    seq = history + row["path"][: row["stage"]]
    symbols = np.array([["ABC".index(h) for h in seq]])
    ref = torch.tensor(run_filter(MESS3, symbols)["b"][0, -1]).float()
    return float((ref - torch.tensor(row["measured_posterior"])).abs().sum() / 2)


def summarize(path):
    cases = [json.loads(s) for s in (path / "blinded_replays.jsonl").read_text().splitlines()]
    branches = defaultdict(dict)
    for case in cases:
        for row in case["traces"]:
            a, b = case["receiver"], case["donor"]
            pair = branches[a, b, row["mode"], row["path"]]
            if row["stage"] in pair:
                raise ValueError(f"Duplicate observation {a}/{b}/{row['mode']}/{row['path']}/{row['stage']}")
            pair[row["stage"]] = row
    plan = path / "settings.json"
    if plan.exists():
        settings = json.loads(plan.read_text())
        expected_pairs = {tuple(p) for p in settings["pairs"]}
        if {k[:2] for k in branches} != expected_pairs:
            raise ValueError("Replay did not complete every planned history pair")
    cells = defaultdict(list)
    exact_filter = [[], []]
    for (receiver, donor, mode, suffix), pair in branches.items():
        if set(pair) != {1, 2}:
            raise ValueError(f"Truncated observation pair for {receiver}/{donor}/{mode}/{suffix}")
        if mode == "identity":
            for step in (1, 2):
                exact_filter[step - 1].append(filter_error(receiver, pair[step]))
        cells[mode, "all"].append(pair)
        if suffix in ("CA", "CB"):
            cells[mode, "new_suffix"].append(pair)
    summary = {}
    for (mode, split), vals in cells.items():
        step_metrics = []
        for t in (1, 2):
            records = [x[t] for x in vals]
            per_step = dict(
                total=len(records),
                joint_write=sum(source(r, "joint_write") for r in records),
                old48=sum(source(r, "old48") for r in records),
                prompt=sum(r["prompt_evidence"] == r["expected"] for r in records),
                maximum_error_tv=torch.tensor([r["error_tv"] for r in records]).max(0).values.tolist(),
                mean_error_tv=torch.tensor([r["error_tv"] for r in records]).mean(0).tolist(),
                mean_effect_tv=torch.tensor([r["effect_tv"] for r in records]).mean(0).tolist(),
                maximum_open_error_tv=torch.tensor([r["open_error_tv"] for r in records])
                .max(0)
                .values.tolist(),
                exact=sum(
                    all(e <= 1e-6 for e in r["error_tv"]) and source(r, "joint_write") for r in records
                ),
                qualified=[sum(r["eligible"][i] for r in records) for i in range(2)],
                qualified_success=[sum(event(r, i) for r in records) for i in range(2)],
            )
            if all(r.get("same_kernel_error_tv") is not None for r in records):
                errors = torch.tensor([r["same_kernel_error_tv"] for r in records])
                per_step["same_kernel_max_error_tv"] = errors.max(0).values.tolist()
                per_step["same_kernel_exact"] = int((errors <= 1e-6).all(-1).sum())
            step_metrics.append(per_step)
        joint = []
        for threshold in range(2):
            qualified = sum(all(r[t]["eligible"][threshold] for t in (1, 2)) for r in vals)
            tested = dict(
                qualified=qualified, success=sum(all(event(r[t], threshold) for t in (1, 2)) for r in vals)
            )
            if mode in ("persistent", "carry"):
                # The schedule supplies the open-loop second code. Source at stage two
                # was measured independently when auditing the claim but not used by this replay.
                tested["open_success"] = sum(
                    all(event(r[t], threshold, open_loop=True) for t in (1, 2)) for r in vals
                )
            joint.append(tested)
        summary[f"{mode}/{split}"] = dict(steps=step_metrics, joint=joint)
    old = audit_previous(Path("results/inkling_transition_state/depth3/factored.json"))
    obj = dict(modes=summary, old=old, clean_analytic_posterior_error=[sum(x) / len(x) for x in exact_filter])
    (path / "summary.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    with (path / "verified_traces.jsonl").open("w") as report:
        for (a, b, mode, suffix), rows in branches.items():
            if mode == "identity_repeat":
                continue
            steps = []
            for step, record in sorted(rows.items()):
                evidence = record["reads"]["joint_write"]["evidence"]
                valid = evidence != "out_of_family"
                steps.append(
                    dict(
                        observation=suffix[step - 1],
                        evidence=evidence if valid else None,
                        status="within_measured_tolerance"
                        if event(record, 0)
                        else "audited"
                        if valid
                        else "abstain",
                        posterior=record["predicted_posterior"] if valid else None,
                        native_forecast=record["predicted_native"] if valid else None,
                    )
                )
            report.write(
                json.dumps(
                    dict(
                        history=a,
                        source_challenge=b,
                        schedule=mode,
                        steps=steps,
                        checked_both=all(event(r, 0) for r in rows.values()),
                    ),
                    allow_nan=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summarize(p.parse_args().out)
