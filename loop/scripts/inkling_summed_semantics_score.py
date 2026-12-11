"""Join the contextual evidence oracle to independently verified replay records."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_summed_trace import POSTERIORS, PREFIXES
from inkling_summed_trace_score import read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replays", type=Path)
    p.add_argument("semantics", type=Path)
    args = p.parse_args()
    measurements = read(args.semantics / "semantics.jsonl")
    first = {r["receiver"]: r for r in read(args.replays / "commitments.jsonl")}
    numeric = read(args.replays / "structured_traces_augmented.jsonl")
    by_trace = {}
    for r in numeric:
        by_trace.setdefault((r["receiver"], r["method"]), []).append(r)

    groups = {"all": measurements, "retained_after_development": [r for r in measurements if int(r["id"].split("/")[1]) >= 2]}
    totals = {}
    paired = []
    conditions, errors = defaultdict(list), defaultdict(list)
    for group, records in groups.items():
        counts = Counter()
        for r in records:
            previous = first[r["receiver"]]
            assert r["id"] == previous["id"]
            for method, data in r["evidence"].items():
                if method in previous["charts"]:
                    old = np.array([v["estimated_belief"] for v in previous["charts"][method]])
                    new = np.array([v["estimated_belief"] for v in data["baseline"]])
                    np.testing.assert_allclose(new, old, rtol=0, atol=1e-5)
                truth = data["baseline"][-1]["true_prefix"]
                candidates = np.array([[i for i, s in enumerate(PREFIXES) if s.startswith(p)] for p in data["context"]])
                p = np.asarray(data["baseline"][-1]["estimated_belief"])
                q = POSTERIORS.numpy()[candidates, -1]
                closest = np.abs(q - p[:, None]).sum(-1).argmin(1)
                constrained = [PREFIXES[j] for j in candidates[np.arange(len(p)), closest]]
                baseline = dict(conditional=constrained, independent=data["baseline"][-1]["nearest_prefix"],
                                inferred_exact_belief=POSTERIORS[[PREFIXES.index(k) for k in constrained], -1].tolist(),
                                accepted=[True] * len(p))
                for name, item in (data["conditional"] | {"posterior_constrained": baseline}).items():
                    key = (method, name)
                    right = [item["conditional"][j] == truth[j] for j in (1, 2)]
                    accepted = [item["accepted"][j] for j in (1, 2)]
                    counts[*key, "source_total"] += 2
                    counts[*key, "source_correct_forced"] += sum(right)
                    counts[*key, "source_accepted"] += sum(accepted)
                    counts[*key, "source_correct_accepted"] += sum(x and a for x, a in zip(right, accepted, strict=True))
                    counts[*key, "mosaic_independent_correct"] += item["independent"][3] == truth[3]
                    counts[*key, "mosaic_incoherent"] += not item["independent"][3].startswith(data["context"][3])
                    counts[*key, "mosaic_accept_as_coherent"] += item["accepted"][3]
                    counts[*key, "complement_accept_as_coherent"] += item["accepted"][4]
                    for path in by_trace.get((r["receiver"], method), []):
                        counts[*key, "qualified_traces"] += 1
                        passed = path["numerical_pass"] and all(right)
                        counts[*key, "joint_traces_forced"] += passed
                        counts[*key, "joint_traces_accepted"] += passed and all(accepted)
                        if group == "all":
                            paired.append(dict(
                                **path, classifier=name, contextual_sources=item["conditional"][1:3],
                                source_posteriors=item["inferred_exact_belief"][1:3], method_correct=right,
                                accepted=accepted, joint_forced=passed, joint_accepted=passed and all(accepted),
                            ))
        table = {}
        for (method, name, key), value in counts.items():
            table.setdefault(method, {}).setdefault(name, {})[key] = value
        totals[group] = table
    for r in measurements:
        for slot in r["sensors"].values():
            for method, s in slot.items():
                conditions[method].extend(s["condition"][1:5])
                errors[method].extend(s["relative_payload_error"][1:5])
    totals["measurement"] = {m: dict(condition=np.quantile(v, [.1, .5, .9, 1]).tolist(),
                                    relative_error=np.quantile(errors[m], [.1, .5, .9, 1]).tolist())
                             for m, v in conditions.items()}
    (args.semantics / "summary.json").write_text(json.dumps(totals, indent=2, allow_nan=False) + "\n")
    with (args.semantics / "contextual_traces.jsonl").open("w") as f:
        for r in paired:
            f.write(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
