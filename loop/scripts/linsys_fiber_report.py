"""Derive additional checks and a figure from the committed decoder-null replays."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from linsys_family_fit import read_jsonl, tv
from linsys_fiber_replay import ARM_NAMES, PAIR_REFS, SINGLE_ARMS, paired_ci, summary_replays
from linsys_fiber_state import H


def delta(p, arm):
    return p[arm] - p[0]


def audited_pos(audit, windows):
    return {r["index"] for r in audit if windows[r["index"]][2] == 1 and r["horizons"]["4"]["positive"]["joint"]}


def diagnostics(test):
    event = read_jsonl(test / "event_commits.jsonl")
    audit = {r["id"]: r["audit"] for r in read_jsonl(test / "event_audits.jsonl")}
    one = read_jsonl(test / "single_commits.jsonl")
    results = {r["id"]: r for r in read_jsonl(test / "single_replays.jsonl")}
    both = read_jsonl(test / "pair_commits.jsonl")
    pair_measurements = read_jsonl(test / "pair_replays.jsonl")
    paired = [commit | result for commit, result in zip(both, pair_measurements, strict=True)]
    change_ids = [r["id"] for r in paired if r["measured"]["full"]["argmax_changes"]]
    ties_removed = summary_replays(
        [r for r in paired if r["id"] not in change_ids], PAIR_REFS, ARM_NAMES, is_pair=True
    )
    tie_sensitivity = dict(excluded=change_ids, **{f"strict/{h}": ties_removed.get(f"strict/{h}", {}) for h in H},
                           four_loop_ordered_effect_points=ties_removed["whole/4"]["zero"]["actual_points"])
    checks = Counter()
    for record in event:
        windows = record["windows"]
        check = audit[record["id"]]
        pos = audited_pos(check, windows)
        checks["positives"] += len(pos)
        checks["systems_with_positive"] += bool(pos)
        for r in check:
            flag = windows[r["index"]][2]
            if flag == 1:
                checks["audited_repairs"] += 1
            if flag == -1:
                checks["audited_relapses"] += 1
                checks["verified_relapses"] += r["horizons"]["4"]["positive"]["joint"]
            if flag == 0:
                checks["audited_quiet"] += 1
        nominees = [windows.index([*w, 1]) for w in record["sequence"]]
        checks["pair_members_verified"] += sum(i in pos for i in nominees)
        checks["pairs_with_two_verified"] += len(nominees) == 2 and all(i in pos for i in nominees)
    for branch in one:
        rec = next(r for r in event if r["id"] == branch["id"])
        pos = audited_pos(audit[branch["id"]], rec["windows"])
        checks["single_verified"] += rec["windows"].index([branch["time"], branch["row"], 1]) in pos

    geom = {m: {k: float(np.median([r["geometry"][m][k] for r in one])) for k in ("norm_ratio", "cosine")}
            for m in ("random", "pca", "causal")}
    out = {}
    cases = []
    for r in one:
        measured = np.asarray(results[r["id"]]["measured"]["p"])
        p = delta(measured, 1)
        q = delta(measured, 2)
        special = tv(p, np.zeros_like(p))
        sham = tv(q, np.zeros_like(q))
        max_tangent = np.max(np.abs(np.asarray(r["jacobian"]["derivative"])), axis=(1, 2))
        cases.append(dict(id=r["id"], t=r["time"], row=r["row"], max_initial=r["initial_equivalence"]["max_tv_points"],
                          effects=(100 * special).tolist(), sham=(100 * sham).tolist(), max_tangent=max_tangent.tolist()))
    for j, h in enumerate(H):
        measured = np.stack([results[w["id"]]["measured"]["p"] for w in one])[:, :, j]
        effects = [tv(measured[:, k], measured[:, 0]) for k in range(len(SINGLE_ARMS))]
        native = effects[1]
        errors = {m: tv(measured[:, k] - measured[:, 0], measured[:, 1] - measured[:, 0])
                  for k, m in enumerate(SINGLE_ARMS) if k >= 3}
        out[h] = dict(
            mean_effect_points={key: float(100 * e.mean()) for key, e in zip(SINGLE_ARMS[1:], effects[1:], strict=True)},
            full_minus_sham_ci=paired_ci(100 * (native - effects[2])),
            pca_gain_over_causal_ci=paired_ci(100 * (errors["causal"] - errors["pca"])),
            max_tangent_element=max(c["max_tangent"][j] for c in cases),
        )
    assert all(np.array_equal(np.asarray(r["forecast"]["simplex"])[0], np.asarray(r["forecast"]["simplex"])[1]) for r in one)
    max_pair_simplex_difference = max(
        float(np.max(np.abs(p - p[:1])))
        for p in (np.asarray(r["forecast"]["simplex"]) for r in both)
    )
    assert max_pair_simplex_difference <= 1e-12
    return dict(events=dict(checks), geometry=geom, single_controls=out,
                max_pair_simplex_difference=max_pair_simplex_difference,
                pair_tie_sensitivity=tie_sensitivity,
                strong_cases=sorted(cases, key=lambda c: -c["effects"][1])[:5])


def figure(summary, out):
    import matplotlib.pyplot as plt

    data = summary["all"]
    colors = {"simplex": "#65798c", "random": "#5a9088", "pca": "#316c9e", "causal": "#af472c",
              "symbolic": "#666666", "legacy": "#805d87"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    a, b, c = axes
    groups = ("symbolic", "simplex", "legacy", "random", "pca", "causal")
    a.bar(range(len(groups)), [data["events"][n]["top5"] for n in groups], color=[colors[n] for n in groups])
    a.set_xticks(range(len(groups)), ["Symbolic", "Simplex", "Legacy", "Random", "PCA", "Causal"], rotation=35)
    a.set_title("Verified repairs in top five")
    a.set_ylabel(f"Hits of {data['events']['causal']['positives']} verified repairs")
    methods = ("zero", "open_random", "open_pca", "open_causal", "physical_causal", "physical_pca")
    labels = ("Zero / simplex", "Open random", "Open PCA", "Open causal", "Physical causal", "Physical PCA")
    for method, label in zip(methods, labels, strict=True):
        color = colors.get(method.split("_")[-1], colors["simplex"])
        b.plot(H, [data["single"][f"joint/{h}"][method]["error_points"] for h in H], marker="o",
               linewidth=1.5, color=color, linestyle="--" if method.startswith("physical") else "-", label=label)
    b.set_xticks(H)
    b.set_title("Single rotation, full effect target")
    b.set_xlabel("Loops after intervention")
    b.set_ylabel("Mean effect error, TV points")
    b.legend(frameon=False, fontsize=7)
    names = ("open_simplex", "open_random", "open_pca", "open_causal", "physical_causal", "physical_pca")
    for j, method in enumerate(names):
        vals = [data["pair"].get(f"strict/{h}", {}).get(method, {"passed": 0, "eligible": 0}) for h in H]
        c.scatter(np.arange(len(H)) + (j - 2.5) * .10, [v["passed"] for v in vals], s=24, marker="D" if j >= 4 else "o",
                  color=colors[method.split("_")[-1]], label=labels[j])
    c.set_xticks(range(len(H)), [str(h) for h in H])
    c.set_title("Two rotations, complete contrasts")
    c.set_ylabel("Episodes passing joint criterion")
    c.set_xlabel("Loops after second intervention")
    c.set_ylim(bottom=-.25)
    c.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    c.legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(out, dpi=210)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    (args.test / "diagnostics.json").write_text(json.dumps(diagnostics(args.test), indent=2, allow_nan=False) + "\n")
    figure(json.loads((args.test / "summary.json").read_text()), args.test.parent / "findings.png")


if __name__ == "__main__":
    main()
