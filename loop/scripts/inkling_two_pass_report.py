"""Validate two-pass audit data and summarize held-out belief estimates and interventions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def exact_rank(p):
    return np.argsort(-np.asarray(p))


def native_contrast(record, example, task):
    p = record["native"]
    if task == "mess3":
        i, j = example["axes"]
        return p[i] - p[j]
    return p[0] + p[3]


def average(values):
    return None if not len(values) else float(np.mean(values))


def intervention_stats(path, records, task):
    fit, *results = read(path)
    assert fit["condition"] == "fit"
    assert sorted(fit["edges"]) == list(range(48))
    assert len(fit["gradient_norms"]) > 0 and max(fit["gradient_norms"]) > 0
    pairs = defaultdict(dict)
    discarded_reverse = 0
    for r in results:
        retained = r.get("kept")
        if retained is not None:
            assert len(set(retained)) == r["k"]
        if r["condition"] == "reverse" and retained != fit["edges"][::-1][: r["k"]]:
            discarded_reverse += 1
            continue
        key = (r["condition"], r["k"])
        group = pairs[r["base"], r["donor"]]
        assert key not in group
        group[key] = r
    stats = defaultdict(list)
    for (base, donor), conditions in pairs.items():
        example = records[base]
        assert not example["train"] and not records[donor]["train"]
        clean = conditions["clean", 48]
        identity = conditions["identity", 48]
        assert all(identity[key] == clean[key] for key in ("oracle", "contrast", "native", "emitted_id"))
        ref_native = native_contrast(clean, example, task)
        ref_prob = np.asarray(clean["native"])
        for (condition, k), row in conditions.items():
            other_native = native_contrast(row, example, task)
            sign = np.sign(row["direction"])
            target = range(3 if task == "mess3" else 4)
            d = {
                "oracle_tv_to_clean": np.abs(np.array(clean["oracle"])[-1] - row["oracle"][-1]).sum() / 2,
                "oracle_signed_change": sign * (row["contrast"] - clean["contrast"]),
                "native_signed_change": sign * (other_native - ref_native),
                "native_tv_to_clean": np.abs(ref_prob - row["native"]).sum() / 2,
                "same_unrestricted_first_token": row["emitted_id"] == clean["emitted_id"],
            }
            if task == "mess3":
                i, j = example["axes"]
                winner = example["group"][1]
                d.update(
                    oracle_top_correct=int(np.argmax(row["oracle"][-1])) == winner,
                    oracle_donor_runner_up=(
                        exact_rank(row["oracle"][-1])[1] == exact_rank(records[donor]["truth"][-1])[1]
                    ),
                    native_donor_runner_up=int(np.argmax(row["native"]))
                    == exact_rank(records[donor]["truth"][-1])[1],
                    native_switch_to_donor=(
                        int(np.argmax(row["native"])) != int(np.argmax(ref_prob))
                        and int(np.argmax(row["native"])) == exact_rank(records[donor]["truth"][-1])[1]
                    ),
                    native_recipient_correct=int(np.argmax(row["native"]))
                    == exact_rank(example["truth"][-1])[1],
                    oracle_rival_order_correct=bool(
                        np.sign(example["contrast"]) == np.sign(row["oracle"][-1][i] - row["oracle"][-1][j])
                    ),
                )
                if "contrast_next" in row:
                    d["next_oracle_signed_change"] = sign * (row["contrast_next"] - clean["contrast_next"])
            else:
                d["native_first_bit_change"] = abs(sum(row["native"][2:]) - sum(clean["native"][2:]))
                d["native_equal_error"] = abs(other_native - example["contrast"])
                if "equal_if_first_fair" in row:
                    d["fair_first_signed_change"] = sign * (
                        row["equal_if_first_fair"] - clean["equal_if_first_fair"]
                    )
            assert len(row["native"]) == len(target)
            stats[f"{condition}_{k}"].append(d)
    summary = {
        "pairs": len(pairs),
        "mask_fit": fit,
        "discarded_reverse_controls": discarded_reverse,
        "conditions": {},
    }
    for name, values in stats.items():
        agg = {metric: average([r[metric] for r in values]) for metric in values[0]}
        for name_ in (
            "oracle_signed_change",
            "native_signed_change",
            "next_oracle_signed_change",
            "fair_first_signed_change",
        ):
            if name_ in agg:
                agg[name_ + "_positive_count"] = sum(int(r[name_] > 1e-6) for r in values)
        summary["conditions"][name] = agg
    return summary


def summarize(root, task):
    records = {r["history"]: r for r in read(root / f"{task}_capture.jsonl")}
    train = [r for r in records.values() if r["train"]]
    test = [r for r in records.values() if not r["train"]]
    measurements = defaultdict(list)
    parity = defaultdict(dict)
    for r in read(root / f"{task}_oracles.jsonl"):
        p, truth = np.array(r["p"]), np.array(r["truth"])
        metrics = {
            "mean_tv_each_step": r["tv"],
            "exact_order": bool(np.array_equal(exact_rank(p[-1]), exact_rank(truth[-1]))),
        }
        if task == "rrxor" and len(p[-1]) == 4:
            parity[r["site"]][r["history"]] = float(p[-1, [0, 3]].sum())
            metrics.update(
                equal_error=abs(float(p[-1, [0, 3]].sum() - truth[-1, [0, 3]].sum())),
                next_bit_error=abs(float(p[-1, 2:].sum() - 0.5)),
            )
        measurements[r["site"]].append(metrics)
    summary = {
        "histories": len(records),
        "training": len(train),
        "heldout": len(test),
        "exact_shared_exit_states": sum(r["state_match_2_vs_3"] for r in test),
        "clean_capture_behavior": {},
        "readouts": {},
    }
    for depth in ("2", "3"):
        values = [r["behavior"][depth] for r in test]
        behavior = {"mean_candidate_mass": average([r["mass"] for r in values])}
        if task == "mess3":
            behavior["correct_letter_count"] = sum(
                r["exact_token"].strip() == "ABC"[exact_rank(case["truth"][-1])[1]]
                for r, case in zip(values, test, strict=True)
            )
        else:
            behavior["next_bit_abs_error"] = average([abs(r["p"][1] - 0.5) for r in values])
        summary["clean_capture_behavior"][depth] = behavior
    for site, rows in measurements.items():
        assert len(rows) == len(test)
        summary["readouts"][site] = {
            "mean_tv_each_step": np.mean([r["mean_tv_each_step"] for r in rows], axis=0).tolist(),
            "exact_order_count": sum(r["exact_order"] for r in rows),
            **{k: average([r[k] for r in rows]) for k in ("equal_error", "next_bit_error") if k in rows[0]},
        }
    if task == "rrxor":
        grouped = defaultdict(lambda: defaultdict(list))
        for r in test:
            grouped[r["group"]][r["contrast"]].append(r["history"])
        pairs = [
            pair
            for classes in grouped.values()
            for pair in zip(*(classes[c] for c in sorted(classes)), strict=True)
        ]
        for site, estimated in parity.items():
            gaps = [estimated[high] - estimated[low] for low, high in pairs]
            summary["readouts"][site].update(
                higher_probability_correct=sum(gap > 1e-6 for gap in gaps),
                ties=sum(abs(gap) <= 1e-6 for gap in gaps),
                paired_cases=len(pairs),
            )
    for suffix in ("edits", "transfer"):
        file = root / f"{task}_{suffix}.jsonl"
        if file.exists():
            summary[suffix] = intervention_stats(file, records, task)
    return summary


def figure(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (simplex, parity) = plt.subplots(1, 2, figsize=(9.2, 4.5), layout="constrained")
    triangle = np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0]])
    simplex.plot(*triangle[[0, 1, 2, 0]].T, color=".6", lw=1)
    for (x, y), label in zip(triangle, "ABC", strict=True):
        simplex.text(x, y + 0.038, label, ha="center", color=".2")
    edits = read(root / "mess3_edits.jsonl")[1:]
    truth = {r["history"]: r["truth"][-1] for r in read(root / "mess3_capture.jsonl")}
    for case, color in [("BBBA", "#226192"), ("CCCA", "#b8672c")]:
        paired = {r["condition"]: r for r in edits if r["base"] == case and r["k"] in (0, 48)}
        exact = np.asarray(truth[case]) @ triangle
        before = np.asarray(paired["clean"]["oracle"][-1]) @ triangle
        after = np.asarray(paired["all_donor"]["oracle"][-1]) @ triangle
        simplex.scatter(*exact, color=color, marker="o", s=38, label=f"{case} exact")
        simplex.scatter(*before, color=color, marker="x", s=50, label=f"{case} decoded")
        simplex.annotate("", xy=after, xytext=before, arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    simplex.set(title="Mess3 posterior before and after reader swap", aspect="equal", ylim=(-0.12, 0.99))
    simplex.axis("off")
    simplex.legend(loc="lower center", frameon=False, fontsize=8, ncol=2)
    trials = read(root / "rrxor_edits.jsonl")[1:]
    lookup = {(r["base"], r["condition"], r["k"]): r for r in trials}
    for i, p in enumerate(sorted({r["base"] for r in trials})):
        clean = lookup[p, "clean", 48]
        edited = lookup[p, "only_selected_donor", 36]
        sign = np.sign(clean["direction"])
        before = clean["contrast"]
        after = edited["contrast"]
        clean_eq = clean["equal_if_first_fair"]
        edit_eq = edited["equal_if_first_fair"]
        parity.scatter(sign * (after - before), sign * (edit_eq - clean_eq), s=54, color="#226192")
        parity.annotate(
            str(i + 1),
            (sign * (after - before), sign * (edit_eq - clean_eq)),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    parity.axhline(0, color=".65", lw=0.9)
    parity.axvline(0, color=".65", lw=0.9)
    parity.spines[["top", "right"]].set_visible(False)
    parity.set(
        title="Random–Random–XOR targeted reader swap",
        xlabel="Oracle change toward donor (probability)",
        ylabel="Model change toward donor (probability)",
    )
    fig.savefig(root / "paired_belief_edits.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("mess3", "rrxor"))
    p.add_argument("results", type=Path)
    p.add_argument("--figure", action="store_true")
    a = p.parse_args()
    result = summarize(a.results, a.task)
    output = json.dumps(result, indent=2, allow_nan=False)
    (a.results / f"{a.task}_summary.json").write_text(output + "\n")
    print(output)
    if a.figure:
        figure(a.results)


if __name__ == "__main__":
    main()
