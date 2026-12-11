"""Reanalyse the archived Depth-3 arithmetic DAS and scratchpad screens."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def data_trials(rows):
    trials = []
    for group in rows:
        x = group["x"]
        for fit, arms in group["effects"].items():
            if "_data_" not in fit:
                continue
            for row in arms["trained"]:
                if row["recipient"] not in (0, 3):
                    raise ValueError(f"Unexpected data lane for operand {x}")
                shortcut = 4 * x if row["recipient"] == 0 else x + 6
                gold = 2 * (x + 2) if row["recipient"] == 0 else 2 * x + 4
                foils = row["foil_probability"]
                trials.append(dict(
                    fit=fit, operand=x, donor_operand=group["donor"], recipient=row["recipient"],
                    target=row["target"], target_gain_pp=row["target_gain"],
                    shortcut=shortcut, shortcut_mass_pct=100 * foils[str(shortcut)],
                    factual_mass_pct=100 * foils[str(gold)], invariant_tv=row["invariant_tv"],
                    target_top1=row["target_top1"], qualifies=row["qualifies"],
                    independent_reentry_tv=row.get("reentry_tv"),
                ))
    return sorted(trials, key=lambda row: -row["target_gain_pp"])


def scratch_cell(x, offset):
    intermediate = x + 2
    written = intermediate + offset
    return dict(
        offset=offset, op1="+2", op2="×2",
        operand_tens=x // 10 % 10, operand_units=x % 10, written_units=written % 10,
        corruption_crosses_decade=written // 10 != intermediate // 10,
        op1_carries=intermediate // 10 != x // 10, wrong_step2_units_carry=written % 10 >= 5,
    )


def scratch_summary(by_offset):
    cells = defaultdict(Counter)
    overlap = set.intersection(*(set(rows) for rows in by_offset.values()))
    summary = {}
    for offset, rows in sorted(by_offset.items()):
        partitions = defaultdict(Counter)
        for x, label in rows.items():
            cell = scratch_cell(x, offset)
            key = tuple((name, value) for name, value in cell.items() if name not in ("operand_units", "written_units"))
            cells[key][label] += 1
            partitions["all"][label] += 1
            if x in overlap:
                partitions["shared_operands"][label] += 1
            for name in ("operand_tens", "operand_units", "written_units", "corruption_crosses_decade",
                         "op1_carries", "wrong_step2_units_carry"):
                partitions[f"{name}={cell[name]}"][label] += 1
        summary[str(offset)] = {cell: dict(counts) for cell, counts in sorted(partitions.items())}
    grouped = []
    for cell, counts in sorted(cells.items()):
        n = counts.total()
        grouped.append(dict(cell) | dict(n=n, echo=counts["echo"], step2=counts["step2"],
                                           recovery=counts["recovery"], other=counts["other"],
                                           echo_rate=counts["echo"] / n))
    transitions = Counter(tuple(by_offset[sign][x] for sign in (1, -1)) for x in overlap)
    by_written = {offset: {x + 2 + offset: label for x, label in rows.items()}
                  for offset, rows in by_offset.items()}
    written_keys = by_written[1].keys() & by_written[-1].keys()
    written = Counter((by_written[1][key], by_written[-1][key]) for key in written_keys)
    return grouped, summary, {
        "shared_operand": {f"{a}→{b}": n for (a, b), n in sorted(transitions.items())},
        "shared_written_value": {f"{a}→{b}": n for (a, b), n in sorted(written.items())},
    }


def lookup_summary(rows):
    summary = defaultdict(Counter)
    for row in rows:
        if row["depth"] == 3:
            key = f"hops={row['k']}"
            summary[key].update(dict(n=1, top1=int(row["correct"]), forced=int(row["forced_correct"])))
    return dict(summary)


def recovery_summary(rows):
    doses = [dose for r in rows for dose in r["scratchpad_doses"]]
    replays = [r["replay"] for r in rows if r["replay"]]
    scopes = {}
    for scope in ("complete", "kv", "late_kv"):
        trials = [arm[scope] for replay in replays for arm in replay["mediation"].values()]
        fractions = [value for trial in trials for value in trial["fraction"] if value is not None]
        residuals = [value for trial in trials for value in trial["remaining_tv"]]
        scopes[scope] = dict(n_directions=len(residuals), signed_projection_median=median(fractions),
                            signed_projection_range=[min(fractions), max(fractions)],
                            residual_median_tv=median(residuals), residual_max_tv=max(residuals))
    forward = [r["mediation"]["nearby_wrong"] for r in replays]
    nearby_wrong_forward = dict(
        n=len(forward), native_graph_movement_tv=median(r["complete"]["direct_tv"][0] for r in forward),
        kv_signed_projection_median=median(r["kv"]["fraction"][0] for r in forward),
        kv_residual_median_tv=median(r["kv"]["remaining_tv"][0] for r in forward),
    )
    return dict(groups=len(rows), dose_count=len(doses), nearby_wrong_forward=nearby_wrong_forward,
                dose_median_tv=median(d["movement_tv"] for d in doses),
                retained_true_answer=sum(d["true"] for d in doses),
                within_5_tv=sum(d["movement_tv"] <= 5 for d in doses), replays=scopes)


def write_csv(path, rows):
    with path.open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(path, trials):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 7), sharey=True)
    fields = ("target_gain_pp", "shortcut_mass_pct", "invariant_tv")
    labels = ("Donor target gain (probability points)", "Edited shortcut probability (%)",
              "Same-intermediate error (TV points)")
    thresholds = (25, None, 5)
    colors = ["#2363a4" if r["target_top1"] else "#a8b3bd" for r in trials]
    for ax, field, label, threshold in zip(axes, fields, labels, thresholds, strict=True):
        ax.barh(range(len(trials)), [r[field] for r in trials], color=colors)
        ax.set_xlabel(label)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        if threshold is not None:
            ax.axvline(threshold, color="#b85632", linestyle="--", linewidth=1)
    axes[0].set_yticks(range(len(trials)), [f"{r['fit']} · {r['operand']}→{r['donor_operand']} · lane {r['recipient']}"
                                           for r in trials], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Depth-3 arithmetic DAS · Top 20 FP32 donor-target gains")
    fig.text(0.5, 0.02, "Blue marks a top-1 donor target. The archive stores edited shortcut mass only.", ha="center")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results / "inkling_icl_test"
    trials = data_trials(read_rows(root / "das/fp32.jsonl"))
    portable = {r["x"]: r for r in read_rows(root / "das/bf16.jsonl")}
    bf16 = [row for group in portable.values() for fit, effects in group["effects"].items()
            if "_data_" in fit for row in effects]
    scratch, rates, matched = scratch_summary({
        offset: {r["x"]: r["label"] for r in read_rows(root / name / "cohort.jsonl")}
        for offset, name in ((1, "provenance"), (-1, "provenance_negative"))
    })
    archived_lookup = lookup_summary(read_rows(args.results / "inkling_semantic_validation/lookup_clean.jsonl"))
    recovery = recovery_summary(read_rows(root / "provenance/archived_recovery_mediation.jsonl"))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "fp32_data_trials.csv", trials)
    write_csv(args.out / "scratchpad_echo_cells.csv", scratch)
    plot(args.out / "fp32_top20.png", trials[:20])
    summary = dict(
        fp32=dict(n=len(trials), operands=len({r['operand'] for r in trials}),
                  target_top1=sum(r["target_top1"] for r in trials),
                  target_gain_ge_25=sum(r["target_gain_pp"] >= 25 for r in trials),
                  invariance_tv_le_5=sum(r["invariant_tv"] <= 5 for r in trials),
                  joint=sum(r["qualifies"] for r in trials), best=trials[0]),
        bf16=dict(n=len(bf16), target_top1=sum(r["target_top1"] is True for r in bf16),
                  standalone_joint=sum(r["bf16_qualifies"] for r in bf16),
                  portable_joint=sum(r["qualifies"] for r in bf16)),
        scratchpad=rates, matched_scratchpad_transitions=matched, archived_lookup_depth3=archived_lookup,
        archived_recovery=recovery,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
