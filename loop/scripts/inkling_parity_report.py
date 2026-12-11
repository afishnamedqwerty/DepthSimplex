"""Score native transcript parity, independently verified events, and causal replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def count_equal(a, b):
    return sum(x == y for x, y in zip(a, b, strict=True))


def score_traces(root):
    examples = read(root / "corpus.jsonl")
    by_id = {r["id"]: r for r in examples}
    train = [r for r in examples if r["train"]]
    traces = read(root / "traces.jsonl")
    keys = {(r["depth"], r["id"], r["condition"]) for r in traces}
    assert len(keys) == len(traces)
    groups = defaultdict(list)
    for row in traces:
        r = by_id[row["id"]]
        assert not r["train"]
        groups[row["depth"], r["family"], row["condition"]].append(row)
    curves = []
    for (depth, task, condition), group in sorted(groups.items()):
        native_slots = sum(sum(c != "?" for c in r["emitted"]) for r in group)
        formatted = [i for i, row in enumerate(group) if "?" not in row["emitted"]]
        y = [by_id[row["id"]]["truth"] for row in group]
        assert all(len(row["emitted"]) == len(truth) == 4 for row, truth in zip(group, y, strict=True))
        metrics = dict(
            examples=len(group),
            candidate_tokens=native_slots,
            formatted_traces=len(formatted),
            formatted_slot_truth=sum(count_equal(group[i]["emitted"], y[i]) for i in formatted),
            text_truth=sum(count_equal(r["emitted"], t) for r, t in zip(group, y, strict=True)),
            text_exact=sum(r["emitted"] == t for r, t in zip(group, y, strict=True)),
            candidate_mass=float(np.mean([r["mass"] for r in group])),
        )
        models = {}
        for name in group[0]["oracle"]:
            decisions = [r["oracle"][name]["chain"] for r in group]
            d = dict(
                truth=sum(count_equal(pred, t) for pred, t in zip(decisions, y, strict=True)),
                exact_truth=sum(pred == t for pred, t in zip(decisions, y, strict=True)),
                parity=sum(count_equal(pred, r["emitted"]) for pred, r in zip(decisions, group, strict=True)),
                exact_parity=sum(pred == r["emitted"] for pred, r in zip(decisions, group, strict=True)),
                formatted_slot_parity=sum(count_equal(decisions[i], group[i]["emitted"]) for i in formatted),
                agree_wrong=sum(
                    sum(
                        a == b and b != "?" and b != t
                        for a, b, t in zip(pred, r["emitted"], truth, strict=True)
                    )
                    for pred, r, truth in zip(decisions, group, y, strict=True)
                ),
                hidden_truth=sum(
                    sum(pred[j] == truth[j] for j in [1, 3]) for pred, truth in zip(decisions, y, strict=True)
                ),
                hidden_parity=sum(
                    sum(pred[j] == record["emitted"][j] for j in [1, 3])
                    for pred, record in zip(decisions, group, strict=True)
                ),
            )
            matched = defaultdict(list)
            for pred, record, label in zip(decisions, group, y, strict=True):
                matched[by_id[record["id"]]["group"]].append(pred[0] == label[0])
            paired = [pairs for pairs in matched.values() if len(pairs) == 2]
            d["both_first_correct"] = sum(all(p) for p in paired)
            d["matched_pairs"] = len(paired)
            if "posterior" in group[0]["oracle"][name]:
                d["posterior_tv"] = np.mean(
                    [
                        (
                            np.abs(
                                np.array(r["oracle"][name]["posterior"]) - by_id[r["id"]]["posterior"]
                            ).sum(1)
                            / 2
                        )
                        for r in group
                    ],
                    axis=0,
                ).tolist()
            models[name] = d
        # Text-only redaction control sees the previous visible letter at positions two and four.
        models["copy_visible_previous"] = {
            "hidden_truth": sum(
                sum(r["emitted"][j - 1] == t[j] for j in [1, 3]) for r, t in zip(group, y, strict=True)
            ),
            "hidden_parity": sum(
                sum(r["emitted"][j - 1] != "?" and r["emitted"][j - 1] == r["emitted"][j] for j in [1, 3])
                for r in group
            ),
        }
        if task == "mess3":
            suffix_preds = []
            for row in group:
                rec = by_id[row["id"]]
                suffix = rec["id"][-2:]
                pool = [x for x in train if x["family"] == "mess3" and x["id"].endswith(suffix)]
                if not pool:
                    pool = [x for x in train if x["family"] == "mess3"]
                suffix_preds.append(np.mean([x["posterior"] for x in pool], axis=0))
            models["suffix"] = {
                "posterior_tv": np.mean(
                    [
                        (np.abs(p - by_id[r["id"]]["posterior"]).sum(1) / 2)
                        for p, r in zip(suffix_preds, group, strict=True)
                    ],
                    axis=0,
                ).tolist()
            }
        curves.append(dict(depth=depth, family=task, mode=condition, transcript=metrics, models=models))
    return curves


def summarize_mask(root):
    fit, *records = read(root / "mask.jsonl")
    assert sorted(fit["edges"]) == list(range(48))
    groups = defaultdict(list)
    cases = {r["id"]: r for r in read(root / "corpus.jsonl")}
    for row in records:
        assert not cases[row["id"]]["train"] and not cases[row["donor"]]["train"]
        assert cases[row["id"]]["truth"][1:] == cases[row["donor"]]["truth"][1:]
        groups[row["depth"], row["condition"]].append(row)
    return [
        dict(
            depth=d,
            condition=c,
            count=len(rows),
            mean_tv=float(np.mean([r["tv"] for r in rows])),
            signed_margin=float(np.mean([r["donor_margin_change"] for r in rows])),
            moves_toward_donor=int(sum(r["donor_margin_change"] > 1e-6 for r in rows)),
            native_switch_to_donor=sum(
                r["recipient"] != r["choice"] == cases[r["donor"]]["truth"][0] for r in rows
            ),
            oracle_first_matches_donor=sum(r["oracle"][0] == cases[r["donor"]]["truth"][0] for r in rows),
        )
        for (d, c), rows in groups.items()
    ]


def summarize_belief(root):
    fit, *records = read(root / "common_evidence.jsonl")
    assert fit["condition"] == "fit" and fit["new_evidence"] == "B"
    clean = {(r["depth"], r["recipient"]): r for r in records if r["condition"] == "clean"}
    groups = defaultdict(list)
    for row in records:
        base = clean[row["depth"], row["recipient"]]
        target = np.asarray(row["donor_exact"]) - base["recipient_exact"]
        oracle_diff = np.asarray(row["estimate"]) - base["estimate"]
        native_diff = np.asarray(row["native_next_symbol"]) - base["native_next_symbol"]
        if row["condition"] == "identity":
            assert np.allclose(oracle_diff, 0, rtol=0, atol=0) and np.allclose(native_diff, 0, rtol=0, atol=0)
        groups[row["depth"], row["condition"]].append(
            dict(
                signed_oracle=np.einsum("ij,ij->i", oracle_diff, target).tolist(),
                signed_native=np.einsum("ij,ij->i", native_diff, target).tolist(),
                oracle_tv_from_recipient=(
                    np.abs(np.asarray(row["estimate"]) - base["recipient_exact"]).sum(1) / 2
                ).tolist(),
                native_candidate_mass=row["candidate_mass"],
                oracle_delta_B=oracle_diff[1, 1],
                analytic_delta_B=target[1, 1],
                native_delta_B=native_diff[1, 1],
            )
        )
    return [
        dict(depth=d, condition=c, **{k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]})
        for (d, c), rows in groups.items()
    ]


def native_annotations(root):
    import re
    import torch
    from inkling_parity import calibration, LEVELS

    rows = read(root / "long_native.jsonl")
    train = [r for r in read(root / "corpus.jsonl") if r["train"]]
    fit = calibration(train, torch.load(root / "train_features.pt", weights_only=True), "cpu")
    short = {(r["id"], r["depth"]): r for r in read(root / "traces.jsonl") if r["condition"] == "native"}
    corpus_by_id = {r["id"]: r for r in read(root / "corpus.jsonl")}
    separator = r"\s*(?:->|→)\s*"
    arrows = re.compile(r"(?<![A-Za-z])[ABC](?:" + separator + r"[ABC]){1,}(?![A-Za-z])")
    bare = re.compile(r"(?i)(?:^|\banswer:)\s*([ABC])\s+([ABC])\s+([ABC])\s+([ABC])(?=\s|[.,]|$)")
    numbered = re.compile(r"(?i)\bstep\s*([1-4])\s*[:=]\s*([ABC])(?:" + separator + r"([ABC]))?\b")
    results = []
    for row in rows:
        text = row["text"]
        pieces = row["pieces"]
        raw = "".join(pieces)
        pre = short[row["id"], row["depth"]]
        prefix_match = pre["unforced_tokens"] == row["ids"][:4]
        rec = dict(
            id=row["id"],
            depth=row["depth"],
            family=row["family"],
            truth=row["truth"],
            native_prefix_matches=prefix_match,
            tokens=len(row["ids"]),
            eos=row["eos"],
            parsed=None,
        )
        claims = []
        if raw == text:
            if row["family"] == "graph":
                start = re.search(r"Start at ([ABC])", corpus_by_id[row["id"]]["prompt"])[1]
                for trial in arrows.finditer(text):
                    found = [(trial.start() + c.start(), c[0]) for c in re.finditer("[ABC]", trial[0])]
                    if len(found) == 5 and found[0][1] == start:
                        claims = [(j, index, letter) for j, (index, letter) in enumerate(found[1:])]
                        break
                if not claims:
                    temp = []
                    for v in numbered.finditer(text):
                        if int(v[1]) != len(temp) + 1:
                            break
                        group = 3 if v[3] else 2
                        temp.append((len(temp), v.start(group), v[group].upper()))
                    claims = temp
            if len(claims) < 4 and (match := bare.search(text)):
                claims = [(j - 1, match.start(j), match[j].upper()) for j in range(1, 5)]
            if claims:
                char_to_token = [i for i, part in enumerate(pieces) for _ in part]
                positions = [char_to_token[index] for _, index, _ in claims]
                if len(set(positions)) == len(claims):
                    if len(claims) == 4:
                        seq = "".join(letter for _, _, letter in claims)
                        rec.update(
                            parsed=seq, positions=positions, truth_agreement=count_equal(seq, row["truth"])
                        )
                    else:
                        rec.update(
                            partial="".join(letter for _, _, letter in claims), partial_positions=positions
                        )
        if rec["parsed"] is not None:
            states = torch.load(root / row["file"], weights_only=True)
            observed = []
            for j, index in enumerate(rec["positions"]):
                head = fit[row["family"], row["depth"], f"online_{j}"]
                observed.append(LEVELS[int(head(states[index].float()).argmax())])
            rec["online"] = "".join(observed)
            rec["prefill"] = pre["oracle"]["native"]["chain"]
            rec["online_parity"] = count_equal(rec["online"], rec["parsed"])
            rec["prefill_parity"] = count_equal(rec["prefill"], rec["parsed"])
        results.append(rec)
    (root / "long_native_annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    return results


def plot_curves(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(9.5, 5.5), sharex=True, sharey=True, layout="constrained")
    for col, task in enumerate(("mess3", "graph")):
        rows = [r for r in summary["traces"] if r["family"] == task and r["mode"] == "guided"]
        x = [r["depth"] for r in rows]
        n = [4 * r["transcript"]["examples"] for r in rows]
        axs[0, col].set_title("Mess3 belief comparisons" if task == "mess3" else "Four-step table routes")
        axs[0, col].plot(
            x,
            [r["transcript"]["text_truth"] / m for r, m in zip(rows, n, strict=True)],
            color=".22",
            marker="o",
            label="Guided text",
        )
        for name, label, color in [
            ("native", "Prefill oracle", "#266ba0"),
            ("online", "Online oracle", "#ce6d25"),
            ("shuffle", "Shuffled labels", "#767676"),
        ]:
            for ax, key in zip(axs[:, col], ("truth", "parity"), strict=True):
                ax.plot(
                    x,
                    [r["models"][name][key] / m for r, m in zip(rows, n, strict=True)],
                    marker="o",
                    ms=4,
                    lw=1.5,
                    ls="--" if name == "shuffle" else "-",
                    label=label,
                    color=color,
                )
        for ax in axs[:, col]:
            ax.axvline(5.5, color=".75", lw=1)
            ax.set(ylim=(0, 1), xticks=list(range(3, 11)))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axs[1, col].set_xlabel("Loop passes")
    axs[0, 0].set_ylabel("Agreement with reference")
    axs[1, 0].set_ylabel("Agreement with guided text")
    axs[0, 0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    summary = {"traces": score_traces(a.out)}
    if (a.out / "mask.jsonl").exists():
        summary["mask"] = summarize_mask(a.out)
    if (a.out / "long_native.jsonl").exists():
        summary["long_native"] = native_annotations(a.out)
    if (a.out / "common_evidence.jsonl").exists():
        summary["common_evidence"] = summarize_belief(a.out)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if a.plot:
        plot_curves(summary, a.out / "parity_by_depth.png")


if __name__ == "__main__":
    main()
