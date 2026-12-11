"""Score message recovery and signed downstream effects on frozen schedules."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inkling_native_ledger_score import gate, row_files, tv

FLOORS = (0.5, 1.5, 3.0, 5.0)
CONTRASTS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))


def effects(clean, alternatives):
    p = np.concatenate((clean[None], alternatives), axis=0)
    return np.stack([p[a] - p[b] for a, b in CONTRASTS])


def accuracy(guess, truth, allowed, t):
    return [e for e in allowed if np.all(tv(guess[e, t] - truth[e, t]) <= 0.5 * tv(truth[e, t]))]


def read_cases(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keyed = {(r["history"], r["family"]): r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError("Duplicate history and protocol")
    return keyed


def scoring(rows, names):
    cohorts = {}
    traces = []
    for (history, family), raw in rows.items():
        q = np.array(raw["outputs"])
        payloads = [m for m, mode in raw["labels"] if mode == 0]
        mass = np.array(raw["mass"][:5])
        msg = np.array(raw["message_elements"])
        clean = q[0]
        target = effects(clean, q[1:5])
        per_history = dict(history=history, family=family, full_effect=target.tolist(), forecasts={})
        candidates = names[history]["source_labels"]
        correct_names = all(x["donor_symbol"] == x["donor_decoded"] for x in candidates)
        per_history["passive_source_hypotheses"] = candidates
        cohort = cohorts.setdefault(family, {})
        null = np.zeros_like(clean)
        forecasts = {m: effects(clean, q[4 * i + 1 : 4 * i + 5]) for i, m in enumerate(payloads)}
        forecasts.update(
            {f"direct_{k}": effects(null, np.array(v)) for k, v in raw.get("direct", {}).items()}
        )
        forecasts["zero"] = np.zeros_like(target)
        for i, (method, guess) in enumerate(forecasts.items()):
            score = cohort.setdefault(
                method,
                dict(
                    errors=[],
                    native=[],
                    maxima=[],
                    miss=0,
                    message_errors=np.zeros((4, 12, 2)) if method in payloads else None,
                    joints={str(t + 4): {f: Counter() for f in FLOORS} for t in (1, 2, 3)},
                    two_cuts={f: Counter() for f in FLOORS},
                ),
            )
            start = 4 * i
            e = tv(guess - target)
            score["errors"].append(e.mean((0, 2)))
            score["native"].append(e[:, :, 0].mean(0))
            score["maxima"].append(e.max().item())
            score["miss"] += int(e.max() > 1.5)
            if method in payloads:
                score["message_errors"] += msg[start : start + 4].sum(0)
            trace = dict(
                signed=guess.tolist(), max_error=float(e.max()), signed_error_by_cut=e.mean((0, 2)).tolist()
            )
            per_history["forecasts"][method] = trace
            for floor in FLOORS:
                decisions = []
                for t in (1, 2, 3):
                    allowed = [j for j in range(2, 6) if gate(target[j, t], mass, CONTRASTS[j], t, floor)]
                    good = accuracy(guess, target, allowed, t)
                    joint = len(allowed) >= 2
                    hit = joint and set(allowed) == set(good)
                    bucket = score["joints"][str(t + 4)][floor]
                    bucket.update(
                        eligible=int(joint),
                        recovered=int(hit),
                        order_eligible=int(5 in allowed),
                        order_recovered=int(5 in good),
                        both_sources_and_recovered=int(hit and correct_names),
                    )
                    decisions.append((joint, hit))
                score["two_cuts"][floor].update(
                    eligible=int(decisions[0][0] and decisions[-1][0]),
                    recovered=int(decisions[0][1] and decisions[-1][1]),
                )
        traces.append(per_history)
    return cohorts, traces


def report(cohorts):
    cleaned = {}
    for family, raw in cohorts.items():
        cleaned[family] = {}
        for name, r in raw.items():
            sq = r["message_errors"]
            relative = reference = None
            if sq is not None:
                signal = sq[..., 1].sum(-1)
                errors = sq[..., 0].sum(-1)
                relative = np.sqrt(errors / np.maximum(signal, 1.0e-12)).tolist()
                reference = np.sqrt(signal).tolist()
            cleaned[family][name] = dict(
                mean_signed_error_by_cut=np.mean(r["errors"], axis=0).tolist(),
                mean_native_error_by_cut=np.mean(r["native"], axis=0).tolist(),
                mean_worst_profile_error=float(np.mean(r["maxima"])),
                max_profile_error=max(r["maxima"]),
                profiles_exceeding_1_5=r["miss"],
                joints=r["joints"],
                two_cuts=r["two_cuts"],
                relative_message_l2_by_cut=relative,
                reference_message_l2_by_cut=reference,
            )
    return cleaned


def validation(root):
    import torch

    from inkling_open_loop import assignments
    from inkling_open_loop_fit import predict, predictors

    weights = torch.load(root / "model.pt", weights_only=True)
    data = [r for r in torch.load(root / "train.pt", weights_only=True) if r["role"] == "verify"]
    model = predictors(weights)
    directions = weights["coordinates"]["directions"]
    error = {}
    signal = torch.zeros((4, 2))
    for r in data:
        for lane, (family, index) in enumerate(r["labels"], 1):
            a = assignments(family, index)
            unknown = a.ne(0).any(1).cumsum(0).gt(0)[:, None] & a.eq(0)
            truth = (r["states"][lane] - r["states"][0]) * unknown[..., None]
            guesses = predict(r, family, index, weights, model)
            projection = torch.einsum("tbd,bdk->tbk", truth, directions)
            guesses["rank_oracle"] = torch.einsum("tbk,bdk->tbd", projection, directions)
            for k, value in guesses.items():
                error[k] = error.get(k, torch.zeros_like(signal)) + (truth - value).square().sum(-1)
            signal += truth.square().sum(-1)
    return {
        k: [
            [float((v[t, b] / signal[t, b]).sqrt()) if signal[t, b] > 1.0e-9 else None for b in range(2)]
            for t in range(4)
        ]
        for k, v in error.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root
    rows = read_cases(root / "test.jsonl")
    plan = json.loads((root / "frozen.json").read_text())
    if set(rows) != {(x["history"], f) for x in plan["plans"]["test"] for f in ("both", "crossed")}:
        raise ValueError("The frozen test cohort is incomplete")
    names = row_files(Path("results/inkling_writer_groups"), "test_nominations")
    raw, traces = scoring(rows, names)
    local = read_cases(root / "subcircuit_test.jsonl")
    matched = read_cases(root / "matched_subcircuit_test.jsonl")
    expected = {(x["history"], f) for x in plan["plans"]["test"][:12] for f in ("both", "crossed")}
    if set(local) != expected or set(matched) != expected:
        raise ValueError("A frozen subcircuit cohort is incomplete")
    local_scores, local_traces = scoring(local, names)
    same_layout, matched_traces = scoring(matched, names)
    result = dict(
        fit=json.loads((root / "fit.json").read_text()),
        protocols=report(raw),
        histories=len(plan["plans"]["test"]),
        programs=len(rows) * 4,
        identity_tv=max(r["identity"] for r in rows.values()),
        validation_relative_writer_l2=validation(root),
        subcircuit=report(local_scores),
        subcircuit_clean_writer_max_l2=max(max(r["clean_writer_control_l2"]) for r in local.values()),
        layout_matched_subcircuit=report(same_layout),
        matched_clean_writer_max_l2=max(max(r["clean_writer_control_l2"]) for r in matched.values()),
        matched_unknown_writer_max_l2=float(
            max(np.array(r["local_writer_l2"]).max() for r in matched.values())
        ),
    )
    (root / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    with (root / "verified_traces.jsonl").open("w") as file:
        for row in traces:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    with (root / "subcircuit_traces.jsonl").open("w") as file:
        for row in local_traces:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    with (root / "matched_subcircuit_traces.jsonl").open("w") as file:
        for row in matched_traces:
            file.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
