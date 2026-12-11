"""Score held-out omission risk, single-pass sufficiency, and verified writer edges."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from inkling_native_ledger_score import clean_belief, cosine, gate, row_files, tv

BUDGETS = (4, 8, 12, 18, 24, 30, 36)
EVENTS = [(t, j) for t in range(4) for j in range(3 + t)]
LANES = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))
FLOORS = (0.5, 1.5, 3.0, 5.0)


def budget_signatures(row):
    traces = np.array([row["learned"][str(b)] for b in BUDGETS])
    omitted = tv(traces - traces[-1]).max(axis=(1, 2, 3))
    recent = tv(traces - np.concatenate((np.zeros_like(traces[:1]), traces[:-1]))).max(axis=(1, 2, 3))
    return omitted, recent


def quantile(a, miscoverage):
    index = math.ceil((len(a) + 1) * (1 - miscoverage)) - 1
    return float(np.sort(a)[index]) if index < len(a) else math.inf


def stopping(calibrate, test):
    corrections = {}
    clusters = {}
    for word, row in calibrate.items():
        true, proxy = budget_signatures(row)
        corrections[word] = float(max(true[:-1] - proxy[:-1]))
        clusters.setdefault(word[:3], []).append(corrections[word])
    bounds = dict(
        history90=max(0.0, quantile(list(corrections.values()), 0.1)),
        prefix80=max(0.0, quantile([max(v) for v in clusters.values()], 0.2)),
        uncalibrated=0.0,
    )
    heldout = {w: budget_signatures(r) for w, r in test.items()}
    results, traces = {}, {w: {} for w in test}
    for threshold in (0.5, 1.5, 3.0):
        key = str(threshold)
        results[key] = {}
        for method, bound in bounds.items():
            stopped, risks, hindsight = [], [], []
            for word, (true, proxy) in heldout.items():
                eligible = np.flatnonzero(proxy[:-1] + bound <= threshold)
                i = int(eligible[0]) if len(eligible) else len(BUDGETS) - 1
                k, miss = BUDGETS[i], bool(true[i] > threshold)
                stopped.append(k)
                risks.append(miss)
                hindsight.append(BUDGETS[np.flatnonzero(true <= threshold)[0]])
                traces[word].setdefault(key, {})[method] = dict(
                    readers=k, residual_tv=float(true[i]), fail=miss
                )
            results[key][method] = dict(
                mean_readers=float(np.mean(stopped)),
                early_stops=sum(k < 36 for k in stopped),
                false_stops=sum(risks),
                mean_hindsight=float(np.mean(hindsight)),
                worst_tv=max(traces[w][key][method]["residual_tv"] for w in test),
            )
    fixed = {
        str(k): dict(
            mean_error=float(np.mean([true[i] for true, _ in heldout.values()])),
            misses={str(e): sum(int(true[i] > e) for true, _ in heldout.values()) for e in (0.5, 1.5, 3.0)},
        )
        for i, k in enumerate(BUDGETS)
    }
    return dict(
        correction={k: v if math.isfinite(v) else None for k, v in bounds.items()},
        histories=len(calibrate),
        prefixes=len(clusters),
        heldout=results,
        fixed=fixed,
        histories_with_increased_omission=sum(
            int(np.any(np.diff(true) > 0.5)) for true, _ in heldout.values()
        ),
    ), traces


def fits(guess, target):
    return bool(np.all(tv(guess - target) <= 0.5 * tv(target)))


def qualification(target, mass, t, floor):
    return [a for a in range(2, 6) if gate(target[a, t], mass, LANES[a], t, floor)]


def compare(test, names):
    labels = [f"causal{k}" for k in BUDGETS]
    controls = ["clean8", "random8", "pass1", "pass2", "pass3", "passes23"]
    outcomes = {floor: {m: Counter() for m in labels + controls} for floor in FLOORS}
    errors = {k: [] for k in labels + controls}
    naming = {
        k: dict(symbols=0, source_tv=[], state_tv=[], state_map=0)
        for k in next(iter(names.values()))["labels"]
    }
    events = {}
    for word, row in test.items():
        record = names[word]
        (t0, a), (t1, b) = [EVENTS[e] for e in record["pair"]]
        events[word] = dict(history=word, pair=record["pair"], hypotheses=record["labels"], effects={})
        for model, named in record["labels"].items():
            item = naming[model]
            for source, prediction in zip((a, b), named["events"], strict=True):
                item["symbols"] += int(prediction["source_symbol"] == word[source])
                item["source_tv"].append(
                    float(
                        tv(
                            np.array(prediction["source_reference_estimate"])
                            - clean_belief(word[: source + 1])
                        )
                    )
                )
            states = np.array(named["states"])
            item["state_tv"].extend(tv(states - record["exact"]).tolist())
            item["state_map"] += int((states.argmax(-1) == np.argmax(record["exact"], axis=-1)).sum())
            named["state_hypotheses"] = ["ABC"[i] for i in states.argmax(-1)]
        for method in labels + controls:
            learned = method.startswith("causal")
            if learned:
                target, guess = np.array(row["learned"]["36"]), np.array(row["learned"][method[6:]])
                mass = np.array(row["learned_mass"])
            else:
                target, guess = np.array(row["controls"]["full"]), np.array(row["controls"][method])
                mass = np.array(row["control_mass"])
            errors[method].append(tv(guess - target).max(axis=(0, 1)).tolist())
            events[word]["effects"][method] = dict(
                signed=guess.tolist(), target=target.tolist(), omission_max_by_channel=errors[method][-1]
            )
            for floor in FLOORS:
                bucket = outcomes[floor][method]
                jointly_good = qualification(target, mass, t1, floor)
                strict = len(jointly_good) == 4
                numerical = all(fits(guess[c, t1], target[c, t1]) for c in jointly_good)
                later = qualification(target, mass, target.shape[1] - 1, floor)
                local = gate(target[0, t0], mass, LANES[0], t0, floor) and gate(
                    target[1, t1], mass, LANES[1], t1, floor
                )
                bucket["eligible"] += int(len(jointly_good) >= 2)
                bucket["numeric"] += int(len(jointly_good) >= 2 and numerical)
                bucket["eligible_strict"] += int(strict)
                bucket["numeric_strict"] += int(strict and numerical)
                bucket["order_eligible"] += int(5 in jointly_good)
                bucket["order_pass"] += int(5 in jointly_good and fits(guess[5, t1], target[5, t1]))
                bucket["later_eligible"] += int(len(later) >= 2)
                bucket["later_pass"] += int(
                    len(later) >= 2 and all(fits(guess[c, -1], target[c, -1]) for c in later)
                )
                if method in record["labels"]:
                    symbols = [e["source_symbol"] for e in record["labels"][method]["events"]]
                    bucket["named_numeric"] += int(
                        len(jointly_good) >= 2 and numerical and local and symbols == [word[a], word[b]]
                    )
    naming = {
        k: dict(
            symbols=r["symbols"],
            attempted=len(test) * 2,
            source_tv=float(np.mean(r["source_tv"])),
            state_tv=float(np.mean(r["state_tv"])),
            state_map=r["state_map"],
            states_attempted=len(test) * 4,
        )
        for k, r in naming.items()
    }
    return dict(
        joint=outcomes,
        mean_maximum_omission={k: np.mean(v, axis=0).tolist() for k, v in errors.items()},
        naming=naming,
        identity_tv=max(max(r["identity_tv"], r["controls_identity_tv"]) for r in test.values()),
        cross_packet_tv=max(
            float(tv(np.array(r["fit_clean"]) - r["control_clean"]).max()) for r in test.values()
        ),
    ), events


def compare_depth(test, one_pass, names):
    native_gap, native_one, native_three, read_only, execution = [], [], [], [], []
    mass_one, mass_three = [], []
    for word, row in one_pass.items():
        three = test[word]
        d1, d3 = np.array(row["native"]), np.array(three["control_clean"])[:, 0]
        exact = 0.26 + 0.22 * np.array(names[word]["exact"])
        native_gap.extend(tv(d1 - d3).tolist())
        native_one.extend(tv(d1 - exact).tolist())
        native_three.extend(tv(d3 - exact).tolist())
        mass_one.extend(row["mass"][0])
        mass_three.extend(three["control_mass"][0])
        full = np.array(three["controls"]["full"])[:, :, 0]
        read_only.append(float(tv(np.array(three["controls"]["pass1"])[:, :, 0] - full).max()))
        execution.append(float(tv(np.array(row["delta"])[0, :, :, 0] - full).max()))
    return dict(
        histories=len(one_pass),
        clean_native_gap=float(np.mean(native_gap)),
        one_pass_native_error_to_exact=float(np.mean(native_one)),
        three_pass_native_error_to_exact=float(np.mean(native_three)),
        within_three_first_pass_worst_native_error=float(np.mean(read_only)),
        real_one_pass_worst_native_error=float(np.mean(execution)),
        actual_one_pass_under_1_5=sum(e <= 1.5 for e in execution),
        one_pass_candidate_mass=float(np.mean(mass_one)),
        three_pass_candidate_mass=float(np.mean(mass_three)),
    )


def direct_score(rows, names, traces):
    results = {}
    methods = [f"{name}{k}" for name in ("direct", "causal") for k in (8, 18, 30)]
    for w, record in rows.items():
        t = max(EVENTS[i][0] for i in names[w]["pair"])
        mass = np.array(record["mass"])
        full = np.array(record["effect"]["full"])
        audits = traces[w]["matched_rank_comparison"] = {}
        for name in methods:
            estimate = np.array(record["effect"][name])
            errors = tv(estimate - full)
            audits[name] = dict(
                signed=estimate.tolist(), target=full.tolist(), worst_omission=float(errors.max())
            )
            stats = results.setdefault(name, dict(errors=[], floors={floor: Counter() for floor in FLOORS}))
            stats["errors"].append(float(errors.max()))
            for floor, counts in stats["floors"].items():
                events = qualification(full, mass, t, floor)
                counts["eligible"] += int(len(events) >= 2)
                counts["joint"] += int(
                    len(events) >= 2 and all(fits(estimate[e, t], full[e, t]) for e in events)
                )
                counts["order_eligible"] += int(5 in events)
                counts["order_pass"] += int(5 in events and fits(estimate[5, t], full[5, t]))
    return {
        name: dict(mean_worst_omission=float(np.mean(s["errors"])), floors=s["floors"])
        for name, s in results.items()
    }


def edges(root, traces):
    attempts = [json.loads(x) for x in (root / "edge_nominations.jsonl").read_text().splitlines()]
    observed = [json.loads(x) for x in (root / "edge_audits.jsonl").read_text().splitlines()]
    results = {st: Counter() for st in (1, 2)}
    for a in attempts:
        results[a["sender"]]["planned"] += 1
    for a in observed:
        bucket = results[a["sender"]]
        bucket["audited"] += 1
        t = a["update"] - 4
        changes = {k: np.array(v["signed_forecast"]) for k, v in a["changes"].items()}
        packet = {k: np.array(v["packet"]) for k, v in a["changes"].items()}
        local = a["reader_verified"]
        control = max(tv(changes["duplicate"][t]).max(), tv(changes["sham"][t]).max())
        direct, restored = changes["wire"][t], changes["restore"][t]
        endpoint = bool(
            local
            and min(np.array(a["vocabulary_mass"])[[0, 2, 3, 4], t]) >= 0.35
            and min(tv(direct).min(), tv(restored).min()) >= max(0.5, 3 * control)
            and all(cosine(x, y) >= 0.7 for x, y in zip(direct, restored, strict=True))
        )
        sender = np.array(a["states"]["donor"]) - np.array(a["states"]["recipient"])
        symbolic = np.array(a["reference"]["donor"]) - np.array(a["reference"]["recipient"])
        null_effect = tv(changes["null"][t])
        null_chart = tv(np.array(a["states"]["null"]) - a["states"]["recipient"])
        semantic = bool(
            endpoint
            and a["source_hypothesis"] == a["actual_source"]
            and min(tv(sender)) >= 1.5
            and tv(symbolic) >= 1.5
            and all(cosine(x, symbolic) >= 0.7 for x in sender)
            and all(cosine(x, y) >= 0.7 for x, y in zip(sender, direct[1:], strict=True))
            and np.all(null_effect <= 0.5 * tv(direct))
        )
        fiber = np.array(a["states"]["fiber"]) - np.array(a["states"]["recipient"])
        close = bool(
            max(tv(fiber)) <= 2 and tv(np.array(a["reference"]["fiber"]) - a["reference"]["recipient"]) <= 2
        )
        material = bool(
            np.linalg.norm(packet["fiber"]) > a["local_floor"]
            and tv(changes["fiber"][t, 0]) >= max(0.5, 3 * control)
        )
        bucket["verified_reader_edges"] += int(local)
        bucket["verified_endpoint_edges"] += int(endpoint)
        bucket["qualified_semantic_edges"] += int(semantic)
        bucket["matched_belief"] += int(close)
        bucket["matched_belief_with_material_fiber_effect"] += int(close and material)
        bucket["probe_null_with_material_native_effect"] += int(
            max(null_chart) <= 0.1
            and null_effect[0] >= max(0.5, 3 * control)
            and np.linalg.norm(packet["null"]) > a["local_floor"]
        )
        if local:
            traces[a["history"]].setdefault("verified_writer_edges", []).append(
                dict(
                    **a,
                    endpoint_verified=endpoint,
                    semantic_verified=semantic,
                    source_symbol_verified=a["source_hypothesis"] == a["actual_source"],
                    matched_belief=close,
                    matched_belief_effect=bool(close and material),
                )
            )
    chain = row_files(root, "chain_audits")
    verified = 0
    endpoint = 0
    for word, a in chain.items():
        if not a["chain_verified"]:
            continue
        verified += 1
        t = a["update"] - 4
        direct = np.array(a["changes"]["wire"]["signed_forecast"])[t]
        restored = np.array(a["changes"]["restore"]["signed_forecast"])[t]
        control = max(
            float(tv(np.array(a["changes"][k]["signed_forecast"])[t]).max()) for k in ("duplicate", "sham")
        )
        downstream = bool(
            min(np.array(a["vocabulary_mass"])[[0, 2, 3, 4], t]) >= 0.35
            and min(tv(direct).min(), tv(restored).min()) >= max(0.5, 3 * control)
            and all(cosine(x, y) >= 0.7 for x, y in zip(direct, restored, strict=True))
        )
        endpoint += int(downstream)
        traces[word]["verified_pass_chain"] = dict(**a, endpoint_verified=downstream,
                                                  source_symbol_verified=a["source_hypothesis"] == word[a["source_position"] - 1])
    return dict(
        adjacent_passes=results, chain=dict(audited=len(chain), verified=verified, endpoint_verified=endpoint)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root
    frozen = json.loads((root / "frozen.json").read_text())
    calibrate, test, names, one = [
        row_files(root, k) for k in ("calibrate", "test", "test_nominations", "depth_one")
    ]
    for label, rows in (("calibrate", calibrate), ("test", test), ("test", names)):
        if set(rows) != set(frozen["histories"][label]):
            raise ValueError(f"Incomplete {label} cohort")
    if set(one) != set(frozen["histories"]["test"][:12]):
        raise ValueError("Incomplete depth-one cohort")
    summary, traces = compare(test, names)
    summary["stopping"], policies = stopping(calibrate, test)
    for word, row in traces.items():
        row["stopping"] = policies[word]
    summary["depth_one"] = compare_depth(test, one, names)
    summary["edge_initial_restore"] = edges(root, {w: {} for w in traces})
    matched_root = root / "matched_edges"
    summary["edges"] = edges(matched_root, traces)
    keys = ("history", "sender", "receiver", "update", "source_position", "donor", "matched_donor")

    def committed(path):
        rows = (json.loads(line) for line in path.read_text().splitlines())
        return {tuple(json.dumps(row[k]) for k in keys) for row in rows if row["attempted"]}

    first = committed(root / "edge_nominations.jsonl")
    matched = committed(matched_root / "edge_nominations.jsonl")
    summary["matched_edge_nomination_agreement"] = dict(
        same=len(first & matched), initial=len(first), matched=len(matched)
    )
    direct = row_files(root, "direct_test")
    if set(direct) != set(test):
        raise ValueError("Incomplete same-packet rank comparison")
    summary["matched_rank_comparison"] = direct_score(direct, names, traces)
    import torch

    training = json.loads((root / "fit.json").read_text())
    held = set(training["surrogate_check_prefixes"])
    checks = [
        r["effect"]
        for stem in ("training", "training_singletons")
        for r in torch.load(root / f"{stem}.pt", weights_only=True)
        if r["history"][:3] in held
    ]
    summary["response_model"] = dict(
        **training, blind_zero_effect_tv=float(torch.cat(checks).abs().sum(-1).mean() * 50)
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (root / "verified_traces.jsonl").open("w") as sink:
        for row in traces.values():
            sink.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
