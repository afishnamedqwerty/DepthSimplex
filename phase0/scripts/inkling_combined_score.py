"""Summarize the same-event replay and the paired chart-preserving writer diagnostic."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inkling_cache_state_score import BASE, EVENTS, STEPS
from inkling_native_ledger_score import discovery, gate, ordered, tv


def journal(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


def checked_history_map(rows):
    result = {row["history"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate histories")
    return result


def labels(reference, floor):
    target = np.asarray(reference["target"])
    mass = np.stack((reference["mass"], reference["baseline_mass"]), axis=1)
    qualifying, delayed = [], []
    for i, (cut, _) in enumerate(EVENTS):
        a, b = 2 * i, 2 * i + 1
        local = [gate(target[j, cut], mass[j], (0, 1), cut, floor) for j in (a, b)]
        native = tv(target[[a, b], cut, 0])
        winner = int(np.argmax(native))
        qualifying.append(any(local))
        delayed.append(bool(
            cut < STEPS - 1 and local[winner] and native[winner] >= 1.25 * native[1 - winner]
            and native[winner] - native[1 - winner] >= 0.5
            and gate(target[a + winner, -1], mass[a + winner], (0, 1), STEPS - 1, floor)
        ))
    return np.asarray(qualifying), np.asarray(delayed)


def rankings(reference, nominations):
    if set(reference) != set(nominations):
        raise ValueError("Exhaustive reference and clean nominations must cover the same histories")
    methods = set.intersection(*(set(r["scores"]) for r in nominations.values()))
    random = np.random.default_rng(12871)
    result = {}
    for cutoff in (0.5, 1.5):
        counters = {key: Counter() for key in sorted(methods | {"random"})}
        by_prefix = {}
        for word, row in nominations.items():
            local, delayed = labels(reference[word], cutoff)
            grouped = by_prefix.setdefault(word[:BASE], Counter())
            grouped["eligible"] += int(local.sum())
            scores = {key: np.asarray(row["scores"][key]).reshape(-1, 2).max(1) for key in methods}
            scores["random"] = random.random(len(EVENTS))
            for key, rank_scores in scores.items():
                ranks = ordered(rank_scores)
                hit, ap = discovery(ranks, local)
                counts = counters[key]
                counts.update(hits=hit, local=int(local.sum()), delayed=int(delayed.sum()),
                              nominated_delayed=int(delayed[ranks[:5]].sum()), top_one=int(local[ranks[0]]))
                if ap is not None:
                    counts.update(ap_sum=ap, ap_histories=1)
                grouped[key] += hit
        keys = sorted(by_prefix)
        draws = np.random.default_rng(35093).integers(len(keys), size=(20000, len(keys)))
        group_sizes = np.asarray([by_prefix[p]["eligible"] for p in keys])
        denominator = group_sizes[draws].sum(1)
        result[str(cutoff)] = {}
        for key, counts in counters.items():
            avg = float(counts.pop("ap_sum", 0) / counts["ap_histories"]) if counts["ap_histories"] else None
            differences = np.asarray([by_prefix[p][key] - by_prefix[p]["projection"] for p in keys])
            differences = differences[draws].sum(1)[denominator > 0]
            delta = differences / denominator[denominator > 0]
            result[str(cutoff)][key] = {
                **dict(counts), "map": avg,
                "recall_difference_from_projection_group_bootstrap_95": np.quantile(delta, [0.025, 0.975]).tolist()
                if np.count_nonzero(group_sizes) >= 2 and len(delta) else None,
            }
    return result


def write_strength_strata(reference, nominations, actual):
    groups = {}
    for word in nominations:
        groups.setdefault(word[:BASE], []).append(word)
    strong = {min(words, key=lambda w: (-max(nominations[w]["scores"]["local_write"]), w))
              for words in groups.values()}
    return {
        name: dict(
            histories=len(histories),
            verified_joints=sum(c["verified_joint"] for packet in actual if packet["history"] in histories
                                for c in packet["verdicts"]),
            qualification={
                str(floor): dict(zip(("local", "distinguishable_delayed"), np.sum([
                    [int(flag.sum()) for flag in labels(reference[word], floor)] for word in histories
                ], axis=0).tolist(), strict=True))
                for floor in (0.5, 1.5)
            },
        )
        for name, histories in (("stronger_within_prefix", strong), ("other", set(nominations) - strong))
    }


def replay(root, nominations_path):
    protocol = json.loads((root / "protocol.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    actual = journal(root / "verification.jsonl")
    committed = journal(root / "predictions.jsonl")
    key = lambda row: (row["history"], row["cut"], tuple(tuple(c) for c in row["candidates"]))
    if [key(row) for row in actual] != [key(row) for row in committed]:
        raise ValueError("Committed and independently measured packets differ")
    fields = ("no_op_tv", "signed_error_tv", "full_vocab_error_tv", "installation_error_tv", "restoration_residual_tv")
    controls = {name: max((float(np.max(row[name])) for row in actual if name in row), default=None)
                for name in fields}
    controls.update(
        writer_max_abs=max(max(float(np.max(x)) for x in row["writer_max_abs"].values()) for row in actual),
        message_max_abs=max(max(float(np.max(x["error_max_abs"])) for x in row["message_fidelity"].values())
                            for row in actual),
        mix_reconstruction_max_abs=max(max(row["mix_reconstruction_max_abs"].values()) for row in actual),
    )
    stages = Counter()
    joint_rows = []
    arms = []
    for row in actual:
        stages.update(nominations=len(row["verdicts"]), independently_edited_lanes=len(row["candidates"]),
                      mediation_packets=int("route_only" in row))
        for claim in row["verdicts"]:
            local = claim["qualifying_local"]
            resolved = claim["distinguishable"]
            delayed = resolved and claim["qualifying_delayed"]
            stages.update(local=int(local), names_on_local=int(local and claim["literal_symbol_correct"]),
                          distinguishable=int(resolved), resolved_delayed=int(delayed),
                          joint=int(claim["verified_joint"]))
            if delayed:
                cut = claim.get("cut", row["cut"])
                joint_rows.append(dict(history=row["history"], observation=BASE + cut + 1,
                                       source_position=claim["source"] + 1, **claim))
        for i, (cut, _, _) in enumerate(row["candidates"] if "route_only" in row else ()):
            target = np.asarray(row["target"])[i, cut]
            mass = np.asarray([row["mass"][i], row["baseline_mass"][i]])
            if gate(target, mass, (0, 1), cut, 0.5):
                arms.append({name: float(tv(np.asarray(row[name])[i, cut, 0]))
                             for name in ("target", "route_only", "content_only", "route_content_interaction")})
    if stages["joint"] != summary["verified_joints"] or stages["nominations"] != summary["nominations"]:
        raise ValueError("Summary counts do not match the individual claims")
    reference = checked_history_map(journal(root / "reference_all.jsonl"))
    controls["exhaustive_no_op_tv"] = max(row["identity"] for row in reference.values())
    if controls["exhaustive_no_op_tv"] > protocol["no_op_tv"]:
        raise ValueError("The exhaustive audit exceeded its precommitted no-op tolerance")
    nominations = checked_history_map(journal(nominations_path or root / "nominations.jsonl"))
    differences = Counter()
    max_layout_error = 0.0
    for row in actual:
        ref = reference[row["history"]]
        local, delayed = labels(ref, 0.5)
        for claim in row["verdicts"]:
            idx = EVENTS.index((claim.get("cut", row["cut"]), claim["source"]))
            differences.update(
                local_gate_disagrees=int(bool(local[idx]) != claim["qualifying_local"]),
                verified_matches_delayed_gate=int(delayed[idx] and claim["verified_joint"]),
            )
        for i, (cut, source, recipe) in enumerate(row["candidates"]):
            idx = 2 * EVENTS.index((cut, source)) + int(recipe == "exclude")
            error = float(tv(np.asarray(row["target"][i]) - ref["target"][idx]).max())
            differences["lanes_over_0.05_tv"] += int(error > 0.05)
            max_layout_error = max(max_layout_error, error)
    mix = {name: float(np.median([r[name] for r in arms])) for name in arms[0]} if arms else {}
    strata = write_strength_strata(reference, nominations, actual) if not protocol["archived_nominations"] else None
    return dict(protocol=protocol, summary=summary, packets=len(actual), max_errors=controls,
                stage_counts=dict(stages), delayed_rows=joint_rows,
                nominated_vs_exhaustive=dict(differences, max_tv=max_layout_error),
                clean_write_strata=strata,
                median_local_native_mix_tv=mix, qualified_local_mix_lanes=len(arms),
                ranking=rankings(reference, nominations))


def matched_geometry(path, previous_path):
    current = checked_history_map(journal(path))
    previous = checked_history_map(journal(previous_path))
    if set(current) != set(previous):
        raise ValueError("Historical paired geometry cohort changed")
    slots = np.array(((1, 0), (0, 1), (1, 1), (1, 1)), dtype=bool)[:, None, :, None]
    by_history = []
    arms = []
    for word, entry in current.items():
        shot = entry["geometry"]
        old = previous[word]["geometry"]
        core = shot["control_plane"]
        chart = tv(np.asarray(shot["writer_chart_moves"]["fiber"]))
        native = tv(np.asarray(shot["groups"]["fiber"])[:, :, 0])
        labels_by_lane = [tuple(label) for label in core["lanes"]]
        reader_moves = np.abs(np.asarray(core["writer_score_delta"]))
        loop_rows = [n for n, name in enumerate(core["reader_ids"]) if name.startswith("message_input:")]
        depth_rows = [n for n, name in enumerate(core["reader_ids"]) if not name.startswith("message_input:")]
        row = dict(
            history=word, no_op_tv=shot["identity"], reader_rows=len(core["reader_ids"]),
            reconstruction_error=core["mix_reconstruction_max_abs"],
            chart_drift=float(chart[np.broadcast_to(slots, chart.shape)].max()),
            native_max=float(native.max()),
            historical_profile_diff_max=float(tv(np.asarray(shot["groups"]["fiber"]) - old["groups"]["fiber"]).max()),
        )
        by_history.append(row)
        for recipe, mix in core["fiber_mix"].items():
            lane = labels_by_lane.index(("fiber", recipe))
            output = {k: np.asarray(y)[:, 0] for k, y in mix.items()}
            cut = int(np.argmax(tv(output["full"])))
            target = output["full"][cut]
            changes = [
                (meta["selected"][0], meta["selected"][lane])
                for data in core["receiver"].values() for site, meta in data.items()
                if ".mlp.gate:" in site
            ]
            arms.append(dict(
                history=word, recipe=recipe, largest_native_cut=BASE + cut + 1,
                native_tv=float(tv(target)),
                route_only_tv=float(tv(output["route_only"][cut])),
                payload_only_tv=float(tv(output["payload_only"][cut])),
                interaction_tv=float(tv(output["interaction"][cut])),
                route_error_tv=float(tv(output["route_only"][cut] - target)),
                payload_error_tv=float(tv(output["payload_only"][cut] - target)),
                joint_install_error_tv=float(tv(np.asarray(mix["joint_install"]) - np.asarray(mix["full"])).max()),
                restoration_error_tv=float(tv(np.asarray(mix["restored"])).max()),
                beta_max=max(float(np.abs(np.asarray(data[site]["beta"])[lane] -
                                          np.asarray(data[site]["beta"])[0]).max())
                             for data in core["receiver"].values() for site in data if site.startswith("pass2_message:")),
                max_reader_score_depth=float(reader_moves[lane, :, depth_rows].max()),
                max_reader_score_loop=float(reader_moves[lane, :, loop_rows].max()),
                router_set_changes=sum(set(base) != set(edited) for base, edited in changes),
                router_calls=len(changes),
            ))
    eligible = [r for r in arms if r["native_tv"] >= 0.5]
    better = sum(r["payload_error_tv"] < r["route_error_tv"] for r in eligible)
    quantities = ("native_tv", "route_only_tv", "payload_only_tv", "interaction_tv", "route_error_tv",
                  "payload_error_tv", "beta_max", "max_reader_score_depth", "max_reader_score_loop",
                  "router_set_changes")
    return dict(
        histories=len(by_history), histories_native_at_least_one=sum(r["native_max"] >= 1 for r in by_history),
        mean_worst_chart_drift=float(np.mean([r["chart_drift"] for r in by_history])),
        max_historical_profile_difference=max(r["historical_profile_diff_max"] for r in by_history),
        max_noop_tv=max(r["no_op_tv"] for r in by_history),
        max_message_reconstruction_error=max(r["reconstruction_error"] for r in by_history),
        max_joint_install_tv=max(r["joint_install_error_tv"] for r in arms),
        max_restoration_tv=max(r["restoration_error_tv"] for r in arms),
        mixture_arms=len(arms), mix_native_at_least_half=len(eligible), payload_closer_than_routing=better,
        medians={k: float(np.median([r[k] for r in eligible])) for k in quantities} if eligible else {},
        packets=by_history, mixtures=arms,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archived", type=Path)
    p.add_argument("--canonical", type=Path)
    p.add_argument("--fresh", type=Path)
    p.add_argument("--control-followup", type=Path)
    p.add_argument("--writer", type=Path)
    a = p.parse_args()
    report = {}
    for name, directory in (("archived", a.archived), ("canonical", a.canonical)):
        if directory is None:
            continue
        report[name] = replay(directory, Path("results/inkling_cache_state/event_commits.jsonl"))
        old = checked_history_map(journal(Path("results/inkling_cache_state/event_test.jsonl")))
        current = checked_history_map(journal(directory / "reference_all.jsonl"))
        if set(old) != set(current):
            raise ValueError("The archived rerun changed the original held-out cohort")
        report[name]["max_exhaustive_signed_error_vs_dec5_tv"] = max(
            float(np.max(tv(np.asarray(row["target"]) - np.asarray(old[word]["target"]))))
            for word, row in current.items()
        )
    if a.fresh:
        report["fresh"] = replay(a.fresh, None)
    if a.control_followup:
        if not a.fresh:
            p.error("--control-followup requires the original --fresh run")
        source = a.fresh / "control_followup_input.jsonl"
        followup = replay(a.control_followup, source)
        original = {(row["history"], row["cut"]): row for row in journal(a.fresh / "predictions.jsonl")}
        repeated = journal(a.control_followup / "predictions.jsonl")
        common = [(row, original[(row["history"], row["cut"])]) for row in repeated
                  if (row["history"], row["cut"]) in original]
        if not common or any(row["candidates"] != old["candidates"] for row, old in common):
            raise ValueError("Control follow-up changed the canonical physical candidate lanes")
        followup["max_signed_error_vs_precommitted_fresh_forecast_tv"] = max(
            float(tv(np.asarray(row["target"]) - old["target"]).max()) for row, old in common
        )
        followup["common_packets_with_precommitted_fresh_forecasts"] = len(common)
        report["control_followup"] = followup
    if a.writer:
        report["matched_geometry"] = matched_geometry(
            a.writer / "matched_geometry_readers.jsonl", a.writer / "matched_geometry.jsonl",
        )
    if not report:
        p.error("Specify at least one completed experiment")
    with a.out.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
