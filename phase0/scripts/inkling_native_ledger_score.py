"""Measure clean event discovery, causal completeness, and matched written coverage."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from phase0.processes.mess3 import Process


BASE = 3
PROCESS = Process("single", [(0.15, 0.6)], [1], 8)
CHANNELS = ("native", "posterior_fit", "posterior_verify")
CONTRASTS = {
    "both_vs_clean": (3, 0),
    "second_given_first": (3, 1),
    "first_given_second": (3, 2),
    "order": (3, 4),
}
MASK_STARTS = {"learned": 1, "random": 5, "complement": 9}
NUMBER = r"(?:0?\.\d+|[01](?:\.\d+)?)"


def tv(x):
    return 50 * np.abs(x).sum(-1)


def cosine(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def clean_belief(word, omitted=None):
    belief = PROCESS.b0.copy()
    for i, c in enumerate(word):
        op = PROCESS.T.sum(0) if i == omitted else PROCESS.T["ABC".index(c)]
        belief = belief @ op
        belief /= belief.sum()
    return belief


def project_simplex(x):
    ordered = -np.sort(-x, axis=-1)
    cuts = (ordered.cumsum(-1) - 1) / np.arange(1, x.shape[-1] + 1)
    radius = cuts.max(axis=-1, keepdims=True)
    return np.maximum(x - radius, 0)


def packet(raw):
    q = np.concatenate([np.array(raw["native"])[None], np.array(raw["post"])], axis=0)
    return np.moveaxis(q, 0, 2), np.asarray(raw["mass"])


def lift(q, pair, cut):
    a, b = pair
    return q[a, cut] - q[b, cut]


def gate(delta, mass, pair, cut, floor):
    return bool(
        np.all(tv(delta) >= floor)
        and min(mass[list(pair), cut]) >= 0.35
        and cosine(delta[1], delta[2]) >= 0.7
        and tv(delta[1] - delta[2]) <= 4
    )


def ordered(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def discovery(ranks, labels, k=5):
    hits = labels[ranks].astype(int)
    n = int(hits.sum())
    ap = float((hits * np.cumsum(hits) / np.arange(1, len(hits) + 1)).sum() / n) if n else None
    return int(hits[:k].sum()), ap


def row_files(root, stem):
    path = root / f"{stem}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_history = {r["history"]: r for r in rows}
    if len(by_history) != len(rows):
        raise ValueError(f"Duplicate histories in {path}")
    return by_history


def order_effects(measured, forecast, cut, floor, pair_found, source_correct):
    q, mass = measured
    f, _ = forecast
    comparisons = {}
    for name, pair in CONTRASTS.items():
        true = lift(q, pair, cut)
        eligible = gate(true, mass, pair, cut, floor)
        cross_packet_drift = tv(q[0, cut] - f[0, cut])
        tests = {}
        for mask, start in MASK_STARTS.items():
            lanes = tuple(start + lane - 1 if lane else 0 for lane in pair)
            guess = lift(f, lanes, cut)
            error = tv(guess - true)
            tests[mask] = dict(
                effect=guess.tolist(), error=error.tolist(), passes=bool(np.all(error <= tv(true) * 0.5))
            )
        comparisons[name] = dict(
            eligible=eligible,
            effect=true.tolist(),
            tv=tv(true).tolist(),
            masks=tests,
            above_twice_identity_drift=bool(np.all(tv(true) > 2 * cross_packet_drift)),
        )
    substantial = [r for r in comparisons.values() if r["eligible"]]
    numeric = {
        k: len(substantial) >= 2 and all(r["masks"][k]["passes"] for r in substantial) for k in MASK_STARTS
    }
    return dict(
        comparisons=comparisons,
        qualified=len(substantial),
        pair_locally_found=pair_found,
        both_sources_correct=source_correct,
        numeric=numeric,
        complete={k: v and pair_found and source_correct for k, v in numeric.items()},
        strict_complete={
            k: v and pair_found and source_correct and len(substantial) == len(CONTRASTS)
            for k, v in numeric.items()
        },
    )


def evaluate_history(row, target, prediction, events, floors):
    w = row["history"]
    q, mass = measured = packet(target)
    f, _ = forecast = packet(prediction)
    ledger, single_deltas, symbolic_deltas = [], [], []
    for i, (t, j) in enumerate(events):
        obs = BASE + t + 1
        r = row["ledger"][i]
        if (r["update"], r["source_position"]) != (obs, j + 1):
            raise ValueError("Unexpected reader ledger ordering")
        symbol = w[j]
        source_ref = clean_belief(w[: j + 1])
        removal = q[5 + i] - q[0]
        delta = removal[t]
        symbolic = clean_belief(w[:obs], j) - clean_belief(w[:obs])
        single_deltas.append(delta)
        symbolic_deltas.append(symbolic)
        ledger.append(
            {
                **r,
                "true_source_symbol": symbol,
                "source_symbol_correct": r["source_symbol"] == symbol,
                "source_belief_tv": float(tv(r["source_reference_estimate"] - source_ref)),
                "true_source_belief": source_ref.tolist(),
                "physical_effect": removal.tolist(),
                "local_effect_tv": tv(delta).tolist(),
                "analytic_emission_omission": symbolic.tolist(),
                "analytic_vs_posterior_cosine": [cosine(symbolic, d) for d in delta[1:]],
                "qualified": {str(k): gate(delta, mass, (5 + i, 0), t, k) for k in floors},
            }
        )
    pair = row["pairs"]["masked"]
    second_cut = max(events[i][0] for i in pair)
    symbols_correct = all(ledger[i]["source_symbol_correct"] for i in pair)
    joint = {}
    for floor in floors:
        key = str(floor)
        found = all(ledger[i]["qualified"][key] for i in pair)
        joint[key] = {
            cut_name: order_effects(measured, forecast, cut, floor, found, symbols_correct)
            for cut_name, cut in (("second_update", second_cut), ("end", len(q[0]) - 1))
        }
    return dict(
        history=w,
        nominated_pair=pair,
        scores=row["scores"],
        pairs=row["pairs"],
        decoded_belief=row["belief_masked"],
        pass_beliefs=row["belief_by_pass"],
        verifier=row["verifier"],
        exact=row["exact"],
        clean_native=row["clean"],
        ledger=ledger,
        joint=joint,
        single_deltas=np.array(single_deltas).tolist(),
        symbolic_deltas=np.array(symbolic_deltas).tolist(),
        clean_mass=mass[0].tolist(),
        within_packet_identity_max_tv=float(max(tv(q[0] - q[-1]).max(), tv(f[0] - f[-1]).max())),
        cross_packet_identity_max_tv=float(tv(q[0] - f[0]).max()),
        clean_capture_native_difference_tv=tv(np.array(row["clean"]) - q[0, :, 0]).tolist(),
    )


def parse_claims(text):
    posterior, reads = {}, {}
    for step in (6, 7):
        prefix = rf"(?<!\w)STEP\s*{step}\b[\s*:=\[(]*"
        triple = rf"(?:A\s*[:=]\s*)?({NUMBER})\s*,\s*(?:B\s*[:=]\s*)?({NUMBER})\s*,\s*(?:C\s*[:=]\s*)?({NUMBER})(?![\d.])"
        for match in re.finditer(prefix + triple, text or "", re.IGNORECASE):
            values = np.array(match.groups(), dtype=float)
            if abs(values.sum() - 1) <= 0.025:
                posterior[step] = values / values.sum()
        hits = re.findall(
            rf"(?<!\w)READ\s*{step}\b[\s*:=]*(?:position\s*)?([1-{step - 1}])(?!\d)",
            text or "",
            re.IGNORECASE,
        )
        if hits:
            reads[step] = int(hits[-1])
    return posterior, reads


def matched(traces, written, floor):
    attempted, belief_claims, reader_claims, steps, written_errors, same_case_masked = [], [], [], [], [], []
    for w, output in written.items():
        row = traces[w]
        p_thought, r_thought = parse_claims(output.get("thought") or output["raw"])
        p_final, r_final = parse_claims(output.get("answer"))
        posterior, reads = p_thought | p_final, r_thought | r_final
        attempted.append(
            dict(
                history=w,
                terminated=output["terminated"],
                tokens=output["token_count"],
                posterior_claims=len(posterior),
                read_claims=len(reads),
            )
        )
        for update in (6, 7):
            exact = np.array(row["exact"][update - BASE - 1])
            estimate = np.array(row["decoded_belief"][update - BASE - 1])
            err = float(tv(estimate - exact))
            candidates = [(i, r) for i, r in enumerate(row["ledger"]) if r["update"] == update]
            analytic = max(candidates, key=lambda p: tv(np.array(p[1]["analytic_emission_omission"])))[1]
            masked = max(candidates, key=lambda p: row["scores"]["masked"][p[0]])[1]
            eligible = [r for _, r in candidates if r["qualified"][str(floor)]]
            native = max(eligible, key=lambda r: r["local_effect_tv"][0], default=None)
            claim, read = posterior.get(update), reads.get(update)
            if claim is not None:
                written_errors.append(float(tv(claim - exact)))
                same_case_masked.append(err)
            if read is not None:
                reader_claims.append(read)
            belief_claims.append(err)
            steps.append(
                dict(
                    history=w,
                    update=update,
                    exact=exact.tolist(),
                    masked_tv=err,
                    written=claim.tolist() if claim is not None else None,
                    written_tv=float(tv(claim - exact)) if claim is not None else None,
                    written_read=read,
                    masked_read=masked["source_position"],
                    analytic_read=analytic["source_position"],
                    verified_read=native["source_position"] if native else None,
                )
            )
    acc = {
        f"{method}_vs_{target}": dict(
            eligible=sum(r[method] is not None and r[target] is not None for r in steps),
            correct=sum(
                r[method] == r[target] for r in steps if r[method] is not None and r[target] is not None
            ),
        )
        for method in ("written_read", "masked_read")
        for target in ("analytic_read", "verified_read")
    }
    return dict(
        histories=len(attempted),
        attempts=len(steps),
        written_complete=sum(r["terminated"] for r in attempted),
        written_beliefs=len(written_errors),
        written_reads=len(reader_claims),
        written_belief_tv=average(written_errors),
        masked_belief_tv=average(belief_claims),
        tv_threshold_counts={
            p: dict(written=sum(v <= p for v in written_errors), masked=sum(v <= p for v in belief_claims))
            for p in (5, 10)
        },
        masked_belief_tv_same_parsed_cases=average(same_case_masked),
        accuracy=acc,
        completions=attempted,
        steps=steps,
    )


def average(a):
    return float(np.mean(a)) if len(a) else None


def aggregate(traces, frozen):
    rows = list(traces.values())
    floors = frozen["floors"]
    base = np.array([r["exact"] for r in rows])
    fit_histories = frozen["histories"]["fit"]
    train_sources = {
        c: np.mean(
            [
                clean_belief(w[: j + 1])
                for w in frozen["histories"]["fit"]
                for _, j in frozen["events"]
                if w[j] == c
            ],
            axis=0,
        )
        for c in "ABC"
    }
    ledger = [r for x in rows for r in x["ledger"]]
    belief = {
        name: tv(np.array([x[key] for x in rows]) - exact).mean(axis=axes).tolist()
        for name, key, exact, axes in (
            ("masked", "decoded_belief", base, 0),
            ("passes", "pass_beliefs", base[:, None], 0),
            ("verifiers", "verifier", base[:, None], 0),
        )
    }
    last = {
        (j, c): np.mean([clean_belief(w[: j + 1]) for w in fit_histories if w[j] == c], axis=0)
        for j in range(3, 7)
        for c in "ABC"
    }
    last_two = {}
    for w in fit_histories:
        for j in range(3, 7):
            last_two.setdefault((j, w[j - 1 : j + 1]), []).append(clean_belief(w[: j + 1]))
    last_two = {key: np.mean(values, axis=0) for key, values in last_two.items()}
    native = np.array([x["clean_native"] for x in rows])
    current_symbol = np.array([[last[j, x["history"][j]] for j in range(3, 7)] for x in rows])
    last_symbols = np.array(
        [
            [last_two.get((j, x["history"][j - 1 : j + 1]), last[j, x["history"][j]]) for j in range(3, 7)]
            for x in rows
        ]
    )
    belief["last_observation"] = tv(current_symbol - base).mean(0).tolist()
    belief["last_two_observations"] = tv(last_symbols - base).mean(0).tolist()
    belief["inverted_native"] = tv(project_simplex((native - 0.26) / 0.22) - base).mean(0).tolist()
    site_summary = {}
    for site in frozen["masked"]:
        site_rows = [(p, r) for r in ledger for p in r["readers"] if p["site"] == site]
        site_summary[site] = dict(
            source_correct=sum(p["source_symbol"] == r["true_source_symbol"] for p, r in site_rows),
            belief_tv=average([tv(np.array(p["belief"]) - r["true_source_belief"]) for p, r in site_rows]),
        )
    by_floor = {}
    admissible = [
        (a, b)
        for (a, (t, j)), (b, (u, k)) in combinations(enumerate(frozen["events"]), 2)
        if t != u and j != k and max(j, k) < BASE + min(t, u)
    ]
    for floor in floors:
        key = str(floor)
        flags = [np.array([e["qualified"][key] for e in r["ledger"]]) for r in rows]
        masks = {}
        for method in rows[0]["scores"]:
            wins, ap = zip(
                *(discovery(ordered(r["scores"][method]), f) for r, f in zip(rows, flags, strict=True))
            )
            masks[method] = dict(
                top5_hits=sum(wins),
                histories_with_hit=sum(w > 0 for w in wins),
                mean_ap=average([p for p in ap if p is not None]),
                both_pair_hits=sum(
                    bool(f[r["pairs"][method]].all()) for r, f in zip(rows, flags, strict=True)
                ),
            )
        cuts = {}
        for cut in ("second_update", "end"):
            outcomes = [r["joint"][key][cut] for r in rows]
            cuts[cut] = dict(
                episodes_ge_two=sum(z["qualified"] >= 2 for z in outcomes),
                episodes_all_four=sum(z["qualified"] == 4 for z in outcomes),
                qualified_by_contrast={
                    c: sum(z["comparisons"][c]["eligible"] for z in outcomes) for c in CONTRASTS
                },
                contrast_hits={
                    c: {
                        k: sum(
                            z["comparisons"][c]["eligible"] and z["comparisons"][c]["masks"][k]["passes"]
                            for z in outcomes
                        )
                        for k in MASK_STARTS
                    }
                    for c in CONTRASTS
                },
                qualified_below_drift_margin=sum(
                    c["eligible"] and not c["above_twice_identity_drift"]
                    for z in outcomes
                    for c in z["comparisons"].values()
                ),
                numeric={k: sum(z["numeric"][k] for z in outcomes) for k in MASK_STARTS},
                complete={k: sum(z["complete"][k] for z in outcomes) for k in MASK_STARTS},
                strict_complete={k: sum(z["strict_complete"][k] for z in outcomes) for k in MASK_STARTS},
            )
        by_floor[key] = dict(
            total_single_events=sum(int(f.sum()) for f in flags),
            histories_with_events=sum(bool(f.any()) for f in flags),
            histories_with_two=sum(int(f.sum()) >= 2 for f in flags),
            histories_with_admissible_pair=sum(any(f[a] and f[b] for a, b in admissible) for f in flags),
            native_only_events=sum(r["local_effect_tv"][0] >= floor for r in ledger),
            posterior_only_events=sum(min(r["local_effect_tv"][1:]) >= floor for r in ledger),
            discovery=masks,
            joint=cuts,
        )
    return dict(
        histories=len(rows),
        candidate_events=len(ledger),
        floors=by_floor,
        channel_names=CHANNELS,
        max_within_packet_identity_drift_tv=max(r["within_packet_identity_max_tv"] for r in rows),
        max_cross_packet_identity_drift_tv=max(r["cross_packet_identity_max_tv"] for r in rows),
        mean_clean_capture_native_difference_tv=average(
            [x for r in rows for x in r["clean_capture_native_difference_tv"]]
        ),
        clean_belief_tv_by_update=belief,
        clean_mass_min=min(min(r["clean_mass"]) for r in rows),
        clean_native_forecast_tv_by_update=tv(native - (0.26 + 0.22 * base)).mean(0).tolist(),
        source=dict(
            correct=sum(r["source_symbol_correct"] for r in ledger),
            belief_tv=average([r["source_belief_tv"] for r in ledger]),
            last_symbol_baseline_tv=average(
                [tv(train_sources[r["true_source_symbol"]] - r["true_source_belief"]) for r in ledger]
            ),
            by_site=site_summary,
        ),
        clean_mass_below_gate=sum(m < 0.35 for r in rows for m in r["clean_mass"]),
        analytic_cosine_on_native_effects={
            str(k): average(
                [s for r in ledger if r["local_effect_tv"][0] >= k for s in r["analytic_vs_posterior_cosine"]]
            )
            for k in floors
        },
        generated_events_by_update=dict(Counter(r["update"] for r in ledger)),
    )


def pass_coverage(traces, rows, frozen):
    floor = frozen["floors"][0]
    names = next(iter(rows.values()))["starts"]
    stats = {k: dict(hits=0, errors=[], native_errors=[]) for k in names if k != "all"}
    targets = Counter()
    records = []
    for w, row in rows.items():
        q, mass = packet(row["measured"])
        t = max(frozen["events"][i][0] for i in traces[w]["nominated_pair"])
        for name, pair in CONTRASTS.items():
            true = lift(q, pair, t)
            if not gate(true, mass, pair, t, floor):
                continue
            targets[name] += 1
            record = dict(history=w, contrast=name, full_tv=tv(true).tolist(), masked={})
            for mask, item in stats.items():
                a = row["starts"][mask]
                lanes = tuple(a + n - 1 if n else 0 for n in pair)
                effect = lift(q, lanes, t)
                error = tv(effect - true) / tv(true)
                passed = bool(np.all(error <= 0.5))
                item["hits"] += passed
                item["errors"].extend(error.tolist())
                item["native_errors"].append(float(error[0]))
                record["masked"][mask] = dict(
                    effect=effect.tolist(), relative_error=error.tolist(), passes=passed
                )
            records.append(record)
    return dict(
        histories=len(rows),
        floor=floor,
        qualified_contrasts=dict(targets),
        count=sum(targets.values()),
        masks={
            m: dict(
                hits=r["hits"],
                mean_relative_error=average(r["errors"]),
                native_mean_relative_error=average(r["native_errors"]),
            )
            for m, r in stats.items()
        },
        records=records,
    )


def attach_site_effects(traces, recordings, frozen):
    floor = frozen["floors"][0]
    audited, significant, explained, ratios = 0, 0, 0, []
    union_hits, union_targets, sum_within_union_hits = 0, 0, 0
    doses = {"0.25": [], "0.5": []}
    for w, record in recordings.items():
        q, mass = packet(record["measured"])
        for event, lanes in record["lanes"].items():
            i = int(event)
            t = frozen["events"][i][0]
            full = lift(q, (lanes["full"], 0), t)
            union = lift(q, (lanes["union"], 0), t)
            row = traces[w]["ledger"][i]
            row["site_audit_full_tv"] = tv(full).tolist()
            row["eight_reader_joint_effect"] = (q[lanes["union"]] - q[0]).tolist()
            audited += 1
            significant += int(gate(full, mass, (lanes["full"], 0), t, floor))
            for reader in row["readers"]:
                lane = lanes["individual"][str(reader["site"])]
                individual = q[lane] - q[0]
                reader["isolated_removal_effect"] = individual.tolist()
                reader["isolated_local_tv"] = tv(individual[t]).tolist()
                reader["isolated_qualified"] = gate(individual[t], mass, (lane, 0), t, floor)
            total = sum(np.array(r["isolated_removal_effect"])[t] for r in row["readers"])
            if gate(union, mass, (lanes["union"], 0), t, floor):
                union_targets += 1
                sum_within_union_hits += int(np.all(tv(total - union) <= 0.5 * tv(union)))
            if gate(full, mass, (lanes["full"], 0), t, floor):
                union_hits += int(np.all(tv(union - full) <= 0.5 * tv(full)))
                error = tv(total - full) / tv(full)
                ratios.append(float(error.mean()))
                explained += int(np.all(error <= 0.5))
                row["linear_reader_sum_relative_error"] = error.tolist()
                row["dose_extrapolation_relative_error"] = {}
                for dose, lane in lanes["doses"].items():
                    slope = lift(q, (lane, 0), t) / float(dose)
                    relative = tv(slope - full) / tv(full)
                    doses[dose].append(relative)
                    row["dose_extrapolation_relative_error"][dose] = relative.tolist()
    return dict(
        audited_events=audited,
        qualified_full_events=significant,
        isolated_reader_sum_hits=explained,
        isolated_reader_sum_mean_relative_error=average(ratios),
        union_vs_full_hits=union_hits,
        qualified_union_events=union_targets,
        isolated_sum_vs_union_hits=sum_within_union_hits,
        dose_extrapolation={
            d: dict(hits=sum(bool(np.all(r <= 0.5)) for r in errors), mean_relative_error=average(errors))
            for d, errors in doses.items()
        },
    )


def baseline_rank_audit(traces, recordings, frozen):
    outcomes = {str(floor): {} for floor in frozen["floors"]}
    for w, record in recordings.items():
        q, mass = packet(record["measured"])
        routes = traces[w]["alternative_pair_audits"] = {}
        for name, (target, forecast) in record["starts"].items():
            selected = traces[w]["pairs"][name]
            t = max(frozen["events"][i][0] for i in selected)
            rows = [traces[w]["ledger"][i] for i in selected]
            effects = {}
            routes[name] = dict(events=selected, update=t + BASE + 1, effects=effects)
            for recipe, (a, b) in CONTRASTS.items():
                measured = tuple(target + lane - 1 if lane else 0 for lane in (a, b))
                predicted = tuple(forecast + lane - 1 if lane else 0 for lane in (a, b))
                delta = lift(q, measured, t)
                guess = lift(q, predicted, t)
                effects[recipe] = dict(
                    target=delta.tolist(),
                    forecast=guess.tolist(),
                    target_tv=tv(delta).tolist(),
                    error_tv=tv(delta - guess).tolist(),
                    qualified=[p for p in frozen["floors"] if gate(delta, mass, measured, t, p)],
                    passes=bool(np.all(tv(delta - guess) <= 0.5 * tv(delta))),
                )
            for floor in frozen["floors"]:
                key = str(floor)
                bucket = outcomes[key].setdefault(name, Counter())
                flags = {r: e["passes"] for r, e in effects.items() if floor in e["qualified"]}
                bucket["episodes_with_two_contrasts"] += int(len(flags) >= 2)
                bucket["episodes_with_all_four"] += int(len(flags) == len(CONTRASTS))
                bucket["order_qualified"] += int("order" in flags)
                bucket["order_predicted"] += int(flags.get("order", False))
                surfaces = all(r["qualified"][key] and r["source_symbol_correct"] for r in rows)
                bucket["scoped_complete"] += int(surfaces and len(flags) >= 2 and all(flags.values()))
                bucket["strict_complete"] += int(
                    surfaces and len(flags) == len(CONTRASTS) and all(flags.values())
                )
    return outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--without-written", action="store_true")
    args = p.parse_args()
    frozen = json.loads((args.root / "frozen.json").read_text())
    nominations, forecasts, audits = [
        row_files(args.root, stage) for stage in ("nominations", "forecasts", "audits")
    ]
    if (
        set(nominations) != set(forecasts)
        or set(nominations) != set(audits)
        or set(nominations) != set(frozen["histories"]["test"])
    ):
        raise ValueError("The frozen test histories must have complete independent recordings")
    traces = {
        w: evaluate_history(
            row, audits[w]["target"], forecasts[w]["forecast"], frozen["events"], frozen["floors"]
        )
        for w, row in nominations.items()
    }
    summary = aggregate(traces, frozen)
    if not args.without_written:
        written = row_files(args.root, "written")
        if set(written) != set(frozen["cot_histories"]):
            raise ValueError("The frozen matched written histories must have complete recordings")
        summary["written"] = matched(traces, written, frozen["floors"][0])
        if (args.root / "written_direct.jsonl").is_file():
            direct = row_files(args.root, "written_direct")
            if set(direct) != set(written):
                raise ValueError("The two written protocols must use the same histories")
            summary["written_direct"] = matched(traces, direct, frozen["floors"][0])
    if (args.root / "pass_audit.jsonl").is_file():
        pass_audit = row_files(args.root, "pass_audit")
        if set(pass_audit) != set(frozen["cot_histories"]):
            raise ValueError("The frozen pass audit histories must have complete recordings")
        summary["pass_audit"] = pass_coverage(traces, pass_audit, frozen)
    if (args.root / "site_audit.jsonl").is_file():
        site_audit = row_files(args.root, "site_audit")
        if set(site_audit) != set(frozen["cot_histories"]):
            raise ValueError("The frozen single-reader audit histories must have complete recordings")
        summary["site_audit"] = attach_site_effects(traces, site_audit, frozen)
    if (args.root / "rank_audit.jsonl").is_file():
        rank_audit = row_files(args.root, "rank_audit")
        if set(rank_audit) != set(nominations):
            raise ValueError("The precommitted baseline ranks must have complete recordings")
        summary["rank_audit"] = baseline_rank_audit(traces, rank_audit, frozen)
    (args.root / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    with (args.root / "verified_traces.jsonl").open("w") as out:
        for row in traces.values():
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
