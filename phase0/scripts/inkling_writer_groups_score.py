"""Score passive forecasts, route closure, writer geometry, and acquisition."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inkling_causal_ledger_score import quantile
from inkling_native_ledger_score import clean_belief, gate, row_files, tv

LANES = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))
FLOORS = (0.5, 1.5, 3.0, 5.0)


def qualifying(packet, cut, floor):
    target = np.array(packet["groups"]["writer"])
    mass = np.array(packet["mass"])
    return [e for e in range(2, 6) if gate(target[e, cut], mass, LANES[e], cut, floor)]


def prediction_pass(prediction, truth):
    return bool(np.all(tv(prediction - truth) <= 0.5 * tv(truth)))


def packet_values(packet, name):
    effects = packet["groups"]
    target = np.array(effects["writer"])
    install = np.array(effects[name + "_install"])
    restore = np.array(effects[name + "_restore"])
    return target, install, restore


def count_effects(stats, truth, guess, eligible, cut, remaining=None):
    good = all(prediction_pass(guess[j, cut], truth[j, cut]) for j in eligible)
    necessary = remaining is None or all(
        np.all(tv(remaining[j, cut]) <= 0.5 * tv(truth[j, cut])) for j in eligible
    )
    stats["eligible"] += int(len(eligible) >= 2)
    stats["all_four_eligible"] += int(len(eligible) == 4)
    stats["joint"] += int(len(eligible) >= 2 and good and necessary)
    stats["sufficiency"] += int(len(eligible) >= 2 and good)
    if remaining is not None:
        stats["necessity"] += int(len(eligible) >= 2 and necessary)
    stats["order_eligible"] += int(5 in eligible)
    stats["order"] += int(
        5 in eligible
        and prediction_pass(guess[5, cut], truth[5, cut])
        and (remaining is None or np.all(tv(remaining[5, cut]) <= 0.5 * tv(truth[5, cut])))
    )


def route_quality(test):
    # These scope comparisons use the writer target from the same execution packet.
    methods = {"a": ("dynamic4", "dynamic8", "fixed8"), "b": ("all12", "dynamic8", "attention8")}
    stats, traces = {}, {}
    for w, row in test.items():
        traces[w] = dict(history=w, paths={})
        for packet, groups in methods.items():
            traces[w]["paths"][packet] = row[packet]["local_edges"]
            scope = stats.setdefault(packet, {})
            for name in groups:
                item = scope.setdefault(
                    name, dict(errors=[], restores=[], local_verified=0, histories_with_local=0, horizons={})
                )
                target, install, restore = packet_values(row[packet], name)
                item["errors"].append(float(tv(install - target).max()))
                item["restores"].append(float(tv(restore).max()))
                local_count = sum(len(x) for x in row[packet]["local_edges"][name].values())
                item["local_verified"] += local_count
                item["histories_with_local"] += int(local_count > 0)
                for cut in (1, 3):
                    levels = item["horizons"].setdefault(cut + 4, {})
                    for floor in FLOORS:
                        counts = levels.setdefault(floor, Counter())
                        count_effects(
                            counts, target, install, qualifying(row[packet], cut, floor), cut, restore
                        )
    for scope in stats.values():
        for item in scope.values():
            item["mean_worst_install_tv"] = float(np.mean(item.pop("errors")))
            item["mean_worst_remaining_tv"] = float(np.mean(item.pop("restores")))
    return stats, traces


def pairs(test, plans):
    comparisons = {}
    for packet, baseline in (("a", "fixed8"), ("b", "attention8")):
        differences = []
        overlaps = []
        for w, row in test.items():
            target, dynamic, d_cut = packet_values(row[packet], "dynamic8")
            _, fixed, f_cut = packet_values(row[packet], baseline)
            differences.append(
                max(tv(dynamic - target).max(), tv(d_cut).max())
                - max(tv(fixed - target).max(), tv(f_cut).max())
            )
            x = np.array(plans[w][packet]["dynamic8"])
            y = np.array(plans[w][packet][baseline])
            overlaps.append(float(np.mean((x & y).sum(-1))))
        values = np.array(differences)
        comparisons[baseline] = dict(
            mean_delta_tv=float(values.mean()),
            wins=int((values < -0.05).sum()),
            losses=int((values > 0.05).sum()),
            ties=int((np.abs(values) <= 0.05).sum()),
            overlap=float(np.mean(overlaps)),
        )
    return comparisons


def signature(row):
    rows = [packet_values(row[p], k) for p, k in (("a", "dynamic4"), ("a", "dynamic8"), ("b", "all12"))]
    errors = [max(float(tv(y - x).max()), float(tv(z).max())) for x, y, z in rows]
    previous = np.zeros_like(rows[0][1])
    changes = []
    for _, install, _ in rows:
        changes.append(float(tv(install - previous).max()))
        previous = install
    return np.array(errors), np.array(changes)


def acquisition(cal, test, traces):
    budgets = (4, 8, 12)
    residual = {}
    prefixes = {}
    for w, r in cal.items():
        x, s = signature(r)
        residual[w] = float((x[:2] - s[:2]).max())
        prefixes.setdefault(w[:3], []).append(residual[w])
    bounds = dict(
        history90=max(0.0, quantile(list(residual.values()), 0.1)),
        prefix80=max(0.0, quantile([max(a) for a in prefixes.values()], 0.2)),
        raw=0.0,
    )
    results = {k: {} for k in (0.5, 1.5, 3.0)}
    fixed = {k: Counter() for k in budgets}
    observed = {w: signature(r) for w, r in test.items()}
    for t, entries in results.items():
        scores = {k: Counter() for k in bounds}
        for w, (err, proxy) in observed.items():
            row = traces[w].setdefault("acquisition", {}).setdefault(str(t), {})
            for i, k in enumerate(budgets):
                fixed[k][str(t)] += int(err[i] > t)
            for method, bound in bounds.items():
                available = np.flatnonzero(proxy[:2] + bound <= t)
                index = int(available[0]) if len(available) else 2
                miss = bool(err[index] > t)
                scores[method]["early"] += int(index < 2)
                scores[method]["early_false"] += int(index < 2 and miss)
                scores[method]["full_route_exceeds"] += int(index == 2 and miss)
                scores[method]["sites"] += budgets[index]
                row[method] = dict(sites=budgets[index], actual_error=float(err[index]), exceeds=miss)
        entries.update(scores)
    return dict(
        correction={k: v if np.isfinite(v) else None for k, v in bounds.items()},
        prefix_count=len(prefixes),
        outcomes=results,
        fixed_misses=fixed,
        fixed_mean_tv={
            k: float(np.mean([e[i] for e, _ in observed.values()])) for i, k in enumerate(budgets)
        },
        nonmonotonic=sum(int(np.any(np.diff(e) > 0.5)) for e, _ in observed.values()),
    )


def geometry(test):
    stats = {
        k: dict(errors=[], scores={f: Counter() for f in FLOORS}, delayed={f: Counter() for f in FLOORS})
        for k in (
            "geometry",
            "fiber",
            "left_block",
            "right_block",
            "pulses_install",
            "geometry_plus_fiber",
            "both_blocks_sum",
        )
    }
    install_error, fiber_drift, fiber_native, matched_cases = [], [], [], 0
    witness = None
    active = np.array(((1, 0), (0, 1), (1, 1), (1, 1)), dtype=bool)[:, None, :, None]
    for history, row in test.items():
        packet = row["geometry"]
        names = {k: np.array(v) for k, v in packet["groups"].items()}
        names["geometry_plus_fiber"] = names["geometry"] + names["fiber"]
        names["both_blocks_sum"] = names["left_block"] + names["right_block"]
        truth = names["writer"]
        charts = {k: np.array(v) for k, v in packet["writer_chart_moves"].items()}
        install = tv(charts["writer"] - charts["geometry"])
        retained = tv(charts["fiber"])
        # Match the writer state at the explicitly patched slots. The unpatched
        # cut in a single-pulse trial is a downstream measurement.
        lens_error = float(install[np.broadcast_to(active, install.shape)].max())
        null_error = float(retained[np.broadcast_to(active, retained.shape)].max())
        install_error.append(lens_error)
        fiber_drift.append(null_error)
        if max(lens_error, null_error) <= 1.5:
            matched_cases += 1
            native = tv(names["fiber"][:, :, 0])
            maximum = float(native.max())
            fiber_native.append(maximum)
            if witness is None or maximum > witness["native_tv"]:
                contrast, cut = np.unravel_index(native.argmax(), native.shape)
                witness = dict(
                    history=history,
                    native_tv=maximum,
                    contrast=int(contrast),
                    observation_update=int(cut + 4),
                    writer_chart_install_error=lens_error,
                    writer_chart_null_error=null_error,
                    fiber_signed_native=names["fiber"][contrast, cut, 0].tolist(),
                )
        for name, scope in stats.items():
            pred = names[name]
            scope["errors"].append(float(tv(pred - truth).max()))
            for floor, counts in scope["scores"].items():
                count_effects(counts, truth, pred, qualifying(packet, 1, floor), 1)
                count_effects(scope["delayed"][floor], truth, pred, qualifying(packet, 3, floor), 3)
    for row in stats.values():
        row["mean_worst_tv"] = float(np.mean(row.pop("errors")))
    return dict(
        masks=stats,
        mean_simplex_install_error=float(np.mean(install_error)),
        mean_probe_null_drift=float(np.mean(fiber_drift)),
        chart_matched_histories=matched_cases,
        matched_fiber_native_over_one=sum(n >= 1.0 for n in fiber_native),
        largest_matched_fiber_native=max(fiber_native, default=None),
        witness=witness,
    )


def passive(test, nominations, frozen):
    stats = {
        k: dict(error=[], outcomes={f: Counter() for f in FLOORS})
        for k in ("simplex", "writer", "analytic", "zero")
    }
    reader = Counter()
    clean_bayes, clean_two, head_error, current = [], [], [[], []], [0, 0]
    templates = {}
    for t in range(4):
        for w in frozen["pools"]["fit"]:
            templates.setdefault((t, w[t + 2 : t + 4]), []).append(clean_belief(w[: t + 4]))
    for w, nom in nominations.items():
        packet = test[w]["a"]
        target = np.array(packet["groups"]["writer"])
        q = np.array(nom["exact"])
        clean_bayes.extend(tv(np.array(nom["native"]) - (0.26 + 0.22 * q)).tolist())
        for t in range(4):
            last = templates.get((t, w[t + 2 : t + 4]))
            if last:
                clean_two.append(float(tv(np.mean(last, axis=0) - q[t])))
        for i, p in enumerate(nom["belief"]):
            p = np.array(p)
            head_error[i].extend(tv(p - q).tolist())
            current[i] += int((p.argmax(-1) == q.argmax(-1)).sum())
        for i, line in enumerate(nom["source_labels"]):
            j = line["source_position"]
            reader["recipient_symbol"] += int(line["recipient_symbol"] == line["recipient_decoded"])
            reader["donor_symbol"] += int(line["donor_symbol"] == line["donor_decoded"])
            reader["attempted"] += 1
            reader["donor_tv_sum"] += float(
                tv(np.array(line["donor_prefix_estimate"]) - clean_belief(nom["donors"][i][:j]))
            )
        for key, s in stats.items():
            guess = np.array(nom["passive"][key]) if key != "zero" else np.zeros_like(target)
            s["error"].extend(tv(guess - target).flatten().tolist())
            for floor, counts in s["outcomes"].items():
                count_effects(counts, target, guess, qualifying(packet, 1, floor), 1)
    for s in stats.values():
        errors = s.pop("error")
        s["mean_signed_tv"] = float(np.mean(errors))
    reader["donor_prefix_tv"] = reader.pop("donor_tv_sum") / reader["attempted"]
    return dict(
        prospective_forecast=stats,
        source=reader,
        state_tv=[float(np.mean(v)) for v in head_error],
        leading_state=current,
        states_attempted=len(nominations) * 4,
        last_two_tv=float(np.mean(clean_two)),
        native_forecast_tv=float(np.mean(clean_bayes)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root
    frozen = json.loads((root / "frozen.json").read_text())
    test, plans, cal = [row_files(root, k) for k in ("test", "test_nominations", "calibrate")]
    if len(test) != 24 or len(cal) != 16 or set(plans) != set(test):
        raise ValueError("Incomplete frozen cohorts")
    routes, traces = route_quality(test)
    matched = row_files(root, "matched_geometry")
    if list(matched) != list(plans)[:12]:
        raise ValueError("Incomplete matched-geometry control")
    summary = dict(
        routes=routes,
        matched_rank_comparisons=pairs(test, plans),
        geometry=geometry(test),
        matched_geometry=geometry(matched),
        passive=passive(test, plans, frozen),
        acquisition=acquisition(cal, test, traces),
        histories=len(test),
        max_identity_tv=max(max(r[k]["identity"] for k in ("a", "b", "geometry")) for r in test.values()),
        mean_writer_max_native=float(
            np.mean([tv(np.array(r["a"]["groups"]["writer"])[:, :, 0]).max() for r in test.values()])
        ),
    )
    (root / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    with (root / "verified_traces.jsonl").open("w") as out:
        for w, row in traces.items():
            pre = plans[w]
            row["hypotheses"] = {
                k: pre[k] for k in ("donors", "sources", "source_labels", "belief", "passive")
            }
            row["signed_effects"] = {p: test[w][p]["groups"] for p in ("a", "b", "geometry")}
            if w in matched:
                row["matched_geometry"] = matched[w]["geometry"]
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
