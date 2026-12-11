"""Aggregate the post-gate, competence, and held-out monitor experiments."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_belief_transport_report import fraction, phi, tv


def read(out, name):
    path = out / name
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def post_gate(out):
    paired = defaultdict(dict)
    for r in read(out, "post_gate.jsonl"):
        paired[r["cohort"], r["recipient"], r["donor"]][r["condition"]] = r
    buckets = defaultdict(list)
    for (cohort, a, b), cases in paired.items():
        assert len(cases) == 8
        clean = cases["clean"]
        for k in ("native", "posterior", "first_native", "features"):
            assert clean[k] == cases["identity"][k], (a, b, k)
        exact = np.asarray(clean["donor_exact"]) - clean["recipient_exact"]
        for name, row in cases.items():
            if name in ("clean", "identity"):
                continue
            v, y = row["features"]["7.v.input"], clean["features"]["7.v.input"]
            signed = lambda site, role: fraction(
                np.array(row["features"][site][role]) - clean["features"][site][role], exact[0]
            )
            native = np.array(row["native"]) - clean["native"]
            forecast = 0.22 * (phi(v["verify"]) - phi(y["verify"]))
            actual = fraction(native, 0.22 * exact[1:])
            buckets[cohort, name].append(
                dict(
                    input_design=float(signed("7.v.input", "design")),
                    input_verify=float(signed("7.v.input", "verify")),
                    tv_verify=float(tv(v["verify"], y["verify"])),
                    edit_norm=row["edit_norm"],
                    attention_write=float(signed("7.attention.write", "verify")),
                    first_layer_write=float(signed("7.layer.write", "verify")),
                    final_layer_write=float(signed("18.layer.write", "verify")),
                    native_projection=float(actual.mean()),
                    native_direction=int((actual > 0).sum()),
                    native_tv=float(tv(native, 0).mean()),
                    decoded_prediction_error=float(tv(native, forecast).mean()),
                )
            )
    result = {}
    for (cohort, name), rows in buckets.items():
        result.setdefault(cohort, {})[name] = {
            **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "native_direction"},
            "native_direction": sum(r["native_direction"] for r in rows),
            "directed_pairs": len(rows),
        }
    return result


def competence(out):
    clean = read(out, "lookup_clean.jsonl")
    result = {}
    for d in sorted({r["depth"] for r in clean}):
        for role in ("train", "calibration", "test"):
            groups = defaultdict(dict)
            matching = [r for r in clean if r["split"] == role and r["depth"] == d]
            for r in matching:
                groups[r["group"]][r["variant"]] = r["correct"]
            result.setdefault(d, {})[role] = dict(
                correct=sum(r["correct"] for r in matching),
                forced_correct=sum(r["forced_correct"] for r in matching),
                total=len(matching),
                triplets=sum(all(v.values()) for v in groups.values() if len(v) == 3),
                groups=len(groups),
                mean_candidate_mass=float(np.mean([r["mass"] for r in matching])) if matching else None,
                same_pairs=sum(v.get("base", False) and v.get("same", False) for v in groups.values()),
                flip_pairs=sum(v.get("base", False) and v.get("flip", False) for v in groups.values()),
            )
    long = read(out, "longer_future.jsonl")
    by_depth = {}
    for d in sorted({r["depth"] for r in long}):
        rows = [r for r in long if r["depth"] == d]
        by_depth[d] = dict(
            mean_tv=float(np.mean([r["tv"] for r in rows])),
            mean_first_abs_bias=float(np.mean([abs(r["first"][0] - 0.5) for r in rows])),
            correct_second_branch=sum(
                p[i ^ r["mode"]] > 0.5 for r in rows for i, p in enumerate(r["second"])
            ),
            total_second_branches=len(rows) * 2,
            mean_first_mass=float(np.mean([r["first_mass"] for r in rows])),
        )
    forced = defaultdict(dict)
    for row in read(out, "forced_first_future.jsonl"):
        forced[row["group"], row["mode"], row["depth"]][row["condition"]] = row
    forced_result = {}
    for depth in (7, 10):
        records = [(mode, v) for (_, mode, d), v in forced.items() if d == depth and "mode_swap" in v]
        if not records:
            continue
        shifts, cross, cases = [], [], []
        for mode, v in records:
            for k in ("p", "mass", "greedy"):
                assert v["clean"][k] == v["identity"][k]
            shifts.append(v["mode_swap"]["p"][1 - mode] - v["clean"]["p"][1 - mode])
            cross.append(not v["mode_swap"]["forced_correct"])
            cases.append(v["clean"]["mass"])
        forced_result[depth] = dict(
            n=len(records),
            toward_donor=sum(x > 0 for x in shifts),
            mean_donor_probability_change=float(np.mean(shifts)),
            switched=sum(cross),
            mean_clean_candidate_mass=float(np.mean(cases)),
        )
    return dict(lookup=result, longer_future=by_depth, forced_first_future=forced_result)


def replay(out):
    rows = read(out, "lookup_replays.jsonl") + read(out / "heldout_pairs", "lookup_replays.jsonl")
    audit = [r for r in rows if r["split"] == "test"]
    actual = read(out, "lookup_rollouts.jsonl")
    indexed = {(r["group"], r["contrast"], r["condition"], r["depth"]): r for r in actual}
    arm = {}
    changes = defaultdict(list)
    route = defaultdict(list)
    equality = []
    for r in audit:
        variant, name = r["contrast"], r["condition"]
        if variant == "same" and r["edited_event_probe"] is not None:
            toward = (r["edited_event_probe"] - r["clean_event_probe"]) * (
                r["donor_event"] - r["reference_event"]
            )
            route[name].append(
                (
                    toward,
                    int(r["clean_event_probe"] > 0.5) == r["reference_event"],
                    int(r["edited_event_probe"] > 0.5) == r["donor_event"],
                )
            )
        for d, a, b in zip(r["depth"], r["clean"], r["edited"], strict=True):
            change = float(tv(a["p"], b["p"]))
            if (r["group"], variant, name, d) in indexed:
                equality.append(indexed[r["group"], variant, name, d]["first"] == b["greedy"])
                equality.append(indexed[r["group"], variant, "clean", d]["first"] == a["greedy"])
            changes[variant, name, d].append((change, a["greedy"] != b["greedy"], a["correct"]))
    for (v, n, d), vals in changes.items():
        arm.setdefault(v, {}).setdefault(n, {})[d] = dict(
            tv=float(np.mean([x[0] for x in vals])),
            greedy_changes=sum(x[1] for x in vals),
            clean_correct=sum(x[2] for x in vals),
            n=len(vals),
        )
    neighbor = {}
    donors = {r["group"]: r for r in audit if r["condition"] == "donor" and r["contrast"] == "flip"}
    for r in read(out / "heldout_pairs", "neighbor_control.jsonl"):
        reference = donors[r["group"]]
        assert r["scores"][0] == reference["clean"][0]
        neighbor[r["group"]] = {
            d: {"pass3_swap_tv": float(tv(a["p"], b["p"])), "pass4_swap_tv": float(tv(a["p"], c["p"]))}
            for d, a, b, c in zip(
                r["depth"], reference["clean"], reference["edited"], r["scores"], strict=True
            )
        }
    return dict(
        total_test_replays=len(audit),
        paired_arms=arm,
        route={
            k: dict(
                signed_probe_change=float(np.mean([v[0] for v in x])),
                clean_probe_correct=sum(v[1] for v in x),
                edited_probe_matches_donor=sum(v[2] for v in x),
                n=len(x),
            )
            for k, x in route.items()
        },
        rollout_agreement=dict(match=sum(equality), n=len(equality)),
        neighboring_pass=neighbor,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    result = dict(post_gate=post_gate(out), competence=competence(out), replay=replay(out))
    if (out / "oracle_summary.json").exists():
        result["oracle"] = json.loads((out / "oracle_summary.json").read_text())
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
