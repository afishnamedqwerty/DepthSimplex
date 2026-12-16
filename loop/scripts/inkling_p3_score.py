"""Aggregate matched route contrasts and rescore the frozen predictions, offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def mean(v):
    return float(np.mean(v)) if len(v) else None


def records(panels, predictions):
    seen = set()
    rows = []
    for panel in panels:
        x = panel["x"]
        endpoints = panel["endpoints"]
        for name, ep in endpoints.items():
            base = ep["base"]
            for swap in ep["swaps"]:
                for i, j in enumerate(swap["order"]):
                    key = (x, i, j)
                    assert (name, key) not in seen
                    seen.add((name, key))
                    full = swap["full"]
                    ref = np.array(base["candidates"][i])
                    alt = np.array(full["candidates"][i])
                    donor = np.array(base["candidates"][j])
                    immediate = np.array(endpoints["now"]["base"]["candidates"])
                    dst = np.argmax(endpoints["now"]["base"]["candidates"][j])
                    dp = float(alt[dst] - ref[dst])
                    flip = int(alt.argmax() != ref.argmax())
                    truth = predictions.get(key)
                    row = dict(
                        name=name,
                        cohort=panel["cohort"],
                        x=x,
                        i=i,
                        j=j,
                        matched=truth is not None,
                        class_change=panel["labels"][i] != panel["labels"][j],
                        parity=ep["parity"],
                        install=full["error"][i],
                        mass=base["mass"][i],
                        prefix_tv=float(50 * np.abs(immediate[i] - immediate[j]).sum()),
                        mass_ok=min(base["mass"][i], full["mass"][i]) >= 0.35,
                        native_flip=full["top"][i] != base["top"][i],
                        native_tv=full["effect"][i],
                        candidate_tv=float(50 * np.abs(alt - ref).sum()),
                        candidate_flip=flip,
                        space_top=base["top"][i] == 220,
                        candidate_flip_no_native=flip and full["top"][i] == base["top"][i],
                        donor_flip=int(donor.argmax() != ref.argmax()),
                        donor_delta=float(donor[dst] - ref[dst]),
                        donor_native_top=base["top"][j] == full["top"][i],
                        delta=dp,
                    )
                    if truth:
                        if name == "legacy":
                            assert (
                                flip == truth["original_flip"] and abs(dp - truth["original_delta"]) < 0.001
                            )
                        score = truth["flip_score"]
                        passes = (score > 0.5) == bool(flip) and abs(dp - truth["delta"]) <= 0.2
                        row.update(
                            pred=score,
                            c5=passes,
                            strict=truth["passes_other"] and passes,
                            delta_error=abs(dp - truth["delta"]),
                            changed=flip != truth["original_flip"],
                        )
                    if swap["routes"]:
                        row.update(
                            restore=swap["restore"][i],
                            routes={k: (v["rho"][i], v["error"][i]) for k, v in swap["routes"].items()},
                            residual={k: v[i] for k, v in swap["nonadditive_tv"].items()},
                        )
                    rows.append(row)
    return rows


def summarize(rows):
    def get(k):
        return [r[k] for r in rows]

    out = dict(
        n=len(rows),
        operands=len(set(get("x"))),
        parity_max=max(get("parity")),
        install_max=max(get("install")),
        median_mass=float(np.median(get("mass"))),
        max_mass=max(get("mass")),
        space_top=sum(get("space_top")),
        supported=sum(get("mass_ok")),
        unrestricted_flips=sum(get("native_flip")),
        candidate_flips=sum(get("candidate_flip")),
        candidate_flips_without_native=sum(get("candidate_flip_no_native")),
        mean_unrestricted_tv=mean(get("native_tv")),
        mean_candidate_tv=mean(get("candidate_tv")),
        donor_output_only_native_hits=sum(get("donor_native_top")),
        donor_output_only_C5_hits=sum(
            r["donor_flip"] == r["candidate_flip"] and abs(r["delta"] - r["donor_delta"]) <= 0.2 for r in rows
        ),
    )
    if all(get("matched")):
        labels = get("candidate_flip")
        out.update(
            frozen_C5_hits=sum(get("c5")),
            frozen_6of6_hits=sum(get("strict")),
            delta_mae=mean(get("delta_error")),
            C5_auc=float(roc_auc_score(labels, get("pred"))) if len(set(labels)) > 1 else None,
            prefix_tv_auc=float(roc_auc_score(labels, get("prefix_tv"))) if len(set(labels)) > 1 else None,
            supported_joint_hits=sum(r["strict"] and r["mass_ok"] for r in rows),
            always_flip_hits=sum(labels),
            frozen_flip_hits=sum((r["pred"] > 0.5) == bool(r["candidate_flip"]) for r in rows),
            changed_vs_legacy=sum(get("changed")),
        )
    return out


def route_summary(rows):
    # This is a fixed alternate swap for every operand. Never select by a model's success.
    whole = [r for r in rows if "routes" in r]
    valid = [r for r in whole if r["native_tv"] >= 5 and all(v[0] is not None for v in r["routes"].values())]
    out = dict(
        total=len(whole), resolved=len(valid), restore_max=max((r["restore"] for r in whole), default=None)
    )
    if not valid:
        return out
    scores = {k: np.array([r["routes"][k][0] for r in valid]) for k in valid[0]["routes"]}
    out["mean_rho"] = {k: mean(v) for k, v in scores.items()}
    out["mean_omission"] = {k: mean([r["routes"][k][1] for r in valid]) for k in scores}
    out["mean_vector_residual_tv"] = {
        k: mean([r["residual"][k] for r in valid]) for k in valid[0]["residual"]
    }
    s = scores
    terms = dict(
        unmatched=s["7_both"] - s["1"] - s["2"] - s["4"],
        matched_core=s["7"] - s["1"] - s["2"] - s["4"],
        external_given_core=s["7_both"] - s["7"],
        three_way=s["7"] - s["6"] - s["5"] - s["3"] + s["1"] + s["2"] + s["4"],
        external_core_interaction=s["7_both"] - s["7"] - s["0_both"],
    )
    for a, b in ((1, 2), (1, 4), (2, 4)):
        terms[f"pair_{a}_{b}"] = s[str(a + b)] - s[str(a)] - s[str(b)]
    np.testing.assert_allclose(
        terms["unmatched"], terms["matched_core"] + terms["external_given_core"], atol=1e-8
    )
    np.testing.assert_allclose(
        terms["matched_core"],
        terms["three_way"] + sum(v for k, v in terms.items() if k.startswith("pair_")),
        atol=1e-8,
    )
    out["contrast"] = {}
    for k, values in terms.items():
        groups = {
            x: mean([v for r, v in zip(valid, values, strict=True) if r["x"] == x])
            for x in sorted({r["x"] for r in valid})
        }
        group_values = np.array(list(groups.values()))
        loo = (group_values.sum() - group_values) / (len(groups) - 1) if len(groups) > 1 else None
        out["contrast"][k] = dict(
            mean=mean(values),
            median=float(np.median(values)),
            by_operand=groups,
            positive_operands=sum(v > 0 for v in groups.values()),
            operand_weighted_mean=mean(group_values),
            leave_one_operand_out_range=[float(loo.min()), float(loo.max())] if loo is not None else None,
        )
    return out


def mask_ceiling(rows):
    # Hindsight bound only within the measured mask set. Keep one mask across both cuts.
    def index(stage):
        return {(r["x"], r["i"], r["j"]): r for r in rows if "routes" in r and r["name"] == stage}

    a, b = index("now"), index("slot")
    assert a.keys() == b.keys() and len(a) == 64
    result = {}
    errors = []

    def measure(e):
        return dict(
            mean_worst_horizon_tv=mean(e),
            max_tv=float(max(e)),
            at_most_5=int((e <= 5).sum()),
            at_most_10=int((e <= 10).sum()),
        )

    for m in next(iter(a.values()))["routes"]:
        e = np.array([max(a[k]["routes"][m][1], b[k]["routes"][m][1]) for k in a])
        errors.append(e)
        result[m] = measure(e)
    result["hindsight_best_of_13"] = measure(np.min(errors, axis=0))
    return result


def analyze(panels, controls):
    held = {112, 132, 152, 172, 192, 118, 138, 158, 178, 198}
    additional = {104, 116, 125, 137, 149, 153}
    assert len(panels) == 16 and {p["x"] for p in panels} == held | additional
    for panel in panels:
        new = panel["x"] in additional
        assert panel["cohort"] == ("additional" if new else "held")
        endpoints = panel["endpoints"]
        assert set(endpoints) == {"now", "legacy", "spaced", "slot"} | ({"new"} if new else set())
        assert endpoints["spaced"]["suffix"] == endpoints["legacy"]["suffix"] + [220]
        for name, ep in endpoints.items():
            assert len(ep["swaps"]) == 3
            assert all(np.isfinite(ep[k]) and ep[k] < 0.001 for k in ("parity", "initial_parity"))
            for swap in ep["swaps"]:
                assert sorted(swap["order"]) == [0, 1, 2, 3]
                assert all(i != j for i, j in enumerate(swap["order"]))
                route_arm = name in ("now", "slot") and swap["order"] == [2, 3, 0, 1]
                assert bool(swap["routes"]) == route_arm
                if route_arm:
                    assert len(swap["routes"]) == 13 and max(swap["restore"]) < 0.001
                for a in [ep["base"], swap["full"], *swap["routes"].values()]:
                    candidates = np.array(a["candidates"])
                    assert candidates.shape == (4, len(panel["ids"])) and np.all(candidates >= 0)
                    np.testing.assert_allclose(candidates.sum(1), 1, atol=1e-6)
                    assert all(0 <= m <= 1.000001 for m in a["mass"])
    forecasts = controls["p1"]["frozen_predictions"]
    preds = {(p["x"], *map(int, p["swap"].split(":")[1].split("<-"))): p for p in forecasts}
    assert len(preds) == 78
    rows = records(panels, preds)
    out = {}
    for cohort, subset in [
        ("held", [r for r in rows if r["cohort"] == "held"]),
        ("additional", [r for r in rows if r["cohort"] == "additional"]),
        ("P1_admitted", [r for r in rows if r["matched"]]),
        ("P1_class_flips", [r for r in rows if r["matched"] and r["class_change"]]),
    ]:
        out[cohort] = {}
        for name in sorted({r["name"] for r in subset}):
            out[cohort][name] = summarize([r for r in subset if r["name"] == name])
    out["routes"] = {name: route_summary([r for r in rows if r["name"] == name]) for name in ("now", "slot")}
    out["mask_ceiling"] = mask_ceiling(rows)
    for label, selection in [
        ("matched_class_flips", [r for r in rows if r["matched"] and r["class_change"]]),
        ("additional", [r for r in rows if r["cohort"] == "additional"]),
    ]:
        out["routes_" + label] = {
            name: route_summary([r for r in selection if r["name"] == name]) for name in ("now", "slot")
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = [json.loads(p.read_text()) for p in sorted(args.panels.glob("[0-9]*.json"))]
    assert len(data) == 16 and len({p["commit"] for p in data}) == 1
    results = analyze(data, json.loads(args.controls.read_text()))
    assert results["P1_admitted"]["legacy"]["frozen_6of6_hits"] == 10
    assert results["P1_admitted"]["legacy"]["n"] == 78
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
