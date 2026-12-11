"""Compare mechanistic state tests, native dynamics, and held-out observation budgets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_transition import make_basis, probe, simplex
from inkling_transition_cases import semantic_follow

BASE = ("identity", "writer", "writer_complement", "writer_evidence", "writer_sham")
MIN_EFFECT = 0.015


def read(path):
    return [json.loads(r) for r in path.read_text().splitlines()]


def t(value):
    return torch.as_tensor(value).float()


def tv(x, y):
    return (x - y).abs().sum(-1) / 2


def fit(x, y, penalty=0.15):
    x, y = t(x), t(y)
    scale = x.std(0, unbiased=False).clamp_min(1e-5)
    w, b = probe(x / scale, y.flatten(1), penalty)
    return lambda v: (t(v) / scale @ w + b).reshape(-1, *y.shape[1:])


def features(name, belief, writer, prefill, residual, mode):
    encoded = F.one_hot(torch.tensor(["ABC".index(c) for c in name]), 3).flatten().float()
    last = encoded[-3:]
    if mode == "evidence_only":
        return torch.ones(1)
    if mode == "last_observation":
        return last
    if mode == "history":
        return encoded
    if mode == "prefill":
        return torch.cat((last, t(prefill)))
    state = t(belief)
    if mode == "simplex":
        return state
    if mode == "simplex_last":
        return torch.cat((last, state))
    center, basis = residual
    coords = (t(writer).flatten() - center) @ basis
    return torch.cat((last, state, coords))


def fit_clean(path, prior):
    records = torch.load(path / "clean.pt", weights_only=True)
    by_name = {r["name"]: r for r in records}
    plan = json.loads((path / "plan.json").read_text())
    train = [by_name[h] for h in plan["fit"]]
    test = [by_name[h] for h in plan["heldout"]]
    old = torch.load(prior / "heads.pt", map_location="cpu", weights_only=True)
    axes = torch.cat([old[which]["1.weight"].float().T for which in ("design", "verify")], 1)
    axes = make_basis(axes)
    wx = torch.stack([r["writer"].flatten() for r in train])
    center = wx.mean(0)
    wx = wx - center
    complement = wx - (wx @ axes) @ axes.T
    _, _, vh = torch.linalg.svd(complement, full_matrices=False)
    residual = (center, vh[:6].T)
    modes = (
        "evidence_only",
        "last_observation",
        "history",
        "prefill",
        "simplex",
        "simplex_last",
        "augmented",
    )
    y = torch.stack([torch.stack((r["native"], r["posterior"])) for r in train])

    def design(rows, mode):
        return torch.stack(
            [features(r["name"], r["belief"], r["writer"], r["pre"], residual, mode) for r in rows]
        )

    models = {mode: fit(design(train, mode), y) for mode in modes}
    check = {}
    actual = torch.stack([torch.stack((r["native"], r["posterior"])) for r in test])
    true = torch.stack([torch.stack((r["exact_native"], r["exact"][1:])) for r in test])
    for mode, model in models.items():
        estimate = simplex(model(design(test, mode)))
        check[mode] = dict(
            native_tv=tv(estimate, actual).mean(0).mean(-1).tolist(),
            exact_state_tv=float(tv(estimate[:, 1], true[:, 1]).mean()),
        )
    for mode in ("bayes_decoded", "bayes_exact"):
        estimate = bayes(test, exact=mode == "bayes_exact")
        check[mode] = dict(
            native_tv=tv(estimate, actual).mean(0).mean(-1).tolist(),
            exact_state_tv=float(tv(estimate[:, 1], true[:, 1]).mean()),
        )
    close = []
    for pair in plan["close"]:
        a, b = [by_name[h] for h in pair["pair"]]
        close.append(
            dict(
                pair,
                native_fork_tv=tv(a["native"], b["native"]).tolist(),
                clean_prefill_tv=float(tv(a["pre"], b["pre"])),
            )
        )
    return by_name, models, residual, dict(fit=len(train), test=len(test), scores=check, close_pairs=close)


def bayes(rows, *, exact=False, key="belief"):
    output = []
    for r in rows:
        x = t(r["exact"][0] if exact else r[key])
        a, b = semantic_follow("mess3", x, {})
        output.append(torch.stack((a[:, 0], b[:, 0])))
    return torch.stack(output)


def model_effects(rows, models, residual):
    arms = ("writer", "writer_complement", "v_insert_axis", "v_remove_axis", "restore_all", "learned8")
    result = {}
    for arm in arms:
        subset = [r for r in rows if r["role"] == "anchor" and r["arm"] == arm]
        if not subset:
            continue
        y = [
            torch.stack((t(r["native"]) - t(r["clean"]), t(r["posterior"]) - t(r["clean_posterior"])))
            for r in subset
        ]
        y = torch.stack(y)
        v = dict(no_change=torch.zeros_like(y))
        v["bayes"] = bayes(subset, key="verified") - bayes(subset, key="verified_clean")
        for mode in ("simplex", "simplex_last", "augmented"):
            base = torch.stack(
                [
                    features(r["recipient"], r["verified_clean"], r["clean_writer"], r["pre"], residual, mode)
                    for r in subset
                ]
            )
            edited = torch.stack(
                [
                    features(r["recipient"], r["verified"], r["writer"], r["pre"], residual, mode)
                    for r in subset
                ]
            )
            v[mode] = simplex(models[mode](edited)) - simplex(models[mode](base))
        branch_effect = tv(y[:, 0], torch.zeros_like(y[:, 0])) >= MIN_EFFECT
        scores = {}
        for k, z in v.items():
            ok = (z[:, 0] * y[:, 0]).sum(-1) > 0
            scores[k] = dict(
                mean_tv=tv(y, z).mean(0).mean(-1).tolist(),
                substantial_native_error=float(tv(y[:, 0], z[:, 0])[branch_effect].mean())
                if branch_effect.any()
                else None,
                substantial_native_direction=int((ok & branch_effect).sum()),
            )
        result[arm] = dict(n=len(subset), substantial_branches=int(branch_effect.sum()), scores=scores)
    return result


def intervention_trained(rows, residual):
    """Fit changes directly on separate writer interventions, with zero mapped to zero."""
    _, basis = residual
    arms = ("writer", "writer_complement")
    train = [r for r in rows if r["role"] == "effects" and r["arm"] in arms]
    test = [r for r in rows if r["role"] in ("anchor", "close") and r["arm"] in arms]
    if not train or not test:
        return {}

    def feature(r, enriched):
        belief = t(r["verified"]) - t(r["verified_clean"])
        if not enriched:
            return belief
        change = (t(r["writer"]) - t(r["clean_writer"])).flatten()
        return torch.cat((belief, change @ basis))

    def targets(items):
        return torch.stack(
            [
                torch.stack((t(r["native"]) - t(r["clean"]), t(r["posterior"]) - t(r["clean_posterior"])))
                for r in items
            ]
        )

    y = targets(train)
    actual = targets(test)
    prediction = {"unchanged": torch.zeros_like(actual)}
    for name, enriched in (("simplex", False), ("augmented", True)):
        x = torch.stack([feature(r, enriched) for r in train])
        z = torch.stack([feature(r, enriched) for r in test])
        scale = x.square().mean(0).sqrt().clamp_min(1e-4)
        model = fit(torch.cat((x, -x)) / scale, torch.cat((y, -y)), 0.35)
        prediction[name] = model(z / scale)
    result = {}
    for role in ("anchor", "close"):
        result[role] = {}
        for arm in arms:
            ix = [i for i, r in enumerate(test) if r["role"] == role and r["arm"] == arm]
            if ix:
                result[role][arm] = dict(
                    n=len(ix),
                    scores={
                        k: tv(v[ix], actual[ix]).mean(0).mean(-1).tolist() for k, v in prediction.items()
                    },
                )
    return result


def complement_checks(rows, prior):
    heads = torch.load(prior / "heads.pt", map_location="cpu", weights_only=True)
    groups = records_by(rows)
    checks = []
    for key, v in groups.items():
        r = v.get("writer_complement")
        if r is None or r["role"] == "effects":
            continue
        clean = t(r["clean_writer"]).flatten()
        patched = t(r["writer"]).flatten()
        natural = t(v["writer"]["writer"]).flatten()
        changes = []
        for name in ("design", "verify"):
            lin = heads[name]
            out = F.linear(
                torch.stack((clean, patched)), lin["1.weight"].float(), lin["1.bias"].float()
            ).softmax(-1)
            changes.append(float(tv(*out)))
        checks.append(
            dict(
                pair=key,
                role=r["role"],
                head_drift=changes,
                norm_ratio=float((clean - patched).norm() / (clean - natural).norm()),
                native_tv=tv(t(r["native"]), t(r["clean"])).tolist(),
                posterior_tv=tv(t(r["posterior"]), t(r["clean_posterior"])).tolist(),
            )
        )
    return checks


def records_by(rows):
    table = defaultdict(dict)
    for r in rows:
        table[r["recipient"], r["donor"]][r["arm"]] = r
    return table


def verified(r):
    a, b = t(r["goal"][0]), t(r["target"][0])
    p, q = t(r["verified_clean"]), t(r["verified"])
    contrast = b - a
    gain = float((q - p) @ contrast / contrast.square().sum().clamp_min(1e-8))
    return gain, float(tv(p, a)) <= 0.10 and float(tv(q, b)) <= 0.10 and gain >= 0.80


def projection_along(x, target):
    return float((x @ target) / target.square().sum().clamp_min(1e-9))


def source_trace(rows):
    groups = records_by(rows)
    stages = defaultdict(list)
    for g in groups.values():
        r = g["writer"]
        if r["role"] != "anchor":
            continue
        b0, b1 = t(r["goal"][0]), t(r["target"][0])
        v = r["sites"]["verify"]
        c = g["identity"]["sites"]["verify"]
        for k in v:
            if k not in c:
                continue
            field = k.split(".")[-1]
            stages[field].append(projection_along(t(v[k]) - t(c[k]), b1 - b0))
            stages["site." + k].append(stages[field][-1])
            if field == "write":
                stages[k.split(".", 1)[-1]].append(stages[field][-1])
            if k.startswith("0."):
                stages["first." + k[2:]].append(stages[field][-1])
    return {k: float(t(v).mean()) for k, v in stages.items()}


def summarize_replays(rows):
    groups = records_by(rows)
    effect = {}
    for role in ("anchor", "close", "effects"):
        names = {key for key, v in groups.items() if next(iter(v.values()))["role"] == role}
        arms = sorted({arm for key in names for arm in groups[key]})
        summary = {}
        for arm in arms:
            if arm == "identity":
                continue
            pairs = []
            for n in sorted(names):
                s = groups[n]
                if arm not in s:
                    continue
                r = s[arm]
                base = s["writer"]
                e = tv(t(r["native"]), t(r["clean"]))
                decoded = tv(t(r["posterior"]), t(r["clean_posterior"]))
                native_diff = tv(t(r["native"]), t(r.get("batch_writer_native", base["native"])))
                semantic_diff = tv(t(r["posterior"]), t(r.get("batch_writer_posterior", base["posterior"])))
                gain, qualified = verified(r)
                pairs.append(
                    dict(
                        label=n,
                        native=e.tolist(),
                        decoded=decoded.tolist(),
                        relative_to_writer=native_diff.tolist(),
                        decoded_rel_writer=semantic_diff.tolist(),
                        gain=gain,
                        verified=qualified,
                        preserved_site=float(tv(t(r["verified"]), t(r["verified_clean"]))),
                        clean_shift=float(tv(t(r["clean"]), t(base["clean"])).mean()),
                        target_shift=float(tv(t(r["goal"][0]), t(r["target"][0]))),
                    )
                )
            average = lambda k: float(t([s[k] for s in pairs]).mean())
            summary[arm] = dict(
                rows=len(pairs),
                native_tv=average("native"),
                decoded_tv=average("decoded"),
                native_vs_writer_tv=average("relative_to_writer"),
                decoded_vs_writer_tv=average("decoded_rel_writer"),
                verified=int(sum(r["verified"] for r in pairs)),
                writer_gain=average("gain"),
                writer_readout_tv=average("preserved_site"),
                clean_change=average("clean_shift"),
                by_pair=pairs,
            )
        effect[role] = summary
    paths = {}
    candidates = [v for v in groups.values() if v["writer"]["role"] == "anchor"]
    for arm in ("v_insert_axis", "v_insert_null", "v_remove_axis", "v_remove_null", "restore_v"):
        detail = []
        for v in candidates:
            r = v[arm]
            key0 = f"{r['input_edit_layer']}.{r['input_edit_channel']}.input"
            removing = "remove" in arm or arm == "restore_v"
            writer_site = t(r.get("batch_writer_site", v["writer"]["sites"]["verify"][key0]))
            clean_site = t(r.get("batch_clean_site", v["identity"]["sites"]["verify"][key0]))
            writer_p = t(r.get("batch_writer_native", v["writer"]["native"]))
            writer_q = t(r.get("batch_writer_posterior", v["writer"]["posterior"]))
            clean_p = t(r["clean"])
            clean_q = t(r["clean_posterior"])
            contrast = writer_site - clean_site
            incremental = t(r["sites"]["verify"][key0]) - (writer_site if removing else clean_site)
            gain = float(incremental @ contrast / contrast.square().sum().clamp_min(1e-9))
            dp = t(r["native"]) - (writer_p if removing else clean_p)
            dq = t(r["posterior"]) - (writer_q if removing else clean_q)
            coherent = dq * (writer_q - clean_q)
            direction = dp * (writer_p - clean_p)
            desired = -1 if removing else 1
            n_tv = tv(dp, torch.zeros_like(dp))
            q_tv = tv(dq, torch.zeros_like(dq))
            weighted = (
                (coherent.sum(-1) * desired > 0)
                & (direction.sum(-1) * desired > 0)
                & (n_tv >= 0.01)
                & (q_tv >= 0.015)
            )
            a0, b0 = semantic_follow("mess3", t(r["goal"][0]), {})
            a1, b1 = semantic_follow("mess3", t(r["target"][0]), {})
            p_goal = a1[:, 0] - a0[:, 0]
            q_goal = b1[:, 0] - b0[:, 0]
            is_bayes = (
                ((dp * p_goal).sum(-1) * desired > 0)
                & ((dq * q_goal).sum(-1) * desired > 0)
                & (n_tv >= 0.01)
                & (q_tv >= 0.015)
            )
            detail.append(
                dict(
                    pair=[r["recipient"], r["donor"]],
                    input_projection=gain,
                    native_tv=float(n_tv.mean()),
                    posterior_tv=float(q_tv.mean()),
                    joint=int(weighted.sum()),
                    joint_bayes=int(is_bayes.sum()),
                    aligned_writer=weighted.tolist(),
                    aligned_bayes=is_bayes.tolist(),
                    native_by_branch=n_tv.tolist(),
                    posterior_by_branch=q_tv.tolist(),
                )
            )
        paths[arm] = dict(
            input_projection=float(t([r["input_projection"] for r in detail]).mean()),
            native_tv=float(t([r["native_tv"] for r in detail]).mean()),
            posterior_tv=float(t([r["posterior_tv"] for r in detail]).mean()),
            joint_branches=sum(r["joint"] for r in detail),
            joint_bayes_branches=sum(r["joint_bayes"] for r in detail),
            rows=detail,
            bidirectional_pairs=sum(
                r["joint"] == 3 and any(z["pair"] == r["pair"][::-1] and z["joint"] == 3 for z in detail)
                for r in detail
            )
            // 2,
        )
    return effect, paths


def axis_gates(paths):
    """Require the same evidence, both directions, and a stronger axis than matched null."""
    result = {}
    for action in ("insert", "remove"):
        a = paths[f"v_{action}_axis"]["rows"]
        n = {tuple(x["pair"]): x for x in paths[f"v_{action}_null"]["rows"]}
        flagged = {}
        for r in a:
            key = tuple(r["pair"])
            base = n[key]
            consumed = r["input_projection"] * (1 if action == "insert" else -1)
            evidence = t(r["aligned_bayes"]).bool()
            evidence &= t(r["native_by_branch"]) > t(base["native_by_branch"])
            evidence &= t(r["posterior_by_branch"]) > t(base["posterior_by_branch"])
            if consumed < 0.25 or consumed <= abs(base["input_projection"]):
                evidence &= False
            flagged[key] = evidence
        result[action] = dict(
            branches=sum(int(x.sum()) for x in flagged.values()),
            same_evidence_both_directions=sum(int((v & flagged[k[::-1]]).sum()) for k, v in flagged.items())
            // 2,
        )
    return result


def summarize_duplicate(rows):
    detail = []
    for r in rows:
        p = t(r["native"])
        b = t(r["head_beliefs"])
        d = t(r["tv_duplicate"])
        normed = r["norm_ratio"]
        actual = tv(p[2], p[0])
        same_coords = tv(b[:, 2], b[:, 0])
        qualified = (actual > d.max(0).values + 0.005) & (same_coords.max() <= 0.002)
        detail.append(
            dict(
                pair=[r["recipient"], r["donor"]],
                role=r["role"],
                norm_ratio=normed,
                posterior_drift=same_coords.tolist(),
                native=actual.tolist(),
                duplicates=d.tolist(),
                distinguishable=int(qualified.sum()),
                natural=tv(p[1], p[0]).tolist(),
            )
        )
    return dict(
        maximum_duplicate_tv=max(max(max(a) for a in r["duplicates"]) for r in detail),
        maximum_head_tv=max(max(r["posterior_drift"]) for r in detail),
        mean_complement_tv=float(t([r["native"] for r in detail]).mean()),
        mean_writer_tv=float(t([r["natural"] for r in detail]).mean()),
        branches=sum(r["distinguishable"] for r in detail),
        n=len(detail) * 3,
        pairs=detail,
    )


def matched_masks(rows):
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    result = {}
    for arm, items in by_arm.items():
        before_p = torch.stack([tv(t(r["batch_writer_native"]), t(r["clean"])) for r in items])
        after_p = torch.stack([tv(t(r["native"]), t(r["clean"])) for r in items])
        before_q = torch.stack([tv(t(r["batch_writer_posterior"]), t(r["clean_posterior"])) for r in items])
        after_q = torch.stack([tv(t(r["posterior"]), t(r["clean_posterior"])) for r in items])
        result[arm] = dict(
            native_before=float(before_p.mean()),
            native_after=float(after_p.mean()),
            decoded_before=float(before_q.mean()),
            decoded_after=float(after_q.mean()),
            joint_branch_recovery=int(((after_p < before_p) & (after_q < before_q)).sum()),
        )
    return result


def activation_oracle(rows, mask):
    arms = (
        "writer",
        "writer_complement",
        "v_remove_axis",
        "v_remove_null",
        "v_insert_axis",
        "v_insert_null",
        "restore_v",
        "restore_first",
        "restore_last",
        "restore_all",
        "learned8",
        "complement8",
        "random8_0",
        "random8_1",
    )
    train = [r for r in rows if r["role"] == "effects" and r["arm"] in arms]
    test = [r for r in rows if r["role"] == "anchor" and r["arm"] in arms]
    if not train or not test:
        return {}
    chosen = t(mask["indices"][:8]).long()
    random = [
        torch.randperm(len(mask["indices"]), generator=torch.Generator().manual_seed(i))[:8]
        for i in (3479, 7191)
    ]

    def design(items, mode):
        packed = []
        for r in items:
            arm = F.one_hot(torch.tensor(arms.index(r["arm"])), len(arms)).float()
            clean = torch.cat((arm, t(r["pre"]), t(r["clean"]).flatten()))
            if mode == "recipe":
                packed.append(arm)
            elif mode == "clean":
                packed.append(clean)
            elif mode == "writer":
                packed.append(torch.cat((clean, t(r["verified"]) - t(r["verified_clean"]))))
            else:
                v = t(r["unit_delta"])
                if mode == "learned":
                    v = v[chosen]
                elif mode.startswith("random"):
                    v = v[random[int(mode[-1])]]
                packed.append(torch.cat((clean, v.flatten())))
        return torch.stack(packed)

    def outcome(items):
        return torch.stack([t(r["native"]) - t(r["clean"]) for r in items])

    y = outcome(train)
    true = outcome(test)
    pred = {"unchanged": torch.zeros_like(true)}
    for mode in ("recipe", "clean", "writer", "all", "learned", "random0", "random1", "shuffled"):
        m = "all" if mode == "shuffled" else mode
        x, z = (design(rr, m) for rr in (train, test))
        if mode == "shuffled":
            lookup = {(r["recipient"], r["donor"], r["arm"]): i for i, r in enumerate(test)}
            j = [lookup.get((r["donor"], r["recipient"], r["arm"]), i) for i, r in enumerate(test)]
            z[:, -144:] = z[j, -144:]
        model = fit(x, y, 0.25)
        pred[mode] = model(z)
    active = tv(true, torch.zeros_like(true)) >= MIN_EFFECT
    return {
        k: dict(
            tv=float(tv(true, v).mean()),
            substantial_error=float(tv(true, v)[active].mean()) if active.any() else None,
            substantial_count=int(active.sum()),
            substantial_direction=int((((true * v).sum(-1) > 0) & active).sum()),
            writer_tv=float(tv(true, v)[[r["arm"] == "writer" for r in test]].mean()),
        )
        for k, v in pred.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--clean-only", action="store_true")
    a = p.parse_args()
    _, models, residual, control = fit_clean(a.out, a.prior)
    (a.out / "clean_summary.json").write_text(json.dumps(control, indent=2, allow_nan=False) + "\n")
    if not a.clean_only:
        cases = read(a.out / "replays.jsonl")
        effect, paths = summarize_replays(cases)
        result = dict(
            clean=control,
            reader_replay=effect,
            path_geometry=paths,
            path_gates=axis_gates(paths),
            reader_trace=source_trace(cases),
            clean_trained_updates=model_effects(cases, models, residual),
            intervention_trained_updates=intervention_trained(cases, residual),
            complement_checks=complement_checks(cases, a.prior),
            oracle=activation_oracle(cases, json.loads((a.out / "mask.json").read_text())),
            maximum_layout_drift=max(r["layout_drift"] for r in cases),
            rows=len(cases),
        )
        if (a.out / "extra_sites.jsonl").exists():
            extra = defaultdict(list)
            for r in read(a.out / "extra_sites.jsonl"):
                extra[r["candidate"]].append(r)
            result["same_batch_masks"] = matched_masks(extra.pop("mask_same_batch", []))
            result["additional_sites"] = {}
            for k, r in extra.items():
                effects, paths = summarize_replays(r)
                result["additional_sites"][k] = dict(
                    site=[r[0]["input_edit_layer"], r[0]["input_edit_channel"]],
                    replay=effects["anchor"],
                    paths=paths,
                    gates=axis_gates(paths),
                )
        if (a.out / "duplicate_controls.jsonl").exists():
            result["duplicate_controls"] = summarize_duplicate(read(a.out / "duplicate_controls.jsonl"))
        (a.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
