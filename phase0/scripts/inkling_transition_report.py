"""Score independent state setting, native transition predictions, and held-out restoration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_transition import probe, simplex


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def tensor(r, key):
    return torch.tensor(r[key]).float()


def tv(a, b):
    return 0.5 * (a - b).abs().sum(dim=-1)


def direction(actual, expected):
    return (actual * expected).sum(dim=-1)


def magnitude_agrees(actual, expected):
    target_size = tv(expected, torch.zeros_like(expected))
    return (target_size >= 0.005) & (tv(actual, expected) <= 0.50 * target_size)


def arithmetic(rows):
    summary = {}
    for arm, items in rows.items():
        if arm == "repeat":
            continue
        a = [r for r in items if r["qualified"]]
        out = {}
        for name, cases in (
            ("all", items),
            ("qualified", a),
            ("paired_qualified", [r for r in a if r.get("paired_qualified", False)]),
        ):
            if not cases:
                continue
            step, source, exact, controls, set_ok = 0, 0, 0, 0, 0
            joint = set()
            for r in cases:
                state = int(
                    tensor(r, "target" if arm not in ("identity", "null", "same") else "state").argmax()
                )
                if arm == "alternate":
                    state = int(tensor(r, "alternate_target").argmax())
                own = r["goals"]
                goals = [state - 2, 10 - state, *own[2:5], state]
                pred = [r["ids"].index(v[0]) if v[0] in r["ids"] else -1 for v in r["argmax"]]
                mass = [v[0] for v in r["mass"]]
                correct = [p == g and m >= 0.35 for p, g, m in zip(pred, goals, mass, strict=True)]
                witness = (
                    tensor(r, "estimate")[state] >= 0.50 and int(tensor(r, "estimate").argmax()) == state
                )
                step += int(all(correct[:2]))
                source += int(all(correct[2:4]))
                controls += int(all(correct[2:5]))
                exact += int(correct[5])
                set_ok += int(witness)
                if witness and all(correct) and tensor(r, "base_estimate")[own[5]] >= 0.50:
                    joint.add((r["recipient"], r["donor"]))
            out[name] = dict(
                rows=len(cases),
                state_verified=set_ok,
                native_state=exact,
                both_branches=step,
                raw_operands=source,
                controls=controls,
                joint=len(joint),
                both_directions=sum((b, a) in joint for a, b in joint) // 2,
                nontrivial_control=sum(
                    r.get("same" if arm == "same" else "alternate") not in (None, r["recipient"], r["donor"])
                    for r in cases
                )
                if arm in ("same", "alternate")
                else None,
            )
        summary[arm] = out
    return summary


def belief(rows, baseline):
    summary = {}
    for arm, items in rows.items():
        if arm == "repeat":
            continue
        if arm in ("same", "alternate"):
            separations = [
                float(
                    tv(tensor(r, "state"), tensor(r, "same_target" if arm == "same" else "alternate_target"))
                )
                for r in items
            ]
        else:
            separations = None
        base = torch.stack([tensor(r, "base_estimate") for r in items])
        state = torch.stack([tensor(r, "state") for r in items])
        intended = torch.stack([tensor(r, "target") for r in items])
        target_gap = intended - state
        pred = torch.stack([tensor(r, "estimate") for r in items])
        movement = direction(pred - base, target_gap) / target_gap.square().sum(-1).clamp_min(1e-8)
        control = arm in ("identity", "null", "same")
        if arm == "alternate":
            intended = torch.stack([tensor(r, "alternate_target") for r in items])
            target_gap = intended - state
            movement = direction(pred - base, target_gap) / target_gap.square().sum(-1).clamp_min(1e-8)
        if control:
            intended = state
        qualified = (
            (tv(base, state) <= 0.10)
            & (tv(pred, intended) <= 0.10)
            & ((movement >= 0.60) if not control else (tv(pred, base) <= 0.05))
        )
        natural = torch.stack([tensor(r, "native") - tensor(r, "clean") for r in items])
        predicted = torch.stack([tensor(r, "oracle") - tensor(r, "oracle_clean") for r in items])
        observed_post = torch.stack(
            [
                tensor(r, "decoded_post") - tensor(baseline[r["recipient"], r["donor"]], "decoded_post")
                for r in items
            ]
        )
        predicted_post = torch.stack(
            [tensor(r, "analytic_post") - tensor(r, "analytic_clean_post") for r in items]
        )
        reference_key = (
            "alternate_post" if arm == "alternate" and "alternate_post" in items[0] else "expected_post"
        )
        exact = torch.stack([tensor(r, reference_key) - tensor(r, "clean_post") for r in items])
        close_post = (
            tv(
                torch.stack([tensor(r, "decoded_post") for r in items]),
                torch.stack([tensor(r, reference_key) for r in items]),
            )
            <= 0.10
        )
        if arm == "same" and separations:
            summary[arm + "_group_true_tv"] = sum(separations) / len(separations)
        strong = tv(predicted, torch.zeros_like(predicted)) >= 0.005
        both = []
        joint = []
        for i in (0, 1):
            success = direction(natural[:, :, i], predicted[:, :, i]) > 0
            pass_update = direction(observed_post[:, :, i], exact[:, :, i]) > 0
            both.append([int((success & strong[:, :, i]).sum()), int(strong[:, :, i].sum())])
            joint.append(
                int((qualified & (success & strong[:, :, i] & pass_update).all(1)).sum())
                if not control
                else 0
            )
        summary[arm] = dict(
            rows=len(items),
            clean_posterior_tv=float(tv(base, state).mean()),
            independent_target_tv=float(tv(pred, intended).mean()),
            intended_displacement=float(movement.mean()),
            verified=int(qualified.sum()),
            decoded_update_tv=float(tv(observed_post, predicted_post).mean()),
            clean_post_decoder_tv=tv(
                torch.stack([tensor(baseline[r["recipient"], r["donor"]], "decoded_post") for r in items]),
                torch.stack([tensor(r, "clean_post") for r in items]),
            )
            .mean(0)
            .mean(0)
            .tolist(),
            decoded_update_fraction=(direction(observed_post, exact) / exact.square().sum(-1).clamp_min(1e-9))
            .mean(0)
            .mean(0)
            .tolist()
            if not control
            else None,
            native_null_tv=tv(natural, torch.zeros_like(natural)).mean(0).mean(0).tolist(),
            native_analytic_tv=tv(natural, predicted).mean(0).mean(0).tolist(),
            native_direction=both,
            joint=joint,
            joint_two_transitions=int(
                (
                    qualified
                    & (direction(natural, predicted) > 0).all(1).all(1)
                    & strong.all(1).all(1)
                    & (direction(observed_post, exact) > 0).all(1).all(1)
                ).sum()
            )
            if not control
            else 0,
            magnitude_joint_two_transitions=int(
                (
                    qualified
                    & (
                        magnitude_agrees(natural, predicted)
                        & magnitude_agrees(observed_post, exact)
                        & close_post
                    )
                    .flatten(1)
                    .all(1)
                ).sum()
            )
            if not control
            else 0,
            verified_rows=[
                r["recipient"] + "/" + r["donor"] for r, ok in zip(items, qualified, strict=True) if ok
            ],
            native_clean_forecast_tv=tv(
                torch.stack([tensor(r, "clean") for r in items]),
                torch.stack([tensor(r, "goals") for r in items]),
            )
            .mean(0)
            .mean(0)
            .tolist(),
        )
        if "design_estimate" in items[0]:
            disagreement = tv(pred, torch.stack([tensor(r, "design_estimate") for r in items]))
            summary[arm]["selective"] = [
                dict(
                    threshold=cutoff,
                    coverage=int((disagreement <= cutoff).sum()),
                    verified=int((qualified & (disagreement <= cutoff)).sum()),
                )
                for cutoff in (0.05, 0.10)
            ]
    return summary


def restoration(train, test):
    summary = {}
    for arm, items in test.items():
        if arm in ("identity", "dense"):
            continue
        effects = []
        for r in items:
            ref = train[r["recipient"], r["donor"]]
            base = tensor(r, "clean")
            dense = tv(tensor(ref, "native"), base)
            value = tv(tensor(r, "native"), base)
            effects.append(torch.stack((dense, value)))
        by_stage = torch.stack(effects).mean(0)
        total, diff = by_stage.flatten(1).mean(-1).tolist()
        summary[arm] = dict(
            n=len(items),
            dense_tv=total,
            residual_tv=diff,
            recovery=1 - diff / max(total, 1e-9),
            tv_by_branch=by_stage.tolist(),
        )
    return summary


def effects(rows, order, random):
    kinds = ("identity", "natural", "projected", "set", "null", "same", "alternate")
    train = [r for r in rows if r["split"] == "effects" and r["arm"] in kinds]
    test = [r for r in rows if r["split"] == "test" and r["arm"] in kinds]

    def vector(r, mode):
        z = torch.cat(
            (
                F.one_hot(torch.tensor(kinds.index(r["arm"])), len(kinds)),
                tensor(r, "clean").flatten(),
                tensor(r, "design_pre"),
                tensor(r, "donor_pre"),
            )
        ).float()
        if mode == "recipe":
            return z[: len(kinds)]
        if mode == "clean":
            return z
        weights = tensor(r, "contributions")
        if mode in ("selected", "random"):
            weights = weights[order[:4] if mode == "selected" else random]
        if mode == "norm":
            return torch.cat((z, torch.tensor([r["edit_norm"]]).log1p()))
        return torch.cat((z, simplex(tensor(r, "raw_base") + weights.sum(0)), tensor(r, "base_estimate")))

    by_arm = {}
    if not train or not test:
        return by_arm
    truth = torch.stack([tensor(r, "native") - tensor(r, "clean") for r in test])
    y = torch.stack([tensor(r, "native") - tensor(r, "clean") for r in train]).flatten(1)
    for mode in (
        "unchanged",
        "analytic",
        "recipe",
        "clean",
        "norm",
        "geometry",
        "selected",
        "random",
        "shuffled",
    ):
        if mode == "analytic":
            predicted = torch.stack([tensor(r, "oracle") - tensor(r, "oracle_clean") for r in test])
        elif mode == "unchanged":
            predicted = torch.zeros_like(truth)
        else:
            features = "geometry" if mode == "shuffled" else mode
            x = torch.stack([vector(r, features) for r in train])
            z = torch.stack([vector(r, features) for r in test])
            if mode == "shuffled":
                lookup = {(r["recipient"], r["donor"], r["arm"]): i for i, r in enumerate(test)}
                perm = [lookup.get((r["donor"], r["recipient"], r["arm"]), i) for i, r in enumerate(test)]
                z[:, -2 * len(test[0]["estimate"]) :] = z[perm, -2 * len(test[0]["estimate"]) :]
            w, b = probe(x, y, 0.25)
            predicted = (z @ w + b).reshape_as(truth)
        loss = tv(predicted, truth).flatten(1).mean(1)
        by_arm[mode] = {
            arm: float(loss[[i for i, r in enumerate(test) if r["arm"] == arm]].mean()) for arm in kinds
        }
        by_arm[mode]["all"] = float(loss.mean())
    return by_arm


def summarize_anchor(folder):
    rows = read(folder / "replays.jsonl")
    result = {}
    for d in (3, 5, 7, 10):
        uniq = {(r["recipient"], r["donor"], r["arm"]): r for r in rows if r["depth"] == d}
        by_arm = {}
        for arm in ("writer", "restore_all", "null"):
            edits = [r for (_, _, k), r in uniq.items() if k == arm]
            if not edits:
                continue
            x, e, p, q = (
                torch.stack([tensor(r, k) for r in edits])
                for k in ("verified", "baseline", "state", "target")
            )
            progress = direction(x - e, q - p) / (q - p).square().sum(-1)
            set_ok = (progress >= 0.80) & (tv(x, q) <= 0.10) & (tv(e, p) <= 0.10)
            clean = [uniq[r["recipient"], r["donor"], "identity"] for r in edits]
            z = torch.stack(
                [tensor(r, "native") - tensor(c, "native") for r, c in zip(edits, clean, strict=True)]
            )
            dec = torch.stack(
                [tensor(r, "decoded") - tensor(c, "decoded") for r, c in zip(edits, clean, strict=True)]
            )
            analytic = torch.stack([tensor(r, "analytic") - tensor(r, "clean_analytic") for r in edits])
            expected = torch.stack([tensor(r, "exact_target") - tensor(r, "exact_clean") for r in edits])
            strong = tv(analytic, torch.zeros_like(analytic)) >= 0.005
            native = direction(z, analytic) > 0
            posterior = direction(dec, expected) > 0
            consistent = native & posterior & strong
            close_post = (
                tv(
                    torch.stack([tensor(r, "decoded") for r in edits]),
                    torch.stack([tensor(r, "exact_target") for r in edits]),
                )
                <= 0.10
            )
            zeros = torch.zeros_like(z)
            by_arm[arm] = dict(
                rows=len(edits),
                verified=int(set_ok.sum()),
                progress=float(progress.mean()),
                native_effect=tv(z, zeros).mean(0).mean(0).tolist(),
                analytic_error=tv(z, analytic).mean(0).mean(0).tolist(),
                native_direction=(native & strong).sum(0).sum(0).tolist(),
                native_direction_n=strong.sum(0).sum(0).tolist(),
                posterior_direction=posterior.sum(0).sum(0).tolist(),
                decoded_update_fraction=(direction(dec, expected) / expected.square().sum(-1).clamp_min(1e-9))
                .mean(0)
                .mean(0)
                .tolist(),
                joint_per_step=(consistent.all(1) & set_ok[:, None]).sum(0).tolist(),
                joint_both=int((consistent.all(1).all(1) & set_ok).sum()),
                magnitude_joint_both=int(
                    (
                        set_ok
                        & (magnitude_agrees(z, analytic) & magnitude_agrees(dec, expected) & close_post)
                        .flatten(1)
                        .all(1)
                    ).sum()
                ),
                native_forecast_control=tv(
                    torch.stack([tensor(c, "native") for c in clean]),
                    torch.stack([tensor(c, "clean_analytic") for c in clean]),
                )
                .mean(0)
                .mean(0)
                .tolist(),
                clean_post_decoder_tv=tv(
                    torch.stack([tensor(c, "decoded") for c in clean]),
                    torch.stack([tensor(c, "exact_clean") for c in clean]),
                )
                .mean(0)
                .mean(0)
                .tolist(),
            )
        result[d] = by_arm
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def summarize(folder):
    settings = json.loads((folder / "settings.json").read_text())
    rows = read(folder / "replays.jsonl")
    mask_path = folder / "mask.json"
    if not mask_path.exists():
        return
    mask = json.loads(mask_path.read_text())
    grouped = defaultdict(list)
    index = {}
    for r in rows:
        if r["split"] == "test":
            grouped[r["arm"]].append(r)
        if r["arm"] == "identity":
            index[r["recipient"], r["donor"]] = r
    if settings["task"] == "arithmetic":
        eligible = {}
        for key, clean in index.items():
            eligible[key] = all(
                t[0] == clean["ids"][g] and m[0] >= 0.35 and p[g] >= 0.60
                for g, t, m, p in zip(
                    clean["goals"], clean["argmax"], clean["mass"], clean["native"], strict=True
                )
            )
        for r in rows:
            a, b = r["recipient"], r["donor"]
            r["qualified"] = eligible[a, b]
            r["paired_qualified"] = eligible[a, b] and eligible.get((b, a), False)
        validation = arithmetic(grouped)
    else:
        validation = belief(grouped, index)
    grouped_masks = defaultdict(list)
    for r in read(folder / "masks.jsonl"):
        if r["split"] == "test":
            grouped_masks[r["arm"]].append(r)
    dense = {(r["recipient"], r["donor"]): r for r in grouped_masks["dense"]}
    random = torch.randperm(len(settings["units"]), generator=torch.Generator().manual_seed(9181))[:4]
    payload = dict(
        state=validation,
        restoration=restoration(dense, grouped_masks),
        forecasts=effects(rows, mask["indices"], random),
        ranking=mask,
        test_directions=len(grouped["identity"]),
    )
    (folder / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--anchor", action="store_true")
    opts = p.parse_args()
    (summarize_anchor if opts.anchor else summarize)(opts.out)
