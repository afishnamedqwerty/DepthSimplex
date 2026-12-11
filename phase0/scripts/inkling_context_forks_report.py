"""Evaluate a belief-plus-context abstraction on independent single- and two-step counterfactuals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from inkling_transition import probe, simplex
from inkling_transition_cases import semantic_follow

MODES = ("recipe", "belief", "belief_logits", "belief_context", "joint_symbols", "joint_symbols_interaction")


def t(x):
    return torch.as_tensor(x).float()


def tv(a, b):
    return (a - b).abs().sum(-1) * 0.5


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def regression(x, y, penalty=0.40):
    scale = x.std(0, unbiased=False).clamp_min(0.025)
    w, b = probe(x / scale, y.flatten(1), penalty)
    return lambda v: simplex((t(v) / scale @ w + b).reshape(-1, *y.shape[1:]))


def recipe(r, step):
    # The categorical recipe is a fair baseline for the crossed donor. The third source
    # shares “swapped” with the first donor but its state can differ.
    return t(
        [
            r["writer"],
            r["e1"] != 0,
            step == 2 and r["e2"] != 0,
            r["writer"] * (r["e1"] != 0),
            step == 2 and r["e2"] != r["e1"],
        ]
    )


def prefix(r, mode):
    b = t(r["actual_b"])
    c = t(r["context1"]["verify"])
    p = t(r["pre"])
    if mode == "recipe":
        return recipe(r, 1)
    if mode == "belief":
        return b
    if mode == "belief_logits":
        return torch.cat((b, p))
    if mode == "belief_context":
        return torch.cat((b, p, c[:3]))
    if mode == "joint_symbols":
        return torch.cat((b, p, c))
    return torch.cat((b, p, c, torch.outer(b, c[:3]).flatten()))


def continuation(r, mode, stage1):
    # Branches each use only the state available after their own first observation.
    e = torch.eye(3)
    p, b = stage1[:, 0], stage1[:, 1]
    c2 = t(r["context2"]["verify"]).expand(3, -1)
    if mode == "recipe":
        return torch.cat((e, recipe(r, 2).expand(3, -1)), 1)
    if mode == "belief":
        return torch.cat((e, b), 1)
    if mode == "belief_logits":
        return torch.cat((e, b, p), 1)
    if mode == "belief_context":
        return torch.cat((e, b, p, c2[:, :3]), 1)
    if mode == "joint_symbols":
        return torch.cat((e, b, p, c2), 1)
    return torch.cat((e, b, p, c2, (b[:, :, None] * c2[:, None, :3]).flatten(1)), 1)


def data(r, step):
    return torch.stack((t(r[f"p{step}"]), t(r[f"decoded{step}"])), 1)


def fit(train, test):
    y1 = torch.stack([data(r, 1) for r in train])
    y2 = torch.cat([data(r, 2) for r in train])
    results = {}
    for mode in MODES:
        f1 = regression(torch.stack([prefix(r, mode) for r in train]), y1)
        first = f1(torch.stack([prefix(r, mode) for r in test]))
        z = torch.cat([continuation(r, mode, data(r, 1)) for r in train])
        f2 = regression(z, y2)
        conditioned = f2(torch.cat([continuation(r, mode, data(r, 1)) for r in test])).unflatten(0, (-1, 3))
        free = f2(torch.cat([continuation(r, mode, first[i]) for i, r in enumerate(test)])).unflatten(
            0, (-1, 3)
        )
        results[mode] = (first, free, conditioned)
    unchanged = []
    for r in test:
        p, q = semantic_follow("mess3", t(r["actual_b"]), {})
        unchanged.append(torch.stack((p, q), 2))  # observation x step x {native, posterior} x symbol
    z = torch.stack(unchanged)
    results["bayes"] = (z[:, :, 0], z[:, :, 1], z[:, :, 1])
    return results


def group_key(r):
    return r["recipient"], r["donor"], r["block"]


def baseline_indices(rows):
    # When comparing whole executions, preserve the same clean recipient and keep both evidence caches original.
    lookup = {group_key(r): i for i, r in enumerate(rows) if r["writer"] == r["e1"] == r["e2"] == 0}
    return [lookup[group_key(r)] for r in rows]


def quality(r):
    b = t(r["actual_b"])
    expected = t(r["expected_b"])
    c1 = t(r["context1"]["verify"])
    c2 = t(r["context2"]["verify"])
    return dict(
        state_tv=float(tv(b, expected)),
        context1_tv=float(tv(c1[:3], t(r["expected_c1"])[:3])),
        context2_tv=float(tv(c2[:3], t(r["expected_c2"])[:3])),
        context1_symbols=(
            c1[3:].unflatten(-1, (3, 3)).argmax(-1)
            == t(r["expected_c1"])[3:].unflatten(-1, (3, 3)).argmax(-1)
        ).tolist(),
        context2_symbols=(
            c2[3:].unflatten(-1, (3, 3)).argmax(-1)
            == t(r["expected_c2"])[3:].unflatten(-1, (3, 3)).argmax(-1)
        ).tolist(),
        candidate_mass=min(r["mass1"] + r["mass2"]),
    )


def qualification(rows):
    metadata = [quality(r) for r in rows]
    return dict(
        n=len(rows),
        writer_tv=sum(r["state_tv"] for r in metadata) / len(metadata),
        context_tv=sum(r["context1_tv"] + r["context2_tv"] for r in metadata) / (2 * len(metadata)),
        exact_context_slots=sum(sum(r["context1_symbols"]) + sum(r["context2_symbols"]) for r in metadata),
        context_slots=len(metadata) * 6,
        writer_qualified=sum(r["state_tv"] <= 0.10 for r in metadata),
        both_contexts_qualified=sum(max(r["context1_tv"], r["context2_tv"]) <= 0.10 for r in metadata),
        mass_pass=sum(r["candidate_mass"] >= 0.35 for r in metadata),
    )


def clean_check(rows):
    metadata = qualification(rows)
    native = []
    decoded = []
    for r in rows:
        true_p, true_q = semantic_follow("mess3", t(r["expected_b"]), {})
        native.append([tv(t(r[f"p{i + 1}"]), true_p[:, i]).mean() for i in (0, 1)])
        decoded.append([tv(t(r[f"decoded{i + 1}"]), true_q[:, i]).mean() for i in (0, 1)])
    metadata.update(native_tv=t(native).mean(0).tolist(), post_decode_tv=t(decoded).mean(0).tolist())
    return metadata


def interaction(block, outputs, ref):
    raw = []
    for group in block.values():
        if set(group) != set(((0, 0), (0, 1), (1, 0), (1, 1))):
            continue
        z00, z01, z10, z11 = (t(ref(group[k])[outputs]) for k in ((0, 0), (0, 1), (1, 0), (1, 1)))
        dx0, dx1 = z10 - z00, z11 - z01
        de0, de1 = z01 - z00, z11 - z10
        zero = torch.zeros_like(dx0)
        raw.append(
            torch.stack((tv(dx0, zero), tv(dx1, zero), tv(de0, zero), tv(de1, zero), tv(de1 - de0, zero)))
        )
    if not raw:
        return {}
    return dict(
        cases=len(raw),
        mean=torch.stack(raw).mean(0).mean(-1).tolist(),
        measures=[
            "writer_with_recipient_context",
            "writer_with_donor_context",
            "context_with_recipient_writer",
            "context_with_donor_writer",
            "interaction",
        ],
        per_case=torch.stack(raw).mean(-1).tolist(),
    )


def factorial(rows):
    blocks = defaultdict(dict)
    switch = defaultdict(dict)
    for r in rows:
        if r["block"] != "factorial":
            continue
        case = r["recipient"], r["donor"]
        if r["stage2"] == 0:
            blocks[case][r["writer"], r["e1"]] = r
        switch[case, r["writer"], r["e1"]][r["e2"]] = r
    stage1 = {k: interaction(blocks, k, lambda x: x) for k in ("p1", "decoded1")}
    stage2 = {k: interaction(blocks, k, lambda x: x) for k in ("p2", "decoded2")}
    t2 = []
    for key, x in switch.items():
        if set(x) != {0, 1}:
            continue
        a, b = x[0], x[1]
        assert all(a[k] == b[k] for k in ("p1", "decoded1", "actual_b", "context1", "mid_writer"))
        v = t(b["p2"]) - t(a["p2"])
        q = t(b["decoded2"]) - t(a["decoded2"])
        t2.append(
            dict(
                pair=key[0],
                writer=key[1],
                e1=key[2],
                native=tv(v, torch.zeros_like(v)).tolist(),
                decoded=tv(q, torch.zeros_like(q)).tolist(),
                same_first_output=True,
                conditional_top1_flip=(t(a["p2"]).argmax(-1) != t(b["p2"]).argmax(-1)).tolist(),
                vocabulary_top1_flip=[x != y for x, y in zip(a["top2"], b["top2"], strict=True)],
            )
        )
    return dict(
        first=stage1,
        persistent=stage2,
        late_switch=t2,
        late_native_tv=float(t([v["native"] for v in t2]).mean()),
        late_decoded_tv=float(t([v["decoded"] for v in t2]).mean()),
        late_native_over_one_pp=int((t([v["native"] for v in t2]) >= 0.01).sum()),
        late_conditional_top1_flips=int(t([v["conditional_top1_flip"] for v in t2]).sum()),
        late_vocabulary_top1_flips=int(t([v["vocabulary_top1_flip"] for v in t2]).sum()),
    )


def detailed_scores(rows, pred):
    all_true = [torch.stack([data(r, s) for r in rows]) for s in (1, 2)]
    identity = baseline_indices(rows)
    select = {
        "all": [i for i, r in enumerate(rows) if r["writer"] or r["e1"] or r["e2"]],
        "factorial": [
            i for i, r in enumerate(rows) if r["block"] == "factorial" and (r["writer"] or r["e1"] or r["e2"])
        ],
        "alternate": [
            i for i, r in enumerate(rows) if r["block"] == "alternate" and (r["writer"] or r["e1"] or r["e2"])
        ],
        "late_only": [
            i
            for i, r in enumerate(rows)
            if r["block"] == "factorial" and r["e2"] != r["e1"] and r["writer"] == 0 and r["e1"] == 0
        ],
        "verified": [
            i
            for i, r in enumerate(rows)
            if (r["writer"] or r["e1"] or r["e2"])
            and max(quality(r)[k] for k in ("state_tv", "context1_tv", "context2_tv")) <= 0.10
            and quality(r)["candidate_mass"] >= 0.35
        ],
    }
    p = {}
    for subset, ix in select.items():
        if not ix:
            continue
        y1, y2 = all_true
        d1, d2 = y1 - y1[identity], y2 - y2[identity]
        scores = {}
        for k, (s1, s2, teacher) in [
            *pred.items(),
            ("unchanged", (torch.zeros_like(y1), torch.zeros_like(y2), torch.zeros_like(y2))),
        ]:
            z1 = s1 - s1[identity]
            z2 = s2 - s2[identity]
            z2t = teacher - teacher[identity]
            e1, e2 = tv(z1[ix], d1[ix]), tv(z2[ix], d2[ix])
            valid = (tv(d1[ix], torch.zeros_like(d1[ix])) >= 0.015).all(-1) & (
                tv(d2[ix], torch.zeros_like(d2[ix])) >= 0.015
            ).all(-1)
            joint = (
                (e1 <= 0.5 * tv(d1[ix], torch.zeros_like(d1[ix]))).all(-1)
                & (e2 <= 0.5 * tv(d2[ix], torch.zeros_like(d2[ix]))).all(-1)
                & valid
            )
            scores[k] = dict(
                tv1=e1.mean(0).mean(0).tolist(),
                tv2=e2.mean(0).mean(0).tolist(),
                tv2_observed_stage1=tv(z2t[ix], d2[ix]).mean(0).mean(0).tolist(),
                complete=int(joint.sum()),
                complete_n=int(valid.sum()),
            )
        p[subset] = dict(arms=len(ix), scores=scores)
    return p


def late_predictions(rows, pred):
    indexes = defaultdict(dict)
    for i, r in enumerate(rows):
        if r["block"] == "factorial":
            indexes[r["recipient"], r["donor"], r["writer"], r["e1"]][r["e2"]] = i
    pairs = [(ix[0], ix[1]) for ix in indexes.values() if set(ix) == {0, 1}]
    a, b = zip(*pairs, strict=True)
    y = torch.stack([data(r, 2) for r in rows])
    truth = y[list(b)] - y[list(a)]
    active = tv(truth[:, :, 0], torch.zeros_like(truth[:, :, 0])) >= 0.015
    by_pair = defaultdict(list)
    for j, i in enumerate(a):
        by_pair["/".join(sorted((rows[i]["recipient"], rows[i]["donor"])))].append(j)

    def score(p):
        delta = p[list(b)] - p[list(a)]
        error = tv(delta, truth)
        direction = ((delta[:, :, 0] * truth[:, :, 0]).sum(-1) > 0) & active
        return dict(
            tv=error.mean(0).mean(0).tolist(),
            substantial_native_error=float(error[:, :, 0][active].mean()) if active.any() else None,
            substantial_direction=int(direction.sum()),
            pair_direction={
                pair: [int(direction[ix].sum()), int(active[ix].sum())] for pair, ix in by_pair.items()
            },
        )

    return dict(
        branches=len(pairs) * 3,
        substantial=int(active.sum()),
        scores={
            "unchanged": dict(open_loop=score(torch.zeros_like(y)), observed=score(torch.zeros_like(y))),
            **{
                mode: dict(open_loop=score(values[1]), observed=score(values[2]))
                for mode, values in pred.items()
            },
        },
    )


def summarize(out, training_dir):
    rows = read(out / "forks.jsonl")
    train_rows = rows if training_dir == out else read(training_dir / "forks.jsonl")
    train = [
        r
        for r in train_rows
        if r["split"] == "effects"
        and r["lane"] < 4
        and r["block"] == "factorial"
        and r["e1"] < 2
        and r["e2"] < 2
    ]
    test = [r for r in rows if r["split"] in ("anchors", "close") and r["lane"] < 4]
    a_path = [r for r in test if r["split"] == "anchors"]
    if not train or not a_path:
        raise ValueError("Missing fitting cohort or held-out anchor pairs")
    reports = {}
    for label, cohort in (("anchors", a_path), ("close", [r for r in test if r["split"] == "close"])):
        if not cohort:
            continue
        y = fit(train, cohort)
        reports[label] = dict(
            clean=clean_check([r for r in cohort if r["writer"] == r["e1"] == r["e2"] == 0]),
            observations=qualification(cohort),
            factors=factorial(cohort),
            forecast=detailed_scores(cohort, y),
            late_prediction=late_predictions(cohort, y),
        )
    (out / "summary.json").write_text(
        json.dumps(dict(records=len(rows), train=len(train), results=reports), indent=2, allow_nan=False)
        + "\n"
    )


def summarize_keys_values(out):
    rows = read(out / "key_values.jsonl")
    cases = defaultdict(dict)
    for row in rows:
        cases[row["recipient"], row["donor"], row["writer"]][row["arm"]] = row
    scores = defaultdict(list)
    for (recipient, donor, writer), arms in cases.items():
        for reference, repeat in (("identity", "identity_repeat"), ("both", "both_repeat")):
            for site in ("native", "decoded", "attention"):
                torch.testing.assert_close(t(arms[reference][site]), t(arms[repeat][site]), atol=1e-6, rtol=0)
        diffs = {}
        for arm in ("keys", "values", "both"):
            diffs[arm] = {
                site: t(arms[arm][site]) - t(arms["identity"][site])
                for site in ("native", "decoded", "attention")
            }
        diffs["interaction"] = {
            site: value - diffs["keys"][site] - diffs["values"][site] for site, value in diffs["both"].items()
        }
        for arm, d in diffs.items():
            scores[arm].append(
                dict(
                    pair=[recipient, donor],
                    writer=writer,
                    native_tv=(0.5 * d["native"].abs().sum(-1)).tolist(),
                    decoded_tv=(0.5 * d["decoded"].abs().sum(-1)).tolist(),
                    attention_mean=d["attention"].mean(1).tolist(),
                    attention_abs_by_layer=d["attention"].abs().mean(0).tolist(),
                )
            )
    measures = ("native_tv", "decoded_tv", "attention_mean", "attention_abs_by_layer")
    summary = {
        arm: {
            k: t([c[k] for c in estimates]).mean(0).tolist()
            if k.endswith("_by_layer")
            else float(t([c[k] for c in estimates]).mean())
            for k in measures
        }
        for arm, estimates in scores.items()
    }
    (out / "summary.json").write_text(
        json.dumps(
            dict(records=len(rows), cases=len(cases), results=summary, per_case=scores),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def summarize_passes(out):
    rows = read(out / "passes.jsonl")
    cases = defaultdict(dict)
    for row in rows:
        cases[row["recipient"], row["donor"]][row["arm"]] = row
    scores = defaultdict(list)
    for (recipient, donor), arms in cases.items():
        reference, repeat = arms["identity"], arms["identity_repeat"]
        for outcome in ("native", "decoded"):
            torch.testing.assert_close(t(reference[outcome]), t(repeat[outcome]), atol=1e-6, rtol=0)
        for arm, observed in arms.items():
            scores[arm].append(
                dict(
                    pair=[recipient, donor],
                    replaced=observed["replaced"],
                    native_tv=tv(t(reference["native"]), t(observed["native"])).tolist(),
                    decoded_tv=tv(t(reference["decoded"]), t(observed["decoded"])).tolist(),
                )
            )
    summary = {
        arm: {k: float(t([c[k] for c in estimates]).mean()) for k in ("native_tv", "decoded_tv")}
        for arm, estimates in scores.items()
    }
    (out / "summary.json").write_text(
        json.dumps(dict(records=len(rows), cases=len(cases), results=summary, per_case=scores), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--train-from", type=Path)
    controls = p.add_mutually_exclusive_group()
    controls.add_argument("--key-values-only", action="store_true")
    controls.add_argument("--passes-only", action="store_true")
    a = p.parse_args()
    if a.key_values_only:
        summarize_keys_values(a.out)
    elif a.passes_only:
        summarize_passes(a.out)
    else:
        summarize(a.out, a.train_from or a.out)
