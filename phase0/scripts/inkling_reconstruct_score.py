"""Train activation-only event readouts and score precommitted two-step intervention predictions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_reconstruct import BRANCHES, truth
from inkling_transition import probe, simplex
from inkling_transition_cases import MESS3

FIRST = torch.tensor([a for a, _ in BRANCHES])
SECOND = torch.tensor([b for _, b in BRANCHES])
O1 = torch.eye(3)[FIRST]
O2 = torch.eye(3)[SECOND]


def structured_read_features(z, window):
    # Both windows end before the corresponding target's final block exit.
    z = z.float()
    block = 6
    if window == "early":
        j = z.shape[1] - block
        return torch.cat([z[:, :j].mean(1), z[:, j - block : j].mean(1)], 1).flatten(1)
    return torch.cat([z[:, :-block].mean(1), z[:, -block:].mean(1)], 1).flatten(1)


def symbol_labels(s):
    return F.one_hot(torch.tensor(["ABC".index(c) for c in s[:3]]), 3).float().flatten()


def context(name):
    # The earlier three tokens are independent of the common current query in the forks.
    from inkling_context_forks import exact_context

    return exact_context({"history": name})


def fit_semantic_reads(cal, step, window):
    fit = [r for r in cal if r["role"] == "design"]
    feat = [structured_read_features(r[f"a{step}"], window) for r in fit]
    targets = [context(r["name"]).expand(len(x), -1) for r, x in zip(fit, feat, strict=True)]
    return probe(torch.cat(feat), torch.cat(targets), 0.12)


def fit_intervened_reads(cal, data, step, window="early"):
    """Retune the activation oracle on labelled edits from disjoint training pairs."""
    feature, labels = [], []

    def add(activation, name):
        z = structured_read_features(activation, window)
        feature.append(z)
        labels.append(context(name).expand(len(z), -1))

    for item in cal:
        if item["role"] == "design":
            add(item[f"a{step}"], item["name"])
    for pair in data:
        if pair["group"] != "fit":
            continue
        for record in pair["records"]:
            if record["lane"] == 5 or (step == 1 and record["switch"]):
                continue
            site = "first_source" if step == 1 else "second_source"
            add(record["stages"][step - 1]["used"], record[site])
    return probe(torch.cat(feature), torch.cat(labels), 0.12)


def read_label(x, head):
    z = x @ head[0] + head[1]
    return torch.cat((simplex(z[:, :3]), simplex(z[:, 3:].unflatten(-1, (3, 3))).flatten(1)), 1)


def outcome(r, s, key="post_check"):
    z = r["stages"][s]
    y = torch.cat((z["native"], z[key]), -1)
    return y[FIRST] if s == 0 else y


def diff_tv(d):
    return d.unflatten(-1, (2, 3)).abs().sum(-1) / 2


def design(dataset, lens, second_lens, window="early"):
    rows = []
    for pair in dataset:
        a, b = pair["recipient"], pair["donor"]
        base = next(r for r in pair["records"] if r["lane"] == 0 and not r["switch"])
        for r in pair["records"]:
            if r is base:
                continue
            row = dict(
                pair="/".join(sorted((a, b))),
                group=pair["group"],
                recipient=a,
                donor=b,
                lane=r["lane"],
                switch=r["switch"],
                first_source=r["first_source"],
                second_source=r["second_source"],
            )
            for s in range(2):
                use, look, labels, provenance, route, retuned = [], [], [], [], [], []
                step = s + 1
                for record in (r, base):
                    state = record["stages"][s]
                    feat = structured_read_features(state["used"], window)
                    full = structured_read_features(state["used"], "full")
                    src = record["first_source" if s == 0 else "second_source"]
                    report = read_label(feat, lens[s])
                    z = read_label(feat, second_lens[s])
                    use.append(feat[FIRST] if s == 0 else feat)
                    look.append(full[FIRST] if s == 0 else full)
                    labels.append(report[FIRST] if s == 0 else report)
                    retuned.append(z[FIRST] if s == 0 else z)
                    provenance.append(context(src).expand(len(BRANCHES), -1))
                    routed = state["routed"].float()[:, :-6].mean(1)
                    route.append(routed[FIRST] if s == 0 else routed)
                target = outcome(r, s) - outcome(base, s)
                target_check = outcome(r, s, "post") - outcome(base, s, "post")
                row.update(
                    {
                        f"read{step}": use[0] - use[1],
                        f"full{step}": look[0] - look[1],
                        f"label{step}": labels[0] - labels[1],
                        f"label_value{step}": labels[0],
                        f"retuned{step}": retuned[0] - retuned[1],
                        f"retuned_value{step}": retuned[0],
                        f"retuned_pair{step}": torch.stack(retuned)[..., :3],
                        f"cache{step}": provenance[0] - provenance[1],
                        f"target{step}": target,
                        f"route{step}": route[0] - route[1],
                        f"check{step}": target_check,
                        f"end{step}": outcome(r, s),
                    }
                )
            row["belief"] = (r["b"] - base["b"]).expand(len(BRANCHES), -1)
            row["belief_pair"] = torch.stack([r["b"], base["b"]])[:, None, :].expand(-1, len(BRANCHES), -1)
            row["logits"] = (r["pre"] - base["pre"]).expand(len(BRANCHES), -1)
            row["recipe"] = torch.tensor(
                [r["writer"], r["first_source"] != a, r["second_source"] != a, r["switch"]],
                dtype=torch.float32,
            ).expand(len(BRANCHES), -1)
            row["native_same"] = r["stages"][1]["greedy"] == base["stages"][1]["greedy"]
            masses = torch.stack(
                [
                    r["stages"][0]["mass"][FIRST],
                    r["stages"][1]["mass"],
                    base["stages"][0]["mass"][FIRST],
                    base["stages"][1]["mass"],
                ]
            )
            row["min_mass"] = masses.min(0).values
            rows.append(row)
    return rows


def fit_regression(features, targets, penalty=0.36):
    x, y = torch.cat(features), torch.cat(targets)
    scale = x.std(0, unbiased=False).clamp_min(0.01)
    fit = probe(x / scale, y, penalty)
    return lambda value: value / scale @ fit[0] + fit[1]


def fit_kernel(features, targets):
    x, y = torch.cat(features), torch.cat(targets)
    scale = x.std(0, unbiased=False).clamp_min(0.01)
    base = x / scale
    dist = torch.cdist(base, base).square()
    sigma = dist[dist > 1e-5].median().clamp_min(1e-5)
    w = torch.linalg.solve(torch.exp(-dist / sigma) + 0.15 * torch.eye(len(x)), y - y.mean(0))

    def estimate(v):
        return torch.exp(-torch.cdist(v / scale, base).square() / sigma) @ w + y.mean(0)

    return estimate


def x1(r, mode, *, shuffle=None):
    x = [O1, r["belief"], r["logits"]]
    if mode == "recipe":
        x += [r["recipe"][:, :2]]
    if mode in ("cache", "reads", "labels", "full"):
        x.append(r["cache1"])
    fields = {
        "reads": "read1",
        "read_only": "read1",
        "labels": "label1",
        "full": "full1",
        "routed": "route1",
        "retuned": "retuned1",
    }
    if mode in fields:
        x.append((shuffle or r)[fields[mode]])
    return torch.cat(x, 1)


def x2(r, mode, first, *, refresh=False, shuffle=None):
    x = [O1, O2, first, r["belief"], r["logits"]]
    if mode == "recipe":
        x.append(r["recipe"])
    if mode in ("cache", "reads", "labels", "full"):
        x.extend((r["cache1"], r["cache2"]))
    fields = {
        "reads": "read",
        "read_only": "read",
        "labels": "label",
        "full": "full",
        "routed": "route",
        "retuned": "retuned",
    }
    if mode in fields:
        prefix = fields[mode]
        hit = shuffle or r
        x.append(hit[f"{prefix}1"])
        if refresh:
            x.append(hit[f"{prefix}2"])
    return torch.cat(x, 1)


def predict(train, test):
    y1 = [r["target1"] for r in train]
    y2 = [r["target2"] for r in train]
    modes = (
        "recipe",
        "belief",
        "cache",
        "routed",
        "labels",
        "retuned",
        "read_only",
        "reads",
        "full",
        "read_kernel",
    )
    for name in modes:
        mode = "read_only" if name == "read_kernel" else name
        fit = fit_kernel if name == "read_kernel" else fit_regression
        p1 = fit([x1(r, mode) for r in train], y1)
        p2 = fit([x2(r, mode, v) for r, v in zip(train, y1, strict=True)], y2)
        p2r = fit([x2(r, mode, v, refresh=True) for r, v in zip(train, y1, strict=True)], y2)
        a = [p1(x1(r, mode)) for r in test]
        b = [p2(x2(r, mode, q)) for r, q in zip(test, a, strict=True)]
        c = [p2r(x2(r, mode, q, refresh=True)) for r, q in zip(test, a, strict=True)]
        d = [p2r(x2(r, mode, r["target1"], refresh=True)) for r in test]
        yield name, torch.stack(a), torch.stack(b), torch.stack(c), torch.stack(d)
        if mode == "reads":
            random = torch.randperm(len(test), generator=torch.Generator().manual_seed(268)).tolist()
            bad = [test[i] for i in random]
            a = [p1(x1(r, mode, shuffle=s)) for r, s in zip(test, bad, strict=True)]
            b = [p2(x2(r, mode, q, shuffle=s)) for r, q, s in zip(test, a, bad, strict=True)]
            c = [p2r(x2(r, mode, q, refresh=True, shuffle=s)) for r, q, s in zip(test, a, bad, strict=True)]
            yield "reads_shuffled", torch.stack(a), torch.stack(b), torch.stack(c), torch.stack(c)
    zero = torch.zeros(len(test), len(BRANCHES), 6)
    yield "unchanged", zero, zero, zero, zero


def symbolic_controls(train, test):
    """Test carried filtering, recomputation, and a fitted mixture with interpretable transitions."""
    matrices = torch.tensor(MESS3.T).float()
    symbol_forecast = matrices.sum(-1).T

    def update(q, observation):
        return simplex(torch.einsum("...a,...ab->...b", q, matrices[observation]))

    def carry(records):
        b, c1, c2 = (
            torch.stack([r[k] for r in records]) for k in ("belief_pair", "retuned_pair1", "retuned_pair2")
        )
        last = torch.tensor(["ABC".index(r["recipient"][-1]) for r in records])[:, None, None]
        return b, update(c1, last), update(c2, last)

    def forecast(q):
        p = q @ symbol_forecast
        both = torch.cat((p, q), -1)
        return both[:, 0] - both[:, 1]

    def step1(x, weight):
        b, c1, _ = x
        return update(torch.lerp(b, c1, weight), FIRST)

    def step2(x, q1, weight, refreshed):
        _, c1, c2 = x
        from_context = update(c2 if refreshed else c1, FIRST)
        return update(torch.lerp(q1, from_context, weight), SECOND)

    fitting, held = carry(train), carry(test)
    y = [torch.stack([r[f"target{i}"] for r in train]) for i in (1, 2)]
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    w1 = min(grid, key=lambda w: float(diff_tv(forecast(step1(fitting, w)) - y[0]).mean()))
    q = step1(fitting, w1)
    w2 = [
        min(grid, key=lambda w: float(diff_tv(forecast(step2(fitting, q, w, refresh)) - y[1]).mean()))
        for refresh in (False, True)
    ]
    for name, mix in [
        ("exact_carry", (0.0, 0.0, 0.0)),
        ("exact_recompute", (1.0, 1.0, 1.0)),
        ("fitted_symbolic_mix", (w1, *w2)),
    ]:
        q1 = step1(held, mix[0])
        yield (
            name,
            forecast(q1),
            forecast(step2(held, q1, mix[1], False)),
            forecast(step2(held, q1, mix[2], True)),
            None,
        )


def oracle_metrics(rows, step, mode="label"):
    src = "first_source" if step == 1 else "second_source"
    hit = []
    null = []
    selected = []
    confidence = []
    detection = [0, 0]
    tested = [0, 0]
    for r in rows:
        q = r[f"{mode}_value{step}"][:, 3:].unflatten(-1, (3, 3))
        true = symbol_labels(r[src]).view(3, 3).argmax(-1)
        base = symbol_labels(r["recipient"]).view(3, 3).argmax(-1)
        check = q.argmax(-1) == true
        hit.append(check)
        null.append((base == true).expand_as(check))
        edited = int(r[src] != r["recipient"])
        raised = (q.max(-1).values >= 0.6).all(-1) & (q.argmax(-1) != base).any(-1)
        detection[edited] += int(raised.sum())
        tested[edited] += len(raised)
        if r[src] != r["recipient"]:
            selected.append(check)
            confidence.append(q.max(-1).values)
    separate = torch.stack(selected)
    all_rows = torch.stack(hit)
    score = torch.stack(confidence)
    accept = (score >= 0.6).all(-1)
    return dict(
        symbol_accuracy=float(all_rows.float().mean()),
        prompt_only_accuracy=float(torch.stack(null).float().mean()),
        examples=all_rows.numel() // 3,
        swapped_symbol_accuracy=float(separate.float().mean()),
        swapped_exact_three=float(separate.all(-1).float().mean()),
        swapped_branches=separate.numel() // 3,
        accepted_three=int(accept.sum()),
        accepted_correct=int((accept & separate.all(-1)).sum()),
        inferred_swaps=detection[1],
        known_swaps=tested[1],
        false_swap_reports=detection[0],
        known_unchanged=tested[0],
    )


def clean_semantics(cal, data):
    """Read the new posterior before the final block, then compare to the exact task filter."""
    design = [r for r in cal if r["role"] == "design"]
    grid = (torch.eye(3), torch.cat((O1, O2), 1))
    results = []
    for s in range(2):
        j = s + 1

        def with_observation(raw):
            return torch.cat((structured_read_features(raw, "early"), grid[s]), 1)

        training_feat = [with_observation(r[f"a{j}"]) for r in design]
        training_belief = [truth(r["name"], j) for r in design]
        read = fit_regression(training_feat, training_belief)
        values = []
        for pair in data:
            if pair["group"] == "fit":
                continue
            a = pair["recipient"]
            base = next(r for r in pair["records"] if r["lane"] == 0 and not r["switch"])
            state = base["stages"][s]
            y = truth(a, j)
            predicted = simplex(read(with_observation(state["used"])))
            vals = [predicted, state["post"], state["post_check"]]
            values.append(torch.stack([(v - y).abs().sum(-1) / 2 for v in vals], 1))
        results.append(
            dict(
                stage=j,
                counts=sum(len(v) for v in values),
                tv=torch.cat(values).mean(0).tolist(),
                readings=["early_used_evidence", "design_final", "verify_final"],
            )
        )
    return results


def measure(test, cast):
    actual = [torch.stack([r[f"target{s}"] for r in test]) for s in (1, 2)]
    independent = [torch.stack([r[f"check{s}"] for r in test]) for s in (1, 2)]
    delta = [diff_tv(x) for x in actual]
    mass = torch.stack([r["min_mass"] for r in test]) >= 0.35
    large = [(d >= 0.015).all(-1) & mass for d in delta]
    good = large[0] & large[1]
    agreement = []
    for x, y in zip(actual, independent, strict=True):
        same_direction = F.cosine_similarity(x[..., 3:], y[..., 3:], dim=-1) >= 0.7
        agreement.append((diff_tv(x - y)[..., 1] <= 0.04) & (diff_tv(y)[..., 1] >= 0.015) & same_direction)
    close = agreement[0] & agreement[1]
    same_answer = torch.stack([r["native_same"] for r in test])
    route_ok = torch.ones_like(good)
    route_confident = torch.ones_like(good)
    for s, key in enumerate(("first_source", "second_source"), 1):
        estimates = torch.stack([r[f"retuned_value{s}"][:, 3:].reshape(len(BRANCHES), 3, 3) for r in test])
        expected = torch.stack([symbol_labels(r[key]).reshape(3, 3).argmax(-1) for r in test])
        route_ok &= (estimates.argmax(-1) == expected[:, None]).all(-1)
        route_confident &= (estimates.max(-1).values >= 0.6).all(-1)
    subsets = {
        "all": torch.ones_like(good),
        "qualified": good & close,
        "same_answer": good & close & same_answer,
        "changed_answer": good & close & ~same_answer,
    }
    groups = defaultdict(dict)
    pair_lookup = {(r["recipient"], r["donor"], r["lane"], r["switch"]): i for i, r in enumerate(test)}
    late = [
        (i, pair_lookup[(a, b, l, False)])
        for (a, b, l, switch), i in pair_lookup.items()
        if switch and l != 0
    ]
    switched, preserved = zip(*late, strict=True)
    first_delta = actual[0][list(switched)] - actual[0][list(preserved)]
    torch.testing.assert_close(first_delta, torch.zeros_like(first_delta), atol=0, rtol=0)
    late_truth = actual[1][list(switched)] - actual[1][list(preserved)]
    late_substantial = diff_tv(late_truth)[..., 0] > 0.015
    for label, ix in {
        "anchors": [i for i, r in enumerate(test) if r["group"] == "anchors"],
        "close": [i for i, r in enumerate(test) if r["group"] == "close"],
        "third_source": [i for i, r in enumerate(test) if r["lane"] == 5],
    }.items():
        if ix:
            mask = torch.zeros_like(good)
            mask[ix] = True
            subsets[label] = mask
    for mode, p1, p2, refreshed, granted in cast:
        err1 = diff_tv(p1 - actual[0])
        ok1 = (err1 <= delta[0] / 2).all(-1)
        for subset, mask in subsets.items():
            if not bool(mask.any()):
                continue
            joint = good & close & mask
            score = {
                "stage1_tv": err1[mask].mean(0).tolist(),
                "branches": int(mask.sum()),
                "qualifying": int(joint.sum()),
                "before_readout_check": int((good & mask).sum()),
                "stage1_qualified": int((large[0] & agreement[0] & mask).sum()),
                "stage1_recovered": int((large[0] & agreement[0] & mask & ok1).sum()),
            }
            for k, v in [("open", p2), ("current_read", refreshed), ("measured_first", granted)]:
                if v is None:
                    continue
                err = diff_tv(v - actual[1])
                ok2 = (err <= delta[1] / 2).all(-1)
                recovered = joint & ok1 & ok2
                score[k] = {
                    "tv": err[mask].mean(0).tolist(),
                    "stage2_qualified": int((large[1] & agreement[1] & mask).sum()),
                    "stage2_recovered": int((large[1] & agreement[1] & mask & ok2).sum()),
                    "joint": int(recovered.sum()),
                    "joint_with_both_evidence_reports": int((recovered & route_ok).sum()),
                    "joint_with_confident_evidence_reports": int(
                        (recovered & route_ok & route_confident).sum()
                    ),
                }
            groups[subset][mode] = score
        groups["late_switch"][mode] = {}
        for k, prediction in [("open", p2), ("current_read", refreshed)]:
            effect = prediction[list(switched)] - prediction[list(preserved)]
            right = (effect[..., :3] * late_truth[..., :3]).sum(-1) > 0
            groups["late_switch"][mode][k] = dict(
                qualifying=int(late_substantial.sum()),
                directions=int((right & late_substantial).sum()),
                tv=diff_tv(effect - late_truth).flatten(0, 1).mean(0).tolist(),
            )
    return groups


def read_captures(path):
    plan = json.loads((path / "settings.json").read_text())["design"]
    return [torch.load(path / f"{split}_{a}_{b}.pt", weights_only=True) for split, a, b in sorted(plan)]


def run(path):
    cal = torch.load(path / "calibration.pt", weights_only=True)
    lens = [fit_semantic_reads(cal, i, "early") for i in (1, 2)]
    data = read_captures(path)
    retuned = [fit_intervened_reads(cal, data, i) for i in (1, 2)]
    rows = design(data, lens, retuned)
    train = [r for r in rows if r["group"] == "fit" and r["lane"] != 5]
    test = [r for r in rows if r["group"] != "fit"]
    if not train or not test:
        raise ValueError("Separate training and held-out counterfactuals are required")
    a = {r[k] for r in train for k in ("first_source", "second_source", "recipient", "donor")}
    b = {r[k] for r in test for k in ("first_source", "second_source", "recipient", "donor")}
    assert not a & b
    by_group = {g: [r for r in test if r["group"] == g] for g in ("anchors", "close")}
    forecasts = [*predict(train, test), *symbolic_controls(train, test)]
    truth1, truth2 = (torch.stack([r[f"target{s}"] for r in test]) for s in (1, 2))
    scores = measure(test, [*forecasts, ("replay_ceiling", truth1, truth2, truth2, truth2)])
    ceiling = scores["all"].pop("replay_ceiling")
    if ceiling["open"]["joint"] != ceiling["qualifying"]:
        raise RuntimeError("The joint criterion should accept exact reconstructed outcomes")
    for metrics in scores.values():
        metrics.pop("replay_ceiling", None)
    results = dict(
        train=len(train),
        test=len(test),
        min_candidate_mass=float(torch.stack([r["min_mass"] for r in test]).min()),
        independent_train_pairs=len({r["pair"] for r in train}),
        independent_test_pairs=len({r["pair"] for r in test}),
        oracle={g: [oracle_metrics(rr, s) for s in (1, 2)] for g, rr in by_group.items() if rr},
        oracle_retuned={
            g: [oracle_metrics(rr, s, "retuned") for s in (1, 2)] for g, rr in by_group.items() if rr
        },
        transition=scores,
        replay_ceiling=ceiling,
        absolute_clean=clean_semantics(cal, data),
    )
    (path / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    torch.save(lens, path / "semantic_reads.pt")
    torch.save(retuned, path / "semantic_retuned.pt")
    _, first, second, refreshed, _ = next(f for f in forecasts if f[0] == "read_only")
    with (path / "event_reports.jsonl").open("w") as out:
        for i, case in enumerate(test):
            for j, (a, b) in enumerate(BRANCHES):
                trace = []
                for s, obs in enumerate((a, b), 1):
                    read = case[f"retuned_value{s}"][j]
                    symbols = read[3:].unflatten(-1, (3, 3))
                    confidence = symbols.max(-1).values
                    report = dict(
                        step=s,
                        observation="ABC"[obs],
                        available_through="first block of final pass",
                        reported_earlier_symbols="".join("ABC"[int(x)] for x in symbols.argmax(-1)),
                        symbol_confidence=confidence.tolist(),
                        abstain=bool((confidence < 0.6).any()),
                        read_earlier_belief=read[:3].tolist(),
                        native_change_predicted=first[i, j, :3].tolist()
                        if s == 1
                        else second[i, j, :3].tolist(),
                        native_change_with_current_read=first[i, j, :3].tolist()
                        if s == 1
                        else refreshed[i, j, :3].tolist(),
                        posterior_change_predicted=first[i, j, 3:].tolist()
                        if s == 1
                        else second[i, j, 3:].tolist(),
                        measured_posterior=case[f"end{s}"][j, 3:].tolist(),
                        intervention_source=case["first_source" if s == 1 else "second_source"],
                        measured_outcome_change=case[f"target{s}"][j].tolist(),
                    )
                    trace.append(report)
                out.write(
                    json.dumps(
                        dict(
                            depth=int(path.name.removeprefix("depth")),
                            receiver=case["recipient"],
                            donor=case["donor"],
                            lane=case["lane"],
                            late_source_switch=case["switch"],
                            same_final_token=bool(case["native_same"][j]),
                            steps=trace,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )


def transfer(source, target):
    lens = torch.load(source / "semantic_reads.pt", weights_only=True)
    retuned = torch.load(source / "semantic_retuned.pt", weights_only=True)
    train = [
        r for r in design(read_captures(source), lens, retuned) if r["group"] == "fit" and r["lane"] != 5
    ]
    test = [r for r in design(read_captures(target), lens, retuned) if r["group"] != "fit"]
    results = dict(
        source=source.name,
        target=target.name,
        transition=measure(test, predict(train, test)),
        oracle=[oracle_metrics(test, s, "retuned") for s in (1, 2)],
    )
    (target / f"transfer_from_{source.name}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def masked_oracles(path):
    cal = torch.load(path / "calibration.pt", weights_only=True)
    original = read_captures(path)
    ranking = json.loads((path / "mask_fit.json").read_text())
    sites = cal[0]["a1"].shape[1]
    edge = sites - 6
    count = ranking["k"]
    selection = [j for j in ranking["order"]["evidence"] if j < edge][:count]
    gen = torch.Generator().manual_seed(814)
    joint = sorted(set(selection + ranking["order"]["native"][:count]))
    early = sum(j < edge for j in joint)
    random_joint = torch.randperm(edge, generator=gen)[:early].tolist()
    random_joint += (torch.randperm(6, generator=gen)[: len(joint) - early] + edge).tolist()
    choices = {
        "mattr_evidence": (selection, "early"),
        "random": (torch.randperm(edge, generator=gen)[:count].tolist(), "early"),
        "mattr_evidence_and_native": (joint, "full"),
        "random_full": (random_joint, "full"),
    }
    results = {}
    for tag, (chosen, window) in choices.items():
        keep = torch.zeros(sites).half()
        keep[chosen] = 1
        mask = keep[None, :, None, None]
        calibration = [r | {f"a{s}": r[f"a{s}"] * mask for s in (1, 2)} for r in cal]
        data = []
        for pair in original:
            records = [
                r | {"stages": [v | {"used": v["used"] * mask} for v in r["stages"]]} for r in pair["records"]
            ]
            data.append(pair | {"records": records})
        heads = [fit_semantic_reads(calibration, i, window) for i in (1, 2)]
        retuned = [fit_intervened_reads(calibration, data, i, window) for i in (1, 2)]
        rows = design(data, heads, retuned, window)
        fit = [r for r in rows if r["group"] == "fit" and r["lane"] != 5]
        test = [r for r in rows if r["group"] != "fit"]
        modes = {"retuned", "read_only", "read_kernel", "unchanged"}
        estimates = [x for x in predict(fit, test) if x[0] in modes] + list(symbolic_controls(fit, test))
        results[tag] = dict(
            sites=chosen,
            window=window,
            oracle=[oracle_metrics(test, i, "retuned") for i in (1, 2)],
            transition=measure(test, estimates),
        )
    (path / "masked_oracle.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--masked", action="store_true")
    a = parser.parse_args()
    for path in a.path:
        run(path)
        if a.masked:
            masked_oracles(path)
    if a.transfer:
        if len(a.path) != 2:
            parser.error("Transfer needs a source and a target directory")
        transfer(*a.path)
