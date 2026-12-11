"""Score same-answer route readouts, directed transitions, and unrestricted written route parity."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from inkling_route_forks import DEPTHS, eligible

ARMS = ("identity", "donor", "cue", "last_pass_cue", "neighbor", "edge")
RESPONSE_MIN = 0.05


def key(r):
    return r["group"], r["member"], r["depth"]


def fit_ridge(x, y, penalty):
    center = x.mean(0)
    mean = y.mean(0)
    x = x - center
    gram = x @ x.T
    scale = gram.diag().mean().clamp_min(1e-6)
    coeff = x.T @ torch.linalg.solve(gram + penalty * scale * torch.eye(len(x)), y - mean)
    return lambda z: (z - center) @ coeff + mean


def activation(rows, site, passes):
    return F.normalize(
        torch.stack([r[site][passes * 2 - 2 : passes * 2].flatten() for r in rows]).float(), dim=1
    )


def public(rows):
    return torch.tensor([[*r["steps"][2]["p"], r["steps"][2]["mass"]] for r in rows])


def heads(rows, classes, predict):
    target = F.one_hot(torch.tensor([r["route"][:2] for r in rows]), classes).float()
    return fit_ridge(predict(rows), target.flatten(1), 0.35)


def categorical(model, features, classes):
    return model(features).unflatten(1, (2, classes))


def pair_score(z, rows):
    p = z.argmax(-1).tolist()
    exact = [
        [int(x == y) for x, y in zip(pr, row["route"][:2], strict=True)]
        for pr, row in zip(p, rows, strict=True)
    ]
    groups = defaultdict(list)
    for row, pred, correct, scores in zip(rows, p, exact, z, strict=True):
        groups[row["group"]].append((pred, correct, row["route"], scores))
    assert all(len(pair) == 2 for pair in groups.values())
    ordering = [0, 0]
    for left, right in groups.values():
        for step in range(2):
            a, b = left[2][step], right[2][step]
            delta = left[3][step] - right[3][step]
            ordering[step] += int(delta[a] - delta[b] > 1e-6)
    return dict(
        steps=[sum(c[i] for c in exact) for i in range(2)],
        paths=sum(all(c) for c in exact),
        pairs=[sum(all(r[1][i] for r in v) for v in groups.values()) for i in range(2)],
        pair_ordering=ordering,
        divergent_predictions=[sum(v[0][0][i] != v[1][0][i] for v in groups.values()) for i in range(2)],
        rows=len(rows),
        groups=len(groups),
    )


def margin(probs, own, donor):
    i = torch.arange(len(probs))
    s = torch.arange(2)
    return (probs[i[:, None], s, donor] - probs[i[:, None], s, own]) * 0.5


def trace_slots(r):
    if r["parsed"] is not None:
        return r["parsed"]
    values = [None] * 3
    for i, body in re.findall(r"(?im)^[ \t]*(?:step[ \t]+)?([123])[.:][ \t]*([^\r\n]*)", r["text"]):
        match = re.fullmatch(r"([1-9])(?:[.,]?\s*|\s+\([^)]*\)[.]?\s*)", body.strip())
        if match is None:
            match = re.search(r"(?:=|\breport\b|\banswer is\b)\s*([1-9])(?:[.!,]?\s*)$", body, re.IGNORECASE)
        if match is not None:
            values[int(i) - 1] = int(match[1]) - 1
    return values


def summarize(out, trace_file=None):
    options = json.loads((out / "settings.json").read_text())
    train_limit = options["train"]
    rows = torch.load(out / "features.pt", weights_only=True)
    edits = torch.load(out / "intervention_features.pt", weights_only=True)
    index = {key(r): r for r in rows}
    identities = {key(r): r for r in edits if r["arm"] == "identity"}
    classes = len(rows[0]["steps"][0]["p"])
    result, clean_heads = {}, {}
    for depth in DEPTHS:
        qualified = [g for g, _, d in index if d == depth and eligible(index, g, depth)]
        qualified = sorted(set(qualified))
        a = [r for r in rows if r["depth"] == depth and r["group"] < train_limit]
        test = [r for r in rows if r["depth"] == depth and r["group"] >= train_limit]
        q_test = [r for r in test if r["group"] in qualified]
        close = set()
        for g in sorted({r["group"] for r in q_test}):
            x, y = [index[g, member, depth]["steps"][2] for member in (0, 1)]
            gap = max(abs(u - v) for u, v in zip(x["p"], y["p"], strict=True))
            if gap <= 0.08 and abs(x["mass"] - y["mass"]) <= 0.08:
                close.add(g)
        matched_test = [r for r in q_test if r["group"] in close]
        all_at_depth = a + test
        summaries = {
            "competence": {
                "exact_top": [sum(r["steps"][i]["exact_top"] for r in all_at_depth) for i in range(3)],
                "rows": len(all_at_depth),
                "train_qualified": [g for g in qualified if g < train_limit],
                "test_qualified": [g for g in qualified if g >= train_limit],
                "test_close_endpoint": sorted(close),
            }
        }
        for site in ("public", "pre", "direct"):
            entries = {}
            for passes in (depth,) if site == "public" else range(1, depth + 1):
                features = public if site == "public" else lambda rs: activation(rs, site, passes)
                model = heads(a, classes, features)
                result_rows = {"all": pair_score(categorical(model, features(test), classes), test)}
                if q_test:
                    result_rows["qualified"] = pair_score(
                        categorical(model, features(q_test), classes), q_test
                    )
                if matched_test:
                    result_rows["close_endpoint"] = pair_score(
                        categorical(model, features(matched_test), classes), matched_test
                    )
                entries[passes] = result_rows
                if passes == depth and site == "direct":
                    clean_heads[depth] = model
            summaries[site] = entries
        transfer = categorical(clean_heads[3], activation(test, "direct", depth), classes)
        summaries["frozen_depth3"] = pair_score(transfer, test)
        result[depth] = summaries
    inter = []
    for r in edits:
        if r["arm"] == "identity":
            continue
        depth = r["depth"]
        own = r["route"]
        donor = r["donor_route"]
        # Eligibility is rechecked in the exact same batch as the edit.
        baseline = identities[key(r)]
        partner = identities[r["group"], r["member"] ^ 1, depth]
        if not all(s["exact_top"] and s["qualified"] for item in (baseline, partner) for s in item["steps"]):
            continue
        model = clean_heads[depth]
        vectors = activation([baseline, partner, r], "direct", depth)
        probs = categorical(model, vectors, classes)
        native = [[s["p"] for s in row["steps"][:2]] for row in (baseline, r)]
        idx_own, idx_donor = (torch.tensor([a[:2]] * 2) for a in (own, donor))
        change = margin(torch.tensor(native), idx_own, idx_donor).diff(dim=0)[0]
        oracle = margin(probs[[0, 2]], idx_own, idx_donor).diff(dim=0)[0]
        prior_oracle = margin(probs[:2], idx_own, idx_donor).diff(dim=0)[0]
        edited_donor = [
            s["greedy"] == d["greedy"] and s["mass"] >= 0.35
            for s, d in zip(r["steps"], partner["steps"], strict=True)
        ]
        inter.append(
            dict(
                group=r["group"],
                member=r["member"],
                depth=depth,
                arm=r["arm"],
                outcome=change.tolist(),
                activation_delta=oracle.tolist(),
                prior_activation=[*prior_oracle.tolist(), float((vectors[0] - vectors[1]).norm())],
                edited_donor=edited_donor,
                prior_recipe=[float(r["arm"] == v) for v in ARMS[1:]] + [depth / 10],
                before=[native[0][j][donor[j]] for j in range(2)]
                + [native[0][j][own[j]] for j in range(2)]
                + [partner["steps"][j]["p"][donor[j]] for j in range(2)]
                + [partner["steps"][j]["p"][own[j]] for j in range(2)],
                end_probs=r["steps"][2]["p"],
                endpoints_match=edited_donor[2],
            )
        )
    train_inter = [r for r in inter if r["group"] < train_limit and r["arm"] != "donor"]
    test_inter = [r for r in inter if r["group"] >= train_limit and r["arm"] != "donor"]
    if train_inter and test_inter:
        for kind in ("recipe", "clean", "activation_before", "activation_after"):
            fields = ["prior_recipe"]
            if kind != "recipe":
                fields += ["before"]
            if kind == "activation_before":
                fields += ["prior_activation"]
            if kind == "activation_after":
                fields += ["activation_delta"]
            x = lambda rr: torch.tensor([[v for f in fields for v in r[f]] for r in rr])
            predict = fit_ridge(x(train_inter), torch.tensor([r["outcome"] for r in train_inter]), 0.5)
            values = predict(x(test_inter))
            for r, p in zip(test_inter, values.tolist(), strict=True):
                r[f"forecast_{kind}"] = p
    for depth in DEPTHS:
        result[depth]["interventions"] = {}
        for arm in ARMS[1:]:
            sample = [
                r for r in inter if r["depth"] == depth and r["arm"] == arm and r["group"] >= train_limit
            ]
            if not sample:
                continue
            actual = torch.tensor([r["outcome"] for r in sample])
            inferred = torch.tensor([r["activation_delta"] for r in sample])
            mask = actual.abs() >= RESPONSE_MIN
            forecasts = {}
            for name in ("recipe", "clean", "activation_before", "activation_after"):
                field = f"forecast_{name}"
                if field in sample[0]:
                    predicted = torch.tensor([r[field] for r in sample])
                    forecasts[name] = (predicted - actual).abs().mean(0).tolist()
            result[depth]["interventions"][arm] = dict(
                rows=len(sample),
                mean_effect=actual.mean(0).tolist(),
                predicted=inferred.mean(0).tolist(),
                response_count=mask.sum(0).tolist(),
                direction_correct=((actual * inferred > 0) & mask).sum(0).tolist(),
                donor_choices=[sum(r["edited_donor"][i] for r in sample) for i in range(3)],
                complete_swap=sum(all(r["edited_donor"]) for r in sample),
                forecast_mae=forecasts,
            )
    trace_file = trace_file or out / "native_traces.jsonl"
    traces = []
    if trace_file.exists():
        traces = [json.loads(s) for s in trace_file.read_text().splitlines()]
    for depth in DEPTHS:
        at_depth = [r for r in traces if r["depth"] == depth]
        if at_depth:
            annotated = [(r, trace_slots(r)) for r in at_depth]
            aligned = [index[key(r)] for r in at_depth]
            pred = categorical(clean_heads[depth], activation(aligned, "direct", depth), classes).argmax(-1)
            result[depth]["trace"] = dict(
                total=len(at_depth),
                parsed=sum(all(x is not None for x in p) for _, p in annotated),
                full_reference_correct=sum(p == r["route"] for r, p in annotated),
                available_slots=[sum(p[j] is not None for _, p in annotated) for j in range(3)],
                reference_slots=[sum(p[j] == r["route"][j] for r, p in annotated) for j in range(3)],
                readout_agreement=[
                    sum(int(z[j]) == p[j] for z, (_, p) in zip(pred, annotated, strict=True))
                    for j in range(2)
                ],
                both_intermediate_agree=sum(
                    z.tolist() == p[:2] for z, (_, p) in zip(pred, annotated, strict=True)
                ),
                both_intermediate_available=sum(all(x is not None for x in p[:2]) for _, p in annotated),
            )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "forecasts.jsonl").open("w") as sink:
        for row in inter:
            sink.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    summarize(args.out, args.traces)
