"""Audit causally compressed states and paired transport predictions on unseen evidence prefixes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_reconstruct_score import context, diff_tv, fit_regression, symbol_labels
from inkling_transition import simplex
from inkling_transition_state import ARMS, ARMS_INDEX, BRANCHES

SCHEDULES = ("persistent", "carry")
TARGETS = {
    "whole": ("rank4", "rank12", "random12", "tail12", "exact_code"),
    "complement": ("rank12_complement", "native_restore", "neighbor_restore"),
}


def arm(tensor, name):
    return tensor.unflatten(0, (len(ARMS), len(BRANCHES)))[ARMS_INDEX[name]].float()


def endpoints(node, name, posterior="post_check"):
    r = node["endpoint"]
    return torch.cat((arm(r["native"], name), arm(r[posterior], name)), 1)


def transition(node, name, posterior="post_check"):
    return endpoints(node, name, posterior) - endpoints(node, "identity", posterior)


def nodes(case, schedule):
    return case, next(x for x in case["continuations"] if x["schedule"] == schedule)


def qualify(pair, name, minimum):
    qualify_steps = []
    for node in pair:
        measured = transition(node, name)
        independent = transition(node, name, "post")
        consistent = (F.cosine_similarity(measured[:, 3:], independent[:, 3:]) >= 0.7) & (
            diff_tv(measured - independent)[:, 1] <= 0.04
        )
        mass = (arm(node["endpoint"]["mass"], "identity") >= 0.35) & (
            arm(node["endpoint"]["mass"], name) >= 0.35
        )
        qualify_steps.append(
            (diff_tv(measured) >= minimum).all(-1)
            & (diff_tv(independent)[:, 1] >= minimum)
            & consistent
            & mass
        )
    return qualify_steps


def score_prediction(truth, rated, predicted):
    drift = [diff_tv(t) for t in truth]
    err = [diff_tv(p - t) for p, t in zip(predicted, truth, strict=True)]
    hit = [(e <= d / 2).all(-1) & q for e, d, q in zip(err, drift, rated, strict=True)]
    direction = [(p[:, :3] * t[:, :3]).sum(-1) > 0 for p, t in zip(predicted, truth, strict=True)]
    return dict(
        error=torch.stack([e.mean(0) for e in err]),
        stage_hit=torch.tensor([x.sum() for x in hit]),
        stage_n=torch.tensor([x.sum() for x in rated]),
        joint=int((hit[0] & hit[1]).sum()),
        joint_n=int((rated[0] & rated[1]).sum()),
        sign=torch.tensor([int((a & b).sum()) for a, b in zip(direction, rated, strict=True)]),
    )


def aggregate(table):
    return dict(
        error=torch.stack([z["error"] for z in table]).mean(0).tolist(),
        stage_hit=torch.stack([z["stage_hit"] for z in table]).sum(0).tolist(),
        stage_n=torch.stack([z["stage_n"] for z in table]).sum(0).tolist(),
        joint=sum(z["joint"] for z in table),
        joint_n=sum(z["joint_n"] for z in table),
        sign=torch.stack([z["sign"] for z in table]).sum(0).tolist(),
    )


def replay_scores(cases):
    report = {}
    for minimum in (0.005, 0.015):
        table = defaultdict(list)
        for case in cases:
            for schedule in SCHEDULES:
                pair = nodes(case, schedule)
                for target, alternatives in TARGETS.items():
                    y = [transition(x, target) for x in pair]
                    rated = qualify(pair, target, minimum)
                    baseline = [torch.zeros_like(v) for v in y]
                    table[schedule, target, "unchanged"].append(score_prediction(y, rated, baseline))
                    for mode in alternatives:
                        estimate = [transition(x, mode) for x in pair]
                        table[schedule, target, mode].append(score_prediction(y, rated, estimate))
        report[str(minimum)] = {"/".join(k): aggregate(v) for k, v in table.items()}
    return report


def selected_writes(node, sites, name):
    z = [arm(node["sites"][s], name) - arm(node["sites"][s], "identity") for s in sites]
    return torch.cat(z, 1)


def initial(case, mode, settings, swap_type, schedule):
    n = len(BRANCHES)
    basis = torch.cat([x["code"] for x in case["codec"].values()], 1)
    random = torch.cat([x["random"] for x in case["codec"].values()], 1)
    reading = torch.stack([arm(x["measured"], swap_type) for x in case["codec"].values()], dim=1)
    sign = torch.tensor([[swap_type == "complement", schedule == "carry"]]).float().expand(n, -1)
    e = torch.eye(3)[torch.tensor(BRANCHES)].flatten(1)
    common = [case["belief"].expand(n, -1), e, sign, reading]
    if mode in ("codec", "native_sites", "neighbor_sites"):
        common.append(basis)
    if mode == "random":
        common.append(random)
    return torch.cat(common, dim=1)


def fit_portable(train, test, settings):
    """Compare a portable code against later current-query features and matched controls."""

    def inputs(r, mode, step, phase):
        case, target, schedule = r
        result = [initial(case, mode, settings, target, schedule)]
        if mode in ("native_sites", "neighbor_sites"):
            label = "native_restore_slots" if mode == "native_sites" else "neighbor_restore_slots"
            before, after = nodes(case, schedule)
            result.append(selected_writes(before, settings[label], target))
            if step == 1 and phase == "refreshed":
                result.append(selected_writes(after, settings[label], target))
        return torch.cat(result, 1)

    def rows(data):
        return [(x, t, s) for x in data for t in TARGETS for s in SCHEDULES]

    fit, held = rows(train), rows(test)
    y = [[transition(nodes(r[0], r[2])[i], r[1]) for r in fit] for i in range(2)]
    result = defaultdict(list)
    branch_reports = []
    for mode in ("old_summary", "codec", "random", "native_sites", "neighbor_sites"):
        for condition in ("open", "refreshed"):
            if condition == "refreshed" and mode not in ("native_sites", "neighbor_sites"):
                continue
            regress = [
                fit_regression([inputs(r, mode, i, condition) for r in fit], y[i], 0.25) for i in range(2)
            ]
            for case, target, sched in held:
                pair = nodes(case, sched)
                rated = qualify(pair, target, 0.005)
                delta = [transition(x, target) for x in pair]
                prediction = [
                    f(inputs((case, target, sched), mode, i, condition)) for i, f in enumerate(regress)
                ]
                record = score_prediction(delta, rated, prediction)
                result[mode, condition, sched, target].append(record)
                if mode == "native_sites" and condition == "open":
                    branch_reports.append(
                        dict(
                            receiver=case["receiver"],
                            donor=case["donor"],
                            mode=target,
                            schedule=sched,
                            predicted_change=torch.stack(prediction).tolist(),
                            measured_change=torch.stack(delta).tolist(),
                        )
                    )
    return {"/".join(k): aggregate(v) for k, v in result.items()}, branch_reports


def mediation(cases, settings):
    collected = defaultdict(list)
    for r in cases:
        for schedule in SCHEDULES:
            for step, node in enumerate(nodes(r, schedule), 1):
                for label in (
                    "whole",
                    "semantic",
                    "complement",
                    "rank12_complement",
                    "tail12",
                    "native_restore",
                    "neighbor_restore",
                ):
                    delta = diff_tv(transition(node, label)).mean(0)
                    collected[schedule, step, label].append(delta)
    trajectory = []
    for slot, unit in zip(settings["watched_slots"], settings["watched_units"], strict=True):
        hits = []
        for r in cases:
            d = selected_writes(r, [slot], "complement")
            hits.append(d.norm(dim=1))
        trajectory.append(dict(slot=slot, unit=unit, mean_norm=float(torch.cat(hits).mean())))
    return dict(
        forecast={"/".join(map(str, k)): torch.stack(v).mean(0).tolist() for k, v in collected.items()},
        first_write_trajectory=trajectory,
    )


def physical(cases, settings):
    measures = defaultdict(list)
    for case in cases:
        for slot in settings["edit_cache_slots"]:
            row = case["codec"][slot]
            for k in ("measured", "write"):
                for label in ("whole", "semantic", "complement", "rank12", "rank12_complement", "tail12"):
                    measures[k, label].append(arm(row[k], label).mean())
    return {"/".join(k): float(torch.stack(v).mean()) for k, v in measures.items()}


def oracle(train, test, settings):
    """Decode named evidence from replay-generated writes, then score the whole trace."""
    sites = settings["native_restore_slots"]

    def features(node, label):
        return torch.cat([arm(node["sites"][s], label) for s in sites], 1)

    heads = []
    for step in range(2):
        fit = []
        for case in train:
            node = nodes(case, "persistent")[step]
            for label, who in (("identity", "receiver"), ("whole", "donor")):
                value = features(node, label)
                fit.append((value, symbol_labels(case[who]).expand(len(value), -1)))
        heads.append(fit_regression([a for a, _ in fit], [b for _, b in fit], 0.18))

    scored = defaultdict(list)
    coverage = defaultdict(list)
    reports = []
    for case in test:
        for schedule in SCHEDULES:
            pair = nodes(case, schedule)
            y = [transition(node, "whole") for node in pair]
            rated = qualify(pair, "whole", 0.005)
            for label in ("identity", "rank12", "whole"):
                disclosures = []
                evidence_matches = []
                endpoint_matches = []
                for step, node in enumerate(pair):
                    reference = (
                        case["receiver"]
                        if label == "identity" or (schedule == "carry" and step == 1)
                        else case["donor"]
                    )
                    expected = symbol_labels(reference).reshape(3, 3).argmax(-1)
                    state = simplex(heads[step](features(node, label)).unflatten(-1, (3, 3)))
                    hit = (state.argmax(-1) == expected).all(-1)
                    error = diff_tv(transition(node, label) - y[step])
                    fits = (error <= diff_tv(y[step]) / 2).all(-1) & rated[step]
                    evidence_matches.append(hit)
                    endpoint_matches.append(fits)
                    key = f"{schedule}/{label}/{step + 1}"
                    scored[key].append(hit)
                    declarations = []
                    for j in range(len(BRANCHES)):
                        declarations.append(
                            dict(
                                earlier_symbols="".join("ABC"[int(i)] for i in state[j].argmax(-1)),
                                evidence_readout=state[j].tolist(),
                                measured_symbol_source=reference[:3],
                                observation="ABC"[BRANCHES[j][step]],
                                native_forecast=arm(node["endpoint"]["native"], label)[j].tolist(),
                                decoded_posterior=arm(node["endpoint"]["post_check"], label)[j].tolist(),
                                within_effect_tolerance=bool(fits[j]),
                            )
                        )
                    disclosures.append(declarations)
                complete = (
                    evidence_matches[0] & evidence_matches[1] & endpoint_matches[0] & endpoint_matches[1]
                )
                coverage[f"{schedule}/{label}"].append(
                    (int(complete.sum()), int((rated[0] & rated[1]).sum()))
                )
                if label == "rank12":
                    reports.append(
                        dict(
                            receiver=case["receiver"],
                            donor=case["donor"],
                            writer_belief=case["belief"].tolist(),
                            schedule=schedule,
                            steps=disclosures,
                            verified_complete=complete.tolist(),
                        )
                    )
    metrics = {
        k: dict(exact=int(torch.cat(v).sum()), branches=sum(len(y) for y in v)) for k, v in scored.items()
    }
    joint = {
        k: dict(complete=sum(a for a, b in v), branches=sum(b for a, b in v)) for k, v in coverage.items()
    }
    return dict(evidence=metrics, complete=joint), reports


def local_response(path):
    file = path / "local_response.jsonl"
    if not file.exists():
        return None
    rows = [json.loads(x) for x in file.read_text().splitlines()]
    table = defaultdict(list)
    interactions = []
    for r in rows:
        actual = {}
        for trial in r["trials"]:
            scale = tuple(trial["scale"])
            got, pred, check = (torch.tensor(trial[k]) for k in ("actual", "predicted", "check"))
            mass = torch.tensor(trial["mass"])
            old_q = got[..., 3:]
            qualified = (diff_tv(got) >= 0.005).all(-1) & (check.abs().sum(-1) / 2 >= 0.005)
            qualified &= (F.cosine_similarity(old_q, check, dim=-1) >= 0.7) & (
                (old_q - check).abs().sum(-1) / 2 <= 0.04
            )
            qualified &= mass >= 0.35
            actual[scale] = got
            y = list(got.unbind(1))
            rated = list(qualified.unbind(1))
            table[scale, "jacobian"].append(score_prediction(y, rated, list(pred.unbind(1))))
            table[scale, "unchanged"].append(score_prediction(y, rated, [torch.zeros_like(h) for h in y]))
        interactions.append(diff_tv(actual[(1.0, 1.0)] - actual[(1.0, 0.0)] - actual[(0.0, 1.0)]).mean(0))
    return (
        dict(
            directions=len(rows),
            forecasts={f"{a[0]}_{a[1]}/{b}": aggregate(v) for (a, b), v in table.items()},
            interaction_tv=torch.stack(interactions).mean(0).tolist(),
        )
        if rows
        else None
    )


def factored_events(path, depth):
    file = path / "factored.json"
    if not file.exists():
        return
    from inkling_transition_factor import outcome, qualification

    captured = json.loads(file.read_text())
    all_arms = captured["arms"]
    records = []
    for case in captured["cases"]:
        data = [{k: torch.tensor(v) for k, v in node.items()} for node in case["endpoint"]]
        read = [torch.tensor(x) for x in case["source_probabilities"]]
        measured = [outcome(x) for x in data]
        predicted_q = [x["post_check"].unflatten(0, (len(all_arms), len(BRANCHES))) for x in data]
        predicted_p = [x["native"].unflatten(0, (len(all_arms), len(BRANCHES))) for x in data]
        rated = [qualification(x, 0.005) for x in data]
        for mode in ("flat12", "factored", "factored_sparse64", "factored_sparse256", "factored_sparse1024"):
            i = all_arms.index(mode)
            for j, observation in enumerate(BRANCHES):
                steps = []
                for s in range(2):
                    source = read[s][i, j]
                    reported = "".join("ABC"[u] for u in source.argmax(-1).tolist())
                    effect = measured[s][1, j]
                    error = diff_tv(measured[s][i, j] - effect)
                    verified = (
                        reported == case["donor"][:3]
                        and bool(rated[s][j])
                        and bool((error <= diff_tv(effect) / 2).all())
                    )
                    steps.append(
                        dict(
                            input_observation="ABC"[observation[s]],
                            reported_earlier_symbols=reported,
                            earlier_symbol_distributions=source.tolist(),
                            mess3_belief_implied_by_earlier_symbols=context(reported)[:3].tolist(),
                            replayed_posterior_estimate=predicted_q[s][i, j].tolist(),
                            replayed_native_forecast=predicted_p[s][i, j].tolist(),
                            verified_against_full_edit=verified,
                            evaluated=bool(rated[s][j]),
                            effect_error_tv=error.tolist(),
                        )
                    )
                records.append(
                    dict(
                        depth=depth,
                        receiver=case["receiver"],
                        donor=case["donor"],
                        code=mode,
                        verified_complete=all(s["verified_against_full_edit"] for s in steps),
                        steps=steps,
                    )
                )
    (path / "factored_traces.jsonl").write_text(
        "".join(json.dumps(x, allow_nan=False) + "\n" for x in records)
    )


def run(path):
    info = json.loads((path / "settings.json").read_text())
    data = [torch.load(path / f"{group}_{a}_{b}.pt", weights_only=True) for group, a, b in info["pairs"]]
    fitting = [c for c in data if c["group"] == "fit"]
    test = [c for c in data if c["group"] != "fit"]
    prefix = {c[k][:3] for c in test for k in ("receiver", "donor")}
    traced = {c[k][:3] for c in fitting for k in ("receiver", "donor")}
    assert not (prefix & traced or prefix & {x[:3] for x in info["calibration"]})
    forecasts, branches = fit_portable(fitting, test, info)
    semantic, reports = oracle(fitting, test, info)
    result = dict(
        depth=info["depth"],
        fit=len(fitting),
        test=len(test),
        unseen_evidence_prefixes=sorted(prefix),
        codec=replay_scores(test),
        portable=forecasts,
        mediation=mediation(test, info),
        physical=physical(test, info),
        semantic=semantic,
        local_response=local_response(path),
    )
    (path / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (path / "forecasts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in branches))
    (path / "semantic_traces.jsonl").write_text("".join(json.dumps(x) + "\n" for x in reports))
    factored_events(path, info["depth"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    for path in p.parse_args().paths:
        run(path)
