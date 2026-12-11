"""Commit and score held-out recurrent replays for the decoder-null state experiment."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import math

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from linsys_event_composition import ARM_NAMES, schedule, select_events
from linsys_family_audit import LENGTH, N, P, audit_panel, event_panel, write
from linsys_family_fit import average_precision, predict, read_jsonl, tv
from linsys_fiber_state import (
    H, K, METHODS, ROLES, WINDOW, check_equal_decoder, edit, groups, native_rollout,
    projected, role_frames, roll, rotate, sham, sources, typed_state,
)
from linsys_natural_repairs import decode

PROB = N * P
TRANSPLANTS = ("random", "pca", "causal")
SINGLE_ARMS = ("identity", "full", "sham", *TRANSPLANTS)
SINGLE_REFS = (("joint", 1, 0),)
PAIR_REFS = (("whole", 3, 0), ("remove_first", 3, 1), ("remove_second", 3, 2), ("reverse", 3, 4))
SUBSTANTIAL = .05


def code_rotate(z, row, frames, axes):
    result = z.copy()
    if row is None or axes is None:
        return result
    for key in ROLES:
        loc, frame = frames[key]
        indices = [row] if key == "row" else (loc - (LENGTH - N) + N).tolist()
        for i in indices:
            span = slice(PROB + i * K, PROB + (i + 1) * K)
            result[span] = rotate(torch.from_numpy(z[span]), projected(frame, axes[key])).numpy()
    return result


def select_forecasts(z):
    return z[:, list(H), :PROB].reshape(-1, len(H), N, P).tolist()


def pack_measured(model, x, enc, a, b, clean):
    result = native_rollout(model, x, enc, a, b, max(H))
    expected, _ = decode(model, clean, N, P)
    torch.testing.assert_close(result["decoded"][0], expected, rtol=0, atol=0)
    return dict(p=result["p"][:, list(H)].tolist(), residues=result["residue"][:, list(H)].int().tolist())


def arc_probe(model, x, enc, frames):
    """Differentiate the native future along the full rotation at angle fraction zero."""
    direction = torch.zeros_like(x)
    small = {}
    for role, (ix, (u, w, c, s)) in frames.items():
        angle = math.atan2(s, c)
        x_role = x[ix].double()
        direction[ix] = (angle * ((x_role @ u)[:, None] * w - (x_role @ w)[:, None] * u)).to(x)
        small[role] = (ix, (u, w, math.cos(angle / 16), math.sin(angle / 16)))

    def read_future(state):
        values = []
        for h in range(max(H) + 1):
            if h in (0, *H):
                values.append(model.decode(state[0, -N:])[:, :P].softmax(-1))
            if h < max(H):
                state = model.step(state, enc)
        return torch.stack(values)

    with sdpa_kernel(SDPBackend.MATH):
        value, tangent = torch.func.jvp(read_future, (x[None],), (direction[None],))
    return edit(x, small, ROLES), dict(
        derivative=tangent[1:].tolist(), identity_baseline=value[1:].tolist(),
        initial_derivative_tv_points=float(50 * tangent[0].abs().sum(-1).mean()),
        displacement_norm=float(direction.norm()),
    )


def single_fork(model, x, a, b, t, r, frames, controls, bases, trans):
    states = torch.stack([x, edit(x, frames, ROLES), edit(x, controls, ROLES),
                          *(edit(x, frames, ROLES, bases[k]) for k in TRANSPLANTS)])
    equivalence = check_equal_decoder(model, states)
    _, p = decode(model, states, N, P)
    p = p[:1].expand_as(p)  # the intervention preserves the initial head in real arithmetic
    g = groups(states)
    ans = {}
    compact = {}
    geometry = {}
    full_delta = (states[1] - x).double().flatten()
    for name in METHODS:
        axes = bases.get(name)
        z = typed_state(p, g, axes).numpy()
        reference = z[[0, 1]]
        ans[name] = select_forecasts(roll(reference, a, b, t, trans, name, max(H)))
        if axes is not None:
            trial = code_rotate(z[0].astype(float), r, frames, axes)
            np.testing.assert_allclose(trial, z[SINGLE_ARMS.index(name)], atol=2e-6, rtol=2e-5)
            compact[name] = select_forecasts(roll(np.stack((z[0], trial)), a, b, t, trans, name, max(H)))
            delta = (states[SINGLE_ARMS.index(name)] - x).double().flatten()
            geometry[name] = dict(
                norm_ratio=float(delta.norm() / full_delta.norm().clamp_min(1e-12)),
                cosine=float(torch.nn.functional.cosine_similarity(delta, full_delta, dim=0)),
            )
    return states, dict(forecast=ans, compact_forecast=compact, initial_equivalence=equivalence, geometry=geometry)


def abstract_pair(model, x, a, b, times, recipes, frames, bases, trans):
    _, p = decode(model, x, N, P)
    g = groups(x)
    t, u = times
    first, second = zip(*recipes, strict=True)
    ans = {}
    for name in METHODS:
        axes = bases.get(name)
        z = typed_state(p, g, axes).numpy().astype(float)
        stage = np.stack([code_rotate(z, row, frames[t].get(row), axes) for row in first])
        mid = roll(stage, a, b, t, trans, name, u - t)[:, -1]
        stage = np.stack([code_rotate(q, row, frames[u].get(row), axes) for q, row in zip(mid, second, strict=True)])
        ans[name] = select_forecasts(roll(stage, a, b, u, trans, name, max(H)))
    return ans


def physical_pair(model, h, e, a, b, times, recipes, frames, codec):
    t, u = times
    x = h[t].repeat(len(recipes), 1, 1)
    equiv = []
    for stage, time in enumerate(times):
        edited = torch.stack([x[i] if rows[stage] is None else edit(
            x[i], frames[time][rows[stage]], ROLES, codec) for i, rows in enumerate(recipes)])
        # Compare each edited incoming branch against its own pre-edit decoder.
        equiv.extend(check_equal_decoder(model, torch.stack((old, new))) for old, new in zip(x, edited, strict=True))
        x = edited
        if stage == 0:
            for _ in range(u - t):
                x = model.step(x, e)
    effects = pack_measured(model, x, e, a, b, h[u:u + max(H) + 1])
    return dict(**effects, max_tv_points=max(v["max_tv_points"] for v in equiv),
                argmax_changes=sum(v["argmax_changes"] for v in equiv),
                answer_argmax_changes=sum(v["answer_argmax_changes"] for v in equiv),
                max_logit_difference=max(v["max_logit_difference"] for v in equiv))


def summary_events(records):
    keys = records[0]["scores"]
    grid = {}
    for name in keys:
        labels, values = [], []
        top = flags = found = hit_systems = 0
        for rec in records:
            v = np.array(rec["scores"][name])
            truth = np.zeros(len(v), dtype=bool)
            for entry in rec["audit"]:
                i = entry["index"]
                truth[i] = rec["windows"][i][2] == 1 and entry["horizons"]["4"]["positive"]["joint"]
            labels.extend(truth)
            values.extend(v)
            shortlist = rec["top5"][name]
            alarms = rec["alarms"].get(name, [])
            top += int(truth[shortlist].sum())
            found += int(truth[alarms].sum())
            hit_systems += int(truth[shortlist].any())
            flags += len(alarms)
        grid[name] = dict(positives=int(sum(labels)), total=len(labels), top5=top,
                          systems_with_top5_hit=hit_systems, average_precision=average_precision(labels, values))
        if name in records[0]["alarms"]:
            grid[name].update(alarms=flags, alarm_hits=found, false_positive_rate=(flags - found) / (len(labels) - sum(labels)))
    return grid


def paired_ci(values):
    """Descriptive paired bootstrap over independent systems."""
    v = np.array(values)
    rng = np.random.default_rng(8172)
    boot = rng.choice(v, (10000, len(v)), replace=True).mean(1)
    return [float(v.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def summary_replays(records, refs, arms, is_pair=False):
    categories, strict = defaultdict(list), defaultdict(list)
    for rec in records:
        full = np.asarray(rec["measured"]["full"]["p"] if is_pair else rec["measured"]["p"][:2])
        predictions = {f"open_{n}": (np.asarray(p), full) for n, p in rec["forecast"].items()}
        predictions["zero"] = (np.zeros_like(full), full)
        if is_pair:
            for n in TRANSPLANTS:
                compact = np.asarray(rec["measured"][n]["p"])
                predictions[f"physical_{n}"] = (compact, full)
                predictions[f"open_{n}_own_physical"] = (np.asarray(rec["forecast"][n]), compact)
        else:
            p = np.asarray(rec["measured"]["p"])
            jac = np.asarray(rec["jacobian"]["derivative"])
            small = np.stack((p[0], np.asarray(rec["small_rotation"]["p"])[1]))
            predictions["jacobian_full"] = (np.stack((np.zeros_like(jac), jac)), full)
            predictions["jacobian_small"] = (np.stack((np.zeros_like(jac), jac / 16)), small)
            predictions["zero_small"] = (np.zeros_like(small), small)
            for n in (*TRANSPLANTS, "sham"):
                ix = SINGLE_ARMS.index(n)
                compact = p[[0, ix]]
                predictions[f"physical_{n}"] = (compact, full)
                if n in rec["compact_forecast"]:
                    predictions[f"open_{n}_own_physical"] = (np.asarray(rec["compact_forecast"][n]), compact)
        assert full.shape[0] == len(arms)
        for name, (pred, target) in predictions.items():
            for j, h in enumerate(H):
                checks = []
                for label, i, k in refs:
                    effect = target[i, j] - target[k, j]
                    forecast = pred[i, j] - pred[k, j]
                    actual, error = float(tv(effect, np.zeros_like(effect))[0]), float(tv(forecast, effect)[0])
                    categories[label, h, name].append((actual, error))
                    if actual >= SUBSTANTIAL:
                        checks.append(error <= actual / 2)
                if len(checks) >= 2:
                    strict[h, name].append(all(checks))
    scores = {}
    for (label, h, name), values in categories.items():
        actual, error = np.array(values).T
        mask = actual >= SUBSTANTIAL
        scores.setdefault(f"{label}/{h}", {})[name] = dict(
            n=len(actual), actual_points=float(100 * actual.mean()), error_points=float(100 * error.mean()),
            gains_points_ci=paired_ci(100 * (actual - error)),
            substantial=int(mask.sum()), half_effect=int((mask & (error <= actual / 2)).sum()))
    for (h, name), passed in strict.items():
        scores.setdefault(f"strict/{h}", {})[name] = dict(eligible=len(passed), passed=int(sum(passed)))
    return scores


@torch.no_grad()
def run(collector, args, artifact):
    from linsys_fiber_state import event_vector

    out, model = args.out, collector.model
    bases = {name: {role: torch.tensor(q, dtype=torch.float64) for role, q in bundle.items()}
             for name, bundle in artifact["basis"].items()}
    trans = artifact["transitions"]
    event_records, single_records, paired_records = [], [], []
    names = ("qualification", "event_commits", "event_audits", "single_commits", "single_replays", "pair_commits", "pair_replays")
    with ExitStack() as stack:
        files = {n: stack.enter_context((out / f"{n}.jsonl").open("x", buffering=1)) for n in names}
        for case, h, e, a, b, entries in collector.cases("test", args.count, args.audit, files["qualification"]):
            identity = dict(id=case["id"], family=case["family"])
            vectors = event_vector(entries, h, e, a, model, collector.rope, bases)
            scores = {name: predict(head["fit"], vectors[name]).tolist() for name, head in artifact["events"].items()}
            scores["symbolic"] = [row["change"] + .01 * max(row["lens"][-3:]) for row in entries]
            scores["uniform"] = collector.random.random(len(entries)).tolist()
            top5 = {key: np.argsort(-np.array(v), kind="stable")[:5].tolist() for key, v in scores.items()}
            alarms = {key: np.flatnonzero(np.asarray(scores[key]) > head["threshold"]).tolist()
                      for key, head in artifact["events"].items()}
            nominees = select_events(entries, scores["causal"])
            event = dict(**identity, windows=[(x["t"], x["row"], x["change"]) for x in entries],
                         scores=scores, top5=top5, alarms=alarms, sequence=[[x["t"], x["row"]] for x in nominees])
            write(files["event_commits"], event)
            panel = event_panel(entries, collector.random)
            audit = audit_panel(model, h, e, a, b, entries, panel, collector.gen)
            write(files["event_audits"], dict(**identity, audit=audit))
            event_records.append(dict(**event, audit=audit))
            single = next((entries[i] for i in np.argsort(-np.array(scores["causal"]), kind="stable")
                           if entries[i]["change"] == 1), None)
            if single is None:
                continue
            roles = sorted({x["row"] for x in [single, *nominees]})
            donor = sources(model, collector.task, case, roles, 2, WINDOW)
            t, r = single["t"], single["row"]
            frames = role_frames(h[t], donor[r][t], a, r, collector.full)
            controls = {name: (ix, sham(frame, collector.full, collector.gen)) for name, (ix, frame) in frames.items()}
            single_key = dict(**identity, time=t, row=r, arms=SINGLE_ARMS)
            states, forecasts = single_fork(model, h[t], a, b, t, r, frames, controls, bases, trans)
            small, tangent = arc_probe(model, h[t], e, frames)
            write(files["single_commits"], dict(**single_key, **forecasts, jacobian=tangent))
            single_out = pack_measured(model, states, e, a, b, h[t:t + max(H) + 1])
            small_out = pack_measured(model, torch.stack((h[t], small)), e, a, b, h[t:t + max(H) + 1])
            write(files["single_replays"], dict(**single_key, measured=single_out, small_rotation=small_out))
            if not nominees:
                continue
            times, rows = ([d[key] for d in nominees] for key in ("t", "row"))
            recipes = schedule(rows)
            frames = {time: {row: role_frames(h[time], donor[row][time], a, row, collector.full) for row in rows}
                      for time in times}
            pair_key = dict(**identity, times=times, rows=rows, arms=ARM_NAMES)
            fore = abstract_pair(model, h[times[0]], a, b, times, recipes, frames, bases, trans)
            write(files["pair_commits"], dict(**pair_key, forecast=fore))
            measured = {name: physical_pair(model, h, e, a, b, times, recipes, frames, axes)
                        for name, axes in (("full", None), *bases.items())}
            write(files["pair_replays"], dict(**pair_key, measured=measured))

    qualified = read_jsonl(out / "qualification.jsonl")
    fit_qualified = read_jsonl(args.frozen.parent / "qualification.jsonl")
    by_split = defaultdict(set)
    for row in fit_qualified + qualified:
        key = json.dumps([row["a"], row["b"]])
        stage = row["id"].split("/")[1]
        assert key not in by_split[stage], row["id"]
        by_split[stage].add(key)
    assert not (by_split["fit"] & by_split["cal"] or by_split["fit"] & by_split["test"] or by_split["cal"] & by_split["test"])
    for prefix, dst in (("single", single_records), ("pair", paired_records)):
        committed = read_jsonl(out / f"{prefix}_commits.jsonl")
        did_run = read_jsonl(out / f"{prefix}_replays.jsonl")
        for one, two in zip(committed, did_run, strict=True):
            assert one["id"] == two["id"]
            dst.append(one | two)
    result = dict(screened=dict(Counter(r["family"] for r in qualified)), splits_exactly_disjoint=True)
    for family in ("all", *sorted(result["screened"])):
        def restrict(records):
            return [r for r in records if family in ("all", r["family"])]
        ev, si, pa, qu = map(restrict, (event_records, single_records, paired_records, qualified))
        result[family] = dict(
            competence=[sum(x["competence"][j] for x in qu) for j in range(3)],
            audited=len(ev), single_count=len(si), pair_count=len(pa),
            events=summary_events(ev) if ev else {},
            single=summary_replays(si, SINGLE_REFS, ("identity", "full")) if si else {},
            pair=summary_replays(pa, PAIR_REFS, ARM_NAMES, is_pair=True) if pa else {},
            equivalence=dict(
                single_max=max((s["initial_equivalence"]["max_tv_points"] for s in si), default=0),
                single_argmax_changes=sum(s["initial_equivalence"]["argmax_changes"] for s in si),
                single_answer_argmax_changes=sum(s["initial_equivalence"]["answer_argmax_changes"] for s in si),
                pair_max=max((p["measured"]["full"]["max_tv_points"] for p in pa), default=0),
                pair_argmax_changes=sum(p["measured"]["full"]["argmax_changes"] for p in pa),
                pair_answer_argmax_changes=sum(p["measured"]["full"]["answer_argmax_changes"] for p in pa),
                jacobian_initial_max=max((s["jacobian"]["initial_derivative_tv_points"] for s in si), default=0)),
        )
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
