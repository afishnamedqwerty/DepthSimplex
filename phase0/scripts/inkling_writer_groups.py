"""Collect writer-group effects and audit the message routes that carry them."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from inkling_causal_ledger import load_circuit, trajectories
from inkling_native_ledger import BASE, LENGTH, STEPS, batch_capture, p_read, references, ridge, write
from inkling_transition_cases import MESS3
from phase0.analysis.inkling import budget

SEED = 128341
WIDTH = 30
RECIPES = ("left", "right", "both", "reversed")
CONTRASTS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))
BUDGETS = (2, 4, 8, 12)
NREADERS = 12


def split():
    rng = np.random.default_rng(SEED)
    words = ["".join(x) for x in product("ABC", repeat=BASE)]
    rng.shuffle(words)
    prefixes = dict(fit=words[:6], verify=words[6:11], calibrate=words[11:18], test=words[18:])
    pools = {}
    for role, allowed in prefixes.items():
        ordered = {}
        while len(ordered) < 58:
            sample, _ = MESS3.sample(128, LENGTH, rng)
            for values in sample:
                w = "".join("ABC"[i] for i in values)
                if w[:BASE] in allowed:
                    ordered[w] = None
        pools[role] = list(ordered)[:58]
    return prefixes, pools


def train_heads(taps, pools):
    post, writers = [], []
    for role in ("fit", "verify"):
        clean = taps[role]
        exact = torch.tensor(np.stack([references(w) for w in pools[role]]), dtype=torch.float32)
        post.append(ridge(clean["h"].flatten(0, 1), exact.flatten(0, 1).log(), 0.05))
        writers.append(
            [
                ridge(clean["writers"][:, :, j].flatten(0, 1), exact.flatten(0, 1).log(), 0.05)
                for j in range(2)
            ]
        )
    return post, writers


def taps_for(circuit, pools, roles):
    return {k: batch_capture(circuit, pools[k]) for k in roles}


def nominees(tap, words, probes, count):
    # Both donors share observations 4 and 5 with the recipient, so reversal
    # leaves those observation symbols unchanged at both writer cuts.
    writers = tap["writers"][:, :2, :2]
    charts = torch.stack(
        [torch.stack([p_read(writers[:, :, j], h[j]) for j in range(2)], dim=2) for h in probes], dim=1
    )
    cases = []
    for i, word in enumerate(words):
        options = [
            k
            for k, w in enumerate(words)
            if w[:BASE] != word[:BASE] and w[BASE : BASE + 2] == word[BASE : BASE + 2]
        ]
        if len({words[k][:BASE] for k in options}) < 2:
            continue
        q = charts[i]
        scores = (charts - q).abs().sum(-1).mean((1, 3))
        d = max(options, key=lambda k: float(scores[k, 0]))
        e = max(
            (k for k in options if words[k][:BASE] != words[d][:BASE]),
            key=lambda k: float(
                scores[k, 1] + 0.5 * (charts[k, :, 1] - charts[d, :, 1]).abs().sum(-1).mean()
            ),
        )
        ids = (i, d, e)
        source = [[j for j in range(BASE) if words[k][j] != word[j]][-1] for k in (d, e)]
        group_charts = charts[list(ids)]
        case = dict(
            history=word,
            donors=[words[d], words[e]],
            sources=source,
            writers=writers[list(ids)],
            charts=group_charts,
            clean=tap["native"][i],
            attention=tap["attention"][i, :, 12:24],
            reads=tap["writes"][i, :, 12:24],
            tap_index=i,
        )
        cases.append(case)
        if len(cases) == count:
            return cases
    raise ValueError(f"Only {len(cases)} histories have matched donor pairs, expected {count}")


def passive_features(case):
    # Features available before any intervention. The matching baselines use
    # the current source's actual write strength and native attention weight.
    rows = []
    for t in range(STEPS):
        j = case["sources"][min(t, 1)]
        packet = case["reads"][t, :, j]
        raw = case["reads"][t].sum(-2)
        a = case["attention"][t, :, j]
        rows.append(
            torch.cat(
                (
                    packet,
                    packet.norm(dim=-1, keepdim=True).log1p(),
                    raw.norm(dim=-1, keepdim=True).log1p(),
                    a[:, None],
                ),
                dim=1,
            )
        )
    return torch.stack(rows)


def plan_info(case):
    return {k: case[k] for k in ("history", "donors", "sources", "tap_index")}


def partition_projections(probes):
    return [torch.linalg.qr(torch.cat([h[j][0] for h in probes], dim=1), mode="reduced").Q for j in range(2)]


def program(recipes=RECIPES):
    return [("writer", r, None) for r in recipes]


def add_group(lanes, name, scope, both=True):
    for mode in ("install", "restore") if both else ("install",):
        lanes.extend((f"{name}_{mode}", r, scope) for r in RECIPES)


def flow(group):
    return torch.isin(torch.arange(NREADERS), torch.as_tensor(group)).expand(STEPS, -1).clone()


def execute(circuit, head, case, specifications, projections=None, capture=False, matched_writer=False,
            control_plane=False, payload_arms=None, payload_basis=None):
    if len(specifications) + 2 > WIDTH:
        raise ValueError("Packet overflow")
    device = circuit.model.device
    original = case["writers"][0].to(device)
    writers = case["writers"].to(device)
    choices = {"left": (1, 0), "right": (0, 2), "both": (1, 2), "reversed": (2, 1)}
    frame = {r: k + 1 for k, (m, r, _) in enumerate(specifications) if m == "writer"}
    changes, captures = {}, {}
    control_rows = {}
    mix_lanes, mix_error = {}, {}
    payload_deltas, clamps = {}, {}
    if payload_arms is not None and (not control_plane or len(payload_arms) != 4):
        raise ValueError("Payload interventions require four named arms and the reader audit")
    if control_plane:
        from phase0.analysis.inkling_control_plane import capture_controls, reader_inventory, routing_inputs
        from phase0.analysis.inkling_control_plane import writer_score_delta

        reader_names, reader_queries = reader_inventory(circuit.core)
        fibers = {r: k + 1 for k, (m, r, _) in enumerate(specifications) if m == "fiber"}
        mix_lanes = {r: tuple(range(start, start + 4)) for r, start in
                     zip(("both", "reversed"), (len(specifications) + 1, len(specifications) + 5), strict=True)}
        if len(specifications) + 4 * len(mix_lanes) + 2 > WIDTH:
            raise ValueError("Control-plane mixture lanes exceed the native packet width")
        if payload_arms is not None:
            clamps = {arm: [lane for lanes in mix_lanes.values() for name, lane in zip(payload_arms, lanes, strict=True)
                            if name in (arm, "both")] for arm in ("gates", "router")}
    if projections is not None:
        projections = [x.to(device) for x in projections]
    writable = (circuit.layers[len(circuit.layers) // 2 - 1], circuit.layers[-1])

    def decorate(hooks, t):
        if any(clamps.values()):
            for layer_index, layer in enumerate(circuit.core.layers):
                if layer_index < circuit.layers[0]:
                    continue
                if clamps["gates"] and layer_index in circuit.layers:
                    def clamp_gate(module, args, out):
                        result = out.clone()
                        result[clamps["gates"]] = out[0]
                        return result

                    for channel in ("q", "k", "v", "mlp"):
                        gate = getattr(layer, f"{channel}_message_gate")
                        for projection in (gate.forget_gate_proj, gate.message_gate_proj):
                            hooks.callback(projection.register_forward_hook(clamp_gate).remove)
                if clamps["router"]:
                    def clamp_router(module, args, out):
                        logits, weights, ids = out
                        result_weights, result_ids = weights.clone(), ids.clone()
                        result_weights[clamps["router"]] = weights[0]
                        result_ids[clamps["router"]] = ids[0]
                        return logits, result_weights, result_ids

                    hooks.callback(layer.mlp.gate.register_forward_hook(clamp_router).remove)
        if control_plane:
            control_rows[t] = {}
            if payload_arms is None:
                capture_controls(circuit.core, hooks, control_rows[t], len(specifications) + 1)
        counts = [0, 0]
        for block, layer in enumerate(writable):

            def build(b):
                def inject(module, args, out):
                    counts[b] += 1
                    if counts[b] != 1 or t >= 2:
                        return None
                    replacement = out.clone()
                    settings = list(enumerate(specifications, 1))
                    if payload_arms is None:
                        settings.extend((lanes[-1], ("fiber", recipe, None)) for recipe, lanes in mix_lanes.items())
                    for k, (m, recipe, scope) in settings:
                        who = choices[recipe][t]
                        if (
                            not who
                            or m not in ("writer", "left_block", "right_block", "geometry", "fiber")
                            and not m.endswith("_restore")
                        ):
                            continue
                        if (m == "left_block" and b == 1) or (m == "right_block" and b == 0):
                            continue
                        value = writers[who, t, b]
                        if m in ("geometry", "fiber"):
                            # Apply the perturbation to the live clean writer. The two
                            # components are matching pieces of the same donor contrast.
                            baseline = replacement[0, -1].float()
                            delta = value - (baseline if matched_writer else original[t, b])
                            q = projections[b]
                            visible = q @ (q.T @ delta)
                            value = baseline + (visible if m == "geometry" else delta - visible)
                        replacement[k, -1] = value.to(replacement)
                    if capture or payload_arms is not None:
                        captures[t, b] = replacement[:, -1].float().cpu()
                    return replacement

                return inject

            hooks.callback(circuit.core.layers[layer].register_forward_hook(build(block)).remove)

        seen = 0

        def receiver(module, args, output):
            nonlocal seen
            seen += 1
            if seen > NREADERS:
                return None
            r = args[2]
            modified = output.clone()
            for k, (mode, recipe, scope) in enumerate(specifications, 1):
                if scope is None or not scope[t, r]:
                    continue
                modified[k, -1] = output[0 if mode.endswith("_restore") else frame[recipe], -1]
            if capture:
                changes[t, r] = (modified[:, -1].float() - modified[0, -1].float()).norm(dim=(-1, -2)).cpu()
            if control_plane:
                values, scores = routing_inputs(module, args)
                beta = scores.softmax(-1)
                mix_error[t, r] = ((beta @ values) - output).abs().max().cpu()
                for recipe, lanes in mix_lanes.items():
                    source = fibers[recipe]
                    if payload_arms is None:
                        route_lane, payload_lane, joint_lane, restore_lane = lanes
                        modified[route_lane] = beta[source] @ values[0]
                        modified[payload_lane] = beta[0] @ values[source]
                        modified[joint_lane] = output[source]
                        modified[restore_lane] = output[0]
                    else:
                        delta = values[source] - values[0]
                        if r == 0:
                            payload_deltas[t, recipe] = delta[0].cpu().clone()
                        for arm, lane in zip(payload_arms, lanes, strict=True):
                            if isinstance(arm, int):
                                basis = payload_basis[:, :arm]
                                payload = values[0] + (delta @ basis) @ basis.T
                            elif arm == "zero":
                                payload = values[0]
                            else:
                                payload = values[source]
                            modified[lane] = beta[0] @ payload
                if payload_arms is None:
                    count = len(specifications) + 1
                    control_rows[t][f"pass2_message:{r}"] = dict(
                        beta=beta[:count, -1].cpu(),
                        log_odds=scores[:count, -1].diff(dim=-1).squeeze(-1).cpu(),
                        payload_delta_l2=(values[:count, -1] - values[:1, -1]).norm(dim=-1).cpu(),
                    )
            return modified

        hooks.callback(circuit.core.message_input.register_forward_hook(receiver).remove)

    out = circuit.traverse([case["history"]] * WIDTH, capture=capture, decorate=decorate)
    q = trajectories(out, head)
    label = [("clean", "")] + [(x[0], x[1]) for x in specifications]
    groups = {}
    for method in dict.fromkeys(name for name, _ in label[1:]):
        lanes = [0] + [label.index((method, recipe)) for recipe in RECIPES]
        groups[method] = torch.stack([q[lanes[a]] - q[lanes[b]] for a, b in CONTRASTS])
    measured = dict(
        groups=groups,
        mass=out["mass"][: len(label)],
        clean=q[0],
        identity=float((q[0] - q[-1]).abs().sum(-1).max() * 50),
        labels=label,
    )
    if capture:
        used = torch.stack(
            [out["writes"][:, t, NREADERS : 2 * NREADERS, case["sources"][min(t, 1)]] for t in range(STEPS)],
            dim=1,
        )
        measured.update(
            used=used[: len(label)],
            used_identity=(used[0] - used[-1]).norm(dim=-1),
            changed_messages=torch.stack(
                [torch.stack([changes[t, r] for r in range(NREADERS)], dim=1) for t in range(STEPS)], dim=1
            )[: len(label)],
            actual_writers=torch.stack(
                [torch.stack([captures[t, b] for b in range(2)], dim=1) for t in range(2)], dim=1
            )[: len(label)],
        )
    if payload_arms is not None:
        measured["control_plane"] = dict(mix_reconstruction_max_abs=max(float(error) for error in mix_error.values()))
        measured["payload"] = dict(
            delta={recipe: torch.stack([payload_deltas[t, recipe] for t in range(STEPS)]) for recipe in mix_lanes},
            effects={recipe: {str(arm): q[lane] - q[0] for arm, lane in zip(payload_arms, lanes, strict=True)}
                     for recipe, lanes in mix_lanes.items()},
            chart_orthogonal_full={recipe: q[lane] - q[0] for recipe, lane in fibers.items()},
            actual_writers={recipe: torch.stack([
                torch.stack([captures[t, b][[0, fibers[recipe]]] for b in range(2)]) for t in range(2)
            ]) for recipe in mix_lanes},
        )
    elif control_plane:
        if not capture:
            raise ValueError("Control-plane output requires captured writers")
        measured["control_plane"] = dict(
            reader_ids=reader_names,
            lanes=label,
            writer_score_delta=torch.stack([
                writer_score_delta(circuit.core.message_input, r, reader_queries)
                for r in measured["actual_writers"].flatten(1, 2).unbind(1)
            ], dim=1),
            receiver=control_rows,
            mix_reconstruction_max_abs=max(float(error) for error in mix_error.values()),
            fiber_mix={recipe: dict(
                full=q[fibers[recipe]] - q[0],
                route_only=q[route_lane] - q[0],
                payload_only=q[payload_lane] - q[0],
                joint_install=q[joint_lane] - q[0],
                restored=q[restore_lane] - q[0],
                interaction=q[joint_lane] - q[route_lane] - q[payload_lane] + q[0],
            ) for recipe, (route_lane, payload_lane, joint_lane, restore_lane) in mix_lanes.items()},
        )
    return measured


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def collect(root):
    root.mkdir(parents=True, exist_ok=True)
    journal = root / "design.jsonl"
    incomplete = {"frozen.json", "heads.pt", "design.jsonl"}
    if any(p.name not in incomplete for p in root.iterdir()) or (journal.exists() and journal.stat().st_size):
        raise FileExistsError(root)
    prefixes, pools = split()
    circuit, revision = load_circuit()
    rng = torch.Generator().manual_seed(SEED)
    with budget(circuit.model, 3):
        clean = taps_for(circuit, pools, ("fit", "verify"))
        post, writer = train_heads(clean, pools)
        cases = {
            role: nominees(clean[role], pools[role], writer, n) for role, n in (("fit", 16), ("verify", 8))
        }
        settings = dict(
            checkpoint=revision,
            seed=SEED,
            prefixes=prefixes,
            pools=pools,
            design=[plan_info(x) for cs in cases.values() for x in cs],
            budgets=BUDGETS,
        )
        (root / "frozen.json").write_text(json.dumps(settings, indent=2) + "\n")
        torch.save(dict(post=post, writer=writer, oracle=clean["fit"]["writes"]), root / "heads.pt")
        rows = []
        with journal.open("w", buffering=1) as sink:
            for role, cs in cases.items():
                for case in cs:
                    groups = {}
                    lanes = program()
                    for k in (2, 4, 5, 8, 10, 12):
                        order = torch.stack([torch.randperm(NREADERS, generator=rng) for _ in range(STEPS)])
                        name = f"random{k}"
                        groups[name] = order.argsort(dim=1) < k
                        add_group(lanes, name, groups[name], both=False)
                    hit = execute(circuit, post, case, lanes)
                    rows.append(
                        dict(
                            role=role,
                            info=plan_info(case),
                            features=passive_features(case),
                            writers=case["writers"],
                            charts=case["charts"],
                            mask=groups,
                            **hit,
                        )
                    )
                    write(sink, jsonable(dict(role=role, **plan_info(case), **hit)))
                    print("Physical writer-group design", case["history"], flush=True)
        torch.save(rows, root / "design.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--phase", choices=("collect", "evaluate", "matched_geometry", "matched_geometry_readers"),
                   default="collect")
    a = p.parse_args()
    if a.phase == "collect":
        collect(a.root)
    elif a.phase.startswith("matched_geometry"):
        from inkling_writer_groups_eval import matched_geometry

        matched_geometry(a.root, control_plane=a.phase == "matched_geometry_readers")
    else:
        from inkling_writer_groups_eval import evaluate

        evaluate(a.root)


if __name__ == "__main__":
    main()
