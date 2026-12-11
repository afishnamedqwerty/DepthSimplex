"""Verify clean Mess3 nominations with an isolated, full-cache native Block 3 shadow."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from inkling_cache_state import CPU_EXPERT_LAYERS, clean_inputs
from inkling_causal_ledger import trajectories
from inkling_clean_events import (
    CANDIDATES, PER_PACKET, attention_hooks, audit, observed_features, prediction, prefill, run,
)
from inkling_cue_mattr import fork_cache
from inkling_native_ledger import BASE, EVENTS, STEPS, batch_capture, local_source_fit, write
from inkling_native_ledger_score import clean_belief, gate
from inkling_open_loop import load_circuit, prior
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget, trace
from phase0.analysis.inkling_control_plane import reader_inventory, routing_inputs, writer_score_delta


WIDTH = PER_PACKET + 2
NO_OP_TV = 0.05


def read_journal(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({row["history"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty journal with unique histories")
    return rows


def nominate(scores, k):
    if len(scores) != len(CANDIDATES):
        raise ValueError("Expected a score for each frozen source and operation")
    pairs = [(2 * i, 2 * i + 1) for i in range(len(EVENTS))]
    return sorted(pairs, key=lambda pair: -max(scores[n] for n in pair))[:k]


def schedules(row, policy, k, pack_cuts=False):
    pairs = row["nominated"] if row.get("policy") == policy else nominate(row["scores"][policy], k)
    chosen = [n for pair in pairs for n in pair]
    if pack_cuts:
        return [(None, chosen)]
    return [(cut, [n for n in chosen if CANDIDATES[n][0] == cut]) for cut in range(STEPS)]


@torch.no_grad()
def shadow(circuit, word, prefix, candidates, inputs=None):
    _, layers, initial, tape = inputs if inputs is not None else clean_inputs(circuit, word, WIDTH, initial=prefix)
    device = circuit.model.device
    cache = fork_cache(initial, torch.arange(WIDTH, device=device), device)
    writers, attention = [], {}
    for t, (start, bank, args, _) in enumerate(tape):
        with ExitStack() as hooks:
            attention_hooks(circuit, hooks, t, candidates, writes=attention)
            h = start
            for layer, kwargs in zip(layers, args, strict=True):
                out = layer(h, bank, **kwargs, cache=cache)
                if layer.is_block_boundary:
                    bank = torch.cat((bank.to(h.device), h.unsqueeze(-2)), dim=-2)
                h = out
        writers.append(h)
    return writers, attention


@torch.no_grad()
def branch(circuit, word, prefix, candidates, *, edit=False, writers=None, messages=None):
    device = circuit.model.device
    cache = fork_cache(prefix, torch.arange(WIDTH, device=device), device)
    active = slice(1, 1 + len(candidates))
    seen_writers, seen_messages, routes, attention = {}, {}, {}, {}

    def decorate(stack, t):
        if edit:
            attention_hooks(circuit, stack, t, candidates, writes=attention)

        def writer_hook(module, args, out):
            if t in seen_writers:
                return None
            if writers is not None:
                out = out.clone()
                out[active] = writers[t][active]
                out[-1] = writers[t][-1]
            seen_writers[t] = out
            return out

        def message_hook(module, args, out):
            key = (t, args[2])
            if key in seen_messages:
                return None
            if messages is not None:
                out = out.clone()
                out[active] = messages[key][active]
            seen_messages[key] = out
            routes[key] = routing_inputs(module, args)
            return out

        stack.callback(circuit.core.layers[circuit.layers[-1]].register_forward_hook(writer_hook).remove)
        stack.callback(circuit.core.message_input.register_forward_hook(message_hook).remove)

    out = circuit.traverse(
        [word] * WIDTH, decorate=decorate, prefix_cache=cache, capture_logits=True,
    )
    expected = STEPS * len(circuit.layers)
    if len(seen_writers) != STEPS or len(seen_messages) != expected:
        raise RuntimeError("Incomplete pass-1 writer or pass-2 message capture")
    return out, seen_writers, seen_messages, routes, attention


def route_content_mix(routes, messages):
    """Cross the clean and edited reader probabilities and their normalized payloads."""
    route_only, content_only, controls = {}, {}, {}
    for key, (values, scores) in routes.items():
        beta = scores.softmax(-1)
        route_only[key] = beta @ values[:1]
        content_only[key] = beta[:1] @ values
        controls[key] = float(((beta @ values) - messages[key]).abs().max())
    return route_only, content_only, controls


def tv(delta):
    return 50 * delta.abs().sum(-1)


def delayed_candidate(target, mass, cut, pair):
    measured = tv(target)
    best, other = sorted(pair, key=lambda j: -float(measured[j, cut, 0]))
    strength = float(measured[best, cut, 0])
    alternative = float(measured[other, cut, 0])
    local = gate(target[best, cut].numpy(), mass[best], (0, 1), cut, 0.5)
    resolved = local and strength - alternative >= 0.5 and strength >= 1.25 * alternative
    delayed = cut < STEPS - 1 and gate(target[best, -1].numpy(), mass[best], (0, 1), STEPS - 1, 0.5)
    return best, resolved, delayed


@torch.no_grad()
def verify(circuit, word, heads, prefix, candidates, commit_prediction, *, inputs=None, nominated_lanes=None):
    """Commit a native forecast before opening the independently edited forward."""
    if not candidates or len(candidates) > PER_PACKET:
        raise ValueError("Expected a nonempty frozen packet within the native lane budget")
    active = slice(1, 1 + len(candidates))
    predicted, predicted_attention = shadow(circuit, word, prefix, candidates, inputs)
    forecast, _, predicted_messages, routes, _ = branch(circuit, word, prefix, candidates, writers=predicted)
    clean = trajectories(forecast, heads)
    delta = clean[active] - clean[:1]
    predicted_ops = tv(delta[torch.arange(len(candidates)), [c[0] for c in candidates], 0])
    forecast_p = forecast["logits"].softmax(-1)
    identity = max(float(tv(clean[-1] - clean[0]).max()), float(tv(forecast_p[-1] - forecast_p[0]).max()))
    if identity > NO_OP_TV:
        raise RuntimeError(f"Shadow no-op drift {identity:.4f} TV points for {word}")
    forecast_mass = forecast["mass"][active]
    mass_pairs = torch.stack((forecast_mass, forecast["mass"][:1].expand_as(forecast_mass)), 1).numpy()
    mediate = nominated_lanes is None
    if not mediate:
        for a, b in nominated_lanes:
            _, resolved, delayed = delayed_candidate(delta, mass_pairs, candidates[a][0], (a, b))
            mediate |= resolved and delayed
    commit_prediction(dict(target=delta, native_local_tv=predicted_ops, mass=forecast_mass,
                           identity_tv=identity, mediation_scheduled=mediate))

    physical, actual_writers, actual_messages, _, actual_attention = branch(
        circuit, word, prefix, candidates, edit=True,
    )
    observed = trajectories(physical, heads)
    physical_p = physical["logits"].softmax(-1)
    physical_identity = max(
        float(tv(observed[-1] - observed[0]).max()), float(tv(physical_p[-1] - physical_p[0]).max()),
        float(tv(observed[0] - clean[0]).max()), float(tv(physical_p[0] - forecast_p[0]).max()),
    )
    if physical_identity > NO_OP_TV:
        raise RuntimeError(f"Physical no-op drift {physical_identity:.4f} TV points for {word}")

    route_messages, content_messages, controls = route_content_mix(routes, predicted_messages)

    def effect(out):
        z = trajectories(out, heads)
        return z[active] - z[:1]

    target = observed[active] - observed[:1]
    mediation = {}
    if mediate:
        installed = effect(branch(circuit, word, prefix, candidates, messages=predicted_messages)[0])
        restored = effect(branch(circuit, word, prefix, candidates, edit=True, messages={
            key: value[:1].expand_as(value) for key, value in actual_messages.items()
        })[0])
        route_only = effect(branch(circuit, word, prefix, candidates, messages=route_messages)[0])
        content_only = effect(branch(circuit, word, prefix, candidates, messages=content_messages)[0])
        mediation = dict(installation_error_tv=tv(installed - target), restoration_residual_tv=tv(restored),
                         route_only=route_only, content_only=content_only,
                         route_content_interaction=installed - content_only - route_only)
    writer_error, message_error, beta_change, payload_change = {}, {}, {}, {}
    for key, (values, scores) in routes.items():
        label = f"{key[0]}:{key[1]}"
        actual = actual_messages[key].float()
        difference = predicted_messages[key][active].float() - actual[active]
        change = actual[active] - actual[:1]
        message_error[label] = dict(
            error_max_abs=difference.flatten(1).abs().amax(-1),
            error_l2=difference.flatten(1).norm(dim=-1),
            change_l2=change.flatten(1).norm(dim=-1),
        )
        beta_change[label] = (scores[active] - scores[:1]).diff(dim=-1).squeeze(1).squeeze(-1)
        payload_change[label] = (values[active] - values[:1]).norm(dim=-1).squeeze(1)
    for t, writer in actual_writers.items():
        writer_error[t] = (predicted[t][active] - writer[active]).flatten(1).abs().amax(-1)
    reader_names, queries = reader_inventory(circuit.core)
    projections = [
        writer_score_delta(circuit.core.message_input, writer[:, -1], queries)[active]
        for writer in predicted
    ]
    shadow_attention = {}
    for (t, layer), actual in actual_attention.items():
        recovered = predicted_attention[t, layer][active].float()
        difference = actual[active].float() - recovered
        shadow_attention[f"{t}:{layer}"] = dict(
            error_max_abs=difference.abs().amax(-1),
            error_l2=difference.norm(dim=-1),
            write_change_l2=(actual[active].float() - actual[:1].float()).norm(dim=-1),
        )
    return dict(
        target=target,
        mass=physical["mass"][active],
        baseline_mass=physical["mass"][:1].expand_as(physical["mass"][active]),
        no_op_tv=physical_identity,
        signed_error_tv=tv(delta - target),
        full_vocab_error_tv=tv(forecast_p[active] - physical_p[active]),
        writer_max_abs=writer_error,
        attention_writes=shadow_attention,
        message_fidelity=message_error,
        mix_reconstruction_max_abs={f"{t}:{i}": v for (t, i), v in controls.items()},
        reader_ids=reader_names,
        writer_reader_score_delta=torch.stack(projections, dim=1),
        reader_log_odds_delta=beta_change,
        normalized_payload_l2=payload_change,
        **mediation,
    )


def verdicts(report, forecast, word, indexes, names, nominated_lanes=None):
    """Score named, distinguishable intervention responses within one independently edited packet."""
    result = []
    mass = torch.stack((report["mass"], report["baseline_mass"]), 1).numpy()
    target = report["target"]
    measured = tv(target)
    pairs = nominated_lanes if nominated_lanes is not None else [(a, a + 1) for a in range(0, len(indexes), 2)]
    for a, b in pairs:
        pair = [a, b]
        _, source, _ = CANDIDATES[indexes[a]]
        cut = CANDIDATES[indexes[a]][0]
        best, resolved, delayed = delayed_candidate(target, mass, cut, pair)
        guessed = pair[int(forecast["native_local_tv"][pair].argmax())]
        local = [gate(target[i, cut].numpy(), mass[i], (0, 1), cut, 0.5) for i in pair]
        tolerances = 0.5 * measured[best, [cut, STEPS - 1]]
        movement = any(float(x["write_change_l2"][best]) > 2 * float(x["error_l2"][best])
                       for x in report["attention_writes"].values())
        messages_match = any(float(x["change_l2"][best]) > 2 * float(x["error_l2"][best])
                             for x in report["message_fidelity"].values())
        transported = all(field in report and bool((report[field][best, [cut, STEPS - 1]] <= tolerances).all()) for field in (
            "signed_error_tv", "installation_error_tv", "restoration_residual_tv",
        ))
        name_ok = names[indexes[best]] == word[source]
        result.append(dict(
            cut=cut, source=source, literal_symbol=names[indexes[best]], literal_symbol_correct=name_ok,
            qualifying_local=any(local), distinguishable=resolved, qualifying_delayed=delayed,
            selected_recipe=CANDIDATES[indexes[guessed]][2], dominant_recipe=CANDIDATES[indexes[best]][2],
            attention_write_changed=movement, signed_transport_verified=transported,
            receiving_message_verified=messages_match,
            verified_joint=resolved and delayed and movement and messages_match and transported and name_ok
            and guessed == best,
        ))
    return result


def qualified_sources(reference):
    target = np.asarray(reference["target"])
    mass = np.stack((reference["mass"], reference["baseline_mass"]), axis=1)
    return {
        (cut, source) for i, (cut, source) in enumerate(EVENTS)
        if any(gate(target[n, cut], mass[n], (0, 1), cut, 0.5) for n in (2 * i, 2 * i + 1))
    }


def freeze_nominations(circuit, words, models, labels, heads, policy, k, path):
    taps = batch_capture(circuit, words)
    with path.open("x", buffering=1) as journal:
        for i, word in enumerate(words):
            prefix = prefill(circuit, word)
            control = {}
            features, names, beliefs, _ = observed_features(
                circuit, word, heads, taps, i, torch.arange(len(circuit.layers) // 2, len(circuit.layers)),
                labels, prefix, control=control,
            )
            learned = {
                key: [float(power[n, cut].abs().sum()) for n, (cut, _, _) in enumerate(CANDIDATES)]
                for key, head in models.items()
                for power in (prediction(features[key], head),)
            }
            right = len(circuit.layers)
            left = right // 2
            scores = dict(
                **learned,
                attention=[float(taps["attention"][i, cut, left:right, j].sum()) for cut, j, _ in CANDIDATES],
                recency=[j - cut for cut, j, _ in CANDIDATES],
                local_write=features["projection"][:, 16:22].norm(dim=-1).tolist(),
                task_filter=[float(50 * np.abs(clean_belief(word[: BASE + cut + 1]) -
                                               clean_belief(word[: BASE + cut + 1], omitted=j)).sum())
                             for cut, j, _ in CANDIDATES],
                control_direction=[float(control[cut][n % 2, j]) for n, (cut, j, _) in enumerate(CANDIDATES)],
                gate_leverage=[float(control[cut, "gates"][n % 2, j]) for n, (cut, j, _) in enumerate(CANDIDATES)],
                router_margin=[float(control[cut, "router"][n % 2, j]) for n, (cut, j, _) in enumerate(CANDIDATES)],
            )
            rankings = [nominate(scores[name], len(EVENTS)) for name in ("projection", "control_direction")]
            scores["control_blend"] = np.bincount(
                [pair[0] // 2 for order in rankings for pair in order],
                weights=list(range(len(EVENTS), 0, -1)) * len(rankings),
            ).repeat(2).tolist()
            signals = ("projection", "control_direction", "gate_leverage", "router_margin")
            fused = np.zeros(len(EVENTS))
            for signal in signals:
                for rank, pair in enumerate(nominate(scores[signal], len(EVENTS)), 1):
                    fused[pair[0] // 2] += 1.0 / (10 + rank)
            scores["downstream_fusion"] = fused.repeat(2).tolist()
            tokens = torch.tensor([[circuit.ids["ABC".index(c)] for c in word]], device=circuit.model.device)
            coda_changes = []
            for cut in range(STEPS):
                prompt = torch.cat((circuit.header, tokens[:, :BASE + cut + 1]), dim=1)
                readouts = trace(circuit.model, prompt, 3, coda_depths=(1,))
                early = readouts["coda_logits"][1][circuit.ids].softmax(-1)
                final = readouts["logits"][circuit.ids].softmax(-1)
                coda_changes.append(float(tv(final - early)))
            scores["coda"] = [coda_changes[cut] for cut, _, _ in CANDIDATES]
            pairs = nominate(scores[policy], k)
            write(journal, dict(history=word, policy=policy, scores=scores, nominated=pairs,
                                names=names, source_beliefs=beliefs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, help="JSON with a histories list or an existing clean nominations JSONL")
    p.add_argument("out", type=Path, help="Fresh output directory")
    p.add_argument("--archived-nominations", action="store_true", help="Retrospective qualification only")
    p.add_argument("--model", type=Path, default=Path("results/inkling_cache_state/event_model.pt"))
    p.add_argument("--policy", choices=("projection", "learned", "simplex", "attention", "recency", "local_write",
                                        "task_filter", "control_direction", "control_blend", "gate_leverage",
                                        "router_margin", "downstream_fusion"), default="projection")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--audit-all", action="store_true", help="Audit all candidates for a recall denominator")
    p.add_argument("--pack-cuts", action="store_true", help="Use a distinct lane per intervention across cuts")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--canonical-layout", dest="canonical_layout", action="store_true",
                        help="Keep all physical reference lanes at each cut, the default")
    layout.add_argument("--compact-layout", dest="canonical_layout", action="store_false",
                        help="Reproduce the compact packing diagnostic")
    p.set_defaults(canonical_layout=True)
    args = p.parse_args()
    if not 1 <= args.top_k <= len(EVENTS):
        p.error("--top-k must be in the source candidate range")
    if args.pack_cuts and 2 * args.top_k > PER_PACKET:
        p.error("--pack-cuts requires two free lanes per nomination")
    if args.canonical_layout and args.pack_cuts:
        p.error("--canonical-layout and --pack-cuts use different packet layouts")
    if not torch.cuda.is_available():
        raise SystemExit("The packed checkpoint path requires CUDA. Use the tiny CPU fixture to qualify the hooks.")
    circuit, revision = load_circuit(cpu_expert_layers=CPU_EXPERT_LAYERS)
    _, config, assets = prior()
    heads = assets["post"]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "protocol.json"
    with manifest.open("x") as file:
        json.dump(dict(
            checkpoint=revision, policy=args.policy, top_k=args.top_k, width=WIDTH, passes=3,
            pack_cuts=args.pack_cuts,
            canonical_layout=args.canonical_layout,
            exhaustive_reference=args.audit_all,
            archived_nominations=args.archived_nominations,
            input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
            ranker_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest() if not args.archived_nominations else None,
            no_op_tv=NO_OP_TV,
        ), file, indent=2)
    with budget(circuit.model, 3):
        if args.archived_nominations:
            nominations = args.inputs
        else:
            nominations = args.out / "nominations.jsonl"
            words = json.loads(args.inputs.read_text())["histories"]
            if not words or len(set(words)) != len(words) or any(len(w) != BASE + STEPS or set(w) - set("ABC") for w in words):
                raise ValueError("Expected unique seven-symbol Mess3 histories")
            lookup = torch.arange(len(circuit.layers) // 2, len(circuit.layers))
            labels = local_source_fit({"writes": assets["oracle"]}, config["pools"]["fit"], lookup)
            freeze_nominations(circuit, words, torch.load(args.model, weights_only=True), labels, heads,
                               args.policy, args.top_k, nominations)
        rows = read_journal(nominations)
        declared = {}
        canonical_refs = {}
        nomination_count = verified_count = 0
        with (args.out / "predictions.jsonl").open("x", buffering=1) as pre, (
            args.out / "verification.jsonl"
        ).open("x", buffering=1) as results:
            for row in rows:
                word = row["history"]
                prefix = prefill(circuit, word)
                declared[word] = set()
                tape = clean_inputs(circuit, word, WIDTH, initial=prefix) if args.canonical_layout else None
                reference_groups = []
                for cut, selected in schedules(row, args.policy, args.top_k, args.pack_cuts):
                    if not selected and (not args.canonical_layout or not args.audit_all):
                        continue
                    layout = selected
                    pairs = None
                    if args.canonical_layout:
                        layout = [n for n, candidate in enumerate(CANDIDATES) if candidate[0] == cut]
                        pairs = [(layout.index(a), layout.index(b)) for a, b in zip(selected[::2], selected[1::2], strict=True)]
                    candidates = [CANDIDATES[n] for n in layout]
                    if not selected:
                        reference = run(circuit, word, heads, prefix, candidates)
                        if reference["identity"] > NO_OP_TV:
                            raise RuntimeError(f"Unflagged reference no-op drift {reference['identity']:.4f} TV for {word}")
                        reference_groups.append(reference)
                        continue
                    descriptors = dict(history=word, cut=cut, candidates=candidates)
                    committed = {}

                    def commit(record):
                        committed.update(record)
                        write(pre, jsonable(dict(**descriptors, **record)))

                    report = verify(circuit, word, heads, prefix, candidates, commit, inputs=tape, nominated_lanes=pairs)
                    if args.canonical_layout and args.audit_all:
                        reference_groups.append(dict(**report, identity=report["no_op_tv"]))
                    claims = verdicts(report, committed, word, layout, row["names"], nominated_lanes=pairs)
                    declared[word].update((claim["cut"], claim["source"]) for claim in claims)
                    nomination_count += len(claims)
                    verified_count += sum(claim["verified_joint"] for claim in claims)
                    write(results, jsonable(dict(**descriptors, **report, verdicts=claims)))
                if reference_groups:
                    canonical_refs[word] = dict(
                        **{key: torch.cat([group[key] for group in reference_groups])
                           for key in ("target", "mass", "baseline_mass")},
                        identity=max(group["identity"] for group in reference_groups),
                    )
                print("Same-event verification", word, flush=True)
        summary = dict(histories=len(rows), nominations=nomination_count, verified_joints=verified_count)
        if args.audit_all:
            total = hits = 0
            with (args.out / "reference_all.jsonl").open("x", buffering=1) as full:
                for row in rows:
                    word = row["history"]
                    reference = canonical_refs.get(word)
                    if reference is None:
                        reference = audit(circuit, word, heads, prefill(circuit, word))
                    eligible = qualified_sources(reference)
                    total += len(eligible)
                    hits += len(eligible & declared[word])
                    write(full, jsonable(dict(history=word, **reference)))
            summary.update(all_eligible_local_sources=total, nominated_eligible_local_sources=hits)
        with (args.out / "summary.json").open("x") as result:
            json.dump(summary, result, indent=2)


if __name__ == "__main__":
    main()
