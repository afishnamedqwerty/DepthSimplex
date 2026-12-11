"""Localize matched-prefix cache effects at one attention invocation and one source row."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import Replay, patch, signed, tv, witnesses
from inkling_native_matching import save
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.inkling_control_plane import rms_tangent, router_margin_leverage

FLOOR = 10
COSINE = 0.7
TOLERANCE = 0.05
SOURCE = Path("results/inkling_nonergodic_macro_shadow")
BLOCKS = ("prelude", "core_all", "coda")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def append(sink, row):
    print(json.dumps(row), file=sink, flush=True)


def effect(delta, reference):
    strength = float(tv(delta[-1]))
    cosine = float(torch.nn.functional.cosine_similarity(delta[-1], reference, dim=0))
    return dict(signed=delta.tolist(), delayed_tv=strength, cosine=cosine,
                qualifies=strength >= FLOOR and cosine >= COSINE)


def factorial(model, tokenizer, selected, sink):
    for pair, archived in selected:
        run = Replay(model, tokenizer, pair, 10, {})
        clean = run.run()
        edited = run.cache(False)
        scopes = run.scope_layers()
        for mask in range(8):
            layers = [i for bit, scope in enumerate(BLOCKS) if mask & (1 << bit) for i in scopes[scope]]
            patch(edited, run.donor, layers, run.origin, {mask + 1: ("whole_state", 0, 8)})
        actual = run.run(cache=edited)
        control = float(tv(actual["full"][[0, 1, -1]] - clean["full"][[0, 1, -1]]).max())
        deltas = signed(actual, clean)[1:9]
        reference = torch.tensor(archived["scopes"]["all_cache"]["signed"])
        donor_error = float(tv(deltas[7] - reference).max())
        if max(control, donor_error) > TOLERANCE:
            raise RuntimeError(f"Factorial reference differs on {pair['histories']}: {control}, {donor_error}")
        terms = {}
        for mask in range(1, 8):
            submasks = [x for x in range(8) if x & mask == x]
            terms[str(mask)] = sum((-1)**(mask.bit_count() - x.bit_count()) * deltas[x] for x in submasks)
        conditional = {
            scope: {str(mask): effect(deltas[mask | (1 << i)] - deltas[mask], reference[-1])
                    for mask in range(8) if not mask & (1 << i)}
            for i, scope in enumerate(BLOCKS)
        }
        row = dict(histories=pair["histories"], families=pair["families"], no_op_tv=control,
                   full_reference_error_tv=donor_error, bit_order=BLOCKS,
                   conditions=[effect(delta, reference[-1]) for delta in deltas],
                   interactions={mask: effect(delta, reference[-1]) for mask, delta in terms.items()},
                   conditional=conditional)
        append(sink, row)
        print("Factorial", *row["histories"], [round(x["delayed_tv"], 2) for x in row["conditions"]], flush=True)


def sites(run, scope):
    indices = run.scope_layers()[scope]
    if scope == "coda":
        return [(i, i) for i in indices]
    physical = list(range(run.start, run.end))
    if len(physical) != len(indices):
        raise ValueError(f"Unmapped physical layers for {scope}")
    return list(zip(physical, indices, strict=True))


def install_read(run, jobs, restored=False, source_cache=None):
    """Edit historical K/V only for the specified invocation, then undo the cache write."""
    source = run.donor if source_cache is None else source_cache

    def instrument(stack, t, cache):
        for layer, cache_index in sorted({(x["layer"], x["cache_layer"]) for x in jobs if x["step"] == t}):
            selected = [(x["lane"], run.origin + x["pos"]) for x in jobs
                        if (x["layer"], x["cache_layer"], x["step"]) == (layer, cache_index, t)]
            saves = []
            offset = cache_index - layer

            def before(module, args, kwargs, selected=selected, offset=offset, index=cache_index, saves=saves):
                if kwargs.get("cache_offset", 0) != offset:
                    return
                lk, dk = cache.layers[index], source.layers[index]
                for lane, pos in selected:
                    saves.append((lane, pos, lk.keys[lane, :, pos].clone(), lk.values[lane, :, pos].clone()))
                    lk.keys[lane, :, pos] = dk.keys[0, :, pos]
                    lk.values[lane, :, pos] = dk.values[0, :, pos]
                if restored:
                    for lane, pos, k, v in saves:
                        lk.keys[lane, :, pos] = k
                        lk.values[lane, :, pos] = v
                    saves.clear()

            def after(module, args, kwargs, output, offset=offset, index=cache_index, saves=saves):
                if kwargs.get("cache_offset", 0) != offset:
                    return
                lk = cache.layers[index]
                for lane, pos, k, v in saves:
                    lk.keys[lane, :, pos] = k
                    lk.values[lane, :, pos] = v
                saves.clear()

            attn = run.core.layers[layer].self_attn
            stack.callback(attn.register_forward_pre_hook(before, with_kwargs=True).remove)
            stack.callback(attn.register_forward_hook(after, with_kwargs=True).remove)
    return instrument


def clean_scores(run, scope, *, donor_aware=True):
    """Native K/V write contrast and its tangent to the same-layer factual router boundary."""
    result = {}

    def instrument(stack, step, cache):
        for physical, index in sites(run, scope):
            state = {}
            layer = run.core.layers[physical]
            offset = index - physical

            def start(module, args, kwargs, state=state, offset=offset):
                state["active"] = kwargs.get("cache_offset", 0) == offset

            def query(module, args, output, state=state):
                if state.get("active"):
                    state["q"] = output[0, :, -1].float()

            def out_gate(module, args, output, state=state):
                if state.get("active"):
                    state["g"] = output[0, -1].float().sigmoid()

            def attention(module, args, kwargs, output, state=state, index=index):
                if not state.get("active"):
                    return
                factual = cache.layers[index]
                cols = slice(run.origin, run.origin + 8)
                tile = module.num_key_value_groups
                values = repeat_kv(factual.values[:1].float(), tile)[0]
                weights = output[1][0, :, -1].float()
                a = weights[:, cols]
                v0 = values[:, cols]
                if donor_aware:
                    donor = run.donor.layers[index]
                    dk = repeat_kv((donor.keys[:1, :, cols] - factual.keys[:1, :, cols]).float(), tile)[0]
                    v1 = repeat_kv(donor.values[:1, :, cols].float(), tile)[0]
                    ratio = ((state["q"][:, None] * dk).sum(-1) * module.scaling).exp()
                    denom_delta = a * (ratio - 1)
                    pooled = (weights[..., None] * values).sum(1)
                    dv = (a[..., None] * (ratio[..., None] * v1 - v0)
                          - denom_delta[..., None] * pooled[:, None]) / (1 + denom_delta[..., None])
                else:
                    dv = -a[..., None] * v0
                flat = dv.transpose(0, 1).reshape(8, -1) * state["g"]
                state["delta"] = flat @ module.o_proj.linear.weight.float().T
                state["write"] = state["delta"].norm(dim=-1)
                state["attention"] = a.mean(0)

            def mixture(module, args, output, state=state, layer=layer, physical=physical, index=index):
                delta = state.pop("delta", None)
                if delta is None:
                    return
                bank, partial = (x[0, -1].float() for x in args)
                conv = layer.post_attention_convolution
                delta_partial = delta * (1 + conv.conv1d.weight[:, 0, -1].float()) / (conv.conv_kernel_size + 1)**0.5
                normalized = module.norm(torch.cat((bank, partial[None]), dim=0))
                reader = module.query.reshape(-1).float() * partial.numel()**-0.5
                alpha = (normalized @ reader).softmax(-1)[-1]
                delta_norm = rms_tangent(partial, delta_partial, module.norm.eps)
                mixed = output[0][0, -1].float()
                tangent = alpha * (delta_norm + (delta_norm @ reader)[:, None] * (normalized[-1] - mixed))
                state["pre_gate"] = (mixed, tangent)

            def router(module, args, native, state=state, layer=layer, physical=physical, index=index):
                if "pre_gate" not in state:
                    return
                mixed, tangent = state.pop("pre_gate")
                if "gate" in state:
                    gate, message, output = state.pop("gate")
                    d = mixed.numel()
                    down = gate.down_proj.weight.float()
                    hidden = torch.cat((gate.norm(mixed), gate.norm(message))) @ down.T
                    dh = rms_tangent(mixed, tangent, gate.norm.eps) @ down[:, :d].T
                    forget_w, gain_w = gate.forget_gate_proj.weight.float(), gate.message_gate_proj.weight.float()
                    forget, gain = (hidden @ forget_w.T).tanh(), (hidden @ gain_w.T).tanh()
                    tangent = ((1 - forget) * tangent - (1 - forget.square()) * (dh @ forget_w.T) * mixed
                               + (1 - gain.square()) * (dh @ gain_w.T) * message)
                    mixed = output
                leverage = router_margin_leverage(layer, mixed, tangent)
                for pos, (d, a, leverage_value) in enumerate(zip(state["write"], state["attention"], leverage,
                                                                 strict=True)):
                    result[step, physical, index, pos] = dict(write=float(d), attention=float(a),
                                                              router=float(leverage_value), recency=pos, cut=step)

            def gate_capture(module, args, output, state=state):
                if "pre_gate" in state:
                    state["gate"] = (module, args[1][0, -1].float(), output[0, -1].float())

            attn = layer.self_attn
            stack.callback(layer.register_forward_pre_hook(start, with_kwargs=True).remove)
            stack.callback(attn.q_proj.register_forward_hook(query).remove)
            stack.callback(attn.o_proj.gate_proj.register_forward_hook(out_gate).remove)
            stack.callback(attn.register_forward_hook(attention, with_kwargs=True).remove)
            stack.callback(layer.mlp_input.register_forward_hook(mixture).remove)
            if hasattr(layer, "mlp_message_gate"):
                stack.callback(layer.mlp_message_gate.register_forward_hook(gate_capture).remove)
            stack.callback(layer.mlp.gate.register_forward_hook(router).remove)
    return result, instrument


def orders(scores):
    names = ("router", "write", "attention", "recency", "cut")
    rankings = {name: sorted(scores, key=lambda x: (-scores[x][name], x)) for name in names}
    ranks = {name: {site: k for k, site in enumerate(rankings[name], 1)} for name in names}
    rankings["fusion"] = sorted(scores, key=lambda x: (-sum(1 / (20 + ranks[name][x]) for name in
                                                            ("router", "write")), x))
    return rankings


def job(key, lane):
    step, layer, cache_layer, pos = key
    return dict(step=step, layer=layer, cache_layer=cache_layer, pos=pos, lane=lane)


def evaluate_sites(model, tokenizer, pairs, out, scope):
    with ExitStack() as stack:
        sink = stack.enter_context((out / f"{scope}_localized.jsonl").open("x"))
        commits = stack.enter_context((out / f"{scope}_commits.jsonl").open("x"))
        for pair, archive in pairs:
            run = Replay(model, tokenizer, pair, 13, {})
            layer_map = sites(run, scope)
            coda = tuple(i for i, _ in layer_map) if scope == "coda" else ()
            scores, probe = clean_scores(run, scope)
            clean = run.run(capture_layers=coda, instrument=probe)
            keys = [(t, i, ix, pos) for t in range(len(run.suffix))
                    for i, ix in layer_map for pos in range(8)]
            if scores.keys() != set(keys):
                raise RuntimeError(f"Captured {len(scores)}/{len(keys)} candidates for {scope}")
            ranked = orders(scores)
            selected = {key for ranking in ranked.values() for key in ranking[:5]}
            pool = sorted(set(keys) - selected)
            rng = np.random.default_rng(9207)
            unflagged = {pool[i] for i in rng.choice(len(pool), min(6, len(pool)), replace=False)}
            reference = torch.tensor(archive["scopes"][scope]["signed"][-1])
            append(commits, dict(histories=pair["histories"], scores=[dict(site=k, **scores[k]) for k in keys],
                                 top5={name: order[:5] for name, order in ranked.items()},
                                 unflagged=sorted(unflagged), unflagged_pool=len(pool)))
            results = []
            for packet_i in range(0, len(keys), 12):
                packet = keys[packet_i:packet_i + 12]
                jobs = [job(key, j) for j, key in enumerate(packet, 1)]
                hook = install_read(run, jobs)
                if coda:
                    prediction = run.predict_coda(clean["tape"], coda, run.cache(False), instrument=hook)
                else:
                    prediction = run.run(instrument=hook)
                installation = signed(prediction, clean)
                errors = dict(no_op=float(tv(prediction["full"][0] - clean["full"][0]).max()))
                # Check all shadow positives and prospectively selected or sampled candidates.
                verify = [k for j, k in enumerate(packet, 1) if k in (selected | unflagged)
                          or effect(installation[j], reference)["qualifies"]]
                if coda and verify:
                    actual = run.run(instrument=hook)
                    errors["shadow"] = float(tv(actual["full"] - prediction["full"]).max())
                if verify:
                    restored = run.run(instrument=install_read(run, jobs, restored=True))
                    errors["restore"] = float(tv(restored["full"] - clean["full"]).max())
                if max(errors.values()) > TOLERANCE:
                    raise RuntimeError(f"Localized intervention failed numerical control {pair['histories']}: {errors}")
                for j, key in enumerate(packet, 1):
                    results.append(dict(site=key, **effect(installation[j], reference), independent_native=bool(
                        coda and verify), checked=key in verify, errors_tv=errors))
            positives = [r for r in results if r["qualifies"]]
            for at in range(0, len(positives), 12):
                group = positives[at:at + 12]
                whole = run.cache(False)
                patch(whole, run.donor, run.scope_layers()[scope], run.origin,
                      {j: ("whole_state", 0, 8) for j in range(1, len(group) + 1)})
                restored = run.run(cache=whole, instrument=install_read(
                    run, [job(r["site"], j) for j, r in enumerate(group, 1)], source_cache=run.initial
                ))
                if float(tv(restored["full"][0] - clean["full"][0]).max()) > TOLERANCE:
                    raise RuntimeError("Whole-cache read restoration changed the factual control lane")
                for j, r in enumerate(group, 1):
                    r["conditional_drop_from_whole_cache_tv"] = float(tv(reference - signed(restored, clean)[j, -1]))
            append(sink, dict(histories=pair["histories"], families=pair["families"], scope=scope, reads=results,
                              rankings={name: ranking[:5] for name, ranking in ranked.items()},
                              maximum_tv=max(r["delayed_tv"] for r in results),
                              qualifying_reads=len(positives), unflagged=sorted(unflagged)))
            print("Localized", scope, *pair["histories"], len(results), len(positives),
                  max(r["delayed_tv"] for r in results), flush=True)


def grouped_coda(model, tokenizer, pairs, out):
    """Separate cached K/V from other state and test simultaneous reads at one layer or cut."""
    with (out / "coda_grouped.jsonl").open("x") as sink:
        for pair, archive in pairs:
            run = Replay(model, tokenizer, pair, 13, {})
            layers = run.scope_layers()["coda"]
            scores, probe = clean_scores(run, "coda", donor_aware=False)
            clean = run.run(capture_layers=layers, instrument=probe, controls=True)
            reference = torch.tensor(archive["scopes"]["coda"]["signed"])
            edited = run.cache(False)
            patch(edited, run.donor, layers, run.origin, {1: ("whole_state", 0, 8)})
            component_patch(edited, run.donor, layers, 2, "kv")
            component_patch(edited, run.donor, layers, 3, "other")
            component_patch(edited, run.donor, layers, 4, "kv", slice(run.origin, run.origin + 8))
            jobs = []
            names = ["whole_state", "kv_only_all_rows", "conv_recurrent_only", "kv_only_observations"]
            for lane, layer in enumerate(layers, 5):
                names.append(f"layer_{layer + 1}_all_observations_both_cuts")
                jobs.extend(job((step, layer, layer, pos), lane) for step in range(2) for pos in range(8))
            for step in range(2):
                names.append(f"cut_{step + 1}_all_observations_all_layers")
                jobs.extend(job((step, layer, layer, pos), 11 + step) for layer in layers for pos in range(8))
            hook = install_read(run, jobs)
            native = run.run(cache=edited, instrument=hook, controls=True)
            result = signed(native, clean)
            control = float(tv(native["full"][0] - clean["full"][0]).max())
            reference_error = float(tv(result[1] - reference).max())
            if max(control, reference_error) > TOLERANCE:
                raise RuntimeError(f"Grouped coda controls failed on {pair['histories']}")
            routers = {}
            for i, name in enumerate(names, 1):
                sites_seen = witnesses(clean, native, i)["router_sites"]
                routers[name] = dict(changed_sites=sum(r["expert_changes"] > 0 for r in sites_seen),
                                     total_expert_replacements=sum(r["expert_changes"] for r in sites_seen))
            append(sink, dict(histories=pair["histories"], families=pair["families"], no_op_tv=control,
                              archival_error_tv=reference_error,
                              conditions={name: effect(result[i], reference[-1]) for i, name in enumerate(names, 1)},
                              router_changes=routers,
                              factual_only_rankings={name: order[:5] for name, order in orders(scores).items()}))
            print("Grouped coda", *pair["histories"], result[1:5, -1].tolist(), flush=True)


def component_patch(cache, source, layers, lane, kind, cols=slice(None)):
    for index in layers:
        factual, donor = cache.layers[index], source.layers[index]
        if kind == "kv":
            factual.keys[lane, :, cols] = donor.keys[0, :, cols]
            factual.values[lane, :, cols] = donor.values[0, :, cols]
        else:
            for attribute in ("conv_states", "recurrent_states"):
                for key, tensor in getattr(factual, attribute).items():
                    if tensor is not None:
                        tensor[lane] = getattr(donor, attribute)[key][0]


def prelude_components(model, tokenizer, pairs, out):
    """Cross prelude K/V and its other states, both alone and conditional on donor core plus coda."""
    with (out / "prelude_components.jsonl").open("x") as sink:
        for pair, archived in pairs:
            run = Replay(model, tokenizer, pair, 10, {})
            scopes = run.scope_layers()
            prelude = scopes["prelude"]
            core_coda = scopes["core_all"] + scopes["coda"]
            clean = run.run()
            cache = run.cache(False)
            names = []
            for background in ("factual", "core_coda"):
                for component in ("none", "kv", "other", "both"):
                    names.append(f"{background}_{component}")
                    lane = len(names)
                    if background == "core_coda":
                        patch(cache, run.donor, core_coda, run.origin, {lane: ("whole_state", 0, 8)})
                    if component in ("kv", "both"):
                        component_patch(cache, run.donor, prelude, lane, "kv")
                    if component in ("other", "both"):
                        component_patch(cache, run.donor, prelude, lane, "other")
            branch = run.run(cache=cache)
            reference = torch.tensor(archived["scopes"]["all_cache"]["signed"])
            delta = signed(branch, clean)
            closure = max(float(tv(delta[8] - reference).max()),
                          float(tv(branch["full"][[0, 1, -1]] - clean["full"][[0, 1, -1]]).max()))
            if closure > TOLERANCE:
                raise RuntimeError(f"Prelude components fail reference on {pair['histories']}")
            append(sink, dict(histories=pair["histories"], reference_error_tv=closure,
                              conditions={name: effect(delta[i], reference[-1]) for i, name in enumerate(names, 1)}))


def final_layer_groups(model, tokenizer, pairs, out, *, bf16):
    """Test the intersection of the last coda layer and final suffix cut at standalone precision."""
    label = "bf16" if bf16 else "fp32"
    size, lane = (1, 0) if bf16 else (3, 1)
    earlier = {tuple(r["histories"]): r for r in read_lines(out / "coda_final_layer_fp32.jsonl")} if bf16 else {}
    with (out / f"coda_final_layer_{label}.jsonl").open("x") as sink:
        for pair, archived in pairs:
            original = tuple(pair["histories"])
            if bf16 and not earlier[original]["qualifies"]:
                continue
            run = Replay(model, tokenizer, pair, size, {})
            coda = run.scope_layers()["coda"]
            final_layer = coda[-1]
            jobs = [job((len(run.suffix) - 1, final_layer, final_layer, pos), lane) for pos in range(8)]
            clean = run.run(capture_layers=coda)
            hook = install_read(run, jobs)
            forecast = run.predict_coda(clean["tape"], coda, run.cache(False), instrument=hook)
            observed = run.run(instrument=hook)
            restored = run.run(instrument=install_read(run, jobs, restored=True))
            shadow_error = float(tv(observed["full"] - forecast["full"]).max())
            restore_error = float(tv(clean["full"] - restored["full"]).max())
            reference = earlier[original]["signed"] if bf16 else archived["scopes"]["coda"]["signed"]
            response = effect(signed(observed, clean)[lane], torch.tensor(reference[-1]))
            if bf16:
                response["survives"] = response["qualifies"] and max(shadow_error, restore_error) <= TOLERANCE
            elif max(shadow_error, restore_error) > TOLERANCE:
                raise RuntimeError(f"Final-layer grouped control failed on {original}")
            append(sink, dict(histories=original, families=pair["families"], layer=final_layer + 1,
                              positions=list(range(8)), shadow_error_tv=shadow_error,
                              restore_error_tv=restore_error, **response))


def survival(model, tokenizer, cases, out):
    with (out / "localized_bf16.jsonl").open("x") as sink:
        for observed in cases:
            pair = observed["pair"]
            run = Replay(model, tokenizer, pair, 1, {})
            scope = observed["scope"]
            coda = run.scope_layers()["coda"] if scope == "coda" else ()
            clean = run.run(capture_layers=coda)
            for target in observed["reads"]:
                if not target["qualifies"]:
                    continue
                jobs = [job(target["site"], 0)]
                hook = install_read(run, jobs)
                actual = run.run(instrument=hook)
                reference = torch.tensor(target["signed"][-1])
                readout = effect(signed(actual, clean)[0], reference)
                restored = run.run(instrument=install_read(run, jobs, restored=True))
                restore_error = float(tv(restored["full"] - clean["full"]).max())
                if coda:
                    shadow = run.predict_coda(clean["tape"], coda, run.cache(False), instrument=hook)
                    shadow_error = float(tv(shadow["full"] - actual["full"]).max())
                else:
                    shadow_error = None
                append(sink, dict(histories=pair["histories"], scope=scope, site=target["site"], **readout,
                                  restore_error_tv=restore_error, shadow_error_tv=shadow_error,
                                  survives=readout["qualifies"] and restore_error <= TOLERANCE and
                                  (shadow_error is None or shadow_error <= TOLERANCE)))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("factorial", "coda", "pass3", "bf16", "grouped-coda", "prelude-components",
                                          "final-layer-fp32", "final-layer-bf16"), required=True)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = {tuple(p["histories"]): p for p in json.loads((SOURCE / "cohort.json").read_text())["cases"]}
    screen = read_lines(SOURCE / "cache_scopes.jsonl")

    def admitted(row, scope):
        arm = row["scopes"][scope]
        return arm["delayed_tv"] >= FLOOR and arm["cosine"] >= COSINE

    if a.arm == "bf16":
        candidates = [dict(row, pair=pairs[tuple(row["histories"])])
                      for name in ("coda", "pass3")
                      for row in read_lines(a.out / f"{name}_localized.jsonl") if row["qualifying_reads"]]
        if not candidates:
            (a.out / "localized_bf16.jsonl").touch(exist_ok=False)
            save(a.out / "bf16_disposition.json", dict(tested=0, eligible=0))
            return
    else:
        scope = "coda" if a.arm == "grouped-coda" or a.arm.startswith("final-layer") else a.arm
        selected = [(pairs[tuple(row["histories"])], row) for row in screen
                    if (not admitted(row, "coda") if a.arm in ("factorial", "prelude-components")
                        else admitted(row, scope))]
        selected = selected[:a.limit]
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    with budget(model, 3):
        if a.arm == "bf16":
            survival(model, tokenizer, candidates, a.out)
        elif a.arm == "final-layer-bf16":
            final_layer_groups(model, tokenizer, selected, a.out, bf16=True)
        else:
            float32_arithmetic(model)
            if a.arm == "factorial":
                with (a.out / "factorial.jsonl").open("x") as sink:
                    factorial(model, tokenizer, selected, sink)
            elif a.arm == "grouped-coda":
                grouped_coda(model, tokenizer, selected, a.out)
            elif a.arm == "prelude-components":
                prelude_components(model, tokenizer, selected, a.out)
            elif a.arm == "final-layer-fp32":
                final_layer_groups(model, tokenizer, selected, a.out, bf16=False)
            else:
                evaluate_sites(model, tokenizer, selected, a.out, a.arm)


if __name__ == "__main__":
    main()
