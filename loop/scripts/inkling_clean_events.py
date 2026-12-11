"""Prospectively nominate sources and attention interventions on untouched histories."""

import argparse
import json
from pathlib import Path

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_causal_ledger import trajectories
from inkling_cue_mattr import fork_cache
from inkling_native_ledger import (
    BASE,
    EVENTS,
    STEPS,
    batch_capture,
    local_source_fit,
    record_ledger,
    ridge,
    write,
)
from inkling_open_loop import load_circuit, prior
from inkling_two_pass import read_forward
from inkling_used_evidence import weighted_reads
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import gate_tangent, message_tangent, router_margin_leverage, routing_inputs

OPS = ("value", "exclude")
CANDIDATES = [(t, j, op) for t, j in EVENTS for op in OPS]
PER_PACKET = 12


@torch.no_grad()
def prefill(circuit, word):
    device = circuit.model.device
    tokens = torch.tensor([[circuit.ids["ABC".index(c)] for c in word[:BASE]]], device=device)
    prefix = torch.cat((circuit.header, tokens), dim=1).expand(PER_PACKET + 2, -1).contiguous()
    return read_forward(circuit.model, prefix, use_cache=True)[-1]


def attention_hooks(circuit, stack, t, candidates=None, observed=None, writes=None, residual_deltas=None,
                    *, lane_candidates=None, noop_lane=-1):
    passive = observed is not None
    layers = circuit.layers[len(circuit.layers) // 2 :]
    hooks, counts = {}, set()
    assignments = lane_candidates if lane_candidates is not None else enumerate(candidates or (), 1)
    relevant = [(i, j, op) for i, (start, j, op) in assignments if start == t]
    if not (passive or relevant):
        return
    for i in layers:
        attention = circuit.core.layers[i].self_attn

        def gate_at(index):
            def hook(module, args, out):
                hooks[index] = out[:, -1].float().sigmoid()

            return hook

        def attention_at(index):
            def hook(module, args, kwargs, out):
                if index in counts:
                    return None
                counts.add(index)
                cache = kwargs["cache"].layers[index]
                values, weights = cache.values, out[1]
                if weights.shape[-1] != values.shape[-2]:
                    raise ValueError("Unexpected attention cache layout")
                gate = hooks[index]
                n = BASE + t + 1
                first = values.shape[-2] - n
                if passive:
                    pos = torch.arange(first, values.shape[-2] - 1, device=values.device)
                    old = weights[:, :, -1, pos]
                    part = weighted_reads(old, values[:, :, pos])
                    aggregate = (weights @ repeat_kv(values, module.num_key_value_groups))[
                        :, :, -1
                    ].flatten(1)
                    counts_per_head = part.shape[-1] // old.shape[1]
                    probability = old.transpose(-1, -2).repeat_interleave(counts_per_head, dim=-1)
                    reroute = (probability * aggregate[:, None].float() - part) / (
                        1 - probability
                    ).clamp_min(1.0e-5)
                    projection = circuit.proj[index]
                    value_delta, exclusion_delta = -part * gate[:, None], reroute * gate[:, None]
                    observed[t, index] = torch.stack((value_delta @ projection, exclusion_delta @ projection)).cpu()[:, 0]
                    if residual_deltas is not None:
                        weight = module.o_proj.linear.weight.detach().float()
                        residual_deltas[t, index] = torch.stack((value_delta[0], exclusion_delta[0])) @ weight.T
                    return None
                lanes = [i for i, _, _ in relevant]
                columns = [first + j for _, j, _ in relevant]
                changed = weights.clone()
                selected = changed[lanes]
                z = torch.arange(len(lanes), device=values.device)
                kept = 1 - selected[z, :, :, columns].float()
                selected[z, :, :, columns] = 0
                factor = torch.tensor([op == "exclude" for _, _, op in relevant], device=values.device)
                denom = torch.where(factor[:, None, None], kept, torch.ones_like(kept)).clamp_min(1.0e-5)
                changed[lanes] = (selected.float() / denom[..., None]).to(changed)
                product = changed @ repeat_kv(values, module.num_key_value_groups)
                packed = product.transpose(1, 2).contiguous().flatten(2)
                edit = module.o_proj.linear((packed.float() * gate[:, None]).to(packed))
                patched = out[0].clone()
                patched[lanes] = edit[lanes]
                if noop_lane is not None:
                    patched[noop_lane] = edit[noop_lane]
                if writes is not None:
                    writes[t, index] = patched[:, -1]
                return patched, weights

            return hook

        stack.callback(attention.o_proj.gate_proj.register_forward_hook(gate_at(i)).remove)
        stack.callback(attention.register_forward_hook(attention_at(i), with_kwargs=True).remove)

def run(circuit, word, heads, prefix, candidates=None, control=None):
    passive = candidates is None
    observed = {} if passive else None
    layers = circuit.layers[len(circuit.layers) // 2 :]
    residual_deltas = {} if control is not None else None
    factual = {}
    gates = {}

    def decorate(stack, t):
        attention_hooks(circuit, stack, t, candidates, observed, residual_deltas=residual_deltas)
        if control is not None:
            def record(module, args, out):
                key = (t, args[2])
                if key not in factual:
                    values, scores = routing_inputs(module, tuple(x[:1] for x in args[:2]) + args[2:])
                    factual[key] = (values[0, -1], scores[0, -1], args[1][0, -1].float())
            stack.callback(circuit.core.message_input.register_forward_hook(record).remove)
            for i, index in enumerate(circuit.layers):
                layer = circuit.core.layers[index]
                for channel, name in enumerate(("q", "k", "v", "mlp")):
                    def record_gate(module, args, site=(t, i, channel)):
                        if site not in gates:
                            gates[site] = (module, args[0][0, -1].float(), args[1][0, -1].float())

                    stack.callback(getattr(layer, f"{name}_message_gate").register_forward_pre_hook(record_gate).remove)

    device = circuit.model.device
    cache = fork_cache(prefix, torch.arange(PER_PACKET + 2, device=device), device)
    result = circuit.traverse([word] * (PER_PACKET + 2), decorate=decorate, prefix_cache=cache)
    if passive:
        if control is not None:
            module = circuit.core.message_input
            for t in range(STEPS):
                summed = torch.stack([residual_deltas[t, i] for i in layers]).sum(0)
                raw = factual[t, 0][2]
                normalizer = (raw.square().mean() + module.norm.eps).rsqrt()
                normalized = raw * normalizer
                tangents = (summed - (summed * normalized).mean(-1, keepdim=True) * normalized) * normalizer
                slopes = []
                gate_scores, router_scores = [], []
                for i, reader in enumerate(module.query.float()):
                    values, scores, _ = factual[t, i]
                    beta = scores.softmax(-1)
                    logits = tangents @ reader.T * raw.numel()**-0.5
                    slopes.append(logits * beta.prod(-1) * (values[1] - values[0]).norm())
                    dm = message_tangent(raw, summed, values, scores, reader, module.norm.eps)
                    for ch in range(4):
                        gate, factual_x, factual_m = gates[t, i, ch]
                        mixed, direction, intensity = gate_tangent(gate, factual_x, factual_m, dm[..., ch, :])
                        gate_scores.append(intensity)
                        if ch == 3:
                            layer = circuit.core.layers[circuit.layers[i]]
                            router_scores.append(router_margin_leverage(layer, mixed, direction))
                control[t] = torch.cat(slopes, dim=-1).square().mean(-1).sqrt().cpu()
                control[t, "gates"] = torch.stack(gate_scores).square().mean(0).sqrt().cpu()
                control[t, "router"] = torch.stack(router_scores).amax(0).cpu()
        features = []
        for t, j, op in CANDIDATES:
            deltas = torch.stack([observed[t, i][OPS.index(op), j] for i in layers])
            extra = torch.tensor([t, j, j - BASE - t, float(op == "exclude")], dtype=torch.float32)
            features.append(torch.cat((deltas.mean(0), deltas.norm(dim=1), extra)))
        return torch.stack(features)
    outputs = trajectories(result, heads)
    end = len(candidates) + 1
    return dict(
        target=outputs[1:end] - outputs[:1],
        mass=result["mass"][1:end],
        baseline_mass=result["mass"][:1].expand(end - 1, -1),
        identity=float((outputs[0] - outputs[-1]).abs().sum(-1).max() * 50),
    )


def audit(circuit, word, heads, prefix):
    groups = [
        run(circuit, word, heads, prefix, [candidate for candidate in CANDIDATES if candidate[0] == cut])
        for cut in range(STEPS)
    ]
    identity = max(g["identity"] for g in groups)
    if identity > 0.05:
        raise RuntimeError(f"No-op attention replay for {word} changed a readout by {identity:.4f} TV points")
    return dict(
        target=torch.cat([g["target"] for g in groups]),
        mass=torch.cat([g["mass"] for g in groups]),
        baseline_mass=torch.cat([g["baseline_mass"] for g in groups]),
        identity=identity,
    )


def prediction(x, head):
    center, scale, w, b = head
    y = (((x - center) / scale) @ w + b).reshape(len(x), STEPS, 3, 3)
    y = y - y.mean(-1, keepdim=True)
    for i, (cut, _, _) in enumerate(CANDIDATES):
        y[i, :cut] = 0
    return y


def observed_features(circuit, word, heads, taps, index, mask, labels, prefix, control=None):
    read = record_ledger(taps, {"mask": mask}, index, labels)
    clean = trajectories({k: v[index : index + 1] for k, v in taps.items() if k in ("h", "native")}, heads)[0]
    source_beliefs = [row["source_reference_estimate"] for row in read for _ in OPS]
    source_names = [row["source_symbol"] for row in read for _ in OPS]
    local = run(circuit, word, heads, prefix, control=control)
    simplex = torch.tensor(source_beliefs)
    chart = torch.cat((simplex, torch.stack([clean[t].flatten() for t, _, _ in CANDIDATES])), dim=-1)
    return (
        dict(
            learned=torch.cat((local, chart), dim=-1),
            projection=local,
            simplex=torch.cat((local[:, -4:], chart), dim=-1),
        ),
        source_names,
        source_beliefs,
        clean,
    )


def evaluate(root):
    spec = json.loads((root / "frozen.json").read_text())
    _, prior_cfg, assets = prior()
    circuit, revision = load_circuit(cpu_expert_layers=spec["cpu_expert_layers"])
    if revision != spec["checkpoint"]:
        raise ValueError("Checkpoint changed")
    lookup = torch.arange(6, 12)
    labels = local_source_fit({"writes": assets["oracle"]}, prior_cfg["pools"]["fit"], lookup)
    heads = assets["post"]
    fit = [n["history"] for n in spec["plan"]["calibrate"]]
    test = [n["history"] for n in spec["plan"]["test"]]
    manifest = dict(
        fit=fit,
        test=test,
        checkpoint=revision,
        candidates=CANDIDATES,
        calibration_strength=0.12,
        renderer="full-width attention matmul and output projection with independently rendered no-op",
        width=PER_PACKET + 2,
        top_k=5,
        scope=dict(pass_number=1, layers=list(circuit.layers[len(circuit.layers) // 2 :])),
        operator_rule=dict(ratio=1.25, minimum_gap_native_tv=0.5),
        qualification_floors=spec["floors"],
        error_fraction=0.5,
    )
    with (root / "event_frozen.json").open("x") as out:
        json.dump(manifest, out, indent=2)
    with budget(circuit.model, 3):
        x, y = {}, []
        design_taps = batch_capture(circuit, fit)
        with (root / "event_design.jsonl").open("x", buffering=1) as sink:
            for i, word in enumerate(fit):
                prefix = prefill(circuit, word)
                features, _, _, _ = observed_features(
                    circuit, word, heads, design_taps, i, lookup, labels, prefix
                )
                obs = audit(circuit, word, heads, prefix)
                for key, values in features.items():
                    x.setdefault(key, []).append(values)
                y.append(obs["target"].flatten(1))
                write(sink, jsonable(dict(history=word, **obs)))
                print("Natural-read design", word, flush=True)
        models = {}
        y = torch.cat(y)
        for key, values in x.items():
            all_values = torch.cat(values)
            center, scale = all_values.mean(0), all_values.std(0).clamp_min(0.005)
            models[key] = center, scale, *ridge((all_values - center) / scale, y, 0.12)
        torch.save(models, root / "event_model.pt")
        clean = batch_capture(circuit, test)
        precommits = []
        with (root / "event_commits.jsonl").open("x", buffering=1) as sink:
            for i, word in enumerate(test):
                features, sr, beliefs, readouts = observed_features(
                    circuit, word, heads, clean, i, lookup, labels, prefill(circuit, word)
                )
                estimated = {key: prediction(features[key], model) for key, model in models.items()}
                learned_scores = {
                    key: [out[n, t].abs().sum().item() for n, (t, _, _) in enumerate(CANDIDATES)]
                    for key, out in estimated.items()
                }
                attention = [float(clean["attention"][i, t, 6:12, j].sum()) for t, j, _ in CANDIDATES]
                row = dict(
                    history=word,
                    forecasts=estimated,
                    names=sr,
                    source_beliefs=beliefs,
                    clean_readouts=readouts,
                    scores={
                        **learned_scores,
                        "local_write": features["projection"][:, 16:22].norm(dim=-1).tolist(),
                        "attention": attention,
                        "recency": [j - t for t, j, _ in CANDIDATES],
                    },
                )
                write(sink, jsonable(row))
                precommits.append(word)
        with (root / "event_test.jsonl").open("x", buffering=1) as sink:
            for word in precommits:
                obs = audit(circuit, word, heads, prefill(circuit, word))
                write(sink, jsonable(dict(history=word, **obs)))
                print("Natural-read test", word, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
