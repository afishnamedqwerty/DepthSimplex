"""Trace the same reader edits across batch layouts and arithmetic dtypes."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_causal_ledger import trajectories
from inkling_clean_events import BASE, CANDIDATES, PER_PACKET, attention_hooks
from inkling_combined_score import labels
from inkling_native_ledger import EVENTS, write
from inkling_open_loop import load_circuit, prior
from inkling_two_pass import read_forward
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_packed import PackedProjection


def journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def select_cases(archive, positive_roots, limit):
    references = {r["history"]: r for r in journal(archive / "reference_all.jsonl")}
    compact, deltas, mandatory = {}, {}, set()
    for row in journal(archive / "verification.jsonl"):
        word = row["history"]
        compact[word, row["cut"]] = [tuple(c) for c in row["candidates"]]
        target = {tuple(c): np.asarray(y) for c, y in zip(row["candidates"], row["target"], strict=True)}
        ref = references[word]
        for event, y in target.items():
            deltas[word, event] = float(50 * np.abs(y - ref["target"][CANDIDATES.index(event)]).sum(-1).max())
        local, _ = labels(ref, 0.5)
        for verdict in row["verdicts"]:
            cut, source = row["cut"], verdict["source"]
            if bool(local[EVENTS.index((cut, source))]) != verdict["qualifying_local"]:
                event = max((c for c in target if c[:2] == (cut, source)), key=lambda c: deltas[word, c])
                mandatory.add((word, event))
    for root in positive_roots:
        for row in journal(root / "verification.jsonl"):
            word = row["history"]
            for claim in row["verdicts"]:
                if claim["verified_joint"]:
                    mandatory.add((word, (claim["cut"], claim["source"], claim["selected_recipe"])))
    if len(mandatory) > limit:
        raise ValueError("Lane limit cannot cover the eligibility flips and verified events")
    ordered = sorted(deltas, key=lambda key: (-deltas[key], key))
    cases = sorted(mandatory) + [x for x in ordered if x not in mandatory][:limit - len(mandatory)]
    return [dict(history=w, candidate=c, archived_delta=deltas.get((w, c)),
                 mandatory=(w, c) in mandatory, compact=compact.get((w, c[0]))) for w, c in cases]


def float32_arithmetic(model):
    """Use FP32 arithmetic while preserving packed storage and BF16-rounded expert weights."""
    def cast(module):
        if isinstance(module, PackedProjection):
            return
        for name, parameter in module.named_parameters(recurse=False):
            parameter.data = parameter.data.float()
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(module, name, buffer.float())
        for child in module.children():
            cast(child)

    cast(model)
    torch.set_float32_matmul_precision("highest")
    for module in model.modules():
        if isinstance(module, PackedProjection):
            module._layout_audit_fp32 = True


@torch.no_grad()
def run_packet(circuit, word, heads, width, assignments, tracked, factual_words=None):
    device = circuit.model.device
    words = factual_words if factual_words is not None else [word] * width
    prefix = torch.tensor([[circuit.ids["ABC".index(x)] for x in h[:BASE]] for h in words], device=device)
    prefix = torch.cat((circuit.header.expand(width, -1), prefix), dim=-1).contiguous()
    _, _, cache = read_forward(circuit.model, prefix, use_cache=True)
    router, writes = {}, {}
    index = torch.tensor(tracked, device=device)

    def decorate(stack, cut):
        attention_hooks(circuit, stack, cut, writes=writes, lane_candidates=assignments, noop_lane=None)
        calls = defaultdict(int)

        def router_hook(layer):
            def inspect(module, args, out):
                calls[layer] += 1
                logits, weights, experts = (x.index_select(0, index) for x in out)
                scores = module.score_fn(logits) + module.e_score_correction_bias
                top = scores.topk(module.top_k + 1, dim=-1).values
                ordered, order = experts.sort(-1)
                router[cut, layer, calls[layer]] = (
                    ordered, weights.gather(-1, order), top[:, -2] - top[:, -1],
                    logits, args[0].index_select(0, index).float(),
                )
            return inspect

        for layer, module in enumerate(circuit.core.layers):
            stack.callback(module.mlp.gate.register_forward_hook(router_hook(layer)).remove)

    result = circuit.traverse(words, decorate=decorate, prefix_cache=cache, capture_logits=True)
    p = result["logits"].softmax(-1)
    z = trajectories(result, heads)
    keys = list(router)
    batches = [torch.stack(component).cpu() for component in zip(*router.values(), strict=True)]
    return dict(
        q={lane: z[lane] for lane in tracked}, p={lane: p[lane] for lane in tracked},
        router={lane: {key: tuple(a[i, k] for a in batches) for i, key in enumerate(keys)}
                for k, lane in enumerate(tracked)},
        writes={lane: {key: a[lane].float().cpu() for key, a in writes.items()} for lane in tracked},
    )


def compare_router(reference, other):
    diffs = []
    first_input = None
    max_logit_change = 0.0
    for key, (base, weights, margin, logits, inputs) in reference.items():
        ids, changed_weights, next_margin, next_logits, next_inputs = other[key]
        input_change = float((inputs - next_inputs).abs().max())
        if input_change and first_input is None:
            first_input = dict(site=key, max_abs=input_change, input_rms=float((inputs - next_inputs).square().mean().sqrt()))
        logit_change = float((logits - next_logits).abs().max())
        max_logit_change = max(max_logit_change, logit_change)
        if not torch.equal(base, ids):
            diffs.append(dict(site=key, before=base, after=ids, margin=[float(margin), float(next_margin)],
                              max_logit_change=logit_change, max_input_change=input_change,
                              max_weight_delta=float((weights - changed_weights).abs().max())))
    return dict(router_calls=len(reference), changed_sets=len(diffs), first_input=first_input,
                max_logit_change=max_logit_change, flips=diffs)


def describe(base, target, base_lane, lane, canonical, canonical_lane):
    z = target["q"][lane] - base["q"][base_lane]
    z0 = canonical["q"][canonical_lane] - canonical["q"][0]
    full = target["p"][lane] - base["p"][base_lane]
    full0 = canonical["p"][canonical_lane] - canonical["p"][0]
    changes = [(key, float((value - target["writes"][lane][key]).abs().max()))
               for key, value in canonical["writes"][canonical_lane].items()
               if key in target["writes"][lane]]
    return dict(
        signed=z, effect_error_tv=50 * (z - z0).abs().sum(-1),
        full_vocab_effect_error_tv=50 * (full - full0).abs().sum(-1),
        factual_full_vocab_error_tv=50 * (base["p"][base_lane] - canonical["p"][0]).abs().sum(-1),
        first_patched_write_change=next((dict(site=key, max_abs=err) for key, err in changes if err), None),
        edited_router=compare_router(canonical["router"][canonical_lane], target["router"][lane]),
        clean_router=compare_router(canonical["router"][0], base["router"][base_lane]),
    )


def evaluate(circuit, heads, cases, path):
    buckets = defaultdict(list)
    for row in cases:
        buckets[row["history"], row["candidate"][0]].append(row)
    width = PER_PACKET + 2
    single = {}
    with path.open("x", buffering=1) as out:
        for (word, cut), rows in buckets.items():
            canonical = [c for c in CANDIDATES if c[0] == cut]
            lanes = {c: i for i, c in enumerate(canonical, 1)}
            candidates = [tuple(r["candidate"]) for r in rows]
            others = rows[0]["compact"]
            compact = [tuple(c) for c in others] if others is not None else []
            canon = run_packet(circuit, word, heads, width, [(i, c) for c, i in lanes.items()],
                               [0, *(lanes[c] for c in candidates)])
            permuted = {candidate: width - 1 - lane for candidate, lane in lanes.items()}
            perm = run_packet(circuit, word, heads, width, [(i, c) for c, i in permuted.items()],
                              [0, *(permuted[c] for c in candidates)])
            compact_lanes = {c: i for i, c in enumerate(compact, 1)}
            present = [compact_lanes[c] for c in candidates if c in compact_lanes]
            packed = run_packet(circuit, word, heads, width, [(i, c) for c, i in compact_lanes.items()],
                                [0, *present]) if present else None
            if word not in single:
                single[word] = run_packet(circuit, word, heads, 1, [], [0])
            for row, event in zip(rows, candidates, strict=True):
                lane = lanes[event]
                fixed = [(i, c) for c, i in lanes.items() if i != lane]
                fixed = [(i, c) for (i, _), (_, c) in zip(fixed, reversed(fixed), strict=True)]
                fixed.append((lane, event))
                peers = run_packet(circuit, word, heads, width, fixed, [0, lane])
                alone = run_packet(circuit, word, heads, 1, [(0, event)], [0])
                outcomes = {
                    "canonical": describe(canon, canon, 0, lane, canon, lane),
                    "permuted_positions": describe(perm, perm, 0, permuted[event], canon, lane),
                    "target_fixed_companions_permuted": describe(peers, peers, 0, lane, canon, lane),
                    "single": describe(single[word], alone, 0, 0, canon, lane),
                }
                if packed is not None and event in compact_lanes:
                    outcomes["compact"] = describe(packed, packed, 0, compact_lanes[event], canon, lane)
                write(out, jsonable(dict(**row, outcomes=outcomes)))
            print("Layout gate", word, "observation", BASE + cut + 1, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--precision", choices=("bf16", "fp32"), required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    opts = p.parse_args()
    if opts.prepare:
        opts.out.mkdir(parents=True, exist_ok=True)
        roots = [Path("results/inkling_same_event_" + name) for name in ("canonical", "fresh", "control_followup")]
        cases = select_cases(Path("results/inkling_same_event_archived"), roots, opts.limit)
        with (opts.out / "cases.json").open("x") as out:
            json.dump(cases, out, indent=2)
        return
    circuit, revision = load_circuit(cpu_expert_layers=CPU_EXPERT_LAYERS)
    _, _, assets = prior()
    if opts.precision == "fp32":
        float32_arithmetic(circuit.model)
    with (opts.out / f"{opts.precision}_configuration.json").open("x") as out:
        json.dump(dict(checkpoint=revision, precision=opts.precision, seedless=True, depth=3,
                       fp32_uses_bf16_rounded_expert_weights=True, gpu=torch.cuda.get_device_name()), out, indent=2)
    with budget(circuit.model, 3):
        evaluate(circuit, assets["post"], json.loads((opts.out / "cases.json").read_text()),
                 opts.out / f"{opts.precision}.jsonl")


if __name__ == "__main__":
    main()
