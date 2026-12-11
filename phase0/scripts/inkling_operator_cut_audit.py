"""Compare final-read scope with persistent K/V interventions before the operator query."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from inkling_coda_localization import append, effect
from inkling_cue_mattr import fork_cache
from inkling_group_discovery import operator_cohort, OperatorReplay
from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import prefill, tv
from inkling_native_matching import save
from inkling_symmetric_operator import SYMBOLS, messages
from inkling_two_pass import candidate_ids, read_forward
from phase0.analysis.inkling import budget, load_checkpoint

WIDTH = 5


def prompt_data(tokenizer, pair):
    prompts = [tokenizer.apply_chat_template(messages(pair["operator"], mode, 2, 4, balanced=True, separated=True),
                                              tokenize=False, reasoning_effort="none", continue_final_message=True)
               for mode in (0, 1)]
    (a, ids), (b, comparison) = [candidate_ids(tokenizer, p, SYMBOLS) for p in prompts]
    cues = OperatorReplay.span(tokenizer, prompts[0])
    if cues != OperatorReplay.span(tokenizer, prompts[1]) or ids != comparison or len(a) != len(b):
        raise ValueError("Mismatched operator prompts")
    cuts = {}
    for name, text in (("before_q1", "The check register contains"),
                       ("before_q2", "Now apply the active tag's mapping to the operand register.")):
        positions = []
        for p in prompts:
            marker = p.rindex(text)
            offsets = tokenizer(p, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            positions.append(next(i for i, (_, e) in enumerate(offsets) if e > marker))
        if positions[0] != positions[1] or not torch.equal(a[positions[0]:], b[positions[1]:]):
            raise ValueError("A scheduled read cut has unequal continuations")
        cuts[name] = positions[0]
    cuts["final"] = len(a) - 1
    return a, b, ids, cues, cuts


def advance(model, cache, tokens):
    if tokens.shape[-1] == 0:
        return cache
    return read_forward(model, tokens, cache=cache, use_cache=True)[-1]


@torch.no_grad()
def run_cases(model, tok, pairs, sink):
    cfg = model.model.language_model.config
    last = cfg.num_hidden_layers
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    extra = 2 * (end - start)
    scopes = dict(all=tuple(range(last + extra)), core=tuple(range(start, end)) + tuple(range(last, last + extra)),
                  coda=tuple(range(end, last)))
    for pair in pairs:
        a, b, ids, cues, cuts = prompt_data(tok, pair)
        programs = torch.stack([a, b]).to(model.device)
        reference = torch.tensor(pair["direction"], device=model.device)
        earlier = 0
        cache = None
        out = {}
        for cut_name, cut in cuts.items():
            if cache is None:
                cache = prefill(model, programs[:, :cut], 2)
            else:
                cache = advance(model, cache, programs[:, earlier:cut])
            earlier = cut
            selection = torch.tensor([0, 0, 0, 0, 1], device=model.device)
            keys = dict(
                cue_all=(scopes["all"], *cues[0]),
                cue_core=(scopes["core"], *cues[0]),
                cue_coda=(scopes["coda"], *cues[0]),
            )
            input_ids = programs[:1, cut:].expand(WIDTH, -1).contiguous()
            natural = read_forward(model, input_ids, cache=fork_cache(cache, selection, model.device), use_cache=True)[1]
            p_natural = natural[:, ids].softmax(-1)
            matched_direction = p_natural[4] - p_natural[0]
            archive_drift = float(tv(matched_direction - reference))
            base = fork_cache(cache, selection, model.device)
            foreign = fork_cache(cache, torch.tensor([1], device=model.device), model.device)
            for lane, (layers, first, final) in enumerate(keys.values(), 1):
                for index in layers:
                    base.layers[index].keys[lane, :, first:final] = foreign.layers[index].keys[0, :, first:final]
                    base.layers[index].values[lane, :, first:final] = foreign.layers[index].values[0, :, first:final]
            z = read_forward(model, input_ids, cache=base, use_cache=True)[1]
            del base
            p = z[:, ids].softmax(-1)
            closure = float(tv(z[[0, 4]].softmax(-1) - natural[[0, 4]].softmax(-1)).max())
            if closure > 0.05:
                raise RuntimeError(f"Matched no-op lanes drifted {closure:.3f} TV for {pair['histories']}")
            # Extended scope keeps the native convolution state factual and transfers all rows after the cue.
            local = fork_cache(cache, selection, model.device)
            for lane, area in enumerate(("all", "core", "coda"), 1):
                for index in scopes[area]:
                    cols = slice(cues[0][1], cut)
                    local.layers[index].keys[lane, :, cols] = foreign.layers[index].keys[0, :, cols]
                    local.layers[index].values[lane, :, cols] = foreign.layers[index].values[0, :, cols]
            alt = read_forward(model, input_ids, cache=local, use_cache=True)[1]
            del local, foreign
            no_op = float(tv(alt[0].softmax(-1) - z[0].softmax(-1)))
            if no_op > 0.05:
                raise RuntimeError(f"The unchanged lane drifted {no_op:.3f} TV for {pair['histories']}")
            out[cut_name] = {name: effect((p[i] - p[0])[None], matched_direction)
                              for i, name in enumerate(keys, 1)}
            out[cut_name].update({f"postcue_{area}": effect((alt[i, ids].softmax(-1) - p[0])[None], matched_direction)
                                  for i, area in enumerate(("all", "core", "coda"), 1)})
            out[cut_name].update(native_full_transfer_tv=float(tv(p[4] - p[0])), reference_error_tv=closure,
                                 archive_direction_drift_tv=archive_drift, no_op_tv=no_op)
        append(sink, dict(histories=pair["histories"], cut_effects=out))
        print("Operator cut audit", pair["histories"][0], {k: [round(x["delayed_tv"], 2) for x in v.values()
                                                            if isinstance(x, dict)] for k, v in out.items()},
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args()
    _, pool = operator_cohort(args.cohort)
    indices = sorted(np.random.default_rng(620193).choice(len(pool), size=6, replace=False).tolist())
    pairs = [pool[i] for i in indices]
    path = args.root / "temporal_scope_plan.json"
    plan = dict(cases=pairs, sampling="Six fixed-seed pairs from the admitted cohort.")
    if not path.exists():
        save(path, plan)
    elif json.loads(path.read_text()) != plan:
        raise ValueError("The frozen temporal-scope sample changed")
    log = args.root / "temporal_scope.jsonl"
    done = [json.loads(line)["histories"] for line in log.read_text().splitlines()] if log.exists() else []
    if done != [case["histories"] for case in pairs[:len(done)]]:
        raise ValueError("The prior temporal-scope rows are out of order")
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=(*CPU_EXPERT_LAYERS, 21, 22, 23))
    float32_arithmetic(model)
    with budget(model, 3), log.open("a") as sink:
        run_cases(model, tok, pairs[len(done):], sink)


if __name__ == "__main__":
    main()
