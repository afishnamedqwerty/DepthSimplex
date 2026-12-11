"""Compare standalone BF16 and FP32 responses on the archived broad Core swaps."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from inkling_arithmetic_depth import load_runner
from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_group_discovery import operator_cohort
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import COHORT, core_groups, edit, execute, p, passes, score, spans
from inkling_native_matching import save
from phase0.analysis.inkling import budget


def routed_forward(model, tokens, events=None, captures=None):
    """Collect unordered selected expert sets and eighth/ninth score margins."""
    roster, margins = {}, {}
    visit = defaultdict(int)
    core = model.model.language_model
    cfg = core.config
    def observer(physical):
        def observe(router, _args, output):
            logits, _, selected = output
            turn = visit[physical]
            visit[physical] += 1
            site = physical if turn == 0 else (cfg.num_hidden_layers +
                    (turn - 1) * (cfg.loop_layer_index_end - cfg.loop_layer_index_start)
                    + physical - cfg.loop_layer_index_start)
            ids = selected.reshape(tokens.shape[0], -1, router.top_k).sort(-1).values
            best = (router.score_fn(logits) + router.e_score_correction_bias).topk(router.top_k + 1).values
            roster[site] = ids.cpu()
            margins[site] = (best[..., -2] - best[..., -1]).reshape(tokens.shape[0], -1).float().cpu()
        return observe

    with ExitStack() as stack:
        for i, layer in enumerate(core.layers):
            stack.callback(layer.mlp.gate.register_forward_hook(observer(i)).remove)
        output = execute(model, tokens, events=events, captures=captures)
    return output, roster, margins


def switches(before, after, margins):
    changes = []
    for site, factual in before.items():
        edited = after[site]
        replaced = (~(factual[..., None] == edited[..., None, :]).any(-1)).sum(-1)
        for lane, position in (replaced > 0).nonzero().tolist():
            changes.append(dict(site=site, lane=lane, token=position, replaced=int(replaced[lane, position]),
                                factual=factual[lane, position].tolist(), edited=edited[lane, position].tolist(),
                                factual_margin=float(margins[site][lane, position])))
    return dict(changed_decisions=len(changes), replaced_experts=sum(x["replaced"] for x in changes), changes=changes)


def autopsy(model, tokenizer, row, site_group, window):
    pair, ids, regions = spans(tokenizer, row)
    left, right = [t[None].to(model.device) for t in pair]
    sources = {name:regions[name] for name in ("cue", window)}
    donor = {}
    factual, routes, margins = routed_forward(model, left)
    target = execute(model, right, captures={0: (sources, donor)})
    pf, pd = p(factual, 0, ids), p(target, 0, ids)
    labels = row["operator"]["delayed_answers"]
    margin = lambda v: float(v[labels[1]] - v[labels[0]])
    outcome = {}
    for hop in (1, 2):
        intervention = edit(dict(donor=donor), site_group, hop, window)
        modified, edited_routes, edited_margins = routed_forward(model, left, events={0: (intervention, regions)})
        pm = p(modified, 0, ids)
        outcome[str(hop)] = dict(**score(pm - pf, pd - pf),
                                 full_tv=float(tv(modified[0].softmax(-1)-factual[0].softmax(-1))),
                                 factual_margin=margin(pf), edited_margin=margin(pm), donor_margin=margin(pd),
                                 answer_switch=int(pf.argmax()) == labels[0] and int(pm.argmax()) == labels[1],
                                 full_top1=[tokenizer.decode([int(v[0].argmax())]) for v in (factual, modified, target)],
                                 routing=switches(routes, edited_routes, margins))
        outcome[str(hop)]["routing"]["edited_minimum_margin"] = min(float(m.min()) for m in edited_margins.values())
    return dict(clean_logits=factual[0, ids].tolist(), donor_logits=target[0, ids].tolist(), effects=outcome,
                routes=routes, margins=margins)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    design = json.loads(Path("results/inkling_monolithic_relay/design.json").read_text())
    win = design["window"]
    groups = {int(g) for g, r in design["broad"].items() if all(passes(r["scores"][f"{h}:{win}"]) for h in (1, 2))}
    _, cohort = operator_cohort(COHORT)
    records = {r["operator"]["group"]:{} for r in cohort if r["operator"]["group"] in groups}
    model, tokenizer = load_runner((*CPU_EXPERT_LAYERS, 21, 22, 23))
    with budget(model, 3):
        sites = tuple(i for stage in core_groups(model)[0] for i in stage)
        for precision in ("bf16", "fp32"):
            if precision == "fp32":
                float32_arithmetic(model)
            for row in cohort:
                g = row["operator"]["group"]
                if g not in records:
                    continue
                records[g][precision] = autopsy(model, tokenizer, row, sites, win)
                print(precision, g, {h: (r["tv"], r["answer_switch"], r["routing"]["changed_decisions"])
                                     for h, r in records[g][precision]["effects"].items()}, flush=True)
    for record in records.values():
        record["clean_precision_switches"] = switches(record["fp32"]["routes"], record["bf16"]["routes"],
                                                      record["fp32"]["margins"])
        for precision in ("bf16", "fp32"):
            for transient in ("routes", "margins"):
                del record[precision][transient]
    save(args.out, dict(window=win, groups=records))


if __name__ == "__main__":
    main()
