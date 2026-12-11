"""Trace the first hidden-state and router divergence for identical operator token IDs."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_cue_mattr import fork_cache
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_group_discovery import operator_cohort
from inkling_operator_cut_audit import prompt_data
from phase0.analysis.inkling import budget, load_checkpoint

COHORT = Path("results/inkling_operator_milestones/scaled")


def stats(a, b):
    if a.shape != b.shape:
        return {"shapes": [list(a.shape), list(b.shape)]}
    delta = (a.float() - b.float()).abs()
    return {"max": float(delta.max()) if delta.numel() else 0, "rms": float(delta.square().mean().sqrt())
            if delta.numel() else 0}


def cache_diff(a, b):
    rows = []
    for i, (x, y) in enumerate(zip(a.layers, b.layers, strict=True)):
        state = {name: stats(getattr(x, name), getattr(y, name)) for name in ("keys", "values")}
        for family in ("conv_states", "recurrent_states"):
            left, right = getattr(x, family), getattr(y, family)
            state[family] = {str(k): stats(left[k], right[k]) for k in left
                             if left[k] is not None and right[k] is not None}
        state["lengths"] = [int(x.get_seq_length()), int(y.get_seq_length())]
        rows.append(dict(index=i, **state))
    return rows


@torch.no_grad()
def record(model, tokens, chunks, points, *, fix_router=None, only=None, retain=(), initial=None):
    core = model.model.language_model
    by_chunk, saved = [], {}
    cache = initial
    for a, b in zip(chunks[:-1], chunks[1:]):
        layer_calls, trace = {}, {}
        width, length = tokens.shape[0], b - a
        columns = [j - a for j in points if a <= j < b]
        abs_columns = [a + j for j in columns]
        def entry(i):
            def hook(module, args, kwargs):
                layer_calls[i] = i + kwargs.get("cache_offset", 0)
                k = layer_calls[i]
                trace[k] = dict(hidden_in=args[0][:, columns].float().cpu(),
                                positions=kwargs["position_ids"].cpu().tolist())
            return hook

        def attention(i):
            def hook(module, args, out):
                trace[layer_calls[i]]["attention"] = out[0][:, columns].float().cpu()
            return hook

        def exit_layer(i):
            def hook(module, args, out):
                trace[layer_calls[i]]["hidden_out"] = out[:, columns].float().cpu()
            return hook

        def route(i):
            def hook(module, args, out):
                logits, weights, indices = (v.reshape(width, length, -1) for v in out)
                k = layer_calls[i]
                top = (module.score_fn(logits[:, columns]) + module.e_score_correction_bias).topk(module.top_k + 1).values
                trace[k].update(indices=indices.cpu(), weights=weights.cpu(), scores=logits[:, columns].cpu(),
                                margin=(top[..., -2] - top[..., -1]).cpu())
                if only is not None:
                    site, lane, position = only
                    if site != k or not a <= position < b:
                        return None
                    column = position - a
                    selected = fix_router[k]["indices"][lane, position].to(indices.device)
                    current = module.score_fn(logits[lane, column]).gather(0, selected)
                    current = current / (current.sum() + 1e-20) * module.routed_scaling_factor
                    dist, roster = weights.clone(), indices.clone()
                    dist[lane, column], roster[lane, column] = current, selected
                    return out[0], dist.reshape_as(out[1]), roster.reshape_as(out[2])
                if fix_router is not None:
                    new_idx = fix_router[k]["indices"][:, a:b].to(indices.device)
                    new_weights = fix_router[k]["weights"][:, a:b].to(weights.device)
                    return out[0], new_weights.reshape_as(out[1]), new_idx.reshape_as(out[2])
            return hook

        with ExitStack() as stack:
            for i, layer in enumerate(core.layers):
                hook = layer.register_forward_pre_hook(entry(i), with_kwargs=True)
                stack.callback(hook.remove)
                stack.callback(layer.self_attn.register_forward_hook(attention(i)).remove)
                stack.callback(layer.mlp.gate.register_forward_hook(route(i)).remove)
                stack.callback(layer.register_forward_hook(exit_layer(i)).remove)
            result = model(input_ids=tokens[:, a:b], cache=cache, use_cache=True, logits_to_keep=1)
        cache = result.cache
        if b in retain:
            saved[b] = fork_cache(cache, torch.arange(width), "cpu")
        by_chunk.append(dict(a=a, b=b, points=abs_columns, trace=trace))
    return dict(logits=result.logits[:, -1].float().cpu(), chunks=by_chunk, cache=saved)


def compare(base, segmented):
    reference = base["chunks"][0]
    output = []
    for chunk in segmented["chunks"]:
        a, b = chunk["a"], chunk["b"]
        index = [reference["points"].index(j) for j in chunk["points"]]
        for site, ob in chunk["trace"].items():
            ref = reference["trace"][site]
            fields = {k: stats(ref[k][:, index], ob[k]) for k in ("hidden_in", "attention", "hidden_out", "scores", "margin")}
            mismatch = torch.any(ref["indices"][:, a:b].sort(-1).values != ob["indices"].sort(-1).values, dim=-1)
            flips = []
            for lane, pos in mismatch.nonzero().tolist():
                flips.append(dict(lane=lane, position=a+pos,
                                  base=ref["indices"][lane, a+pos].tolist(), changed=ob["indices"][lane, pos].tolist()))
            output.append(dict(site=site, a=a, b=b, position_ids_identical=ref["positions"][0][a:b] == ob["positions"][0],
                               flips=flips, **fields))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--single-flip", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mf = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(mf["packed_snapshot"])
    _, pool = operator_cohort(COHORT)
    pair = next(r for r in pool if r["histories"][0] == "frog inlet mode 0")
    a, b, answer, _, cuts = prompt_data(tok, pair)
    tokens = torch.stack([a, b])
    n = tokens.shape[1]
    q1, q2, end = cuts.values()
    variants = dict(single=[0,n], q1=[0,q1,n], q2=[0,q2,n], split=[0,q1,q2,n],
                    terminal=[0,end,n], three_cuts=[0,q1,q2,end,n])
    for chunks in variants.values():
        assert torch.equal(tokens, torch.cat([tokens[:, lo:hi] for lo,hi in zip(chunks[:-1],chunks[1:])], dim=1))
    model = load_checkpoint(mf["commit"], mf["packed_snapshot"], cpu_expert_layers=(*CPU_EXPERT_LAYERS,21,22,23))
    float32_arithmetic(model)
    tokens = tokens.to(model.device)
    points = sorted({x for c in (q1,q2,end) for x in (c-1,c,min(c+1,n-1))})
    if args.single_flip:
        with budget(model, 3):
            point = (12, 1, 461)
            base = record(model,tokens,variants["single"],[461])
            r = record(model,tokens,variants["q1"],[461])
            fixed = record(model,tokens,variants["q1"],[461],fix_router=base["chunks"][0]["trace"],only=point)
        base_p = base["logits"][:,answer].softmax(-1)
        metrics = {}
        for name, result in (("unconstrained",r),("single_flip_corrected",fixed)):
            p_out = result["logits"][:,answer].softmax(-1)
            metrics[name] = dict(answer_tv=tv(p_out-base_p).tolist(),
                                 full_tv=tv(result["logits"].softmax(-1)-base["logits"].softmax(-1)).tolist(),
                                 direction_tv=float(tv((p_out[1]-p_out[0])-(base_p[1]-base_p[0]))))
        raw = base["chunks"][0]["trace"][12]
        alt = r["chunks"][0]["trace"][12]
        metrics["first_switch"] = dict(site=point[0],lane=point[1],position=point[2],
                                        monolithic_experts=raw["indices"][1,461].tolist(),
                                        segmented_experts=alt["indices"][1,461].tolist(),
                                        monolithic_margin=float(raw["margin"][1,0]),
                                        segmented_margin=float(alt["margin"][1,0]),
                                        router_logit_delta=stats(raw["scores"][1,0],alt["scores"][1,0]))
        save(args.out/"single_flip.json",metrics)
        print(metrics,flush=True)
        return
    out = {}
    with budget(model, 3), torch.no_grad():
        base = record(model,tokens,variants["single"],points)
        plain = model(input_ids=tokens,use_cache=False,logits_to_keep=1).logits[:, -1].float().cpu()
        for name, chunk in variants.items():
            if name == "single":
                continue
            r = record(model,tokens,chunk,points,retain=(q2,) if name=="split" else ())
            p = r["logits"][:, answer].softmax(-1)
            zero = base["logits"][:, answer].softmax(-1)
            out[name] = dict(answer_tv=tv(p-zero).tolist(), full_tv=tv(r["logits"].softmax(-1)-base["logits"].softmax(-1)).tolist(),
                             direction_tv=float(tv((p[1]-p[0])-(zero[1]-zero[0]))),
                             trace=compare(base,r))
            if name == "split":
                truncated = record(model,tokens,[0,q2],points,retain=(q2,))
                out[name]["boundary_cache"] = cache_diff(truncated["cache"][q2],r["cache"][q2])
            print(name,out[name]["answer_tv"],out[name]["direction_tv"],"flips",
                  sum(len(s["flips"]) for s in out[name]["trace"]),flush=True)
        locked = record(model,tokens,variants["split"],points,fix_router=base["chunks"][0]["trace"])
        locked_base = record(model,tokens,variants["single"],points,fix_router=base["chunks"][0]["trace"])
        f = lambda x: x["logits"][:, answer].softmax(-1)
        repair = dict(answer_tv=tv(f(locked)-f(locked_base)).tolist(),
                      full_tv=tv(locked["logits"].softmax(-1)-locked_base["logits"].softmax(-1)).tolist(),
                      trace=compare(locked_base,locked))
        print("router clamp", repair["answer_tv"],flush=True)
    save(args.out / "diagnostic.json",dict(pair=pair["histories"],stable_token_ids=True,
                                           token_sha256=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
                                           checkpoints=variants, with_vs_without_cache_full_tv=tv(
                                               plain.softmax(-1)-base["logits"].softmax(-1)).tolist(),
                                           observations=out, router_clamp=repair))


if __name__ == "__main__":
    main()
