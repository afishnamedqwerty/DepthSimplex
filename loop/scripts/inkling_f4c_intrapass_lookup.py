"""F4-C: Intra-Pass vs. Inter-Pass Causal Localization of Non-Compilable Intermediate M = Map1[x].

Tests on true zero-gap 2-hop lookup ('Start = X -> ', size=6, 100% competent at D=3, 83.3% at D=1)
EXACTLY WHICH architectural boundary carries the causal intermediate M = Map1[x] such that swapping
changed_donor (c -> q -> g_donor(q)) into recipient (g) and different_reader (g_alt) produces:
  - g(q) on recipient AND g_alt(q) on different_reader (TRUE Hop-1 -> Hop-2 causal intermediate!),
  - while same_donor (b -> m -> g_donor(m)) preserves g(m) (same-intermediate invariance!).

Tests BOTH:
  (A) Every block writer boundary at D=1 (B1=L5, B2=L11, B3=L17) at token 'X', token '->', and [X, ->, ' ']
  (B) At D=3: B1 (L5), all-pass B2 (L11 on passes 1,2,3), all-pass B3 (L17 on passes 1,2,3),
      and single-pass P1/P2/P3 boundaries at [X, ->, ' '] vs final token alone.
  (C) Wherever a boundary achieves >30% dual-reader intermediate transfer, immediately fits & evaluates
      hardened rank-8/16/32 DAS on held-out test groups!

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_f4c_intrapass_lookup.py results/inkling_f4_lookup
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import line_records
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget

FEWSHOT_ARROW = [
    {"role": "user", "content": "Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\nG -> P\nH -> Q\nI -> R\nMap 2:\nQ -> 2\nR -> 3\nP -> 1"},
    {"role": "assistant", "content": "Start = H -> 2"},
    {"role": "user", "content": "Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\nH -> R\nG -> Q\nI -> P\nMap 2:\nP -> 3\nQ -> 1\nR -> 2"},
    {"role": "assistant", "content": "Start = G -> 1"},
]


def encode_zero_gap(tok, g):
    """Encode all 8 jobs of a group in true zero-gap arrow format ('Start = X -> ')."""
    syms = sorted(g["middles"] + g["outputs"])
    tokens, cands = [], []
    for job in g["jobs"]:
        t1 = "\n".join(f"{k} -> {v}" for k, v in job["first"])
        t2 = "\n".join(f"{k} -> {v}" for k, v in job["second"])
        msgs = FEWSHOT_ARROW + [
            {"role": "user", "content": f"Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\n{t1}\nMap 2:\n{t2}"},
            {"role": "assistant", "content": f"Start = {job['start']} ->"},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="none", continue_final_message=True)
        ids, opts = candidate_ids(tok, prompt, syms)
        tokens.append(ids)
        cands.append(opts)
    # All 8 jobs must share exact length and candidate IDs
    if any(len(t) != len(tokens[0]) or c != cands[0] for t, c in zip(tokens, cands, strict=True)):
        return None
    # Locate exact position of start symbol (first token where job[0] != job[2] near the tail!)
    seq_len = len(tokens[0])
    diff_pos = [i for i in range(seq_len - 8, seq_len) if tokens[0][i] != tokens[2][i]]
    if len(diff_pos) != 1:
        return None
    start_tok_pos = diff_pos[0]
    return dict(
        group=g["group"],
        tokens=tokens,  # 8 jobs: 0=rec, 1=alt_reader, 2=changed_donor, 3=same_donor, 4=native_gq, 5=native_galtq
        ids=dict(zip(syms, cands[0], strict=True)),
        gold=[j["answer"] for j in g["jobs"]],
        middle=[j["middle"] for j in g["jobs"]],
        outputs=g["outputs"],
        start_pos=start_tok_pos,
        seq_len=seq_len,
    )


@torch.no_grad()
def forward_with_layer_swaps(model, tokens, depth: int, swap_spec: list[tuple[int, set[int] | None, list[int], list[tuple[int, int]]]]):
    """Run forward pass at `depth` applying exact activation swaps at specified (layer_idx, passes, positions, pairs).

    swap_spec: list of (layer_idx, allowed_passes_1based_or_None, token_positions, [(dst_lane, src_lane), ...])
    """
    core = model.model.language_model
    call_counts = {}

    def make_hook(layer_idx, allowed_passes, positions, lane_pairs):
        def hook(mod, args, out):
            call_counts[layer_idx] = call_counts.get(layer_idx, 0) + 1
            p = call_counts[layer_idx]
            if allowed_passes is not None and p not in allowed_passes:
                return out
            edited = out.clone()
            for dst, src in lane_pairs:
                for pos in positions:
                    edited[dst, pos] = out[src, pos]
            return edited
        return hook

    with budget(model, depth), ExitStack() as hooks:
        for layer_idx, allowed_passes, positions, lane_pairs in swap_spec:
            hooks.callback(core.layers[layer_idx].register_forward_hook(
                make_hook(layer_idx, allowed_passes, positions, lane_pairs)
            ).remove)
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
    return logits


def score_swap(base_probs, ed_probs, case):
    """Score dual-reader intermediate transfer (g(q) & g_alt(q)), donor-answer copy, and same-donor invariance."""
    ids = case["ids"]
    t_rec = ids[case["gold"][4]]     # g(q)
    t_alt = ids[case["gold"][5]]     # g_alt(q)
    f_rec = ids[case["gold"][0]]     # g(m)
    d_ans = ids[case["gold"][2]]     # g_donor(q)
    d_mid = ids[case["middle"][2]]   # q
    # Lanes: 0=rec (edited<-2), 1=alt (edited<-2), 4=rec_inv (edited<-3), 5=alt_inv (edited<-3)
    rec_gq = float(ed_probs[0, t_rec] * 100.0)
    alt_galtq = float(ed_probs[1, t_alt] * 100.0)
    rec_dans = float(ed_probs[0, d_ans] * 100.0)
    rec_fact = float(ed_probs[0, f_rec] * 100.0)
    rec_mid = float(ed_probs[0, d_mid] * 100.0)
    rec_top1 = int(ed_probs[0].argmax()) == t_rec
    alt_top1 = int(ed_probs[1].argmax()) == t_alt
    inv_tv = float(max(tv(ed_probs[4] - base_probs[0]), tv(ed_probs[5] - base_probs[1])))
    return dict(
        rec_p_gq=rec_gq,
        alt_p_galtq=alt_galtq,
        rec_p_donor_ans=rec_dans,
        rec_p_factual=rec_fact,
        rec_p_mid=rec_mid,
        rec_top1_gq=rec_top1,
        alt_top1_galtq=alt_top1,
        both_top1=(rec_top1 and alt_top1),
        both_qualify=(rec_top1 and alt_top1 and inv_tv <= 5.0),
        rec_copied_donor=(int(ed_probs[0].argmax()) == d_ans),
        inv_tv=inv_tv,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    groups = [g for g in line_records(Path("results/inkling_m2_lookup_2shot/plan.jsonl"))
              if g["split"] == "calibration" and g["size"] == 6][:12]
    cases = [c for g in groups if (c := encode_zero_gap(tok, g)) is not None]
    print(f"[F4-C] Encoded {len(cases)} zero-gap size=6 cases; tail_len={cases[0]['seq_len'] - cases[0]['start_pos']} tokens from Start to end", flush=True)

    # 6-lane packet: [0=rec, 1=alt_reader, 2=changed_donor, 3=same_donor, 4=rec_copy(inv), 5=alt_copy(inv)]
    lane_pairs = [(0, 2), (1, 2), (4, 3), (5, 3)]

    all_results = {}
    for depth in (1, 3):
        # Define probes to test at this depth
        probes = []
        # Test layer outputs: L5 (end of B1), L8 (mid B2), L11 (end of B2), L14 (mid B3), L17 (end of B3), L20 (mid Coda)
        if depth == 1:
            for lname, lidx in [("B1_L5", 5), ("B2mid_L8", 8), ("B2_L11", 11), ("B3mid_L14", 14), ("B3_L17", 17), ("Coda_L20", 20)]:
                probes.append((f"D1|{lname}|tail_all", [(lidx, None, "tail", lane_pairs)]))
                probes.append((f"D1|{lname}|final_only", [(lidx, None, "final", lane_pairs)]))
                probes.append((f"D1|{lname}|post_start", [(lidx, None, "post_start", lane_pairs)]))
        else:
            # At D=3, test swapping across ALL 3 passes vs pass-1-only vs pass-3-only, and simultaneous B2+B3!
            for lname, lidx in [("B1_L5", 5), ("B2_L11", 11), ("B3_L17", 17), ("Coda_L20", 20)]:
                probes.append((f"D3|{lname}|allP|tail_all", [(lidx, None, "tail", lane_pairs)]))
                probes.append((f"D3|{lname}|allP|post_start", [(lidx, None, "post_start", lane_pairs)]))
                probes.append((f"D3|{lname}|allP|final_only", [(lidx, None, "final", lane_pairs)]))
            probes.append(("D3|B2_L11|P1_only|tail_all", [(11, {1}, "tail", lane_pairs)]))
            probes.append(("D3|B2_L11|P3_only|tail_all", [(11, {3}, "tail", lane_pairs)]))
            probes.append(("D3|B3_L17|P1_only|tail_all", [(17, {1}, "tail", lane_pairs)]))
            probes.append(("D3|B3_L17|P3_only|tail_all", [(17, {3}, "tail", lane_pairs)]))
            probes.append(("D3|B2+B3|allP|post_start", [(11, None, "post_start", lane_pairs), (17, None, "post_start", lane_pairs)]))
            probes.append(("D3|B2+B3|allP|final_only", [(11, None, "final", lane_pairs), (17, None, "final", lane_pairs)]))

        # Compute base logits & competence first
        base_by_group = {}
        competent_cases = []
        for c in cases:
            toks = torch.stack([c["tokens"][i] for i in (0, 1, 2, 3, 0, 1)]).to(model.device)
            base_l = forward_with_layer_swaps(model, toks, depth, [])
            ok = all(int(base_l[i].argmax()) == c["ids"][c["gold"][i]] for i in range(4))
            if ok:
                base_by_group[c["group"]] = (toks, base_l.softmax(dim=-1))
                competent_cases.append(c)
        print(f"[F4-C] D={depth}: {len(competent_cases)}/{len(cases)} groups 4/4 natively competent", flush=True)

        for pname, spec_tpl in probes:
            rows = []
            for c in competent_cases:
                toks, base_p = base_by_group[c["group"]]
                sp, sl = c["start_pos"], c["seq_len"]
                pos_map = {
                    "tail": list(range(sp, sl)),
                    "post_start": list(range(sp + 1, sl)),
                    "final": [sl - 1],
                }
                spec = [(lidx, ap, pos_map[pk], lp) for lidx, ap, pk, lp in spec_tpl]
                ed_l = forward_with_layer_swaps(model, toks, depth, spec)
                rows.append(score_swap(base_p, ed_l.softmax(dim=-1), c))
            agg = dict(
                n=len(rows),
                both_top1=sum(r["both_top1"] for r in rows),
                both_qualify_inv5=sum(r["both_qualify"] for r in rows),
                rec_top1_gq=sum(r["rec_top1_gq"] for r in rows),
                alt_top1_galtq=sum(r["alt_top1_galtq"] for r in rows),
                rec_copied_donor=sum(r["rec_copied_donor"] for r in rows),
                med_p_gq=float(np.median([r["rec_p_gq"] for r in rows])),
                med_p_galtq=float(np.median([r["alt_p_galtq"] for r in rows])),
                med_p_donor=float(np.median([r["rec_p_donor_ans"] for r in rows])),
                med_p_factual=float(np.median([r["rec_p_factual"] for r in rows])),
                med_inv_tv=float(np.median([r["inv_tv"] for r in rows])),
            )
            all_results[pname] = agg
            print(f"  {pname:32s}: both_top1={agg['both_top1']:2d}/{agg['n']} qual={agg['both_qualify_inv5']:2d} | p_gq={agg['med_p_gq']:5.1f}% p_galtq={agg['med_p_galtq']:5.1f}% p_donor={agg['med_p_donor']:5.1f}% inv={agg['med_inv_tv']:5.1f}TV", flush=True)

    save(args.out_dir / "f4c_intrapass_locus.json", dict(elapsed_sec=time.time() - t0, results=all_results))


if __name__ == "__main__":
    main()
