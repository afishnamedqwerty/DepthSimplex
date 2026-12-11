"""F4-A & F4-B Screen: Horizontal K/V Relay Localization on M2 2-Hop Lookup + True Zero-Gap Competence Screen.

Part A (Horizontal Locus Audit on M2's 100%-competent size=6 2-shot prompts):
  Transplants K/V + carried buffers strictly on the TEXTUALLY IDENTICAL intervening tokens
  between 'Start = X' and the final answer token t_ans:
    - early_gap:  first half of intervening tokens ('. Apply Map 1 to Start, then...')
    - late_gap:   second half of intervening tokens ('...Output only the final symbol... The final symbol is')
    - full_gap:   all intervening tokens [start_end : t_ans]
  Measures whether swapping changed_donor -> recipient produces:
    - g(q)       (TRUE Hop-1 intermediate transfer -> Hop 2 executed AFTER the span!)
    - g_donor(q) (donor's final answer -> BOTH Hop 1 & Hop 2 already completed inside the span!)
    - g(m)       (unchanged factual answer)

Part B (True Zero-Gap Vertical 2-Hop Lookup Screen):
  Tests framings where ZERO intervening tokens exist between 'Start = X' and the output symbol
  (e.g. assistant prefill 'Start = X ->' with continue_final_message=True) across D in {1, 3, 5}
  so Hop 1 and Hop 2 MUST execute purely vertically at t_ans!

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_f4_lookup_locus.py results/inkling_f4_lookup
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import line_records
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import execute
from inkling_native_matching import save
from inkling_two_hop_lookup import encode as encode_m2
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget


def run_part_a_horizontal_locus(model, tok, groups, out_dir: Path):
    """Test whether Hop 1 and/or Hop 2 execute inside the identical intervening tokens [start_end : t_ans]."""
    layout = group_sites(model)
    all_sites = [s for g in GROUPS for s in layout[g]]
    block_scopes = {
        "full_interface": all_sites,
        "core_only": [s for g in ("P1", "P2", "P3") for s in layout[g]],
        "coda_only": list(layout["B4"]),
    }

    records = []
    with budget(model, 3):
        for g in groups[:12]:
            case = encode_m2(tok, g, framing="newline_2shot")
            # Use 4 lanes: 0=recipient, 1=different_reader, 2=changed_donor, 3=same_donor
            tokens = torch.stack(case["tokens"][:4]).to(model.device)
            start_end = case["regions"]["input"][1]
            t_ans = case["regions"]["final"][0]
            mid_cut = start_end + (t_ans - start_end) // 2

            # Verify intervening tokens [start_end : t_ans] are 100% textually identical across all 4 lanes!
            for lane in range(1, 4):
                assert torch.equal(tokens[lane, start_end:t_ans], tokens[0, start_end:t_ans]), "Gap tokens differ!"

            frame, base_logits, ref_tv = load_state(model, tokens)
            if ref_tv >= 0.001:
                continue
            base_probs = base_logits.softmax(dim=-1)
            # Target IDs for recipient (0) and different_reader (1):
            #   g(q) = gold[4], g_alt(q) = gold[5], g(m) = gold[0], g_donor(q) = gold[2], q = middle[2]
            ids = case["ids"]
            t_rec = ids[case["gold"][4]]
            t_alt = ids[case["gold"][5]]
            f_rec = ids[case["gold"][0]]
            d_ans = ids[case["gold"][2]]
            d_mid = ids[case["middle"][2]]

            spans = {
                "early_gap": [(start_end, mid_cut)],
                "late_gap": [(mid_cut, t_ans)],
                "full_gap": [(start_end, t_ans)],
            }
            group_res = dict(group=g["group"], gap_len=t_ans - start_end, spans={})
            for span_name, span_range in spans.items():
                group_res["spans"][span_name] = {}
                for scope_name, sites in block_scopes.items():
                    if scope_name != "full_interface" and span_name != "full_gap":
                        continue
                    # Swap: lane 0 <- lane 2 (changed_donor), lane 1 <- lane 2 (changed_donor)
                    # AND invariance: lane 0 <- lane 3 (same_donor)
                    p_chg = transplant(frame, frame.cache, sites, span_range, [2, 2, 2, 3], mutable=True)
                    ed_chg = execute(model, p_chg).softmax(dim=-1)
                    p_inv = transplant(frame, frame.cache, sites, span_range, [3, 3, 2, 3], mutable=True)
                    ed_inv = execute(model, p_inv).softmax(dim=-1)

                    rec_p_gq = float(ed_chg[0, t_rec] * 100.0)
                    alt_p_galtq = float(ed_chg[1, t_alt] * 100.0)
                    rec_p_donor_ans = float(ed_chg[0, d_ans] * 100.0)
                    alt_p_donor_ans = float(ed_chg[1, d_ans] * 100.0)
                    rec_p_factual = float(ed_chg[0, f_rec] * 100.0)
                    rec_p_mid = float(ed_chg[0, d_mid] * 100.0)
                    inv_tv = float(max(tv(ed_inv[0] - base_probs[0]), tv(ed_inv[1] - base_probs[1])))
                    rec_top1_gq = int(ed_chg[0].argmax()) == t_rec
                    alt_top1_galtq = int(ed_chg[1].argmax()) == t_alt
                    rec_top1_donor = int(ed_chg[0].argmax()) == d_ans
                    group_res["spans"][span_name][scope_name] = dict(
                        rec_p_gq=rec_p_gq,
                        alt_p_galtq=alt_p_galtq,
                        rec_p_donor_ans=rec_p_donor_ans,
                        alt_p_donor_ans=alt_p_donor_ans,
                        rec_p_factual=rec_p_factual,
                        rec_p_mid=rec_p_mid,
                        inv_tv=inv_tv,
                        both_true_intermediate=(rec_top1_gq and alt_top1_galtq),
                        both_qualify=(rec_top1_gq and alt_top1_galtq and inv_tv <= 5.0),
                        rec_copied_donor_ans=rec_top1_donor,
                    )
            records.append(group_res)

    # Aggregate Part A summary
    agg = {}
    for span_name in ("early_gap", "late_gap", "full_gap"):
        scopes = ("full_interface", "core_only", "coda_only") if span_name == "full_gap" else ("full_interface",)
        for sc in scopes:
            rows = [r["spans"][span_name][sc] for r in records]
            agg[f"{span_name}|{sc}"] = dict(
                n=len(rows),
                both_true_intermediate=sum(x["both_true_intermediate"] for x in rows),
                both_qualify_inv5=sum(x["both_qualify"] for x in rows),
                rec_copied_donor_ans=sum(x["rec_copied_donor_ans"] for x in rows),
                median_rec_p_gq=float(np.median([x["rec_p_gq"] for x in rows])),
                median_alt_p_galtq=float(np.median([x["alt_p_galtq"] for x in rows])),
                median_rec_p_donor_ans=float(np.median([x["rec_p_donor_ans"] for x in rows])),
                median_rec_p_factual=float(np.median([x["rec_p_factual"] for x in rows])),
                median_inv_tv=float(np.median([x["inv_tv"] for x in rows])),
            )
    return dict(summary=agg, records=records)


def build_zero_gap_prompt(tok, g, variant: str):
    """Build true zero-gap 2-hop lookup prompt where Start = X is right at the assistant exit token."""
    job = g["jobs"][0]
    t1 = "\n".join(f"{k} -> {v}" for k, v in job["first"])
    t2 = "\n".join(f"{k} -> {v}" for k, v in job["second"])
    if variant == "arrow_end":
        # Assistant prefills 'Start = X ->' -> ZERO intervening tokens between X and final answer!
        ex = [
            {"role": "user", "content": "Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\nG -> P\nH -> Q\nI -> R\nMap 2:\nQ -> 2\nR -> 3\nP -> 1"},
            {"role": "assistant", "content": "Start = H -> 2"},
            {"role": "user", "content": "Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\nH -> R\nG -> Q\nI -> P\nMap 2:\nP -> 3\nQ -> 1\nR -> 2"},
            {"role": "assistant", "content": "Start = G -> 1"},
        ]
        msgs = ex + [
            {"role": "user", "content": f"Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\n{t1}\nMap 2:\n{t2}"},
            {"role": "assistant", "content": f"Start = {job['start']} ->"},
        ]
    elif variant == "colon_end":
        ex = [
            {"role": "user", "content": "Compute Map2(Map1(Start)) using Map 1 and Map 2.\nMap 1:\nG -> P\nH -> Q\nI -> R\nMap 2:\nQ -> 2\nR -> 3\nP -> 1"},
            {"role": "assistant", "content": "Map2(Map1(H)) = 2"},
            {"role": "user", "content": "Compute Map2(Map1(Start)) using Map 1 and Map 2.\nMap 1:\nH -> R\nG -> Q\nI -> P\nMap 2:\nP -> 3\nQ -> 1\nR -> 2"},
            {"role": "assistant", "content": "Map2(Map1(G)) = 1"},
        ]
        msgs = ex + [
            {"role": "user", "content": f"Compute Map2(Map1(Start)) using Map 1 and Map 2.\nMap 1:\n{t1}\nMap 2:\n{t2}"},
            {"role": "assistant", "content": f"Map2(Map1({job['start']})) ="},
        ]
    else:
        raise ValueError(variant)
    prompt = tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="none", continue_final_message=True)
    syms = sorted(g["middles"] + g["outputs"])
    ids, opts = candidate_ids(tok, prompt, syms)
    return ids, dict(zip(syms, opts, strict=True)), job["answer"], job["middle"], g["outputs"]


@torch.no_grad()
def run_part_b_zero_gap_screen(model, tok, all_groups):
    """Screen true zero-gap 2-hop lookup across sizes 4 and 6 and depths 1, 3, 5."""
    res = {}
    for size in (4, 6):
        sub = [g for g in all_groups if g["split"] == "calibration" and g["size"] == size]
        for variant in ("arrow_end", "colon_end"):
            rows = [build_zero_gap_prompt(tok, g, variant) for g in sub]
            toks = torch.stack([r[0] for r in rows]).to(model.device)
            # Count exact tokens between the start symbol token and the end of prompt
            sample_tail = tok.convert_ids_to_tokens(rows[0][0][-6:].tolist())
            for d in (1, 3, 5):
                with budget(model, d):
                    top1 = forced = mid_err = 0
                    masses = []
                    for off in range(0, len(rows), 8):
                        logits = model(input_ids=toks[off : off + 8], use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                        probs = logits.softmax(dim=-1)
                        for b, (_, idmap, ans, mid, outs) in enumerate(rows[off : off + 8]):
                            pred = int(logits[b].argmax())
                            top1 += int(pred == idmap[ans])
                            mid_err += int(pred == idmap[mid])
                            forced += int(max(outs, key=lambda s: float(logits[b, idmap[s]])) == ans)
                            masses.append(float(probs[b, [idmap[s] for s in outs]].sum()))
                    key = f"size={size}|{variant}|D={d}"
                    res[key] = dict(
                        n=len(rows),
                        top1=top1,
                        acc=top1 / len(rows),
                        forced=forced,
                        mid_err=mid_err,
                        mean_out_mass=float(np.mean(masses)),
                        tail_tokens=sample_tail,
                    )
                    print(f"[F4-B] {key:26s}: top1={top1}/{len(rows)} ({100*top1/len(rows):5.1f}%) forced={forced}/{len(rows)} mid_err={mid_err} mass={np.mean(masses):.3f}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    all_groups = line_records(Path("results/inkling_m2_lookup_2shot/plan.jsonl"))
    cal_s6 = [g for g in all_groups if g["split"] == "calibration" and g["size"] == 6]

    print("[F4-A] Running horizontal K/V intervening-span locus audit on 12 M2 size=6 groups...", flush=True)
    part_a = run_part_a_horizontal_locus(model, tok, cal_s6, args.out_dir)
    print(json.dumps(part_a["summary"], indent=2), flush=True)

    print("[F4-B] Screening true zero-gap vertical 2-hop lookup across sizes 4, 6 and D in {1, 3, 5}...", flush=True)
    part_b = run_part_b_zero_gap_screen(model, tok, all_groups)

    out = dict(elapsed_sec=time.time() - t0, part_a_horizontal_locus=part_a, part_b_zero_gap_screen=part_b)
    save(args.out_dir / "f4_ab_summary.json", out)


if __name__ == "__main__":
    main()
