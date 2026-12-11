"""M1: Depth 1/3/5/7 Tier-1 Telemetry, Serving-Jitter Stability, and Coda-Cache Mismatch Audit.

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_m1_telemetry_audit.py results/inkling_m1_telemetry
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import line_records
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_operator_milestones import arithmetic_rows, integer_slot
from inkling_relay_followup_controls import reconvergent, scratchpad_prompt
from inkling_two_hop_lookup import encode as encode_lookup
from phase0.analysis.inkling_control_plane import reader_inventory
from phase0.analysis.inkling_telemetry import (
    bitmask_jaccard_churn,
    capture_telemetry,
    continuous_router_l1,
    tv_points,
)

DEPTHS = (1, 3, 5, 7)
BATCH_WIDTH = 8
LOOKUP_PLAN = Path("results/inkling_depth3_followup/lookup/plan.jsonl")


def build_cohort(tok):
    """Build deterministic 360-prompt cohort across arithmetic (censored & scratchpad) and 2-hop lookup."""
    items = []

    # 1. Two-operator arithmetic (+2, x2): 96 rows x 2 modes = 192 prompts
    two_op = arithmetic_rows(range(26, 50))
    for idx, row in enumerate(two_op):
        vals = list(dict.fromkeys([row[k] for k in ("final", "wrong", "corrupt_final", "intermediate", "initial", "reverse_final")]))
        for arm in ("censored", "wrong_scratchpad"):
            prompt = scratchpad_prompt(tok, row, arm)
            tokens, cand_ids = integer_slot(tok, prompt, vals)
            items.append(dict(
                uid=f"two_op_{idx:03d}_{arm}",
                family="two_op",
                mode=arm,
                prompt=prompt,
                tokens=tokens,
                cand_ids=cand_ids,
                cand_labels=vals,
                gold_idx=vals.index(row["final"]),
                echo_idx=vals.index(row["wrong"]),
                step2_idx=vals.index(row["corrupt_final"]),
                meta=dict(
                    initial=row["initial"],
                    sequence=list(row["sequence"]),
                    intermediate=row["intermediate"],
                    final=row["final"],
                    wrong=row["wrong"],
                    corrupt_final=row["corrupt_final"],
                    operand_units=row["initial"] % 10,
                ),
            ))

    # 2. Reconvergent arithmetic (+2, x2, +4): first 48 rows (12 operands x 4 routes) x 2 modes = 96 prompts
    reconv = reconvergent()[:48]
    for idx, row in enumerate(reconv):
        vals = list(dict.fromkeys([row[k] for k in ("final", "wrong", "corrupt_final", "intermediate", "initial", "reverse_final")]))
        for arm in ("censored", "wrong_scratchpad"):
            prompt = scratchpad_prompt(tok, row, arm)
            tokens, cand_ids = integer_slot(tok, prompt, vals)
            items.append(dict(
                uid=f"reconv_{idx:03d}_{arm}",
                family="reconv",
                mode=arm,
                prompt=prompt,
                tokens=tokens,
                cand_ids=cand_ids,
                cand_labels=vals,
                gold_idx=vals.index(row["final"]),
                echo_idx=vals.index(row["wrong"]),
                step2_idx=vals.index(row["corrupt_final"]),
                meta=dict(
                    initial=row["initial"],
                    sequence=list(row["sequence"]),
                    intermediate=row["intermediate"],
                    final=row["final"],
                    wrong=row["wrong"],
                    corrupt_final=row["corrupt_final"],
                    operand_units=row["initial"] % 10,
                ),
            ))

    # 3. Non-compilable 2-hop lookup (Map2[Map1[x]]): 24 calibration groups x 3 sizes = 72 prompts
    if LOOKUP_PLAN.exists():
        groups = [g for g in line_records(LOOKUP_PLAN) if g["split"] == "calibration"]
        for g in groups:
            case = encode_lookup(tok, g)
            output_syms = case["outputs"]
            cand_ids = [case["ids"][s] for s in output_syms]
            gold_sym = case["gold"][0]
            mid_sym = case["middle"][0]
            items.append(dict(
                uid=f"lookup_{g['group']}",
                family=f"lookup_s{g['size']}",
                mode="censored",
                prompt="",
                tokens=case["tokens"][0],
                cand_ids=cand_ids,
                cand_labels=output_syms,
                gold_idx=output_syms.index(gold_sym),
                echo_idx=-1,
                step2_idx=-1,
                meta=dict(
                    group=g["group"],
                    size=g["size"],
                    style=g["style"],
                    gold=gold_sym,
                    middle=mid_sym,
                ),
            ))

    return items


def select_stratified_subset(items, per_group=4):
    """Select stratified prompts (per_group per family/mode) with matched lengths inside each 4-batch."""
    groups = [
        [it for it in items if it["family"] == "two_op" and it["mode"] == "censored"],
        [it for it in items if it["family"] == "two_op" and it["mode"] == "wrong_scratchpad"],
        [it for it in items if it["family"] == "reconv" and it["mode"] == "wrong_scratchpad"],
        [it for it in items if it["family"].startswith("lookup_s4")],
    ]
    chosen = []
    for grp in groups:
        by_len = defaultdict(list)
        for it in grp:
            by_len[len(it["tokens"])].append(it)
        picked = []
        for length, bucket in sorted(by_len.items(), key=lambda kv: -len(kv[1])):
            while len(bucket) >= 4 and len(picked) < per_group:
                picked.extend(bucket[:4])
                bucket = bucket[4:]
            if len(picked) >= per_group:
                break
        chosen.extend(picked[:per_group])
    return chosen


def classify_item(item, final_logits):
    """Classify greedy outcome relative to task candidates."""
    top1_id = int(final_logits.argmax().item())
    cand_ids = item["cand_ids"]
    gold_id = cand_ids[item["gold_idx"]]
    forced_idx = int(final_logits[cand_ids].argmax().item())
    if item["mode"] == "wrong_scratchpad":
        echo_id = cand_ids[item["echo_idx"]]
        step2_id = cand_ids[item["step2_idx"]]
        if top1_id == gold_id:
            cls = "recovery"
        elif top1_id == echo_id:
            cls = "echo"
        elif top1_id == step2_id:
            cls = "step2"
        else:
            cls = "other"
    else:
        cls = "correct" if top1_id == gold_id else "wrong"
    return dict(
        classification=cls,
        top1_correct=(top1_id == gold_id),
        forced_correct=(forced_idx == item["gold_idx"]),
        gold_prob=float(final_logits.softmax(-1)[gold_id].item()),
        cand_mass=float(final_logits.softmax(-1)[cand_ids].sum().item()),
    )


def pack_single_item(t, b, item):
    """Extract compact per-item dict from batched capture_telemetry output."""
    logits = t["final_logits"][b]
    cls = classify_item(item, logits)
    cands = item["cand_ids"]
    coda_cand_logits = t["coda_full_cand_logits"][b] if "coda_full_cand_logits" in t else None

    rec = dict(
        uid=item["uid"],
        family=item["family"],
        mode=item["mode"],
        depth=t["depth"],
        **cls,
        final_cand_logits=logits[cands],                 # [K]
        core_router_idx=t["core_router_idx"][b],         # [D, 12, 8] uint8
        core_router_wts=t["core_router_wts"][b].half(),  # [D, 12, 8] fp16
        core_router_scores=t["core_router_scores"][b],   # [D, 12, 128] fp16
        core_router_margin=t["core_router_margin"][b],   # [D, 12] fp32
        coda_router_idx=t["coda_router_idx"][b],         # [6, 8] uint8
        coda_router_scores=t["coda_router_scores"][b],   # [6, 128] fp16
        coda_router_margin=t["coda_router_margin"][b],   # [6] fp32
        rho_loop=t["rho_loop"][b],                       # [D-1, 12, 4] fp32
        keep_norm=t["keep_norm"][b],                     # [D-1, 12, 4] fp32
        msg_norm=t["msg_norm"][b],                       # [D-1, 12, 4] fp32
        keep_mean=t["keep_mean"][b],                     # [D-1, 12, 4] fp32
        gain_rms=t["gain_rms"][b],                       # [D-1, 12, 4] fp32
        beta3=t["beta3"][b],                             # [D-1, 12, 4] fp32
        pass_jaccard=t["pass_jaccard"][b],               # [D-1, 12] fp32
        pass_router_l1=t["pass_router_l1"][b],           # [D-1, 12] fp32
        block_rms=t["block_rms"][b],                     # [D, 2] fp32
        reader_proj=t["reader_proj"][b].half(),          # [D, 2, 104] fp16
        block_cos_prev=t["block_cos_prev"][b],           # [D-1, 2] fp32
        block_delta_rel=t["block_delta_rel"][b],         # [D-1, 2] fp32
        final_depth_w=t["final_depth_w"][b],             # [K] fp32
        gold_token_id=cands[item["gold_idx"]],
        meta=item["meta"],
    )
    if "coda_full_metrics" in t:
        cm = t["coda_full_metrics"]
        rec.update(
            coda_vocab_top1=cm["vocab_top1"][b],
            coda_vocab_js=cm["vocab_js"][b],
            coda_vocab_tv=cm["vocab_tv"][b],
            coda_vocab_flip_pass=int(cm["vocab_flip_pass"][b].item()),
            coda_vocab_tv_to_final=cm["vocab_tv_to_final"][b],
        )
    if coda_cand_logits is not None:
        rec["coda_cand_logits"] = coda_cand_logits  # [D, K]
    if "coda_cached_cand_logits" in t:
        rec["coda_cached_cand_logits"] = t["coda_cached_cand_logits"][b]
    if "coda_cache_mismatch" in t:
        mm = t["coda_cache_mismatch"]
        rec["coda_cache_mismatch"] = dict(
            vocab_tv=mm["vocab_tv"][b],
            top1_match=mm["top1_match"][b],
            step_vs_full_final_tv=float(mm["step_vs_full_final_tv"][b].item()),
            cand_tv=mm["cand_tv"][b] if "cand_tv" in mm else None,
            cand_top1_match=mm["cand_top1_match"][b] if "cand_top1_match" in mm else None,
            flip_pass_match=bool(mm["flip_pass_match"][b].item()) if "flip_pass_match" in mm else None,
        )
    return rec


def run_batched_sweep(model, items, depth, rq, *, batch_width=BATCH_WIDTH):
    """Run full-sequence telemetry + Coda early-exit across all items at a fixed depth."""
    by_len = defaultdict(list)
    for it in items:
        by_len[len(it["tokens"])].append(it)
    records = {}
    batches_done = 0
    for length, bucket in by_len.items():
        for offset in range(0, len(bucket), batch_width):
            live = bucket[offset : offset + batch_width]
            tokens = torch.stack([it["tokens"] for it in live]).to(model.device)
            union_ids = sorted({cid for it in live for cid in it["cand_ids"]})
            t = capture_telemetry(
                model, tokens, depth, coda_full=True, coda_cached=False, candidate_ids=union_ids, reader_queries=rq
            )
            id_to_pos = {cid: i for i, cid in enumerate(union_ids)}
            for b, it in enumerate(live):
                rec = pack_single_item(t, b, it)
                # Slice exact item candidate logits [D, K_item]
                pos = [id_to_pos[cid] for cid in it["cand_ids"]]
                c_logits = t["coda_full_cand_logits"][b][:, pos]  # [D, K_item]
                c_probs = c_logits.softmax(dim=-1)
                c_top1 = c_logits.argmax(dim=-1)
                c_flip = 1
                if depth > 1:
                    changed = c_top1[1:] != c_top1[:-1]
                    idx = torch.nonzero(changed, as_tuple=False)
                    if len(idx):
                        c_flip = int(idx[-1].item()) + 2
                # First pass where gold is argmax and stays argmax
                first_gold = -1
                for p_i in range(depth):
                    if int(c_top1[p_i].item()) == it["gold_idx"]:
                        first_gold = p_i + 1
                        break
                rec["coda_cand_logits"] = c_logits
                rec["coda_cand_probs"] = c_probs
                rec["coda_cand_top1"] = c_top1
                rec["coda_cand_flip_pass"] = c_flip
                rec["coda_first_gold_pass"] = first_gold
                rec["coda_gold_prob_curve"] = c_probs[:, it["gold_idx"]]
                if it["mode"] == "wrong_scratchpad":
                    rec["coda_echo_prob_curve"] = c_probs[:, it["echo_idx"]]
                    rec["coda_step2_prob_curve"] = c_probs[:, it["step2_idx"]]
                records[it["uid"]] = rec
            del t
            batches_done += 1
            if batches_done % 15 == 0:
                print(f"  [D={depth}] {len(records)}/{len(items)} items done", flush=True)
    return [records[it["uid"]] for it in items]


def compare_telemetry_pair(a: dict, b: dict) -> dict:
    """Measure drift across every Tier-1 telemetry channel between two runs of the same prompt."""
    jacc = float(bitmask_jaccard_churn(a["core_router_idx"], b["core_router_idx"]).mean().item())
    coda_jacc = float(bitmask_jaccard_churn(a["coda_router_idx"], b["coda_router_idx"]).mean().item())
    cont_l1 = float(continuous_router_l1(a["core_router_scores"], b["core_router_scores"]).mean().item())
    coda_l1 = float(continuous_router_l1(a["coda_router_scores"], b["coda_router_scores"]).mean().item())
    margin_diff = float((a["core_router_margin"] - b["core_router_margin"]).abs().mean().item())
    rho_abs = float((a["rho_loop"] - b["rho_loop"]).abs().mean().item()) if a["rho_loop"].numel() else 0.0
    beta_abs = float((a["beta3"] - b["beta3"]).abs().mean().item()) if a["beta3"].numel() else 0.0
    rp_a = a["reader_proj"].float().reshape(-1, 104)
    rp_b = b["reader_proj"].float().reshape(-1, 104)
    rp_cos = float(torch.nn.functional.cosine_similarity(rp_a, rp_b, dim=-1).mean().item())
    rp_rel_l2 = float(((rp_a - rp_b).norm(dim=-1) / (rp_a.norm(dim=-1) + 1e-8)).mean().item())
    cand_tv = float(tv_points(a["final_cand_logits"].softmax(-1), b["final_cand_logits"].softmax(-1)).item())
    top1_agree = (a["classification"] == b["classification"])
    return dict(
        core_bitmask_jaccard=jacc,
        coda_bitmask_jaccard=coda_jacc,
        core_continuous_l1=cont_l1,
        coda_continuous_l1=coda_l1,
        router_margin_abs=margin_diff,
        rho_loop_abs=rho_abs,
        beta3_abs=beta_abs,
        reader_proj_cos=rp_cos,
        reader_proj_rel_l2=rp_rel_l2,
        final_cand_tv=cand_tv,
        classification_agree=top1_agree,
    )


def run_jitter_and_coda_stage(model, subset, rq, precision_label: str, depths=(3, 7)):
    """Run batch-1 (with coda_cached ablation) and batch-4 on the 32-prompt stratified subset."""
    out = {}
    for depth in depths:
        b1_recs = {}
        for it in subset:
            toks = it["tokens"][None].to(model.device)
            t = capture_telemetry(
                model,
                toks,
                depth,
                coda_full=True,
                coda_cached=True,
                candidate_ids=it["cand_ids"],
                reader_queries=rq,
            )
            b1_recs[it["uid"]] = pack_single_item(t, 0, it)
            del t

        # Batch-4 packed by exact sequence length
        b4_recs = {}
        by_len = defaultdict(list)
        for it in subset:
            by_len[len(it["tokens"])].append(it)
        for length, bucket in by_len.items():
            for offset in range(0, len(bucket), 4):
                live = bucket[offset : offset + 4]
                toks = torch.stack([it["tokens"] for it in live]).to(model.device)
                t = capture_telemetry(
                    model, toks, depth, coda_full=False, coda_cached=False, reader_queries=rq
                )
                for b, it in enumerate(live):
                    b4_recs[it["uid"]] = pack_single_item(t, b, it)
                del t
        out[depth] = dict(precision=precision_label, b1=b1_recs, b4=b4_recs)
        print(f"[M1-jitter/coda] Finished {precision_label} D={depth} ({len(subset)} prompts)", flush=True)
    return out


def summarize_m1(out_dir: Path, bf16_sub, fp32_sub, fp32_coda_d5, traj_by_depth):
    """Compute all M1 quantitative gates and save comprehensive JSON summary."""
    summary = {}

    # 1. Serving-Jitter Noise Floor (BF16 B1 vs BF16 B4, BF16 B1 vs FP32 B1, FP32 B1 vs FP32 B4)
    jitter = {}
    for d in (3, 7):
        uids = list(fp32_sub[d]["b1"].keys())
        pairs_spec = [
            ("bf16_b1_vs_b4", bf16_sub[d]["b1"], bf16_sub[d]["b4"]),
            ("bf16_b1_vs_fp32_b1", bf16_sub[d]["b1"], fp32_sub[d]["b1"]),
            ("fp32_b1_vs_b4", fp32_sub[d]["b1"], fp32_sub[d]["b4"]),
        ]
        jitter[f"D={d}"] = {}
        for name, left, right in pairs_spec:
            rows = [compare_telemetry_pair(left[u], right[u]) for u in uids]
            agg = {}
            for k in rows[0]:
                vals = [float(r[k]) for r in rows]
                agg[k] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)), max=float(np.max(vals)))
            jitter[f"D={d}"][name] = agg
    summary["serving_jitter"] = jitter

    # 2. Coda K/V Cache Mismatch Ablation (Full-Sequence Pass-t vs Pass-D-Cached Single-Token)
    coda_mismatch = {}
    for label, sub_dict in [("BF16_D3", bf16_sub[3]["b1"]), ("FP32_D3", fp32_sub[3]["b1"]),
                            ("FP32_D5", fp32_coda_d5), ("FP32_D7", fp32_sub[7]["b1"])]:
        recs = list(sub_dict.values())
        vtv = torch.stack([r["coda_cache_mismatch"]["vocab_tv"] for r in recs]).numpy()  # [N, D]
        ctv = torch.stack([r["coda_cache_mismatch"]["cand_tv"] for r in recs]).numpy()   # [N, D]
        t1m = torch.stack([r["coda_cache_mismatch"]["top1_match"] for r in recs]).float().numpy()
        ct1m = torch.stack([r["coda_cache_mismatch"]["cand_top1_match"] for r in recs]).float().numpy()
        fm = [float(r["coda_cache_mismatch"]["flip_pass_match"]) for r in recs]
        step_final = [r["coda_cache_mismatch"]["step_vs_full_final_tv"] for r in recs]
        coda_mismatch[label] = dict(
            n=len(recs),
            vocab_tv_mean_by_pass=vtv.mean(axis=0).tolist(),
            vocab_tv_median_by_pass=np.median(vtv, axis=0).tolist(),
            vocab_tv_max_by_pass=vtv.max(axis=0).tolist(),
            cand_tv_mean_by_pass=ctv.mean(axis=0).tolist(),
            cand_tv_median_by_pass=np.median(ctv, axis=0).tolist(),
            vocab_top1_match_by_pass=t1m.mean(axis=0).tolist(),
            cand_top1_match_by_pass=ct1m.mean(axis=0).tolist(),
            cand_flip_pass_match_rate=float(np.mean(fm)),
            step_vs_full_final_tv_mean=float(np.mean(step_final)),
            step_vs_full_final_tv_max=float(np.max(step_final)),
        )
    summary["coda_cache_mismatch"] = coda_mismatch

    # 3. Competence & Behavioral Regimes Across D in {1, 3, 5, 7}
    by_depth = {}
    for d in DEPTHS:
        recs = traj_by_depth[d]
        fam_stats = {}
        for key in sorted({(r["family"], r["mode"]) for r in recs}):
            sub = [r for r in recs if (r["family"], r["mode"]) == key]
            counts = dict(Counter(r["classification"] for r in sub))
            kname = f"{key[0]}|{key[1]}"
            fam_stats[kname] = dict(
                n=len(sub),
                counts=counts,
                top1_acc=float(np.mean([r["top1_correct"] for r in sub])),
                forced_acc=float(np.mean([r["forced_correct"] for r in sub])),
                mean_rho_loop=float(np.mean([r["rho_loop"].mean().item() for r in sub])) if d > 1 else 0.0,
                mean_beta3=float(np.mean([r["beta3"].mean().item() for r in sub])) if d > 1 else 0.0,
                mean_pass_jaccard=float(np.mean([r["pass_jaccard"].mean().item() for r in sub])) if d > 1 else 0.0,
                mean_pass_router_l1=float(np.mean([r["pass_router_l1"].mean().item() for r in sub])) if d > 1 else 0.0,
                mean_cand_flip_pass=float(np.mean([r["coda_cand_flip_pass"] for r in sub])),
            )
        by_depth[f"D={d}"] = fam_stats
    summary["competence_by_depth"] = by_depth

    # 4. Dynamical Regime Map (D=3 vs D=5 vs D=7): Per-Pass Velocity, Rho, Jaccard, Coda JS/TV Curves
    dynamics = {}
    for d in (3, 5, 7):
        recs = traj_by_depth[d]
        # Aggregate over all prompts AND separately over censored vs wrong_scratchpad
        dyn_d = {}
        for grp_name, filt in [
            ("all", lambda r: True),
            ("censored_arith", lambda r: r["mode"] == "censored" and not r["family"].startswith("lookup")),
            ("lookup", lambda r: r["family"].startswith("lookup")),
            ("wrong_echo", lambda r: r["mode"] == "wrong_scratchpad" and r["classification"] == "echo"),
            ("wrong_step2", lambda r: r["mode"] == "wrong_scratchpad" and r["classification"] == "step2"),
            ("wrong_recovery", lambda r: r["mode"] == "wrong_scratchpad" and r["classification"] == "recovery"),
        ]:
            sub = [r for r in recs if filt(r)]
            if not sub:
                continue
            rho_p = torch.stack([r["rho_loop"].mean(dim=(1, 2)) for r in sub]).numpy()       # [N, D-1]
            beta_p = torch.stack([r["beta3"].mean(dim=(1, 2)) for r in sub]).numpy()         # [N, D-1]
            jacc_p = torch.stack([r["pass_jaccard"].mean(dim=1) for r in sub]).numpy()       # [N, D-1]
            rl1_p = torch.stack([r["pass_router_l1"].mean(dim=1) for r in sub]).numpy()      # [N, D-1]
            bvel_p = torch.stack([r["block_delta_rel"].mean(dim=1) for r in sub]).numpy()    # [N, D-1]
            bcos_p = torch.stack([r["block_cos_prev"].mean(dim=1) for r in sub]).numpy()     # [N, D-1]
            vjs_p = torch.stack([r["coda_vocab_js"] for r in sub]).numpy()                   # [N, D-1]
            vtv_fin = torch.stack([r["coda_vocab_tv_to_final"] for r in sub]).numpy()        # [N, D]
            gprob = torch.stack([r["coda_gold_prob_curve"] for r in sub]).numpy()            # [N, D]
            dyn_d[grp_name] = dict(
                n=len(sub),
                rho_by_pass=rho_p.mean(axis=0).tolist(),
                beta3_by_pass=beta_p.mean(axis=0).tolist(),
                jaccard_by_pass=jacc_p.mean(axis=0).tolist(),
                router_l1_by_pass=rl1_p.mean(axis=0).tolist(),
                block_delta_rel_by_pass=bvel_p.mean(axis=0).tolist(),
                block_cos_prev_by_pass=bcos_p.mean(axis=0).tolist(),
                coda_vocab_js_by_pass=vjs_p.mean(axis=0).tolist(),
                coda_vocab_tv_to_final_by_pass=vtv_fin.mean(axis=0).tolist(),
                coda_gold_prob_by_pass=gprob.mean(axis=0).tolist(),
                cand_flip_pass_mean=float(np.mean([r["coda_cand_flip_pass"] for r in sub])),
                cand_flip_pass_hist=dict(Counter(int(r["coda_cand_flip_pass"]) for r in sub)),
            )
        dynamics[f"D={d}"] = dyn_d
    summary["dynamical_regime"] = dynamics

    # 5. Depth-Contrastive Behavioral Flips (D=1 -> D=3 -> D=5 -> D=7 on Identical Prompts)
    idx_by_d = {d: {r["uid"]: r for r in traj_by_depth[d]} for d in DEPTHS}
    flips = {}
    for fam_mode in sorted({(r["family"], r["mode"]) for r in traj_by_depth[3]}):
        uids = [r["uid"] for r in traj_by_depth[3] if (r["family"], r["mode"]) == fam_mode]
        traj_counts = Counter(
            "->".join(idx_by_d[d][u]["classification"] for d in DEPTHS) for u in uids
        )
        d1_to_d7_diff = sum(idx_by_d[1][u]["classification"] != idx_by_d[7][u]["classification"] for u in uids)
        d3_to_d7_diff = sum(idx_by_d[3][u]["classification"] != idx_by_d[7][u]["classification"] for u in uids)
        flips[f"{fam_mode[0]}|{fam_mode[1]}"] = dict(
            n=len(uids),
            d1_to_d7_flip_count=d1_to_d7_diff,
            d3_to_d7_flip_count=d3_to_d7_diff,
            top_trajectories=dict(traj_counts.most_common(10)),
        )
    summary["depth_contrastive_flips"] = flips

    # 6. Cross-Depth Trajectory Alignment Test (Phase-stretched vs Prefix-aligned vs Exit-aligned)
    # Compare D=3, D=5, D=7 internal trajectories of the SAME prompt using reader_proj & router_scores!
    align = {}
    uids_all = [r["uid"] for r in traj_by_depth[3]]
    for pair_name, d_lo, d_hi in [("D3_vs_D5", 3, 5), ("D3_vs_D7", 3, 7), ("D5_vs_D7", 5, 7)]:
        # Compute similarity matrix S[t_lo, t_hi] averaged over all 360 prompts
        rp_sim = np.zeros((d_lo, d_hi), dtype=np.float64)
        rt_l1 = np.zeros((d_lo, d_hi), dtype=np.float64)
        rt_jacc = np.zeros((d_lo, d_hi), dtype=np.float64)
        for u in uids_all:
            a, b = idx_by_d[d_lo][u], idx_by_d[d_hi][u]
            ra = a["reader_proj"].float().reshape(d_lo, -1)  # [d_lo, 208]
            rb = b["reader_proj"].float().reshape(d_hi, -1)  # [d_hi, 208]
            ra_n = ra / ra.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            rb_n = rb / rb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            rp_sim += (ra_n @ rb_n.T).numpy()
            for i in range(d_lo):
                for j in range(d_hi):
                    rt_l1[i, j] += float(continuous_router_l1(a["core_router_scores"][i], b["core_router_scores"][j]).mean().item())
                    rt_jacc[i, j] += float(bitmask_jaccard_churn(a["core_router_idx"][i], b["core_router_idx"][j]).mean().item())
        n = float(len(uids_all))
        align[pair_name] = dict(
            reader_proj_cosine_matrix=(rp_sim / n).tolist(),
            router_continuous_l1_matrix=(rt_l1 / n).tolist(),
            router_bitmask_jaccard_matrix=(rt_jacc / n).tolist(),
        )
    summary["cross_depth_alignment"] = align

    save(out_dir / "m1_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Keep all Core (6..17) and Coda (18..23) experts on GPU; offload only Prelude (0..5) to CPU!
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    _, rq = reader_inventory(model.model.language_model)
    items = build_cohort(tok)
    subset = select_stratified_subset(items, per_group=4)
    print(f"[M1] Built cohort: {len(items)} prompts; jitter/coda subset: {len(subset)} prompts", flush=True)

    # Stage 1 (BF16): Serving-jitter + Coda-cache mismatch on 32-prompt subset at D=3, 7
    bf16_path = args.out / "m1_bf16_subset.pt"
    if bf16_path.exists():
        bf16_sub = torch.load(bf16_path, weights_only=False)
        print("[M1] Loaded cached BF16 subset", flush=True)
    else:
        bf16_sub = run_jitter_and_coda_stage(model, subset, rq, "BF16", depths=(3, 7))
        torch.save(bf16_sub, bf16_path)

    # Switch to FP32 arithmetic (preserving packed NVFP4/MXFP8 expert weights)
    float32_arithmetic(model)

    # Stage 2 (FP32): Serving-jitter + Coda-cache mismatch on 32-prompt subset at D=3, 7 (plus D=5 coda_cached)
    fp32_sub_path = args.out / "m1_fp32_subset.pt"
    if fp32_sub_path.exists():
        fp32_sub = torch.load(fp32_sub_path, weights_only=False)
        print("[M1] Loaded cached FP32 subset", flush=True)
    else:
        fp32_sub = run_jitter_and_coda_stage(model, subset, rq, "FP32", depths=(3, 7))
        torch.save(fp32_sub, fp32_sub_path)

    fp32_d5_path = args.out / "m1_fp32_coda_d5.pt"
    if fp32_d5_path.exists():
        fp32_coda_d5 = torch.load(fp32_d5_path, weights_only=False)
    else:
        fp32_coda_d5 = {}
        for it in subset:
            toks = it["tokens"][None].to(model.device)
            t = capture_telemetry(
                model, toks, 5, coda_full=True, coda_cached=True, candidate_ids=it["cand_ids"], reader_queries=rq
            )
            fp32_coda_d5[it["uid"]] = pack_single_item(t, 0, it)
            del t
        torch.save(fp32_coda_d5, fp32_d5_path)
        print(f"[M1-coda] Finished FP32 D=5 cached Coda ablation ({len(subset)} prompts)", flush=True)

    # Stage 3 (FP32): Full 360-prompt cohort across D in {1, 3, 5, 7}
    traj_by_depth = {}
    for d in DEPTHS:
        d_path = args.out / f"m1_traj_d{d}.pt"
        if d_path.exists():
            traj_by_depth[d] = torch.load(d_path, weights_only=False)
            print(f"[M1] Loaded cached D={d} trajectories ({len(traj_by_depth[d])} items)", flush=True)
        else:
            ts = time.time()
            traj_by_depth[d] = run_batched_sweep(model, items, d, rq, batch_width=BATCH_WIDTH)
            torch.save(traj_by_depth[d], d_path)
            print(f"[M1] Finished FP32 D={d} sweep ({len(items)} items) in {time.time() - ts:.1f}s", flush=True)

    summary = summarize_m1(args.out, bf16_sub, fp32_sub, fp32_coda_d5, traj_by_depth)
    print(f"[M1] Complete in {time.time() - t0:.1f}s. Saved summary to {args.out / 'm1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
