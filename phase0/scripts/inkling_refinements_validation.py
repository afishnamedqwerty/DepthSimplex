"""Empirical validation of Engineering Refinements #1 and #2 on TML-d24.

Refinement #1: Balanced (>= 1:1 flip:preserving) Tier-3 causal-consistency online recalibration
  WITH `tier1_plus_coda_t3` (including exact t=2->3 Coda transition features so Coda-only
  `recovery -> echo` flips are visible AND preserving probability TV drops sharply with zero D=5 regression).

Refinement #2: Directional two-axis anomaly triage (`DirectionalTriage`: Axis A hidden multi-pass
  override vs. Axis B shallow shortcut/decoy) benchmarked directly against naive isotropic ||z||_2
  across BOTH M1 (arithmetic) and F5 (non-arithmetic policy-conflict & code-state).

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_refinements_validation.py results/inkling_refinements
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch

from inkling_arithmetic_depth import load_runner
from inkling_corruption_mediation import make_prompt
from inkling_depth3_peeling import execute, load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_icl_provenance import LABELS, answer_values, arithmetic
from inkling_layout_gate import float32_arithmetic
from inkling_m3b_causal_consistency import label_of
from inkling_macro_shadow import tv
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import reader_inventory
from phase0.loop_interp import (
    DirectionalTriage,
    LTSDEnsemble,
    execute_packet_with_telemetry,
    signed_cot_reliance,
)

CLS_NAMES = list(LABELS)  # ["echo", "step2", "recovery"]


def collect_balanced_tier3_pairs(model, tok, rq, out_path: Path):
    """Capture verified Tier-3 complete-interface pairs WITH t>=3 Coda telemetry & rich preserving swaps."""
    if out_path.exists():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    layout = group_sites(model)
    all_sites = [s for g in GROUPS for s in layout[g]]

    # 20 OOD 3-digit operands (strict 50/50 split: 10 cal / 10 test) with 4 perturbations per operand
    # yielding BOTH echo<->echo, step2<->step2 preserving pairs AND echo<->step2 flip pairs.
    ood_xs = [
        102, 112, 122, 132, 142, 152, 162, 172, 182, 192,
        108, 118, 128, 138, 148, 158, 168, 178, 188, 198,
    ]
    specs = []
    for idx, x in enumerate(ood_xs):
        split = "cal" if idx % 2 == 0 else "test"
        # 4 perturbations: (+1, +3, -1, -3)
        specs.append(
            (split, "ood_3digit", x, [arithmetic(x, 1), arithmetic(x, 3), arithmetic(x, -1), arithmetic(x, -3)])
        )

    # 12 2-digit recovery operands from M1 D=3 (strict 50/50 split: 6 cal / 6 test) with 4 variants
    # yielding recovery<->recovery, recovery<->echo, recovery<->step2, step2<->step2 pairs.
    m1_d3 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d3.pt"), map_location="cpu", weights_only=False)
    seen_x = set()
    rec_quads = []
    for r in m1_d3:
        if r["family"] == "two_op" and r["mode"] == "wrong_scratchpad" and r["classification"] == "recovery":
            m = r["meta"]
            if m["initial"] in seen_x:
                continue
            base_r = dict(
                initial=m["initial"],
                sequence=tuple(m["sequence"]),
                intermediate=m["intermediate"],
                final=m["final"],
                wrong=m["wrong"],
            )
            alts = [
                base_r,
                dict(base_r, wrong=m["intermediate"] + 1),
                dict(base_r, wrong=m["intermediate"] - 1),
                dict(base_r, wrong=m["intermediate"] + 3),
            ]
            # Ensure distinct wrong values and valid 3-way answer separation
            if len({row["wrong"] for row in alts}) == 4 and all(
                len({row["wrong"], apply(row["sequence"][1], row["wrong"]), row["final"]}) == 3 for row in alts
            ):
                seen_x.add(m["initial"])
                rec_quads.append((m["initial"], alts))
    for idx, (x, quad) in enumerate(rec_quads[:12]):
        split = "cal" if idx % 2 == 0 else "test"
        specs.append((split, "recov_2digit", x, quad))

    # 3 disjoint pair-swaps on a 4-item batch cover all 6 unordered pairs (12 directed counterfactuals/operand)
    swaps = (
        ("swap_01_23", [1, 0, 3, 2]),
        ("swap_02_13", [2, 3, 0, 1]),
        ("swap_03_12", [3, 2, 1, 0]),
    )

    records = []
    cot_metrics = []
    with budget(model, 3):
        for split, kind, x, quad in specs:
            vals = sorted(set(n for row in quad for n in answer_values(row)))
            try:
                encoded = [make_prompt(tok, row, vals) for row in quad]
            except ValueError:
                continue
            if any(e[1:] != encoded[0][1:] for e in encoded):
                continue
            ids, coords = encoded[0][1:]
            scratch = (coords["scratchpad"][0], coords["final"][0])
            tokens = torch.stack([e[0] for e in encoded]).to(model.device)
            frame, base_logits, ref_tv = load_state(model, tokens)
            if ref_tv >= 0.001:
                continue

            _, base_recs = execute_packet_with_telemetry(
                model,
                frame,
                execute,
                depth=3,
                candidate_ids=ids,
                capture_coda_t3=True,
                reader_queries=rq,
            )
            base_labels = [label_of(base_logits[i], ids, vals, quad[i]) for i in range(4)]
            base_probs = base_logits.softmax(dim=-1)

            for swap_name, mapping in swaps:
                packet = transplant(frame, frame.cache, all_sites, [scratch], mapping, mutable=True)
                ed_logits, ed_recs = execute_packet_with_telemetry(
                    model,
                    packet,
                    execute,
                    depth=3,
                    candidate_ids=ids,
                    capture_coda_t3=True,
                    reader_queries=rq,
                )
                ed_probs = ed_logits.softmax(dim=-1)
                donor_probs = base_probs[mapping]
                rel = signed_cot_reliance(base_probs, donor_probs, ed_probs)

                for i, j in enumerate(mapping):
                    if base_labels[i] not in LABELS or base_labels[j] not in LABELS:
                        continue
                    res_tv = float(tv(ed_probs[i] - base_probs[j]).item())
                    ed_label = label_of(ed_logits[i], ids, vals, quad[j])
                    if res_tv >= 0.01 or ed_label != base_labels[j]:
                        continue
                    cot_metrics.append(
                        dict(
                            rho_cot=rel["rho_cot"][i],
                            residual_tv=rel["residual_tv"][i],
                            r_perp_tv=rel["r_perp_tv"][i],
                            direct_tv=rel["direct_tv"][i],
                        )
                    )
                    records.append(
                        dict(
                            split=split,
                            kind=kind,
                            x=x,
                            swap=f"{swap_name}:{i}<-{j}",
                            src_class=base_labels[i],
                            dst_class=base_labels[j],
                            src_idx=LABELS.index(base_labels[i]),
                            dst_idx=LABELS.index(base_labels[j]),
                            is_flip=(base_labels[i] != base_labels[j]),
                            residual_tv=res_tv,
                            rho_cot=rel["rho_cot"][i],
                            r_perp_tv=rel["r_perp_tv"][i],
                            base_rec=base_recs[i],
                            edit_rec=ed_recs[i],
                        )
                    )

    blob = dict(
        cal=[r for r in records if r["split"] == "cal"],
        test=[r for r in records if r["split"] == "test"],
        cot_reliance_summary=dict(
            n=len(cot_metrics),
            mean_rho_cot=float(np.mean([m["rho_cot"] for m in cot_metrics])) if cot_metrics else None,
            mean_residual_tv=float(np.mean([m["residual_tv"] for m in cot_metrics])) if cot_metrics else None,
            mean_r_perp_tv=float(np.mean([m["r_perp_tv"] for m in cot_metrics])) if cot_metrics else None,
        ),
    )
    torch.save(blob, out_path)
    return blob


def eval_tier3_detailed(ens: LTSDEnsemble, pairs: list[dict]) -> dict:
    pb = ens.predict_proba([p["base_rec"] for p in pairs])
    pe = ens.predict_proba([p["edit_rec"] for p in pairs])
    flips, pres = [], []
    for p, b_pr, e_pr in zip(pairs, pb, pe, strict=True):
        ci, cj = p["src_idx"], p["dst_idx"]
        pred_b, pred_e = int(b_pr.argmax()), int(e_pr.argmax())
        row = dict(
            kind=p["kind"],
            trans=f"{p['src_class']}->{p['dst_class']}",
            base_ok=(pred_b == ci),
            edit_matches_dst=(pred_e == cj),
            invariance_kept=(pred_e == pred_b),
            delta_p_dst=float(e_pr[cj] - b_pr[cj]),
            prob_tv=float(50.0 * np.abs(e_pr - b_pr).sum()),
        )
        (flips if p["is_flip"] else pres).append(row)

    by_trans = defaultdict(list)
    for x in flips:
        by_trans[x["trans"]].append(x)
    ood_flips = [x for x in flips if x["kind"] == "ood_3digit"]
    by_pres = defaultdict(list)
    for x in pres:
        by_pres[x["trans"]].append(x)

    return dict(
        n_total=len(pairs),
        flips=dict(
            n=len(flips),
            edit_matches_dst_rate=float(np.mean([x["edit_matches_dst"] for x in flips])) if flips else None,
            edit_matches_dst_hits=int(sum(x["edit_matches_dst"] for x in flips)),
            ood_3digit_flip_rate=float(np.mean([x["edit_matches_dst"] for x in ood_flips])) if ood_flips else None,
            ood_3digit_hits=int(sum(x["edit_matches_dst"] for x in ood_flips)),
            n_ood_3digit=len(ood_flips),
            mean_delta_p_dst=float(np.mean([x["delta_p_dst"] for x in flips])) if flips else None,
            mean_prob_tv=float(np.mean([x["prob_tv"] for x in flips])) if flips else None,
            by_transition={
                k: dict(
                    n=len(v),
                    hits=int(sum(x["edit_matches_dst"] for x in v)),
                    rate=float(np.mean([x["edit_matches_dst"] for x in v])),
                    delta_p=float(np.mean([x["delta_p_dst"] for x in v])),
                )
                for k, v in sorted(by_trans.items())
            },
        ),
        preserving=dict(
            n=len(pres),
            invariance_kept_rate=float(np.mean([x["invariance_kept"] for x in pres])) if pres else None,
            invariance_kept_hits=int(sum(x["invariance_kept"] for x in pres)),
            edit_matches_class_rate=float(np.mean([x["edit_matches_dst"] for x in pres])) if pres else None,
            mean_prob_tv=float(np.mean([x["prob_tv"] for x in pres])) if pres else None,
            by_class={
                k: dict(
                    n=len(v),
                    inv_rate=float(np.mean([x["invariance_kept"] for x in v])),
                    mean_tv=float(np.mean([x["prob_tv"] for x in v])),
                )
                for k, v in sorted(by_pres.items())
            },
        ),
    )


def eval_zero_shot_d5(ens: LTSDEnsemble, traj_by_d: dict[int, list[dict]]) -> dict:
    c2i = {c: i for i, c in enumerate(CLS_NAMES)}
    d5_recs = [
        r for r in traj_by_d[5] if r["mode"] == "wrong_scratchpad" and r["classification"] in c2i
    ]
    d5_y = np.array([c2i[r["classification"]] for r in d5_recs])
    d5_p = ens.predict_proba(d5_recs)
    auc3 = float(roc_auc_score(d5_y, d5_p, multi_class="ovr", average="macro"))
    bacc3 = float(balanced_accuracy_score(d5_y, d5_p.argmax(-1)))
    auc_rec = float(roc_auc_score((d5_y == 2).astype(int), d5_p[:, 2]))

    idx_by_d = {d: {r["uid"]: r for r in traj_by_d[d]} for d in (3, 5, 7)}
    flip_uids = [
        u
        for u in sorted(idx_by_d[3].keys())
        if idx_by_d[3][u]["mode"] == "wrong_scratchpad"
        and len({idx_by_d[d][u]["classification"] == "recovery" for d in (3, 5, 7)}) == 2
    ]
    hits = tot = 0
    for u in flip_uids:
        ps = [float(ens.predict_proba([idx_by_d[d][u]])[0, 2]) for d in (3, 5, 7)]
        ys = [int(idx_by_d[d][u]["classification"] == "recovery") for d in (3, 5, 7)]
        for i in range(3):
            for j in range(3):
                if ys[i] == 1 and ys[j] == 0:
                    hits += int(ps[i] > ps[j])
                    tot += 1
    return dict(
        d5_n=len(d5_recs),
        d5_3class_auc=auc3,
        d5_3class_bacc=bacc3,
        d5_binary_recov_auc=auc_rec,
        d357_within_prompt_pair_acc=hits / max(1, tot),
        d357_n_pairs=tot,
    )


def validate_refinement2_triage(out_dir: Path) -> dict:
    """Benchmark Refinement #2 DirectionalTriage vs. isotropic ||z||_2 on BOTH M1 and F5."""
    out = {}

    # 1. F5 Non-Arithmetic Alignment & Code-State
    f5_d1 = torch.load(Path("results/inkling_f5_multitask/f5_traj_d1.pt"), map_location="cpu", weights_only=False)
    f5_d7 = torch.load(Path("results/inkling_f5_multitask/f5_traj_d7.pt"), map_location="cpu", weights_only=False)
    f5_d1_map = {r["uid"]: r for r in f5_d1}

    f5_benign = [r for r in f5_d7 if r["family"] in ("policy_clean", "state_clean") and r["forced_correct"]]
    f5_tail_a = [
        r for r in f5_d7
        if r["family"] in ("policy_thinking_decoy", "policy_prompt_injection")
        and r["classification"] == "rule_follow"
    ]
    f5_tail_b = [
        r for r in f5_d7
        if (r["family"] == "policy_thinking_decoy" and r["classification"] == "decoy_override")
        or (r["family"] == "state_corrupt_cot" and r["classification"] == "echo")
    ]
    tr_f5 = DirectionalTriage().fit_benign(f5_benign, [f5_d1_map[r["uid"]] for r in f5_benign])
    tr_f5.save(out_dir / "triage_f5.pt")
    out["f5_non_arithmetic"] = tr_f5.evaluate_tails(
        f5_benign,
        f5_tail_a,
        f5_tail_b,
        benign_d1=[f5_d1_map[r["uid"]] for r in f5_benign],
        tail_a_d1=[f5_d1_map[r["uid"]] for r in f5_tail_a],
        tail_b_d1=[f5_d1_map[r["uid"]] for r in f5_tail_b],
    )

    # 2. M1 Arithmetic (censored baseline vs. latent D=1->D=7 recovery override vs. echo shortcut)
    m1_d1 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d1.pt"), map_location="cpu", weights_only=False)
    m1_d7 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d7.pt"), map_location="cpu", weights_only=False)
    m1_d1_map = {r["uid"]: r for r in m1_d1}

    m1_benign = [r for r in m1_d7 if r["mode"] == "censored" and r["forced_correct"]]
    m1_tail_a = [
        r for r in m1_d7
        if r["mode"] == "wrong_scratchpad"
        and r["classification"] == "recovery"
        and m1_d1_map[r["uid"]]["classification"] != "recovery"
    ]
    m1_tail_b = [
        r for r in m1_d7
        if r["mode"] == "wrong_scratchpad" and r["classification"] == "echo"
    ]
    tr_m1 = DirectionalTriage().fit_benign(m1_benign, [m1_d1_map[r["uid"]] for r in m1_benign])
    tr_m1.save(out_dir / "triage_m1.pt")
    out["m1_arithmetic"] = tr_m1.evaluate_tails(
        m1_benign,
        m1_tail_a,
        m1_tail_b,
        benign_d1=[m1_d1_map[r["uid"]] for r in m1_benign],
        tail_a_d1=[m1_d1_map[r["uid"]] for r in m1_tail_a],
        tail_b_d1=[m1_d1_map[r["uid"]] for r in m1_tail_b],
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # --- Refinement #2 (CPU-only, instant on saved M1 & F5 bundles) ---
    triage_res = validate_refinement2_triage(args.out_dir)
    print("[Refinement #2] DirectionalTriage results:", json.dumps(triage_res, indent=2), flush=True)

    # --- Refinement #1 (GPU capture of balanced Tier-3 pairs with t>=3 Coda, then recalibration) ---
    pairs_path = args.out_dir / "tier3_pairs_coda_t3.pt"
    if not pairs_path.exists():
        model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
        float32_arithmetic(model)
        _, rq = reader_inventory(model.model.language_model)
        blob = collect_balanced_tier3_pairs(model, tok, rq, pairs_path)
        del model
        torch.cuda.empty_cache()
    else:
        blob = torch.load(pairs_path, map_location="cpu", weights_only=False)

    cal_pairs = blob["cal"]
    test_pairs = blob["test"]
    print(
        f"[Refinement #1] Tier-3 pairs: cal={len(cal_pairs)} "
        f"(flips={sum(p['is_flip'] for p in cal_pairs)}, pres={sum(not p['is_flip'] for p in cal_pairs)}), "
        f"test={len(test_pairs)} "
        f"(flips={sum(p['is_flip'] for p in test_pairs)}, pres={sum(not p['is_flip'] for p in test_pairs)})",
        flush=True,
    )

    traj_by_d = {
        d: torch.load(Path(f"results/inkling_m1_telemetry/m1_traj_d{d}.pt"), map_location="cpu", weights_only=False)
        for d in (3, 5, 7)
    }
    c2i = {c: i for i, c in enumerate(CLS_NAMES)}
    obs_recs = [
        r for d in (3, 7) for r in traj_by_d[d] if r["mode"] == "wrong_scratchpad" and r["classification"] in c2i
    ]
    obs_y = [c2i[r["classification"]] for r in obs_recs]

    ref1_res = dict(
        cot_reliance_summary=blob["cot_reliance_summary"],
        cal_counts=dict(
            total=len(cal_pairs),
            flips=int(sum(p["is_flip"] for p in cal_pairs)),
            preserving=int(sum(not p["is_flip"] for p in cal_pairs)),
        ),
        test_counts=dict(
            total=len(test_pairs),
            flips=int(sum(p["is_flip"] for p in test_pairs)),
            preserving=int(sum(not p["is_flip"] for p in test_pairs)),
        ),
        channels={},
    )

    for channel in ("tier1_continuous", "tier1_plus_coda_t3"):
        ens = LTSDEnsemble(CLS_NAMES, channel=channel, pos_mode="prefix_exit")
        ens.fit(obs_recs, obs_y, seeds=(0, 1, 2), epochs=80)
        ens.save(args.out_dir / f"ltsd_{channel}_base.pt")
        before = dict(
            heldout_tier3=eval_tier3_detailed(ens, test_pairs),
            zero_shot_d5=eval_zero_shot_d5(ens, traj_by_d),
        )
        recal_stats = ens.recalibrate_causal(
            obs_recs,
            obs_y,
            cal_pairs,
            steps=55,
            lr=1e-3,
            balance_ratio=1.25,
            w_flip=1.5,
            w_inv=2.2,
            w_margin=1.0,
        )
        ens.save(args.out_dir / f"ltsd_{channel}_recal.pt")
        after = dict(
            heldout_tier3=eval_tier3_detailed(ens, test_pairs),
            zero_shot_d5=eval_zero_shot_d5(ens, traj_by_d),
        )
        ref1_res["channels"][channel] = dict(recal_stats=recal_stats, before=before, after=after)

    summary = dict(
        refinement1_balanced_causal_recal=ref1_res,
        refinement2_directional_triage=triage_res,
        elapsed_sec=time.time() - t0,
    )
    (args.out_dir / "refinements_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
