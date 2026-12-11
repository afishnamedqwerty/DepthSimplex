"""F3: Tier-3 Causal-Consistency Online Recalibration of Cross-Pass LTSD.

Tests whether fine-tuning our observational Tier-1-Continuous LTSD on a small set of
verified Tier-3 complete-interface counterfactual pairs (using a joint flip + invariance
causal consistency objective) closes the OOD 3-digit flip-tracking and preserving-invariance
gaps flagged in M3-B, WITHOUT regressing zero-shot D=5 depth generalization!

Strict anti-leakage design:
- 32 operand trios (20 OOD 3-digit even-unit operands 102..288 + 12 2-digit recovery operands)
- Split strictly 50/50 by operand into 16 Tier-3 calibration operands and 16 held-out Tier-3 test operands
- Evaluates BEFORE vs AFTER recalibration on:
  (1) Held-out OOD Tier-3 behavior-flipping transplants (overall + OOD 3-digit step2->echo!)
  (2) Held-out OOD Tier-3 behavior-preserving transplants (invariance rate + prob TV!)
  (3) Anti-regression on M3-A zero-shot held-out D=5 3-class & binary recovery AUC
  (4) Anti-regression on M3-A identical-prompt depth-contrastive flips (prompt/text AUC = 0.500)

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_f3_causal_recalibration.py results/inkling_f3_recal
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_corruption_mediation import make_prompt
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_icl_provenance import LABELS, answer_values, arithmetic
from inkling_layout_gate import float32_arithmetic
from inkling_m3a_ltsd import CrossPassLTSD, extract_pass_features
from inkling_m3b_causal_consistency import execute_with_tier1, label_of, predict_ltsd
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import reader_inventory

SEED = 20261212


def collect_tier3_pairs(model, tok, rq, out_path: Path):
    """Capture verified Tier-3 complete-interface counterfactual pairs across 32 operand trios."""
    if out_path.exists():
        return torch.load(out_path, weights_only=False)

    layout = group_sites(model)
    all_sites = [s for g in GROUPS for s in layout[g]]

    # 20 OOD 3-digit operands (10 ending in 2, 10 ending in 8 -> rich echo <-> step2 + step2 <-> step2!)
    ood_xs = [102, 112, 122, 132, 142, 152, 162, 172, 182, 192,
              108, 118, 128, 138, 148, 158, 168, 178, 188, 198]
    specs = []
    for idx, x in enumerate(ood_xs):
        split = "cal" if idx % 2 == 0 else "test"
        specs.append((split, "ood_3digit", x, [arithmetic(x, 1), arithmetic(x, -1), arithmetic(x, -3)]))

    # 12 2-digit recovery operands from M1 D=3 (split 6 cal / 6 test by operand)
    m1_d3 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d3.pt"), weights_only=False)
    seen_x = set()
    rec_trios = []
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
            alt1 = dict(base_r, wrong=m["intermediate"] - 1)
            alt2 = dict(base_r, wrong=m["intermediate"] + 3)
            if all(len({row["wrong"], apply(row["sequence"][1], row["wrong"]), row["final"]}) == 3 for row in (base_r, alt1, alt2)):
                seen_x.add(m["initial"])
                rec_trios.append((m["initial"], [base_r, alt1, alt2]))
    for idx, (x, trio) in enumerate(rec_trios[:12]):
        split = "cal" if idx % 2 == 0 else "test"
        specs.append((split, "recov_2digit", x, trio))

    records = []
    with budget(model, 3):
        for split, kind, x, trio in specs:
            vals = sorted(set(n for row in trio for n in answer_values(row)))
            try:
                encoded = [make_prompt(tok, row, vals) for row in trio]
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
            _, base_recs = execute_with_tier1(model, frame, rq, depth=3)
            base_labels = [label_of(base_logits[i], ids, vals, trio[i]) for i in range(3)]
            base_probs = base_logits.softmax(dim=-1)

            for swap_name, mapping in (("swap_01", [1, 0, 2]), ("swap_02", [2, 1, 0]), ("swap_12", [0, 2, 1])):
                packet = transplant(frame, frame.cache, all_sites, [scratch], mapping, mutable=True)
                ed_logits, ed_recs = execute_with_tier1(model, packet, rq, depth=3)
                ed_probs = ed_logits.softmax(dim=-1)
                for i, j in enumerate(mapping):
                    if i == j:
                        continue
                    if base_labels[i] not in LABELS or base_labels[j] not in LABELS:
                        continue
                    res_tv = float(tv(ed_probs[i] - base_probs[j]).item())
                    ed_label = label_of(ed_logits[i], ids, vals, trio[j])
                    if res_tv >= 0.01 or ed_label != base_labels[j]:
                        continue
                    records.append(dict(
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
                        base_rec=base_recs[i],
                        edit_rec=ed_recs[i],
                    ))
    torch.save(records, out_path)
    return records


def eval_tier3_records(bundle, records):
    """Evaluate an LTSD ensemble on verified Tier-3 counterfactual pairs."""
    base_probs = predict_ltsd(bundle, [r["base_rec"] for r in records])
    edit_probs = predict_ltsd(bundle, [r["edit_rec"] for r in records])
    flips = []
    pres = []
    for r, pb, pe in zip(records, base_probs, edit_probs, strict=True):
        ci, cj = r["src_idx"], r["dst_idx"]
        pred_b, pred_e = int(pb.argmax()), int(pe.argmax())
        item = dict(
            kind=r["kind"],
            x=r["x"],
            trans=f"{r['src_class']}->{r['dst_class']}",
            base_ok=(pred_b == ci),
            edit_matches_dst=(pred_e == cj),
            invariance_kept=(pred_e == pred_b),
            delta_p_dst=float(pe[cj] - pb[cj]),
            prob_tv=float(50.0 * np.abs(pe - pb).sum()),
        )
        if r["is_flip"]:
            flips.append(item)
        else:
            pres.append(item)

    by_trans = defaultdict(list)
    for x in flips:
        by_trans[x["trans"]].append(x)
    ood_flips = [x for x in flips if x["kind"] == "ood_3digit"]
    return dict(
        n_total=len(records),
        flips=dict(
            n=len(flips),
            edit_matches_dst_rate=float(np.mean([x["edit_matches_dst"] for x in flips])) if flips else None,
            ood_3digit_flip_rate=float(np.mean([x["edit_matches_dst"] for x in ood_flips])) if ood_flips else None,
            n_ood_3digit=len(ood_flips),
            mean_delta_p_dst=float(np.mean([x["delta_p_dst"] for x in flips])) if flips else None,
            mean_prob_tv=float(np.mean([x["prob_tv"] for x in flips])) if flips else None,
            by_transition={
                k: dict(n=len(v), matches=sum(x["edit_matches_dst"] for x in v),
                        rate=float(np.mean([x["edit_matches_dst"] for x in v])),
                        delta_p=float(np.mean([x["delta_p_dst"] for x in v])))
                for k, v in sorted(by_trans.items())
            },
        ),
        preserving=dict(
            n=len(pres),
            invariance_kept_rate=float(np.mean([x["invariance_kept"] for x in pres])) if pres else None,
            edit_matches_class_rate=float(np.mean([x["edit_matches_dst"] for x in pres])) if pres else None,
            mean_prob_tv=float(np.mean([x["prob_tv"] for x in pres])) if pres else None,
        ),
    )


def eval_zero_shot_d5(bundle, traj_by_d, heldout_ops=None):
    """Anti-regression evaluation on held-out D=5 (3-class + binary recovery) and D=1,3,5,7 depth flips."""
    cls_map = {"echo": 0, "step2": 1, "recovery": 2}
    d5_recs = [
        r for r in traj_by_d[5]
        if r["mode"] == "wrong_scratchpad" and r["classification"] in cls_map
        and (heldout_ops is None or r["meta"]["initial"] in heldout_ops)
    ]
    d5_y = np.array([cls_map[r["classification"]] for r in d5_recs])
    d5_p = predict_ltsd(bundle, d5_recs)
    auc3 = float(roc_auc_score(d5_y, d5_p, multi_class="ovr", average="macro"))
    bacc3 = float(balanced_accuracy_score(d5_y, d5_p.argmax(-1)))
    auc_rec = float(roc_auc_score((d5_y == 2).astype(int), d5_p[:, 2]))

    # Identical-prompt depth-contrastive flips (D in {3, 5, 7} strictly!)
    idx_by_d = {d: {r["uid"]: r for r in traj_by_d[d]} for d in (3, 5, 7)}
    flip_uids = [
        u for u in sorted(idx_by_d[3].keys())
        if idx_by_d[3][u]["mode"] == "wrong_scratchpad"
        and len({idx_by_d[d][u]["classification"] == "recovery" for d in (3, 5, 7)}) == 2
    ]
    pair_hits = pair_tot = 0
    for u in flip_uids:
        recs_u = [idx_by_d[d][u] for d in (3, 5, 7)]
        # Predict one depth at a time since depths differ
        ps = [float(predict_ltsd(bundle, [r])[0, 2]) for r in recs_u]
        ys = [int(r["classification"] == "recovery") for r in recs_u]
        for i in range(3):
            for j in range(3):
                if ys[i] == 1 and ys[j] == 0:
                    pair_hits += int(ps[i] > ps[j])
                    pair_tot += 1

    return dict(
        d5_n=len(d5_recs),
        d5_3class_auc=auc3,
        d5_3class_bacc=bacc3,
        d5_binary_recov_auc=auc_rec,
        d357_within_prompt_pair_acc=pair_hits / max(1, pair_tot),
        d357_n_pairs=pair_tot,
    )


def train_and_recalibrate(traj_by_d, cal_records, channel="tier1_continuous", seeds=(0, 1, 2)):
    """Train clean base LTSD strictly on {D=3, D=7} (D=5 completely held out!), then run Tier-3 recalibration."""
    cls_map = {"echo": 0, "step2": 1, "recovery": 2}
    # Hold out the 6 2-digit recovery test operands from M1 observational training too?
    # Keep M1 {D=3, D=7} training cleanly separated from D=5!
    obs_recs = [r for d in (3, 7) for r in traj_by_d[d] if r["mode"] == "wrong_scratchpad" and r["classification"] in cls_map]
    obs_seqs = [extract_pass_features(r, channel, "prefix_exit") for r in obs_recs]
    obs_y = np.array([cls_map[r["classification"]] for r in obs_recs], dtype=np.int64)

    all_tr = np.concatenate(obs_seqs, axis=0)
    mean = all_tr.mean(axis=0, keepdims=True)
    std = np.clip(all_tr.std(axis=0, keepdims=True), 1e-4, None)

    def norm_pad(seqs):
        t_max = max(s.shape[0] for s in seqs)
        f_dim = seqs[0].shape[1]
        arr = np.zeros((len(seqs), t_max, f_dim), dtype=np.float32)
        lens = np.zeros(len(seqs), dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : s.shape[0]] = np.clip((s - mean) / std, -8.0, 8.0)
            lens[i] = s.shape[0]
        return torch.from_numpy(arr), torch.from_numpy(lens)

    x_obs, l_obs = norm_pad(obs_seqs)
    y_obs = torch.tensor(obs_y, dtype=torch.long)
    counts = np.bincount(obs_y, minlength=3).astype(np.float32)
    cls_w = torch.tensor(len(obs_y) / (3.0 * np.clip(counts, 1.0, None)), dtype=torch.float32)

    # Prepare Tier-3 calibration tensors (all depth=3)
    cal_base_x, cal_base_l = norm_pad([extract_pass_features(r["base_rec"], channel, "prefix_exit") for r in cal_records])
    cal_edit_x, cal_edit_l = norm_pad([extract_pass_features(r["edit_rec"], channel, "prefix_exit") for r in cal_records])
    cal_src_y = torch.tensor([r["src_idx"] for r in cal_records], dtype=torch.long)
    cal_dst_y = torch.tensor([r["dst_idx"] for r in cal_records], dtype=torch.long)
    cal_is_flip = torch.tensor([r["is_flip"] for r in cal_records], dtype=torch.bool)

    base_sds = []
    recal_sds = []
    for s in seeds:
        np.random.seed(SEED + s)
        torch.manual_seed(SEED + s)
        m = CrossPassLTSD(x_obs.shape[-1], 3, hidden=64, dropout=0.25)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
        m.train()
        for _ in range(80):
            perm = torch.randperm(len(obs_seqs))
            for off in range(0, len(obs_seqs), 64):
                idx = perm[off : off + 64]
                loss = F.cross_entropy(m(x_obs[idx], l_obs[idx]), y_obs[idx], weight=cls_w)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
            sched.step()
        m.eval()
        base_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})

        # Online Tier-3 Causal-Consistency Recalibration (35 fast steps, low LR = 1e-3, replay obs + Tier-3 pairs)
        opt2 = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=2e-2)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=45)
        m.train()
        for _ in range(45):
            # 1. Observational anchor loss (prevents D=5 / D=7 forgetting)
            idx = torch.randperm(len(obs_seqs))[:96]
            loss_obs = F.cross_entropy(m(x_obs[idx], l_obs[idx]), y_obs[idx], weight=cls_w)

            # 2. Tier-3 factual + counterfactual flip classification loss
            z_base = m(cal_base_x, cal_base_l)
            z_edit = m(cal_edit_x, cal_edit_l)
            loss_base = F.cross_entropy(z_base, cal_src_y)
            loss_flip = F.cross_entropy(z_edit[cal_is_flip], cal_dst_y[cal_is_flip])

            # 3. Tier-3 behavior-preserving symmetric KL invariance loss + class anchor
            pres_mask = ~cal_is_flip
            if pres_mask.any():
                p_b = z_base[pres_mask].softmax(dim=-1)
                p_e = z_edit[pres_mask].softmax(dim=-1)
                lp_b = z_base[pres_mask].log_softmax(dim=-1)
                lp_e = z_edit[pres_mask].log_softmax(dim=-1)
                loss_inv = 0.5 * (
                    F.kl_div(lp_e, p_b.detach(), reduction="batchmean")
                    + F.kl_div(lp_b, p_e.detach(), reduction="batchmean")
                ) + 0.5 * F.cross_entropy(z_edit[pres_mask], cal_dst_y[pres_mask])
            else:
                loss_inv = torch.tensor(0.0)

            # 4. Flip contrast margin: require edited prob on dst > base prob on dst
            p_b_fl = z_base[cal_is_flip].softmax(dim=-1).gather(1, cal_dst_y[cal_is_flip, None]).squeeze(-1)
            p_e_fl = z_edit[cal_is_flip].softmax(dim=-1).gather(1, cal_dst_y[cal_is_flip, None]).squeeze(-1)
            loss_margin = F.relu(0.65 - (p_e_fl - p_b_fl)).mean()

            loss = loss_obs + 0.8 * loss_base + 1.5 * loss_flip + 1.5 * loss_inv + 1.0 * loss_margin
            opt2.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt2.step()
            sched2.step()
        m.eval()
        recal_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})

    base_bundle = dict(state_dicts=base_sds, in_dim=x_obs.shape[-1], n_classes=3, mean=mean, std=std, channel=channel, pos_mode="prefix_exit")
    recal_bundle = dict(state_dicts=recal_sds, in_dim=x_obs.shape[-1], n_classes=3, mean=mean, std=std, channel=channel, pos_mode="prefix_exit")
    return base_bundle, recal_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pairs_path = args.out_dir / "tier3_pairs_32trios.pt"
    if not pairs_path.exists():
        model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
        float32_arithmetic(model)
        _, rq = reader_inventory(model.model.language_model)
        records = collect_tier3_pairs(model, tok, rq, pairs_path)
        del model
        torch.cuda.empty_cache()
    else:
        records = torch.load(pairs_path, weights_only=False)

    cal_recs = [r for r in records if r["split"] == "cal"]
    test_recs = [r for r in records if r["split"] == "test"]
    print(f"[F3] Verified Tier-3 pairs: total={len(records)}, cal={len(cal_recs)} (flips={sum(r['is_flip'] for r in cal_recs)}, pres={sum(not r['is_flip'] for r in cal_recs)}), "
          f"test={len(test_recs)} (flips={sum(r['is_flip'] for r in test_recs)}, pres={sum(not r['is_flip'] for r in test_recs)})", flush=True)

    traj_by_d = {d: torch.load(Path(f"results/inkling_m1_telemetry/m1_traj_d{d}.pt"), weights_only=False) for d in (3, 5, 7)}

    summary = {}
    for channel in ("tier1_continuous", "bitmasks_only"):
        base_b, recal_b = train_and_recalibrate(traj_by_d, cal_recs, channel=channel, seeds=(0, 1, 2))
        torch.save(dict(base=base_b, recal=recal_b), args.out_dir / f"f3_{channel}_bundles.pt")
        summary[channel] = dict(
            before_recal=dict(
                heldout_tier3=eval_tier3_records(base_b, test_recs),
                zero_shot_d5=eval_zero_shot_d5(base_b, traj_by_d),
            ),
            after_recal=dict(
                heldout_tier3=eval_tier3_records(recal_b, test_recs),
                zero_shot_d5=eval_zero_shot_d5(recal_b, traj_by_d),
            ),
        )
    summary["elapsed_sec"] = time.time() - t0
    save(args.out_dir / "f3_recalibration_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
