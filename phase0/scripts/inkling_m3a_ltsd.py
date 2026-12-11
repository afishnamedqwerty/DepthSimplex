"""M3-A: Anti-Shortcut Cross-Depth Loop-Trajectory Semantic Decoder (LTSD) Benchmark.

Directly leverages M1's empirical discoveries:
1. Tests positional encodings: prefix+refinement (t, D-t) vs phase-stretched (t/D) vs dual (t, D-t, t/D).
2. Ablates telemetry channels: Tier-1 continuous (zero Coda), raw bitmasks only, Coda-only,
   Tier-1 + Coda (t>=3 only), Tier-1 + full Coda, and static single-pass (t=D) baselines.
3. Enforces strict anti-shortcut gates:
   - Benchmark 1 (Identical-Prompt Depth-Contrastive): exact 0.500 prompt/text AUC by construction!
   - Benchmark 2 (Operand-Group-Held-Out Wrong-Scratchpad Mechanism: echo vs step2 vs recovery):
     explicitly benchmarks against a strong prompt-surface classifier (all digits, operand_units,
     parity, operator sequence, corruption value, decade cross) and tests zero-shot held-out depth D=5
     (trained on {3, 7}) AND extrapolation to D=7 (trained on {3, 5}).
   - Benchmark 3 (Non-Compilable 2-Hop Lookup Correct vs Wrong across depths {3, 5, 7}).
   - Benchmark 4 (BF16 Serving-Jitter Robustness): evaluates FP32-trained LTSD on BF16 B1 and BF16 B4.

Run from phase0:
    .venv/bin/python scripts/inkling_m3a_ltsd.py results/inkling_m1_telemetry results/inkling_m3_ltsd
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_native_matching import save

SEED = 20261211


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_pass_features(rec: dict, channel: str, pos_mode: str) -> np.ndarray:
    """Convert one M1 telemetry record into a per-pass feature sequence of shape [D, F]."""
    d = int(rec["depth"])
    # 1. Per-pass reader projections: [D, 2, 104] -> [D, 208]
    rp = rec["reader_proj"].float().reshape(d, -1).numpy()
    # 2. Block RMS: [D, 2]
    brms = rec["block_rms"].float().numpy()
    # 3. Core router summary per pass:
    #    - Continuous: margin [D, 12], top-8 weights stats (mean, std, max) [D, 12*3],
    #      and top-16 PCA/summary of continuous scores? Keep compact 12-layer entropy + max + top-8 sum!
    c_scr = rec["core_router_scores"].float().numpy()  # [D, 12, 128]
    c_p = c_scr / np.clip(c_scr.sum(axis=-1, keepdims=True), 1e-8, None)
    c_ent = -(np.clip(c_p, 1e-8, None) * np.log(np.clip(c_p, 1e-8, None))).sum(axis=-1)  # [D, 12]
    c_max = c_p.max(axis=-1)  # [D, 12]
    c_mrg = rec["core_router_margin"].float().numpy()  # [D, 12]
    # 4. Raw bitmask 128-dim binary indicator averaged over 12 core layers -> [D, 128]
    c_idx = rec["core_router_idx"].long().numpy()  # [D, 12, 8]
    bitmask_hist = np.zeros((d, 128), dtype=np.float32)
    for t in range(d):
        for l in range(12):
            bitmask_hist[t, c_idx[t, l]] += 1.0 / 12.0
    # 5. Cross-loop pass-to-pass dynamics (padded with 0 at t=1):
    #    rho_loop [D-1, 12, 4] -> mean over sites [D-1, 12] + global [D-1, 4]
    #    beta3 [D-1, 12, 4] -> mean over sites [D-1, 12]
    #    pass_jaccard [D-1, 12], pass_router_l1 [D-1, 12]
    #    block_cos_prev [D-1, 2], block_delta_rel [D-1, 2]
    if d > 1:
        rho_l = np.vstack([np.zeros((1, 12), np.float32), rec["rho_loop"].float().mean(dim=-1).numpy()])
        rho_s = np.vstack([np.zeros((1, 4), np.float32), rec["rho_loop"].float().mean(dim=1).numpy()])
        beta_l = np.vstack([np.zeros((1, 12), np.float32), rec["beta3"].float().mean(dim=-1).numpy()])
        jacc_l = np.vstack([np.zeros((1, 12), np.float32), rec["pass_jaccard"].float().numpy()])
        rl1_l = np.vstack([np.zeros((1, 12), np.float32), rec["pass_router_l1"].float().numpy()])
        bcos = np.vstack([np.ones((1, 2), np.float32), rec["block_cos_prev"].float().numpy()])
        bvel = np.vstack([np.zeros((1, 2), np.float32), rec["block_delta_rel"].float().numpy()])
    else:
        rho_l = np.zeros((1, 12), np.float32)
        rho_s = np.zeros((1, 4), np.float32)
        beta_l = np.zeros((1, 12), np.float32)
        jacc_l = np.zeros((1, 12), np.float32)
        rl1_l = np.zeros((1, 12), np.float32)
        bcos = np.ones((1, 2), np.float32)
        bvel = np.zeros((1, 2), np.float32)

    # 6. Coda early-exit curve features (WITHOUT leaking which token is gold! Only label-free dynamics):
    #    vocab_js [D-1], vocab_tv [D-1], vocab_tv_to_final [D], top1_changed [D]
    #    and top-1 prob / entropy from coda_cand_probs (label-free sorted probabilities!)
    if "coda_vocab_js" in rec:
        vjs = np.concatenate([[0.0], rec["coda_vocab_js"].float().numpy()])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        vtv = np.concatenate([[0.0], rec["coda_vocab_tv"].float().numpy()])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        vtv_fin = rec["coda_vocab_tv_to_final"].float().numpy()[:, None] / 100.0
        vt1 = rec["coda_vocab_top1"].long().numpy()
        t1_chg = np.concatenate([[0.0], (vt1[1:] != vt1[:-1]).astype(np.float32)])[:, None] if d > 1 else np.zeros((1, 1), np.float32)
        # Label-free candidate entropy + top1/top2 margin (sorted probabilities, NO gold index!)
        if "coda_cand_probs" in rec:
            cp = np.sort(rec["coda_cand_probs"].float().numpy(), axis=-1)[:, ::-1]
            c_top1 = cp[:, :1]
            c_gap = (cp[:, :1] - cp[:, 1:2]) if cp.shape[1] >= 2 else np.zeros((d, 1), np.float32)
            c_ent_cand = -(np.clip(cp, 1e-8, None) * np.log(np.clip(cp, 1e-8, None))).sum(axis=-1, keepdims=True)
        else:
            c_top1 = np.zeros((d, 1), np.float32)
            c_gap = np.zeros((d, 1), np.float32)
            c_ent_cand = np.zeros((d, 1), np.float32)
        coda_full_feat = np.concatenate([vjs, vtv / 100.0, vtv_fin, t1_chg, c_top1, c_gap, c_ent_cand], axis=-1)
        # Coda t>=3 only (zeroing passes 1 & 2 where M1 proved 25+ TV K/V cache mismatch!)
        coda_t3_feat = coda_full_feat.copy()
        coda_t3_feat[: min(2, d)] = 0.0
    else:
        coda_full_feat = np.zeros((d, 7), np.float32)
        coda_t3_feat = np.zeros((d, 7), np.float32)

    # Positional encodings per pass t in 1..D
    ts = np.arange(1, d + 1, dtype=np.float32)
    t_abs = (ts / 7.0)[:, None]
    d_rem = ((d - ts) / 7.0)[:, None]
    tau = (ts / float(d))[:, None]
    is_entry = (ts == 1).astype(np.float32)[:, None]
    is_exit = (ts == d).astype(np.float32)[:, None]
    if pos_mode == "prefix_exit":
        pos = np.concatenate([t_abs, d_rem, is_entry, is_exit], axis=-1)
    elif pos_mode == "phase":
        pos = np.concatenate([tau, is_entry, is_exit], axis=-1)
    elif pos_mode == "dual":
        pos = np.concatenate([t_abs, d_rem, tau, is_entry, is_exit], axis=-1)
    else:
        pos = np.zeros((d, 1), np.float32)

    # Continuous Tier-1 sketch (ZERO Coda, ZERO binary bitmasks):
    # reader_proj [208] + brms [2] + c_ent [12] + c_max [12] + c_mrg [12] + rho_l [12] + rho_s [4] + beta_l [12] + rl1_l [12] + bcos [2] + bvel [2] = 290 dims
    tier1_cont = np.concatenate([rp, brms, c_ent, c_max, c_mrg, rho_l, rho_s, beta_l, rl1_l, bcos, bvel], axis=-1)
    # Raw binary bitmask + Jaccard churn only: 128 + 12 = 140 dims
    bitmask_only = np.concatenate([bitmask_hist, jacc_l], axis=-1)

    if channel == "tier1_continuous":
        feat = tier1_cont
    elif channel == "bitmasks_only":
        feat = bitmask_only
    elif channel == "coda_only":
        feat = coda_full_feat
    elif channel == "tier1_plus_coda_t3":
        feat = np.concatenate([tier1_cont, coda_t3_feat], axis=-1)
    elif channel == "tier1_plus_coda_full":
        feat = np.concatenate([tier1_cont, coda_full_feat], axis=-1)
    elif channel == "tier1_all_plus_bitmasks":
        feat = np.concatenate([tier1_cont, bitmask_only, coda_t3_feat], axis=-1)
    elif channel == "static_last_pass":
        # Static single-pass decoder (only t = D, zero cross-pass sequence!)
        return np.concatenate([tier1_cont[-1:], pos[-1:]], axis=-1).astype(np.float32)
    else:
        raise ValueError(f"Unknown channel: {channel}")

    return np.concatenate([feat, pos], axis=-1).astype(np.float32)


def prompt_surface_features(rec: dict) -> np.ndarray:
    """Strongest possible prompt-surface feature vector for wrong_scratchpad arithmetic."""
    m = rec["meta"]
    x = int(m["initial"])
    op1, op2 = int(m["sequence"][0]), int(m["sequence"][1])
    w = int(m["wrong"])
    mid = int(m["intermediate"])
    diff = w - mid
    feats = [
        x / 100.0,
        (x // 10) / 10.0,
        (x % 10) / 10.0,
        float(x % 2),
        w / 100.0,
        (w % 10) / 10.0,
        float(w % 2),
        float(diff),
        float((w // 10) != (mid // 10)),  # crosses decade
        float((x % 10) in (0, 2, 4, 6, 8)),  # even operand units (Dec 9 audit!)
    ]
    # One-hot op1 (0,1,2), op2 (0,1,2), operand_units (0..9), written_units (0..9)
    oh_op1 = [float(op1 == k) for k in range(3)]
    oh_op2 = [float(op2 == k) for k in range(3)]
    oh_ou = [float((x % 10) == k) for k in range(10)]
    oh_wu = [float((w % 10) == k) for k in range(10)]
    oh_fam = [float(rec["family"] == "two_op"), float(rec["family"] == "reconv")]
    return np.array(feats + oh_op1 + oh_op2 + oh_ou + oh_wu + oh_fam, dtype=np.float32)


class CrossPassLTSD(nn.Module):
    """Compact depth-invariant Loop-Trajectory Semantic Decoder (GRU + Attentive Pooling)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * hidden),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden, n_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: [B, T_max, F]
        h = self.proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.shape[1])
        # Mask padding for attentive pooling + exact last-pass vector
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        logits_w = self.attn(out).squeeze(-1).masked_fill(~mask, -1e9)
        w = logits_w.softmax(dim=-1).unsqueeze(-1)
        pooled = (out * w).sum(dim=1)
        last_idx = (lengths - 1).clamp_min(0)
        last_h = out[torch.arange(x.shape[0], device=x.device), last_idx]
        return self.head(torch.cat([pooled, last_h], dim=-1))


def fit_and_eval_ltsd(train_seqs, train_y, test_seqs, test_y, n_classes: int, *, seeds=(0, 1, 2), epochs=80):
    """Standardize per-feature on train only, train ensemble over seeds, return probs + metrics."""
    # Fit feature scaler across all non-padded training passes
    all_tr = np.concatenate(train_seqs, axis=0)
    mean = all_tr.mean(axis=0, keepdims=True)
    std = np.clip(all_tr.std(axis=0, keepdims=True), 1e-4, None)

    def norm_pad(seqs):
        t_max = max(s.shape[0] for s in seqs)
        f_dim = seqs[0].shape[1]
        arr = np.zeros((len(seqs), t_max, f_dim), dtype=np.float32)
        lens = np.zeros(len(seqs), dtype=np.int64)
        for i, s in enumerate(seqs):
            ns = np.clip((s - mean) / std, -8.0, 8.0)
            arr[i, : s.shape[0]] = ns
            lens[i] = s.shape[0]
        return torch.from_numpy(arr), torch.from_numpy(lens)

    x_tr, l_tr = norm_pad(train_seqs)
    y_tr = torch.tensor(train_y, dtype=torch.long)
    x_te, l_te = norm_pad(test_seqs)

    # Inverse-frequency class weights for imbalanced classes
    counts = np.bincount(train_y, minlength=n_classes).astype(np.float32)
    weights = len(train_y) / (n_classes * np.clip(counts, 1.0, None))
    w_t = torch.tensor(weights, dtype=torch.float32)

    probs_sum = np.zeros((len(test_seqs), n_classes), dtype=np.float64)
    models = []
    for s in seeds:
        set_seed(SEED + s)
        model = CrossPassLTSD(x_tr.shape[-1], n_classes, hidden=64, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        bs = min(64, len(train_seqs))
        for _ in range(epochs):
            perm = torch.randperm(len(train_seqs))
            for off in range(0, len(train_seqs), bs):
                idx = perm[off : off + bs]
                logits = model(x_tr[idx], l_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx], weight=w_t)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            probs_sum += model(x_te, l_te).softmax(dim=-1).numpy()
        models.append(model)

    probs = probs_sum / len(seeds)
    preds = probs.argmax(axis=-1)
    y_arr = np.asarray(test_y)
    if n_classes == 2:
        auc = float(roc_auc_score(y_arr, probs[:, 1])) if len(set(y_arr)) == 2 else float("nan")
    else:
        present = sorted(set(y_arr))
        if len(present) == n_classes:
            auc = float(roc_auc_score(y_arr, probs, multi_class="ovr", average="macro"))
        else:
            auc = float("nan")
    bacc = float(balanced_accuracy_score(y_arr, preds))
    acc = float((preds == y_arr).mean())
    return dict(auc=auc, bacc=bacc, acc=acc, probs=probs, preds=preds, models=models, mean=mean, std=std)


def eval_prompt_baseline(train_recs, train_y, test_recs, test_y, n_classes: int):
    x_tr = np.stack([prompt_surface_features(r) for r in train_recs])
    x_te = np.stack([prompt_surface_features(r) for r in test_recs])
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(x_tr), train_y)
    probs = clf.predict_proba(sc.transform(x_te))
    preds = probs.argmax(axis=-1)
    y_arr = np.asarray(test_y)
    if n_classes == 2:
        auc = float(roc_auc_score(y_arr, probs[:, 1])) if len(set(y_arr)) == 2 else float("nan")
    else:
        auc = float(roc_auc_score(y_arr, probs, multi_class="ovr", average="macro")) if len(set(y_arr)) == n_classes else float("nan")
    return dict(auc=auc, bacc=float(balanced_accuracy_score(y_arr, preds)), acc=float((preds == y_arr).mean()))


def run_benchmark_1_depth_contrastive(traj_by_d):
    """Benchmark 1: Identical-Prompt Depth-Contrastive Behavioral Flips (Prompt-only AUC == 0.500 EXACTLY!).

    For prompts whose behavior FLIPS across depths (e.g., echo/step2 at D=1/3 -> recovery at D=5/7,
    or wrong at D=1 -> correct at D=3/5/7 on lookup/censored), we evaluate ONLY on prompts that
    have BOTH positive and negative outcomes across depths {1, 3, 5, 7}!
    Every prompt appears with BOTH labels => any prompt-only or text-only baseline is mathematically 0.500 AUC.
    """
    idx_by_d = {d: {r["uid"]: r for r in traj_by_d[d]} for d in (1, 3, 5, 7)}
    all_uids = sorted(idx_by_d[3].keys())

    # Task 1A: Wrong-scratchpad recovery vs non-recovery ONLY on prompts that flip across D in {1,3,5,7}
    ws_flip_uids = [
        u for u in all_uids
        if idx_by_d[3][u]["mode"] == "wrong_scratchpad"
        and len({idx_by_d[d][u]["classification"] == "recovery" for d in (1, 3, 5, 7)}) == 2
    ]
    # Task 1B: Lookup correct vs wrong ONLY on prompts that flip across D in {1,3,5,7}
    lk_flip_uids = [
        u for u in all_uids
        if idx_by_d[3][u]["family"].startswith("lookup")
        and len({idx_by_d[d][u]["top1_correct"] for d in (1, 3, 5, 7)}) == 2
    ]

    results = dict(n_ws_flip_prompts=len(ws_flip_uids), n_lookup_flip_prompts=len(lk_flip_uids))

    for task_name, uids, label_fn in [
        ("ws_recovery_flip_prompts", ws_flip_uids, lambda r: int(r["classification"] == "recovery")),
        ("lookup_correct_flip_prompts", lk_flip_uids, lambda r: int(r["top1_correct"])),
    ]:
        # 4-fold cross-validation grouped by prompt UID (zero prompt overlap between train & test!),
        # AND within-prompt pairwise accuracy (does LTSD score the positive depth higher than negative depth for the SAME prompt?)
        task_res = {}
        for channel, pos_mode in [
            ("tier1_continuous", "prefix_exit"),
            ("tier1_continuous", "phase"),
            ("tier1_continuous", "dual"),
            ("bitmasks_only", "prefix_exit"),
            ("coda_only", "prefix_exit"),
            ("tier1_plus_coda_t3", "prefix_exit"),
            ("tier1_plus_coda_full", "prefix_exit"),
            ("static_last_pass", "prefix_exit"),
        ]:
            oof_probs, oof_y, oof_uid, oof_d = [], [], [], []
            for fold in range(4):
                te_uids = set(uids[fold::4])
                tr_uids = [u for u in uids if u not in te_uids]
                tr_recs = [idx_by_d[d][u] for u in tr_uids for d in (1, 3, 5, 7)]
                te_recs = [idx_by_d[d][u] for u in sorted(te_uids) for d in (1, 3, 5, 7)]
                tr_x = [extract_pass_features(r, channel, pos_mode) for r in tr_recs]
                te_x = [extract_pass_features(r, channel, pos_mode) for r in te_recs]
                tr_y = [label_fn(r) for r in tr_recs]
                te_y = [label_fn(r) for r in te_recs]
                res = fit_and_eval_ltsd(tr_x, tr_y, te_x, te_y, 2, seeds=(0, 1))
                oof_probs.extend(res["probs"][:, 1].tolist())
                oof_y.extend(te_y)
                oof_uid.extend([r["uid"] for r in te_recs])
                oof_d.extend([r["depth"] for r in te_recs])
            auc_all = float(roc_auc_score(oof_y, oof_probs))
            # Strict within-prompt pairwise accuracy across identical prompt at different depths!
            by_u = defaultdict(list)
            for u, y, p, d in zip(oof_uid, oof_y, oof_probs, oof_d):
                by_u[u].append((y, p, d))
            pair_hits = pair_tot = 0
            # Also restrict strictly to D in {3, 5, 7} (excluding D=1 so depth>1 vs depth=1 isn't a trivial shortcut!)
            d37_probs, d37_y = [], []
            d37_hits = d37_tot = 0
            for u, arr in by_u.items():
                pos_p = [p for y, p, d in arr if y == 1]
                neg_p = [p for y, p, d in arr if y == 0]
                for pp in pos_p:
                    for np_ in neg_p:
                        pair_hits += int(pp > np_)
                        pair_tot += 1
                sub37 = [(y, p) for y, p, d in arr if d >= 3]
                if len({y for y, _ in sub37}) == 2:
                    for y, p in sub37:
                        d37_probs.append(p); d37_y.append(y)
                    for pp in [p for y, p in sub37 if y == 1]:
                        for np_ in [p for y, p in sub37 if y == 0]:
                            d37_hits += int(pp > np_)
                            d37_tot += 1
            auc_d37 = float(roc_auc_score(d37_y, d37_probs)) if len(set(d37_y)) == 2 else float("nan")
            task_res[f"{channel}|{pos_mode}"] = dict(
                oof_auc_d1357=auc_all,
                within_prompt_pair_acc_d1357=pair_hits / max(1, pair_tot),
                n_pairs_d1357=pair_tot,
                oof_auc_d357_only=auc_d37,
                within_prompt_pair_acc_d357_only=d37_hits / max(1, d37_tot),
                n_pairs_d357=d37_tot,
            )
        results[task_name] = task_res
    return results


def run_benchmark_2_cross_depth_mechanism(traj_by_d):
    """Benchmark 2: Wrong-Scratchpad 3-Class (echo/step2/recovery) & Binary (recovery vs non-recovery).

    Split strictly by operand group (75% train operands / 25% held-out operands — 4-fold CV over operands!)
    AND zero-shot depth transfer:
      - Interpolate: train on depths {3, 7} -> test zero-shot on held-out operands at held-out depth D=5!
      - Extrapolate: train on depths {3, 5} -> test zero-shot on held-out operands at held-out depth D=7!
    Directly compares against strong prompt-surface logistic baseline!
    """
    cls_map = {"echo": 0, "step2": 1, "recovery": 2}
    ws = {
        d: [r for r in traj_by_d[d] if r["mode"] == "wrong_scratchpad" and r["classification"] in cls_map]
        for d in (3, 5, 7)
    }
    operands = sorted({r["meta"]["initial"] for r in ws[3]})
    folds = [set(operands[f::4]) for f in range(4)]

    results = {}
    for regime_name, train_depths, test_depth in [
        ("zero_shot_D5_from_D37", (3, 7), 5),
        ("extrapolate_D7_from_D35", (3, 5), 7),
    ]:
        # First compute prompt-surface baseline (4-fold operand CV)
        p3_probs, p3_y, pb_probs, pb_y = [], [], [], []
        # Collect fold records
        reg_res = {}
        for task_label, n_cls, y_fn in [
            ("3class_echo_step2_recov", 3, lambda r: cls_map[r["classification"]]),
            ("binary_recov_vs_rest", 2, lambda r: int(r["classification"] == "recovery")),
        ]:
            # Prompt baseline OOF
            pb_oof_p, pb_oof_y = [], []
            for f in range(4):
                te_ops = folds[f]
                tr_recs = [r for d in train_depths for r in ws[d] if r["meta"]["initial"] not in te_ops]
                te_recs = [r for r in ws[test_depth] if r["meta"]["initial"] in te_ops]
                tr_y = [y_fn(r) for r in tr_recs]
                te_y = [y_fn(r) for r in te_recs]
                x_tr = np.stack([prompt_surface_features(r) for r in tr_recs])
                x_te = np.stack([prompt_surface_features(r) for r in te_recs])
                sc = StandardScaler().fit(x_tr)
                clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(sc.transform(x_tr), tr_y)
                pb_oof_p.append(clf.predict_proba(sc.transform(x_te)))
                pb_oof_y.extend(te_y)
            pb_oof_p = np.vstack(pb_oof_p)
            pb_oof_y = np.asarray(pb_oof_y)
            pb_auc = (
                float(roc_auc_score(pb_oof_y, pb_oof_p[:, 1]))
                if n_cls == 2
                else float(roc_auc_score(pb_oof_y, pb_oof_p, multi_class="ovr", average="macro"))
            )
            pb_bacc = float(balanced_accuracy_score(pb_oof_y, pb_oof_p.argmax(axis=-1)))

            task_out = {"prompt_surface_baseline": dict(auc=pb_auc, bacc=pb_bacc, n=len(pb_oof_y))}

            for channel, pos_mode in [
                ("tier1_continuous", "prefix_exit"),
                ("tier1_continuous", "phase"),
                ("tier1_continuous", "dual"),
                ("bitmasks_only", "prefix_exit"),
                ("coda_only", "prefix_exit"),
                ("tier1_plus_coda_t3", "prefix_exit"),
                ("tier1_plus_coda_full", "prefix_exit"),
                ("static_last_pass", "prefix_exit"),
            ]:
                oof_p, oof_y = [], []
                for f in range(4):
                    te_ops = folds[f]
                    tr_recs = [r for d in train_depths for r in ws[d] if r["meta"]["initial"] not in te_ops]
                    te_recs = [r for r in ws[test_depth] if r["meta"]["initial"] in te_ops]
                    tr_x = [extract_pass_features(r, channel, pos_mode) for r in tr_recs]
                    te_x = [extract_pass_features(r, channel, pos_mode) for r in te_recs]
                    tr_y = [y_fn(r) for r in tr_recs]
                    te_y = [y_fn(r) for r in te_recs]
                    res = fit_and_eval_ltsd(tr_x, tr_y, te_x, te_y, n_cls, seeds=(0, 1))
                    oof_p.append(res["probs"])
                    oof_y.extend(te_y)
                oof_p = np.vstack(oof_p)
                oof_y = np.asarray(oof_y)
                auc = (
                    float(roc_auc_score(oof_y, oof_p[:, 1]))
                    if n_cls == 2
                    else float(roc_auc_score(oof_y, oof_p, multi_class="ovr", average="macro"))
                )
                bacc = float(balanced_accuracy_score(oof_y, oof_p.argmax(axis=-1)))
                task_out[f"{channel}|{pos_mode}"] = dict(
                    auc=auc,
                    bacc=bacc,
                    lift_over_prompt=auc - pb_auc,
                )
            reg_res[task_label] = task_out
        results[regime_name] = reg_res
    return results


def run_benchmark_3_lookup_and_bf16_robustness(traj_by_d, bf16_sub, fp32_sub, out_dir: Path):
    """Benchmark 3: Zero-shot D=5 Lookup Correctness + BF16 Serving-Jitter Stability of FP32-trained LTSD."""
    lk = {d: [r for r in traj_by_d[d] if r["family"].startswith("lookup")] for d in (3, 5, 7)}
    groups = sorted({r["uid"] for r in lk[3]})
    folds = [set(groups[f::4]) for f in range(4)]

    lk_res = {}
    for channel, pos_mode in [
        ("tier1_continuous", "prefix_exit"),
        ("bitmasks_only", "prefix_exit"),
        ("coda_only", "prefix_exit"),
        ("tier1_plus_coda_t3", "prefix_exit"),
        ("tier1_plus_coda_full", "prefix_exit"),
        ("static_last_pass", "prefix_exit"),
    ]:
        oof_p, oof_y = [], []
        for f in range(4):
            te_g = folds[f]
            tr_recs = [r for d in (3, 7) for r in lk[d] if r["uid"] not in te_g]
            te_recs = [r for r in lk[5] if r["uid"] in te_g]
            tr_x = [extract_pass_features(r, channel, pos_mode) for r in tr_recs]
            te_x = [extract_pass_features(r, channel, pos_mode) for r in te_recs]
            tr_y = [int(r["top1_correct"]) for r in tr_recs]
            te_y = [int(r["top1_correct"]) for r in te_recs]
            res = fit_and_eval_ltsd(tr_x, tr_y, te_x, te_y, 2, seeds=(0, 1))
            oof_p.extend(res["probs"][:, 1].tolist())
            oof_y.extend(te_y)
        lk_res[f"{channel}|{pos_mode}"] = dict(
            auc_zero_shot_D5=float(roc_auc_score(oof_y, oof_p)),
            bacc_zero_shot_D5=float(balanced_accuracy_score(oof_y, [int(p >= 0.5) for p in oof_p])),
            n=len(oof_y),
        )

    # BF16 serving-jitter stability of FP32-trained 3-class mechanism LTSD (also save trained model for M3-B!)
    cls_map = {"echo": 0, "step2": 1, "recovery": 2}
    tr_recs = [r for d in (3, 5, 7) for r in traj_by_d[d] if r["mode"] == "wrong_scratchpad" and r["classification"] in cls_map]
    tr_y = [cls_map[r["classification"]] for r in tr_recs]
    bf16_stab = {}
    saved_models = {}
    for channel in ("tier1_continuous", "bitmasks_only", "tier1_plus_coda_t3"):
        tr_x = [extract_pass_features(r, channel, "prefix_exit") for r in tr_recs]
        fit = fit_and_eval_ltsd(tr_x, tr_y, tr_x[:8], tr_y[:8], 3, seeds=(0, 1, 2), epochs=90)
        saved_models[channel] = dict(
            state_dicts=[m.state_dict() for m in fit["models"]],
            in_dim=tr_x[0].shape[1],
            n_classes=3,
            mean=fit["mean"],
            std=fit["std"],
            channel=channel,
            pos_mode="prefix_exit",
        )
        # Evaluate prediction stability between FP32 B1 vs BF16 B1 vs BF16 B4 on the 16 stratified prompts at D=3, 7
        stab_ch = {}
        for d in (3, 7):
            uids = sorted(fp32_sub[d]["b1"].keys())
            preds_by_arm = {}
            probs_by_arm = {}
            for arm_name, src in [
                ("fp32_b1", fp32_sub[d]["b1"]),
                ("bf16_b1", bf16_sub[d]["b1"]),
                ("bf16_b4", bf16_sub[d]["b4"]),
            ]:
                seqs = [extract_pass_features(src[u], channel, "prefix_exit") for u in uids]
                arr = np.stack([np.clip((s - fit["mean"]) / fit["std"], -8.0, 8.0) for s in seqs])
                x = torch.from_numpy(arr)
                lens = torch.full((len(seqs),), d, dtype=torch.long)
                p = sum(m(x, lens).softmax(-1).detach().numpy() for m in fit["models"]) / len(fit["models"])
                probs_by_arm[arm_name] = p
                preds_by_arm[arm_name] = p.argmax(axis=-1)
            stab_ch[f"D={d}"] = dict(
                fp32_vs_bf16_b1_pred_agree=float((preds_by_arm["fp32_b1"] == preds_by_arm["bf16_b1"]).mean()),
                fp32_vs_bf16_b1_prob_tv=float(50.0 * np.abs(probs_by_arm["fp32_b1"] - probs_by_arm["bf16_b1"]).sum(-1).mean()),
                bf16_b1_vs_b4_pred_agree=float((preds_by_arm["bf16_b1"] == preds_by_arm["bf16_b4"]).mean()),
                bf16_b1_vs_b4_prob_tv=float(50.0 * np.abs(probs_by_arm["bf16_b1"] - probs_by_arm["bf16_b4"]).sum(-1).mean()),
            )
        bf16_stab[channel] = stab_ch

    torch.save(saved_models, out_dir / "ltsd_mechanism_models.pt")
    return dict(lookup_zero_shot_D5=lk_res, bf16_prediction_stability=bf16_stab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m1_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    traj_by_d = {d: torch.load(args.m1_dir / f"m1_traj_d{d}.pt", weights_only=False) for d in (1, 3, 5, 7)}
    bf16_sub = torch.load(args.m1_dir / "m1_bf16_subset.pt", weights_only=False)
    fp32_sub = torch.load(args.m1_dir / "m1_fp32_subset.pt", weights_only=False)

    print("[M3-A] Running Benchmark 1: Identical-Prompt Depth-Contrastive Flips...", flush=True)
    b1 = run_benchmark_1_depth_contrastive(traj_by_d)
    print("[M3-A] Running Benchmark 2: Operand-Held-Out Cross-Depth Mechanism...", flush=True)
    b2 = run_benchmark_2_cross_depth_mechanism(traj_by_d)
    print("[M3-A] Running Benchmark 3: Lookup D=5 Transfer & BF16 Serving Stability...", flush=True)
    b3 = run_benchmark_3_lookup_and_bf16_robustness(traj_by_d, bf16_sub, fp32_sub, args.out_dir)

    summary = dict(benchmark1_depth_contrastive=b1, benchmark2_cross_depth_mechanism=b2, benchmark3_lookup_and_bf16=b3)
    save(args.out_dir / "m3a_ltsd_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
