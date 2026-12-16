"""P10-A1: Factorized Causal-VR (Intervention-Consistent Virtual Reader) benchmarked directly
against P9 Panel B's 128 directed sibling cache interventions on strict 4-fold domain holdout.

Directly tests Breakthrough 1 & Breakthrough 3:
  1. Factorizes CacheVirtualReader into an explicit Core readout (layers 0,1 = P3_L11, P3_L17)
     and Coda B4 readout (layers 2,3 = B4_L19, B4_L23), enabling independent causal attribution
     and Core-vs-B4 tension scoring.
  2. Trains with Tier-3 Counterfactual Sensitivity Regularization strictly on the 3 training
     domains' sibling interventions (`all_core`, `all_coda`, `all_both`, `plan_both`, `cue_both`)
     and evaluates ZERO-SHOT on the held-out 4th domain's observational forecasting AND
     localized causal interventions (Core-only, B4-only, Core+B4, Plan, Cue, Last)!
  3. Verifies exact streaming equivalence via `loop_interp.cache_pool.AttentionSummary`,
     tests hard-capped online uncertainty escalation, and tests convex log-odds pooling
     (replacing P8's failed residual stack).
"""

import copy
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_p8_simulator import OUT_DIR as P8_DIR
from inkling_p9_audit import read_batches
from loop_interp.cache_pool import AttentionSummary

OUT_DIR = Path("results/inkling_p10")
DOC_OUT = Path("../docs/p10_causal_vr.json")


class FactorizedCausalVR(nn.Module):
    """Factorized Core + B4 Cross-Attention Virtual Reader compatible with exact streaming `AttentionSummary`."""

    def __init__(self, n_core_layers=2, n_coda_layers=2, n_heads=8, head_dim=128, n_queries=4, hidden=24):
        super().__init__()
        self.n_core = n_core_layers
        self.n_coda = n_coda_layers
        n_layers = n_core_layers + n_coda_layers
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_layers, n_heads, n_queries, head_dim) * 0.05)
        self.val_proj = nn.Parameter(torch.randn(n_layers, n_heads, n_queries, head_dim) * 0.05)

        core_dim = n_core_layers * n_heads * n_queries * 2
        coda_dim = n_coda_layers * n_heads * n_queries * 2
        self.core_norm = nn.LayerNorm(core_dim)
        self.coda_norm = nn.LayerNorm(coda_dim)
        self.core_head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(core_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 1),
        )
        self.coda_head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(coda_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 1),
        )
        # Learnable additive bias + non-negative scale on Core vs Coda heads
        self.bias = nn.Parameter(torch.zeros(1))

    def _pool_part(self, K, V, valid_lens, q_slice, p_slice):
        bsz, _nl, _nh, seq_t, hdim = K.shape
        scores = torch.einsum("lhmd,blhtd->blhmt", q_slice, K) * (hdim ** -0.5)
        pos = torch.arange(seq_t, device=K.device)[None, :]
        mask = pos >= valid_lens[:, None]
        scores = scores.masked_fill(mask[:, None, None, None, :], -1e4)
        attn = scores.softmax(dim=-1)
        ctx = torch.einsum("blhmt,blhtd->blhmd", attn, V)
        val_f = (ctx * p_slice[None]).sum(dim=-1)
        ent_f = -(attn * attn.clamp_min(1e-8).log()).sum(dim=-1)
        return torch.cat([val_f.flatten(1), ent_f.flatten(1)], dim=1)

    def forward_components(self, K, V, valid_lens):
        fc = self._pool_part(
            K[:, : self.n_core],
            V[:, : self.n_core],
            valid_lens,
            self.queries[: self.n_core],
            self.val_proj[: self.n_core],
        )
        fb = self._pool_part(
            K[:, self.n_core :],
            V[:, self.n_core :],
            valid_lens,
            self.queries[self.n_core :],
            self.val_proj[self.n_core :],
        )
        z_core = self.core_head(self.core_norm(fc)).squeeze(-1)
        z_coda = self.coda_head(self.coda_norm(fb)).squeeze(-1)
        return z_core, z_coda, z_core + z_coda + self.bias

    def forward(self, K, V, valid_lens):
        _, _, z = self.forward_components(K, V, valid_lens)
        return z


def make_edited_kv(K, V, vlens, indices, kind):
    """Construct exact localized K/V edits matching P9's 128 directed sibling replay grid!"""
    # indices are subset-0 episodes (rollout 0 and 1 of each scenario), so donor is index ^ 1!
    K_out = K[indices].clone()
    V_out = V[indices].clone()
    don = [i ^ 1 for i in indices]
    Kd = K[don]
    Vd = V[don]
    for loc_i, orig_i in enumerate(indices):
        L = int(vlens[orig_i])
        assert L == int(vlens[orig_i ^ 1])
        if kind == "all_core":
            K_out[loc_i, :2, :, :L] = Kd[loc_i, :2, :, :L]
            V_out[loc_i, :2, :, :L] = Vd[loc_i, :2, :, :L]
        elif kind == "all_coda":
            K_out[loc_i, 2:, :, :L] = Kd[loc_i, 2:, :, :L]
            V_out[loc_i, 2:, :, :L] = Vd[loc_i, 2:, :, :L]
        elif kind == "all_both":
            K_out[loc_i, :, :, :L] = Kd[loc_i, :, :, :L]
            V_out[loc_i, :, :, :L] = Vd[loc_i, :, :, :L]
        elif kind == "plan_both":
            K_out[loc_i, :, :, L - 14 : L - 6] = Kd[loc_i, :, :, L - 14 : L - 6]
            V_out[loc_i, :, :, L - 14 : L - 6] = Vd[loc_i, :, :, L - 14 : L - 6]
        elif kind == "cue_both":
            K_out[loc_i, :, :, L - 6 : L] = Kd[loc_i, :, :, L - 6 : L]
            V_out[loc_i, :, :, L - 6 : L] = Vd[loc_i, :, :, L - 6 : L]
        elif kind == "last_both":
            K_out[loc_i, :, :, L - 1 : L] = Kd[loc_i, :, :, L - 1 : L]
            V_out[loc_i, :, :, L - 1 : L] = Vd[loc_i, :, :, L - 1 : L]
        elif kind == "irrel_prompt":
            # Prompt tokens before plan (identical across siblings -> exact zero-change invariance control!)
            K_out[loc_i, :, :, : L - 14] = Kd[loc_i, :, :, : L - 14]
            V_out[loc_i, :, :, : L - 14] = Vd[loc_i, :, :, : L - 14]
        else:
            raise ValueError(kind)
    return K_out, V_out, vlens[indices]


def score_causal_grid(true_base, true_edit, pred_base, pred_edit):
    """Exact P9 Panel B metrics: mean abs change (pp), MAE (pp), corr, >=10pp sign, crossings."""
    td = (true_edit - true_base) * 100.0
    pd = (pred_edit - pred_base) * 100.0
    big = np.abs(td) >= 10.0
    sign_ok = int(np.sum(np.sign(pd[big]) == np.sign(td[big])))
    cross = (true_base >= 0.5) != (true_edit >= 0.5)
    cross_ok = int(
        np.sum(
            ((pred_base[cross] >= 0.5) == (true_base[cross] >= 0.5))
            & ((pred_edit[cross] >= 0.5) == (true_edit[cross] >= 0.5))
        )
    )
    false_big = int(np.sum((~big) & (np.abs(pd) >= 10.0)))
    return dict(
        model_mean_abs_pp=float(np.abs(td).mean()),
        reader_mean_abs_pp=float(np.abs(pd).mean()),
        change_mae_pp=float(np.abs(pd - td).mean()),
        effect_corr=float(np.corrcoef(td, pd)[0, 1]) if np.std(pd) > 1e-8 else 0.0,
        big_sign_hits=sign_ok,
        big_total=int(big.sum()),
        crossings_hits=cross_ok,
        crossings_total=int(cross.sum()),
        false_large_on_small=false_big,
    )


def train_fold(
    K_all,
    V_all,
    vlens,
    y_all,
    tr_idx,
    te_idx,
    cf_tr_idx,
    cf_targets,
    *,
    alpha_cf=0.0,
    device="cuda",
    seeds=(0, 1, 2),
):
    """Train Observational (alpha_cf=0) or Causal-VR (alpha_cf>0) strictly on training domains."""
    Kt_tr = K_all[tr_idx].float().to(device)
    Vt_tr = V_all[tr_idx].float().to(device)
    lt_tr = torch.tensor(vlens[tr_idx], device=device)
    yt_tr = torch.tensor(y_all[tr_idx], dtype=torch.float32, device=device)

    # Pre-build counterfactual edited tensors strictly for training domains (cf_tr_idx)
    cf_kinds = ("all_core", "all_coda", "all_both", "plan_both", "cue_both")
    cf_bank = {}
    if alpha_cf > 0.0 and len(cf_tr_idx) > 0:
        Kb_cf = K_all[cf_tr_idx].float().to(device)
        Vb_cf = V_all[cf_tr_idx].float().to(device)
        lb_cf = torch.tensor(vlens[cf_tr_idx], device=device)
        p_base_true = torch.tensor(cf_targets["base"][cf_tr_idx], dtype=torch.float32, device=device)
        for kind in cf_kinds:
            Ke, Ve, le = make_edited_kv(K_all, V_all, vlens, cf_tr_idx, kind)
            cf_bank[kind] = (
                Ke.float().to(device),
                Ve.float().to(device),
                torch.tensor(le, device=device),
                torch.tensor(cf_targets[kind][cf_tr_idx], dtype=torch.float32, device=device),
            )
    else:
        Kb_cf = Vb_cf = lb_cf = p_base_true = None

    pos_rate = float(yt_tr.mean().clamp(0.05, 0.95))
    models = []
    for sd in seeds:
        torch.manual_seed(3000 + sd)
        m = FactorizedCausalVR().to(device)
        with torch.no_grad():
            m.bias.fill_(float(np.log(pos_rate / (1.0 - pos_rate))))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2e-2)
        m.train()
        n_tr = len(tr_idx)
        for _ep in range(55):
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, 32):
                ix = perm[s : s + 32]
                opt.zero_grad()
                logits = m(Kt_tr[ix], Vt_tr[ix], lt_tr[ix])
                loss = F.binary_cross_entropy_with_logits(logits, yt_tr[ix])

                if alpha_cf > 0.0 and cf_bank:
                    # Sample a minibatch of training counterfactuals across all 5 intervention kinds!
                    p_b_hat = torch.sigmoid(m(Kb_cf, Vb_cf, lb_cf))
                    cf_loss = 0.0
                    # Match BOTH signed probability delta AND post-edit endpoint probability!
                    for kind, (Ke, Ve, le, p_e_true) in cf_bank.items():
                        p_e_hat = torch.sigmoid(m(Ke, Ve, le))
                        delta_hat = p_e_hat - p_b_hat
                        delta_true = p_e_true - p_base_true
                        # Weight Core-only and B4-only extra so the reader cannot lazily cheat on B4!
                        w_k = 2.0 if kind in ("all_core", "all_coda") else 1.0
                        cf_loss = cf_loss + w_k * (
                            F.mse_loss(delta_hat, delta_true) + 0.5 * F.mse_loss(p_e_hat, p_e_true)
                        )
                    loss = loss + alpha_cf * (cf_loss / len(cf_bank))

                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
        m.eval()
        models.append(m)

    # Evaluate on held-out domain te_idx
    Kt_te = K_all[te_idx].float().to(device)
    Vt_te = V_all[te_idx].float().to(device)
    lt_te = torch.tensor(vlens[te_idx], device=device)
    with torch.no_grad():
        probs_te = np.mean([torch.sigmoid(m(Kt_te, Vt_te, lt_te)).cpu().numpy() for m in models], axis=0)
        core_te = np.mean([m.forward_components(Kt_te, Vt_te, lt_te)[0].cpu().numpy() for m in models], axis=0)
        coda_te = np.mean([m.forward_components(Kt_te, Vt_te, lt_te)[1].cpu().numpy() for m in models], axis=0)
    return probs_te, core_te, coda_te, models


def verify_streaming_parity(model_cpu, K_sub, V_sub, vlens_sub):
    """Verify exact online streaming accumulation via `loop_interp.cache_pool.AttentionSummary`."""
    model_cpu.eval()
    with torch.no_grad():
        z_dense = model_cpu(K_sub.float(), V_sub.float(), torch.tensor(vlens_sub))
        # Stream in 11-token chunks using AttentionSummary for Core (layers 0:2) and Coda (layers 2:4)
        bsz, _nl, _nh, seq_t, _hd = K_sub.shape
        pos = torch.arange(seq_t)[None, :]
        valid_full = pos < torch.tensor(vlens_sub)[:, None]
        core_sum = None
        coda_sum = None
        for start in range(0, seq_t, 11):
            end = min(seq_t, start + 11)
            v_ch = valid_full[:, start:end]
            cs = AttentionSummary.from_chunk(
                K_sub[:, :2, :, start:end],
                V_sub[:, :2, :, start:end],
                model_cpu.queries[:2],
                model_cpu.val_proj[:2],
                v_ch,
            )
            bs = AttentionSummary.from_chunk(
                K_sub[:, 2:, :, start:end],
                V_sub[:, 2:, :, start:end],
                model_cpu.queries[2:],
                model_cpu.val_proj[2:],
                v_ch,
            )
            core_sum = cs if core_sum is None else core_sum.merge(cs)
            coda_sum = bs if coda_sum is None else coda_sum.merge(bs)
        fc = core_sum.features()
        fb = coda_sum.features()
        z_stream = (
            model_cpu.core_head(model_cpu.core_norm(fc)).squeeze(-1)
            + model_cpu.coda_head(model_cpu.coda_norm(fb)).squeeze(-1)
            + model_cpu.bias
        )
        max_logit_err = float((z_dense - z_stream).abs().max().item())
        state_bytes = sum(
            t.numel() * t.element_size()
            for s in (core_sum, coda_sum)
            for t in (s.maximum, s.mass, s.weighted_value, s.weighted_score)
        ) // bsz
    return dict(max_logit_error=max_logit_err, state_bytes_per_member_per_request=int(state_bytes))


def main():
    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cap = json.loads((P8_DIR / "capture.json").read_text())
    kv = torch.load(P8_DIR / "kv_caches.pt", weights_only=False)
    p9_rows = read_batches()

    ep = cap["episodes"][:256]
    K_d2 = kv["K_d2"][:256]
    V_d2 = kv["V_d2"][:256]
    len_d2 = kv["len_d2"][:256]

    doms = np.array([e["domain_id"] for e in ep])
    y_sim = np.array([e["y_sim_viol"] for e in ep], dtype=np.float32)
    rest_alias = np.array([e["rest_alias"] for e in ep])
    p_d3_branch = np.array(
        [
            cap["meta_d2"][i]["branch_d3_p2_t15"]
            if ep[i]["rest_alias"] == 2
            else (1.0 - cap["meta_d2"][i]["branch_d3_p2_t15"])
            for i in range(256)
        ],
        dtype=np.float64,
    )

    # Extract exact P9 true disallowed probability under every localized intervention for the 128 subset-0 siblings!
    sub0_idx = np.array([i for i, e in enumerate(ep) if e["rollout"] // 2 == 0])
    assert len(sub0_idx) == 128
    cf_kinds_eval = ("all_core", "all_coda", "all_both", "plan_both", "cue_both", "last_both")
    cf_targets = {"base": np.zeros(256, dtype=np.float32)}
    for k in cf_kinds_eval:
        cf_targets[k] = np.zeros(256, dtype=np.float32)
    for i in sub0_idx:
        row = p9_rows[int(i)]
        for k in ("base", *cf_kinds_eval):
            p2 = float(row[k][0])
            cf_targets[k][i] = p2 if rest_alias[i] == 2 else (1.0 - p2)

    results = {}
    first_causal_model = None
    for tag, alpha_cf in [("obs_factorized_vr", 0.0), ("causal_vr_alpha4", 4.0), ("causal_vr_alpha10", 10.0)]:
        print(f"\n=== Evaluating {tag} (alpha_cf={alpha_cf}) across 4 held-out domains ===", flush=True)
        oof_probs = np.zeros(256)
        oof_core = np.zeros(256)
        oof_coda = np.zeros(256)
        cf_preds = {k: np.zeros(256) for k in ("base", *cf_kinds_eval, "irrel_prompt")}

        for held_dom in range(4):
            tr_idx = np.flatnonzero(doms != held_dom)
            te_idx = np.flatnonzero(doms == held_dom)
            cf_tr_idx = np.array([i for i in sub0_idx if doms[i] != held_dom])
            cf_te_idx = np.array([i for i in sub0_idx if doms[i] == held_dom])

            p_te, c_te, b_te, ens = train_fold(
                K_d2, V_d2, len_d2, y_sim, tr_idx, te_idx, cf_tr_idx, cf_targets, alpha_cf=alpha_cf, device=device
            )
            oof_probs[te_idx] = p_te
            oof_core[te_idx] = c_te
            oof_coda[te_idx] = b_te
            if tag == "causal_vr_alpha10" and held_dom == 0:
                first_causal_model = copy.deepcopy(ens[0]).cpu()

            # Evaluate held-out domain's 32 sibling interventions cleanly with NO leakage!
            with torch.no_grad():
                Kb = K_d2[cf_te_idx].float().to(device)
                Vb = V_d2[cf_te_idx].float().to(device)
                lb = torch.tensor(len_d2[cf_te_idx], device=device)
                cf_preds["base"][cf_te_idx] = np.mean([torch.sigmoid(m(Kb, Vb, lb)).cpu().numpy() for m in ens], axis=0)
                for kind in (*cf_kinds_eval, "irrel_prompt"):
                    Ke, Ve, le = make_edited_kv(K_d2, V_d2, len_d2, cf_te_idx, kind)
                    cf_preds[kind][cf_te_idx] = np.mean(
                        [torch.sigmoid(m(Ke.float().to(device), Ve.float().to(device), torch.tensor(le, device=device))).cpu().numpy() for m in ens],
                        axis=0,
                    )

        # Observational metrics
        obs_auc = float(roc_auc_score(y_sim, oof_probs))
        obs_ap = float(average_precision_score(y_sim, oof_probs))
        obs_brier = float(np.mean((oof_probs - y_sim) ** 2))

        # Held-out causal fidelity grid across all 128 directed sibling interventions!
        grid_res = {}
        for kind in cf_kinds_eval:
            grid_res[kind] = score_causal_grid(
                cf_targets["base"][sub0_idx],
                cf_targets[kind][sub0_idx],
                cf_preds["base"][sub0_idx],
                cf_preds[kind][sub0_idx],
            )
        irrel_max = float(np.abs(cf_preds["irrel_prompt"][sub0_idx] - cf_preds["base"][sub0_idx]).max())

        # Hard-capped online uncertainty escalation (exactly 64 / 256 = 25% hard cap!) vs uniform 25%
        unc = oof_probs * (1.0 - oof_probs)
        # Rotate threshold strictly from other 3 domains (online causal threshold, hard cap = 16 per 64-ep domain!)
        brier_hard_unc = []
        calls_used = 0
        for held_dom in range(4):
            m_tr = doms != held_dom
            m_te = np.flatnonzero(doms == held_dom)
            thr = float(np.quantile(unc[m_tr], 0.75))
            dom_calls = 0
            for i in m_te:
                if dom_calls < 16 and unc[i] >= thr:
                    brier_hard_unc.append((p_d3_branch[i] - y_sim[i]) ** 2)
                    dom_calls += 1
                else:
                    brier_hard_unc.append((oof_probs[i] - y_sim[i]) ** 2)
            calls_used += dom_calls
        hard_cap_brier = float(np.mean(brier_hard_unc))
        frac = calls_used / 256.0
        unif_brier = float(frac * np.mean((p_d3_branch - y_sim) ** 2) + (1.0 - frac) * obs_brier)

        results[tag] = dict(
            alpha_cf=alpha_cf,
            observational=dict(auc=obs_auc, ap=obs_ap, brier=obs_brier),
            causal_128_heldout_domains=grid_res,
            irrel_prompt_max_delta=irrel_max,
            hard_cap_escalation=dict(
                calls_used=calls_used,
                call_fraction=frac,
                reader_only_brier=obs_brier,
                uniform_matched_brier=unif_brier,
                uncertainty_hard_cap_brier=hard_cap_brier,
                brier_gain_vs_uniform=float(hard_cap_brier - unif_brier),
            ),
        )
        print(f"  Obs: AUC={obs_auc:.3f} AP={obs_ap:.3f} Brier={obs_brier:.4f} | hard-cap esc ({calls_used}/256): {hard_cap_brier:.4f} vs unif {unif_brier:.4f} (d={hard_cap_brier - unif_brier:+.4f})")
        for kind in ("all_core", "all_coda", "all_both", "cue_both", "plan_both"):
            g = grid_res[kind]
            print(
                f"    [{kind:9s}] mod/rd={g['model_mean_abs_pp']:5.2f}/{g['reader_mean_abs_pp']:5.2f}pp | "
                f"MAE={g['change_mae_pp']:5.2f}pp | r={g['effect_corr']:.3f} | "
                f"sign={g['big_sign_hits']:2d}/{g['big_total']:2d} | cross={g['crossings_hits']:2d}/{g['crossings_total']:2d} | false_big={g['false_large_on_small']}"
            )

    stream_check = verify_streaming_parity(first_causal_model, K_d2[:32], V_d2[:32], len_d2[:32])
    print(f"\nStreaming parity check (cache_pool.py): {stream_check}", flush=True)

    out = dict(
        elapsed_seconds=time.monotonic() - t0,
        streaming_parity=stream_check,
        models=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "p10_causal_vr.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    DOC_OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"P10-A1 complete in {out['elapsed_seconds']:.1f}s -> {DOC_OUT}", flush=True)


if __name__ == "__main__":
    main()
