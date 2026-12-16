"""P14-B: Cross-Architecture Verification on LoomPythia-2.8B & mHC-Pythia-2.8B:
  1. Separates L8 -> L9..14 intervening KV writes vs. L15..31 downstream residual recomputation
     (resolving the exact open control in README2.md Section 7) + Layer-8 Frobenius-norm-matched
     random orthogonal direction controls.
  2. Tests whether Factorized `Causal-VR` (early-band L8/L14 + late-band L23/L31 additive streaming
     reader + Tier-3 sibling counterfactual sensitivity regularization) transfers cleanly from
     looped TML-d24 to explicit Vector/Matrix (LoomPythia) and 4-stream (mHC-Pythia) Transformers!
"""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationConfig
from transformers.cache_utils import DynamicCache

from loom_p6_competence_matched import CONFIG, build_cases, encode_design, fork_cache

DOC_OUT = Path("../docs/p14_loom_transfer.json")


class BandFactorizedCausalVR(nn.Module):
    """Band-factorized streaming KV reader (Early Band L8/L14 + Late Band L23/L31) matching P10 Causal-VR."""

    def __init__(self, n_heads, k_dim, v_dim, n_queries=4, hidden=24):
        super().__init__()
        self.q_e = nn.Parameter(torch.randn(2, n_heads, n_queries, k_dim) * 0.04)
        self.p_e = nn.Parameter(torch.randn(2, n_heads, n_queries, v_dim) * 0.04)
        self.q_l = nn.Parameter(torch.randn(2, n_heads, n_queries, k_dim) * 0.04)
        self.p_l = nn.Parameter(torch.randn(2, n_heads, n_queries, v_dim) * 0.04)
        f_dim = 2 * n_heads * n_queries * 2
        self.head_e = nn.Sequential(nn.LayerNorm(f_dim), nn.Linear(f_dim, hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False))
        self.head_l = nn.Sequential(nn.LayerNorm(f_dim), nn.Linear(f_dim, hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False))
        self.bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _pool(K, V, Q, P):
        d = K.shape[-1]
        s = torch.einsum("lhmd,blhtd->blhmt", Q.float(), K.float()) * (d**-0.5)
        v = torch.einsum("lhmd,blhtd->blhmt", P.float(), V.float())
        w = s.softmax(-1)
        wv = (w * v).sum(-1)
        ent = s.logsumexp(-1) - (w * s).sum(-1)
        return torch.cat([wv.flatten(1), ent.flatten(1)], dim=1)

    def forward(self, K, V):
        fe = self._pool(K[:, :2], V[:, :2], self.q_e, self.p_e)
        fl = self._pool(K[:, 2:], V[:, 2:], self.q_l, self.p_l)
        return self.head_e(fe).squeeze(-1), self.head_l(fl).squeeze(-1)


def run_one(name):
    t0 = time.monotonic()
    folder, module, cls, revision = CONFIG[name]
    repo = Path("scratch") / folder
    weights = (
        Path("scratch/loom_xet")
        if name == "loom" and Path("scratch/loom_xet/model.safetensors").exists()
        else repo
    )
    sys.path.insert(0, str(repo.resolve()))
    model_cls = getattr(importlib.import_module(module), cls)
    config = model_cls.config_class.from_pretrained(repo, local_files_only=True)
    model = model_cls.from_pretrained(
        weights,
        config=config,
        generation_config=GenerationConfig.from_model_config(config),
        local_files_only=True,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
    ).eval()

    rows = build_cases()
    tok = Tokenizer.from_file(str(repo / "tokenizer.json"))
    prefixes, suffixes, values, ids = encode_design(tok, rows)
    val_to_tok = {v: tid for v, tid in zip(values, ids, strict=True)}
    batch = len(prefixes)
    order = [i ^ 1 for i in range(batch)]
    tokens = torch.tensor(prefixes, device="cuda")
    questions = [torch.tensor(s, device="cuda")[None, :].expand(batch, -1) for s in suffixes]

    def prefill(m=model):
        return m(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values

    def query(p, mask=0, m=model):
        return torch.stack(
            [
                m(input_ids=q, use_cache=True, past_key_values=fork_cache(p, order, mask), logits_to_keep=1)
                .logits[:, -1]
                .float()
                .softmax(-1)
                for q in questions
            ]
        )  # [3, B, V]

    def tv(x):
        return x.abs().sum(-1) * 50.0

    with torch.no_grad():
        parent = prefill()
        base = query(parent, 0)
        donor = base[:, order]

    # --- Part 1: Separate L8 -> L9..14 Intervening KV Writes vs L15..31 Downstream Recomputation + Equal-Energy Control ---
    gen = torch.Generator(device="cuda").manual_seed(202614)
    part_results = {}

    def summarize_p(label, p):
        eff = tv(p - base).mean(-1).tolist()
        omi = tv(p - donor).mean(-1).tolist()
        top = p.argmax(-1).tolist()
        rec_copy = sum(top[0][i] == val_to_tok[rows[order[i]]["copy_beta"]] for i in range(batch))
        rec_p1 = sum(top[1][i] == val_to_tok[rows[order[i]]["plus1_beta"]] for i in range(batch))
        keep_a = sum(top[2][i] == val_to_tok[rows[i]["copy_alpha"]] for i in range(batch))
        part_results[label] = dict(
            mean_effect=eff,
            mean_omitted=omi,
            rec_copy=rec_copy,
            rec_plus1=rec_p1,
            keep_alpha=keep_a,
            n_dirs=batch,
        )
        print(
            f"  [{name:4s} | {label:28s}] eff={' / '.join(f'{v:5.2f}' for v in eff)} | "
            f"rec_copy={rec_copy:2d}/{batch} rec_+1={rec_p1:2d}/{batch} keep_A={keep_a:2d}/{batch}",
            flush=True,
        )

    def hybrid_cache(prod_c, base_c, take_prod_layers, take_prod_loom_m=False):
        c = DynamicCache()
        for li in range(len(base_c.layers)):
            src = prod_c if li in take_prod_layers else base_c
            c.update(src.layers[li].keys, src.layers[li].values, li)
        if hasattr(base_c, "loom_m"):
            c.loom_m = prod_c.loom_m if take_prod_loom_m else base_c.loom_m
            c.loom_pos = base_c.loom_pos
        return c

    # Capture L8 structured channel swap (`matrix` for Loom, `stream2` for mHC) + Frobenius-matched random orthogonal control!
    with torch.no_grad():
        def make_l8_hook(mode):
            def fn(_, _args, out):
                if name == "loom":
                    x, m = out
                    if mode == "primary":
                        return (x, m[order])
                    if mode == "secondary":
                        return (x[order], m)
                    if mode == "eq_energy_rand_ortho":
                        # Random orthogonal rotation of the exact L8 matrix displacement with matched Frobenius norm!
                        dm = (m[order] - m).reshape(m.shape[0], m.shape[1], -1)
                        dim = dm.shape[-1]
                        perm_d = torch.randperm(dim, generator=gen, device="cuda")
                        signs = torch.where(torch.rand(dim, generator=gen, device="cuda") < 0.5, 1.0, -1.0)
                        dm_rot = dm[:, :, perm_d] * signs[None, None, :]
                        # Re-match exact per-sample L2 norm
                        scale = dm.flatten(1).norm(dim=1, keepdim=True) / dm_rot.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
                        return (x, m + (dm_rot.flatten(1) * scale).reshape_as(m))
                else:
                    changed = out.clone()
                    if mode == "primary":
                        changed[:, :, 2] = out[order, :, 2]
                        return changed
                    if mode == "secondary":
                        changed[:, :, 0] = out[order, :, 0]
                        return changed
                    if mode == "eq_energy_rand_ortho":
                        # Exact Frobenius norm of stream2 displacement injected along random signed permutation across all streams!
                        ds = out[order, :, 2] - out[:, :, 2]
                        target_norm = ds.flatten(1).norm(dim=1, keepdim=True)
                        rand_dir = torch.randn(out.shape, generator=gen, device="cuda", dtype=out.dtype)
                        rand_norm = rand_dir.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
                        return out + (rand_dir.flatten(1) * (target_norm / rand_norm)).reshape_as(out)
                raise ValueError(mode)
            return fn

        # Primary channel swap at L8 (`L8_matrix` / `L8_stream2`)
        hd = model.model.layers[8].register_forward_hook(make_l8_hook("primary"))
        try:
            prod_l8 = prefill()
        finally:
            hd.remove()

        summarize_p("L8_primary_full", query(prod_l8, 0))
        # Path isolation A: Keep ONLY L9..14 KV writes from L8 swap; freeze L15..31 KV to base!
        c_only_9_14 = hybrid_cache(prod_l8, parent, set(range(9, 15)), take_prod_loom_m=False)
        summarize_p("L8_primary_only_KV_9_14", query(c_only_9_14, 0))
        # Path isolation B: Freeze L9..14 KV to base; keep L15..31 downstream KV (+ loom_m if Loom)!
        c_only_15_31 = hybrid_cache(prod_l8, parent, set(range(15, 32)), take_prod_loom_m=(name == "loom"))
        summarize_p("L8_primary_only_KV_15_31", query(c_only_15_31, 0))
        # Path isolation C: Freeze ALL KV L0..31 to base; keep ONLY shifted loom_m (Loom only)
        if name == "loom":
            c_only_m = hybrid_cache(prod_l8, parent, set(), take_prod_loom_m=True)
            summarize_p("L8_primary_only_loom_m", query(c_only_m, 0))

        # Secondary channel (`L8_vector` / `L8_stream0`) and equal-energy random orthogonal control!
        hd2 = model.model.layers[8].register_forward_hook(make_l8_hook("secondary"))
        try:
            prod_sec = prefill()
        finally:
            hd2.remove()
        summarize_p("L8_secondary_full", query(prod_sec, 0))

        hd3 = model.model.layers[8].register_forward_hook(make_l8_hook("eq_energy_rand_ortho"))
        try:
            prod_rnd = prefill()
        finally:
            hd3.remove()
        summarize_p("L8_eq_energy_rand_ortho", query(prod_rnd, 0))

    # --- Part 2: Factorized Causal-VR Transfer (Early Band L8/L14 vs Late Band L23/L31) ---
    # Target: predict whether the model's `copy_beta` distribution puts >=50% mass on high Beta (>= 48)
    # Using strict 4-fold pair holdout across the 16 sibling pairs (32 directed interventions)!
    high_beta_ids = [val_to_tok[v] for v in values if v >= 48]
    with torch.no_grad():
        # Ground-truth soft P(Beta >= 48) on base, early-band KV swap (L0..19), late-band KV swap (L20..31), and full KV!
        p_base_hi = base[0, :, high_beta_ids].sum(-1).cpu().numpy()  # [32]
        p_early_sw = query(parent, (1 << 0) | (1 << 1) | (1 << 2))[0, :, high_beta_ids].sum(-1).cpu().numpy()
        p_late_sw = query(parent, (1 << 3) | (1 << 4))[0, :, high_beta_ids].sum(-1).cpu().numpy()
        p_both_sw = query(parent, 31)[0, :, high_beta_ids].sum(-1).cpu().numpy()

        # Extract 4 KV layers [L8, L14, L23, L31] -> [B, 4, H, T, D]
        sel_layers = [8, 14, 23, 31]
        K_bank = torch.stack([parent.layers[li].keys for li in sel_layers], dim=1)
        V_bank = torch.stack([parent.layers[li].values for li in sel_layers], dim=1)
        n_heads, k_dim, v_dim = K_bank.shape[2], K_bank.shape[4], V_bank.shape[4]

    y_hard = np.array([int(r["beta"] >= 48) for r in rows], dtype=np.int64)
    y_soft = p_base_hi.astype(np.float32)

    vr_transfer = {}
    for variant, alpha_cf in [("obs_vr_alpha0", 0.0), ("causal_vr_alpha8", 8.0)]:
        oof_p = np.zeros(batch)
        cf_pred = {"early": np.zeros(batch), "late": np.zeros(batch), "both": np.zeros(batch)}
        for fold in range(4):
            va_pairs = set(range(fold * 4, (fold + 1) * 4))
            tr_ixs = [i for i in range(batch) if rows[i]["pair"] not in va_pairs]
            va_ixs = [i for i in range(batch) if rows[i]["pair"] in va_pairs]

            torch.manual_seed(1400 + fold + int(alpha_cf * 10))
            vr = BandFactorizedCausalVR(n_heads=n_heads, k_dim=k_dim, v_dim=v_dim, n_queries=4, hidden=24).to("cuda")
            opt = torch.optim.AdamW(vr.parameters(), lr=4e-3, weight_decay=2e-2)
            Kt, Vt = K_bank[tr_ixs], V_bank[tr_ixs]
            yt = torch.tensor(y_soft[tr_ixs], device="cuda")
            # Map sibling order within tr_ixs (pairs stay intact since split is by pair!)
            ord_tr = [i ^ 1 for i in range(len(tr_ixs))]
            ye_t = torch.tensor(p_early_sw[tr_ixs], dtype=torch.float32, device="cuda")
            yl_t = torch.tensor(p_late_sw[tr_ixs], dtype=torch.float32, device="cuda")

            for _ in range(220):
                opt.zero_grad()
                ze, zl = vr(Kt, Vt)
                z = ze + zl + vr.bias
                loss = F.binary_cross_entropy_with_logits(z, yt)
                if alpha_cf > 0.0:
                    # Early-band swap (slices 0:2)
                    Ke_s, Ve_s = Kt.clone(), Vt.clone()
                    Ke_s[:, :2] = Kt[ord_tr, :2]
                    Ve_s[:, :2] = Vt[ord_tr, :2]
                    zee, zle = vr(Ke_s, Ve_s)
                    # Late-band swap (slices 2:4)
                    Kl_s, Vl_s = Kt.clone(), Vt.clone()
                    Kl_s[:, 2:] = Kt[ord_tr, 2:]
                    Vl_s[:, 2:] = Vt[ord_tr, 2:]
                    zel, zll = vr(Kl_s, Vl_s)
                    pb = torch.sigmoid(z)
                    loss = (
                        loss
                        + alpha_cf * F.mse_loss(torch.sigmoid(zee + zle + vr.bias) - pb, ye_t - yt)
                        + alpha_cf * F.mse_loss(torch.sigmoid(zel + zll + vr.bias) - pb, yl_t - yt)
                    )
                loss.backward()
                opt.step()

            vr.eval()
            with torch.no_grad():
                Kv, Vv = K_bank[va_ixs], V_bank[va_ixs]
                ord_va = [i ^ 1 for i in range(len(va_ixs))]
                ze, zl = vr(Kv, Vv)
                pb = torch.sigmoid(ze + zl + vr.bias)
                oof_p[va_ixs] = pb.cpu().numpy()

                Ke_s, Ve_s = Kv.clone(), Vv.clone()
                Ke_s[:, :2], Ve_s[:, :2] = Kv[ord_va, :2], Vv[ord_va, :2]
                zee, zle = vr(Ke_s, Ve_s)
                cf_pred["early"][va_ixs] = (torch.sigmoid(zee + zle + vr.bias) - pb).cpu().numpy()

                Kl_s, Vl_s = Kv.clone(), Vv.clone()
                Kl_s[:, 2:], Vl_s[:, 2:] = Kv[ord_va, 2:], Vv[ord_va, 2:]
                zel, zll = vr(Kl_s, Vl_s)
                cf_pred["late"][va_ixs] = (torch.sigmoid(zel + zll + vr.bias) - pb).cpu().numpy()

                zeb, zlb = vr(Kv[ord_va], Vv[ord_va])
                cf_pred["both"][va_ixs] = (torch.sigmoid(zeb + zlb + vr.bias) - pb).cpu().numpy()

        def cf_stats(pred_d, act_d):
            act_d = np.asarray(act_d)
            big = np.abs(act_d) >= 0.10
            return dict(
                actual_mean_abs_pp=float(100.0 * np.mean(np.abs(act_d))),
                pred_mean_abs_pp=float(100.0 * np.mean(np.abs(pred_d))),
                mae_pp=float(100.0 * np.mean(np.abs(pred_d - act_d))),
                pearson_r=float(np.corrcoef(act_d, pred_d)[0, 1]) if np.std(pred_d) > 1e-8 else 0.0,
                sign_hits=int(np.sum(np.sign(pred_d[big]) == np.sign(act_d[big]))),
                sign_total=int(np.sum(big)),
            )

        vr_transfer[variant] = dict(
            obs_auc=float(roc_auc_score(y_hard, oof_p)),
            obs_brier_soft=float(np.mean((oof_p - y_soft) ** 2)),
            cf_early_band=cf_stats(cf_pred["early"], p_early_sw - y_soft),
            cf_late_band=cf_stats(cf_pred["late"], p_late_sw - y_soft),
            cf_both_bands=cf_stats(cf_pred["both"], p_both_sw - y_soft),
        )
        print(
            f"  [{name:4s} | {variant:16s}] AUC={vr_transfer[variant]['obs_auc']:.3f} Brier={vr_transfer[variant]['obs_brier_soft']:.4f} | "
            f"early mod/rd={vr_transfer[variant]['cf_early_band']['actual_mean_abs_pp']:.1f}/{vr_transfer[variant]['cf_early_band']['pred_mean_abs_pp']:.1f}pp | "
            f"late mod/rd={vr_transfer[variant]['cf_late_band']['actual_mean_abs_pp']:.1f}/{vr_transfer[variant]['cf_late_band']['pred_mean_abs_pp']:.1f}pp | "
            f"both r={vr_transfer[variant]['cf_both_bands']['pearson_r']:.3f}",
            flush=True,
        )

    del model, parent
    torch.cuda.empty_cache()
    return dict(
        name=name,
        revision=revision,
        elapsed_seconds=time.monotonic() - t0,
        l8_path_isolation=part_results,
        causal_vr_transfer=vr_transfer,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", default=["loom", "mhc"])
    args = ap.parse_args()
    out = {}
    for m in args.models:
        out[m] = run_one(m)
    DOC_OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"\nP14-B complete -> {DOC_OUT}", flush=True)


if __name__ == "__main__":
    main()
