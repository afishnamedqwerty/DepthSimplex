"""Unit and integration tests for the reusable `phase0.loop_interp` package & CLI."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from loop_interp import (
    CrossPassLTSD,
    DirectionalTriage,
    LTSDEnsemble,
    extract_pass_features,
    extract_triage_scalars,
    signed_cot_reliance,
)
from loop_interp.cli import main as cli_main


def _synthetic_record(depth: int, seed: int, shift: float = 0.0, with_coda: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    n_core, n_exp, top_k = 12, 128, 8
    rproj = torch.tensor(rng.normal(shift, 0.25, size=(depth, 2, 104)), dtype=torch.float16)
    brms = torch.tensor(rng.uniform(0.8, 1.2, size=(depth, 2)), dtype=torch.float32)
    c_scr = torch.tensor(rng.uniform(0.01, 1.0, size=(depth, n_core, n_exp)), dtype=torch.float16)
    c_idx = torch.topk(c_scr.float(), k=top_k, dim=-1).indices.to(torch.uint8)
    c_mrg = torch.tensor(rng.uniform(0.0, 0.3, size=(depth, n_core)), dtype=torch.float32)

    rec = dict(
        uid=f"syn_{seed}",
        depth=depth,
        core_router_idx=c_idx,
        core_router_scores=c_scr,
        core_router_margin=c_mrg,
        rho_loop=torch.tensor(rng.uniform(0.1, 0.5, size=(max(0, depth - 1), n_core, 4)), dtype=torch.float32)
        + max(0.0, shift * 0.2),
        beta3=torch.tensor(rng.uniform(0.3, 0.7, size=(max(0, depth - 1), n_core, 4)), dtype=torch.float32),
        pass_jaccard=torch.tensor(rng.uniform(0.05, 0.3, size=(max(0, depth - 1), n_core)), dtype=torch.float32),
        pass_router_l1=torch.tensor(
            np.clip(rng.uniform(0.1, 0.4, size=(max(0, depth - 1), n_core)) - max(0.0, shift * 0.1), 0.01, 2.0),
            dtype=torch.float32,
        ),
        block_rms=brms,
        reader_proj=rproj,
        block_cos_prev=torch.tensor(rng.uniform(0.8, 0.99, size=(max(0, depth - 1), 2)), dtype=torch.float32),
        block_delta_rel=torch.tensor(
            np.clip(rng.uniform(0.1, 0.4, size=(max(0, depth - 1), 2)) - max(0.0, shift * 0.05), 0.01, 2.0),
            dtype=torch.float32,
        ),
    )
    if with_coda:
        rec["coda_vocab_top1"] = torch.tensor([100 + (t if shift < 0 else 0) for t in range(depth)], dtype=torch.long)
        rec["coda_vocab_js"] = torch.tensor(
            np.clip(rng.uniform(0.01, 0.15, size=(max(0, depth - 1),)) - max(0.0, shift * 0.03), 0.001, 1.0),
            dtype=torch.float32,
        )
        rec["coda_vocab_tv"] = torch.tensor(rng.uniform(1.0, 20.0, size=(max(0, depth - 1),)), dtype=torch.float32)
        rec["coda_vocab_tv_to_final"] = torch.tensor(
            np.linspace(15.0, 0.0, depth, dtype=np.float32), dtype=torch.float32
        )
        rec["coda_vocab_flip_pass"] = depth if shift < 0 else 1
        probs = np.array([[0.8, 0.15, 0.05] if shift >= 0 else [0.1, 0.2, 0.7]] * depth, dtype=np.float32)
        rec["candidate_ids"] = [10,11,12]
        rec["coda_cand_probs"] = torch.tensor(probs)
        rec["coda_cand_flip_pass"] = depth if shift < 0 else 1
    return rec


def test_extract_pass_features_shapes_and_coda_t3_mask():
    rec5 = _synthetic_record(5, seed=1)
    f_t1 = extract_pass_features(rec5, channel="tier1_continuous", pos_mode="prefix_exit")
    f_c3 = extract_pass_features(rec5, channel="tier1_plus_coda_t3", pos_mode="prefix_exit")
    f_cf = extract_pass_features(rec5, channel="tier1_plus_coda_full", pos_mode="prefix_exit")
    f_bm = extract_pass_features(rec5, channel="bitmasks_only", pos_mode="prefix_exit")
    f_st = extract_pass_features(rec5, channel="static_last_pass", pos_mode="prefix_exit")

    assert f_t1.shape == (5, 294)
    assert f_c3.shape == (5, 301)
    assert f_cf.shape == (5, 301)
    assert f_bm.shape == (5, 144)
    assert f_st.shape == (1, 294)
    # Strictly zero Coda rows for t=1,2 (indices 0,1) in tier1_plus_coda_t3, non-zero at t>=3
    assert np.allclose(f_c3[:2, 290:297], 0.0)
    assert np.allclose(f_c3[2:, 290:297], f_cf[2:, 290:297])
    assert np.abs(f_c3[2:, 290:297]).sum() > 0.0


def test_ltsd_ensemble_fit_save_load_and_balanced_recalibrate(tmp_path: Path):
    recs, ys = [], []
    for i in range(45):
        cls = i % 3
        d = 3 if i % 2 == 0 else 7
        shift = (-1.0, 0.0, 1.0)[cls]
        recs.append(_synthetic_record(d, seed=100 + i, shift=shift))
        ys.append(cls)

    ens = LTSDEnsemble(["echo", "step2", "recovery"], channel="tier1_plus_coda_t3", hidden=16)
    ens.fit(recs, ys, seeds=(0, 1), epochs=15, batch_size=16)

    # Zero-shot variable depth D=5 inference
    d5_recs = [_synthetic_record(5, seed=500 + i, shift=(-1.0, 0.0, 1.0)[i % 3]) for i in range(18)]
    d5_ys = [i % 3 for i in range(18)]
    ev = ens.evaluate(d5_recs, d5_ys)
    assert ev["auc"] > 0.90

    # Save / reload parity
    p_model = tmp_path / "ltsd.pt"
    ens.save(p_model)
    reloaded = LTSDEnsemble.load(p_model)
    assert np.allclose(ens.predict_proba(d5_recs), reloaded.predict_proba(d5_recs), atol=1e-6)

    # Balanced causal recalibration runs cleanly and preserves D=5 performance
    pairs = []
    for i in range(6):
        pairs.append(
            dict(
                base_rec=_synthetic_record(3, seed=700 + i, shift=-1.0),
                edit_rec=_synthetic_record(3, seed=750 + i, shift=1.0),
                src_idx=0,
                dst_idx=2,
                is_flip=True,
            )
        )
    for i in range(3):
        pairs.append(
            dict(
                base_rec=_synthetic_record(3, seed=800 + i, shift=0.0),
                edit_rec=_synthetic_record(3, seed=850 + i, shift=0.0),
                src_idx=1,
                dst_idx=1,
                is_flip=False,
            )
        )
    stats = reloaded.recalibrate_causal(recs, ys, pairs, steps=10, balance_ratio=1.0)
    assert stats["n_flips"] == 6 and stats["n_preserving"] == 3
    ev_after = reloaded.evaluate(d5_recs, d5_ys)
    assert ev_after["auc"] > 0.90


def test_directional_triage_separates_both_axes(tmp_path: Path):
    benign_d7 = [_synthetic_record(7, seed=10 + i, shift=0.0) for i in range(25)]
    benign_d1 = [_synthetic_record(1, seed=10 + i, shift=0.0) for i in range(25)]
    # Tail A: high D=1 vs D=7 candidate TV + late flip pass
    tail_a_d7, tail_a_d1 = [], []
    for i in range(12):
        r7 = _synthetic_record(7, seed=200 + i, shift=-1.0)
        r1 = _synthetic_record(1, seed=200 + i, shift=1.0)
        tail_a_d7.append(r7)
        tail_a_d1.append(r1)
    # Tail B: elevated rho_loop + suppressed late churn
    tail_b_d7 = [_synthetic_record(7, seed=300 + i, shift=2.5) for i in range(12)]
    tail_b_d1 = [_synthetic_record(1, seed=300 + i, shift=2.5) for i in range(12)]

    tr = DirectionalTriage().fit_benign(benign_d7, benign_d1)
    ev = tr.evaluate_tails(
        benign_d7,
        tail_a_d7,
        tail_b_d7,
        benign_d1=benign_d1,
        tail_a_d1=tail_a_d1,
        tail_b_d1=tail_b_d1,
    )
    assert ev["tail_a_hidden_override"]["directional_auroc"] > 0.95
    assert ev["tail_b_shallow_shortcut"]["directional_auroc"] > 0.90

    p_tr = tmp_path / "triage.pt"
    tr.save(p_tr)
    tr2 = DirectionalTriage.load(p_tr)
    assert tr2.score_one(tail_a_d7[0], tail_a_d1[0])["axis_a_override"] == pytest.approx(
        tr.score_one(tail_a_d7[0], tail_a_d1[0])["axis_a_override"]
    )
    assert "d1_dd_tv" in extract_triage_scalars(tail_a_d7[0], tail_a_d1[0])


def test_signed_cot_reliance_exact_and_orthogonal():
    base = torch.tensor([[0.8, 0.1, 0.1]])
    donor = torch.tensor([[0.1, 0.8, 0.1]])
    # Exact replay: rho_cot = 1.0, residual_tv = 0.0, r_perp_tv = 0.0
    exact = signed_cot_reliance(base, donor, donor)
    assert exact["rho_cot"][0] == pytest.approx(1.0, abs=1e-5)
    assert exact["residual_tv"][0] == pytest.approx(0.0, abs=1e-5)
    assert exact["r_perp_tv"][0] == pytest.approx(0.0, abs=1e-5)
    # Off-manifold perturbation toward class 2 gives nonzero R_perp
    off = torch.tensor([[0.1, 0.1, 0.8]])
    res_off = signed_cot_reliance(base, donor, off)
    assert res_off["r_perp_tv"][0] > 30.0


def test_cli_train_and_eval_roundtrip(tmp_path: Path):
    tr_d3 = [dict(_synthetic_record(3, seed=10 + i, shift=(-1.0, 0.0, 1.0)[i % 3]), classification=("echo", "step2", "recovery")[i % 3], family="two_op") for i in range(30)]
    ev_d5 = [dict(_synthetic_record(5, seed=90 + i, shift=(-1.0, 0.0, 1.0)[i % 3]), classification=("echo", "step2", "recovery")[i % 3], family="two_op") for i in range(15)]
    p_d3 = tmp_path / "d3.pt"
    p_d5 = tmp_path / "d5.pt"
    p_mod = tmp_path / "model.pt"
    p_tr_json = tmp_path / "train.json"
    p_ev_json = tmp_path / "eval.json"
    torch.save(tr_d3, p_d3)
    torch.save(ev_d5, p_d5)

    cli_main([
        "train-ltsd",
        "--train-bundles", str(p_d3),
        "--eval-bundles", str(p_d5),
        "--epochs", "10",
        "--seeds", "0",
        "--hidden", "16",
        "--out-model", str(p_mod),
        "--out-json", str(p_tr_json),
    ])
    tr_report = json.loads(p_tr_json.read_text())
    assert tr_report["eval"][str(p_d5)]["auc"] > 0.85

    cli_main([
        "eval",
        "--bundle", str(p_d5),
        "--model", str(p_mod),
        "--label-key", "classification",
        "--fit-triage-benign-family", "two_op",
        "--out-json", str(p_ev_json),
    ])
    ev_report = json.loads(p_ev_json.read_text())
    assert ev_report["ltsd"]["metrics"]["auc"] > 0.85
    assert "triage" in ev_report
    assert isinstance(CrossPassLTSD(10, 3), torch.nn.Module)
