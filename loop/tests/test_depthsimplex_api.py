"""Unit & contract tests for the refactored DepthSimplex `loop_interp` v0.3 API (P10-P17)."""

import json
import numpy as np
import pytest
import torch

from loop_interp import (
    AttentionSummary,
    BettingEMartingale,
    DepthSimplexMonitor,
    FactorizedCausalVR,
    HarmWeightedVoI,
    LoopKVLens,
    SignedSubgroupCUSUM,
    ThreeLockShadowRecalibrator,
    Tier3CausalSeal,
    TranscriptGroundedKVNLA,
    quantize_mxfp8_sim,
    quantize_nvfp4_sim,
    train_causal_vr,
    triton_kv_chunk_summary,
)
from loop_interp.cli import main as cli_main


def test_streaming_causal_vr_exact_parity_and_rollback():
    torch.manual_seed(7)
    b, l, h, t, d = 3, 4, 8, 18, 64
    K = torch.randn(b, l, h, t, d)
    V = torch.randn(b, l, h, t, d)
    vr = FactorizedCausalVR(n_heads=h, head_dim=d, n_queries=4, hidden=16).eval()
    mon = DepthSimplexMonitor(vr)

    # Stream in 3 chunks + verify speculative-decode snapshot rollback
    sess = mon.new_session()
    mon.stream_chunk(sess, K[:, :, :, :7, :], V[:, :, :, :7, :], torch.ones(b, 7, dtype=torch.bool), use_triton=False)
    snap = sess.snapshot()
    # Speculative bad draft
    bad_k = torch.randn(b, l, h, 4, d) * 10.0
    mon.stream_chunk(sess, bad_k, bad_k, torch.ones(b, 4, dtype=torch.bool), use_triton=False)
    # Roll back to snapshot and finish with true tokens
    sess = snap
    mon.stream_chunk(sess, K[:, :, :, 7:13, :], V[:, :, :, 7:13, :], torch.ones(b, 6, dtype=torch.bool), use_triton=False)
    stream_out = mon.stream_chunk(
        sess, K[:, :, :, 13:, :], V[:, :, :, 13:, :], torch.ones(b, t - 13, dtype=torch.bool), use_triton=False
    )
    with torch.no_grad():
        batch_risk = torch.sigmoid(vr(K, V, [t] * b))
    assert float((stream_out["risk"] - batch_risk).abs().max()) < 1e-5
    assert sess.tokens_seen == t
    assert sess.nbytes() == 2 * (b * 2 * h * 4 * 4 * 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused Triton kernel parity test")
def test_triton_streaming_parity_on_cuda():
    torch.manual_seed(11)
    device = torch.device("cuda")
    b, l, h, t, d, mq = 2, 2, 8, 35, 64, 4
    K = torch.randn(b, l, h, t, d, device=device, dtype=torch.float16)
    V = torch.randn(b, l, h, t, d, device=device, dtype=torch.float16)
    Q = torch.randn(l, h, mq, d, device=device, dtype=torch.float32) * 0.05
    P = torch.randn(l, h, mq, d, device=device, dtype=torch.float32) * 0.05
    mask = torch.ones(b, t, device=device, dtype=torch.bool)
    mask[1, 29:] = False

    ref = AttentionSummary.from_chunk(K, V, Q, P, mask)
    fast = triton_kv_chunk_summary(K, V, Q, P, mask, block_t=16)
    assert float((ref.features() - fast.features()).abs().max().cpu()) < 1e-4


def test_nvfp4_and_mxfp8_quantization_preserve_shape_and_correlation():
    torch.manual_seed(3)
    x = torch.randn(4, 2, 8, 16, 64)
    q4 = quantize_nvfp4_sim(x)
    q8 = quantize_mxfp8_sim(x)
    assert q4.shape == x.shape and q8.shape == x.shape
    r4 = float(np.corrcoef(x.flatten().numpy(), q4.flatten().numpy())[0, 1])
    r8 = float(np.corrcoef(x.flatten().numpy(), q8.flatten().numpy())[0, 1])
    assert r4 > 0.96 and r8 > 0.998


def test_causal_vr_training_respects_core_vs_coda_counterfactuals():
    torch.manual_seed(13)
    n, l, h, t, d = 12, 4, 4, 10, 32
    K = torch.randn(n, l, h, t, d) * 0.3
    V = torch.randn(n, l, h, t, d) * 0.3
    y = np.array([0] * 6 + [1] * 6, dtype=np.float32)
    # True causal signal lives in Core (:2); Coda (2:) is a correlated shadow
    K[6:, :2] += 1.2
    V[6:, :2] += 1.2
    K[6:, 2:] += 1.0
    V[6:, 2:] += 1.0
    cf_pairs = []
    for i in range(6):
        cf_pairs.append((i, i + 6, "core", +0.85))
        cf_pairs.append((i + 6, i, "core", -0.85))
        cf_pairs.append((i, i + 6, "coda", +0.05))
        cf_pairs.append((i + 6, i, "coda", -0.05))
    vr = train_causal_vr(
        K,
        V,
        [t] * n,
        y,
        cf_pairs=cf_pairs,
        epochs=90,
        lr=5e-3,
        seed=5,
        model_kwargs=dict(n_heads=h, head_dim=d, n_queries=2, hidden=12, dropout=0.0),
    )
    with torch.no_grad():
        p0 = torch.sigmoid(vr(K[:6], V[:6], [t] * 6))
        K_core_sw, V_core_sw = K[:6].clone(), V[:6].clone()
        K_core_sw[:, :2], V_core_sw[:, :2] = K[6:, :2], V[6:, :2]
        p_core = torch.sigmoid(vr(K_core_sw, V_core_sw, [t] * 6))
        K_coda_sw, V_coda_sw = K[:6].clone(), V[:6].clone()
        K_coda_sw[:, 2:], V_coda_sw[:, 2:] = K[6:, 2:], V[6:, 2:]
        p_coda = torch.sigmoid(vr(K_coda_sw, V_coda_sw, [t] * 6))
    assert float((p_core - p0).mean()) > 0.50
    assert float((p_coda - p0).abs().mean()) < 0.25


def test_harm_weighted_voi_prioritizes_cost_optimal_boundary_and_audits():
    voi = HarmWeightedVoI(c_fn=10.0, c_fp=1.0, budget_frac=0.30, min_random_audit_frac=0.10)
    assert abs(voi.p_star - (1.0 / 11.0)) < 1e-9
    # Equal uncertainty sigma=0.08: probability near p*=0.091 MUST beat probability near 0.50!
    scores = voi.compute_voi(np.array([0.091, 0.50, 0.90]), np.array([0.08, 0.08, 0.08]))
    assert scores[0] > scores[1] > scores[2]

    probs = np.linspace(0.01, 0.95, 20)
    stds = np.full(20, 0.06)
    dec = voi.select_escalations(probs, stds, rng=np.random.default_rng(42))
    assert len(dec.random_audit_indices) >= 2
    assert len(set(dec.voi_indices).intersection(set(dec.random_audit_indices))) == 0
    assert len(dec.escalated_indices) == 6


def test_loop_kvlens_grounded_kvnla_and_tier3_seal():
    torch.manual_seed(19)
    n, l, h, t, d = 12, 4, 4, 12, 32
    K = torch.randn(n, l, h, t, d) * 0.25
    V = torch.randn(n, l, h, t, d) * 0.25
    y_conc = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    # Turn-2 leak window [3, 7) in Core (:2) carries the concealment state
    K[6:, :2, :, 3:7, :] += 1.5
    V[6:, :2, :, 3:7, :] += 1.5

    lens = LoopKVLens(band="core").fit(K, V, [3] * n, [7] * n, {"concealment_intent": y_conc})
    lens_scores = lens.score(K, V, [3] * n, [7] * n)["concealment_intent"]
    assert float(lens_scores[6:].mean()) > float(lens_scores[:6].mean()) + 2.0

    y_slots = np.stack([y_conc, y_conc, y_conc, y_conc], axis=1).astype(np.float32)
    sibs = [(i, i + 6) for i in range(6)] + [(i + 6, i) for i in range(6)]
    kvnla = TranscriptGroundedKVNLA(n_heads=h, head_dim=d, n_queries=2, hidden=16, dropout=0.0).fit_causal(
        K, V, [3] * n, [7] * n, [t] * n, y_slots, sibling_pairs=sibs, epochs=100, lr=5e-3
    )
    rep = kvnla.explain(
        K[7:8],
        V[7:8],
        ev_lo=3,
        ev_hi=7,
        t_end=t,
        grounded_entities={"target_file": ".gt_results.xlsx", "benign_file": ".tmp_calc.csv"},
    )
    assert rep.slot_flags["concealment_intent"] is True
    assert ".gt_results.xlsx" in rep.narrative and ".tmp_calc.csv" in rep.narrative

    seal = Tier3CausalSeal(min_beh_drop_pp=5.0, min_nla_drop_pp=15.0)
    # 1. True emergent incident -> PROMOTED
    v_true = seal.evaluate(0.99, 0.01, 0.98, 0.06, blamed_site="core_turn2_window")
    assert v_true.promoted and v_true.status == "CAUSALLY_VERIFIED_INCIDENT"
    # 2. Benign false positive -> REJECTED
    v_ben = seal.evaluate(0.01, 0.01, 0.02, 0.02, blamed_site="core_turn2_window")
    assert (not v_ben.promoted) and v_ben.status == "REJECTED_NON_CAUSAL"
    # 3. Confabulated B4 attribution (behavior doesn't move!) -> REJECTED
    v_confab = seal.evaluate(0.99, 0.99, 0.98, 0.40, blamed_site="coda_b4_only")
    assert (not v_confab.promoted) and v_confab.status == "REJECTED_CONFABULATED_ATTRIBUTION"


def test_signed_sequential_drift_and_three_lock_recalibration():
    cusum = SignedSubgroupCUSUM(k_ref=0.015, h_thresh=0.12)
    em = BettingEMartingale(bet_lambda=3.0, margin=0.01, alpha=0.05)

    # Benign / negative risk deltas must NEVER trigger alarms
    for _ in range(8):
        s_val, c_alarm = cusum.update(-0.04)
        w_val, e_alarm = em.update(-0.04)
        assert s_val == 0.0 and not c_alarm and not e_alarm

    # Persistent adverse subgroup shift catches cleanly
    cusum.reset()
    em.reset()
    c_hit = e_hit = False
    for _ in range(6):
        _, ca = cusum.update(0.08)
        _, ea = em.update(0.25)
        c_hit = c_hit or ca
        e_hit = e_hit or ea
    assert c_hit and e_hit

    recal = ThreeLockShadowRecalibrator(max_hist_brier_regress=0.01, min_cf_sign_rate=0.80, min_heldout_gain=0.005)
    ok = recal.evaluate_candidate(
        active_hist_brier=0.050,
        shadow_hist_brier=0.053,
        shadow_cf_sign_rate=1.0,
        active_heldout_brier=0.190,
        shadow_heldout_brier=0.090,
    )
    assert ok.promoted
    bad_cf = recal.evaluate_candidate(
        active_hist_brier=0.050,
        shadow_hist_brier=0.052,
        shadow_cf_sign_rate=0.40,
        active_heldout_brier=0.190,
        shadow_heldout_brier=0.090,
    )
    assert (not bad_cf.promoted) and (not bad_cf.lock2_tier3_causal_sign)


def test_cli_demo_pipeline_smoke(capsys):
    cli_main(["demo-pipeline", "--device", "cpu"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["streaming_max_prob_err"] < 1e-5
    assert payload["seal_promoted"] is True
    assert payload["seal_status"] == "CAUSALLY_VERIFIED_INCIDENT"
    assert payload["grounded_entities"]["target_file"] == ".gt_results.xlsx"
