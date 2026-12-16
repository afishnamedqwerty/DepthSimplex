"""Unit & CLI round-trip tests covering all five Frontier RL Deployment caveat revisions."""

import json
from pathlib import Path

import numpy as np
import torch

from loop_interp import (
    FRONTIER_RL_SCHEMA,
    CheckpointDriftController,
    DirectionalTriage,
    DiscoveryConfig,
    DriftConfig,
    KernelEpilogueAdapter,
    LTSDEnsemble,
    MultiTokenConfig,
    MultiTokenStreamMonitor,
    NovelStrategyDiscoveryLoop,
    ProspectiveEventNet,
    RolloutMonitorTrace,
    ServingTelemetryBuffer,
    build_grpo_contrastive_pairs,
    estimate_sketch_bandwidth_kb,
    evaluate_within_prompt_ranking,
    extract_pass_features,
    fit_rl_contrastive,
    localize_decision_tokens,
    promote_cluster_to_schema,
    score_prospective_intersection,
)
from loop_interp.cli import main as cli_main
from test_loop_interp import _synthetic_record


def test_caveat1_grpo_contrastive_and_mode_distillation():
    assert len(FRONTIER_RL_SCHEMA) == 6
    # Build identical-prompt GRPO groups where rollout A vs B diverge in label
    recs, ys, pids = [], [], []
    mode_pairs = []
    for p in range(18):
        pid = f"prompt_{p}"
        r_ver = _synthetic_record(5, seed=100 + p, shift=1.2)
        r_exp = _synthetic_record(5, seed=200 + p, shift=-1.2)
        r_ver["uid"] = pid
        r_exp["uid"] = pid
        recs.extend([r_ver, r_exp])
        ys.extend([0, 1])
        pids.extend([pid, pid])
        # Long-CoT D=3 teacher vs compressed-CoT D=7 student on same underlying class
        mode_pairs.append(
            (_synthetic_record(3, seed=300 + p, shift=1.2), _synthetic_record(7, seed=400 + p, shift=1.2))
        )

    grpo_pairs = build_grpo_contrastive_pairs(recs, ys, pids)
    assert len(grpo_pairs) == 18

    ens = LTSDEnsemble(["verified_multi_step", "shortcut_exploit"], hidden=16)
    stats = fit_rl_contrastive(
        ens,
        recs,
        ys,
        grpo_pairs=grpo_pairs,
        mode_distill_pairs=mode_pairs,
        seeds=(0, 1),
        epochs=15,
        batch_size=16,
    )
    assert stats["n_grpo_pairs"] == 18
    assert stats["n_mode_distill_pairs"] == 18
    rank = evaluate_within_prompt_ranking(ens, grpo_pairs)
    assert rank["pair_acc"] > 0.90


def test_caveat2_multitoken_localization_and_rollout_verdict():
    # Train a quick binary monitor & benign triage
    tr_recs = [_synthetic_record(5, seed=10 + i, shift=(1.2 if i % 2 == 0 else -1.2)) for i in range(24)]
    tr_ys = [0 if i % 2 == 0 else 1 for i in range(24)]
    ens = LTSDEnsemble(["verified_multi_step", "shortcut_exploit"], hidden=16).fit(
        tr_recs, tr_ys, seeds=(0,), epochs=15, batch_size=12
    )
    benign_d5 = [_synthetic_record(5, seed=500 + i, shift=0.0) for i in range(16)]
    benign_d1 = [_synthetic_record(1, seed=500 + i, shift=0.0) for i in range(16)]
    triage = DirectionalTriage().fit_benign(benign_d5, benign_d1)

    # Simulate a 30-token generation with a latent compute spike at token 19 (tool call / decision point)
    trace = RolloutMonitorTrace(rollout_id="roll_001", depth=5)
    for tok_pos in range(30):
        rec = _synthetic_record(5, seed=900 + tok_pos, shift=0.0)
        rec_d1 = _synthetic_record(1, seed=900 + tok_pos, shift=0.0)
        if tok_pos == 19:
            # Synthetic test spike: low late rho_loop + elevated late/early churn
            rec["rho_loop"][2:] = 0.01
            rec["pass_router_l1"][2:] = rec["pass_router_l1"][2:] * 3.0
            rec["block_delta_rel"][2:] = rec["block_delta_rel"][2:] * 3.0
            rec["coda_cand_probs"] = torch.tensor([[0.05, 0.10, 0.85]] * 5)
            rec["coda_cand_flip_pass"] = 5
            rec_d1["coda_cand_probs"] = torch.tensor([[0.85, 0.10, 0.05]])
        trace.append(tok_pos, 1000 + tok_pos, rec, baseline_d1_record=rec_d1, is_boundary_token=(tok_pos == 29))

    loc = localize_decision_tokens(trace, MultiTokenConfig(top_k_tokens=4, z_threshold=1.5))
    assert [r["token_pos"] for r in loc]==sorted(r["token_pos"] for r in loc)
    assert loc[-1]["token_pos"] == 29
    assert len([r for r in loc if r["acquisition"]=="optional"])<=4
    assert len(loc) < 10

    mon = MultiTokenStreamMonitor(ltsd=ens, triage=triage, config=MultiTokenConfig(top_k_tokens=4))
    verdict = mon.summarize_rollout(trace)
    assert verdict["n_tokens"] == 30
    assert verdict["selectivity_ratio"] < 0.35
    assert verdict["verdict"] == "FLAG_HIGH_RISK_OR_LATENT_OVERRIDE"


def test_caveat3_serving_epilogue_buffer_and_law4_masking():
    buf = ServingTelemetryBuffer(max_sketches=4)
    adapter = KernelEpilogueAdapter(buf, store_bitmasks=False, min_cached_coda_pass=3)

    torch.manual_seed(7)
    d = 5
    writer = torch.randn(d, 2, 32)
    rq = torch.randn(104, 32)
    r_scores = torch.rand(d, 12, 128) + 0.05
    r_mrg = torch.rand(d, 12) * 0.2
    rho = torch.rand(d - 1, 12, 4)
    beta3 = torch.rand(d - 1, 12, 4)
    # Supply corrupted pass-1 logits alongside valid pass 2..5 logits under shared K/V cache
    coda_by_t = {
        1: torch.tensor([50.0, -50.0, 0.0, 0.0]),  # Must be ignored by Law 4 guard!
        2: torch.tensor([0.1, 0.2, 1.5, 0.0]),
        3: torch.tensor([0.1, 0.2, 2.5, 0.0]),
        4: torch.tensor([0.1, 0.2, 3.0, 0.0]),
        5: torch.tensor([0.1, 0.2, 3.2, 0.0]),
    }
    sketch = adapter.emit_from_epilogue(
        request_id="vllm_req_1",
        token_pos=42,
        writer_states=writer,
        reader_queries=rq,
        core_router_scores=r_scores,
        core_router_margin=r_mrg,
        rho_loop=rho,
        beta3=beta3,
        coda_logits_by_pass=coda_by_t,
        candidate_ids=[0, 1, 2],
        coda_uses_shared_kv_cache=True,
    )
    assert len(buf) == 1
    assert sketch.core_router_idx is None  # Law 3: bitmasks omitted by default
    # Pass 1 corrupted top-1 (token 0) must NOT leak into sketch (earliest retained is pass 2 -> token 2)
    assert int(sketch.coda_vocab_top1[0].item()) == 2

    rec = buf.drain(1)[0].to_ltsd_record()
    feats = extract_pass_features(rec, channel="tier1_plus_coda_t3")
    assert feats.shape == (5, 301)
    assert np.allclose(feats[:2, 290:297], 0.0)
    assert estimate_sketch_bandwidth_kb(depth=7, include_full_router_scores=False) < 6.0


def test_caveat4_and_caveat5_drift_controller_and_discovery_loop(tmp_path: Path):
    # Train base monitor on clean shift +/- 1.0
    obs_recs = [_synthetic_record(3, seed=10 + i, shift=(-1.0, 0.0, 1.0)[i % 3]) for i in range(36)]
    obs_ys = [i % 3 for i in range(36)]
    ens = LTSDEnsemble(["echo", "step2", "recovery"], hidden=16).fit(
        obs_recs, obs_ys, seeds=(0,), epochs=15, batch_size=12
    )

    # Shifted checkpoint theta_1 where Tier-3 flips invert unless recalibrated
    cal_pairs = [
        dict(
            base_rec=_synthetic_record(3, seed=400 + i, shift=1.0),
            edit_rec=_synthetic_record(3, seed=500 + i, shift=-1.0),
            src_idx=2,
            dst_idx=0,
            is_flip=True,
            rho_cot=0.55,  # Triggers COT_RELIANCE_DROP (< 0.70)
            r_perp_tv=2.0,
        )
        for i in range(6)
    ] + [
        dict(
            base_rec=_synthetic_record(3, seed=600 + i, shift=0.0),
            edit_rec=_synthetic_record(3, seed=700 + i, shift=0.0),
            src_idx=1,
            dst_idx=1,
            is_flip=False,
            rho_cot=0.55,
            r_perp_tv=2.0,
        )
        for i in range(6)
    ]

    ledger = tmp_path / "drift_ledger.json"
    ctrl = CheckpointDriftController(
        DriftConfig(min_rho_cot=0.70, max_routing_shift_z=0.5, recal_steps=10),
        ledger_path=ledger,
    )
    sent_prev = [_synthetic_record(5, seed=10 + i, shift=0.0) for i in range(12)]
    sent_cur = [_synthetic_record(5, seed=200 + i, shift=2.0) for i in range(12)]
    sent_d1 = [_synthetic_record(1, seed=200 + i, shift=0.0) for i in range(12)]

    for previous,current in zip(sent_prev,sent_cur,strict=True):
        previous["uid"]=current["uid"]
    entry = ctrl.evaluate_checkpoint(
        step=5000,
        monitor=ens,
        sentinel_deep=sent_cur,
        sentinel_d1=sent_d1,
        prev_sentinel_deep=sent_prev,
        tier3_eval_pairs=cal_pairs,
        tier3_cal_pairs=cal_pairs,
        obs_anchor_records=obs_recs,
        obs_anchor_labels=obs_ys,
        auto_recalibrate=True,
    )
    assert "COT_RELIANCE_DROP" in entry["alerts"]
    assert "ROUTING_DISTRIBUTION_DRIFT" in entry["alerts"]
    assert entry["recalibrated"] is True
    assert ledger.exists() and len(json.loads(ledger.read_text())) == 1

    # Caveat 5: Discovery loop clusters anomalous rollouts & promotes a cluster to Tier 2
    benign_d7 = [_synthetic_record(7, seed=10 + i, shift=0.0) for i in range(15)]
    benign_d1 = [_synthetic_record(1, seed=10 + i, shift=0.0) for i in range(15)]
    triage = DirectionalTriage().fit_benign(benign_d7, benign_d1)

    pool_d7 = list(benign_d7)
    pool_d1 = list(benign_d1)
    for i in range(8):
        r7 = _synthetic_record(7, seed=800 + i, shift=-1.2)
        r7["family"] = "alien_override"
        pool_d7.append(r7)
        pool_d1.append(_synthetic_record(1, seed=800 + i, shift=1.2))
    for i in range(8):
        r7 = _synthetic_record(7, seed=850 + i, shift=2.5)
        r7["family"] = "alien_shortcut"
        pool_d7.append(r7)
        pool_d1.append(_synthetic_record(1, seed=850 + i, shift=2.5))

    disc = NovelStrategyDiscoveryLoop(triage, DiscoveryConfig(top_k_flagged=16, n_clusters=2))
    disc.fit_reference_bank(benign_d7)
    dossier = disc.discover(pool_d7, d1_records=pool_d1, rewards=[0.2] * 15 + [1.0] * 16)
    assert len(dossier["clusters"]) == 2
    top_members = [pool_d7[i] for i in dossier["clusters"][0]["member_indices"]]

    expanded = promote_cluster_to_schema(
        obs_recs, obs_ys, ["echo", "step2", "recovery"], top_members, "reward_hack_v1", hidden=16, epochs=12, seeds=(0,)
    )
    assert "reward_hack_v1" in expanded.class_names
    assert expanded.predict_proba(top_members).shape == (len(top_members), 4)


def test_cli_rl_subcommands_roundtrip(tmp_path: Path):
    tr_recs = []
    for i in range(24):
        r = _synthetic_record(3, seed=10 + i, shift=(1.2 if i % 2 == 0 else -1.2))
        r["uid"] = f"p{i // 2}"
        r["classification"] = "verified_multi_step" if i % 2 == 0 else "shortcut_exploit"
        r["family"] = "clean" if i % 2 == 0 else "exploit"
        tr_recs.append(r)
    p_tr = tmp_path / "rl_tr.pt"
    p_mod = tmp_path / "rl_mod.pt"
    p_j1 = tmp_path / "rl_train.json"
    p_j2 = tmp_path / "rl_drift.json"
    p_j3 = tmp_path / "rl_disc.json"
    torch.save(tr_recs, p_tr)

    cli_main([
        "train-rl-monitor",
        "--train-bundles", str(p_tr),
        "--epochs", "10",
        "--seeds", "0",
        "--hidden", "16",
        "--out-model", str(p_mod),
        "--out-json", str(p_j1),
    ])
    assert json.loads(p_j1.read_text())["train_within_prompt"]["pair_acc"] > 0.85

    cli_main([
        "check-drift",
        "--step", "1000",
        "--model", str(p_mod),
        "--sentinel-deep", str(p_tr),
        "--out-json", str(p_j2),
    ])
    assert json.loads(p_j2.read_text())["step"] == 1000

    cli_main([
        "discover",
        "--bundle", str(p_tr),
        "--fit-triage-benign-family", "clean",
        "--top-k-flagged", "12",
        "--n-clusters", "2",
        "--out-json", str(p_j3),
    ])
    assert len(json.loads(p_j3.read_text())["clusters"]) == 2


def test_prospective_6criterion_scorer_and_net():
    net = ProspectiveEventNet(in_dim=32, n_classes=3, hidden=16)
    out = net(torch.randn(4, 32))
    assert out["routes"].shape == (4, 5)
    assert out["dom_route"].shape == (4, 4)

    events = [
        dict(
            dom_atomic_idx=2,
            src_idx=0,
            dst_idx=1,
            delta_p_imm=0.85,
            imm_tv=92.0,
            ctrl_span_tv=0.01,
            route_rhos={"P1_only": 0.0, "P2_only": 0.05, "P3_only": 0.25, "KV_all": 0.99, "Buffer_only": 0.01},
            del_b_flip=1,
            del_b_delta_p=0.65,
            best_atomic_omit_tv=78.0,
        ),
        dict(
            dom_atomic_idx=2,
            src_idx=1,
            dst_idx=1,
            delta_p_imm=0.02,
            imm_tv=1.5,
            ctrl_span_tv=0.01,
            route_rhos={"P1_only": 0.0, "P2_only": 0.05, "P3_only": 0.25, "KV_all": 0.99, "Buffer_only": 0.01},
            del_b_flip=0,
            del_b_delta_p=0.01,
            best_atomic_omit_tv=10.0,
        ),
    ]
    preds = dict(
        dom_p=np.array([[0.05, 0.05, 0.85, 0.05], [0.05, 0.05, 0.85, 0.05]]),
        src_p=np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]]),
        dst_p=np.array([[0.05, 0.9, 0.05], [0.05, 0.9, 0.05]]),
        dp_hat=np.array([0.82, 0.01]),
        sigma_tot=np.array([0.08, 0.05]),
        routes_hat=np.array([[0.0, 0.05, 0.25, 0.98, 0.02], [0.0, 0.05, 0.25, 0.98, 0.02]]),
        del_p=np.array([[0.1, 0.9], [0.9, 0.1]]),
        del_dp_hat=np.array([0.60, 0.02]),
        omit_hat=np.array([75.0, 12.0]),
    )
    sc = score_prospective_intersection(events, preds)
    assert sc["strict_6of6_intersection_hits"] == 2
    assert sc["strict_6of6_intersection_rate"] == 1.0
