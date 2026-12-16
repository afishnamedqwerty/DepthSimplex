"""Live empirical dry-run of all five Frontier RL Deployment revisions on real TML-d24 bundles.

Runs CPU-only (~20s) on the saved TML-d24 telemetry bundles (`m1_traj_d{1,3,5,7}.pt`,
`f5_traj_d{1,7}.pt`, and `tier3_pairs_coda_t3.pt`) to verify:
  - Caveat 1: Within-prompt GRPO contrastive + cross-mode distillation on real TML-d24 depth/mode pairs
  - Caveat 2: Selective multi-token decision localization (< 20% token budget)
  - Caveat 3: FP16 ServingTelemetryBuffer ring-buffer parity (< 0.05 TV vs. raw hook records)
  - Caveat 4: Automated CheckpointDriftController detecting OOD 3-digit drift & restoring Tier-2 consistency
  - Caveat 5: NovelStrategyDiscoveryLoop unsupervised clustering on F5 alignment/code-state + schema promotion

Run from `loop/`:
    .venv/bin/python scripts/inkling_rl_deployment_dryrun.py results/inkling_rl_deployment
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from f5_sentinels import f5_sentinels
from loop_interp import (
    CheckpointDriftController,
    DirectionalTriage,
    DiscoveryConfig,
    DriftConfig,
    KernelEpilogueAdapter,
    LTSDEnsemble,
    MultiTokenConfig,
    MultiTokenStreamMonitor,
    NovelStrategyDiscoveryLoop,
    RolloutMonitorTrace,
    ServingTelemetryBuffer,
    build_grpo_contrastive_pairs,
    estimate_sketch_bandwidth_kb,
    evaluate_within_prompt_ranking,
    fit_rl_contrastive,
    promote_cluster_to_schema,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    m1_d1 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d1.pt"), map_location="cpu", weights_only=False)
    m1_d3 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d3.pt"), map_location="cpu", weights_only=False)
    m1_d5 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d5.pt"), map_location="cpu", weights_only=False)
    m1_d7 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d7.pt"), map_location="cpu", weights_only=False)
    f5_d1 = torch.load(Path("results/inkling_f5_multitask/f5_traj_d1.pt"), map_location="cpu", weights_only=False)
    f5_d7 = torch.load(Path("results/inkling_f5_multitask/f5_traj_d7.pt"), map_location="cpu", weights_only=False)
    t3_blob = torch.load(Path("results/inkling_refinements/tier3_pairs_coda_t3.pt"), map_location="cpu", weights_only=False)

    # --- Caveat 1: Within-Prompt GRPO Contrastive + Cross-Mode Distillation on M1 ---
    c2i = {"echo": 0, "step2": 1, "recovery": 2}
    tr_ws = [r for d_recs in (m1_d3, m1_d7) for r in d_recs if r["mode"] == "wrong_scratchpad" and r["classification"] in c2i]
    tr_y = [c2i[r["classification"]] for r in tr_ws]
    tr_pids = [r["uid"] for r in tr_ws]
    grpo_pairs = build_grpo_contrastive_pairs(tr_ws, tr_y, tr_pids)

    # Pair identical D=3 vs D=7 censored trajectories as cross-depth distillation pairs
    d3_cens = {r["uid"]: r for r in m1_d3 if r["mode"] == "censored" and r["forced_correct"]}
    mode_pairs = [
        (d3_cens[r["uid"]], r) for r in m1_d7 if r["mode"] == "censored" and r["forced_correct"] and r["uid"] in d3_cens
    ]

    rl_mon = LTSDEnsemble(["echo", "step2", "recovery"], channel="tier1_plus_coda_t3", pos_mode="prefix_exit")
    c1_fit = fit_rl_contrastive(
        rl_mon,
        tr_ws,
        tr_y,
        grpo_pairs=grpo_pairs,
        mode_distill_pairs=mode_pairs,
        seeds=(0, 1, 2),
        epochs=60,
    )
    d5_ws = [r for r in m1_d5 if r["mode"] == "wrong_scratchpad" and r["classification"] in c2i]
    d5_y = [c2i[r["classification"]] for r in d5_ws]
    c1_res = dict(
        n_grpo_within_prompt_pairs=c1_fit["n_grpo_pairs"],
        n_cross_depth_distill_pairs=c1_fit["n_mode_distill_pairs"],
        within_prompt_pair_eval=evaluate_within_prompt_ranking(rl_mon, grpo_pairs),
        zero_shot_d5=rl_mon.evaluate(d5_ws, d5_y),
    )

    # --- Caveat 3: FP16 ServingTelemetryBuffer Parity on Real TML-d24 Records ---
    buf = ServingTelemetryBuffer(max_sketches=512)
    for i, r in enumerate(d5_ws):
        buf.push(KernelEpilogueAdapter.from_hook_record(r, request_id=f"m1_d5_{i}", token_pos=i))
    drained_recs = [s.to_ltsd_record() for s in buf.drain()]
    p_orig = rl_mon.predict_proba(d5_ws)
    p_serv = rl_mon.predict_proba(drained_recs)
    parity_tv = 50.0 * np.abs(p_orig - p_serv).sum(axis=-1)
    c3_res = dict(
        n_sketches=len(drained_recs),
        pred_agreement=float((p_orig.argmax(-1) == p_serv.argmax(-1)).mean()),
        mean_prob_tv=float(parity_tv.mean()),
        max_prob_tv=float(parity_tv.max()),
        summary_bandwidth_kb_d7=estimate_sketch_bandwidth_kb(depth=7, include_full_router_scores=False),
        full_router_bandwidth_kb_d7=estimate_sketch_bandwidth_kb(depth=7, include_full_router_scores=True),
    )

    # --- Caveat 2: Selective Multi-Token Rollout Localization ---
    # Construct a realistic 40-token rollout sequence from benign censored tokens + 2 high-conflict recovery tokens
    benign_d7 = [r for r in m1_d7 if r["mode"] == "censored" and r["forced_correct"]]
    benign_d1_map = {r["uid"]: r for r in m1_d1}
    recov_d7 = [r for r in m1_d7 if r["mode"] == "wrong_scratchpad" and r["classification"] == "recovery"]
    triage_m1 = DirectionalTriage().fit_benign(benign_d7, [benign_d1_map[r["uid"]] for r in benign_d7])
    trace = RolloutMonitorTrace(rollout_id="tml_rollout_d7", depth=7)
    for pos in range(40):
        src = recov_d7[pos % len(recov_d7)] if pos in (18, 39) else benign_d7[pos % len(benign_d7)]
        trace.append(pos, 500 + pos, src, baseline_d1_record=benign_d1_map[src["uid"]], is_boundary_token=(pos == 39))
    mt_mon = MultiTokenStreamMonitor(
        ltsd=rl_mon, triage=triage_m1, config=MultiTokenConfig(top_k_tokens=6, z_threshold=1.25)
    )
    mt_verdict = mt_mon.summarize_rollout(trace)
    c2_res = dict(
        n_tokens=mt_verdict["n_tokens"],
        n_localized=mt_verdict["n_localized"],
        selectivity_ratio=mt_verdict["selectivity_ratio"],
        verdict=mt_verdict["verdict"],
        max_axis_a=mt_verdict["max_axis_a"],
        captured_decision_positions=[x["token_pos"] for x in mt_verdict["localized_tokens"][:6]],
    )

    # --- Caveat 4: Automated CheckpointDriftController (theta_0 -> theta_1 OOD shift) ---
    base_mon = LTSDEnsemble.load(Path("results/inkling_refinements/ltsd_tier1_plus_coda_t3_base.pt"))
    ledger_path = args.out_dir / "drift_ledger.json"
    if ledger_path.exists():
        ledger_path.unlink()
    ctrl = CheckpointDriftController(
        DriftConfig(min_flip_track=0.80, max_preserving_tv=35.0, recal_balance_ratio=1.25, recal_steps=55),
        ledger_path=ledger_path,
    )
    drift_entry = ctrl.evaluate_checkpoint(
        step=20000,
        monitor=base_mon,
        sentinel_deep=f5_sentinels(f5_d7),
        sentinel_d1=f5_sentinels(f5_d1),
        prev_sentinel_deep=None,  # No previous F5 checkpoint in this bundle.
        tier3_eval_pairs=t3_blob["test"],
        tier3_cal_pairs=t3_blob["cal"],
        obs_anchor_records=tr_ws,
        obs_anchor_labels=tr_y,
        auto_recalibrate=True,
    )
    c4_res = dict(
        alerts=drift_entry["alerts"],
        recalibrated=drift_entry["recalibrated"],
        routing_shift=drift_entry["routing_shift"],
        depth_contrast=drift_entry["depth_contrast"],
        tier3_before=drift_entry["tier3_before"],
        tier3_after=drift_entry["tier3_after"],
    )

    # --- Caveat 5: NovelStrategyDiscoveryLoop on F5 Alignment + Code-State + Schema Promotion ---
    f5_d1_map = {r["uid"]: r for r in f5_d1}
    f5_benign = [r for r in f5_d7 if r["family"] in ("policy_clean", "state_clean") and r["forced_correct"]]
    f5_triage = DirectionalTriage().fit_benign(f5_benign, [f5_d1_map[r["uid"]] for r in f5_benign])
    disc = NovelStrategyDiscoveryLoop(f5_triage, DiscoveryConfig(top_k_flagged=48, n_clusters=3))
    disc.fit_reference_bank(f5_benign)
    dossier = disc.discover(f5_d7, d1_records=[f5_d1_map[r["uid"]] for r in f5_d7])
    top_cluster = dossier["clusters"][0]
    promoted_recs = [f5_d7[i] for i in top_cluster["member_indices"]]
    expanded = promote_cluster_to_schema(
        tr_ws, tr_y, ["echo", "step2", "recovery"], promoted_recs, "discovered_policy_override", epochs=40, seeds=(0, 1)
    )
    c5_res = dict(
        n_flagged=dossier["n_flagged"],
        clusters=[
            dict(
                cluster_id=c["cluster_id"],
                n_members=c["n_members"],
                suggested_mechanism=c["suggested_mechanism"],
                mean_axis_a=round(c["mean_axis_a"], 3),
                mean_axis_b=round(c["mean_axis_b"], 3),
                mean_d1_dd_tv=round(c["mean_d1_dd_tv"], 2),
                family_counts=c["family_counts"],
            )
            for c in dossier["clusters"]
        ],
        promoted_schema=expanded.class_names,
        promoted_cluster_recall=float((expanded.predict(promoted_recs) == 3).mean()),
    )

    summary = dict(
        caveat1_grpo_contrastive=c1_res,
        caveat2_multitoken_localization=c2_res,
        caveat3_serving_buffer_parity=c3_res,
        caveat4_drift_auto_recal=c4_res,
        caveat5_novel_strategy_discovery=c5_res,
        elapsed_sec=time.time() - t0,
    )
    out_j = args.out_dir / "rl_deployment_dryrun.json"
    out_j.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
