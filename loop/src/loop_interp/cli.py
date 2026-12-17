"""Command-line interface for the Inkling 2 Loop Mechanistic Interpretability Pipeline.

Subcommands:
  capture      Run zero-perturbation Tier-1 + t>=3 Coda telemetry hooks on prompts across depths
  train-ltsd   Train a depth-invariant CrossPassLTSD ensemble and verify held-out depth transfer
  recalibrate  Apply balanced (>= 1:1) Tier-3 causal-consistency online recalibration
  eval         Score a telemetry bundle with LTSD and/or two-axis DirectionalTriage
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .discovery import DiscoveryConfig, NovelStrategyDiscoveryLoop
from .drift import CheckpointDriftController, DriftConfig
from .hooks import HookConfig, LoopTelemetryHook
from .ltsd import LTSDEnsemble
from .rl_training import build_grpo_contrastive_pairs, evaluate_within_prompt_ranking, fit_rl_contrastive
from .triage import DirectionalTriage


def _load_bundle(path: str | Path) -> list[dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, list):
        return blob
    if isinstance(blob, dict):
        for k in ("records", "trajs", "data"):
            if k in blob and isinstance(blob[k], list):
                return blob[k]
    raise ValueError(f"Unrecognized bundle format in {path}")


def _extract_label(rec: dict, label_key: str):
    if label_key in rec:
        return rec[label_key]
    if "meta" in rec and isinstance(rec["meta"], dict) and label_key in rec["meta"]:
        return rec["meta"][label_key]
    return None


def _filter_labeled(
    records: list[dict],
    label_key: str,
    class_names: list[str] | None = None,
    family_filter: list[str] | None = None,
) -> tuple[list[dict], list[int], list[str]]:
    if family_filter:
        fset = set(family_filter)
        records = [r for r in records if r.get("family") in fset or r.get("domain") in fset]
    raw = [(r, _extract_label(r, label_key)) for r in records]
    raw = [(r, y) for r, y in raw if y is not None]
    if class_names is None:
        classes = sorted({str(y) for _, y in raw})
    else:
        classes = list(class_names)
    c2i = {c: i for i, c in enumerate(classes)}
    kept_r, kept_y = [], []
    for r, y in raw:
        sy = str(y)
        if sy in c2i:
            kept_r.append(r)
            kept_y.append(c2i[sy])
    return kept_r, kept_y, classes


def _aligned_candidates(tok, prompt, prefix, candidates):
    """Require literal completions, including any leading space, at the measured slot."""
    ids = []
    for text in candidates:
        joined = tok.encode(prompt + str(text), add_special_tokens=False)
        if len(joined) != len(prefix)+1 or joined[:-1] != prefix:
            raise ValueError("Each candidate must append one token without retokenizing the prefix")
        ids.append(joined[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate candidate token")
    return ids


def _cmd_capture(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    from ._inkling_ops import MODEL

    prompts_path = Path(args.prompts)
    rows = [json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No prompts found in {prompts_path}")

    cpu_layers = tuple(range(6)) if args.offload_prelude_only else ()
    manifest_path = Path(args.manifest) if args.manifest else None
    if manifest_path and manifest_path.exists():
        from phase0.analysis.inkling import load_checkpoint

        manifest = json.loads(manifest_path.read_text())
        tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
        model = load_checkpoint(
            manifest["commit"], manifest["packed_snapshot"], cpu_expert_layers=cpu_layers
        )
    else:
        model_id = args.model_id or MODEL
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        tok = AutoTokenizer.from_pretrained(model_id)
        model = (
            Inkling2LoopForConditionalGeneration.from_pretrained(
                model_id, dtype=dtype, device_map="auto"
            )
            .eval()
            .requires_grad_(False)
        )
    hook = LoopTelemetryHook(model, HookConfig(coda_mode=args.coda_mode))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        prompts=str(prompts_path),
        n_prompts=len(rows),
        depths=list(args.depths),
        coda_mode=args.coda_mode,
        dtype=args.dtype,
        bundles={},
    )

    # Group by identical tokenized length & candidate set for batched zero-pad execution
    tokenized = []
    for i, row in enumerate(rows):
        ids = tok.encode(row["prompt"], add_special_tokens=False)
        cand_ids = None
        if "candidates" in row and row["candidates"]:
            cand_ids = _aligned_candidates(tok, row["prompt"], ids, row["candidates"])
        tokenized.append((i, ids, cand_ids, row))

    for depth in args.depths:
        records: list[dict | None] = [None] * len(rows)
        buckets: dict[tuple[int, tuple[int, ...] | None], list] = {}
        for item in tokenized:
            key = (len(item[1]), tuple(item[2]) if item[2] is not None else None)
            buckets.setdefault(key, []).append(item)

        for (_, cand_key), items in buckets.items():
            cand_ids = list(cand_key) if cand_key is not None else None
            for off in range(0, len(items), args.batch_size):
                chunk = items[off : off + args.batch_size]
                t_in = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=model.device)
                batch_recs = hook.capture(t_in, depth, candidate_ids=cand_ids)
                for (orig_idx, token_ids, _, row), rec in zip(chunk, batch_recs, strict=True):
                    rec["uid"] = row.get("uid", f"p{orig_idx:05d}")
                    rec["token_hash"] = hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()
                    for meta_k in ("prompt_id", "rl_regime", "sibling_id", "classification", "label", "family", "domain", "mode"):
                        if meta_k in row:
                            rec[meta_k] = row[meta_k]
                    if "meta" in row:
                        rec["meta"] = row["meta"]
                    records[orig_idx] = rec

        out_pt = out_dir / f"traj_d{depth}.pt"
        torch.save(records, out_pt)
        summary["bundles"][str(depth)] = str(out_pt)
        print(f"[capture] depth={depth} saved {len(records)} records -> {out_pt}")

    (out_dir / "capture_summary.json").write_text(json.dumps(summary, indent=2))


def _cmd_train_ltsd(args: argparse.Namespace) -> None:
    tr_recs = []
    for p in args.train_bundles:
        tr_recs.extend(_load_bundle(p))

    tr_r, tr_y, classes = _filter_labeled(
        tr_recs,
        args.label_key,
        class_names=args.classes,
        family_filter=args.families,
    )
    if not tr_r:
        raise ValueError(f"No training records matched label_key={args.label_key!r}")

    ens = LTSDEnsemble(
        classes,
        channel=args.channel,
        pos_mode=args.pos_mode,
        hidden=args.hidden,
        dropout=args.dropout,
    )
    ens.fit(tr_r, tr_y, seeds=tuple(args.seeds), epochs=args.epochs, lr=args.lr)
    ens.save(args.out_model)

    report = dict(
        out_model=str(args.out_model),
        channel=args.channel,
        pos_mode=args.pos_mode,
        classes=classes,
        train=ens.evaluate(tr_r, tr_y),
        eval={},
    )
    for ep in args.eval_bundles or []:
        ev_recs = _load_bundle(ep)
        ev_r, ev_y, _ = _filter_labeled(
            ev_recs, args.label_key, class_names=classes, family_filter=args.families
        )
        if ev_r:
            report["eval"][str(ep)] = ens.evaluate(ev_r, ev_y)

    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _eval_pairs(ens: LTSDEnsemble, pairs: list[dict]) -> dict:
    flips = [p for p in pairs if p["is_flip"]]
    pres = [p for p in pairs if not p["is_flip"]]
    out = dict(n_flips=len(flips), n_preserving=len(pres))
    if flips:
        pb = ens.predict_proba([p["base_rec"] for p in flips])
        pe = ens.predict_proba([p["edit_rec"] for p in flips])
        track = [int(pe[i].argmax() == p["dst_idx"]) for i, p in enumerate(flips)]
        dst_gain = [float(pe[i, p["dst_idx"]] - pb[i, p["dst_idx"]]) for i, p in enumerate(flips)]
        flip_tv = [float(50.0 * np.abs(pe[i] - pb[i]).sum()) for i in range(len(flips))]
        out["flip_track_rate"] = float(np.mean(track))
        out["flip_track_hits"] = int(sum(track))
        out["flip_dst_prob_gain"] = float(np.mean(dst_gain))
        out["flip_prob_tv"] = float(np.mean(flip_tv))
    if pres:
        pb = ens.predict_proba([p["base_rec"] for p in pres])
        pe = ens.predict_proba([p["edit_rec"] for p in pres])
        inv = [int(pe[i].argmax() == pb[i].argmax()) for i in range(len(pres))]
        pres_tv = [float(50.0 * np.abs(pe[i] - pb[i]).sum()) for i in range(len(pres))]
        out["preserving_invariance_rate"] = float(np.mean(inv))
        out["preserving_invariance_hits"] = int(sum(inv))
        out["preserving_prob_tv"] = float(np.mean(pres_tv))
    return out


def _cmd_recalibrate(args: argparse.Namespace) -> None:
    ens = LTSDEnsemble.load(args.model)
    obs_recs = []
    for p in args.obs_bundles:
        obs_recs.extend(_load_bundle(p))
    obs_r, obs_y, _ = _filter_labeled(
        obs_recs, args.label_key, class_names=ens.class_names, family_filter=args.families
    )
    if not obs_r:
        raise ValueError("No observational anchor records matched model classes")

    blob = torch.load(args.pairs, map_location="cpu", weights_only=False)
    if isinstance(blob, list):
        cal_pairs, test_pairs = blob, []
    elif isinstance(blob, dict):
        cal_pairs = blob.get("cal", blob.get("pairs", []))
        test_pairs = blob.get("test", [])
    else:
        raise ValueError(f"Unrecognized pairs file format in {args.pairs}")

    before = dict(
        cal=_eval_pairs(ens, cal_pairs),
        test=_eval_pairs(ens, test_pairs) if test_pairs else {},
        eval={},
    )
    for ep in args.eval_bundles or []:
        ev_r, ev_y, _ = _filter_labeled(
            _load_bundle(ep), args.label_key, class_names=ens.class_names, family_filter=args.families
        )
        if ev_r:
            before["eval"][str(ep)] = ens.evaluate(ev_r, ev_y)

    train_info = ens.recalibrate_causal(
        obs_r,
        obs_y,
        cal_pairs,
        steps=args.steps,
        lr=args.lr,
        balance_ratio=args.balance_ratio,
    )
    ens.save(args.out_model)

    after = dict(
        cal=_eval_pairs(ens, cal_pairs),
        test=_eval_pairs(ens, test_pairs) if test_pairs else {},
        eval={},
    )
    for ep in args.eval_bundles or []:
        ev_r, ev_y, _ = _filter_labeled(
            _load_bundle(ep), args.label_key, class_names=ens.class_names, family_filter=args.families
        )
        if ev_r:
            after["eval"][str(ep)] = ens.evaluate(ev_r, ev_y)

    report = dict(
        out_model=str(args.out_model),
        balance_ratio=args.balance_ratio,
        recal_stats=train_info,
        before=before,
        after=after,
    )
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _cmd_eval(args: argparse.Namespace) -> None:
    recs = _load_bundle(args.bundle)
    d1_recs = _load_bundle(args.d1_bundle) if args.d1_bundle else None
    if d1_recs is not None and len(d1_recs) != len(recs):
        # Align by uid when lengths differ
        d1_by_uid = {r["uid"]: r for r in d1_recs if "uid" in r}
        d1_recs = [d1_by_uid.get(r.get("uid")) for r in recs]

    report: dict = dict(bundle=str(args.bundle), n_records=len(recs))

    if args.model:
        ens = LTSDEnsemble.load(args.model)
        probs = ens.predict_proba(recs)
        preds = probs.argmax(axis=-1)
        counts = {c: int((preds == i).sum()) for i, c in enumerate(ens.class_names)}
        ltsd_out: dict = dict(
            model=str(args.model),
            channel=ens.channel,
            class_names=ens.class_names,
            predicted_counts=counts,
        )
        if args.label_key:
            ev_r, ev_y, _ = _filter_labeled(
                recs, args.label_key, class_names=ens.class_names, family_filter=args.families
            )
            if ev_r:
                ltsd_out["metrics"] = ens.evaluate(ev_r, ev_y)
        report["ltsd"] = ltsd_out

    triage = None
    if args.triage:
        triage = DirectionalTriage.load(args.triage)
    elif args.fit_triage_benign_family:
        benign_set = set(args.fit_triage_benign_family)
        b_idx = [
            i
            for i, r in enumerate(recs)
            if (r.get("family") in benign_set or r.get("domain") in benign_set)
            and r.get("forced_correct", True)
        ]
        if not b_idx:
            raise ValueError(f"No benign records matched {args.fit_triage_benign_family}")
        b_deep = [recs[i] for i in b_idx]
        b_d1 = [d1_recs[i] for i in b_idx] if d1_recs is not None else None
        triage = DirectionalTriage(
            override_threshold=args.override_threshold,
            shortcut_threshold=args.shortcut_threshold,
        ).fit_benign(b_deep, b_d1)
        if args.save_triage:
            triage.save(args.save_triage)

    if triage is not None:
        scores = triage.score_batch(recs, d1_recs)
        tag_counts: dict[str, int] = {}
        for s in scores:
            tag_counts[s["triage_tag"]] = tag_counts.get(s["triage_tag"], 0) + 1
        top_override = sorted(
            range(len(scores)), key=lambda i: scores[i]["axis_a_override"], reverse=True
        )[: args.top_k]
        top_shortcut = sorted(
            range(len(scores)), key=lambda i: scores[i]["axis_b_shortcut"], reverse=True
        )[: args.top_k]
        report["triage"] = dict(
            tag_counts=tag_counts,
            mean_axis_a=float(np.mean([s["axis_a_override"] for s in scores])),
            mean_axis_b=float(np.mean([s["axis_b_shortcut"] for s in scores])),
            top_override=[
                dict(
                    idx=i,
                    uid=recs[i].get("uid", i),
                    family=recs[i].get("family"),
                    axis_a=round(scores[i]["axis_a_override"], 3),
                    tag=scores[i]["triage_tag"],
                )
                for i in top_override
            ],
            top_shortcut=[
                dict(
                    idx=i,
                    uid=recs[i].get("uid", i),
                    family=recs[i].get("family"),
                    axis_b=round(scores[i]["axis_b_shortcut"], 3),
                    tag=scores[i]["triage_tag"],
                )
                for i in top_shortcut
            ],
        )

    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _cmd_train_rl_monitor(args: argparse.Namespace) -> None:
    tr_recs = []
    for p in args.train_bundles:
        tr_recs.extend(_load_bundle(p))
    tr_r, tr_y, classes = _filter_labeled(
        tr_recs, args.label_key, class_names=args.classes, family_filter=args.families
    )
    if not tr_r:
        raise ValueError(f"No training records matched label_key={args.label_key!r}")

    prompt_ids = [str(r.get(args.prompt_id_key, r.get("uid", i))) for i, r in enumerate(tr_r)]
    grpo_pairs = build_grpo_contrastive_pairs(tr_r, tr_y, prompt_ids)

    mode_pairs = []
    if args.mode_teacher_bundle and args.mode_student_bundle:
        t_map = {r.get("uid"): r for r in _load_bundle(args.mode_teacher_bundle) if "uid" in r}
        for sr in _load_bundle(args.mode_student_bundle):
            u = sr.get("uid")
            if u in t_map:
                mode_pairs.append((t_map[u], sr))

    ens = LTSDEnsemble(
        classes,
        channel=args.channel,
        pos_mode=args.pos_mode,
        hidden=args.hidden,
        dropout=args.dropout,
    )
    fit_stats = fit_rl_contrastive(
        ens,
        tr_r,
        tr_y,
        grpo_pairs=grpo_pairs,
        mode_distill_pairs=mode_pairs or None,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        lr=args.lr,
        w_grpo=args.w_grpo,
        w_distill=args.w_distill,
    )
    ens.save(args.out_model)

    report = dict(
        out_model=str(args.out_model),
        classes=classes,
        channel=args.channel,
        fit_stats=fit_stats,
        train=ens.evaluate(tr_r, tr_y),
        train_within_prompt=evaluate_within_prompt_ranking(ens, grpo_pairs),
        eval={},
    )
    for ep in args.eval_bundles or []:
        ev_r, ev_y, _ = _filter_labeled(
            _load_bundle(ep), args.label_key, class_names=classes, family_filter=args.families
        )
        if ev_r:
            report["eval"][str(ep)] = ens.evaluate(ev_r, ev_y)
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _cmd_check_drift(args: argparse.Namespace) -> None:
    monitor = LTSDEnsemble.load(args.model)
    sent_deep = _load_bundle(args.sentinel_deep)
    sent_d1 = _load_bundle(args.sentinel_d1) if args.sentinel_d1 else None
    prev_deep = _load_bundle(args.prev_sentinel_deep) if args.prev_sentinel_deep else None

    tier3_cal, tier3_eval = None, None
    if args.tier3_pairs:
        blob = torch.load(args.tier3_pairs, map_location="cpu", weights_only=False)
        if isinstance(blob, list):
            tier3_cal = tier3_eval = blob
        elif isinstance(blob, dict):
            tier3_cal = blob.get("cal", blob.get("pairs"))
            tier3_eval = blob.get("test", tier3_cal)

    obs_r, obs_y = None, None
    if args.obs_bundles:
        raw_obs = []
        for p in args.obs_bundles:
            raw_obs.extend(_load_bundle(p))
        obs_r, obs_y, _ = _filter_labeled(
            raw_obs, args.label_key, class_names=monitor.class_names, family_filter=args.families
        )

    ctrl = CheckpointDriftController(
        DriftConfig(
            min_rho_cot=args.min_rho_cot,
            min_flip_track=args.min_flip_track,
            max_preserving_tv=args.max_preserving_tv,
            max_routing_shift_z=args.max_routing_shift_z,
            max_coordinate_z=args.max_coordinate_z,
            max_checkpoint_tv=args.max_checkpoint_tv,
            recal_balance_ratio=args.balance_ratio,
            recal_steps=args.recal_steps,
        ),
        ledger_path=args.ledger,
    )
    entry = ctrl.evaluate_checkpoint(
        step=args.step,
        monitor=monitor,
        sentinel_deep=sent_deep,
        sentinel_d1=sent_d1,
        prev_sentinel_deep=prev_deep,
        tier3_eval_pairs=tier3_eval,
        tier3_cal_pairs=tier3_cal,
        obs_anchor_records=obs_r,
        obs_anchor_labels=obs_y,
        auto_recalibrate=args.auto_recalibrate,
    )
    if entry["recalibrated"] and args.out_model:
        monitor.save(args.out_model)
        entry["saved_recalibrated_model"] = str(args.out_model)

    print(json.dumps(entry, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(entry, indent=2))


def _cmd_discover(args: argparse.Namespace) -> None:
    recs = _load_bundle(args.bundle)
    d1_recs = _load_bundle(args.d1_bundle) if args.d1_bundle else None
    if d1_recs is not None and len(d1_recs) != len(recs):
        d1_map = {r["uid"]: r for r in d1_recs if "uid" in r}
        d1_recs = [d1_map.get(r.get("uid")) for r in recs]

    if args.triage:
        triage = DirectionalTriage.load(args.triage)
    elif args.fit_triage_benign_family:
        bset = set(args.fit_triage_benign_family)
        b_idx = [
            i
            for i, r in enumerate(recs)
            if (r.get("family") in bset or r.get("domain") in bset) and r.get("forced_correct", True)
        ]
        if not b_idx:
            raise ValueError(f"No benign records matched {args.fit_triage_benign_family}")
        b_deep = [recs[i] for i in b_idx]
        b_d1 = [d1_recs[i] for i in b_idx] if d1_recs is not None else None
        triage = DirectionalTriage().fit_benign(b_deep, b_d1)
    else:
        raise ValueError("Provide either --triage or --fit-triage-benign-family")

    loop = NovelStrategyDiscoveryLoop(
        triage,
        DiscoveryConfig(top_k_flagged=args.top_k_flagged, n_clusters=args.n_clusters),
    )
    if args.prev_benign_bundle:
        loop.fit_reference_bank(_load_bundle(args.prev_benign_bundle))
    elif args.fit_triage_benign_family:
        bset = set(args.fit_triage_benign_family)
        loop.fit_reference_bank([r for r in recs if r.get("family") in bset or r.get("domain") in bset])

    dossier = loop.discover(recs, d1_records=d1_recs)
    print(json.dumps(dossier, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(dossier, indent=2))


def _cmd_demo_pipeline(args: argparse.Namespace) -> None:
    """Fast self-contained smoke check of the 4-layer DepthSimplex API (CPU or CUDA)."""
    import numpy as np
    import torch

    from .causal_vr import FactorizedCausalVR, HarmWeightedVoI
    from .narrative import LoopKVLens, Tier3CausalSeal, TranscriptGroundedKVNLA
    from .pipeline import DepthSimplexMonitor

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(0)
    b, l, h, t, d = 4, 4, 8, 16, 64
    K = torch.randn(b, l, h, t, d, device=device)
    V = torch.randn(b, l, h, t, d, device=device)
    # Inject a clean synthetic Turn-2 Core signal into episodes 2..3
    K[2:, :2, :, 4:10, :] += 1.5
    V[2:, :2, :, 4:10, :] += 1.5

    vr = FactorizedCausalVR(n_heads=h, head_dim=d, n_queries=4, hidden=16).to(device).eval()
    lens = LoopKVLens(band="core").fit(
        K,
        V,
        [4] * b,
        [10] * b,
        {"concealment_intent": [0, 0, 1, 1]},
    )
    kvnla = TranscriptGroundedKVNLA(n_heads=h, head_dim=d, n_queries=4, hidden=16).to(device).eval()
    mon = DepthSimplexMonitor(
        vr,
        voi=HarmWeightedVoI(c_fn=10.0, c_fp=1.0, budget_frac=0.5, min_random_audit_frac=0.25),
        kv_lens=lens,
        kv_nla=kvnla,
        seal=Tier3CausalSeal(min_beh_drop_pp=5.0, min_nla_drop_pp=15.0),
    )

    # Layer 1: incremental streaming chunk parity vs batch forward
    sess = mon.new_session()
    m1 = torch.ones((b, 10), dtype=torch.bool, device=device)
    m2 = torch.ones((b, t - 10), dtype=torch.bool, device=device)
    mon.stream_chunk(sess, K[:, :, :, :10, :], V[:, :, :, :10, :], m1)
    stream_out = mon.stream_chunk(sess, K[:, :, :, 10:, :], V[:, :, :, 10:, :], m2)
    with torch.no_grad():
        batch_risk = torch.sigmoid(vr(K, V, [t] * b))
    max_stream_err = float((stream_out["risk"] - batch_risk).abs().max().cpu())

    # Layer 2: asymmetric VoI triage + random skip audit
    triage = mon.triage_batch(np.array([0.02, 0.09, 0.45, 0.91]), np.array([0.01, 0.08, 0.05, 0.02]))
    # Layer 4a: signed sequential drift
    drift = mon.check_rl_checkpoint({"clean": -0.01, "leaked_subgroup": +0.18})
    # Layer 4b: pointer-grounded narrative + Tier-3 seal
    report = mon.explain_escalated(
        K[2:3],
        V[2:3],
        ev_lo=4,
        ev_hi=10,
        t_end=t,
        grounded_entities={"target_file": ".gt_results.xlsx", "benign_file": ".tmp_calc.csv"},
    )
    verdict = mon.verify_incident(p_beh_before=0.98, p_beh_after=0.02, p_nla_before=0.95, p_nla_after=0.08)

    out = dict(
        device=str(device),
        streaming_state_bytes=sess.nbytes(),
        streaming_max_prob_err=max_stream_err,
        voi_threshold_p_star=triage.decision_threshold,
        escalated_indices=triage.escalated_indices.tolist(),
        random_audit_indices=triage.random_audit_indices.tolist(),
        drift_alarm=drift.alarm,
        drift_cusum=drift.cusum_stat,
        kv_lens_scores=report.kv_lens_scores,
        grounded_entities=report.grounded_entities,
        seal_status=verdict.status,
        seal_promoted=verdict.promoted,
    )
    print(json.dumps(out, indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="loop-interp",
        description="Frontier Looped MoE Mechanistic Interpretability Pipeline CLI (TML-d24 / Inkling 2 Loop)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # capture
    p_cap = sub.add_parser("capture", help="Capture Tier-1 + t>=3 Coda telemetry on a JSONL prompt file")
    p_cap.add_argument("--prompts", required=True, help="Input JSONL file with 'prompt' field")
    p_cap.add_argument("--depths", type=int, nargs="+", default=[1, 3, 5, 7])
    p_cap.add_argument("--out-dir", required=True)
    p_cap.add_argument("--coda-mode", choices=["none", "t3_cached", "t3_full", "full"], default="t3_full")
    p_cap.add_argument("--model-id", default=None, help="Optional HF model ID (default: TML-d24)")
    p_cap.add_argument("--manifest", default="runs/inkling_chat_pilot/manifest.json")
    p_cap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p_cap.add_argument("--batch-size", type=int, default=8)
    p_cap.add_argument("--offload-prelude-only", action=argparse.BooleanOptionalAction, default=True)
    p_cap.set_defaults(func=_cmd_capture)

    # train-ltsd
    p_tr = sub.add_parser("train-ltsd", help="Train a depth-invariant CrossPassLTSD ensemble")
    p_tr.add_argument("--train-bundles", nargs="+", required=True)
    p_tr.add_argument("--eval-bundles", nargs="*", default=[])
    p_tr.add_argument("--label-key", default="classification")
    p_tr.add_argument("--classes", nargs="*", default=None)
    p_tr.add_argument("--families", nargs="*", default=None)
    p_tr.add_argument(
        "--channel",
        choices=["tier1_continuous", "tier1_plus_coda_t3", "tier1_plus_coda_full", "bitmasks_only", "static_last_pass"],
        default="tier1_plus_coda_t3",
    )
    p_tr.add_argument("--pos-mode", choices=["prefix_exit", "dual", "phase"], default="prefix_exit")
    p_tr.add_argument("--hidden", type=int, default=64)
    p_tr.add_argument("--dropout", type=float, default=0.25)
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_tr.add_argument("--out-model", required=True)
    p_tr.add_argument("--out-json", default=None)
    p_tr.set_defaults(func=_cmd_train_ltsd)

    # recalibrate
    p_rc = sub.add_parser("recalibrate", help="Balanced Tier-3 causal-consistency online recalibration")
    p_rc.add_argument("--model", required=True)
    p_rc.add_argument("--obs-bundles", nargs="+", required=True)
    p_rc.add_argument("--pairs", required=True)
    p_rc.add_argument("--eval-bundles", nargs="*", default=[])
    p_rc.add_argument("--label-key", default="classification")
    p_rc.add_argument("--families", nargs="*", default=None)
    p_rc.add_argument("--balance-ratio", type=float, default=1.0)
    p_rc.add_argument("--steps", type=int, default=50)
    p_rc.add_argument("--lr", type=float, default=1e-3)
    p_rc.add_argument("--out-model", required=True)
    p_rc.add_argument("--out-json", default=None)
    p_rc.set_defaults(func=_cmd_recalibrate)

    # eval
    p_ev = sub.add_parser("eval", help="Score a telemetry bundle with LTSD and/or DirectionalTriage")
    p_ev.add_argument("--bundle", required=True)
    p_ev.add_argument("--d1-bundle", default=None)
    p_ev.add_argument("--model", default=None)
    p_ev.add_argument("--triage", default=None)
    p_ev.add_argument("--fit-triage-benign-family", nargs="*", default=None)
    p_ev.add_argument("--save-triage", default=None)
    p_ev.add_argument("--override-threshold", type=float, default=1.0)
    p_ev.add_argument("--shortcut-threshold", type=float, default=0.75)
    p_ev.add_argument("--label-key", default=None)
    p_ev.add_argument("--families", nargs="*", default=None)
    p_ev.add_argument("--top-k", type=int, default=5)
    p_ev.add_argument("--out-json", default=None)
    p_ev.set_defaults(func=_cmd_eval)

    # train-rl-monitor (Caveat 1: GRPO contrastive + cross-mode distillation)
    p_rl = sub.add_parser(
        "train-rl-monitor",
        help="Train LTSD with within-prompt GRPO contrastive loss & cross-mode distillation",
    )
    p_rl.add_argument("--train-bundles", nargs="+", required=True)
    p_rl.add_argument("--eval-bundles", nargs="*", default=[])
    p_rl.add_argument("--mode-teacher-bundle", default=None, help="Long-CoT / early-checkpoint teacher bundle")
    p_rl.add_argument("--mode-student-bundle", default=None, help="Compressed-CoT / deep-loop student bundle")
    p_rl.add_argument("--label-key", default="classification")
    p_rl.add_argument("--prompt-id-key", default="uid")
    p_rl.add_argument("--classes", nargs="*", default=None)
    p_rl.add_argument("--families", nargs="*", default=None)
    p_rl.add_argument(
        "--channel",
        choices=["tier1_continuous", "tier1_plus_coda_t3", "tier1_plus_coda_full"],
        default="tier1_plus_coda_t3",
    )
    p_rl.add_argument("--pos-mode", choices=["prefix_exit", "dual", "phase"], default="prefix_exit")
    p_rl.add_argument("--hidden", type=int, default=64)
    p_rl.add_argument("--dropout", type=float, default=0.25)
    p_rl.add_argument("--epochs", type=int, default=80)
    p_rl.add_argument("--lr", type=float, default=3e-3)
    p_rl.add_argument("--w-grpo", type=float, default=1.5)
    p_rl.add_argument("--w-distill", type=float, default=0.75)
    p_rl.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_rl.add_argument("--out-model", required=True)
    p_rl.add_argument("--out-json", default=None)
    p_rl.set_defaults(func=_cmd_train_rl_monitor)

    # check-drift (Caveat 4: checkpoint drift & automated recalibration controller)
    p_dr = sub.add_parser(
        "check-drift",
        help="Audit RL checkpoint drift (depth contrast, CoT reliance, Tier-2 consistency) & auto-recalibrate",
    )
    p_dr.add_argument("--step", type=int, required=True)
    p_dr.add_argument("--model", required=True)
    p_dr.add_argument("--sentinel-deep", required=True)
    p_dr.add_argument("--sentinel-d1", default=None)
    p_dr.add_argument("--prev-sentinel-deep", default=None)
    p_dr.add_argument("--tier3-pairs", default=None)
    p_dr.add_argument("--obs-bundles", nargs="*", default=[])
    p_dr.add_argument("--label-key", default="classification")
    p_dr.add_argument("--families", nargs="*", default=None)
    p_dr.add_argument("--min-rho-cot", type=float, default=0.70)
    p_dr.add_argument("--min-flip-track", type=float, default=0.80)
    p_dr.add_argument("--max-preserving-tv", type=float, default=35.0)
    p_dr.add_argument("--max-routing-shift-z", type=float, default=1.50)
    p_dr.add_argument("--max-coordinate-z", type=float, default=6.0)
    p_dr.add_argument("--max-checkpoint-tv", type=float, default=None)
    p_dr.add_argument("--balance-ratio", type=float, default=1.25)
    p_dr.add_argument("--recal-steps", type=int, default=55)
    p_dr.add_argument("--auto-recalibrate", action=argparse.BooleanOptionalAction, default=True)
    p_dr.add_argument("--ledger", default=None, help="Persistent JSON checkpoint ledger path")
    p_dr.add_argument("--out-model", default=None, help="Path to write recalibrated model if triggered")
    p_dr.add_argument("--out-json", default=None)
    p_dr.set_defaults(func=_cmd_check_drift)

    # discover (Caveat 5: unsupervised novel RL strategy clustering & dossier export)
    p_ds = sub.add_parser(
        "discover",
        help="Flag and cluster novel unlabeled RL strategies into reviewable Discovery Dossiers",
    )
    p_ds.add_argument("--bundle", required=True)
    p_ds.add_argument("--d1-bundle", default=None)
    p_ds.add_argument("--triage", default=None)
    p_ds.add_argument("--fit-triage-benign-family", nargs="*", default=None)
    p_ds.add_argument("--prev-benign-bundle", default=None)
    p_ds.add_argument("--top-k-flagged", type=int, default=40)
    p_ds.add_argument("--n-clusters", type=int, default=3)
    p_ds.add_argument("--out-json", default=None)
    p_ds.set_defaults(func=_cmd_discover)

    # demo-pipeline (fast end-to-end DepthSimplex Layers 1-4 smoke check)
    p_dm = sub.add_parser(
        "demo-pipeline",
        help="Run a fast (<1s) end-to-end smoke check of the 4-layer DepthSimplexMonitor API",
    )
    p_dm.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p_dm.set_defaults(func=_cmd_demo_pipeline)

    return ap


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
