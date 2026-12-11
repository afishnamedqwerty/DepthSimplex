"""Command-line interface for the LoomFormer Mechanistic Interpretability Pipeline (`loom-interp`).

Subcommands:
  inspect-model  Introspect a LoomPythia / LoomFormer / mHC checkpoint and dump its dual-stream map
  capture        Run zero-perturbation dual-stream telemetry hooks on a JSONL prompt file
  train-lsd      Train a CrossLayerLSD ensemble (dual_stream_plus_exit / vector_only / matrix_only)
  recalibrate    Run balanced (>= 1:1) Tier-3 causal-consistency online recalibration
  eval           Score a telemetry bundle with LSD and/or LoomDirectionalTriage
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .hooks import LoomHookConfig, LoomTelemetryHook
from .lsd import LSDEnsemble
from .model import LOOM_DEFAULT_MODEL, inspect_loom_architecture, load_loom_model
from .triage import LoomDirectionalTriage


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
    classes = sorted({str(y) for _, y in raw}) if class_names is None else list(class_names)
    c2i = {c: i for i, c in enumerate(classes)}
    kept_r, kept_y = [], []
    for r, y in raw:
        sy = str(y)
        if sy in c2i:
            kept_r.append(r)
            kept_y.append(c2i[sy])
    return kept_r, kept_y, classes


def _cmd_inspect_model(args: argparse.Namespace) -> None:
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model, _ = load_loom_model(args.model_id, dtype=dtype)
    arch = inspect_loom_architecture(model).to_dict()
    arch["model_id"] = args.model_id
    print(json.dumps(arch, indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(arch, indent=2))


def _cmd_capture(args: argparse.Namespace) -> None:
    prompts_path = Path(args.prompts)
    rows = [json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No prompts found in {prompts_path}")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model, tok = load_loom_model(args.model_id, dtype=dtype)
    hook = LoomTelemetryHook(
        model,
        LoomHookConfig(capture_early_exit=args.early_exit, min_exit_layer=args.min_exit_layer),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenized = []
    for i, row in enumerate(rows):
        ids = tok.encode(row["prompt"], add_special_tokens=False)
        cand_ids = None
        if "candidates" in row and row["candidates"]:
            cand_ids = [tok.encode(str(c), add_special_tokens=False)[-1] for c in row["candidates"]]
        tokenized.append((i, ids, cand_ids, row))

    records: list[dict | None] = [None] * len(rows)
    buckets: dict[tuple[int, tuple[int, ...] | None], list] = {}
    for item in tokenized:
        key = (len(item[1]), tuple(item[2]) if item[2] is not None else None)
        buckets.setdefault(key, []).append(item)

    dev = next(model.parameters()).device
    for (_, cand_key), items in buckets.items():
        cand_ids = list(cand_key) if cand_key is not None else None
        for off in range(0, len(items), args.batch_size):
            chunk = items[off : off + args.batch_size]
            t_in = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=dev)
            batch_recs = hook.capture(t_in, candidate_ids=cand_ids)
            for (orig_idx, _, _, row), rec in zip(chunk, batch_recs, strict=True):
                rec["uid"] = row.get("uid", f"p{orig_idx:05d}")
                rec["model_id"] = args.model_id
                for meta_k in ("classification", "label", "family", "domain", "mode"):
                    if meta_k in row:
                        rec[meta_k] = row[meta_k]
                if "meta" in row:
                    rec["meta"] = row["meta"]
                records[orig_idx] = rec

    out_pt = out_dir / "loom_traj.pt"
    torch.save(records, out_pt)
    summary = dict(
        model_id=args.model_id,
        arch=hook.arch.to_dict(),
        n_records=len(records),
        bundle=str(out_pt),
    )
    (out_dir / "capture_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[capture] saved {len(records)} records -> {out_pt}")


def _cmd_train_lsd(args: argparse.Namespace) -> None:
    tr_recs = []
    for p in args.train_bundles:
        tr_recs.extend(_load_bundle(p))
    tr_r, tr_y, classes = _filter_labeled(tr_recs, args.label_key, args.classes, args.families)
    if not tr_r:
        raise ValueError(f"No training records matched label_key={args.label_key!r}")

    ens = LSDEnsemble(
        classes,
        channel=args.channel,
        pos_mode=args.pos_mode,
        min_exit_layer=args.min_exit_layer,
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
        ev_r, ev_y, _ = _filter_labeled(_load_bundle(ep), args.label_key, classes, args.families)
        if ev_r:
            report["eval"][str(ep)] = ens.evaluate(ev_r, ev_y)
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _eval_pairs(ens: LSDEnsemble, pairs: list[dict]) -> dict:
    flips = [p for p in pairs if p["is_flip"]]
    pres = [p for p in pairs if not p["is_flip"]]
    out = dict(n_flips=len(flips), n_preserving=len(pres))
    if flips:
        pb = ens.predict_proba([p["base_rec"] for p in flips])
        pe = ens.predict_proba([p["edit_rec"] for p in flips])
        track = [int(pe[i].argmax() == p["dst_idx"]) for i, p in enumerate(flips)]
        out["flip_track_rate"] = float(np.mean(track))
        out["flip_prob_tv"] = float(np.mean([50.0 * np.abs(pe[i] - pb[i]).sum() for i in range(len(flips))]))
    if pres:
        pb = ens.predict_proba([p["base_rec"] for p in pres])
        pe = ens.predict_proba([p["edit_rec"] for p in pres])
        inv = [int(pe[i].argmax() == pb[i].argmax()) for i in range(len(pres))]
        out["preserving_invariance_rate"] = float(np.mean(inv))
        out["preserving_prob_tv"] = float(np.mean([50.0 * np.abs(pe[i] - pb[i]).sum() for i in range(len(pres))]))
    return out


def _cmd_recalibrate(args: argparse.Namespace) -> None:
    ens = LSDEnsemble.load(args.model)
    obs_recs = []
    for p in args.obs_bundles:
        obs_recs.extend(_load_bundle(p))
    obs_r, obs_y, _ = _filter_labeled(obs_recs, args.label_key, ens.class_names, args.families)

    blob = torch.load(args.pairs, map_location="cpu", weights_only=False)
    cal_pairs = blob if isinstance(blob, list) else blob.get("cal", blob.get("pairs", []))
    test_pairs = [] if isinstance(blob, list) else blob.get("test", [])

    before = dict(cal=_eval_pairs(ens, cal_pairs), test=_eval_pairs(ens, test_pairs) if test_pairs else {})
    stats = ens.recalibrate_causal(
        obs_r, obs_y, cal_pairs, steps=args.steps, lr=args.lr, balance_ratio=args.balance_ratio
    )
    ens.save(args.out_model)
    after = dict(cal=_eval_pairs(ens, cal_pairs), test=_eval_pairs(ens, test_pairs) if test_pairs else {})
    report = dict(out_model=str(args.out_model), recal_stats=stats, before=before, after=after)
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def _cmd_eval(args: argparse.Namespace) -> None:
    recs = _load_bundle(args.bundle)
    base_recs = _load_bundle(args.baseline_bundle) if args.baseline_bundle else None
    if base_recs is not None and len(base_recs) != len(recs):
        by_uid = {r["uid"]: r for r in base_recs if "uid" in r}
        base_recs = [by_uid.get(r.get("uid")) for r in recs]

    report: dict = dict(bundle=str(args.bundle), n_records=len(recs))
    if args.model:
        ens = LSDEnsemble.load(args.model)
        preds = ens.predict(recs)
        ltsd_out: dict = dict(
            model=str(args.model),
            channel=ens.channel,
            predicted_counts={c: int((preds == i).sum()) for i, c in enumerate(ens.class_names)},
        )
        if args.label_key:
            ev_r, ev_y, _ = _filter_labeled(recs, args.label_key, ens.class_names, args.families)
            if ev_r:
                ltsd_out["metrics"] = ens.evaluate(ev_r, ev_y)
        report["lsd"] = ltsd_out

    triage = None
    if args.triage:
        triage = LoomDirectionalTriage.load(args.triage)
    elif args.fit_triage_benign_family:
        bset = set(args.fit_triage_benign_family)
        b_idx = [
            i
            for i, r in enumerate(recs)
            if (r.get("family") in bset or r.get("domain") in bset) and r.get("forced_correct", True)
        ]
        if not b_idx:
            raise ValueError(f"No benign records matched {args.fit_triage_benign_family}")
        b_recs = [recs[i] for i in b_idx]
        b_base = [base_recs[i] for i in b_idx] if base_recs is not None else None
        triage = LoomDirectionalTriage().fit_benign(b_recs, b_base)
        if args.save_triage:
            triage.save(args.save_triage)

    if triage is not None:
        scores = triage.score_batch(recs, base_recs)
        tags: dict[str, int] = {}
        for s in scores:
            tags[s["triage_tag"]] = tags.get(s["triage_tag"], 0) + 1
        report["triage"] = dict(
            tag_counts=tags,
            mean_axis_a=float(np.mean([s["axis_a_override"] for s in scores])),
            mean_axis_b=float(np.mean([s["axis_b_shortcut"] for s in scores])),
        )

    print(json.dumps(report, indent=2))
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="loom-interp",
        description="Dual-Stream Mechanistic Interpretability Pipeline CLI for LoomFormer (arXiv:2611.30634)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-model", help="Introspect LoomFormer / mHC dual-stream hook targets")
    p_ins.add_argument("--model-id", default=LOOM_DEFAULT_MODEL)
    p_ins.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p_ins.add_argument("--out-json", default=None)
    p_ins.set_defaults(func=_cmd_inspect_model)

    p_cap = sub.add_parser("capture", help="Capture dual-stream per-layer telemetry on JSONL prompts")
    p_cap.add_argument("--prompts", required=True)
    p_cap.add_argument("--model-id", default=LOOM_DEFAULT_MODEL)
    p_cap.add_argument("--out-dir", required=True)
    p_cap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p_cap.add_argument("--batch-size", type=int, default=8)
    p_cap.add_argument("--early-exit", action=argparse.BooleanOptionalAction, default=True)
    p_cap.add_argument("--min-exit-layer", type=int, default=0)
    p_cap.set_defaults(func=_cmd_capture)

    p_tr = sub.add_parser("train-lsd", help="Train a CrossLayerLSD semantic decoder ensemble")
    p_tr.add_argument("--train-bundles", nargs="+", required=True)
    p_tr.add_argument("--eval-bundles", nargs="*", default=[])
    p_tr.add_argument("--label-key", default="classification")
    p_tr.add_argument("--classes", nargs="*", default=None)
    p_tr.add_argument("--families", nargs="*", default=None)
    p_tr.add_argument(
        "--channel",
        choices=["dual_stream_continuous", "dual_stream_plus_exit", "vector_only", "matrix_only", "static_last_layer"],
        default="dual_stream_plus_exit",
    )
    p_tr.add_argument("--pos-mode", choices=["entry_exit", "dual", "phase"], default="entry_exit")
    p_tr.add_argument("--min-exit-layer", type=int, default=0)
    p_tr.add_argument("--hidden", type=int, default=64)
    p_tr.add_argument("--dropout", type=float, default=0.25)
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_tr.add_argument("--out-model", required=True)
    p_tr.add_argument("--out-json", default=None)
    p_tr.set_defaults(func=_cmd_train_lsd)

    p_rc = sub.add_parser("recalibrate", help="Balanced Tier-3 causal-consistency online recalibration")
    p_rc.add_argument("--model", required=True)
    p_rc.add_argument("--obs-bundles", nargs="+", required=True)
    p_rc.add_argument("--pairs", required=True)
    p_rc.add_argument("--label-key", default="classification")
    p_rc.add_argument("--families", nargs="*", default=None)
    p_rc.add_argument("--balance-ratio", type=float, default=1.25)
    p_rc.add_argument("--steps", type=int, default=50)
    p_rc.add_argument("--lr", type=float, default=1e-3)
    p_rc.add_argument("--out-model", required=True)
    p_rc.add_argument("--out-json", default=None)
    p_rc.set_defaults(func=_cmd_recalibrate)

    p_ev = sub.add_parser("eval", help="Score a telemetry bundle with LSD and/or LoomDirectionalTriage")
    p_ev.add_argument("--bundle", required=True)
    p_ev.add_argument("--baseline-bundle", default=None, help="Optional matched mHC-Pythia baseline bundle")
    p_ev.add_argument("--model", default=None)
    p_ev.add_argument("--triage", default=None)
    p_ev.add_argument("--fit-triage-benign-family", nargs="*", default=None)
    p_ev.add_argument("--save-triage", default=None)
    p_ev.add_argument("--label-key", default=None)
    p_ev.add_argument("--families", nargs="*", default=None)
    p_ev.add_argument("--out-json", default=None)
    p_ev.set_defaults(func=_cmd_eval)

    return ap


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
