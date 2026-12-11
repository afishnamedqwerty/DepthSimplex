#!/usr/bin/env python
"""Step 5 follow-up — activation-oracle positive control, Bayes-agreeing readout split, gated oracle rerun.

Phases (each resumable; outputs under results/step5/followup/, or results/step5/tiny_followup/ with --tiny):
  control        positive control: Karvonen et al.'s OOD classification eval (7 datasets x 250 examples x 3
                 questions, single-token activation at 50% depth) through OUR injection harness
                 (phase0.analysis.oracle.OracleQuery), plus the Step 5 controls (no activation, shuffled,
                 norm-matched random direction). Pass criterion: prereg/step5_followup.yaml.
  agree_readout  Step 5 regime log-odds readouts re-scored on the readout held-out episodes, split by whether
                 Qwen3-8B's Yes/No answer agrees with the Bayes answer (activations streamed, never stored)
  oracle         Step 5 oracle checks rerun (regime / confidence / situation x 3 controls, contrastive neuron-write
                 sign test); runs only if the positive control passed (--force overrides; logged as a deviation)
  report         report.md + answer.json

Usage:
  uv run python scripts/step5_followup.py --phase all            # real run (Qwen3-8B; needs >= 21 GB free GPU)
  uv run python scripts/step5_followup.py --tiny --phase all     # smoke test: tiny random Qwen3 + random LoRA
  uv run python scripts/step5_followup.py --phase oracle --force # rerun the oracle checks despite a failed control
"""
from __future__ import annotations

import phase0  # noqa: F401  (determinism flags before any torch work)

import argparse
import contextlib
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from phase0 import PREREG, RESULTS
from phase0.analysis import oracle as O
from phase0.analysis.readouts import r2
from phase0.prereg import deviation
from phase0.registry import register

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_bridge as SB  # noqa: E402  (reuse Step 5's context, corpus picks, answer scoring, oracle phase)

PHASES = ("control", "agree_readout", "oracle", "report")
STEP = "step5_followup"
PREREG_FILE = PREREG / "step5_followup.yaml"
MIN_FREE_GIB = 21.0
# Karvonen et al. OOD classification datasets (plot_all_data_diversity.py / plot_classification_eval_all_models.py)
OOD_DATASETS = ("ag_news", "language_identification", "singular_plural", "engels_headline_istrump",
                "engels_headline_isobama", "engels_headline_ischina", "engels_hist_fig_ismale")
AO_PREFIX = "Answer with 'Yes' or 'No' only. "  # nl_probes/dataset_classes/classification.py
AO_SEED, AO_N_TEST, AO_N_QA, AO_END_OFFSET, AO_MAX_NEW = 42, 250, 3, -3, 10


def log(msg: str):
    print(f"[step5-followup {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ================================================================================================= context
class FU:
    def __init__(self, args):
        self.args = args
        self.tiny = bool(args.tiny)
        self.ctx = SB.Ctx(args)  # Step 5 context: config, corpus, model, results/step5[/tiny] inputs
        self.src = self.ctx.out
        self.out = RESULTS / "step5" / ("tiny_followup" if self.tiny else "followup")
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        if not PREREG_FILE.exists():
            raise SystemExit(f"{PREREG_FILE} missing: register the follow-up pass criterion before running")
        self.prereg = yaml.safe_load(PREREG_FILE.read_text())
        self.prereg_sha = file_sha(PREREG_FILE)
        self.code_sha = file_sha(Path(__file__).resolve())
        reg_sha = self.prereg.get("analysis_code_sha256")
        if not self.tiny and reg_sha != self.code_sha and self.state.get("code_deviation_logged") != self.code_sha:
            self.deviation("analysis code changed after follow-up preregistration",
                           f"scripts/step5_followup.py sha256 {self.code_sha[:16]} != preregistered {str(reg_sha)[:16]}",
                           reg_sha, self.code_sha)
            self.state["code_deviation_logged"] = self.code_sha
            self.save()

    @property
    def model(self):
        if self.ctx._model is None and not self.tiny:
            free, total = torch.cuda.mem_get_info()
            if free / 2**30 < MIN_FREE_GIB:
                raise SystemExit(f"only {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB GPU memory free; Qwen3-8B "
                                 f"(bf16) + oracle LoRA needs >= {MIN_FREE_GIB:.0f} GiB — not loading")
        return self.ctx.model

    def save(self):
        SB.jdump(self.state, self.state_path)

    def mark(self, phase: str, **kv):
        self.state.setdefault("done", {})[phase] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.state.update(kv)
        self.save()

    def deviation(self, what: str, why: str, original=None, revised=None, seen: bool = False):
        if self.tiny:  # never touch the real deviation log from a smoke test
            with open(self.out / "deviations.yaml", "a") as f:
                f.write(yaml.safe_dump([{"step": STEP, "what": what, "why": why, "original": original,
                                         "revised": revised, "after_results_seen": seen}], sort_keys=False))
            return
        deviation(STEP, what, why, original, revised, seen_results=seen)

    def reg(self, kind: str, name: str, config: dict, extra: dict | None = None) -> str:
        extra = {**(extra or {}), "code_sha256": self.code_sha, "prereg_sha256": self.prereg_sha}
        if self.tiny:
            with open(self.out / "registry_rows.jsonl", "a") as f:
                f.write(json.dumps({"kind": kind, "name": name, "config": config, "extra": extra}, default=str) + "\n")
            return "tiny"
        c = self.ctx.cfg
        return register(kind, name, config, parent_run=self.ctx.state.get("corpus_run"),
                        model_cfg={k: c["model"][k] for k in ("id", "revision", "dtype")}
                        | {"oracle_repo": c["oracle"]["repo"], "oracle_revision": c["oracle"]["revision"]},
                        extra=extra, prereg=self.prereg_sha)


# ========================================================================================== positive control
@contextlib.contextmanager
def _in_dir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def ao_datapoints(ao_root: Path, n_test: int) -> pd.DataFrame:
    """The AO eval's test datapoints, generated by the AO repo's own dataset code with its seeding:
    set_seed(42); get_samples_from_groups([ds], 3); random.shuffle; last 250 (classification.py)."""
    sys.path.insert(0, str(ao_root))
    with _in_dir(ao_root):  # DEFAULT_DATA_DIR is relative to the repo root
        from nl_probes.dataset_classes import classification_dataset_manager as M

        rows = []
        for ds in OOD_DATASETS:
            random.seed(AO_SEED)
            np.random.seed(AO_SEED)
            ex = M.get_samples_from_groups([ds], AO_N_QA)
            random.shuffle(ex)
            assert len(ex) >= AO_N_TEST, f"{ds}: only {len(ex)} examples"
            test = ex[-AO_N_TEST:][:n_test]
            for ci, e in enumerate(test):
                for q, a in zip(e.questions, e.answers, strict=True):
                    rows.append({"dataset": ds, "context_id": ci, "context": e.context,
                                 "question": AO_PREFIX + q, "target": a})
    return pd.DataFrame(rows)


def _ao_commit(ao_root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(ao_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return "unknown"


def phase_control(fu: FU):
    ctx = fu.ctx
    o = ctx.cfg["oracle"]
    layer, site = int(o["layer"]), int(o["layer"]) + 1
    n_test = 3 if fu.tiny else AO_N_TEST
    ao_root = Path(fu.args.ao_root)
    dp = ao_datapoints(ao_root, n_test)
    tok = ctx.tok
    model = fu.model
    # contexts: one activation per (dataset, context); AO tokenization = chat template, no generation prompt
    cdf = dp.drop_duplicates(["dataset", "context_id"])[["dataset", "context_id", "context"]].reset_index(drop=True)
    seqs, pos = [], []
    for c in cdf["context"]:
        text = tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False)
        ids = np.asarray(tok(text, add_special_tokens=False).input_ids, dtype=np.int64)
        seqs.append(ids)
        pos.append(np.array([len(ids) + AO_END_OFFSET]))
    order = np.argsort([len(s) for s in seqs], kind="stable")  # length-sorted batches: less padding
    Hs = O.collect_residuals(model, [seqs[i] for i in order], [pos[i] for i in order], [site], ctx.pad_id,
                             batch=8)[site]
    H = torch.empty_like(Hs)
    H[torch.as_tensor(order)] = Hs
    log(f"control: {len(cdf)} contexts, {len(dp)} queries; activations at site {site} (layer {layer})")
    # controls, per dataset (a shuffled activation always comes from the same dataset)
    rng = np.random.default_rng(SB.seed_of(ctx.cfg["seed"], "followup_control_shuffle"))
    shuf = H.clone()
    src_of = np.arange(len(cdf))
    for ds in OOD_DATASETS:
        ii = np.flatnonzero(cdf["dataset"].to_numpy() == ds)
        p = O.derangement(len(ii), rng)
        shuf[torch.as_tensor(ii)] = H[torch.as_tensor(ii[p])]
        src_of[ii] = ii[p]
    conds = {"whole": H, "none": None, "shuffled": shuf,
             "random": O.random_direction_control(H, SB.seed_of(ctx.cfg["seed"], "followup_control_random")[0])}
    cid = {(d, c): i for i, (d, c) in enumerate(zip(cdf["dataset"], cdf["context_id"]))}
    crow = np.array([cid[(d, c)] for d, c in zip(dp["dataset"], dp["context_id"])])
    oq = O.OracleQuery(model, tok, int(o["hook_layer"]), o["special_token"], float(o["steering_coefficient"]),
                       AO_MAX_NEW)
    groups = list(dp.groupby("question", sort=True).indices.values())  # identical prompt -> one batch
    B = int(fu.args.batch)
    log(f"control: {len(groups)} distinct oracle prompts")
    resp = {}
    t0 = time.time()
    for cname, V in conds.items():
        out = np.empty(len(dp), dtype=object)
        for g in groups:
            q = dp["question"].iloc[g[0]]
            for b0 in range(0, len(g), B):
                gi = g[b0:b0 + B]
                v = None if V is None else V[torch.as_tensor(crow[gi])][:, None].to(ctx.device)
                out[gi] = oq.generate(q, layer, v, n=len(gi))
        resp[cname] = out
        acc = np.mean([t.lower().strip() in r.lower().strip() for t, r in zip(dp["target"], out)])
        log(f"control {cname}: accuracy {acc:.3f} ({time.time() - t0:.0f}s elapsed)")
    rows = []
    for cname, out in resp.items():
        for j in range(len(dp)):
            r = dp.iloc[j]
            rows.append({"dataset": r["dataset"], "context_id": int(r["context_id"]), "question": r["question"],
                         "target": r["target"], "condition": cname, "response": out[j],
                         "correct": r["target"].lower().strip() in out[j].lower().strip(),
                         "shuffled_from_context": int(cdf["context_id"].iloc[src_of[crow[j]]])
                         if cname == "shuffled" else None})
    ans = pd.DataFrame(rows)
    ans.to_parquet(fu.out / "control_answers.parquet", index=False)
    acc = []
    for cname in conds:
        g = ans[ans.condition == cname]
        m, lo, hi = SB.boot_mean(g["correct"].astype(float), 11)
        acc.append({"dataset": "pooled", "condition": cname, "n": len(g), "accuracy": m, "ci_low": lo, "ci_high": hi})
        for ds, gd in g.groupby("dataset", sort=False):
            acc.append({"dataset": ds, "condition": cname, "n": len(gd), "accuracy": float(gd["correct"].mean()),
                        "ci_low": None, "ci_high": None})
    w = ans[ans.condition == "whole"]["correct"].to_numpy(float)
    diffs = {}
    for cname in ("none", "shuffled", "random"):
        c = ans[ans.condition == cname]["correct"].to_numpy(float)
        m, lo, hi = SB.boot_mean(w - c, 12)
        diffs[cname] = m
        acc.append({"dataset": "pooled", "condition": f"whole_minus_{cname}", "n": len(w), "accuracy": m,
                    "ci_low": lo, "ci_high": hi})
    accdf = pd.DataFrame(acc)
    accdf.to_parquet(fu.out / "control_accuracy.parquet", index=False)
    pc = fu.prereg["positive_control"]
    pub, tol, marg = float(pc["published"]["value"]), float(pc["tolerance"]), float(pc["min_margin_over_controls"])
    pooled = accdf[accdf.dataset == "pooled"].set_index("condition")["accuracy"]
    rep = float(pooled["whole"])
    crit = {"reproduction_within_tolerance": abs(rep - pub) <= tol,
            "margin_over_none": diffs["none"] >= marg, "margin_over_shuffled": diffs["shuffled"] >= marg}
    passed = bool(all(crit.values()))
    res = {"published_value": pub, "tolerance": tol, "min_margin": marg, "reproduced_value": rep,
           "reproduced_ci": [float(accdf.iloc[0]["ci_low"]), float(accdf.iloc[0]["ci_high"])],
           "accuracy": {c: float(pooled[c]) for c in conds}, "whole_minus": diffs, "criteria": crit,
           "passed": passed, "n_queries": int(len(dp)), "n_contexts": int(len(cdf)), "n_prompts": len(groups),
           "layer": layer, "site": site, "datasets": list(OOD_DATASETS), "examples_per_dataset": n_test,
           "ao_repo_commit": _ao_commit(ao_root), "tiny": fu.tiny,
           "example_prompt": oq.tok.decode(oq.prompt(dp["question"].iloc[0], layer, 1)[0]),
           "unparsed_like": {c: float((~ans[ans.condition == c]["response"].str.lower().str.contains("yes|no")).mean())
                             for c in conds}}
    SB.jdump(res, fu.out / "control.json")
    fu.reg("oracle", "step5_followup_positive_control", {"datasets": list(OOD_DATASETS), "n_test": n_test,
                                                         "layer": layer, "max_new_tokens": AO_MAX_NEW},
           extra={k: res[k] for k in ("published_value", "reproduced_value", "accuracy", "whole_minus", "passed")})
    fu.mark("control", positive_control_passed=passed)
    log(f"control: reproduced {rep:.3f} vs published {pub:.3f}; whole-none {diffs['none']:+.3f}, "
        f"whole-shuffled {diffs['shuffled']:+.3f} -> {'PASS' if passed else 'FAIL'}")


# ======================================================================================= agree / disagree readout
def phase_agree_readout(fu: FU):
    ctx = fu.ctx
    SB.need(ctx, "capability", "readouts")
    a = ctx.cfg["analysis"]["readouts"]
    held = ctx.corpus("heldout")
    idx = ctx.pick("heldout", a["n_eval"], "readouts")  # the Step 5 readout held-out episodes
    eps = held["episodes"].iloc[idx]
    ep_ids = eps["episode"].to_numpy()
    # model answers: reuse Step 5 capability answers where available, score the rest (same definition)
    model = fu.model  # GPU check before anything loads the model
    lo = np.full(len(idx), np.nan)
    cap_path = fu.src / f"capability_level{ctx.level}.parquet"
    if cap_path.exists():
        cap = pd.read_parquet(cap_path).set_index("episode")["model_logodds_yes"]
        hit = np.isin(ep_ids, cap.index.to_numpy())
        lo[hit] = cap.loc[ep_ids[hit]].to_numpy()
    miss = np.flatnonzero(np.isnan(lo))
    log(f"agree_readout: {len(idx) - len(miss)} answers reused from {cap_path.name}, scoring {len(miss)}")
    if len(miss):
        lo[miss], _ = SB.answer_scores(ctx, [held["tokens"][idx[j]] for j in miss],
                                       eps["answer_idx"].to_numpy()[miss], int(ctx.cfg["analysis"]["capability"]["batch"]))
    ans = (lo > 0).astype(int)
    bayes = eps["bayes_answer"].to_numpy()
    agree_ep = ans == bayes
    pd.DataFrame({"episode": ep_ids, "model_logodds_yes": lo, "model_answer": ans, "bayes_answer": bayes,
                  "agree": agree_ep}).to_parquet(fu.out / "agree_answers.parquet", index=False)
    rows = SB.target_rows(held, idx, a["clip_log_odds"])
    agree_row = pd.Series(agree_ep, index=ep_ids).loc[rows["group"]].to_numpy()
    Y = rows["Y"]["log_odds"][:, 0]
    z = np.load(fu.src / "readout_weights.npz")
    dev = ctx.device
    W = torch.as_tensor(z["log_odds_W"][:, :, 0], device=dev)  # [S, d]
    b = torch.as_tensor(z["log_odds_b"][:, 0], device=dev)     # [S]
    S = W.shape[0]
    pred = np.zeros((rows["n_rows"], S), np.float64)
    off = 0
    t0 = time.time()
    with torch.no_grad(), O.adapter_off(model):  # streamed: per-batch predictions only, no activation stored
        for b0 in range(0, len(idx), a["batch"]):
            bi = idx[b0:b0 + a["batch"]]
            ids = O.pad_batch([held["tokens"][i] for i in bi], ctx.pad_id, dev)
            hs = O.run_sites(model, ids)
            pos = rows["positions"][b0:b0 + len(bi)]
            bj = torch.as_tensor(np.concatenate([np.full(len(p), j) for j, p in enumerate(pos)]), device=dev)
            pj = torch.as_tensor(np.concatenate(pos).astype(np.int64), device=dev)
            n = len(pj)
            for s in range(S):
                X = hs[s][bj, pj].float().half().float()  # Step 5 stored eval activations as float16
                pred[off:off + n, s] = (X @ W[s] + b[s]).double().cpu().numpy()
            off += n
            del hs
    assert off == rows["n_rows"]
    log(f"agree_readout: streamed {off} rows in {time.time() - t0:.0f}s")
    isq = rows["is_q"]
    out = []
    for ep_name, em in {"all": np.ones_like(agree_row), "agree": agree_row, "disagree": ~agree_row}.items():
        for sub, rm in {"pooled": np.ones_like(isq), "sentence": ~isq, "question": isq}.items():
            m = em & rm
            for s in range(S):
                out.append({"episodes": ep_name, "subset": sub, "site": s, "layer": s - 1, "n_rows": int(m.sum()),
                            "n_episodes": int(len(np.unique(rows["group"][m]))),
                            "r2": r2(torch.as_tensor(pred[m, s]), torch.as_tensor(Y[m])) if m.sum() > 1 else float("nan"),
                            "target_var": float(Y[m].var()) if m.any() else float("nan")})
    df = pd.DataFrame(out)
    df.to_parquet(fu.out / "agree_readouts.parquet", index=False)
    # consistency with Step 5 (same readout, same rows): max |R2 difference| on all episodes
    ref = pd.read_parquet(fu.src / "readouts.parquet")
    ref = ref[(ref.target == "log_odds")].set_index(["subset", "site"])["r2"]
    mine = df[df.episodes == "all"].set_index(["subset", "site"])["r2"]
    common = mine.index.intersection(ref.index)
    max_diff = float((mine.loc[common] - ref.loc[common]).abs().max())
    best = {e: _best(df, e) for e in ("all", "agree", "disagree")}
    fu.reg("readout", "step5_followup_agree_readout", {"n_eval": int(len(idx)), "sites": S},
           extra={"agreement": float(agree_ep.mean()), "best": best, "max_abs_diff_vs_step5": max_diff})
    fu.mark("agree_readout", agreement=float(agree_ep.mean()), agree_best=best, agree_max_diff_vs_step5=max_diff)
    log(f"agree_readout: agreement {agree_ep.mean():.3f}; best pooled R2 all {best['all']['r2']:.3f} / agree "
        f"{best['agree']['r2']:.3f} / disagree {best['disagree']['r2']:.3f}; |dR2| vs Step 5 <= {max_diff:.2e}")


def _best(df: pd.DataFrame, episodes: str) -> dict:
    g = df[(df.episodes == episodes) & (df.subset == "pooled")].dropna(subset=["r2"])
    if g.empty:
        return {"layer": None, "site": None, "r2": float("nan"), "n_episodes": 0}
    r = g.loc[g["r2"].idxmax()]
    return {"layer": int(r["layer"]), "site": int(r["site"]), "r2": float(r["r2"]), "n_episodes": int(r["n_episodes"])}


# ============================================================================================== oracle rerun
def phase_oracle(fu: FU):
    ctx = fu.ctx
    if "control" not in fu.state.get("done", {}):
        raise SystemExit("run phase control first (the oracle rerun is gated on it)")
    passed = bool(fu.state.get("positive_control_passed"))
    if not passed:
        if fu.args.force:
            fu.deviation("Step 5 oracle checks rerun although the positive control failed",
                         "--force given on the command line", "gate: rerun only if positive control passed",
                         "rerun forced", seen=True)
            log("oracle: positive control FAILED; rerunning anyway (--force, deviation logged)")
        elif fu.tiny:
            log("TINY MODE: positive control failed (random model) — rerunning only because --tiny exercises plumbing")
        else:
            log("oracle: positive control FAILED; rerun skipped (use --force to override, logged as a deviation)")
            fu.mark("oracle", oracle_rerun_ran=False)
            return
    rr = fu.out / "oracle_rerun"
    rr.mkdir(exist_ok=True)
    for f in ("mattr_top.parquet", "accounting.parquet"):  # contrastive inputs from Step 5
        if (fu.src / f).exists():
            shutil.copy2(fu.src / f, rr / f)
    fu.model  # GPU check before the Step 5 phase loads anything
    ctx._ro = dict(np.load(fu.src / "readout_weights.npz"))
    saved = (ctx.out, ctx.state_path, ctx.state, ctx.reg)
    ctx.out, ctx.state_path, ctx.state = rr, rr / "state.json", dict(ctx.state)
    ctx.reg = lambda kind, name, config, extra=None: fu.reg(kind, f"step5_followup_rerun_{name}", config, extra)
    try:
        SB.phase_oracle(ctx)
    finally:
        ctx.out, ctx.state_path, ctx.state, ctx.reg = saved
    fu.mark("oracle", oracle_rerun_ran=True, oracle_rerun_forced=bool(not passed))


# ==================================================================================================== report
def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def phase_report(fu: FU):
    pc = fu.prereg["positive_control"]
    ans: dict = {"tiny": fu.tiny, "prereg_sha256": fu.prereg_sha, "code_sha256": fu.code_sha}
    md = ["# Step 5 follow-up" + (" (TINY SMOKE TEST — random model)" if fu.tiny else ""), ""]
    if (fu.out / "control.json").exists():
        c = json.loads((fu.out / "control.json").read_text())
        ans |= {"positive_control_passed": c["passed"], "published_value": c["published_value"],
                "reproduced_value": c["reproduced_value"], "reproduced_ci": c["reproduced_ci"],
                "control_accuracy": c["accuracy"], "whole_minus": c["whole_minus"], "control_criteria": c["criteria"]}
        accdf = pd.read_parquet(fu.out / "control_accuracy.parquet")
        per = accdf[(accdf.dataset != "pooled")].pivot(index="dataset", columns="condition", values="accuracy")
        md += ["## 1. Positive control (Karvonen et al. OOD classification, Qwen3-8B, layer 50%)", "",
               f"Published: {pc['published']['value']:.3f} — {pc['published']['paper']}; {pc['published']['figure']}",
               f"Checkpoint: {pc['published']['checkpoint']}; AO repo commit {c['ao_repo_commit']}", "",
               f"Registered criterion: {pc['pass_criterion']}", "",
               f"**Reproduced (our harness): {c['reproduced_value']:.3f}** (95% CI {c['reproduced_ci'][0]:.3f}–"
               f"{c['reproduced_ci'][1]:.3f}; {c['n_queries']} queries, {c['n_contexts']} contexts) → "
               f"**{'PASS' if c['passed'] else 'FAIL'}** ({c['criteria']})", "",
               _md(accdf[accdf.dataset == "pooled"].drop(columns="dataset")), "", "Per dataset:", "",
               _md(per.reset_index()), "", f"Example oracle prompt: `{c['example_prompt']!r}`", ""]
    if (fu.out / "agree_readouts.parquet").exists():
        df = pd.read_parquet(fu.out / "agree_readouts.parquet")
        pooled = df[df.subset == "pooled"]
        for e in ("all", "agree", "disagree"):
            g = pooled[pooled.episodes == e]
            ans[f"regime_r2_{e}"] = {int(r.layer): float(r.r2) for r in g.itertuples()}
            ans[f"regime_r2_{e}_best"] = _best(df, e)
        ans["model_bayes_agreement"] = fu.state.get("agreement")
        ans["agree_readout_max_abs_diff_vs_step5"] = fu.state.get("agree_max_diff_vs_step5")
        wide = pooled.pivot(index="layer", columns="episodes", values="r2")[["all", "agree", "disagree"]].reset_index()
        q = df[df.subset == "question"].pivot(index="layer", columns="episodes", values="r2")
        wide = wide.join(q.add_prefix("question_"), on="layer")
        n = pooled.groupby("episodes")["n_episodes"].first().to_dict()
        md += ["## 2. Regime log-odds readout R² by model–Bayes agreement", "",
               f"Model agrees with Bayes on {fu.state.get('agreement', float('nan')):.3f} of the readout held-out "
               f"episodes (n episodes: {n}). Same Step 5 readouts (train-split ridge fit), same rows; the 'all' "
               f"column reproduces Step 5 to |ΔR²| ≤ {fu.state.get('agree_max_diff_vs_step5', float('nan')):.1e}.",
               "", "Best pooled: " + "; ".join(f"{e} {ans[f'regime_r2_{e}_best']['r2']:.3f} (layer "
                                                 f"{ans[f'regime_r2_{e}_best']['layer']})" for e in ("all", "agree", "disagree")),
               "", _md(wide), ""]
    rr = fu.out / "oracle_rerun" / "oracle_accuracy.parquet"
    md += ["## 3. Oracle rerun", ""]
    if fu.state.get("oracle_rerun_ran") and rr.exists():
        acc = pd.read_parquet(rr)
        ans["oracle_rerun"] = acc[["question", "condition", "n", "accuracy", "ci_low", "ci_high"]].to_dict("records")
        ans["oracle_rerun_forced"] = bool(fu.state.get("oracle_rerun_forced"))
        md += [f"Forced despite failed control: {ans['oracle_rerun_forced']}", "",
               _md(acc[["question", "condition", "n", "accuracy", "ci_low", "ci_high"]]), ""]
        cp = fu.out / "oracle_rerun" / "oracle_contrastive.parquet"
        if cp.exists():
            cdf = pd.read_parquet(cp)
            ans["oracle_rerun_sign_agreement"] = float(cdf["sign_agree"].mean())
            md += [f"Contrastive neuron-write sign agreement: {cdf['sign_agree'].mean():.3f} over {len(cdf)} neurons", ""]
    else:
        ans["oracle_rerun"] = None
        md += ["Not run (positive control did not pass and --force was not given)." if "oracle" in fu.state.get("done", {})
               else "Not run yet.", ""]
    SB.jdump(ans, fu.out / "answer.json")
    (fu.out / "report.md").write_text("\n".join(md))
    fu.mark("report")
    log(f"report: {fu.out / 'report.md'}")


PHASE_FNS = {"control": phase_control, "agree_readout": phase_agree_readout, "oracle": phase_oracle,
             "report": phase_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", help="all or comma list of " + ",".join(PHASES))
    ap.add_argument("--tiny", action="store_true", help="tiny random Qwen3 + random LoRA smoke test")
    ap.add_argument("--force", action="store_true",
                    help="rerun the oracle checks even if the positive control failed (logged as a deviation)")
    ap.add_argument("--redo", action="store_true", help="with --phase all: rerun phases already done")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64, help="oracle generation batch (per identical prompt)")
    ap.add_argument("--ao-root", default="/tmp/ao", help="clone of adamkarvonen/activation_oracles (datasets + loaders)")
    args = ap.parse_args()
    phases = list(PHASES) if args.phase == "all" else [p.strip() for p in args.phase.split(",")]
    bad = [p for p in phases if p not in PHASES]
    if bad:
        raise SystemExit(f"unknown phase(s) {bad}")
    fu = FU(args)
    for p in phases:
        if args.phase == "all" and not args.redo and p in fu.state.get("done", {}) and p != "report":
            log(f"phase {p}: done at {fu.state['done'][p]}, skipping (use --redo to rerun)")
            continue
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t0 = time.time()
        log(f"phase {p}: start")
        PHASE_FNS[p](fu)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        fu.state.setdefault("timing_s", {})[p] = round(time.time() - t0, 1)
        fu.state.setdefault("peak_gpu_gib", {})[p] = round(peak, 2)
        fu.save()
        log(f"phase {p}: done in {time.time() - t0:.0f}s, peak GPU allocated {peak:.2f} GiB")


if __name__ == "__main__":
    main()
