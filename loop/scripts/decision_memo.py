"""Decision memo: map every registered outcome to the outcome-to-pipeline decision table.

  uv run python scripts/decision_memo.py   ->  results/decision_memo.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import phase0  # noqa: F401
from phase0 import PREREG, RESULTS

TABLE = {
    "step1_fail": "Stop. The instruments are untrusted until the anchor reproduces.",
    "H_msg": "Register per-column log-ratio messages at middle layers as Stage 2 decoders. A trace reads the per-column "
             "messages plus the aggregating heads; online taps need only the decision column's posterior, with top-k "
             "attention for provenance.",
    "H_par": "Register aggregate (decayed histogram, windowed count) decoders. A trace points at the evidence tokens "
             "directly; no middle-layer message variables.",
    "H_rec": "Trace horizontal chains across columns. Bind taps to the summary positions where transfer concentrates.",
    "mixed": "Register both families. Add position-level MAttr to find where updates happen.",
    "q1_yes": "MLP hidden activations become the default attribution basis; affine readouts on the residual stream; no "
              "MLP-internal SAEs.",
    "q1_no": "Transcoders or SAEs on the MLP hidden layer; nonlinear residual decoders; neuron labels downgraded to "
             "nomination only.",
    "coarsening": "Fine distinctions between similar regimes are the first casualties of capacity limits. The "
                  "DIFFERENTIATION lineage channel is meaningful; watch near-twin regimes in safety primitives.",
    "packing": "Neuron-level lineage channels are unreliable under capacity pressure; rely on readouts and interchange.",
    "set_d_not_reproduced": "The reconstruction describes the task, not the model. No trace claim built on it is promoted.",
    "step4_change": "Bound sites and message variables must be requalified whenever capacity changes (model size, MoE "
                    "routing). Transport cannot be assumed fixed.",
    "lineage_low": "Lineage warm start is not used; every checkpoint is attributed cold.",
    "init_beats_cold": "Adopt it as the default initialization for neuron-basis MAttr.",
    "oracle_fails": "The oracle is restricted to nomination with mandatory controls, or dropped. Open-vocabulary content "
                    "then comes from neuron labels and factory contrasts only.",
    "dropout_lowers": "Training regime, not architecture, is a confound in any comparison of neuron cleanliness across models.",
}


def load(path):
    p = RESULTS / path
    return json.loads(p.read_text()) if p.exists() else None


def _pq(rel):
    p = RESULTS / rel
    return pd.read_parquet(p) if p.exists() else None


def assumptions() -> list[str]:
    """Pipeline assumptions re-evaluated against Phase 0 evidence (numbers read from results/)."""
    ev = {}
    cd = _pq("step1/clamp_decomposition.parquet")
    if cd is not None:
        g = cd[cd.site == "resid_post.2"].groupby("condition")
        f, tf = g.frac_within_eps_final.mean(), g.tf_next.mean()
        ev["clamp"] = (f"decoded-belief clamp at column t propagates {f['belief_colt']:.3f} (all columns ≤ t: "
                       f"{f['belief_all']:.3f}); belief+message subspace {f['beliefmsg_all']:.3f}; full residual at "
                       f"column t transfers next-token TF {tf['full_colt']:.2f}")
    un = _pq("step2/patch_union.parquet")
    if un is not None:
        b = un[(un.set == "B") & (un.cols == "distant")]
        ev["union"] = "; ".join(f"{v} {b[(b.variant == v) & b.layer.str.startswith('1..')].tf_w.mean():.2f}"
                                for v in ("L2_mlp", "L3_mlp", "L4_mlp") if (b.variant == v).any())
    rr = _pq("step2/read_ranges.parquet")
    if rr is not None:
        r = rr[rr.variant == "L2_mlp"].groupby("layer")[["entropy", "mean_key_distance"]].mean()
        ev["attn"] = (f"L2 aggregation layer: entropy {r.entropy.iloc[-1]:.1f} nats, mean key distance "
                      f"{r.mean_key_distance.iloc[-1]:.0f}")
    ld = _pq("step3/logdomain/logdomain.parquet")
    if ld is not None:
        fin = ld.groupby(["process", "cell", "seed"]).site.transform(
            lambda s: max((x for x in s.unique() if x.startswith("resid_post")), key=lambda x: int(x.split(".")[1])))
        f = ld[(ld.site == fin) & (ld.floor == 1e-3) & (ld.process == "p3g")]
        sq, ct = f[f.d_model <= 12], f[f.d_model == 64]
        ev["logdomain"] = (f"P3-G, d_model ≤ 12: linear b {sq.lin_b.mean():.2f} → softmax(linear clr) "
                           f"{sq.softmax_clr_b_vs_b.mean():.2f}; d_model 64: {ct.lin_b.mean():.2f} → "
                           f"{ct.softmax_clr_b_vs_b.mean():.2f}; nonlinear probe ≥ 0.84 throughout")
    m = _pq("step1/mattr_vs_exhaustive.parquet")
    if m is not None:
        k = m[m.k_dist.isin(["uniform", "loguniform"])]
        best = k.groupby(["seed", "transition"]).spearman_topk.max().groupby("transition").mean()
        scr = m[m.init == "baseline_screen"].groupby("transition").spearman_topk.mean()
        ev["mattr"] = (f"best MAttr vs exhaustive ρ: w {best.get('w', float('nan')):.2f}, η {best.get('eta', float('nan')):.2f}; "
                       f"forward screen alone: w {scr.get('w', float('nan')):.2f}, η {scr.get('eta', float('nan')):.2f}")
    _oracle_evidence(ev)
    rows = [
        ("Belief is carried as state at the decision column",
         "Wrong under H_msg for w: reassembled at layer ≥ 1 by broad attention over per-column messages; η is a local "
         "lookup over the last W tokens. Union-of-layers distant-column TF_w: " + ev.get("union", "n/a"),
         "Register per-column message decoders at early/middle layers; aggregation heads are first-class trace nodes."),
        ("Residual clamps / interchange at the decision position measure causal use",
         "Wrong. " + ev.get("clamp", "n/a") + ". The decoded subspace is largely not the subspace downstream "
         "computation reads, independent of cross-column reassembly.",
         "Measure coupling by path patching messages at source columns (the Step 2 instrument)."),
        ("Top-k attention records provenance", "Weak. " + ev.get("attn", "n/a"),
         "Record attention mass by span, not top-k keys."),
        ("Affine probability-domain decoders τ", "Fail under compression. " + ev.get("logdomain", "n/a"),
         "Log-domain (clr) decoders first; qualify nonlinear decoders where compression is expected."),
        ("Pre/post sublayer accounting", "Ill-posed: no sublayer met the cross-decoding alignment criterion in Step 1.",
         "Use direct-path accounting onto the bound-site (final) decoder."),
        ("MAttr as the attribution engine", "Not ready. " + ev.get("mattr", "n/a") + "; on Qwen3-8B k* = the whole band.",
         "Default to the forward screen + exhaustive interchange (small models) or path patching (large); MAttr "
         "stays research."),
        ("Lineage warm start", "Untestable as run: cold-vs-warm ρ has no cold-vs-cold noise ceiling at the lineage "
         "checkpoints.", "Add a cold-vs-cold ρ before reading accommodation into lineage."),
        ("Activation oracle", ev.get("oracle", "Zero instance information in Step 5 (real = shuffled)."),
         "Excluded from belief content; at most a situation-type nominator, always with the shuffled control."),
    ]
    return [pd.DataFrame(rows, columns=["Assumption", "Status after Phase 0", "Change"]).to_markdown(index=False)]


def _oracle_evidence(ev):
    fu = load("step5/followup/answer.json")
    if fu is None or not fu.get("oracle_rerun"):
        return
    acc = pd.DataFrame(fu["oracle_rerun"]).set_index(["question", "condition"]).accuracy
    pc = "passed" if fu.get("positive_control_passed") else "FAILED"
    ev["oracle"] = (f"Harness positive control {pc} ({fu['reproduced_value']:.3f} vs published "
                    f"{fu['published_value']:.3f}). Regime whole/shuffled {acc['regime', 'whole']:.3f}/"
                    f"{acc['regime', 'shuffled']:.3f}; confidence {acc['confidence', 'whole']:.3f}/"
                    f"{acc['confidence', 'shuffled']:.3f}; situation {acc['situation', 'whole']:.3f}/"
                    f"{acc['situation', 'shuffled']:.3f} (none {acc['situation', 'none']:.3f}): it reads the "
                    "situation type from any same-task activation but no instance-specific belief")


def main():
    rows = []
    s1 = load("step1/summary.json")
    if s1 is not None:
        rows.append(("Step 1 anchor", "pass" if s1["passed"] else "FAIL",
                     "Instruments trusted; proceed." if s1["passed"] else TABLE["step1_fail"]))
    s1b = load("step1b/summary.json")
    if s1b is not None:
        rows.append(("Step 1b confirmatory anchor (seeds 5–9)", "pass" if s1b["passed"] else "FAIL",
                     "Stop rule lifted; Q2 may be promoted." if s1b["passed"] else TABLE["step1_fail"]))
    else:
        rows.append(("Step 1b confirmatory anchor (seeds 5–9)", "not run",
                     "Models trained (runs/step1b/anchor) but the analysis was excluded after host resets. The Step 1 "
                     "stop rule stays in force; Q2 is not promoted."))
    s2 = load("step2/answer.json")
    if s2 is not None:
        for var in ("w", "eta"):
            ans = s2[var]
            key = ans if ans in ("H_msg", "H_par", "H_rec") else "mixed"
            cons = TABLE[key]
            if ans.startswith("local"):
                cons = ("η is recomputed locally from the last W tokens at layer 0: register recent-window (suffix) "
                        "decoders for η; no per-column message family is needed for η.")
            if s1b is None or not s1b.get("passed"):
                cons = "Provisional (not promoted until Step 1b passes): " + cons
            rows.append((f"Q2 transport ({'w' if var == 'w' else 'η'})", ans, cons))
    s3 = load("step3/answer.json")
    if s3 is not None:
        q1 = s3["q1"]
        pil = load("step3/pilot_summary.json") or {}
        null_ok = (pil.get("planted_validation", {}).get("one_bump_called_unimodal", 0) >= 0.95 and
                   pil.get("planted_validation", {}).get("two_bump_called_multimodal", 0) >= 0.95)
        v2 = load("step3/unimodality_v4/answer.json")  # repaired test (parametric v4), if run
        if v2 is not None:
            null_ok = v2["planted_passed"]
        q1_out = q1 if v2 is None else v2["q1"]
        q1_cons = (TABLE["q1_yes"] if q1_out == "yes" else TABLE["q1_no"] if q1_out == "no" else
                   "Not answered: keep both decoder families.")
        sc_p = RESULTS / "step3" / "unimodality_v4" / "scores.parquet"
        if v2 is not None and v2["planted_passed"] and sc_p.exists():
            sc = pd.read_parquet(sc_p)
            col = sc[(sc.dropout == 0) & (sc.d_mlp == 256)].groupby("d_model")
            u, r2 = col.unimodal_v2.mean(), col.nonlin_r2_b.mean()
            q1_out += (" (v4 test, gate passed): unimodal fraction d_model 4/6/8/12 = "
                       + "/".join(f"{u.get(d, float('nan')):.2f}" for d in (4, 6, 8, 12))
                       + f" vs control {u.get(64, float('nan')):.2f}; nonlinear R² d4 {r2.get(4, float('nan')):.3f} "
                       f"< 0.9 × control {0.9 * r2.get(64, float('nan')):.3f}")
            q1_cons = ("Squeeze does not change neuron unimodality, but only ~half the neurons are unimodal even "
                       "uncompressed, so 'clean operators' is not the baseline. Keep both decoder families; do not "
                       "make MLP neurons the default attribution basis on this evidence.") if q1_out.startswith("undecided") else q1_cons
        rows.append(("Q1 clean operators", q1_out, q1_cons))
        ts_p = RESULTS / "step3" / "twin_sharing.parquet"
        if ts_p.exists():
            ts = pd.read_parquet(ts_p)
            small, big = ts[ts.d_mlp <= 32]["index"].mean(), ts[ts.d_mlp == 256]["index"].mean()
            by_dm = ts.groupby("d_model")["index"].mean()
            substantive = s3["coarsening_supported"] and (small - big) > 0.1
            rows.append(("Coarsening vs packing",
                         f"registered rule {'passes' if s3['coarsening_supported'] else 'fails'} by "
                         f"{small - big:+.2f} (d_mlp<=32 {small:.2f} vs 256 {big:.2f}); index highest at d_model 64 "
                         f"({by_dm.get(64, float('nan')):.2f}), lowest at d_model 4 ({by_dm.get(4, float('nan')):.2f})",
                         TABLE["coarsening"] if substantive else
                         "Neither supported in substance: twins share features at every capacity (sharing by "
                         "similarity, not capacity-driven merging); packing is not supported (index never <= 0). "
                         "No pipeline change."))
        rep = s3["set_d_reproduced_cells"]
        tot = s3["set_d_cells"]
        rows.append(("Set D reproduction", f"{rep}/{tot} cells ratio ≤ 0.5",
                     "Reconstruction predicts the model's own errors where reproduced." if rep == tot else TABLE["set_d_not_reproduced"]
                     + f" (applies to the {tot - rep} non-reproduced cells)"))
        d_diff = (v2 or {}).get("dropout_diff_mean", s3.get("dropout_diff_mean"))
        if not null_ok:
            rows.append(("Dropout arm", "not measured",
                         "The unimodality statistic failed its planted validation, so the dropout comparison carries "
                         "no information; no conclusion about dropout as a confound."))
        elif d_diff is not None:
            sc = pd.read_parquet(sc_p)
            dd = []
            for cell in sc[sc.dropout > 0].cell.unique():
                base = cell.replace("_drop0.1", "")
                a = sc[sc.cell == cell].set_index("seed").unimodal_v2
                b = sc[sc.cell == base].set_index("seed").unimodal_v2
                dd += list((a - b).dropna().values)
            rng = np.random.default_rng(0)
            boots = [np.mean(rng.choice(dd, len(dd))) for _ in range(10000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lowers = hi < 0
            rows.append(("Dropout arm", f"Δ unimodal = {d_diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}; "
                         f"{sum(x < 0 for x in dd)}/{len(dd)} seed pairs negative)",
                         TABLE["dropout_lowers"] if lowers else
                         "No confound established: the interval includes 0 (any dropout effect is small)."))
    s4 = load("step4/answer.json")
    if s4 is not None:
        ch = any(s4["mechanism_change_w"].values()) or any(s4["mechanism_change_eta"].values())
        rows.append(("Step 4 transport under pressure", json.dumps(s4["mechanism_change_w"]),
                     TABLE["step4_change"] if ch else "Transport is stable across the tested capacity changes."))
    # MAttr lineage and initialization
    lin = RESULTS / "step3" / "lineage.parquet"
    if lin.exists():
        rho = pd.read_parquet(lin).spearman_cold_warm.mean()
        rows.append(("MAttr cold vs warm Spearman", f"{rho:.3f} (no cold-vs-cold noise ceiling measured)",
                     TABLE["lineage_low"] + " Stated without a noise ceiling: cold-vs-cold ρ was not measured (Step 1b "
                     f"not run), so {rho:.3f} is not shown to be below run-to-run noise." if rho < 0.85 else
                     "Lineage warm start retained."))
    mat = RESULTS / "step1" / "mattr_vs_exhaustive.parquet"
    if mat.exists():
        m = pd.read_parquet(mat)
        m = m[m.k_dist.isin(["uniform", "loguniform"])]
        g = m.groupby("init").spearman_topk.mean()
        best = g.idxmax()
        mattr_ok = s1 is None or all(a["pass"] for a in s1["acceptance"] if "MAttr" in a["check"])
        rows.append(("MAttr initialization", f"best = {best} ({g.max():.3f}; cold {g.get('cold', float('nan')):.3f})",
                     (TABLE["init_beats_cold"] + f" ({best})" if best != "cold" and g.max() > g.get("cold", -1) else
                      "Cold initialization remains the default.") if mattr_ok else
                     f"Moot: MAttr failed its Step 1 acceptance at every initialization (best ρ {g.max():.3f}). The "
                     "default attribution is the forward screen + exhaustive interchange (small models) or path "
                     f"patching (large); {best} initialization applies only if MAttr is revisited."))
    acc5 = RESULTS / "step5" / "acceptance.parquet"
    fu5 = load("step5/followup/answer.json")
    if fu5 is not None and "positive_control_passed" in fu5:
        pc = fu5["positive_control_passed"]
        rows.append(("Step 5 oracle positive control", f"{'PASS' if pc else 'FAIL'}: reproduced "
                     f"{fu5['reproduced_value']:.3f} vs published {fu5['published_value']:.3f}",
                     "Injection harness validated; oracle results below are about the oracle." if pc else
                     "Harness not validated: the Step 5 oracle results say nothing about the oracle itself. "
                     + TABLE["oracle_fails"]))
    if fu5 is not None and fu5.get("oracle_rerun"):
        rr = pd.DataFrame(fu5["oracle_rerun"])
        reg = rr[rr.question == "regime"].set_index("condition").accuracy
        ok = (reg.get("whole", 0) - reg.get("none", 0) >= 0.15) and (reg.get("whole", 0) - reg.get("shuffled", 0) >= 0.10)
        rows.append(("Step 5 oracle (rerun)", f"regime whole {reg.get('whole', float('nan')):.3f} / none "
                     f"{reg.get('none', float('nan')):.3f} / shuffled {reg.get('shuffled', float('nan')):.3f}",
                     "Oracle may describe known writes, with controls reported." if ok else TABLE["oracle_fails"]))
    elif acc5.exists():
        a5 = pd.read_parquet(acc5).set_index("check")
        ok = bool(a5.loc["Oracle regime accuracy vs none", "passed"]) and bool(a5.loc["Oracle regime accuracy vs shuffled", "passed"])
        rows.append(("Step 5 oracle", "passes controls" if ok else
                     f"fails controls (whole − none = {a5.loc['Oracle regime accuracy vs none', 'value']:.3f})",
                     "Oracle may describe known writes, with controls reported." if ok else TABLE["oracle_fails"]))
    if fu5 is not None and "regime_r2_agree_best" in fu5:
        ag, al = fu5["regime_r2_agree_best"], fu5["regime_r2_all_best"]
        rows.append(("Step 5 regime readout (Bayes-agreeing episodes)",
                     f"R² {ag['r2']:.3f} at layer {ag['layer']} (all episodes {al['r2']:.3f}); model–Bayes agreement "
                     f"{fu5.get('model_bayes_agreement', float('nan')):.3f}",
                     "Regime belief linearly decodable where the model tracks Bayes." if ag["r2"] >= 0.8 else
                     "Regime log-odds not decodable at 0.8 even where the model agrees with Bayes; Stage 2 decoders "
                     "for this variable need requalification."))
    elif acc5.exists():
        a5 = pd.read_parquet(acc5).set_index("check")
        rows.append(("Step 5 regime readout", f"R² {a5.loc['Regime log-odds readout R²', 'value']:.3f} (≥ 0.8 required)",
                     "Language-model regime belief is linearly decodable at the registered level." if
                     bool(a5.loc["Regime log-odds readout R²", "passed"]) else
                     "Regime log-odds not decodable at the registered level; Stage 2 decoders for this variable need "
                     "requalification before use."))
    pl = load("step3_plateau/answer.json")
    if pl is not None:
        rows.append(("Q1 on train-to-plateau models", f"30k {pl['q1_30k']} → plateau {pl['q1_plateau']} "
                     f"({pl['seeds_plateaued_end']}/{pl['seed_runs']} seed-runs met the plateau criterion by the 60k cap; "
                     "the rest still improve slowly)",
                     "Q1 answer is robust to training length." if pl["q1_30k"] == pl["q1_plateau"] else
                     "Q1 answer depends on training length; the plateau answer supersedes the 30k one."))
        ch = any(pl["mechanism_change_w_plateau"].values())
        rows.append(("Step 4 on plateau models", json.dumps(pl["mechanism_change_w_plateau"]),
                     TABLE["step4_change"] if ch else "Transport stable under capacity pressure at plateau too."))
    dev = (PREREG / "deviations.yaml")
    df = pd.DataFrame(rows, columns=["Result", "Outcome", "Consequence for the pipeline"])
    caveats = []
    if s1 is not None and not s1["passed"]:
        failed = [a["check"] for a in s1["acceptance"] if not a["pass"]]
        caveats.append("Step 1 did not pass its registered acceptance (failed: " + "; ".join(failed) + "). Under the "
                       "decision table the instruments are untrusted, so every Step 2–5 outcome below is reported as "
                       "provisional and is not promoted into the pipeline until the anchor reproduces.")
    v4 = load("step3/unimodality_v4/answer.json")
    pil = load("step3/pilot_summary.json")
    if pil is not None:
        pv = pil["planted_validation"]
        caveats.append(f"The original (v1) tuning-map null failed its planted-neuron validation (one-bump called "
                       f"unimodal {pv['one_bump_called_unimodal']:.2f}, two-bump called multimodal "
                       f"{pv['two_bump_called_multimodal']:.2f}); every v1 unimodal fraction is uninformative. "
                       + ("Q1 and the dropout arm above use the repaired parametric test (v4), which passed its gate."
                          if v4 is not None and v4.get("planted_passed") else "No repaired test has been scored yet."))
    if s3 is not None:
        caveats.append(f"Set D was empty in {24 - s3['set_d_cells']} of 24 cells (3·ε_cal exceeds every departure), so "
                       "its reproduction test is undefined there.")
    if s1b is None:
        caveats.append("Q2 (transport) evidence rests on path patching (pyvene-checked), final-site readouts and "
                       "readout-free next-token transfer, none of which failed in Step 1; it is nonetheless held as "
                       "provisional because the stop rule must be lifted by a passing anchor (Step 1b), not argued around.")
    lines = ["# Decision memo", "", "Each registered outcome mapped to the outcome-to-pipeline decision table.", "",
             df.to_markdown(index=False), "", "## Caveats", ""] + [f"- {c}" for c in caveats] + \
            ["", "## Pipeline assumptions after Phase 0", ""] + assumptions() + ["", "## Resulting registry changes", ""]
    reg = []
    for r in rows:
        reg.append(f"- **{r[0]}** → {r[2]}")
    lines += reg
    if dev.exists():
        lines += ["", "## Preregistration deviations", "", "```yaml", dev.read_text(), "```"]
    (RESULTS / "decision_memo.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
