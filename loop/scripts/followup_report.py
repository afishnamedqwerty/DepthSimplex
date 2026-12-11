"""Post-review follow-up synthesis: collects every follow-up result that exists into results/followup_report.md.

  uv run python scripts/followup_report.py
"""
from __future__ import annotations

import json

import pandas as pd

import phase0  # noqa: F401
from phase0 import RESULTS


def jload(rel):
    p = RESULTS / rel
    return json.loads(p.read_text()) if p.exists() else None


def pload(rel):
    p = RESULTS / rel
    return pd.read_parquet(p) if p.exists() else None


def section_slope():
    s = pload("step1/slopes_falling.parquet")
    if s is None:
        return ["(slope refit not run)"]
    t = s[s.site.str.startswith("resid_post")].groupby(["run", "site"]).slope.agg(["mean", "std"]).round(3)
    o = pload("step1/slopes.parquet")
    o = o[o.site.str.startswith("resid_post")].groupby(["run", "site"]).slope.mean().round(3).rename("registered_fit")
    return ["Falling phase only (excess > 2 × final), Step 1 seeds 0–4 and TL; published ≈ 0.6:", "",
            t.join(o).to_markdown()]


def section_clamp():
    c = pload("step1/clamp_decomposition.parquet")
    if c is None:
        return ["(not run: uv run python scripts/clamp_decomposition.py)"]
    t = c.groupby(["site", "condition"])[["frac_within_eps_final", "tf_belief", "tf_next"]].mean().round(3)
    return ["Step 1 anchor seeds 0–4 (exploratory), 500 random base/source pairs per seed; interventions at the named "
            "site; final-site readout and next-token distribution scored against the source (TF medians).", "",
            t.to_markdown(), "",
            "Reading: the Step 1 clamp already replaced the belief subspace at every column ≤ t, and clamping column t "
            "alone behaves the same, so cross-column reassembly does not explain the failure. A random subspace of "
            "the same dimension moves behaviour more than the belief + message readout subspaces do, while the full "
            "residual at column t alone transfers ~0.7 at resid_post.2. The linearly decodable directions are largely "
            "not the directions downstream computation reads: decoded-subspace clamps are not a measure of causal use, "
            "independent of H_msg. Path patching (Step 2 instrument) replaces it in Step 1b."]


def section_logdomain():
    df = pload("step3/logdomain/logdomain.parquet")
    if df is None:
        return ["(not run)"]
    fin = df.groupby(["process", "cell", "seed"]).site.transform(
        lambda s: max((x for x in s.unique() if x.startswith("resid_post")), key=lambda x: int(x.split(".")[1])))
    f = df[(df.site == fin) & (df.floor == 1e-3)]
    cols = ["lin_w", "lin_clr_w", "lin_logit_w", "softmax_clr_w_vs_w", "lin_b", "softmax_clr_b_vs_b"]
    tab = f.groupby(["process", "d_model", "d_mlp"])[cols].mean()
    cells = pload("step3/cells.parquet")
    if cells is not None:
        nl = cells[cells.dropout == 0].groupby(["d_model", "d_mlp"])[["nonlin_r2_w", "nonlin_r2_b"]].mean()
        tab = tab.join(nl, on=["d_model", "d_mlp"])
    return ["Final residual site, held-out R². `softmax_clr_*` = softmax of the linear log-domain (clr) prediction "
            "scored against the probability target; `nonlin_*` = Step 3 MLP probe.", "", tab.round(3).to_markdown()]


def section_union():
    df = pload("step2/patch_union.parquet")
    if df is None:
        return ["(not run)"]
    t = df[df.set == "B"].groupby(["variant", "layer", "cols"])[["tf_w", "tf_next"]].mean().round(3)
    return ["Set B (w), evaluation pairs, union-of-layers K/V patches seen only by the decision query:", "",
            t.to_markdown()]


def section_unimodality():
    a = jload("step3/unimodality_v4/answer.json")
    if a is None:
        return ["(v4 not finished)"]
    sc = pload("step3/unimodality_v4/scores.parquet")
    g = sc[sc.dropout == 0].groupby(["d_model", "d_mlp"])[["unimodal_v1", "unimodal_v2"]].mean().round(3)
    g.columns = ["unimodal (v1, failed null)", "unimodal (v4)"]
    return [f"Planted gate passed on supports {jload('step3/unimodality_v4/planted.json')['validated_supports']}. "
            f"Q1 (v4 rule): **{a['q1']}**; dropout Δ unimodal = {a['dropout_diff_mean']:+.3f}.", "",
            g.to_markdown(), "", "Cells absent from the grid (d_model 6/8 at d_mlp 16/32/64) were not re-scored: no "
            "registered v4 statistic uses them (see `prereg/deviations.yaml`).", "",
            "Full report: `results/step3/unimodality_v4/report.md`."]


def section_step1b():
    s = jload("step1b/summary.json")
    if s is None:
        return ["Not run: the Step 1b models are trained (`runs/step1b/anchor`, seeds 5–9) but the analysis was "
                "excluded after the host reset twice while running it. The Step 1 stop rule stays in force."]
    t = pd.DataFrame(s["acceptance"])
    return [f"Step 1b **{'PASSES' if s['passed'] else 'FAILS'}** (fresh seeds 5–9, prereg frozen before training).", "",
            t.to_markdown(index=False), "", "Full report: `results/step1b/report.md`."]


def section_step5():
    p = RESULTS / "step5" / "followup" / "report.md"
    if not p.exists():
        return ["(not finished)"]
    body = ("\n" + p.read_text().split("\n", 2)[2]).replace("\n## ", "\n### ").lstrip("\n")
    return [body, "", "Full report: `results/step5/followup/report.md`."]


def section_plateau():
    p = RESULTS / "step3_plateau" / "report.md"
    return [p.read_text().split("\n", 2)[2]] if p.exists() else ["(not finished)"]


def main():
    parts = [("Slope refit (Step 1, exploratory)", section_slope),
             ("Residual clamp decomposition (Step 1, exploratory)", section_clamp),
             ("Log-domain readouts (P3-G, P2)", section_logdomain),
             ("Union-of-layers patches (Step 2)", section_union), ("Unimodality, repaired test", section_unimodality),
             ("Step 1b (confirmatory anchor)", section_step1b), ("Step 5 follow-up", section_step5),
             ("Train-to-plateau re-score", section_plateau)]
    lines = ["# Post-review follow-ups", ""]
    for title, fn in parts:
        lines += [f"## {title}", ""] + fn() + [""]
    (RESULTS / "followup_report.md").write_text("\n".join(lines))
    print("\n".join(lines)[:3000])


if __name__ == "__main__":
    main()
