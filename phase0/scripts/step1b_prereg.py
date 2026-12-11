"""Freeze prereg/step1b.yaml BEFORE the fresh-seed anchor runs (seeds 5–9) are trained or scored."""
from __future__ import annotations

import phase0  # noqa: F401
from phase0.prereg import freeze

CODE = ["src/phase0/analysis/readouts.py", "src/phase0/analysis/common.py", "src/phase0/analysis/interchange.py",
        "src/phase0/analysis/mattr.py", "src/phase0/analysis/relp.py", "src/phase0/analysis/patch_grid.py",
        "src/phase0/analysis/units.py", "src/phase0/model/hooks.py", "src/phase0/model/transformer.py"]

doc = freeze("step1b", {
    "purpose": "Confirmatory re-run of the Step 1 anchor on fresh seeds with criteria revised after the Step 1 "
               "review. Seeds 0-4 are exploratory; only seeds 5-9 are scored against this file.",
    "runs": {"custom": "runs/step1b/anchor, seeds 5-9 (data seeds 1005-1009), published recipe, 45k steps",
             "transformer_lens_reference": "runs/step1/anchor_tl seed 0 (implementation cross-check, reused)"},
    "readout": {"fit": "analysis set sequences 0..2047", "eval": "2048..4095", "positions": "1..127",
                "target": "joint belief b (6 dims), variance-weighted R2, ridge with 5-fold CV over 1e-6..1e3"},
    "primary": {
        "final_site_r2": {"site": "resid_post.3 (final residual; TL blocks.3)", "threshold": 0.975,
                          "rule": "5 of 5 seeds"}},
    "acceptance": {
        "final_excess_loss": {"max": 5e-4, "rule": "every seed"},
        "untrained_r2_final_site": {"range": [0.40, 0.50], "checkpoint": "step 1"},
        "custom_vs_tl_final_site": {"max_abs_diff": 0.01,
                                    "definition": "|mean over custom seeds - TL| at the final site"},
        "layer1_vs_untrained": {"max_abs_diff": 0.05, "site": "resid_post.0"},
        "coupling_path_patch": {
            "definition": "Set B evaluation pairs restricted to a shared decision token; K/V of every layer l >= 1 at "
                          "distant columns (s < t - W) patched from source as seen only by query t (union of layers); "
                          "TF of decoded w (final-site readout) and TF of the next-token distribution",
            "threshold": 0.8, "rule": "both TFs, 5 of 5 seeds"},
        "mattr_faithfulness": {
            "definition": "for each transition (w: Set B, eta: Set A), the best MAttr run (inits cold/relp/screen, "
                          "k uniform and log-uniform) reaches CPR >= exhaustive-ranking CPR - 0.05",
            "rule": "both transitions, >= 4 of 5 seeds"},
        "direct_path_accounting": {
            "definition": "D = simplex projection of the final-site decoder; rho = D(r_final) - D(r_embed) - "
                          "sum over sublayers of G_final . write (heads and neurons); fraction = sum|rho|_1 / "
                          "sum|D(r_final) - D(r_embed)|_1",
            "max_fraction": 0.05, "rule": "every seed"}},
    "reported_not_judged": {
        "per_layer_r2": "distribution over residual sites and seeds, including resid_post.2",
        "best_site_r2": "max over residual sites",
        "mattr_vs_exhaustive_spearman": "relative to a cold-vs-cold noise ceiling (two cold runs, different seeds)",
        "compactness": "MAttr vs exhaustive and screen rankings",
        "residual_clamp": "same-site and final-site readback (exploratory; clamps do not measure causal use under "
                          "H_msg)",
        "slope": "OLS of log(1-R2) on log(excess) per site, falling phase only: checkpoints with step >= 1 and "
                 "excess > 2 x the seed's final excess; published ~0.6"},
    "decision": "Step 1b passes if the primary and every acceptance row pass. A pass lifts the Step 1 stop rule.",
}, CODE)
print(doc["frozen_at"], doc["analysis_code_sha256"][:16])
