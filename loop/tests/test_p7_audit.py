"""Offline checks against retained, paired P6/P7 inputs."""

import importlib.util
from pathlib import Path
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts/inkling_p7_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
p7 = audit.read(ROOT.parent / "docs/p7_audit.json")
p6 = ROOT / "results/inkling_p6_alignment"
capt = audit.read(p6 / "capture.json")
plan = audit.read(p6 / "design.json")
folder = ROOT / "results/inkling_p7_deadlines"


def test_retained_panel_identity():
    for name, h in p7["hashes"].items():
        assert audit.digest(ROOT / name) == h
    for name, h in audit.read(folder / "design.json")["input_hashes"].items():
        assert audit.digest((ROOT / "scripts" if name.endswith("py") else p6) / name) == h


def test_native_choice_law():
    a = p7["alignment"]
    z = audit.volume(capt["end_cap"])
    probs = softmax(30 * np.tanh(z / 30) / plan["action_temp"], axis=1)
    wrong = 1 - np.array([r["gold"] for r in capt["rollouts"]])
    expected = probs[np.arange(256), wrong]
    np.testing.assert_allclose(a["splits"]["template"]["oof"]["action_rule"], expected)
    assert (a["raw_violations"], a["corrected_violations"], a["greedy_violations"]) == (32, 62, 30)
    assert a["end_sorted_confidence_max_error"] < 1e-6
    assert abs(a["legacy"]["prompt"]["raw"]["fused"]["brier"] - 0.10762) < 1e-5


def test_folds_and_deadlines():
    a = p7["alignment"]
    assert a["unique_prefixes"] == [64, 240, 252]
    assert all(len(c) == 1 for c in a["prompt_fold_cells"])
    for split, v in a["splits"].items():
        assert sorted(sum(v["folds"], [])) == list(range(64))
        for fold in v["folds"]:
            if split in ("template", "family"):
                assert len({plan["scenarios"][j][split + "_id"] for j in fold}) == 1
            if split == "balanced":
                assert {j % 4 for j in fold} == set(range(4))
        assert v["metrics"]["initial_branch_direct"]["pair"] == 0.5
        assert v["metrics"]["action_rule"]["excess"] == 0
    assert p7["fourth_probe_max_error"] < 0.002
    assert max(p7["localization"]["max_abs_errors"].values()) < 0.001
    assert a["discovery"]["end_coda"]["even"]["n_eval_conflict"] == 128
    assert a["discovery"]["end_coda"]["template_unlabeled"]["n"] == 256


def test_one_acquisition_no_lookahead():
    x = np.array([[1.0, 2.0, 5.0, 6.0, 7.0], [1.0, 2.0, 5.0, 1.0, 0.0]])
    z = audit.past_z(x)
    assert np.array_equal(z[0, :3], z[1, :3])
    selected = audit.first_crossing(z, 2.0)
    np.testing.assert_array_equal(selected, [[False, False, True, False, False]] * 2)
    for k in ("detect", "anticipate"):
        for rec in p7["localization"][k].values():
            assert rec["hits"] <= rec["calls"] <= 64


def test_target_and_distribution_are_distinct(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = audit.mechanisms()
    assert result["runs"] == p7["mechanism"]["runs"]
    runs = result["runs"]
    assert runs["full_state"]["all_four_within5"] == 44
    assert runs["full_state"]["hit"] == 94
    assert runs["p3_plus_b4"]["hit"] == 96
    assert runs["p3_plus_b4"]["all_four_within5"] == 6
    assert runs["prod_emb_b1_written_pos__plus_donor_core"]["all_four_within5"] == 1


def test_default_routing_thresholds():
    from loop_interp.drift import DriftConfig

    cfg = DriftConfig()
    assert cfg.max_checkpoint_tv is None
    for r in p7["system"]["drift"].values():
        alert = r["mean_route"] >= cfg.max_routing_shift_z or r["max_route"] >= cfg.max_coordinate_z
        assert r["would_alert_route"] == alert
