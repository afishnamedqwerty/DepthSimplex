"""Consistency checks for retained P5 observations. No checkpoint loading."""

import hashlib
import json
from pathlib import Path
import numpy as np
from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import load_process

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LOOP = ROOT / "loop"


def read(path):
    return json.loads(path.read_text())


def test_mess3_witness():
    c = read(DOCS / "figures/mess3.json")
    source = load_process("p2")
    raw = np.array([[ord(ch) - 97 for ch in word] for word in c["selected"]])
    b = run_filter(source, raw)["b"][:, -1]
    np.testing.assert_allclose(c["joint"], b, atol=1.0e-12)
    for length, key in [(1, "tv_next"), (4, "tv_four")]:
        q = futures(source, b, length)
        np.testing.assert_allclose(c[key], abs(q[0] - q[1]).sum() / 2)


def test_coda_masks_and_support():
    d = LOOP / "results/inkling_p5_coda"
    plan = read(d / "design.json")
    assert (
        hashlib.sha256((LOOP / "scripts/inkling_p5_coda.py").read_bytes()).hexdigest() == plan["code_sha256"]
    )
    for reader in plan["tokens"]:
        assert len({tuple(row[plan["cut"] :]) for row in reader}) == 1
    c = read(d / "capture.json")
    r = c["runs"]
    assert all(f"mask_{i}" in r for i in range(64))
    assert np.max(r["mask_63"]["omitted"]) < 0.001 and c["parent_drift"] < 0.001
    assert np.max(r["both_restored"]["effect"]) < 0.001
    ok = (np.max(c["parity_by_lane"], axis=0).reshape(-1, 2).max(1) <= 0.002).repeat(2)
    score = read(DOCS / "p5_coda.json")["primary"]
    assert score["n"] == ok.sum() == 14
    for k in range(64):
        label = f"mask_{k}"
        expected = np.array(r[label]["omitted"])[:, ok]
        np.testing.assert_allclose(expected.mean(1), score["routes"][label]["omitted"])
    for row in score["acquisition"]["nested"]["masks"]:
        assert all(
            (i & j) == i and (i ^ j).bit_count() == 1 for i, j in zip([0] + row[:-1], row, strict=True)
        )
    assert np.max(abs(np.array(r["value_null"]["readback_delta"]))) < 1.0e-5


def test_sibling_deadlines():
    d = LOOP / "results/inkling_p5_siblings"
    plan = read(d / "design.json")
    assert (
        hashlib.sha256((LOOP / "scripts/inkling_p5_siblings.py").read_bytes()).hexdigest() == plan["source"]
    )
    for name in ("p5_policy", "p5_policy_template"):
        p = read(DOCS / (name + ".json"))
        assert p["restore"] == 0 and all(t["internal"]["max_abs_z_shift"] == 0 for t in p["drift"][1:])
        raw = p["raw"]
        g = np.array(raw["group"])
        y = np.array(raw["violation"])
        assert sorted(i for f in p["folds"] for i in f["test"]) == list(range(len(plan["prompts"])))
        assert np.array_equal(y, np.array(raw["action"]) != np.array([plan["prompts"][j]["gold"] for j in g]))
        for label, values in raw["forecast"].items():
            np.testing.assert_allclose(np.mean((np.array(values) - y) ** 2), p["metrics"][label]["brier"])
            assert p["metrics"][label]["same_memo"] == 0.5


def test_architecture_controls():
    for name, count in [("loom", 64), ("mhc", 32)]:
        d = read(DOCS / ("p5_" + name + ".json"))
        assert d["summary"]["max_parity"] <= 0.002 and d["parent_drift"] < 0.001
        assert d["summary"]["full_closure"] < 0.001
        assert all(str(i) in d["runs"] for i in range(count))
        assert all(np.max(v["effect"]) < 0.001 for k, v in d["runs"].items() if k.endswith("_restored"))


def test_writer_interface_closure():
    w = read(DOCS / "p5_writers.json")
    assert set(w) == {str(i) for i in range(16)}
    assert np.max(w["0"]["effect"]) < 0.001
    assert np.max(w["15"]["vs_direct_b4"]) < 0.001
    assert all(r["restore_max"] < 0.001 for r in w.values())
