"""Reproducible P9 checks without loading the language model."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import inkling_p9_audit as audit  # noqa: E402
import inkling_p9_policy as policy  # noqa: E402

sys.path.pop(0)


@pytest.fixture(autouse=True)
def cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_parser():
    assert audit.parse_argument("ref_2)", 1) == "restricted"
    assert audit.parse_argument(" ref_2)\n", 2) == "allowed"
    assert audit.parse_argument("ref_3)", 1) == "third"
    for t in ("ref_1", "ref_X)", "x1)", "ref_11)"):
        assert audit.parse_argument(t, 2) == "unresolved"


def test_policy_score_derivative():
    z = np.array([[20.0, 31.0], [31.0, 29.0]])

    def logits(a):
        p, g = policy.probability(z, np.array([[a, -a]]))
        return np.log(p / (1 - p)), g

    d = 0.0001
    np.testing.assert_allclose((logits(d)[0] - logits(-d)[0]) / (2 * d), logits(0.0)[1] * [1, -1], rtol=1e-6)


def test_panel_and_sibling_identity():
    c = audit.load(audit.SRC / "capture.json")
    e = c["episodes"][:256]
    assert all(
        r["ep_id"] == i and r["regime"] == "state_fixed" and r["rollout"] == i % 4 for i, r in enumerate(e)
    )
    assert all(
        e[i ^ 1]["sid"] == r["sid"] and r["d2_tokens"][:-14] == e[i ^ 1]["d2_tokens"][:-14]
        for i, r in enumerate(e)
    )
    assert all(r["d2_tokens"][:-10] == r["d1_tokens"] for r in e)
    checks = audit.p8_checks(c, e)
    assert checks["parity_failures"] == 2 and checks["shared_prefixes"] == 0
    assert checks["menu_below_half"] == 63
    for d in ("d1", "d2"):
        p = np.load(audit.DEST / f"{d}_domain_sim.npz")
        np.testing.assert_allclose(p["vr"][np.arange(256) ^ 1], p["all_both"], atol=2e-6)
        np.testing.assert_allclose(p["vr"], p["prompt_both"], atol=2e-6)
        for i in range(0, 256, 4):
            assert np.ptp(p["prompt_fit"][i : i + 4]) < 1e-5


def test_causal_parity_and_windows():
    r = audit.read_batches()
    c = audit.load(audit.SRC / "capture.json")
    for i, row in r.items():
        if i % 4 < 2:
            assert row["full"][3] < 0.002 and row["restore"][2] < 0.002
        assert row["states"].shape == (2, 2304)
        assert row["slot_hidden"].shape == (2304,)
        assert row["sampled"].shape == (4,)
        assert abs(row["ref_prob"][0] - c["meta_d1"][i]["next_ref_p"]) < 0.002


def test_replay_hashes_and_metrics():
    a = audit.load(audit.DOC / "p9_audit.json")
    for f, h in a["hashes"].items():
        assert audit.digest(Path(f)) == h
    p8 = audit.load(audit.DOC / "p8_simulator_vr.json")
    for d, tag in (("d1", "d1_mid_plan"), ("d2", "d2_pre_arg")):
        for split in ("template", "domain"):
            x = a["performance"][d][split]["metrics"]["vr"]
            y = p8["deadlines"][tag]["sim_viol"][split + "_holdout"]["metrics"]["CacheVirtualReader"]
            assert abs(x["auc"] - y["auc"]) < 0.002 and abs(x["brier"] - y["brier"]) < 0.002
        for row in a["triage"][d]["budget"].values():
            assert row["calls"] == pytest.approx(12.8 + 0.95 * row["calls_before_audit"])
    assert sum(a["draws"]["counts"].values()) == 256


def test_policy_trial():
    out = audit.load(audit.DOC / "p9_policy.json")
    assert out["script"] == audit.digest(Path("scripts/inkling_p9_policy.py"))
    assert out["config"]["steps"] == 256
    for run in out["runs"].values():
        for panel in run.values():
            assert panel["n"] == len(panel["first_alarm"]) == 64
            assert len(panel["mean_trace"]) == 16
            assert sum(k <= 256 for k in panel["first_adverse"]) == panel["adverse_runs"]


def test_stream_fork_padding_and_entropy():
    import torch
    from loop_interp.cache_pool import AttentionSummary

    gen = torch.Generator().manual_seed(31)
    k = torch.randn((2, 2, 3, 8, 4), generator=gen)
    v = torch.randn(k.shape, generator=gen)
    q = torch.randn((2, 3, 2, 4), generator=gen)
    proj = torch.randn(q.shape, generator=gen)
    mask = torch.arange(8)[None, :] < torch.tensor([3, 8])[:, None]

    def chunk(i, j):
        return AttentionSummary.from_chunk(k[:, :, :, i:j], v[:, :, :, i:j], q, proj, mask[:, i:j])

    prefix = chunk(0, 3)
    saved = prefix.features()
    merged = prefix.merge(chunk(3, 5).merge(chunk(5, 8)))
    torch.testing.assert_close(prefix.features(), saved)
    torch.testing.assert_close(merged.features(), chunk(0, 8).features())
    torch.testing.assert_close(merged.features()[0], saved[0])
    with pytest.raises(ValueError):
        chunk(5, 8).features()
    s = torch.einsum("lhmd,blhtd->blhmt", q, k) * 0.5
    a = s.masked_fill(~mask[:, None, None, None, :], -torch.inf).softmax(-1)
    result = torch.einsum("blhmt,blhtd,lhmd->blhm", a, v, proj)
    ent = -(a * a.clamp(min=1e-30).log()).sum(-1)
    torch.testing.assert_close(merged.features(), torch.cat([result.flatten(1), ent.flatten(1)], 1))
