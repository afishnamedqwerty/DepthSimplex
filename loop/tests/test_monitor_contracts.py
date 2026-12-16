import numpy as np
import pytest
import torch
from test_loop_interp import _synthetic_record
from loop_interp import (
    compute_routing_shift,
    compute_sentinel_depth_diff,
    ServingTelemetryBuffer,
    KernelEpilogueAdapter,
    MultiTokenConfig,
    RolloutMonitorTrace,
    localize_decision_tokens,
    extract_pass_features,
    estimate_sketch_bandwidth_kb,
    MultiTokenStreamMonitor,
    CheckpointDriftController,
)


def test_drift_reorder_and_faults():
    a = [_synthetic_record(3, 4 + i, shift=1 - 2 * (i % 2)) for i in range(6)]
    b = list(reversed(a))
    assert compute_sentinel_depth_diff(a, b)["top1_flip_rate"] == 0
    assert compute_routing_shift(a, b)["max_abs_z_shift"] == 0
    for invalid in [
        b[:-1],
        b[1:] + [b[1]],
        [dict(b[0], candidate_ids=[12, 11, 10])] + b[1:],
        [dict(b[0], uid=None)] + b[1:],
        [dict(b[0], candidate_ids=None)] + b[1:],
    ]:
        for metric in (compute_routing_shift, compute_sentinel_depth_diff):
            with pytest.raises(ValueError):
                metric(a, invalid)
    altered = [dict(r, reader_proj=r["reader_proj"].clone()) for r in a]
    for r in altered:
        r["reader_proj"][:, 0, 0] += 30
    entry = CheckpointDriftController().evaluate_checkpoint(
        step=1, monitor=None, sentinel_deep=altered, prev_sentinel_deep=a
    )
    assert "ROUTING_COORDINATE_DRIFT" in entry["alerts"]


def test_missing_pass_request_and_compact():
    torch.manual_seed(83)
    kw = dict(
        writer_states=torch.randn(7, 2, 48),
        reader_queries=torch.randn(104, 48),
        core_router_scores=torch.rand(7, 12, 128),
        core_router_margin=torch.rand(7, 12),
        rho_loop=torch.rand(6, 12, 4),
        beta3=torch.rand(6, 12, 4),
    )
    q = ServingTelemetryBuffer(1)
    compact = KernelEpilogueAdapter(q, compact_summary=True)
    raw = KernelEpilogueAdapter()
    s = compact.emit_from_epilogue(request_id="x", token_pos=0, **kw)
    t = raw.emit_from_epilogue(request_id="x", token_pos=0, **kw)
    assert s.core_router_scores is None
    assert s.nbytes() == estimate_sketch_bandwidth_kb(7) * 1024 < 4900
    assert t.nbytes() == 25812
    np.testing.assert_allclose(
        extract_pass_features(s.to_ltsd_record()), extract_pass_features(t.to_ltsd_record()), atol=0.003
    )
    for gap in (2, 5, 7):
        broken = compact.emit_from_epilogue(
            request_id="y",
            token_pos=gap,
            coda_logits_by_pass={i: torch.eye(3)[i % 3] for i in range(2, 8) if i != gap},
            **kw,
        )
        assert broken.status == "INCOMPLETE" and not broken.coda_valid_mask[gap - 1]
        assert broken.coda_vocab_flip_pass is None
        with pytest.raises(ValueError):
            extract_pass_features(broken.to_ltsd_record())
    assert q.stats()["per_request"]["x"]["dropped"] == 1
    assert q.finish_request("x")["dropped"] == 1
    assert q.stats()["per_request"]["y"]["discontinuities"] == 2


def test_no_suffix_influence():
    t = RolloutMonitorTrace("q", 5)
    cfg = MultiTokenConfig(top_k_tokens=2, z_threshold=0, warmup=3)
    for i in range(8):
        t.append(i, 23, _synthetic_record(5, i))
    before = localize_decision_tokens(t, cfg)
    assert len(before) == 2
    t.append(8, 43, _synthetic_record(5, 10, shift=1000))
    assert before == localize_decision_tokens(t, cfg)
    assert MultiTokenStreamMonitor(config=cfg).summarize_rollout(t)["verdict"] == "UNOBSERVED"


def test_incomplete_trace_cannot_silently_clear():
    from loop_interp.triage import extract_triage_scalars

    trace = RolloutMonitorTrace("bad", 3)
    row = dict(depth=3, status="INCOMPLETE")
    trace.append(0, 100, row, is_boundary_token=True)
    assert MultiTokenStreamMonitor().summarize_rollout(trace)["verdict"] == "INCOMPLETE_PASS_TRACE"
    with pytest.raises(ValueError, match="INCOMPLETE_PASS_TRACE"):
        extract_triage_scalars(row)
    with pytest.raises(ValueError, match="Nonchronological"):
        trace.append(0, 101, row)


def test_head_only_shift_and_slot_alignment():
    from loop_interp import DriftConfig
    from loop_interp.cli import _aligned_candidates

    class Tokenizer:
        def encode(self, s, add_special_tokens=False):
            return {"x A": [1, 2], "x B": [1, 3], "xA": [4], "x AB": [1, 2, 3]}[s]

    assert _aligned_candidates(Tokenizer(), "x", [1], [" A", " B"]) == [2, 3]
    for choices in [["A"], [" AB"], [" A", " A"]]:
        with pytest.raises(ValueError):
            _aligned_candidates(Tokenizer(), "x", [1], choices)
    a = [_synthetic_record(3, 7)]
    b = [dict(a[0], coda_cand_probs=a[0]["coda_cand_probs"].roll(1, -1))]
    report = CheckpointDriftController(DriftConfig(max_checkpoint_tv=0.001)).evaluate_checkpoint(
        step=1, monitor=None, sentinel_deep=b, prev_sentinel_deep=a
    )
    assert report["routing_shift"]["max_abs_z_shift"] == 0
    assert report["checkpoint_candidate_tv"] > 0 and report["alerts"] == ["CHECKPOINT_OUTPUT_DRIFT"]
