"""Check lossy projection, explicit residual storage, and the two-update scoring gate."""

from pathlib import Path

import torch


def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from inkling_transition_factor import factor, sparse_roundtrip
    from inkling_transition_state import decode, encode, fit_basis
    from inkling_transition_state_score import score_prediction

    return factor, sparse_roundtrip, decode, encode, fit_basis, score_prediction


def test_factored_codec_preserves_independent_per_position_axes(monkeypatch):
    factor, sparse_roundtrip, decode, encode, fit_basis, _ = modules(monkeypatch)
    g = torch.Generator().manual_seed(743)
    coefficients = torch.randn(21, 3, 2, generator=g)
    directions = torch.randn(3, 2, 12, generator=g)
    value = torch.einsum("bpr,prd->bpd", coefficients, directions).reshape(-1, 3, 2, 6).transpose(1, 2)
    learned = [fit_basis(value[:17, :, i], 2) for i in range(3)]
    torch.testing.assert_close(factor(value[17:], learned), value[17:])
    joint = fit_basis(value[:17], 3)
    fitted = decode(encode(value[17:], joint), joint, value.shape[1:])
    tail = value[17:] - fitted
    torch.testing.assert_close(encode(tail, joint), torch.zeros(4, 3), atol=1e-5, rtol=0)
    torch.testing.assert_close(fitted + sparse_roundtrip(tail, 36), value[17:])


def test_two_stage_verifier_requires_same_branch_and_both_outcomes(monkeypatch):
    *_, score_prediction = modules(monkeypatch)
    y = torch.tensor([[0.1, -0.1, 0.0, 0.0, 0.2, -0.2]]).repeat(2, 1)
    ok = torch.ones(2, dtype=torch.bool)
    bad = y.clone()
    bad[:, :3] = 0
    a = torch.stack([y[0], bad[1]])
    b = torch.stack([bad[0], y[1]])
    result = score_prediction([y, y], [ok, ok], [a, b])
    assert result["stage_hit"].tolist() == [1, 1]
    assert result["joint"] == 0
    assert score_prediction([y, y], [ok, ok], [y, y])["joint"] == 2
