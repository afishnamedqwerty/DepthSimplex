"""A closed-set explanation should abstain on ambiguous and off-family reads."""

from pathlib import Path

import torch


def test_recognize_matches_named_read_and_rejects_nonidentifiable_cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from inkling_three_pass_audit import recognize

    candidate = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    actual = torch.stack((candidate[1], torch.tensor([0.5, 0.5, 0.0]), candidate[0]))
    renderer = candidate.repeat(3, 1, 1)
    renderer[2, 1] = renderer[2, 0]
    found, residual, ratio = recognize(actual, renderer)
    assert found.tolist() == [1, -1, -1]
    assert residual[0] == 0
    assert ratio[0] == 0
