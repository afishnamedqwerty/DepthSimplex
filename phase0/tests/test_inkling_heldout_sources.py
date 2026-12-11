"""Check fitting isolation and the grouped-query inversion's layout."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inkling_heldout_sources import FOLDS, synthesize, top_match
from inkling_read_inversion import invert
from inkling_used_evidence import weighted_reads


def test_withheld_value_never_enters_generator():
    rng = torch.Generator().manual_seed(51)
    bank = torch.randn(27, 2, 3, 4, generator=rng)
    fit = torch.where(FOLDS != 0)[0]
    alternate = bank.clone()
    alternate[FOLDS == 0] += 300
    for kind in ("belief", "symbols", "joint"):
        torch.testing.assert_close(synthesize(bank, fit, kind), synthesize(alternate, fit, kind))


def test_exact_template_ties_fail_the_ambiguity_gate():
    _, _, ratio = top_match(torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 2.0]]))
    torch.testing.assert_close(ratio, torch.tensor([1.0, 0.0]))


def test_inversion_uses_gated_per_position_writes():
    rng = torch.Generator().manual_seed(5)
    weights = torch.rand(3, 6, 3, generator=rng)
    values = torch.randn(3, 2, 3, 4, generator=rng)
    gate = torch.rand(3, 24, generator=rng).clamp_min(0.1)
    projection = torch.randn(19, 24, generator=rng)
    writes = (weighted_reads(weights, values) * gate[:, None]) @ projection.T
    recovered, errors = invert(weights, gate, projection, writes, 2, 4)
    torch.testing.assert_close(recovered[..., 0], values, rtol=1e-5, atol=2e-6)
    assert errors[..., 0].max() < 1e-6
    assert (recovered[..., 1] - values).abs().max() < 0.02
