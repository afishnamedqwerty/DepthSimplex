"""Check the semantic residues, abstract splices, and decoder-preserving rotation."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from linsys_decoder_fibers import decoder_space, same_logits
from linsys_event_composition import splice
from linsys_family_audit import support
from linsys_family_fit import constraint_beliefs
from linsys_group_mattr import membership, prob_satisfied


def test_symbolic_residue_distribution_matches_exhaustive_factorized_reference():
    rng = np.random.default_rng(51)
    a = rng.integers(0, 3, (8, 8))
    b = rng.integers(0, 3, 8)
    p = rng.dirichlet([1, 1, 1], size=8)
    choices = np.array(list(product(range(3), repeat=8)))
    weights = p[np.arange(8), choices].prod(1)
    residues = (choices @ a.T - b) % 3
    gold = np.array([np.bincount(r, weights=weights, minlength=3) for r in residues.T])
    c = constraint_beliefs(p[None], a, b)[0]
    np.testing.assert_allclose(c, gold, atol=1e-11)
    t = prob_satisfied(torch.from_numpy(p)[None], torch.from_numpy(a)[None], torch.from_numpy(b)[None])
    np.testing.assert_allclose(t.numpy()[0], gold[:, 0], atol=1e-11)


def test_contiguous_equation_and_incident_answers_have_the_correct_abstract_splice():
    a = np.eye(8, dtype=int)
    a[2, 5] = 1
    z, donor = np.zeros(120), np.ones(120)
    splice(z, donor, a, 2)
    expected = list(range(6, 9)) + list(range(15, 18)) + list(range(36, 42)) + list(range(84, 90)) + list(range(102, 108))
    assert np.flatnonzero(z).tolist() == expected
    groups = membership(torch.tensor(a), 2)
    joint = support(torch.tensor(a[2]), 2)["joint"]
    assert torch.isin(groups, torch.tensor([0, 1, 2])).sum() == len(joint)
    assert torch.equal(torch.where(torch.isin(groups, torch.tensor([0, 1, 2])))[0], joint)


def test_rotate_null_direction_preserving_layernorm_readout_and_matching_control_norm():
    torch.manual_seed(5)
    model = SimpleNamespace(ln_f=torch.nn.LayerNorm(16), lm_head=torch.nn.Linear(16, 5, bias=False))
    with torch.no_grad():
        model.ln_f.weight.copy_(torch.linspace(.3, 1.2, 16))
    base, donor = torch.randn(4, 16), torch.randn(4, 16)
    basis = decoder_space(model)
    alt, control = same_logits(base, donor, basis, torch.Generator().manual_seed(9))
    head = lambda x: model.lm_head(model.ln_f(x))
    torch.testing.assert_close(head(alt), head(base), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(head(control), head(base), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close((alt - base).norm(dim=1), (control - base).norm(dim=1))
    assert (alt - base).norm() > .1
