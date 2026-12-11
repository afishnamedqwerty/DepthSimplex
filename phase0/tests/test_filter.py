"""Filter tests that must pass before any training (spec: 'Filter tests')."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phase0.processes.filter import (closed_form_belief, exact_conditional_entropy, filter_joint_naive, futures,
                                     run_filter)
from phase0.processes.mess3 import Process, counter_rng, load_process, mess3_ops


def processes():
    out = [load_process("p2")]
    try:
        out.append(load_process("p3g"))
    except RuntimeError:
        pass
    return out


@pytest.mark.parametrize("x,a", [(0.15, 0.6), (0.5, 0.66), (0.05, 0.9), (0.45, 0.4)])
def test_operators_are_stochastic(x, a):
    T = mess3_ops(x, a)
    assert np.allclose(T.sum((0, 2)), 1.0, atol=1e-15)
    assert (T >= 0).all()


@pytest.mark.parametrize("proc", processes(), ids=lambda p: p.name)
def test_belief_normalized_nonnegative_1e6(proc):
    """Belief sums to 1 and stays non-negative over 10^6 sampled sequences (32 tokens each)."""
    n_total, L = 1_000_000, 32
    for i in range(0, n_total, 50_000):
        raw, _ = proc.sample(50_000, L, counter_rng(77, i))
        f = run_filter(proc, raw)
        assert np.abs(f["b"].sum(-1) - 1).max() < 1e-12
        assert f["b"].min() >= 0
        assert np.abs(f["eta"].sum(-1) - 1).max() < 1e-12


@pytest.mark.parametrize("proc", processes(), ids=lambda p: p.name)
def test_no_mass_crosses_blocks(proc):
    S = proc.n_states
    for c in range(proc.n_comp):
        blk = np.zeros(S, bool)
        blk[3 * c:3 * c + 3] = True
        assert np.all(proc.T[:, blk][:, :, ~blk] == 0) and np.all(proc.T[:, ~blk][:, :, blk] == 0)
    # A belief confined to one block stays there exactly under the naive joint recursion.
    raw, _ = proc.sample(200, 64, counter_rng(5, 0))
    for c in range(proc.n_comp):
        b = np.zeros(S)
        b[3 * c:3 * c + 3] = proc.comp_pi[c]
        for t in range(64):
            v = b @ proc.T[raw[c % 200, t]]
            b = v / v.sum()
        mask = np.ones(S, bool)
        mask[3 * c:3 * c + 3] = False
        assert np.all(b[mask] == 0.0)


@pytest.mark.parametrize("proc", processes(), ids=lambda p: p.name)
def test_recursive_matches_closed_form(proc):
    rng = counter_rng(9, 0)
    for L in range(1, 13):
        raw, _ = proc.sample(64, L, rng)
        f = run_filter(proc, raw)
        naive = filter_joint_naive(proc, raw)
        for i in range(64):
            cf = closed_form_belief(proc, raw[i])
            assert np.abs(f["b"][i, L] - cf).max() < 1e-12
            assert np.abs(naive[i, L] - cf).max() < 1e-12


@pytest.mark.parametrize("proc", processes(), ids=lambda p: p.name)
def test_bayes_loss_matches_exact_entropy(proc):
    """Empirical mean Bayes loss per position equals the exact H(X_t | X_<t) (enumeration, t <= 9) within MC error."""
    tmax = 9
    H = exact_conditional_entropy(proc, tmax)
    raw, _ = proc.sample(400_000, tmax, counter_rng(11, 0))
    loss = run_filter(proc, raw)["loss"]
    mean, se = loss.mean(0), loss.std(0) / np.sqrt(len(loss))
    # position 1 is exactly log 3 for every sequence (uniform stationary start), so its SE is 0: compare absolutely
    z = np.abs(mean - H) / np.maximum(se, 1e-9)
    assert (z < 4.5).all(), (mean, H, z)


@given(st.floats(0.01, 0.49), st.floats(0.05, 0.95), st.integers(0, 2**31 - 1))
@settings(max_examples=25, deadline=None)
def test_property_filter_normalization(x, a, seed):
    proc = Process("h", [(x, a), (0.5 - x / 2, 1 - a / 2)], [0.3, 0.7], 33)
    raw, _ = proc.sample(16, 32, np.random.default_rng(seed))
    f = run_filter(proc, raw)
    assert np.allclose(f["b"].sum(-1), 1, atol=1e-12)
    fut = futures(proc, f["b"][:, -1], 2)
    assert np.allclose(fut.sum(-1), 1, atol=1e-12)
    # w recursion consistency: w_t ∝ w_{t-1} * l_c(x_t)
    w = f["w"]
    pred = w[:, :-1] * f["ell"][:, 1:]
    pred /= pred.sum(-1, keepdims=True)
    assert np.allclose(pred, w[:, 1:], atol=1e-12)


def test_counter_rng_reproducible():
    p = load_process("p2")
    a, _ = p.sample(8, 20, counter_rng(3, 17))
    b, _ = p.sample(8, 20, counter_rng(3, 17))
    c, _ = p.sample(8, 20, counter_rng(3, 18))
    assert (a == b).all() and not (a == c).all()
