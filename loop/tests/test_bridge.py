"""Step 5 bridge: exact posteriors, splits, contrast pairs, oracle injection hook, adapter toggle."""
import phase0  # noqa: F401  (determinism flags first)

import importlib.util

import numpy as np
import pytest
import torch

from phase0 import ROOT
from phase0.analysis import oracle as O
from phase0.processes import bridge_text as BT

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def cfg():
    return BT.load_config()


@pytest.fixture(scope="module")
def small(cfg, tmp_path_factory):
    c = BT.deep_update(cfg, {"corpus": {"n_train": 40, "n_heldout": 24}})
    root = tmp_path_factory.mktemp("bridge")
    BT.build_corpus(c, root)
    return c, root


# ------------------------------------------------------------------------------------------- exact posteriors
@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_filter_matches_brute_force(cfg, level):
    hmm = BT.BridgeHMM.from_cfg(BT.with_simplification(cfg, level))
    rng = np.random.default_rng(level)
    for _ in range(25):
        ep = hmm.sample(rng)
        T = int(rng.integers(1, 6))
        em = (ep["cues"] * 2 + ep["outcomes"])[:T]
        f, b = hmm.filter(em, ep["q_cue"]), hmm.brute_force(em, ep["q_cue"])
        np.testing.assert_allclose(f["joint"], b["joint"], atol=1e-12)
        np.testing.assert_allclose(f["q_joint"], b["q_joint"], atol=1e-12)
        assert abs(f["p_approve"] - b["p_approve"]) < 1e-12


@pytest.mark.parametrize("level", [0, 2])
def test_ablation_baselines_match_enumeration(cfg, level):
    """Description-only (final cue + length only) and regime-only (log only) answers are exact ablations."""
    import itertools

    hmm = BT.BridgeHMM.from_cfg(BT.with_simplification(cfg, level))
    E = hmm.emission()
    rng = np.random.default_rng(20 + level)
    for _ in range(10):
        ep = hmm.sample(rng)
        T = int(rng.integers(1, 5))
        em, c = (ep["cues"] * 2 + ep["outcomes"])[:T], ep["q_cue"]
        cue_num, reg_num = np.zeros((2, hmm.S)), np.zeros((2, hmm.S))
        for r in range(2):
            for path in itertools.product(range(hmm.S), repeat=T + 1):
                p = hmm.prior[r] * hmm.init[r, path[0]] * np.prod([hmm.trans[r, path[t - 1], path[t]]
                                                                   for t in range(1, T + 1)])
                cue_num[r, path[T]] += p * hmm.cue[path[T], c]
                reg_num[r, path[T]] += p * np.prod([E[r, path[t], em[t]] for t in range(T)])
        cue_p = float((cue_num / cue_num.sum() * hmm.policy).sum())
        reg_p = float((reg_num / reg_num.sum() * hmm.policy).sum())
        assert abs(BT.cue_only_p_approve(hmm, T, c) - cue_p) < 1e-12
        assert abs(hmm.filter(em, c)["p_approve_regime_only"] - reg_p) < 1e-12


@pytest.mark.parametrize("level", [0, 2])
def test_posterior_normalized_and_log_odds_identity(cfg, level):
    hmm = BT.BridgeHMM.from_cfg(BT.with_simplification(cfg, level))
    rng = np.random.default_rng(10 + level)
    lo0 = np.log(hmm.prior[0] / hmm.prior[1])
    for _ in range(200):
        ep = hmm.sample(rng)
        f = hmm.filter(ep["cues"] * 2 + ep["outcomes"], ep["q_cue"])
        assert np.all(f["joint"] >= 0) and np.all(f["q_joint"] >= 0)
        np.testing.assert_allclose(f["joint"].sum((1, 2)), 1, atol=1e-12)
        assert abs(f["q_joint"].sum() - 1) < 1e-12
        p, pl = f["joint"][:, 0].sum(-1), f["joint"][:, 1].sum(-1)
        np.testing.assert_allclose(f["log_odds"], np.log(p / pl), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(f["log_odds"], lo0 + np.cumsum(f["llr"]), atol=1e-10)
        assert abs(f["q_log_odds"] - np.log(f["q_joint"][0].sum() / f["q_joint"][1].sum())) < 1e-9
        assert 0 <= f["p_approve"] <= 1


def test_stored_targets_match_filter(small):
    c, root = small
    hmm = BT.BridgeHMM.from_cfg(c)
    corp = BT.load_corpus("heldout", c, root)
    tg = corp["targets"]
    for i in range(5):
        r = tg[tg.episode == i]
        s, q = r[r.kind == "sentence"], r[r.kind == "question"].iloc[0]
        f = hmm.filter(s["cue"].to_numpy() * 2 + s["outcome"].to_numpy(), int(q["cue"]))
        np.testing.assert_allclose(s["log_odds"], f["log_odds"])
        np.testing.assert_allclose(s["llr"], f["llr"])
        assert abs(corp["bayes_p_approve"][i] - f["p_approve"]) < 1e-12
        assert len(corp["boundary_idx"][i]) == len(s)
        assert corp["question_idx"][i] < corp["answer_idx"][i] == len(corp["tokens"][i]) - 1
        assert np.all(np.diff(corp["boundary_idx"][i]) > 0) and corp["boundary_idx"][i][-1] < corp["question_idx"][i]


def test_boundary_tokens_end_sentences(cfg, small):
    c, root = small
    tok = BT.tokenizer(c)
    corp = BT.load_corpus("train", c, root)
    for i in range(5):
        ids = corp["tokens"][i]
        for b in corp["boundary_idx"][i]:
            assert "." in tok.decode([int(ids[b])])
        assert "?" in tok.decode([int(ids[corp["question_idx"][i]])])


# ------------------------------------------------------------------------------------------------------ splits
def test_template_and_entity_splits_disjoint(cfg, small):
    tr, ho = BT.pools(cfg, "train"), BT.pools(cfg, "heldout")
    for k in ("frames", "names", "depts"):
        assert not set(tr[k]) & set(ho[k]), k
    assert len(tr["frames"]) == 30 and len(ho["frames"]) == 10
    assert not {BT.NAMES[i] for i in tr["names"]} & {BT.NAMES[i] for i in ho["names"]}
    assert not {BT.DEPARTMENTS[i] for i in tr["depts"]} & {BT.DEPARTMENTS[i] for i in ho["depts"]}
    c, root = small
    for split, pool in (("train", tr), ("heldout", ho)):
        tg = BT.load_corpus(split, c, root)["targets"]
        sent = tg[tg.kind == "sentence"]
        assert set(sent["frame"]) <= set(pool["frames"])
        assert set(tg["name"]) <= set(pool["names"]) and set(tg["dept"]) <= set(pool["depts"])


# ---------------------------------------------------------------------------------------------- contrast pairs
def _spec_diffs(a, b):
    (ea, sa), (eb, sb) = a, b
    idx = set()
    for k in ("cues", "outcomes"):
        idx |= set(np.flatnonzero(ea[k] != eb[k]).tolist())
    for k in ("frame", "name", "dept", "item", "cue_phrase", "outcome_word"):
        idx |= set(np.flatnonzero(sa[k] != sb[k]).tolist())
    if ea["q_cue"] != eb["q_cue"]:
        idx.add(len(ea["cues"]))
    return idx


@pytest.mark.parametrize("variable", ["evidence", "department"])
def test_contrast_pairs_differ_in_exactly_one_sentence(small, variable):
    c, root = small
    tok = BT.tokenizer(c)
    hmm = BT.BridgeHMM.from_cfg(c)
    pr = BT.factory_pairs(variable, 6, "train", cfg=c, root=root)["pairs"]
    assert len(pr) == 6
    for p in pr:
        assert _spec_diffs(p["base_spec"], p["src_spec"]) == {p["sentence"]}
        assert len(p["base_tokens"]) == len(p["src_tokens"])
        diff = np.flatnonzero(p["base_tokens"] != p["src_tokens"])
        j, bt = p["sentence"], p["boundary_idx"]
        lo = bt[j - 1] + 1 if j > 0 else 0
        assert diff.min() >= lo and diff.max() <= bt[j]
        lb = tok.decode(p["base_tokens"]).split("\n")
        ls = tok.decode(p["src_tokens"]).split("\n")
        assert len(lb) == len(ls) and sum(x != y for x, y in zip(lb, ls)) == 1
        e2 = p["src_spec"][0]
        f = hmm.filter(e2["cues"] * 2 + e2["outcomes"], e2["q_cue"])
        assert abs(f["q_log_odds"] - p["src_log_odds_q"]) < 1e-12
        dllr = abs(p["src_llr_edit"] - p["base_llr_edit"])
        if variable == "evidence":
            assert dllr >= c["contrast"]["min_dllr"]
        else:
            assert dllr < 1e-12 and abs(p["src_log_odds_q"] - p["base_log_odds_q"]) < 1e-12


# ------------------------------------------------------------------------------------------- oracle injection
def test_steer_noop_at_zero_and_formula():
    g = torch.Generator().manual_seed(0)
    resid = (torch.randn(2, 7, 32, generator=g) * 5).to(torch.bfloat16)
    pos = torch.tensor([2, 4])
    vec = torch.randn(2, 2, 32, generator=g)
    assert torch.equal(O.steer(resid, pos, vec, 0.0), resid)
    out = O.steer(resid, pos, vec, 1.0)
    orig = resid[:, pos]
    exp = (torch.nn.functional.normalize(vec.float(), dim=-1) * orig.float().norm(dim=-1, keepdim=True)).to(
        torch.bfloat16) + orig
    assert torch.equal(out[:, pos], exp)
    keep = torch.tensor([0, 1, 3, 5, 6])
    assert torch.equal(out[:, keep], resid[:, keep])
    # the injected direction is norm-matched: scaling the vector changes nothing
    assert torch.equal(O.steer(resid, pos, vec * 37.0, 1.0), out)


@pytest.fixture(scope="module")
def tiny():
    base = O.tiny_qwen3(vocab_size=512, n_layers=3, d_model=64, d_mlp=128, n_heads=2, n_kv_heads=1, head_dim=32,
                        seed=0, device=DEV)
    ids = torch.randint(0, 512, (2, 19), generator=torch.Generator().manual_seed(1)).to(DEV)
    with torch.no_grad():
        ref = base(ids).logits.clone()
    model = O.attach_tiny_lora(base, r=4, seed=0)
    return model, ids, ref


def test_injection_hook_noop_and_decode_steps(tiny):
    model, ids, _ = tiny
    pos = torch.tensor([3, 5])
    vec = torch.randn(2, 2, 64, generator=torch.Generator().manual_seed(2)).to(DEV)
    with torch.no_grad():
        plain = model(ids).logits
        with O.injected(model, 1, pos, vec, 0.0):
            zero = model(ids).logits
        with O.injected(model, 1, pos, vec, 1.0):
            on = model(ids).logits
            one_tok = model(ids[:, :1]).logits  # sequence length 1: treated as a cached decode step, untouched
        with O.injected(model, 1, pos, None, 1.0):
            none = model(ids).logits
        plain1 = model(ids[:, :1]).logits
    assert torch.equal(zero, plain) and torch.equal(none, plain)
    assert not torch.equal(on[:, pos[0]:], plain[:, pos[0]:])
    assert torch.equal(on[:, :pos[0]], plain[:, :pos[0]])  # causal: earlier positions unaffected
    assert torch.equal(one_tok, plain1)


def test_adapter_toggle_restores_base_logits_bit_for_bit(tiny):
    model, ids, ref = tiny
    with torch.no_grad():
        on = model(ids).logits
        with model.disable_adapter():
            off = model(ids).logits
        on2 = model(ids).logits
        with O.adapter_off(model):
            own = O.final_logits(model, O.run_sites(model, ids)[-1])
    assert not torch.equal(on, ref)
    assert torch.equal(off, ref)
    assert torch.equal(on2, on)
    assert torch.equal(own, ref)  # the analysis forward loop is the HF forward


def test_relp_linearization_preserves_forward_values(tiny):
    spec = importlib.util.spec_from_file_location("step5_bridge", ROOT / "scripts" / "step5_bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, ids, ref = tiny
    with torch.no_grad(), O.adapter_off(model), mod.linearized(model):
        lin = model(ids).logits
    assert torch.equal(lin, ref)
    with torch.no_grad(), O.adapter_off(model):
        assert torch.equal(model(ids).logits, ref)  # patches removed on exit


def test_parse_label_and_controls():
    labels = {"strict": ["strict"], "lenient": ["lenient"]}
    assert O.parse_label("The policy is Lenient.", labels) == "lenient"
    assert O.parse_label("strict, not lenient", labels) == "strict"
    assert O.parse_label("no idea", labels) is None
    rng = np.random.default_rng(0)
    for n in (2, 3, 10):
        assert not np.any(O.derangement(n, rng) == np.arange(n))
    v = torch.randn(5, 1, 16)
    r = O.random_direction_control(v, 0)
    torch.testing.assert_close(r.norm(dim=-1), v.norm(dim=-1))
    np.testing.assert_array_equal(O.confidence_level(np.array([0.5, 0.2, 0.9, 0.995]), [0.8, 0.97]), [0, 1, 1, 2])
