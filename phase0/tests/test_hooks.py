"""Hook correctness tests (spec 'Hook types' table)."""
import pytest
import torch

from phase0.model.hooks import (capture_hook, clamp_hook, collect_kv, hooked, kv_patch_spec, replace_hook,
                                run_with_cache, soft_interchange_hook)
from phase0.model.transformer import ModelConfig, Transformer

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make(seed=0, d_mlp=32, layers=3):
    torch.manual_seed(seed)
    cfg = ModelConfig(n_layers=layers, d_model=16, n_heads=4, d_head=8, d_mlp=d_mlp, context=24, init_std=0.3)
    return Transformer(cfg).to(DEV).eval()


def toks(seed, B=6, T=24):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(1, 4, (B, T), generator=g)
    t[:, 0] = 0
    return t.to(DEV)


@pytest.mark.parametrize("d_mlp", [32, 0])
def test_capture_is_bit_identical(d_mlp):
    m = make(d_mlp=d_mlp)
    x = toks(1)
    with torch.no_grad():
        ref = m(x)
    logits, cache = run_with_cache(m, x, m.site_names())
    assert torch.equal(ref, logits)
    assert set(cache) == set(m.site_names())
    assert cache["attn.head_out.1"].shape == (6, 24, 4, 16)
    # head writes sum to the attention output
    assert torch.allclose(cache["attn.head_out.1"].sum(2), cache["attn.out.1"], atol=1e-6)


def test_self_patch_is_noop_and_full_patch_reproduces_source():
    m = make()
    base, src = toks(1), toks(2)
    _, cb = run_with_cache(m, base, m.site_names())
    _, cs = run_with_cache(m, src, m.site_names())
    with torch.no_grad():
        ref_b, ref_s = m(base), m(src)
        mask = torch.zeros(base.shape, dtype=torch.bool, device=DEV)
        mask[:, ::2] = True
        for site in m.site_names():
            if site.startswith("attn.pattern"):
                continue
            with hooked(m, [(site, replace_hook(cb[site], mask))]):
                assert torch.equal(m(base), ref_b), site
        # every residual site from the source, all positions -> source run
        hooks = [(s, replace_hook(cs[s])) for s in m.residual_sites()]
        with hooked(m, hooks):
            assert torch.equal(m(base), ref_s)


def test_kv_path_patch_locality():
    m = make()
    base, src = toks(3), toks(4)
    with torch.no_grad():
        ref = m(base)
        _, kv = collect_kv(m, src)
        _, kvb = collect_kv(m, base)
        t = 17
        keys = torch.zeros(24, dtype=torch.bool, device=DEV)
        keys[:t] = True
        others = torch.ones(24, dtype=torch.bool)
        others[t] = False
        for layer in range(3):
            out = m(base, kv_patches=kv_patch_spec(kv, [layer], keys, t, base_kv=kvb))
            assert torch.equal(out[:, others], ref[:, others])
            assert not torch.allclose(out[:, t], ref[:, t])
        # per-row query positions
        tq = torch.tensor([5, 9, 12, 17, 20, 23], device=DEV)
        kq = torch.arange(24, device=DEV)[None, :] < tq[:, None]
        out = m(base, kv_patches=kv_patch_spec(kv, [1], kq, tq, base_kv=kvb))
        for i, ti in enumerate(tq.tolist()):
            o = torch.ones(24, dtype=torch.bool)
            o[ti] = False
            assert torch.equal(out[i, o], ref[i, o])
        # self K/V patch is a no-op at every layer
        out = m(base, kv_patches=kv_patch_spec(kvb, range(3), keys, t, base_kv=kvb))
        assert torch.allclose(out, ref, atol=1e-6)
        # patching all layers and all columns from the source reproduces the source at t when token t is shared
        src2 = src.clone()
        src2[:, t] = base[:, t]
        _, kv2 = collect_kv(m, src2)
        out = m(base, kv_patches=kv_patch_spec(kv2, range(3), keys, t, base_kv=kvb))
        assert torch.allclose(out[:, t], m(src2)[:, t], atol=1e-5)

def test_soft_interchange_endpoints():
    m = make()
    base, src = toks(5), toks(6)
    sites = [f"mlp.act.{l}" for l in range(3)] + [f"attn.head_out.{l}" for l in range(3)]
    _, cs = run_with_cache(m, src, sites + ["resid_pre.0"])
    with torch.no_grad():
        noop = {}
        with hooked(m, [(s, capture_hook(noop)) for s in sites]):
            ref_b = m(base)
        ref_s = m(src)

        def hooks(alpha_val):
            hs = []
            for s in sites:
                U = cs[s].shape[-1] if s.startswith("mlp") else cs[s].shape[2]
                hs.append((s, soft_interchange_hook(cs[s], torch.full((U,), alpha_val, device=DEV))))
            return hs

        with hooked(m, hooks(1.0)):
            assert torch.equal(m(base), ref_b)
        # alpha = 0 on every unit, plus the embedding stream, reproduces the source
        with hooked(m, hooks(0.0) + [("resid_pre.0", replace_hook(cs["resid_pre.0"]))]):
            assert torch.allclose(m(base), ref_s, atol=1e-5)


def test_clamp_readout_consistency():
    m = make()
    base, src = toks(7), toks(8)
    _, cb = run_with_cache(m, base, ["resid_post.1"])
    _, cs = run_with_cache(m, src, ["resid_post.1"])
    W = torch.randn(5, 16, device=DEV)
    c = torch.randn(5, device=DEV)
    got = {}
    with hooked(m, [("resid_post.1", clamp_hook(W, cs["resid_post.1"])), ("resid_post.1", capture_hook(got))]):
        with torch.no_grad():
            m(base)
    read = got["resid_post.1"] @ W.T + c
    want = cs["resid_post.1"] @ W.T + c
    assert torch.allclose(read, want, atol=1e-4)
    # the orthogonal complement is untouched
    P = torch.linalg.pinv(W) @ W
    Q = torch.eye(16, device=DEV) - P
    assert torch.allclose(got["resid_post.1"] @ Q.T, cb["resid_post.1"] @ Q.T, atol=1e-4)


def test_relp_forward_value_unchanged():
    m = make()
    x = toks(9)
    with torch.no_grad():
        assert torch.allclose(m(x), m(x, relp=True), atol=1e-5)
