"""Determinism and seed-batched equivalence (short runs; the full-length check is scripts/check_determinism.py)."""
import torch

from phase0.model.batched import SeedStack, clip_per_seed, init_models
from phase0.model.transformer import ModelConfig, next_token_loss
from phase0.processes.mess3 import load_process, sample_batch

DEV = "cuda"
CFG = ModelConfig(n_layers=2, d_model=32, n_heads=4, d_head=8, d_mlp=64, context=128)


def _train_stack(seeds, steps=20, clip=1.0):
    proc = load_process("p2")
    stack = SeedStack(init_models(CFG, seeds, DEV))
    opt = torch.optim.AdamW(list(stack.params.values()), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    for step in range(1, steps + 1):
        tk = torch.stack([torch.from_numpy(sample_batch(proc, 32, 1000 + s, step)) for s in seeds]).to(DEV)
        stack.losses(tk).sum().backward()
        clip_per_seed(stack.params, clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return stack


def _train_single(seed, steps=20, clip=1.0):
    proc = load_process("p2")
    m = init_models(CFG, [seed], DEV)[0].train().set_fast(True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    for step in range(1, steps + 1):
        tk = torch.from_numpy(sample_batch(proc, 32, 1000 + seed, step)).to(DEV)
        next_token_loss(m(tk), tk).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return m


def test_stacked_training_is_bit_reproducible():
    a = _train_stack([0, 1])
    b = _train_stack([0, 1])
    for k in a.params:
        assert torch.equal(a.params[k], b.params[k]), k


def test_stacked_matches_unstacked():
    stack = _train_stack([3, 4])
    for i, s in enumerate([3, 4]):
        single = _train_single(s)
        sd = single.state_dict()
        for k, v in stack.state_dict(i).items():
            assert torch.allclose(v, sd[k], atol=1e-5, rtol=1e-4), (s, k, (v - sd[k]).abs().max())
