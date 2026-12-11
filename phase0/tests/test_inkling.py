"""Offline integration fixture with repeated modules, two prior-block reads and a contextual coda."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json

import torch
from torch import nn

from phase0.analysis.inkling import cases


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.query = nn.Parameter(torch.randn(2, 4, 6))

    def forward(self, block, last, idx):
        values = torch.cat([block, last.unsqueeze(-2)], dim=-2)
        weights = (self.query[idx] @ values.transpose(-2, -1) / 6**0.5).softmax(-1)
        return weights @ values


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        core = nn.Module()
        self.model.language_model = core
        core.config = SimpleNamespace(loop_layer_index_start=0, loop_layer_index_end=2,
                                      n_layers_per_attn_res_block=1, loop_num_passes=3)
        core.layers = nn.ModuleList([nn.Sequential(nn.Linear(6, 6), nn.Tanh()) for _ in range(2)])
        core.message_input = Reader()
        core.norm = nn.LayerNorm(6)
        self.embed = nn.Embedding(128, 6)
        self.lm_head = nn.Linear(6, 128)
        self.logit_softcap = nn.Identity()
        self.device = torch.device("cpu")

    def forward(self, input_ids, use_cache, logits_to_keep):
        assert not use_cache
        core = self.model.language_model
        prefix = self.embed(input_ids).cumsum(1) / torch.arange(1, input_ids.shape[1]+1)[None, :, None]
        prev2 = prev3 = prefix
        for t in range(core.config.loop_num_passes):
            h = prefix
            for i, layer in enumerate(core.layers):
                if t:
                    h = h + core.message_input(prev2.unsqueeze(-2), prev3, i).mean(-2)
                h = layer(h)
                if i == 0:
                    block2 = h
            prev2, prev3 = block2, h
        return SimpleNamespace(logits=self.lm_head(core.norm(h[:, -1:])))


class Tokenizer:
    def encode(self, s, add_special_tokens=False):
        # Each space-prefixed capital is one candidate token.
        return [ord(c) for c in s.replace(" ", "")]


def test_depth_pairs_capture_and_nested_masks(tmp_path):
    audit = script("inkling_audit")
    edges = script("inkling_edges")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = Fixture().eval()
        dataset = list(cases(4, 12))
        groups = []
        for i in range(4):
            batch = dataset[4*i:4*i+4]
            _, base, same, flip = batch
            assert base["route"][1] != same["route"][1]
            assert base["target"] == same["target"] != flip["target"]
            traces = audit.collect(model, Tokenizer(), batch, tmp_path, 0, 5)
            assert traces[-1]["states"].shape == (10, 2, 6)
            assert traces[-1]["routing"].shape == (9, 2, 4, 2)
            torch.save(traces, tmp_path / "group.pt")
            groups.append(torch.load(tmp_path / "group.pt"))
        audit.evaluate([r for g in groups for r in g], model, tmp_path)
        edges.run(model, groups, tmp_path / "edges.jsonl", 6, 3)
        edges.run(model, groups, tmp_path / "route_edges.jsonl", 6, 3, "first_link")
        contrast = [json.loads(s) for s in (tmp_path / "route_readout.jsonl").read_text().splitlines()]
        assert all(abs(r["donor_margin_delta"]) < 1e-5 for r in contrast if r["depth"] < 5)
        assert any(r["depth"] == 6 and r["writer_pass"] == 5 for r in contrast)
        report = script("inkling_report")
        assert len(report.summarize(tmp_path)) == 8
        report.plot_beliefs(tmp_path, tmp_path / "beliefs.png")
        rows = [r for g in groups for r in g if r["case"]["variant"] in ("base", "same")]
        class Query:
            def label_logprobs(self, prompt, layer, vector, labels, n):
                z = torch.zeros(16) if vector is None else vector.reshape(16)
                return z.log_softmax(0)[None].numpy()
        def query():
            return list(script("inkling_oracle").evaluate(rows, native, Query(), 18))
        native = torch.randn(len(rows), 16)
        answers = query()
        early = [r for r in answers if r["depth"] == 3]
        assert len(early) == 5 and all(r["group"] == 0 for r in answers)
        rows = [dict(r, states=r["states"].clone()) for r in rows]
        for r in rows:
            r["states"][3:] += 1
        assert early == [r for r in query() if r["depth"] == 3]
        assert model.model.language_model.config.loop_num_passes == 3
        beliefs = [json.loads(s) for s in (tmp_path / "beliefs.jsonl").read_text().splitlines()]
        assert all(r["group"] == 0 and abs(sum(r["estimate"])-1) < 1e-5 for r in beliefs)
        assert (tmp_path / "edges.jsonl").stat().st_size > 0
        grid = list(script("inkling_basin").scan(model, groups[0][1], 8, .03, 3, 17))
        assert len(grid) == 9 and grid[4]["read_position_separation"] == [0.] * 3
        jac = script("inkling_basin").derivative(model, groups[0][1], 8, .001, 17)
        assert abs(jac["measured_slope"] - jac["predicted_slope"]) < 1e-3
    finally:
        torch.set_num_threads(old)


def test_hf_coda_and_all_readers():
    import pytest
    from phase0.analysis.inkling import trace
    hf = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers import Inkling2LoopConfig
    cfg = Inkling2LoopConfig(text_config=dict(
        hidden_size=32, num_hidden_layers=4, vocab_size=128, unpadded_vocab_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, swa_num_attention_heads=4,
        swa_num_key_value_heads=2, swa_head_dim=8, layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        n_layers_per_attn_res_block=1, loop_layer_index_start=1, loop_layer_index_end=3, n_routed_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=16, d_rel=4, rel_extent=16, loop_gate_rank=4),
        vision_config=dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           projection_hidden_dim=16, text_hidden_size=32))
    cfg._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    rng = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(731)
        model = hf.Inkling2LoopForConditionalGeneration(cfg).eval().requires_grad_(False)
        tokens = torch.tensor([[3, 11, 7, 5]])
        trajectory = trace(model, tokens, 10, coda_depths=range(3, 11))
        assert trajectory["gate_stats"].shape == (9, 2, 4, 2, 2)
        for depth in range(3, 11):
            actual = trace(model, tokens, depth)
            torch.testing.assert_close(trajectory["coda_logits"][depth], actual["logits"], atol=0, rtol=0)
            torch.testing.assert_close(trajectory["states"][:depth], actual["states"], atol=0, rtol=0)
    finally:
        torch.random.set_rng_state(rng)
        torch.set_num_threads(threads)


def test_ampere_expert_decode_matches_hf():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA packed-weight kernel")
    pytest.importorskip("transformers.models.inkling2_loop")
    from phase0.analysis.inkling_packed import PackedProjection
    g = torch.Generator().manual_seed(191)
    for packed in (True, False):
        for gate_up in (True, False):
            if packed:
                tensors = dict(weight=torch.randint(256, (3, 64, 48), dtype=torch.uint8, generator=g),
                               scale=torch.rand(3, 64, 6, generator=g).to(torch.float8_e4m3fn),
                               amax=torch.rand(3, generator=g), denominator=torch.tensor([2688.]))
            else:
                tensors = dict(weight=torch.randn(3, 64, 96, generator=g).to(torch.float8_e4m3fn),
                               scale=torch.randint(120, 134, (3, 64, 3), dtype=torch.uint8, generator=g))
            projection = PackedProjection({k: v.cuda() for k, v in tensors.items()}, gate_up)
            for idx in range(3):
                i = torch.tensor(idx, device="cuda")
                torch.testing.assert_close(projection[i], projection.reference(i), atol=0, rtol=0)
