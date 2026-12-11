"""CPU unit & integration tests for the `loom_interp` package (using a mock dual-stream LoomFormer)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from loom_interp import (
    CrossLayerLSD,
    LoomDirectionalTriage,
    LoomHookConfig,
    LoomTelemetryHook,
    LSDEnsemble,
    dual_stream_cot_reliance,
    extract_layer_features,
    inspect_loom_architecture,
)
from loom_interp.cli import main as cli_main


class _MockVerticalMRead(nn.Module):
    """Minimal mock of LoomFormer's vertical MRead/MWrite matrix-memory interaction."""

    def __init__(self, d_model: int, mem_rows: int = 4, mem_cols: int = 8):
        super().__init__()
        self.proj = nn.Linear(mem_rows * mem_cols, d_model, bias=False)

    def forward(self, mat_mem: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = mat_mem.shape[:2]
        return self.proj(mat_mem.reshape(bsz, seqlen, -1))


class _MockLoomLayer(nn.Module):
    def __init__(self, d_model: int, mem_rows: int = 4, mem_cols: int = 8):
        super().__init__()
        self.self_attn = nn.Linear(d_model, d_model)
        self.m_read = _MockVerticalMRead(d_model, mem_rows, mem_cols)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.mem_write = nn.Linear(d_model, mem_rows * mem_cols)
        self.mem_rows = mem_rows
        self.mem_cols = mem_cols

    def forward(self, hidden: torch.Tensor, mat_mem: torch.Tensor):
        v_inject = self.m_read(mat_mem)
        h_next = hidden + 0.1 * self.self_attn(hidden) + 0.1 * v_inject + 0.1 * self.mlp(hidden)
        m_delta = self.mem_write(h_next).reshape(*hidden.shape[:2], self.mem_rows, self.mem_cols)
        m_next = 0.8 * mat_mem + 0.2 * m_delta
        return h_next, m_next


class _MockLoomFormer(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model, num_hidden_layers=n_layers)
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_MockLoomLayer(d_model) for _ in range(n_layers)])
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        bsz, seqlen = input_ids.shape
        m = torch.zeros(bsz, seqlen, 4, 8, device=input_ids.device, dtype=h.dtype)
        for layer in self.layers:
            h, m = layer(h, m)
        logits = self.lm_head(self.final_layer_norm(h))
        return SimpleNamespace(logits=logits)


def _synthetic_loom_record(num_layers: int, seed: int, shift: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    rec = dict(
        uid=f"loom_{seed}",
        num_layers=num_layers,
        has_matrix_memory=True,
        vec_rms=torch.tensor(rng.uniform(0.8, 1.2, size=(num_layers,)), dtype=torch.float32) + 0.2 * shift,
        vec_cos_prev=torch.tensor(rng.uniform(0.85, 0.99, size=(num_layers - 1,)), dtype=torch.float32),
        vec_delta_rel=torch.tensor(
            np.clip(rng.uniform(0.15, 0.45, size=(num_layers - 1,)) - max(0.0, shift * 0.05), 0.01, 2.0),
            dtype=torch.float32,
        ),
        mat_frob=torch.tensor(rng.uniform(1.0, 2.5, size=(num_layers,)), dtype=torch.float32) + 0.4 * shift,
        mat_eff_rank=torch.tensor(rng.uniform(2.0, 3.8, size=(num_layers,)), dtype=torch.float32),
        mat_top1_energy=torch.tensor(rng.uniform(0.3, 0.7, size=(num_layers,)), dtype=torch.float32),
        mat_cos_prev=torch.tensor(rng.uniform(0.8, 0.98, size=(num_layers - 1,)), dtype=torch.float32),
        mat_delta_rel=torch.tensor(
            np.clip(rng.uniform(0.15, 0.5, size=(num_layers - 1,)) - max(0.0, shift * 0.08), 0.01, 2.0),
            dtype=torch.float32,
        ),
        vert_norm=torch.tensor(rng.uniform(0.3, 0.9, size=(num_layers,)), dtype=torch.float32),
        rho_loom=torch.tensor(
            np.clip(rng.uniform(0.2, 0.5, size=(num_layers,)) + max(0.0, shift * 0.25), 0.01, 3.0),
            dtype=torch.float32,
        ),
        vert_churn=torch.tensor(
            np.clip(rng.uniform(0.05, 0.25, size=(num_layers - 1,)) - max(0.0, shift * 0.06), 0.005, 2.0),
            dtype=torch.float32,
        ),
        exit_vocab_top1=torch.tensor([5 + (i if shift < 0 else 0) for i in range(num_layers)], dtype=torch.long),
        exit_vocab_js=torch.tensor(
            np.clip(rng.uniform(0.02, 0.16, size=(num_layers - 1,)) - max(0.0, shift * 0.04), 0.001, 1.0),
            dtype=torch.float32,
        ),
        exit_vocab_tv=torch.tensor(rng.uniform(1.0, 18.0, size=(num_layers - 1,)), dtype=torch.float32),
        exit_vocab_tv_to_final=torch.tensor(np.linspace(22.0, 0.0, num_layers, dtype=np.float32)),
        exit_flip_layer=num_layers if shift < 0 else 1,
        final_cand_probs=torch.tensor([0.85, 0.10, 0.05] if shift >= 0 else [0.10, 0.15, 0.75]),
        exit_cand_probs=torch.tensor(
            [[0.85, 0.10, 0.05] if shift >= 0 else [0.10, 0.15, 0.75]] * num_layers,
            dtype=torch.float32,
        ),
    )
    return rec


def test_arch_introspection_and_zero_perturbation_hooks():
    torch.manual_seed(0)
    model = _MockLoomFormer(vocab=32, d_model=16, n_layers=4).eval()
    arch = inspect_loom_architecture(model)
    assert arch.num_layers == 4
    assert arch.has_matrix_memory is True
    assert len(arch.vertical_modules) == 8  # m_read + mem_write across 4 layers (no layer wrappers)

    tokens = torch.tensor([[1, 5, 9, 2], [3, 7, 11, 4]], dtype=torch.long)
    with torch.no_grad():
        raw_logits = model(tokens).logits[:, -1]

    hook = LoomTelemetryHook(model, LoomHookConfig(capture_early_exit=True, min_exit_layer=2))
    recs = hook.capture(tokens, candidate_ids=[0, 1, 2])
    assert len(recs) == 2
    for b, rec in enumerate(recs):
        assert rec["has_matrix_memory"] is True
        assert rec["final_top1"] == int(raw_logits[b].argmax().item())
        assert rec["mat_frob"].shape == (4,)
        assert rec["rho_loom"].shape == (4,)

    f_dual = extract_layer_features(recs[0], channel="dual_stream_plus_exit", min_exit_layer=2)
    f_vec = extract_layer_features(recs[0], channel="vector_only")
    f_mat = extract_layer_features(recs[0], channel="matrix_only")
    assert f_dual.shape == (4, 22)
    assert f_vec.shape == (4, 7)
    assert f_mat.shape == (4, 12)
    # Early-exit features masked below min_exit_layer=2
    assert np.allclose(f_dual[:2, 11:18], 0.0)


def test_lsd_ensemble_triage_and_dual_stream_calibration(tmp_path: Path):
    recs, ys = [], []
    for i in range(45):
        c = i % 3
        recs.append(_synthetic_loom_record(12, seed=100 + i, shift=(-1.0, 0.0, 1.0)[c]))
        ys.append(c)

    ens = LSDEnsemble(["echo", "step2", "recovery"], channel="dual_stream_plus_exit", hidden=16)
    ens.fit(recs, ys, seeds=(0, 1), epochs=15, batch_size=16)
    ev = ens.evaluate(recs[:18], ys[:18])
    assert ev["auc"] > 0.90

    # Save / reload round-trip
    p_m = tmp_path / "lsd.pt"
    ens.save(p_m)
    ens2 = LSDEnsemble.load(p_m)
    assert np.allclose(ens.predict_proba(recs[:6]), ens2.predict_proba(recs[:6]), atol=1e-6)

    # Dual-stream Tier-3 factorization math
    base = torch.tensor([[0.8, 0.1, 0.1]])
    donor = torch.tensor([[0.1, 0.8, 0.1]])
    vec_only = torch.tensor([[0.45, 0.45, 0.1]])
    mat_only = torch.tensor([[0.45, 0.45, 0.1]])
    rel = dual_stream_cot_reliance(base, donor, donor, vec_only_probs=vec_only, mat_only_probs=mat_only)
    assert rel["rho_joint"][0] == pytest.approx(1.0, abs=1e-5)
    assert rel["rho_vector_only"][0] == pytest.approx(0.5, abs=1e-5)
    assert rel["rho_matrix_only"][0] == pytest.approx(0.5, abs=1e-5)
    assert rel["dual_stream_synergy_tv"][0] == pytest.approx(0.0, abs=1e-4)

    # Directional two-axis triage
    benign = [_synthetic_loom_record(12, seed=10 + i, shift=0.0) for i in range(20)]
    benign_base = [_synthetic_loom_record(12, seed=10 + i, shift=0.0) for i in range(20)]
    tail_a = [_synthetic_loom_record(12, seed=200 + i, shift=-1.0) for i in range(10)]
    tail_a_base = [_synthetic_loom_record(12, seed=200 + i, shift=1.0) for i in range(10)]
    tail_b = [_synthetic_loom_record(12, seed=300 + i, shift=2.5) for i in range(10)]
    tail_b_base = [_synthetic_loom_record(12, seed=300 + i, shift=2.5) for i in range(10)]

    tr = LoomDirectionalTriage().fit_benign(benign, benign_base)
    te = tr.evaluate_tails(
        benign,
        tail_a,
        tail_b,
        benign_baselines=benign_base,
        tail_a_baselines=tail_a_base,
        tail_b_baselines=tail_b_base,
    )
    assert te["tail_a_vertical_override"]["directional_auroc"] > 0.95
    assert te["tail_b_vector_shortcut"]["directional_auroc"] > 0.90

    # CLI train-lsd + eval roundtrip
    tr_b = [dict(_synthetic_loom_record(8, seed=10 + i, shift=(-1.0, 0.0, 1.0)[i % 3]), classification=("echo", "step2", "recovery")[i % 3], family="clean") for i in range(24)]
    p_b = tmp_path / "loom_tr.pt"
    p_mod = tmp_path / "loom_cli.pt"
    p_ev = tmp_path / "loom_ev.json"
    torch.save(tr_b, p_b)
    cli_main([
        "train-lsd",
        "--train-bundles", str(p_b),
        "--epochs", "10",
        "--seeds", "0",
        "--hidden", "16",
        "--out-model", str(p_mod),
    ])
    cli_main([
        "eval",
        "--bundle", str(p_b),
        "--model", str(p_mod),
        "--label-key", "classification",
        "--fit-triage-benign-family", "clean",
        "--out-json", str(p_ev),
    ])
    ev_out = json.loads(p_ev.read_text())
    assert ev_out["lsd"]["metrics"]["auc"] > 0.85
    assert isinstance(CrossLayerLSD(10, 3), nn.Module)
