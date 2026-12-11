"""Qualify the same-event shadow and its pass-two interventions without checkpoint weights."""

import pytest
import torch

from phase0.analysis.inkling_control_plane import capture_controls


def test_shadow_matches_the_independent_reader_edit(monkeypatch):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    from inkling_clean_events import prefill, run
    from inkling_layout_gate import describe, run_packet
    from inkling_macro_shadow import Replay, patch
    from inkling_native_ledger import Circuit
    from inkling_same_event import verify, verdicts

    cfg = Inkling2LoopConfig(
        text_config=dict(
            hidden_size=32, num_hidden_layers=4, vocab_size=128, unpadded_vocab_size=128,
            eos_token_id=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=8,
            layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
            n_layers_per_attn_res_block=1, loop_layer_index_start=1, loop_layer_index_end=3,
            n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
            d_rel=4, rel_extent=16, loop_gate_rank=4, loop_num_passes=3,
        ),
        vision_config=dict(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            projection_hidden_dim=16, text_hidden_size=32,
        ),
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(38)
        model = Inkling2LoopForConditionalGeneration(cfg).eval().requires_grad_(False)
        core = model.model.language_model
        core.message_input.query.normal_(std=0.25)
        for layer in core.layers[1:3]:
            for channel in ("q", "k", "v", "mlp"):
                getattr(layer, f"{channel}_message_gate").message_gate_proj.weight.normal_(std=0.5)
        heads = [(torch.randn(64, 3) * 0.1, torch.zeros(3)) for _ in range(2)]
    circuit = Circuit(model, torch.tensor([[3, 4, 5]]), [41, 42, 43])
    word = "ABCCABA"
    prefix = prefill(circuit, word)
    control = {}
    assert torch.equal(run(circuit, word, heads, prefix), run(circuit, word, heads, prefix, control=control))
    assert control[0].shape == (2, 3) and torch.isfinite(control[0]).all()
    commits, telemetry = [], {}
    traverse = circuit.traverse

    def observe(*args, decorate, **kwargs):
        def decorate_and_capture(stack, t):
            rows = {}
            decorate(stack, t)
            capture_controls(core, stack, rows, lanes=2)
            telemetry[t] = rows
        return traverse(*args, decorate=decorate_and_capture, **kwargs)

    monkeypatch.setattr(circuit, "traverse", observe)
    candidates = [(0, 1, "value"), (0, 1, "exclude")]
    result = verify(circuit, word, heads, prefix, candidates, commits.append)

    assert len(commits) == 1
    assert result["target"][:, -1].abs().max() > 0
    assert (result["target"][0] - result["target"][1]).abs().max() > 0
    for field in ("signed_error_tv", "full_vocab_error_tv", "installation_error_tv", "restoration_residual_tv"):
        assert float(result[field].max()) <= 0.0001
    assert max(result["mix_reconstruction_max_abs"].values()) < 1e-6
    assert all(float(v["error_max_abs"].max()) == 0 for v in result["message_fidelity"].values())
    assert len(result["reader_ids"]) == 20
    assert telemetry[0]["layers.1.q_message_gate.message_gate_proj:2"]["delta_rms"].shape == (2,)
    assert telemetry[0]["layers.1.mlp.gate:2"]["selected"].shape == (2, 2)
    names = [word[j] for j in range(3) for _ in range(2)]
    [claim] = verdicts(result, commits[0], word, [2, 3], names)
    assert claim["literal_symbol_correct"]
    assert claim["attention_write_changed"]
    assert not claim["verified_joint"]

    second_cut = [(2, 0, "value"), (2, 0, "exclude")]
    packed = verify(circuit, word, heads, prefix, candidates + second_cut, lambda _: None)
    assert float(packed["signed_error_tv"].max()) <= 0.0001
    torch.testing.assert_close(packed["target"][:2], result["target"], atol=1e-7, rtol=0)

    canonical_commit = []
    canonical = verify(circuit, word, heads, prefix, candidates, canonical_commit.append, nominated_lanes=[(0, 1)])
    assert not canonical_commit[0]["mediation_scheduled"]
    assert "installation_error_tv" not in canonical
    torch.testing.assert_close(canonical["target"], result["target"], atol=0, rtol=0)
    baseline = run_packet(circuit, word, heads, 3, [(1, candidates[0]), (2, candidates[1])], [0, 1])
    swap = run_packet(circuit, word, heads, 3, [(2, candidates[0]), (1, candidates[1])], [0, 2])
    metrics = describe(swap, swap, 0, 2, baseline, 1)
    assert float(metrics["effect_error_tv"].max()) < 1e-5
    assert metrics["edited_router"]["changed_sets"] == 0

    coda = Replay.__new__(Replay)
    coda.model, coda.core = model, core
    coda.width, coda.abcs, coda.tokens = 1, circuit.ids, torch.tensor([[41, 42]])
    coda.ids, coda.layers, coda.assignments = torch.tensor([0]), (2,), {}
    from inkling_macro_shadow import prefill as fill
    coda.initial = fill(model, torch.tensor([[3, 4, 5, 41, 42, 43]]), 1)
    coda.donor = fill(model, torch.tensor([[3, 4, 5, 43, 41, 42]]), 1)
    clean_coda = coda.run(capture_layers=(3,))

    def transplanted():
        cache = coda.cache(False)
        patch(cache, coda.donor, (3,), 0, {0: ("whole_state", 0, 8)})
        return cache

    coda_prediction = coda.predict_coda(clean_coda["tape"], (3,), transplanted())
    coda_actual = coda.run(cache=transplanted())
    torch.testing.assert_close(coda_prediction["full"], coda_actual["full"], atol=0, rtol=0)


def test_matched_geometry_keeps_writers_and_reconstructs_crossed_messages():
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    from inkling_native_ledger import Circuit, batch_capture
    from inkling_writer_groups import RECIPES, execute, program
    from inkling_writer_groups_eval import diagnostic

    cfg = Inkling2LoopConfig(
        text_config=dict(
            hidden_size=16, num_hidden_layers=24, vocab_size=128, unpadded_vocab_size=128,
            eos_token_id=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=8,
            layer_types=["hybrid_sliding"] * 23 + ["hybrid"],
            n_layers_per_attn_res_block=6, loop_layer_index_start=6, loop_layer_index_end=18,
            loop_num_passes=3, n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
            d_rel=4, rel_extent=16, loop_gate_rank=4,
        ),
        vision_config=dict(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            projection_hidden_dim=16, text_hidden_size=16,
        ),
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(91)
        model = Inkling2LoopForConditionalGeneration(cfg).eval().requires_grad_(False)
        core = model.model.language_model
        core.message_input.query.normal_(std=.3)
        for layer in core.layers[6:18]:
            for channel in ("q", "k", "v", "mlp"):
                getattr(layer, f"{channel}_message_gate").message_gate_proj.weight.normal_(std=.2)
        heads = [(torch.rand(32, 3), torch.zeros(3)) for _ in range(2)]
        writer_heads = [[(torch.rand(16, 3), torch.zeros(3)) for _ in range(2)] for _ in range(2)]
    circuit = Circuit(model, torch.tensor([[3, 4, 5]]), [40, 41, 42])
    words = ["ABABCAB", "AACBCAA", "BCCBCBB"]
    case = dict(history=words[0], writers=batch_capture(circuit, words)["writers"][:, :2, :2], sources=[0, 1])
    projections = [torch.eye(16)[:, :2] for _ in range(2)]
    baseline = diagnostic(circuit, heads, case, projections, writer_heads, matched_writer=True)
    result = diagnostic(circuit, heads, case, projections, writer_heads, matched_writer=True, control_plane=True)
    telemetry = result["control_plane"]
    assert result["identity"] < 1e-5
    assert telemetry["mix_reconstruction_max_abs"] < 1e-6
    assert set(telemetry["fiber_mix"]) == {"both", "reversed"}
    torch.testing.assert_close(result["groups"]["fiber"], baseline["groups"]["fiber"], atol=1e-7, rtol=0)
    assert all(float(rows["payload_only"].abs().max()) > 0 for rows in telemetry["fiber_mix"].values())
    for rows in telemetry["fiber_mix"].values():
        torch.testing.assert_close(rows["joint_install"], rows["full"], atol=1e-7, rtol=0)
        torch.testing.assert_close(rows["restored"], torch.zeros_like(rows["restored"]), atol=1e-7, rtol=0)
    lanes = program()
    for arm in ("geometry", "fiber", "left_block", "right_block"):
        lanes.extend((arm, recipe, None) for recipe in RECIPES)
    kwargs = dict(projections=projections, capture=True, matched_writer=True, control_plane=True)
    payload = execute(circuit, heads, case, lanes, **kwargs,
                      payload_arms=("live", "gates", "router", "both"))["payload"]
    assert set(payload["effects"]["both"]) == {"live", "gates", "router", "both"}
    assert payload["delta"]["both"].shape == (4, 2, 16)
    rank = execute(circuit, heads, case, lanes, **kwargs, payload_arms=("live", 2, 4, "zero"),
                   payload_basis=torch.eye(16))["payload"]
    for effects in rank["effects"].values():
        torch.testing.assert_close(effects["zero"], torch.zeros_like(effects["zero"]), atol=1e-7, rtol=0)
