"""Trace a verified donor contrast through every pass-3 reader and test earlier-evidence paths."""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_belief_transport import load_heads, prepare, replace_writes
from inkling_parity import batches, save
from phase0.analysis.inkling import budget, load_checkpoint

NAMES = ("q", "k", "v", "mlp")


def trace(
    model,
    tokens,
    *,
    writer=None,
    block_positions=(),
    kv_source=None,
    kv_positions=(),
    kv_layers=(),
    record_kv=False,
    clean_restore=None,
    mask_positions=(),
    value_edit=None,
):
    core = model.model.language_model
    cfg = core.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    width = end - start
    position = tokens.shape[1] - 1
    seq = tokens.shape[1]
    calls = 0
    layer, active = -1, False
    features, routing, gates, attn_mass, bank, payloads = {}, {}, {}, {}, {}, {}
    saved_writer = {}
    actual_projection = {}
    writer_calls = [0, 0]
    block_ends = [end - cfg.n_layers_per_attn_res_block - 1, end - 1]

    def put(site, value):
        features[(layer, site)] = value.detach().float().cpu()

    def read_message(module, inputs, out):
        nonlocal calls, layer, active
        old, last, idx = inputs
        if idx != calls % width:
            raise RuntimeError("Cross-pass calls are out of order")
        active = calls // width == 1
        calls += 1
        layer = idx
        if not active:
            return
        values = module.norm(torch.cat((old[:, -1], last[:, -1, None]), -2).float())
        beta = (module.query[idx].float() @ values.transpose(-1, -2) * values.shape[-1] ** -0.5).softmax(-1)
        torch.testing.assert_close(beta @ values, out[:, -1], atol=3e-4, rtol=3e-4)
        routing[layer] = beta.cpu()
        for j, name in enumerate(NAMES):
            put(f"{name}.routed", out[:, -1, j])

    def projection(name, kind):
        def hook(module, args, out):
            if active:
                actual_projection[layer, name, kind] = out[:, -1].float().tanh()

        return hook

    def gate_hook(name):
        def hook(module, args, out):
            if not active:
                return
            x, m = (v[:, -1].float() for v in args)
            gamma = actual_projection[layer, name, "gain"]
            kappa = 1 - actual_projection[layer, name, "forget"]
            kept = kappa * x
            carried = gamma * m
            torch.testing.assert_close(kept + carried, out[:, -1], atol=0, rtol=0)
            payloads[layer, name] = carried.detach().clone()
            if clean_restore is not None:
                out = out.clone()
                out[:, -1] = kept + clean_restore[layer, name].to(kept)
            put(f"{name}.ungated_base", x)
            put(f"{name}.gain_payload", carried if clean_restore is None else clean_restore[layer, name])
            put(f"{name}.kept_base", kept)
            put(f"{name}.mixed", out[:, -1])
            gates[layer, name] = torch.stack(
                [gamma.square().mean(-1).sqrt(), kappa.square().mean(-1).sqrt()], -1
            ).cpu()
            return out

        return hook

    def attn_pre(module, args, kwargs):
        if not active:
            return
        for name, key in zip(
            NAMES[:3], ("hidden_states", "key_hidden_states", "value_hidden_states"), strict=True
        ):
            if value_edit is not None and layer == 0 and name == "v":
                values = kwargs[key].clone()
                values[:, -1] = value_edit.to(values)
                kwargs = dict(kwargs, value_hidden_states=values)
            put(f"{name}.input", kwargs[key][:, -1])
        if mask_positions:
            mask = kwargs["attention_mask"]
            if mask is None:
                mask = torch.zeros(
                    (tokens.shape[0], 1, seq, seq), device=tokens.device, dtype=kwargs["hidden_states"].dtype
                )
                mask.masked_fill_(
                    torch.ones((seq, seq), device=tokens.device, dtype=torch.bool).triu(1),
                    torch.finfo(mask.dtype).min,
                )
            else:
                mask = mask.clone()
            if mask.dtype == torch.bool:
                dtype = kwargs["hidden_states"].dtype
                mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, torch.finfo(dtype).min)
            mask[..., position, list(mask_positions)] = torch.finfo(mask.dtype).min
            return args, dict(kwargs, attention_mask=mask)
        if value_edit is not None and layer == 0:
            return args, kwargs

    def attn_post(module, args, out):
        if not active:
            return
        put("attention.write", out[0][:, -1])
        weights = out[1][:, :, -1].float()
        attn_mass[layer] = [
            float(weights[..., list(p)].sum(-1).mean()) for p in (block_positions, kv_positions)
        ]
        if mask_positions:
            assert not bool(weights[..., list(mask_positions)].any())

    def kv_hook(name):
        def hook(module, args, out):
            if not active or not kv_positions:
                return
            indices = list(kv_positions)
            if record_kv:
                bank[layer, name] = out[:, :, indices].detach().clone()
            if kv_source is not None and layer in kv_layers:
                out = out.clone()
                out[:, :, indices] = kv_source[layer, name].to(out)
                return out

        return hook

    def mlp_pre(module, args):
        if active:
            put("mlp.input", args[0][:, -1])

    def write(site):
        def hook(module, args, out):
            if active:
                put(site, out[:, -1])

        return hook

    def writer_head(block):
        def hook(module, args, out):
            writer_calls[block] += 1
            if writer_calls[block] == 2:
                saved_writer[block] = out[0, -1].detach().clone()

        return hook

    with (
        budget(model, 3),
        torch.no_grad(),
        replace_writes(model, writer) if writer is not None else nullcontext(),
        ExitStack() as st,
    ):
        st.callback(core.message_input.register_forward_hook(read_message).remove)
        for block, index in enumerate(block_ends):
            st.callback(core.layers[index].register_forward_hook(writer_head(block)).remove)
        for l in core.layers[start:end]:
            for name in NAMES:
                gate = getattr(l, f"{name}_message_gate")
                st.callback(gate.message_gate_proj.register_forward_hook(projection(name, "gain")).remove)
                st.callback(gate.forget_gate_proj.register_forward_hook(projection(name, "forget")).remove)
                st.callback(gate.register_forward_hook(gate_hook(name)).remove)
            st.callback(l.self_attn.register_forward_pre_hook(attn_pre, with_kwargs=True).remove)
            st.callback(l.self_attn.register_forward_hook(attn_post).remove)
            st.callback(l.self_attn.k_proj.register_forward_hook(kv_hook("key")).remove)
            st.callback(l.self_attn.v_proj.register_forward_hook(kv_hook("value")).remove)
            st.callback(l.mlp.register_forward_pre_hook(mlp_pre).remove)
            st.callback(
                l.post_attention_convolution.register_forward_hook(write("attention.convolved")).remove
            )
            st.callback(l.post_mlp_convolution.register_forward_hook(write("mlp.write")).remove)
            st.callback(l.register_forward_hook(write("layer.write")).remove)
        result = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    assert calls == width * 2 and writer_calls == [3, 3]
    return dict(
        features=features,
        routing=routing,
        gates=gates,
        attn_mass=attn_mass,
        bank=bank,
        payloads=payloads,
        writer=torch.stack([saved_writer[i] for i in range(2)]),
        logits=result.logits[:, -1].float(),
        cache=result.cache,
    )


def fit_site_heads(x, y):
    # [sites, examples, width] dual ridge fit in centered log-probability coordinates.
    y = y.log()
    y = y - y.mean(-1, keepdim=True)
    ym = y.mean(0)
    center = x.mean(1, keepdim=True)
    change = x - center
    gram = change @ change.transpose(1, 2)
    lam = 0.01 * gram.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-8)
    reg = gram + torch.eye(gram.shape[-1]) * lam[:, None, None]
    coeff = torch.linalg.solve(reg, (y - ym).expand(len(gram), -1, -1))
    weight = change.transpose(1, 2) @ coeff
    return weight, ym - (center @ weight).squeeze(1)


def training(model, rows, size):
    sets = {}
    order = None
    for i, chunk in enumerate(batches(rows, size), 1):
        x = trace(model, torch.stack([r["tokens"] for r in chunk]))["features"]
        keys = sorted(x)
        if order is None:
            order = keys
        assert order == keys
        values = torch.stack([x[k] for k in keys], 1)
        for row, v in zip(chunk, values, strict=True):
            sets[row["history"]] = v
        if i % 4 == 0:
            print("Reader calibration batches", i, flush=True)
    result = {}
    for role in ("design", "verify"):
        rr = [r for r in rows if r["role"] == role]
        mats = torch.stack([sets[r["history"]] for r in rr], 1)
        targets = torch.stack([r["truth"][0].cpu() for r in rr])
        fits = [fit_site_heads(mats[j : j + 18], targets) for j in range(0, len(mats), 18)]
        result[role] = tuple(torch.cat(t, 0) for t in zip(*fits, strict=True))
    return order, result


def single(model, row, **kwargs):
    tokens = row["tokens"][None].expand(3, -1).contiguous()
    return trace(model, tokens, **kwargs)


@torch.no_grad()
def continue_forecasts(model, row, rec, readouts):
    # Branch three identical prefills over the three legal next observations.
    from inkling_two_pass import read_forward

    next_ids = torch.tensor(row["ids"], device=model.device)[:, None]
    with budget(model, 3):
        states, logits, _ = read_forward(model, next_ids, cache=rec["cache"], use_cache=True)
    p = logits[:, row["ids"]].softmax(-1)
    mass = logits.softmax(-1)[:, row["ids"]].sum(-1)
    posterior = [readouts[3, j + 1](states[j, -2:].float())[0].softmax(0).tolist() for j in range(3)]
    return dict(native=p.tolist(), candidate_mass=mass.tolist(), posterior=posterior)


def probability(fits, z, role):
    w, b = fits[role]
    return (torch.einsum("si,sij->sj", z, w) + b).softmax(-1)


@torch.no_grad()
def evaluate(model, rows, pairs, heads, order, fits, out):
    _, old_verify, old_readers, _ = heads
    pre = out / "paths.jsonl"
    act = out / "sites.jsonl"
    by_name = {}
    for h in {x for pair in pairs for x in pair}:
        r = rows[h]
        k = len(r["tokens"])
        # Four symbol observations are known to occupy exactly the final four token positions.
        assert list(r["tokens"][-4:].tolist()) == [r["ids"]["ABC".index(c)] for c in h]
        evidence = tuple(range(k - 4, k - 1))
        by_name[h] = single(model, r, block_positions=evidence, kv_positions=evidence, record_kv=True)
    for a, b in pairs:
        row, donor = rows[a], rows[b]
        k = len(row["tokens"])
        evidence = tuple(range(k - 4, k - 1))
        control = tuple(range(k - 7, k - 4))
        base, source = by_name[a], by_name[b]
        writer = source["writer"]
        target = row["truth"].cpu()
        shifted = donor["truth"].cpu()
        rec = single(model, row, writer=writer, block_positions=evidence, kv_positions=control)
        identity = single(model, row, writer=base["writer"], block_positions=evidence, kv_positions=control)
        torch.testing.assert_close(identity["logits"], base["logits"], atol=0, rtol=0)
        torch.testing.assert_close(rec["writer"], writer, atol=0, rtol=0)
        # Routed messages depend entirely on the previous two block values at this token.
        for key in order:
            if key[1].endswith(".routed"):
                torch.testing.assert_close(rec["features"][key], source["features"][key], atol=0, rtol=0)
        settings = [
            ("clean", single(model, row, block_positions=evidence, kv_positions=control)),
            ("writer", rec),
            ("identity", identity),
            (
                "obs_mask_clean",
                single(model, row, block_positions=evidence, kv_positions=control, mask_positions=evidence),
            ),
            (
                "obs_mask_writer",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=control,
                    mask_positions=evidence,
                ),
            ),
            (
                "other_mask_clean",
                single(model, row, block_positions=evidence, kv_positions=control, mask_positions=control),
            ),
            (
                "other_mask_writer",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=control,
                    mask_positions=control,
                ),
            ),
            (
                "obs_kv_clean",
                single(
                    model,
                    row,
                    block_positions=evidence,
                    kv_positions=evidence,
                    kv_source=source["bank"],
                    kv_layers=range(12),
                ),
            ),
            (
                "obs_kv_writer",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=evidence,
                    kv_source=source["bank"],
                    kv_layers=range(12),
                ),
            ),
            (
                "obs_kv_first6",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=evidence,
                    kv_source=source["bank"],
                    kv_layers=range(6),
                ),
            ),
            (
                "obs_kv_last6",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=evidence,
                    kv_source=source["bank"],
                    kv_layers=range(6, 12),
                ),
            ),
            (
                "restore_payload",
                single(
                    model,
                    row,
                    writer=writer,
                    block_positions=evidence,
                    kv_positions=control,
                    clean_restore=base["payloads"],
                ),
            ),
        ]
        onset = old_verify(base["writer"].float())[0].softmax(0).cpu()
        after = old_verify(rec["writer"].float())[0].softmax(0).cpu()
        if (after - shifted[0]).abs().sum() / 2 > 0.10 or (
            (after - onset) * (shifted[0] - target[0])
        ).sum() / (shifted[0] - target[0]).square().sum() < 0.80:
            raise RuntimeError("Previously qualified writer failed frozen verification")
        base_x = torch.stack([base["features"][key][0] for key in order])
        donor_x = torch.stack([source["features"][key][0] for key in order])
        donor_delta = donor_x - base_x
        for condition, replay in settings:
            x = torch.stack([replay["features"][key][0] for key in order])
            by_head = {}
            for head in fits:
                p = probability(fits, x, head)
                clean = probability(fits, base_x, head)
                by_head[head] = (p.tolist(), clean.tolist())
            logodds_terms = []
            w, _ = fits["verify"]
            dif = x - base_x
            # The same mixed-input readout measures kept and payload contributions in log odds.
            index = {key: i for i, key in enumerate(order)}
            for i, (l, name) in enumerate(order):
                if not name.endswith(".mixed"):
                    continue
                t = name.split(".")[0]
                p = index[l, f"{t}.gain_payload"]
                s = index[l, f"{t}.kept_base"]
                ld = shifted[0].log() - target[0].log()
                ld -= ld.mean()
                frac = [float((dif[j] @ w[i] @ ld) / ld.square().sum()) for j in (p, s, i)]
                torch.testing.assert_close(
                    torch.tensor(sum(frac[:2])), torch.tensor(frac[2]), atol=2e-4, rtol=2e-4
                )
                logodds_terms.append(dict(layer=l, reader=t, payload=frac[0], kept=frac[1], mixed=frac[2]))
            nt = torch.einsum("si,si->s", dif, donor_delta) / donor_delta.square().sum(1).clamp_min(1e-8)
            save(
                act,
                dict(
                    recipient=a,
                    donor=b,
                    condition=condition,
                    metadata=order,
                    heads=by_head,
                    native_direction=nt.tolist(),
                    logodds_terms=logodds_terms,
                ),
            )
            later = continue_forecasts(model, row, replay, old_readers)
            if condition == "clean":
                clean_later = later
            if condition == "identity":
                assert clean_later == later
            first = replay["logits"][0]
            save(
                pre,
                dict(
                    recipient=a,
                    donor=b,
                    condition=condition,
                    writer_verify=old_verify(replay["writer"].float())[0].softmax(0).tolist(),
                    recipient_exact=target.tolist(),
                    donor_exact=shifted.tolist(),
                    beta={str(l): v[0].tolist() for l, v in replay["routing"].items()},
                    gains={f"{l}.{name}": v[0].tolist() for (l, name), v in replay["gates"].items()},
                    attention=replay["attn_mass"],
                    next_symbol=first[row["ids"]].softmax(0).tolist(),
                    **later,
                ),
            )
        print("Instrumented directed pair", a, b, flush=True)


@torch.no_grad()
def evaluate_cache_scope(model, rows, pairs, old_readers, out):
    """Factor donor observation keys and values at prefill and continuation."""
    cfg = model.model.language_model.config
    width = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    pass3_offset = cfg.num_hidden_layers + width
    prefill_results = {
        (r["recipient"], r["donor"], r["condition"]): r
        for line in (out / "paths.jsonl").read_text().splitlines()
        for r in [json.loads(line)]
    }
    with (out / "cache_scope.jsonl").open("x") as sink:
        for a, b in pairs:
            row = rows[a]
            seq = len(row["tokens"])
            positions = list(range(seq - 4, seq - 1))
            options = dict(block_positions=positions, kv_positions=positions)
            donor = single(model, rows[b], record_kv=True, **options)
            writer = donor["writer"]
            donor_edit = dict(kv_source=donor["bank"], kv_layers=range(width))
            banks = {}
            for prefill_donor, decode_donor in ((False, False), (True, True), (True, False), (False, True)):
                replay = single(model, row, writer=writer, **(donor_edit if prefill_donor else {}), **options)
                reference = prefill_donor == decode_donor
                if reference:
                    banks[prefill_donor] = {}
                for layer in range(width):
                    state = replay["cache"].layers[pass3_offset + layer]
                    assert state.get_seq_length() == seq
                    for name, cache in (("key", state.keys), ("value", state.values)):
                        retained = [p - (seq - cache.shape[-2]) for p in positions]
                        assert retained[0] >= 0, (
                            "Earlier observations fell outside the stored attention window"
                        )
                        if reference:
                            bank = cache[:, :, retained].clone()
                            if prefill_donor:
                                torch.testing.assert_close(bank, donor["bank"][layer, name], atol=0, rtol=0)
                            banks[prefill_donor][layer, name] = bank
                        else:
                            torch.testing.assert_close(
                                cache[:, :, retained], banks[prefill_donor][layer, name], atol=0, rtol=0
                            )
                            cache[:, :, retained] = banks[decode_donor][layer, name]
                later = continue_forecasts(model, row, replay, old_readers)
                anchor = "obs_kv_writer" if prefill_donor else "writer"
                native_early = replay["logits"][0, row["ids"]].softmax(0).tolist()
                prior = prefill_results[a, b, anchor]
                assert native_early == prior["next_symbol"]
                if prefill_donor == decode_donor:
                    assert all(later[k] == prior[k] for k in later)
                sink.write(
                    json.dumps(
                        dict(
                            recipient=a,
                            donor=b,
                            prefill_donor=prefill_donor,
                            decode_donor=decode_donor,
                            next_symbol=native_early,
                            **later,
                        )
                    )
                    + "\n"
                )
                sink.flush()
            print("Separated prefill and decode K/V for", a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("transport", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=7)
    p.add_argument(
        "--cache-scope", action="store_true", help="Add the prefill/decode K/V control to a completed trace"
    )
    a = p.parse_args()
    if a.batch < 1:
        p.error("Batch size must be positive")
    if not a.cache_scope:
        a.out.mkdir(parents=True, exist_ok=False)
    meta = json.loads(a.manifest.read_text())
    settings = json.loads((a.transport / "transport.jsonl").read_text().splitlines()[0])
    screened = json.loads((a.transport / "screened/transport.jsonl").read_text().splitlines()[0])
    if meta["commit"] != settings["checkpoint"]:
        p.error("Checkpoint must match verification head")
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tokenizer = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    n = len([v for v in settings["training"].values() if v in ("design", "verify")])
    rows = prepare(tokenizer, model.device, settings["seed"], n, include_screen=True)
    heads = load_heads(a.transport / "heads.pt", model.device)
    if a.cache_scope:
        prior = json.loads((a.out / "settings.json").read_text())
        assert prior["checkpoint"] == meta["commit"] and prior["pairs"] == screened["pairs"]
        evaluate_cache_scope(model, rows, screened["pairs"], heads[2], a.out)
        return
    fit = [r for r in rows.values() if r["role"] in ("design", "verify")]
    order, fits = training(model, fit, a.batch)
    torch.save(dict(order=order, fits=fits), a.out / "site_heads.pt")
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(
                checkpoint=meta["commit"],
                pairs=screened["pairs"],
                train={r["history"]: r["role"] for r in fit},
                depth=3,
                mask_selected=settings["learned"],
            ),
            indent=2,
        )
        + "\n"
    )
    evaluate(model, rows, screened["pairs"], heads, order, fits, a.out)


if __name__ == "__main__":
    main()
