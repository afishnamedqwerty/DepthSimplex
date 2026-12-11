"""Capture and edit attended evidence at Inkling's gated attention output."""

from contextlib import ExitStack

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_two_pass import read_forward


def weighted_reads(weights, values):
    """Return [batch, positions, heads * width] contributions before the output gate."""
    repeated = values.repeat_interleave(weights.shape[1] // values.shape[1], dim=1)
    return (weights[..., None].float() * repeated.float()).transpose(1, 2).flatten(2)


def matched_value_edit(weights, gate, projection, output_weight, values, donor, mode):
    """Split the donor contrast using the query-specific compressed read and match write norms."""
    b, kv, n, width = values.shape
    repeats = weights.shape[1] // kv
    heads = kv * repeats
    r = projection.shape[-1]
    projected = projection.reshape(1, kv, repeats, 1, width, r)
    scaled = gate.reshape(b, kv, repeats, 1, width, 1) * weights.float()[..., None, None].reshape(
        b, kv, repeats, n, 1, 1
    )
    map_at_position = (scaled * projected).sum(2).transpose(1, 2).reshape(b, n, kv * width, r)
    q, _ = torch.linalg.qr(map_at_position)
    delta = (donor.float() - values.float()).transpose(1, 2).reshape(b, n, kv * width, 1)
    explained = q @ (q.transpose(-1, -2) @ delta)
    rest = delta - explained

    def as_values(value):
        return value.reshape(b, n, kv, width).transpose(1, 2).contiguous()

    def write_norm(value):
        h = weighted_reads(weights, as_values(value)).sum(1) * gate.reshape(b, heads * width)
        return (h @ output_weight.T).norm(dim=-1, keepdim=True)[:, :, None, None]

    scale = write_norm(delta)
    explained = explained * (scale / write_norm(explained).clamp_min(1e-6))
    rest = rest * (scale / write_norm(rest).clamp_min(1e-6))
    test = torch.stack([delta, explained, rest, torch.zeros_like(delta)], 1)
    edit = test[torch.arange(b, device=mode.device), mode]
    return (values.float() + as_values(edit)).to(values)


class EvidenceReader:
    def __init__(self, model, dimensions=48):
        self.model = model
        self.core = model.model.language_model
        cfg = self.core.config
        self.layers = tuple(range(cfg.loop_layer_index_start, cfg.loop_layer_index_end))
        self.block = cfg.n_layers_per_attn_res_block
        rng = torch.Generator().manual_seed(47082)
        basis = torch.randn(cfg.hidden_size, dimensions, generator=rng) / dimensions**0.5
        self.basis = basis.to(model.device)
        self.projections = {}
        for i in self.layers:
            weight = self.core.layers[i].self_attn.o_proj.linear.weight.detach().float()
            self.projections[i] = weight.T @ basis.to(weight)

    def forward(
        self,
        tokens,
        cache,
        positions,
        *,
        source=None,
        alpha=None,
        verify=False,
        capture=True,
        grad_capture=False,
        edit_modes=None,
        tap=None,
        observers=None,
    ):
        """Replay one token. alpha restores original V contributions at selected readers.

        Source maps cache indices to donor V columns. Edits never copy donor attention
        weights or the donor's total attention output. Downstream queries are recomputed.
        """
        seen, gates, native_heads, features, routed, message_gains = {}, {}, {}, {}, {}, {}
        check = []
        edit_norms = []
        replaced = set()
        prefix = cache.layers[self.layers[0]].get_seq_length()

        def heads_at(i):
            def hook(module, args):
                native_heads[i] = args[0][:, -1]

            return hook

        def gate_at(i):
            def hook(module, args, out):
                gates[i] = out[:, -1].float().sigmoid()

            return hook

        def message_at(i):
            def hook(module, args, out):
                if seen.get(i, 0) < 2:
                    return
                message = args[1][:, -1].float()
                routed[i, seen[i] + 1] = ((message_gains[i] * message) @ self.basis).detach()

            return hook

        def gain_at(i):
            def hook(module, args, out):
                message_gains[i] = out[:, -1].float().tanh()

            return hook

        def inspect(i):
            def hook(module, args, kwargs, out):
                p = seen[i] = seen.get(i, 0) + 1
                if p < 3:
                    return
                slot = i + kwargs.get("cache_offset", 0)
                key = (slot, "values")
                donor = source.get(key) if source is not None else None
                observer = observers.get(slot) if observers is not None else None
                if donor is None and observer is None and not capture and not verify:
                    if tap is not None:
                        return tap.write(slot, out[0]), out[1]
                    return
                layer = cache.layers[slot]
                weights = out[1][:, :, -1]
                columns = [weights.shape[-1] - (prefix + 1 - j) for j in positions]
                values_at = [layer.values.shape[-2] - (prefix + 1 - j) for j in positions]
                if min(columns + values_at) < 0:
                    raise RuntimeError("Selected evidence is outside the attention window")
                values = layer.values[:, :, values_at]
                original = weighted_reads(weights[..., columns], values)
                gate = gates[i][:, None]
                selected = values
                if donor is not None:
                    replaced.add(key)
                    unit = (p - 3) * len(self.layers) + self.layers.index(i)
                    keep = alpha[:, unit] if alpha.ndim == 2 else alpha[unit]
                    keep = keep.reshape(-1, 1, 1, 1)
                    selected = torch.lerp(donor.float(), values.float(), keep).to(values)
                    if edit_modes is not None:
                        selected = matched_value_edit(
                            weights[..., columns],
                            gate[:, 0],
                            self.projections[i],
                            module.o_proj.linear.weight.float(),
                            values,
                            selected,
                            edit_modes,
                        )
                    if tap is not None:
                        selected = tap.values(
                            slot,
                            weights[..., columns],
                            gate[:, 0],
                            self.projections[i],
                            module.o_proj.linear.weight,
                            values,
                            selected,
                        )
                if observer is not None:
                    observer(weights[..., columns], gate[:, 0], module.o_proj.linear.weight, selected)
                if capture:
                    used = weighted_reads(weights[..., columns], selected) if donor is not None else original
                    evidence, read_gate = (used, gate) if grad_capture else (used.detach(), gate.detach())
                    compressed = (evidence * read_gate) @ self.projections[i]
                    features[p, i] = compressed
                if verify:
                    if weights.shape[-1] != layer.values.shape[-2]:
                        raise RuntimeError("Full decomposition requires the uncropped attention window")
                    total = weighted_reads(weights, layer.values).sum(1)
                    ref = native_heads[i].float()
                    err = (total - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-9)
                    check.append(err.detach())
                if donor is None:
                    if tap is not None:
                        return tap.write(slot, out[0]), out[1]
                    return
                # Use the original eager kernel and gate. Summing a BF16-rounded total plus a
                # separately rounded delta is numerically different and can change MoE routing.
                if weights.shape[-1] != layer.values.shape[-2]:
                    raise RuntimeError("Gated read edit requires the uncropped attention window")
                indexes = torch.tensor(values_at, device=values.device)
                v = layer.values.index_copy(2, indexes, selected)
                edited_total = torch.matmul(out[1], repeat_kv(v, module.num_key_value_groups))
                edited_total = edited_total.transpose(1, 2).contiguous().flatten(2)
                written = module.o_proj.linear((edited_total.float() * gates[i][:, None]).to(edited_total))
                if edit_modes is not None:
                    delta_feature = ((used - original) * gate) @ self.projections[i]
                    edit_norms.append(
                        torch.stack(
                            (
                                delta_feature.flatten(1).norm(dim=-1),
                                (written.float() - out[0]).flatten(1).norm(dim=-1),
                            ),
                            1,
                        )
                    )
                return (written if tap is None else tap.write(slot, written)), out[1]

            return hook

        with ExitStack() as stack:
            for i in self.layers:
                layer = self.core.layers[i]
                module = layer.self_attn
                stack.callback(module.o_proj.register_forward_pre_hook(heads_at(i)).remove)
                stack.callback(module.o_proj.gate_proj.register_forward_hook(gate_at(i)).remove)
                stack.callback(module.register_forward_hook(inspect(i), with_kwargs=True).remove)
                if capture:
                    stack.callback(
                        layer.v_message_gate.message_gate_proj.register_forward_hook(gain_at(i)).remove
                    )
                    stack.callback(layer.v_message_gate.register_forward_hook(message_at(i)).remove)
            h, z, continued = read_forward(self.model, tokens, cache=cache, use_cache=True)
        if source is not None and replaced != set(source):
            raise RuntimeError(f"Missing read edits at {set(source) - replaced}")
        if not capture:
            return h, z, continued, None
        order = [(p, i) for p in range(3, self.core.config.loop_num_passes + 1) for i in self.layers]
        return (
            h,
            z,
            continued,
            {
                "used": torch.stack([features[k] for k in order], 1)
                if grad_capture
                else torch.stack([features[k] for k in order], 1).detach().cpu(),
                "routed": torch.stack([routed[i, p] for p, i in order], 1).detach().cpu(),
                "bf16_error": float(torch.stack(check).max()) if check else None,
                "edit_norms": torch.stack(edit_norms, 1).detach().cpu() if edit_norms else None,
            },
        )
