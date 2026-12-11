"""Read the checkpoint's depth-wise and cross-pass attention query directions."""

import torch


def reader_inventory(core):
    """Enumerate the actual checkpoint's depth and loop query rows with stable names."""
    names, rows = [], []
    for name, module in core.named_modules():
        if name != "message_input" and not name.endswith(("attention_input", "mlp_input", "final_input")):
            continue
        table = module.query.detach().float()
        for i, row in enumerate(table.reshape(-1, table.shape[-1])):
            names.append(f"{name}:{i}")
            rows.append(row)
    return names, torch.stack(rows)


def routing_inputs(module, args):
    bank, last, site = args
    values = module.norm(torch.cat((bank, last.unsqueeze(-2)), dim=-2).float())
    scores = (module.query[site].float() @ values.transpose(-1, -2)) * values.shape[-1]**-0.5
    return values, scores


def writer_score_delta(module, writer, queries):
    """Potential logit shift at each reader if it receives this block writer."""
    normalized = module.norm(writer.float())
    difference = normalized - normalized[:1]
    return (difference @ queries.to(difference).T) * difference.shape[-1]**-0.5


def capture_controls(core, stack, observed, lanes, *, vectors=False):
    """Record clean-relative routing telemetry without changing the forward."""
    calls = {}

    def record(name, values):
        call = calls[name] = calls.get(name, 0) + 1
        observed[f"{name}:{call}"] = {key: value[:lanes].detach().cpu() for key, value in values.items()}

    def depth_hook(name):
        def hook(module, args, out):
            bank, last = args
            values = module.norm(torch.cat((bank, last.unsqueeze(-2)), -2).float())[:, -1]
            query = module.query.float().reshape(-1, values.shape[-1])
            scores = (query @ values.transpose(-1, -2)) * values.shape[-1]**-0.5
            record(name, {"weights": scores.softmax(-1)})
        return hook

    def gate_hook(name):
        def hook(module, args, out):
            gates = out[:, -1].float().tanh()
            if name.endswith("forget_gate_proj"):
                gates = 1 - gates
            change = gates - gates[:1]
            values = {"mean": gates.mean(-1), "delta_rms": change.square().mean(-1).sqrt()}
            if vectors:
                values["vector"] = gates
            record(name, values)
        return hook

    def router_hook(name):
        def hook(module, args, out):
            logits, weights, indexes = out
            scores = module.score_fn(logits) + module.e_score_correction_bias
            top = scores.topk(min(module.top_k + 1, scores.shape[-1]), dim=-1).values
            margin = top[:, -2] - top[:, -1] if top.shape[-1] > module.top_k else torch.zeros_like(top[:, 0])
            record(name, {
                "selected": indexes,
                "weights": weights,
                "margin": margin,
                "delta_logits_l2": (logits - logits[:1]).norm(dim=-1),
            })
        return hook

    for name, module in core.named_modules():
        if name.endswith(("attention_input", "mlp_input", "final_input")):
            hook = depth_hook(name)
        elif name.endswith(("forget_gate_proj", "message_gate_proj")):
            hook = gate_hook(name)
        elif name.endswith(".mlp.gate"):
            hook = router_hook(name)
        else:
            continue
        stack.callback(module.register_forward_hook(hook).remove)


def rms_tangent(vector, change, eps):
    """Apply the Jacobian of unweighted RMS normalization to each candidate direction."""
    inverse = (vector.square().mean(-1, keepdim=True) + eps).rsqrt()
    normalized = vector * inverse
    return inverse * (change - normalized * (normalized * change).mean(-1, keepdim=True))


def message_tangent(block3, direction, sources, scores, readers, eps):
    """Vary only the Block 3 source at a factual cross-pass message."""
    beta = scores.softmax(-1)
    change = rms_tangent(block3, direction, eps)
    log_odds_delta = change @ readers.T * change.shape[-1]**-0.5
    route = beta[:, 0] * beta[:, 1] * log_odds_delta
    return beta[:, 1, None] * change.unsqueeze(-2) + route.unsqueeze(-1) * (sources[1] - sources[0])


def gate_tangent(gate, factual_x, factual_m, dm):
    """Hold the current-pass residual input fixed and vary the incoming message."""
    d = factual_m.numel()
    normed = torch.cat((gate.norm(factual_x), gate.norm(factual_m)))
    hidden = normed @ gate.down_proj.weight.float().T
    dh = rms_tangent(factual_m, dm, gate.norm.eps) @ gate.down_proj.weight[:, d:].float().T
    forget = (hidden @ gate.forget_gate_proj.weight.float().T).tanh()
    gain = (hidden @ gate.message_gate_proj.weight.float().T).tanh()
    dkeep = -(1 - forget.square()) * (dh @ gate.forget_gate_proj.weight.float().T)
    dgain = (1 - gain.square()) * (dh @ gate.message_gate_proj.weight.float().T)
    mixed = (1 - forget) * factual_x + gain * factual_m
    tangent = dkeep * factual_x + dgain * factual_m + gain * dm
    strength = (dkeep.square().mean(-1) + dgain.square().mean(-1)).sqrt()
    return mixed, tangent, strength


def router_margin_leverage(layer, mixed, direction):
    """First-order inward motion of the factual kth versus (k+1)th score margin."""
    norm = layer.post_attention_layernorm
    inv = (mixed.square().mean() + norm.variance_epsilon).rsqrt()
    router = layer.mlp.gate
    logits = (mixed * inv * norm.weight.float()) @ router.weight.float().T
    with torch.enable_grad():
        point = logits.detach().requires_grad_(True)
        score = router.score_fn(point)
        slope = torch.autograd.grad(score.sum(), point)[0]
    scores = score.detach() + router.e_score_correction_bias
    top = scores.topk(router.top_k + 1)
    first, second = top.indices[-2:]
    boundary = slope[first] * router.weight[first] - slope[second] * router.weight[second]
    change = rms_tangent(mixed, direction, norm.variance_epsilon) * norm.weight.float()
    margin = top.values[-2] - top.values[-1]
    return (-(change @ boundary)).clamp_min(0) / margin.clamp_min(1e-4)
