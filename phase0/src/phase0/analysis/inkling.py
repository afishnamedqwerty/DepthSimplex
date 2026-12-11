"""Frozen-prefix, full-context Inkling audit. Positions refer to tokenizer IDs, passes are 1-based."""
from contextlib import ExitStack, contextmanager

import numpy as np
import torch

from phase0.processes.filter import futures, run_filter
from phase0.processes.mess3 import Process, load_process

MODEL = "thinkingmachines/TML-d24-varloop-research"
DEPTHS = tuple(range(3, 11))


def load_checkpoint(revision, packed_snapshot=None, cpu_expert_layers=()):
    if packed_snapshot is not None:
        from .inkling_packed import load_packed
        return load_packed(packed_snapshot, cpu_expert_layers=cpu_expert_layers)
    from transformers import Inkling2LoopForConditionalGeneration
    return Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, revision=revision, dtype=torch.bfloat16, device_map="auto").eval().requires_grad_(False)


def cases(groups, seed, hops=4):
    """Keep the graph triplet together. Intermediate pointers label the task algorithm only."""
    rng = np.random.default_rng(seed)
    component = load_process("p2").components[0]
    proc = Process("p2_first_component", [component], [1], 33)
    for group in range(groups):
        raw, _ = proc.sample(1, 32, rng)
        belief = run_filter(proc, raw)["b"][0, -1]
        symbols = [" A", " B", " C"]
        yield dict(group=group, task="mess3", variant="history",
                   prompt="Symbols:" + "".join(symbols[t] for t in raw[0]),
                   candidates=symbols, belief=belief.tolist(), raw=raw[0].tolist(),
                   target=futures(proc, belief, 1).tolist())
        nodes = rng.permutation(list("ABCDEFGHIJKLMNOP")).tolist()
        path = nodes[:hops + 1]
        alt, flip = nodes[-2:]
        order = list(rng.permutation(nodes))
        edges = dict(zip(nodes, rng.permutation(nodes).tolist(), strict=True))
        edges.update(zip(path[:-1], path[1:]))
        edges[alt] = path[2]
        for variant in ("base", "same", "flip"):
            table = edges.copy()
            if variant == "same":
                table[path[0]] = alt
            if variant == "flip":
                table[path[-2]] = flip
            pointer = path[0]
            route = [pointer]
            for _ in range(hops):
                pointer = table[pointer]
                route.append(pointer)
            graph = ", ".join(f"{n}->{table[n]}" for n in order)
            prompt = f"Links: {graph}. Follow {hops} links starting at {path[0]}. Final letter:"
            yield dict(group=group, task="lookup", variant=variant, route=route, prompt=prompt,
                       target=pointer, candidates=[" " + n for n in sorted(nodes)])


@contextmanager
def budget(model, depth):
    cfg = model.model.language_model.config
    old = cfg.loop_num_passes
    cfg.loop_num_passes = depth
    try:
        yield
    finally:
        cfg.loop_num_passes = old


def head(model, states):
    norm = model.model.language_model.norm
    device = model.lm_head.weight.device
    h = norm(states.to(device=device, dtype=model.lm_head.weight.dtype))
    return model.logit_softcap(model.lm_head(h.to(model.lm_head.weight.dtype)).float())


@torch.no_grad()
def trace(model, tokens, depth, patch=None, coda_depths=()):
    """Patch = (writer pass, block 2 or 3, donor vector). Replace last position at writer output."""
    core = model.model.language_model
    cfg = core.config
    end = cfg.loop_layer_index_end
    middle = end - cfg.n_layers_per_attn_res_block
    states = {2: [], 3: []}
    routing = []
    final = []
    gate_stats = []
    full_blocks = {}
    coda_inputs = []

    def writer(block):
        def hook(module, args, out):
            t = len(states[block]) + 1
            if patch is not None and (t, block) == patch[:2]:
                out = out.clone()
                out[0, -1] = patch[2].to(out)
            states[block].append(out[0, -1].detach().cpu().clone())
            if t in coda_depths:
                full_blocks[t, block] = out
            return out
        return hook

    def reader(module, args):
        old, last, i = args
        values = torch.cat([old[:, -1], last[:, -1, None]], dim=1)
        scores = module.norm(values.float()) @ module.query[i].float().T
        routing.append((scores[0].T * values.size(-1)**-0.5).softmax(-1).cpu())

    def last_state(module, args):
        final.append(args[0][0, -1].cpu().clone())

    def coda_input(module, args, kwargs):
        coda_inputs.append((args[1] if not coda_inputs else None, kwargs))

    def gate_summary(keep):
        def hook(module, args, output):
            gain = output[0, -1].float().tanh()
            if keep:
                gain = 1 - gain
            gate_stats.append(torch.stack((gain.mean(), gain.square().mean().sqrt())).detach())
        return hook

    with budget(model, depth), ExitStack() as hooks:
        for block, layer in [(2, middle - 1), (3, end - 1)]:
            hooks.callback(core.layers[layer].register_forward_hook(writer(block)).remove)
        hooks.callback(core.message_input.register_forward_pre_hook(reader).remove)
        hooks.callback(model.lm_head.register_forward_pre_hook(last_state).remove)
        if coda_depths:
            for layer in core.layers[end:]:
                hooks.callback(layer.register_forward_pre_hook(coda_input, with_kwargs=True).remove)
        for layer in core.layers[cfg.loop_layer_index_start:end]:
            for site in ("q", "k", "v", "mlp"):
                gate = getattr(layer, site + "_message_gate", None)
                if gate is not None:
                    hooks.callback(gate.forget_gate_proj.register_forward_hook(gate_summary(True)).remove)
                    hooks.callback(gate.message_gate_proj.register_forward_hook(gate_summary(False)).remove)
        output = model(input_ids=tokens, use_cache=False, logits_to_keep=1)
    if any(len(s) != depth for s in states.values()) or len(final) != 1:
        raise RuntimeError("Unexpected core or output head invocation count")
    layers = end - cfg.loop_layer_index_start
    routes = torch.stack(routing).reshape(depth - 1, layers, 4, 2)
    result = dict(states=torch.stack([torch.stack(states[b]) for b in (2, 3)], 1),
                  routing=routes, final=final[0], logits=output.logits[0, -1].float().cpu())
    if gate_stats:
        result["gate_stats"] = torch.stack([s.cpu() for s in gate_stats]).reshape(depth-1, layers, 4, 2, 2)
    if coda_depths:
        predictions = {}
        bank = coda_inputs[0][0]
        for t in coda_depths:
            # Enter coda with embedding, prelude, completed core block 2, and partial block 3.
            blocks = torch.cat((bank[..., :-1, :], full_blocks[t, 2].unsqueeze(-2).to(bank)), dim=-2)
            hidden = full_blocks[t, 3]
            for layer, (_, kwargs) in zip(core.layers[end:], coda_inputs, strict=True):
                new = layer(hidden, blocks, **kwargs)
                if layer.is_block_boundary:
                    blocks = torch.cat((blocks.to(hidden.device), hidden.unsqueeze(-2)), dim=-2)
                hidden = new
            mixed = core.final_input(blocks, hidden)[0]
            final_norm = core.norm(mixed)[:, -1:].to(model.lm_head.weight)
            predictions[t] = model.logit_softcap(model.lm_head(final_norm).float())[0, -1].cpu()
        if depth in predictions:
            torch.testing.assert_close(predictions[depth], result["logits"], rtol=0, atol=0)
        result["coda_logits"] = predictions
    return result


def agreement(logits, reference):
    k = min(50, len(reference))
    top = reference.topk(k).indices
    p = logits.float().softmax(-1)
    return dict(hit50=bool((logits.topk(k).indices == top[0]).any()),
                mass50=float(p[top].sum()), top1=int(logits.argmax()),
                teacher_kl=float(torch.nn.functional.kl_div(
                    logits.float().log_softmax(-1), reference.float().softmax(-1), reduction="sum")))


def candidate_scores(logits, ids):
    values = logits[ids]
    return dict(candidate_p=values.softmax(-1).tolist(),
                candidate_mass=float(logits.softmax(-1)[ids].sum()))


def route_readouts(traces):
    """First-link linear control. The base/same pair has the same endpoint and different first links."""
    from sklearn.linear_model import Ridge

    rows = [r for r in traces if r["case"]["variant"] in ("base", "same")]
    labels = [ord(r["case"]["route"][1]) - ord("A") for r in rows]
    targets = np.eye(16)[labels]
    train = np.array([r["case"]["group"] % 4 != 0 for r in rows])
    pairs = {}
    for i, r in enumerate(rows):
        pairs.setdefault(r["case"]["group"], {})[r["case"]["variant"]] = i
    for depth in DEPTHS:
        X = np.stack([r["states"][depth-1].float().flatten().numpy() for r in rows])
        probe = Ridge(alpha=1.).fit(X[train], targets[train])
        scores = probe.predict(X)
        for group, idx in pairs.items():
            if group % 4:
                continue
            i, j = idx["base"], idx["same"]
            a, b = labels[i], labels[j]
            record = dict(group=group, depth=depth, base_label=a, same_label=b,
                       base_top1=int(scores[i].argmax()), same_top1=int(scores[j].argmax()),
                       paired_margin=float((scores[i,a]-scores[i,b])-(scores[j,a]-scores[j,b])))
            if "swapped_states" in rows[j]:
                # Apply the same frozen probe to the base trajectory after a same-answer donor write.
                edited = rows[j]["swapped_states"][depth-1].float().reshape(1, -1).numpy()
                z = probe.predict(edited)[0]
                record.update(writer_pass=rows[j]["writer_pass"], edited_top1=int(z.argmax()),
                              donor_margin_delta=float((z[b]-z[a]) - (scores[i,b]-scores[i,a])))
            yield record
