"""Fit a nested mask over previous-pass messages received at one pass and position.

Each unit is one layer's Q, K, V or MLP message vector. Other sites follow the base trajectory.
Run after inkling_audit.py. This requires a backend with activation gradients through the coda.
"""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk


@contextmanager
def message_hook(model, read_pass, fn):
    core = model.model.language_model
    width = core.config.loop_layer_index_end - core.config.loop_layer_index_start
    calls = 0

    def hook(module, args, messages):
        nonlocal calls
        idx = calls % width
        t = 2 + calls // width
        calls += 1
        if idx != args[2]:
            raise RuntimeError("Message reads arrived out of order")
        if t == read_pass:
            return fn(idx, messages)
    handle = core.message_input.register_forward_hook(hook)
    try:
        yield
        if calls != (core.config.loop_num_passes - 1) * width:
            raise RuntimeError("Message hook missed a reader")
    finally:
        handle.remove()


def logits(model, r):
    ids = r["token_ids"].to(model.device)[None]
    return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def messages_at(model, row, read_pass):
    donor = []
    with torch.no_grad(), message_hook(model, read_pass, lambda i, y: donor.append(y[0, -1].detach())):
        out = logits(model, row)
    return donor, out


def mixed(model, base, source, mask, read_pass, measure=None):
    def hook(i, messages):
        alpha = mask[i].to(messages.device)[:, None]
        result = messages.clone()
        result[0, -1] = torch.lerp(source[i].to(messages), messages[0, -1], alpha.to(messages))
        return result
    with message_hook(model, read_pass, hook):
        return (measure or logits)(model, base)


def swap_route_content(model, base, alternate, read_pass, edge, condition, measure, donor):
    """Change block-source probabilities and/or normalized block values for one reader message."""
    layer, site = divmod(edge, 4)
    reader = model.model.language_model.message_input
    def parts(row):
        raw = row["states"][read_pass-2].to(model.device).float()
        beta = row["routing"][read_pass-2, layer, site].to(raw)
        return beta, reader.norm(raw)
    beta, values = parts(base)
    donor_beta, donor_values = parts(alternate)
    weights = donor_beta if condition in ("route", "both") else beta
    content = donor_values if condition in ("content", "both") else values
    delta = weights @ content - beta @ values
    def edit(i, messages):
        if i != layer:
            return None
        changed = messages.clone()
        changed[0, -1, site] += delta.to(changed)
        if condition == "both":
            torch.testing.assert_close(changed[0, -1, site], donor[layer][site].to(changed), atol=2e-4, rtol=2e-4)
        return changed
    with message_hook(model, read_pass, edit):
        return measure(model, base)


def first_link_readout(model, traces, read_pass):
    """Read the two live block ends at the receiver pass. Only training graphs fit the readout."""
    from sklearn.linear_model import Ridge
    import numpy as np

    rows = [r for group in traces for r in group if r["case"]["group"] % 4
            and r["case"]["variant"] in ("base", "same")]
    features = torch.stack([r["states"][read_pass-1].flatten().float() for r in rows])
    labels = [ord(r["case"]["route"][1]) - ord("A") for r in rows]
    fit = Ridge(alpha=1.).fit(features.numpy(), np.eye(16, dtype=np.float32)[labels])
    weight = torch.from_numpy(fit.coef_).to(model.device)
    bias = torch.from_numpy(fit.intercept_).to(model.device)

    def measure(model, base):
        from contextlib import ExitStack
        core = model.model.language_model
        end = core.config.loop_layer_index_end
        block_ends = [end - core.config.n_layers_per_attn_res_block - 1, end - 1]
        selected = []
        with ExitStack() as hooks:
            for layer in block_ends:
                def capture(module, args, output):
                    selected.append(output[0, -1].to(weight))
                hooks.callback(core.layers[layer].register_forward_hook(capture).remove)
            logits(model, base)
        if len(selected) != 2 * read_pass:
            raise RuntimeError("First-link readout requires a forward ending at the receiver pass")
        return F.linear(torch.cat(selected[-2:]), weight, bias)
    return measure


def run(model, traces, out, read_pass, steps, objective="endpoint"):
    core = model.model.language_model
    width = core.config.loop_layer_index_end - core.config.loop_layer_index_start
    scores = torch.nn.Parameter(torch.zeros(width, 4, device=model.device))
    opt = torch.optim.Adam([scores], lr=0.05)
    pairs = []
    alternatives = {}
    route = objective == "first_link"
    measure = first_link_readout(model, traces, read_pass) if route else logits
    with budget(model, read_pass if route else 10):
        for group in traces:
            rows = {r["case"]["variant"]: r for r in group}
            base = rows["base"]
            alternate = rows["same" if route else "flip"]
            alternatives[base["case"]["group"]] = alternate
            donor, _ = messages_at(model, alternate, read_pass)
            with torch.no_grad():
                teacher = measure(model, base)
                clean = mixed(model, base, donor, torch.ones_like(scores), read_pass, measure)
                torch.testing.assert_close(clean, teacher, atol=0, rtol=0)
            # Two named outcomes at the decision site, conditional on choosing one of them.
            if route:
                ids = [ord(r["case"]["route"][1]) - ord("A") for r in (base, alternate)]
            else:
                ids = [base["candidate_ids"][ord(r["case"]["target"]) - ord("A")] for r in (base, alternate)]
            pairs.append((base, donor, ids, teacher[ids].detach().softmax(-1)))
        train = [p for p in pairs if p[0]["case"]["group"] % 4]
        grad_norms = []
        for step in range(steps):
            base, donor, ids, target = train[step % len(train)]
            k = int(torch.randint(1, scores.numel(), ()).item())
            mask = sigmoid_topk(scores, k)
            pred = mixed(model, base, donor, mask, read_pass, measure)[ids]
            loss = F.kl_div(pred.log_softmax(-1), target, reduction="sum")
            opt.zero_grad()
            loss.backward()
            if scores.grad is None or not scores.grad.isfinite().all():
                raise RuntimeError("Backend did not produce finite reader-mask gradients")
            grad_norms.append(float(scores.grad.norm()))
            opt.step()
        ranking = scores.detach().flatten().argsort(descending=True)
        with torch.no_grad(), out.open("x") as f:
            f.write(json.dumps(dict(control="fit", objective=objective, pass_read=read_pass, steps=steps,
                                    train_pairs=len(train), grad_norms=grad_norms,
                                    score_range=float(scores.max()-scores.min()))) + "\n")
            for base, donor, ids, target in pairs:
                if base["case"]["group"] % 4:
                    continue
                random_order = torch.randperm(scores.numel(), device=scores.device)
                # VJP of the named decision margin with respect to message retention.
                # A one-sided finite patch tests its local prediction on the same trajectory.
                with torch.enable_grad():
                    alpha = torch.ones_like(scores, requires_grad=True)
                    z = mixed(model, base, donor, alpha, read_pass, measure)[ids]
                    margin = z[0] - z[1]
                    grad, = torch.autograd.grad(margin, alpha)
                edge = int(ranking[0])
                alternate = alternatives[base["case"]["group"]]
                for condition in ("identity", "route", "content", "both"):
                    z = swap_route_content(model, base, alternate, read_pass, edge, condition, measure, donor)[ids]
                    delta = float(z[0]-z[1]-margin)
                    if condition == "identity":
                        torch.testing.assert_close(z[0]-z[1], margin, rtol=0, atol=0)
                    f.write(json.dumps(dict(group=base["case"]["group"], pass_read=read_pass, objective=objective,
                                            control="reader_"+condition, edge=edge, margin_delta=delta)) + "\n")
                for scale in (0.05, 0.25, 1.0):
                    edited = alpha.detach().clone()
                    edited.flatten()[edge] -= scale
                    z = mixed(model, base, donor, edited, read_pass, measure)[ids]
                    f.write(json.dumps(dict(group=base["case"]["group"], pass_read=read_pass, objective=objective,
                                            control="directional_derivative", edge=edge, scale=scale,
                                            predicted_delta=float(-scale*grad.flatten()[edge]),
                                            measured_delta=float(z[0]-z[1]-margin))) + "\n")
                for k in sorted({0, 1, scores.numel()//4, scores.numel()//2, scores.numel()}):
                    for label, order in [("selected", ranking), ("random", random_order), ("reverse", ranking.flip(0))]:
                        mask = torch.zeros_like(scores).flatten()
                        mask[order[:k]] = 1
                        pred = mixed(model, base, donor, mask.view_as(scores), read_pass, measure)[ids]
                        f.write(json.dumps(dict(group=base["case"]["group"], pass_read=read_pass, k=k, objective=objective,
                                                kept_base=order[:k].tolist(), control=label,
                                                target_p=target.tolist(), patched_p=pred.softmax(-1).tolist(),
                                                margin=float(pred[0]-pred[1]))) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--read-pass", type=int, choices=range(2, 11), default=6)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--objective", choices=("endpoint", "first_link"), default="endpoint")
    args = p.parse_args()
    manifest = json.loads((args.capture / "manifest.json").read_text())
    if manifest["status"] != "complete" or args.steps < 1:
        p.error("Require a complete capture and positive training steps")
    model = load_checkpoint(manifest["commit"], manifest.get("packed_snapshot"))
    groups = [torch.load(args.capture / f"group_{i}.pt") for i in range(manifest["groups"])]
    torch.manual_seed(manifest["seed"])
    run(model, groups, args.out, args.read_pass, args.steps, args.objective)


if __name__ == "__main__":
    main()
