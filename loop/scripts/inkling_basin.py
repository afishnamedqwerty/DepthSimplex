"""Finite-horizon slice through an observed block-3 write, with the other positions held fixed at injection."""
import argparse
import json
from pathlib import Path

import torch

from contextlib import ExitStack
from phase0.analysis.inkling import budget, load_checkpoint, trace


def derivative(model, row, writer, radius, seed):
    """VJP from a random projection of next-pass state to both previous-pass block messages.

    Only the final position varies. Earlier positions and the prefix follow the unedited trajectory.
    """
    tokens = row["token_ids"][None].to(model.device)
    core = model.model.language_model
    cfg = core.config
    width = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    shape = row["states"][writer-1].shape
    generator = torch.Generator().manual_seed(seed)
    def unit():
        x = torch.randn(shape, generator=generator)
        return (x/x.norm()).to(model.device)
    u, v = unit(), unit()

    def step(delta):
        reads = 0
        outputs = []
        def edit(module, args):
            nonlocal reads
            receiver = 2 + reads // width
            reads += 1
            if receiver == writer+1:
                earlier, last, i = args
                earlier, last = earlier.clone(), last.clone()
                earlier[0, -1, 0] = earlier[0, -1, 0] + delta[0].to(earlier)
                last[0, -1] = last[0, -1] + delta[1].to(last)
                return earlier, last, i
        def end_block(module, args, output):
            outputs.append(output[0, -1].to(delta))
        with budget(model, writer+1), ExitStack() as hooks:
            hooks.callback(core.message_input.register_forward_pre_hook(edit).remove)
            for end in (cfg.loop_layer_index_end-cfg.n_layers_per_attn_res_block, cfg.loop_layer_index_end):
                hooks.callback(core.layers[end-1].register_forward_hook(end_block).remove)
            model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        if reads != writer*width or len(outputs) != 2*(writer+1):
            raise RuntimeError("Unexpected unrolled core in state derivative")
        return torch.stack(outputs[-2:])

    delta = torch.zeros_like(v, requires_grad=True)
    base = step(delta)
    torch.testing.assert_close(base.detach().cpu(), row["states"][writer].float(), atol=0, rtol=0)
    grad, = torch.autograd.grad((base*u).sum(), delta)
    scale = row["states"][writer-1].float().norm().item() * radius
    if scale == 0:
        raise ValueError("Cannot perturb a zero-norm carried state on a relative scale")
    with torch.no_grad():
        secant = (step(v*scale) - step(-v*scale))/(2*scale)
    return dict(control="next_pass_projected_derivative", group=row["case"]["group"], writer_pass=writer,
                seed=seed, radius=radius, input_step_l2=scale, adjoint_norm=float(grad.norm()),
                predicted_slope=float((v*grad).sum()), measured_slope=float((u*secant).sum()),
                directional_secant_norm=float(secant.norm()))


@torch.no_grad()
def scan(model, row, writer, radius, resolution, seed):
    tokens = row["token_ids"][None].to(model.device)
    reference = trace(model, tokens, 10)
    torch.testing.assert_close(row["states"], reference["states"], rtol=0, atol=0)
    center = reference["states"][writer-1, 1]
    directions, _ = torch.linalg.qr(torch.randn(center.numel(), 2, generator=torch.Generator().manual_seed(seed)))
    directions *= center.float().norm()
    coords = torch.linspace(-radius, radius, resolution)
    ids = row["candidate_ids"]
    for a in coords:
        for b in coords:
            v = (center.float() + a*directions[:, 0] + b*directions[:, 1]).to(center.dtype)
            choices, margins, separation = [], [], []
            depths = range(writer, 11)
            patch = (writer, 3, v)
            shared = (trace(model, tokens, 10, patch, coda_depths=depths)
                      if hasattr(model.model.language_model, "final_input") else None)
            for depth in depths:
                edited = shared or trace(model, tokens, depth, patch)
                z = edited["coda_logits"][depth] if shared else edited["logits"]
                value, idx = z[ids].topk(2)
                choices.append(int(idx[0]))
                margins.append(float(value[0]-value[1]))
                delta = edited["states"][depth-1].float() - reference["states"][depth-1].float()
                separation.append(float(delta.norm()))
            changes = [writer+i for i in range(1, len(choices)) if choices[i] != choices[i-1]]
            yield dict(a=float(a), b=float(b), radius=radius, seed=seed, group=row["case"]["group"],
                       variant=row["case"]["variant"], writer_pass=writer, candidate_labels=row["case"]["candidates"],
                       realized_displacement=float((v.float()-center.float()).norm()), choices=choices,
                       margins=margins, read_position_separation=separation,
                       last_observed_switch=max(changes, default=None), observation_ends=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path)
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--writer", type=int, choices=range(3, 10), default=5)
    p.add_argument("--radius", type=float, default=.03)
    p.add_argument("--resolution", type=int, default=5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--derivatives", action="store_true", help="Also test a projected one-pass Jacobian at three scales")
    args = p.parse_args()
    if args.radius <= 0 or args.resolution < 3 or args.resolution % 2 == 0:
        p.error("Use a positive radius and an odd grid size >=3 to include the observed state")
    manifest = json.loads((args.capture / "manifest.json").read_text())
    group = torch.load(args.capture / f"group_{args.group}.pt")
    base = next(r for r in group if r["case"]["variant"] == "base")
    model = load_checkpoint(manifest["commit"], manifest.get("packed_snapshot"))
    with args.out.open("x") as f:
        if args.derivatives:
            for factor in (1., .5, .25):
                f.write(json.dumps(derivative(model, base, args.writer, args.radius*factor, args.seed)) + "\n")
        for r in scan(model, base, args.writer, args.radius, args.resolution, args.seed):
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
