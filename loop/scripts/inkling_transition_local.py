"""Build a task-effect transition state from clean-checkpoint derivatives of the gated read edit."""

import argparse
import json
from pathlib import Path

import torch

from inkling_context_forks import positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_transition import simplex
from inkling_transition_state import BRANCHES, gather_banks, packed_sources
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit
from phase0.analysis.inkling import budget

SCOPES = ((0.25, 0.25), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0))


class LocalEdit:
    def __init__(self, amplitude):
        self.amplitude = amplitude

    def values(self, slot, weights, gate, projection, output_weight, baseline, donor):
        # At amplitude zero the product rule eliminates the derivative of the
        # direction itself. The clean operating point fixes the current query.
        with torch.no_grad():
            complement = matched_value_edit(
                weights,
                gate,
                projection,
                output_weight.float(),
                baseline,
                donor,
                torch.full((len(baseline),), 2, device=baseline.device),
            )
        return (
            baseline.float() + self.amplitude[:, None, None, None] * (complement.float() - baseline.float())
        ).to(baseline)

    def write(self, slot, value):
        return value


def run(reader, row, start, sources, heads, param):
    cfg = reader.core.config
    dev = reader.model.device
    n = len(BRANCHES)
    x = torch.tensor([[row["ids"][j] for j in b] for b in BRANCHES], device=dev)
    cache = fork_cache(start, torch.zeros(n, dtype=torch.long), dev)
    alpha = torch.zeros((cfg.loop_num_passes - 2) * len(reader.layers), device=dev)
    outputs = []
    for s in range(2):
        h, z, cache, _ = reader.forward(
            x[:, s : s + 1],
            cache,
            positions(row),
            source=sources,
            alpha=alpha,
            capture=False,
            tap=LocalEdit(param[:, s]),
        )
        head, bias = heads[1][s]
        check, intercept = heads[0][s]
        hidden = h[:, -2:].flatten(1).float()
        outputs.append(
            dict(
                native=z[:, row["ids"]].softmax(-1),
                mass=z.softmax(-1)[:, row["ids"]].sum(-1),
                post=simplex(hidden @ head + bias),
                independent=simplex(hidden @ check + intercept),
            )
        )
    return outputs


def y(result):
    return torch.stack([torch.cat((r["native"], r["post"]), 1) for r in result], 1)


def estimate(model, reader, rows, heads, case, banks):
    a, b = case
    row = rows[a]
    dev = model.device
    with torch.no_grad():
        _, _, cache = read_forward(model, row["tokens"][None], use_cache=True)
    payload = packed_sources(banks[b], len(BRANCHES), dev)
    theta = torch.zeros(len(BRANCHES), 2, device=dev, requires_grad=True)
    state = y(run(reader, row, cache, payload, heads, theta))
    gradients = []
    # Each lane is a distinct branch. The gradient of the batch sum retains
    # the two independent per-lane derivatives in the corresponding input rows.
    outputs = state.flatten(1).unbind(1)
    for j, component in enumerate(outputs):
        gradients.append(torch.autograd.grad(component.sum(), theta, retain_graph=j < len(outputs) - 1)[0])
    jac = torch.stack(gradients, 1).reshape(len(BRANCHES), 2, 6, 2)
    with torch.no_grad():
        baseline = run(reader, row, cache, payload, heads, torch.zeros_like(theta))
        torch.testing.assert_close(state.detach(), y(baseline), atol=1e-6, rtol=0)
        torch.testing.assert_close(jac[:, 0, :, 1], torch.zeros_like(jac[:, 0, :, 1]), atol=1e-8, rtol=0)
        results = []
        for knob in SCOPES:
            scale = torch.tensor(knob, device=dev)
            observed = run(reader, row, cache, payload, heads, scale.expand_as(theta))
            delta = y(observed) - y(baseline)
            predicted = jac @ scale
            check = torch.stack(
                [z["independent"] - t["independent"] for z, t in zip(observed, baseline, strict=True)], 1
            )
            if knob[0] == 0:
                torch.testing.assert_close(delta[:, 0], torch.zeros_like(delta[:, 0]), atol=1e-6, rtol=0)
            mass = torch.stack(
                [torch.minimum(z["mass"], t["mass"]) for z, t in zip(observed, baseline, strict=True)], 1
            )
            results.append(
                dict(
                    scale=knob,
                    actual=delta.cpu().tolist(),
                    predicted=predicted.cpu().tolist(),
                    check=check.cpu().tolist(),
                    mass=mass.cpu().tolist(),
                )
            )
    return dict(receiver=a, donor=b, jacobian=jac.detach().cpu().tolist(), trials=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    a = p.parse_args()
    model, rows, _, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    reader = EvidenceReader(model)
    for depth in a.depths:
        out = a.root / f"depth{depth}"
        info = json.loads((out / "settings.json").read_text())
        calibrated = torch.load(
            Path("results/inkling_reconstruct") / f"depth{depth}" / "posterior_heads.pt", weights_only=True
        )
        heads = [[tuple(a.to(model.device) for a in pair) for pair in x] for x in calibrated]
        pairs = [(a, b) for g, a, b in info["pairs"] if g == "anchors"]
        with budget(model, depth):
            bank = gather_banks(model, rows, sorted({b for _, b in pairs}), info["edit_cache_slots"])
            with (out / "local_response.jsonl").open("w", buffering=1) as report:
                for case in pairs:
                    row = estimate(model, reader, rows, heads, case, bank)
                    report.write(json.dumps(row, allow_nan=False) + "\n")
                    print("Frozen local response", depth, *case, flush=True)


if __name__ == "__main__":
    main()
