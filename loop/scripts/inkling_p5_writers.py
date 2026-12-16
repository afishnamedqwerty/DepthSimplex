"""Follow up weak B3 production transfer by varying every block presented to the Coda."""

from contextlib import ExitStack
import json
from pathlib import Path
import torch
from inkling_p5_coda import (
    GROUPS,
    group_sites,
    modify,
    tv,
    execute,
    ReplayPacket,
    load_state,
    load_runner,
    budget,
    float32_arithmetic,
)

ROOT = Path("results/inkling_p5_coda")


@torch.no_grad()
def run(model):
    plan = json.loads((ROOT / "design.json").read_text())
    cut = plan["cut"]
    qs = [torch.tensor(t, device=model.device) for t in plan["tokens"]]
    order = [i ^ 1 for i in range(len(plan["rows"]))]
    ident = list(range(len(order)))
    layers = model.model.language_model.layers
    sites = [group_sites(model)[g] for g in GROUPS]

    def query(c):
        return torch.stack([execute(model, ReplayPacket(t, cut, c)).softmax(-1) for t in qs])

    prefix = qs[0][:, : cut + 1]
    parent, _, parity = load_state(model, prefix)
    assert parity < 0.001
    parent = parent.cache
    base = query(parent)
    donor = base[:, order]
    # isolate K/V using the same mutable state on both sides of the production contrast
    reference = query(modify(parent, sites, order, 16))
    data = {}
    for mask in range(16):
        calls = []

        def change(layer, args):
            x, bank = args[:2]
            if x.shape[1] != cut + 1:
                return
            calls.append(bank.shape[-2])
            bank = bank.clone()
            for j in (0, 1, 2):
                if mask & (1 << j):
                    bank[:, :cut, j] = bank[order, :cut, j]
            if mask & 8:
                if layer is layers[18]:
                    x = x.clone()
                    x[:, :cut] = x[order, :cut]
                else:
                    bank[:, :cut, 3] = bank[order, :cut, 3]
            return (x, bank, *args[2:])

        with ExitStack() as stack:
            for layer in layers[18:24]:
                stack.callback(layer.register_forward_pre_hook(change).remove)
            produced, _, _ = load_state(model, prefix)
        assert calls == [3, 4, 4, 4, 4, 4], calls
        altered = produced.cache
        p = query(modify(parent, sites, ident, 16, origin=altered))
        restored = query(modify(altered, sites, ident, 48, origin=parent))
        data[mask] = dict(
            effect=tv(p - base).tolist(),
            omitted=tv(p - donor).tolist(),
            vs_direct_b4=tv(p - reference).tolist(),
            restore_max=float(tv(restored - base).max()),
            top=p.argmax(-1).tolist(),
        )
        print(mask, tv(p - base).mean(1).tolist(), tv(p - reference).mean(1).tolist(), flush=True)
    ref = json.loads((ROOT / "capture.json").read_text())
    assert float(tv(base - query(parent)).max()) < 0.001
    assert base.argmax(-1).tolist() == ref["runs"]["mask_0"]["top"]
    assert all(z["restore_max"] < 0.001 for z in data.values())
    assert max(map(max, data[15]["vs_direct_b4"])) < 0.001
    Path("../docs/p5_writers.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    with budget(model, 3):
        run(model)
