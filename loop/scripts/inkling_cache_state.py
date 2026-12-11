"""Audit which carried state is sufficient inside the verified pass-1 block."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from inkling_cue_mattr import fork_cache
from inkling_native_ledger import BASE, STEPS, batch_capture, write
from inkling_open_loop import assignments, attach_clean, load_circuit, packet, prior
from inkling_two_pass import read_forward
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget

METHODS = ("target", "full", "none", "kv", "conv", "recent", "int4", "recent_teacher")
WIDTH = 4 * len(METHODS) + 2
CHANNELS = ("conv_states", "recurrent_states")
CPU_EXPERT_LAYERS = (*range(6), *range(18, 21))


def layer_fields(layer):
    result = [("keys", layer.keys), ("values", layer.values)]
    for family in CHANNELS:
        result.extend(((family, k), v) for k, v in getattr(layer, family).items() if v is not None)
    return result


def full_frame(cache, indexes):
    return [{k: v[:5].detach().cpu().clone() for k, v in layer_fields(cache.layers[i])} for i in indexes]


def restrict(cache, indexes, mode, teacher=None):
    total = retained = 0
    for block, index in enumerate(indexes):
        for key, value in layer_fields(cache.layers[index]):
            size = value[1:5].numel()
            total += size * value.element_size()
            if teacher is not None:
                value[:5] = teacher[block][key].to(value)
            if isinstance(key, str):
                if mode in ("none", "conv"):
                    value[1:5] = value[:1]
                elif mode in ("recent", "recent_teacher"):
                    value[1:5, ..., :-1, :] = value[:1, ..., :-1, :]
                    retained += value[1:5, ..., -1:, :].numel() * value.element_size()
                elif mode == "int4":
                    clean = value[:1].float()
                    delta = value[1:5].float() - clean
                    step = delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7
                    value[1:5] = (clean + (delta / step).round().clamp(-7, 7) * step).to(value)
                    retained += (size + 1) // 2 + 4 * step.numel()
                else:
                    retained += size * value.element_size()
            elif mode in ("none", "kv"):
                value[1:5] = value[:1]
            else:
                retained += size * value.element_size()
    return retained, total


@torch.no_grad()
def clean_inputs(circuit, word, width=WIDTH, initial=None):
    device = circuit.model.device
    indexes = circuit.layers[len(circuit.layers) // 2 :]
    layers = [circuit.core.layers[i] for i in indexes]
    tokens = torch.tensor([[circuit.ids["ABC".index(c)] for c in word]], device=device).expand(width, -1)
    lanes = torch.arange(width, device=device)
    if initial is None:
        prefix = torch.cat((circuit.header.expand(width, -1), tokens[:, :BASE]), dim=1)
        _, _, initial = read_forward(circuit.model, prefix, use_cache=True)
    cache = fork_cache(initial, lanes, device)
    timeline = []
    for t in range(STEPS):
        seen = {}

        def collect(i):
            def hook(module, args, kwargs):
                seen.setdefault(i, (args, {k: v for k, v in kwargs.items() if k != "cache"}))

            return hook

        with ExitStack() as hooks:
            for i, layer in enumerate(layers):
                hooks.callback(layer.register_forward_pre_hook(collect(i), with_kwargs=True).remove)
            writers, _, cache = read_forward(
                circuit.model, tokens[:, BASE + t : BASE + t + 1], cache=cache, use_cache=True
            )
        start, bank = seen[0][0]
        timeline.append((start, bank, [seen[i][1] for i in range(len(layers))], writers[0, 1].float().cpu()))
    return indexes, layers, initial, timeline


@torch.no_grad()
def simulate(tape, donors, family, mode, source_frames=None):
    indexes, layers, initial, timeline = tape
    device = timeline[0][0].device
    cache = fork_cache(initial, torch.arange(WIDTH, device=device), device)
    donors = donors.to(device)
    schedules = [assignments(family, r).tolist() for r in range(4)]
    result, frames, budgets, controls = [], [], [], []
    for t, (start, bank, kwargs, clean) in enumerate(timeline):
        h = start.clone()
        for j, schedule in enumerate(schedules, 1):
            if donor := schedule[t][0]:
                h[j, -1] = donors[donor, t, 0].to(h)
        for layer, kw in zip(layers, kwargs, strict=True):
            out = layer(h, bank, **kw, cache=cache)
            if layer.is_block_boundary:
                bank = torch.cat((bank.to(h.device), h.unsqueeze(-2)), dim=-2)
            h = out
        computed = h[:5, -1].float().cpu()
        controls.append(float((computed[0] - clean).norm()))
        result.append(computed[1:] - computed[:1])
        if mode == "full":
            frames.append(full_frame(cache, indexes))
        if t < STEPS - 1:
            budgets.append(
                restrict(cache, indexes, mode, source_frames[t] if source_frames is not None else None)
            )
    h3 = torch.stack(result, dim=1)
    return torch.stack((torch.zeros_like(h3), h3), dim=2), frames, budgets, controls


def replay_profiles(circuit, case, heads, family, physics, initial):
    specs = [(("target", i), assignments(family, i)) for i in range(4)]
    specs.extend(((mode, i), None) for mode in METHODS[1:] for i in range(4))
    device = circuit.model.device
    branch_cache = fork_cache(initial, torch.arange(WIDTH, device=device), device)
    observed = packet(circuit, case, heads, specs, physics, prefix_cache=branch_cache)
    unknown = torch.stack([assignments(family, i).eq(0) for i in range(4)])[..., None]
    actual = observed["states"][1:5] - observed["states"][:1]
    predicted = torch.stack([physics["full", i] for i in range(4)])
    reference = dict(outputs=observed["outputs"][:5], mass=observed["mass"][:5])
    return dict(
        outputs=observed["outputs"],
        message_elements=observed["messages"].square().sum(-1),
        mass=observed["mass"][:5],
        references={mode: reference for mode in METHODS[1:]},
        labels=observed["labels"],
        identity=observed["identity"],
        full_writer_max_abs=float(((actual - predicted) * unknown).abs().max()),
    )


def journal(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["history"], row["family"]
            if key in rows:
                raise ValueError(f"Duplicate journal entry for {key}")
            rows[key] = row
    return rows


def evaluate(root):
    source = Path("results/inkling_open_loop")
    cfg = json.loads((source / "frozen.json").read_text())
    _, _, heads = prior()
    circuit, revision = load_circuit(cpu_expert_layers=CPU_EXPERT_LAYERS)
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed")
    plan = {"calibrate": cfg["plans"]["verify"], "test": cfg["plans"]["test"][:12]}
    root.mkdir(parents=True, exist_ok=True)
    frozen = dict(
        checkpoint=revision,
        plan=plan,
        arms=list(METHODS),
        width=WIDTH,
        floors=[0.5, 1.5, 3.0],
        cpu_expert_layers=list(CPU_EXPERT_LAYERS),
    )
    freeze_path = root / "frozen.json"
    if freeze_path.exists() and frozen != json.loads(freeze_path.read_text()):
        raise ValueError("The resumed state replay differs from the frozen plan")
    freeze_path.write_text(json.dumps(frozen, indent=2))
    with budget(circuit.model, 3):
        for role, cases in plan.items():
            result_path = root / f"{role}.jsonl"
            commits_path = root / f"{role}_commits.jsonl"
            results = journal(result_path)
            committed = journal(commits_path)
            families = ("both",) if role == "calibrate" else ("both", "crossed")
            names = list(dict.fromkeys(w for row in cases for w in (row["history"], *row["donors"])))
            cases = [n for n in cases if any((n["history"], f) not in results for f in families)]
            if not cases:
                continue
            taps = batch_capture(circuit, names)
            with (
                result_path.open("a", buffering=1) as sink,
                commits_path.open("a", buffering=1) as pre,
            ):
                for n in cases:
                    case = attach_clean(n, taps, names)
                    tape = clean_inputs(circuit, n["history"])
                    for family in families:
                        key = n["history"], family
                        if key in results:
                            continue
                        physics, budgets, controls = {}, {}, {}
                        full = None
                        for mode in METHODS[1:]:
                            delta, frames, measure, control = simulate(
                                tape,
                                case["bank"],
                                family,
                                mode,
                                source_frames=full if mode == "recent_teacher" else None,
                            )
                            if mode == "full":
                                full = frames
                            physics.update({(mode, i): v for i, v in enumerate(delta)})
                            budgets[mode], controls[mode] = measure, control
                        commit = dict(
                            history=n["history"],
                            family=family,
                            magnitudes={f"{m}:{i}": v.norm(dim=-1).tolist() for (m, i), v in physics.items()},
                        )
                        if key not in committed:
                            write(pre, commit)
                        elif committed[key] != commit:
                            raise ValueError(f"Prospective writer proposals changed for {key}")
                        small = replay_profiles(circuit, case, heads["post"], family, physics, tape[2])
                        write(
                            sink,
                            jsonable(
                                dict(
                                    history=n["history"],
                                    family=family,
                                    **small,
                                    budgets=budgets,
                                    clean_controls=controls,
                                )
                            ),
                        )
                        print("Cache state replay", role, family, n["history"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
