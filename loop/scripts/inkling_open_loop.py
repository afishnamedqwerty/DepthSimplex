"""Test counterfactual message prediction from clean Inkling taps."""

import argparse
import json
from pathlib import Path

import torch

from inkling_causal_ledger import load_circuit, trajectories
from inkling_native_ledger import STEPS, batch_capture
from inkling_writer_groups import NREADERS, nominees, plan_info
from inkling_native_ledger_score import row_files
from phase0.analysis.inkling import budget

SEED = 12937
ORDERS = ((1, 0), (0, 2), (1, 2), (2, 1))
CONTRASTS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 4))


def prior():
    root = Path("results/inkling_writer_groups")
    cfg = json.loads((root / "frozen.json").read_text())
    return root, cfg, torch.load(root / "heads.pt", weights_only=True)


def assignments(family, mode):
    blocks = {
        "both": ((1, 1), (1, 1)),
        "block2": ((1, 0), (1, 0)),
        "block3": ((0, 1), (0, 1)),
        "crossed": ((1, 0), (0, 1)),
    }
    a = torch.zeros(STEPS, 2, dtype=torch.long)
    a[:2] = torch.tensor(ORDERS[mode])[:, None] * torch.tensor(blocks[family])
    return a


def attach_clean(case, captured, words):
    ids = [words.index(w) for w in (case["history"], *case["donors"])]
    indexes = case["sources"] + case["sources"][-1:] * (STEPS - 2)
    reader = torch.stack(
        [captured["writes"][ids[0], t, NREADERS : 2 * NREADERS, j] for t, j in enumerate(indexes)]
    )
    return dict(info=case, bank=captured["writers"][ids, :, :2].contiguous(), reader=reader.contiguous())


def packet(circuit, case, heads, schedules, predictions=None, bases=None, prefix_cache=None):
    """The prediction lanes use frozen deltas and a live *clean* baseline only."""
    model = circuit.model
    width = len(schedules) + 2
    device = model.device
    transplanted = case["bank"].to(device)
    installed = {} if predictions is None else {k: v.to(device) for k, v in predictions.items()}
    directions = None if bases is None else bases.to(device)
    physical = {key: i for i, (key, edit) in enumerate(schedules, 1) if edit is not None}
    programs = {key: edit.tolist() for key, edit in schedules if edit is not None}
    clean_writer, actual, errors = {}, {}, {}
    layers = (circuit.layers[len(circuit.layers) // 2 - 1], circuit.layers[-1])

    def decorate(hooks, t):
        invoked = [False, False]
        pending_messages = {}
        for b, layer in enumerate(layers):

            def at(block):
                def write_hook(module, args, output):
                    if invoked[block]:
                        return None
                    invoked[block] = True
                    out = output.clone()
                    for key, i in physical.items():
                        donor = programs[key][t][block]
                        if donor:
                            out[i, -1] = transplanted[donor, t, block].to(out)
                    clean_writer[t, block] = out[:, -1].float().cpu()
                    actual[block] = out[:, -1]
                    return out

                return write_hook

            hooks.callback(circuit.core.layers[layer].register_forward_hook(at(b)).remove)
        if predictions is None:
            return

        calls = 0

        def infer(module, args):
            nonlocal calls
            calls += 1
            if calls > NREADERS:
                return None
            bank, finish, reader = args
            if bank.shape[-2] != 1:
                raise ValueError("Expected exactly two pass-1 source writers")
            bank, finish = bank.clone(), finish.clone()
            clean = (bank[0, -1, 0].float(), finish[0, -1].float())
            for i, (key, edit) in enumerate(schedules, 1):
                if edit is not None or key[0] == "exact":
                    continue
                mode = key[1]
                outgoing = [bank, finish]
                targets = [(i, -1, 0), (i, -1)]
                for b, (target, idx) in enumerate(zip(outgoing, targets, strict=True)):
                    donor = programs["target", mode][t][b]
                    if donor:
                        value = transplanted[donor, t, b]
                    elif key[0] == "rank_oracle":
                        true = actual[b][physical["target", mode]].float() - clean[b]
                        value = clean[b] + (true @ directions[b]) @ directions[b].T
                    else:
                        value = clean[b] + installed[key][t, b]
                    target[idx] = value.to(target)
            return bank, finish, reader

        def verify(module, args, output):
            if calls > NREADERS:
                return None
            patched = output.clone()
            for i, (key, _) in enumerate(schedules, 1):
                if key[0] == "exact":
                    patched[i, -1] = output[physical["target", key[1]], -1]
            # Channelwise error and causal message change are measured independently
            # at the actual receiver after the complete message function.
            nrm = []
            for i, (key, _) in enumerate(schedules, 1):
                reading = patched[i, -1].float()
                target = output[physical["target", key[1]], -1].float()
                clean = output[0, -1].float()
                nrm.append(torch.stack(((reading - target).norm(dim=-1), (target - clean).norm(dim=-1))))
            pending_messages[args[2]] = torch.stack(nrm).cpu()
            if len(pending_messages) == NREADERS:
                errors[t] = torch.stack([pending_messages[r] for r in range(NREADERS)], dim=1)
            return patched

        hooks.callback(circuit.core.message_input.register_forward_pre_hook(infer).remove)
        hooks.callback(circuit.core.message_input.register_forward_hook(verify).remove)

    out = circuit.traverse([case["info"]["history"]] * width, decorate=decorate, prefix_cache=prefix_cache)
    q = trajectories(out, heads)
    labels = [key for key, _ in schedules]
    states = torch.stack(
        [torch.stack([clean_writer[t, b] for b in range(2)], dim=1) for t in range(STEPS)], dim=1
    )
    return dict(
        states=states[:-1],
        outputs=q[:-1],
        mass=out["mass"][:-1],
        labels=labels,
        identity=float((q[0] - q[-1]).abs().sum(-1).max() * 50),
        messages=torch.stack([errors[t] for t in range(STEPS)], dim=1) if errors else None,
    )


def collect(root):
    root.mkdir(parents=True, exist_ok=True)
    previous, config, heads = prior()
    circuit, revision = load_circuit()
    if revision != config["checkpoint"]:
        raise ValueError("Checkpoint changed")
    plans = {}
    cases = []
    with budget(circuit.model, 3):
        for role, count in (("fit", 24), ("verify", 8)):
            words = config["pools"][role]
            clean = batch_capture(circuit, words)
            plans[role] = [plan_info(x) for x in nominees(clean, words, heads["writer"], count)]
            for n in plans[role]:
                cases.append((role, attach_clean(n, clean, words)))
        plans["test"] = [
            {k: n[k] for k in ("history", "donors", "sources")}
            for n in row_files(previous, "test_nominations").values()
        ]
        (root / "frozen.json").write_text(json.dumps(dict(checkpoint=revision, plans=plans), indent=2) + "\n")
        out = []
        for role, case in cases:
            specs = [((f, r), assignments(f, r)) for f in ("both", "block2", "block3") for r in range(4)]
            raw = packet(circuit, case, heads["post"], specs)
            out.append(dict(role=role, **case, **raw))
            print("Pass-1 transport training", role, case["info"]["history"], flush=True)
        torch.save(out, root / "train.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--phase", choices=("collect", "evaluate", "subcircuit", "matched_subcircuit"), default="collect"
    )
    a = p.parse_args()
    if a.phase == "collect":
        collect(a.root)
    elif a.phase in ("subcircuit", "matched_subcircuit"):
        from inkling_open_loop_local import evaluate_local

        evaluate_local(a.root, matched=a.phase == "matched_subcircuit")
    else:
        from inkling_open_loop_eval import evaluate

        evaluate(a.root)


if __name__ == "__main__":
    main()
