"""Compute the missing writer from the clean cache using only its pass-1 block."""

import json

import torch

from inkling_cue_mattr import fork_cache
from inkling_native_ledger import BASE, STEPS, batch_capture, write
from inkling_open_loop import assignments, attach_clean, load_circuit, packet, prior
from inkling_open_loop_eval import FAMILIES
from inkling_two_pass import read_forward
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget


@torch.no_grad()
def compute_block(circuit, case, family=None):
    core = circuit.core
    block = list(core.layers[i] for i in circuit.layers[len(circuit.layers) // 2 :])
    device = circuit.model.device
    word = case["info"]["history"]
    families = (family,) if family is not None else FAMILIES
    schedules = [assignments(f, mode) for f in families for mode in range(4)]
    n = 30 if family is not None else len(schedules) + 1
    tokens = torch.tensor([[circuit.ids["ABC".index(c)] for c in word]], device=device).expand(n, -1)
    prefix = torch.cat((circuit.header.expand(n, -1), tokens[:, :BASE]), dim=1)
    _, _, clean = read_forward(circuit.model, prefix, use_cache=True)
    isolated = fork_cache(clean, torch.arange(n, device=device), device)
    donors = case["bank"].to(device)
    by_cut = []
    control = []
    for t in range(STEPS):
        arguments = {}
        hooks = []
        for i, layer in enumerate(block):

            def make_hook(index):
                def capture(module, args, kwargs):
                    arguments.setdefault(index, (args, kwargs))

                return capture

            hooks.append(layer.register_forward_pre_hook(make_hook(i), with_kwargs=True))
        try:
            writers, _, clean = read_forward(
                circuit.model, tokens[:, BASE + t : BASE + t + 1], cache=clean, use_cache=True
            )
        finally:
            for handle in hooks:
                handle.remove()
        (inputs, bank), _ = arguments[0]
        h = inputs.clone()
        for lane, schedule in enumerate(schedules, 1):
            donor = schedule[t, 0].item()
            if donor:
                h[lane, -1] = donors[donor, t, 0].to(h)
        for index, layer in enumerate(block):
            _, captured = arguments[index]
            kwargs = {**captured, "cache": isolated}
            state = layer(h, bank, **kwargs)
            if layer.is_block_boundary:
                bank = torch.cat((bank.to(h.device), h.unsqueeze(-2)), dim=-2)
            h = state
        # Directly edited final writers are supplied by the original donor in
        # the receiver replay. Here only this unpatched writer needs a forecast.
        computed = h[:, -1].float().cpu()
        control.append(float((computed[0] - writers[0, 1].float().cpu()).norm()))
        by_cut.append(computed[1 : len(schedules) + 1] - computed[:1])
    delta = torch.stack(by_cut, dim=1)
    return torch.stack((torch.zeros_like(delta), delta), dim=2), control


def evaluate_local(root, matched=False):
    cfg = json.loads((root / "frozen.json").read_text())
    _, _, heads = prior()
    fitted = torch.load(root / "model.pt", weights_only=True)
    circuit, revision = load_circuit()
    if cfg["checkpoint"] != revision:
        raise ValueError("Checkpoint changed after original evaluation")
    plan = cfg["plans"]["test"][:12]
    words = list(dict.fromkeys(w for n in plan for w in (n["history"], *n["donors"])))
    with budget(circuit.model, 3):
        taps = batch_capture(circuit, words)
        cases = [attach_clean(plan_item, taps, words) for plan_item in plan]
        committed = []
        for case in cases:
            if matched:
                simulations = [compute_block(circuit, case, family=f) for f in FAMILIES]
                local = torch.cat([a for a, _ in simulations])
                clean_error = [max(x) for x in zip(*(e for _, e in simulations), strict=True)]
            else:
                local, clean_error = compute_block(circuit, case)
            committed.append(dict(history=case["info"]["history"], local=local, clean_error=clean_error))
            print("Isolated pass-1 block forecast", case["info"]["history"], flush=True)
        frame = "matched_subcircuit" if matched else "subcircuit"
        with (root / f"{frame}_committed.pt").open("xb") as f:
            torch.save(committed, f)
        cases = {x["info"]["history"]: x for x in cases}
        original = {
            (x["history"], x["family"]): x["predicted"]
            for x in torch.load(root / "committed.pt", weights_only=True)
        }
        with (root / f"{frame}_test.jsonl").open("x", buffering=1) as sink:
            for c in committed:
                word = c["history"]
                for j, family in enumerate(FAMILIES):
                    methods = (
                        "target",
                        "exact",
                        "known",
                        "enriched",
                        "constrained",
                        "subcircuit",
                        "rank_oracle",
                    )
                    specs = [
                        ((m, i), assignments(family, i) if m == "target" else None)
                        for m in methods
                        for i in range(4)
                    ]
                    predictions = dict(original[word, family])
                    for i in range(4):
                        predictions["subcircuit", i] = c["local"][4 * j + i]
                        masked = predictions["enriched", i].clone()
                        active_block2 = assignments(family, i)[:, 0].ne(0).cumsum(0).gt(0)
                        masked[:, 0] = 0
                        masked[~active_block2, 1] = 0
                        predictions["constrained", i] = masked
                    replay = packet(
                        circuit,
                        cases[word],
                        heads["post"],
                        specs,
                        predictions,
                        fitted["coordinates"]["directions"],
                    )
                    small = {k: v for k, v in replay.items() if k not in ("states", "messages")}
                    small["message_elements"] = replay["messages"].square().sum(-1)
                    exact_missing = replay["states"][1:5] - replay["states"][:1]
                    unknown = torch.stack([assignments(family, i).eq(0) for i in range(4)])[..., None]
                    writer_error = ((c["local"][4 * j : 4 * (j + 1)] - exact_missing) * unknown).norm(dim=-1)
                    write(
                        sink,
                        jsonable(
                            dict(
                                history=word,
                                family=family,
                                **small,
                                clean_writer_control_l2=c["clean_error"],
                                local_writer_l2=writer_error,
                            )
                        ),
                    )
                    print("Matched subcircuit replay", family, word, flush=True)
