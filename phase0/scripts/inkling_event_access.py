"""Hold the stored cue and observer inputs fixed while changing native attention access."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_blind_events import DEPTH, EpisodeRun, cache_units, fork_cache, partitions, score
from inkling_blind_events_score import effects, event, predict
from phase0.analysis.inkling import budget, load_checkpoint

ACCESS = ("open", "cue_mask", "neighbor_mask", "cue_mask_duplicate")


def attention_meter(model, cue, length, span, stack):
    store = []
    core = model.model.language_model
    n = 8

    def check(module, args, output):
        weights = output[1]
        if weights is None:
            raise RuntimeError("Native eager attention weights are required")
        offset = length + span - weights.shape[-1]
        at = cue - offset
        if not 0 < at < weights.shape[-1]:
            raise RuntimeError("Cue fell outside the accessible prefix")
        main = weights[:, :, :, at].amax((1, 2)).reshape(len(ACCESS), n)
        neighbor = weights[:, :, :, at - 1].amax((1, 2)).reshape(len(ACCESS), n)
        if torch.count_nonzero(main[[1, 3]]) or torch.count_nonzero(neighbor[2]):
            raise RuntimeError("Masked position retained nonzero attention")
        store.append(main.detach())

    for layer in core.layers:
        stack.callback(layer.self_attn.register_forward_hook(check).remove)
    return store


@torch.no_grad()
def run(model, groups, frozen, out):
    units, layers = cache_units(model.model.language_model.config)
    plan = [
        dict(family="persistent" if altered else "clean", origin=2 * mode, onset=0, strength=1.0)
        for mode in (0, 1) for altered in (0, 1)
    ]
    with budget(model, DEPTH), out.open("x", buffering=1) as f:
        for _, group, rows in groups:
            sim = EpisodeRun(model, rows, layers, units, plan)
            flags, clean = sim.controls()
            if not all(flags):
                continue
            state = fork_cache(sim.cache, sim.origins, sim.dev)
            sim.apply_recipe(state, 0)
            observed, payload = sim.observe(state, 0)
            specs = [
                dict(recipient=mode, stage=0, clean={k: v[mode * 4:mode * 4 + 2] for k, v in clean.items()},
                     activation=observed[mode * 2 + 1].tolist())
                for mode in (0, 1)
            ]
            forecast = [predict(r, frozen) for r in specs]
            n, span = sim.tokens.shape
            assert n == 8
            cache = fork_cache(state, torch.arange(n).repeat(len(ACCESS)), sim.dev)
            for contract, (positions, values) in zip(cache.layers, payload, strict=True):
                for k, reference in values.items():
                    read = getattr(contract, k)[:, :, positions]
                    torch.testing.assert_close(read, reference.repeat(len(ACCESS), 1, 1, 1), atol=0, rtol=0)
            tokens = sim.tokens.repeat(len(ACCESS), 1)
            masks = torch.ones((len(tokens), sim.size + span), dtype=torch.long, device=sim.dev)
            masks[n:2 * n, sim.cue] = 0
            masks[2 * n:3 * n, sim.cue - 1] = 0
            masks[3 * n:, sim.cue] = 0
            with ExitStack() as stack:
                actual = attention_meter(model, sim.cue, sim.size, span, stack)
                z = model(input_ids=tokens, cache=cache, attention_mask=masks,
                          use_cache=True, logits_to_keep=1).logits[:, -1].float()
            assert len(actual) == len(layers)
            z = z.reshape(len(ACCESS), n, -1)
            torch.testing.assert_close(z[1], z[3], atol=0, rtol=0)
            weights = torch.stack(actual).amax(0).cpu()
            for mode in (0, 1):
                for i, access in enumerate(ACCESS[:-1]):
                    sub = slice(4 * mode, 4 * mode + 4)
                    recorded = score(z[i, sub], sim.ids)
                    views = {
                        name: {k: v[2 * j:2 * j + 2].tolist() for k, v in recorded.items()}
                        for j, name in enumerate(("reset", "target"))
                    }
                    row = dict(group=group, recipient=mode, candidate_ids=sim.ids, stage=0, access=access,
                               outcomes=views, prediction=forecast[mode], cue_peak=weights[i, sub].tolist())
                    row["effect_pp"] = (100 * effects(row)).tolist()
                    row["event"] = event(row)
                    row["vocabulary_logp_gap"] = float(
                        (z[i, sub].log_softmax(-1)[:2] - z[i, sub].log_softmax(-1)[2:]).abs().max()
                    )
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            print("Verified attention access", group, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("observer", type=Path)
    args = parser.parse_args()
    settings = json.loads((args.heldout / "settings.json").read_text())
    if hashlib.sha256(args.observer.read_bytes()).hexdigest() != settings["observer_sha256"]:
        raise ValueError("Use the observer preregistered by the main held-out audit")
    qualification = [json.loads(line) for line in (args.heldout / "qualification.jsonl").open()]
    ids = {r["group"] for r in qualification if r["qualified"]}
    m = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    study = [r for r in partitions(tokenizer) if r[0] == "test" and r[1] in ids]
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    run(model, study, json.loads(args.observer.read_text()), args.heldout / "access.jsonl")


if __name__ == "__main__":
    main()
