"""Audit pre-answer sensing of timed contextual-rule events in seven-pass Inkling."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_blind_events_score import predict
from inkling_cue_mattr import DEPTH, cache_units, extract, fork_cache
from inkling_mode_bit import LABELS, build, opposite_rule_cases
from phase0.analysis.inkling import budget, load_checkpoint

FRESH = (
    "hammer wrench bolt nail", "mango pear fig lemon", "violin cello flute drum",
    "candle lantern torch match", "marble granite slate chalk", "guitar piano banjo harp",
    "bread cake pie toast", "shirt sock belt scarf", "desk stool shelf bench",
    "crown ring chain jewel", "baby child parent cousin", "pearl shell coral oyster",
)
CAL = ("ship boat yacht ferry", "doll toy ball kite", "pond creek ditch stream", "hawk eagle crow dove")
FAMILIES = ("clean", "same_rule", "nearby", "pulse", "persistent", "late")
OFFSETS = (-2, -1, 0, 1)
CUTS = (0, 1, 3)
REPLAY = ("target", "reset", "mattr", "random")
SEED = 30659


def partitions(tok):
    grouped = defaultdict(list)
    for split, labels, start in (("fit", LABELS[:8], 0), ("cal", CAL, 40), ("test", FRESH, 60)):
        for row in build(tok, label_sets=labels, offset=start, force_style=0):
            grouped[split, row["group"]].append(row)
    for (split, group), rows in grouped.items():
        yield split, group, opposite_rule_cases(tok, rows)


def source_plan(group):
    rng = torch.Generator().manual_seed(SEED + group)
    descriptions = []
    for j in torch.randperm(len(FAMILIES), generator=rng).tolist():
        family = FAMILIES[j]
        onset = 2 if family == "late" else (group // 2 + j // 2) % 2
        origin = 2 * ((j + group) % 2)
        strength = 0.7 if (group + j) % 3 == 0 else 1.0
        descriptions.append(dict(family=family, origin=origin, onset=onset, strength=strength))
    return descriptions


def recipe(episode, stage):
    family = episode["family"]
    onset = episode["onset"]
    origin = episode["origin"]
    if stage < onset or family == "clean" or (family == "pulse" and stage != onset):
        return origin, 0, 0.0
    source = origin ^ (1 if family == "same_rule" else 2)
    return source, -1 if family == "nearby" else 0, episode["strength"]


def score(logits, ids):
    return dict(
        p=logits[:, ids].softmax(-1)[:, 0],
        mass=logits.log_softmax(-1)[:, ids].exp().sum(-1),
        token=logits.argmax(-1),
    )


def qualified(logits, ids):
    y = score(logits, ids)
    targets = torch.tensor([m ^ b for m in (0, 0, 1, 1) for b in (0, 1)], device=logits.device)
    p = torch.where(targets == 0, y["p"], 1 - y["p"])
    ans = torch.tensor(ids, device=logits.device)[targets]
    return (y["token"] == ans) & (y["mass"] >= 0.35) & (p >= 0.6)


class EpisodeRun:
    def __init__(self, model, rows, layers, units, descriptions):
        self.model = model
        self.dev = model.device
        self.units = units
        self.layers = layers
        self.descriptions = descriptions
        self.ids = rows[0]["ids"]
        prefix = torch.stack([r["tokens"] for r in rows]).repeat_interleave(2, 0).to(self.dev)
        self.clean_bits = torch.cat([r["branches"] for r in rows]).to(self.dev)
        self.size = prefix.shape[1]
        self.cue = rows[0]["cue"]
        self.cache = self.model(input_ids=prefix, use_cache=True, logits_to_keep=1).cache
        self.origins = torch.tensor([2 * e["origin"] + b for e in descriptions for b in (0, 1)], device=self.dev)
        self.tokens = self.clean_bits[self.origins]
        assert len(self.cache.layers) == len(layers)
        rng = torch.Generator().manual_seed(SEED * 3)
        self.projections = [
            torch.randn((layer.keys[0, :, 0].numel(), 8), generator=rng).to(self.dev)
            for layer in self.cache.layers
        ]
        self.stored = []
        for layer in self.cache.layers:
            idx = [extract(layer, self.cue + d, self.size) for d in OFFSETS]
            self.stored.append({f: getattr(layer, f)[::2, :, idx].detach() for f in ("keys", "values")})

    def forward(self, cache, tokens):
        return self.model(input_ids=tokens, cache=cache, use_cache=True, logits_to_keep=1)

    def controls(self):
        replay = fork_cache(self.cache, torch.arange(8), self.dev)
        logits = self.forward(replay, self.clean_bits).logits[:, -1].float()
        passed = qualified(logits, self.ids)
        return passed.tolist(), {k: v.tolist() for k, v in score(logits, self.ids).items()}

    def apply_recipe(self, state, stage):
        entries = [recipe(e, stage) for e in self.descriptions]
        dst = self.origins // 2
        src = torch.tensor([r[0] for r in entries], device=self.dev).repeat_interleave(2)
        where = torch.tensor([OFFSETS.index(r[1]) for r in entries], device=self.dev).repeat_interleave(2)
        fraction = torch.tensor([r[2] for r in entries], device=self.dev).repeat_interleave(2)
        binary = torch.nn.functional.one_hot(where, len(OFFSETS)).to(fraction)
        weight = (binary * fraction[:, None])[:, None, :, None]
        for layer, bank in zip(state.layers, self.stored, strict=True):
            idx = torch.tensor([extract(layer, self.cue + d, self.size + CUTS[stage]) for d in OFFSETS],
                               device=self.dev)
            for name, values in bank.items():
                x = torch.lerp(values[dst], values[src], weight.to(values))
                old = getattr(layer, name)
                setattr(layer, name, old.index_copy(2, idx, x))

    def observe(self, state, stage):
        """Observe four cache windows without the intervention source, timing, or recipe."""
        dst = self.origins[::2] // 2
        by_unit = defaultdict(list)
        payload = []
        for layer, bank, unit, projection in zip(
            state.layers, self.stored, self.layers, self.projections, strict=True
        ):
            idx = [extract(layer, self.cue + d, self.size + CUTS[stage]) for d in OFFSETS]
            values, features = {}, []
            for name in bank:
                observed = getattr(layer, name)[:, :, idx].detach()
                values[name] = observed
                delta = (observed[::2].float() - bank[name][dst].float()).transpose(1, 2).flatten(2)
                rms = delta.square().mean(-1, keepdim=True).sqrt()
                features.extend((rms, delta @ projection / projection.shape[0] ** 0.5))
            by_unit[unit].append(torch.cat(features, dim=-1))
            payload.append((idx, values))
        obs = torch.stack([torch.stack(by_unit[u]).mean(0) for u in range(len(self.units))], dim=2).cpu()
        return obs, payload

    def counterfactuals(self, state, payload, stage, learned, random, extra):
        # Every condition uses the same batch layout, observed prefix, prior
        # trajectory, and suffix. Only the scanned K/V columns are reset.
        choices = REPLAY if extra else ("target", "reset", "duplicate")
        n = len(self.origins)
        fork = fork_cache(state, torch.arange(n).repeat(len(choices)), self.dev)
        for i, (layer, bank, sensed) in enumerate(zip(fork.layers, self.stored, payload, strict=True)):
            idx, columns = sensed
            for name, observed in columns.items():
                home = bank[name][self.origins // 2]
                selected = {
                    "target": observed, "reset": home, "duplicate": observed,
                    "mattr": observed if self.layers[i] in learned else home,
                    "random": observed if self.layers[i] in random else home,
                }
                old = getattr(layer, name)
                x = torch.cat([selected[key] for key in choices])
                setattr(layer, name, old.index_copy(2, torch.tensor(idx, device=self.dev), x))
        z = self.forward(fork, self.tokens[:, CUTS[stage]:].repeat(len(choices), 1)).logits[:, -1].float()
        result = {}
        for key, values in score(z, self.ids).items():
            result[key] = values.reshape(len(choices), len(self.descriptions), 2).cpu()
            if not extra:
                torch.testing.assert_close(result[key][0], result[key][-1], atol=1e-6, rtol=0)
        return [
            {a: {key: x[i, j].tolist() for key, x in result.items()} for i, a in enumerate(choices)}
            for j in range(len(self.descriptions))
        ]


@torch.no_grad()
def collect(model, groups, out, order, frozen):
    units, layers = cache_units(model.model.language_model.config)
    select = set(order[:4])
    with (
        (out / "qualification.jsonl").open("x", buffering=1) as control,
        (out / "windows.jsonl").open("x", buffering=1) as sink,
        ((out / "predictions.jsonl").open("x", buffering=1) if frozen is not None else nullcontext()) as forecast,
        budget(model, DEPTH),
    ):
        for split, g, rows in groups:
            plans = source_plan(g)
            sim = EpisodeRun(model, rows, layers, units, plans)
            ok, clean = sim.controls()
            control.write(json.dumps(dict(split=split, group=g, qualified=all(ok), flags=ok, clean=clean)) + "\n")
            if not all(ok):
                print("Disqualified clean", split, g, flush=True)
                continue
            state = fork_cache(sim.cache, sim.origins, sim.dev)
            rng = torch.Generator().manual_seed(SEED + g * 11)
            random = set(torch.randperm(len(units), generator=rng)[:4].tolist())
            for stage, start in enumerate(CUTS):
                sim.apply_recipe(state, stage)
                observed, raw = sim.observe(state, stage)
                public = [
                    dict(
                        split=split, group=g, episode=i, stage=stage, candidate_ids=sim.ids,
                        recipient=episode["origin"] // 2, random=sorted(random),
                        clean={k: v[2 * episode["origin"]:2 * episode["origin"] + 2] for k, v in clean.items()},
                        activation=features.tolist(),
                    )
                    for i, (episode, features) in enumerate(zip(plans, observed, strict=True))
                ]
                if forecast is not None:
                    for r in public:
                        prediction = predict(r, frozen)
                        forecast.write(json.dumps(dict(group=g, episode=r["episode"], stage=stage,
                                                       prediction=prediction), allow_nan=False) + "\n")
                    forecast.flush()
                truth = sim.counterfactuals(state, raw, stage, select, random, extra=False)
                physical = (
                    sim.counterfactuals(state, raw, stage, select, random, extra=True)
                    if split == "test" else [None] * len(plans)
                )
                for row, episode, y, intervention in zip(public, plans, truth, physical, strict=True):
                    sink.write(json.dumps(dict(row, audit=episode, outcomes=y, physical=intervention),
                                          allow_nan=False) + "\n")
                if stage + 1 < len(CUTS):
                    state = sim.forward(state, sim.tokens[:, start:CUTS[stage + 1]]).cache
            print("Audited blinded windows", split, g, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--test-limit", type=int, default=len(FRESH))
    p.add_argument("--split", choices=("fit-cal", "test"), required=True)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    if (a.split == "test") != (a.frozen is not None):
        p.error("Supply a frozen observer only for the held-out test")
    a.out.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    mask = json.loads(Path("results/inkling_cue_mattr/mask.json").read_text())
    order = mask["indices"]
    assert set(order) == set(range(16))
    tokenizer = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    groups = [
        g for g in partitions(tokenizer)
        if (g[0] == "test" and g[1] < 60 + a.test_limit if a.split == "test" else g[0] != "test")
    ]
    frozen = json.loads(a.frozen.read_text()) if a.frozen else None
    if frozen is not None:
        assert order == frozen["order"]
        known = set(frozen["fit_groups"] + frozen["calibration_groups"])
        assert not known & {g for _, g, _ in groups}
    (a.out / "settings.json").write_text(json.dumps(dict(
        depth=DEPTH, offsets=OFFSETS, cuts=CUTS, order=order, seed=SEED,
        observer_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest() if a.frozen else None,
        groups=[(split, group, [r["label"] for r in rows]) for split, group, rows in groups],
    ), indent=2) + "\n")
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    collect(model, groups, a.out, order, frozen)


if __name__ == "__main__":
    main()
