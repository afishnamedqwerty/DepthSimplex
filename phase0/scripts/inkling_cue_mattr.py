"""Fit nested cue-cache intervention masks against both native copy/flip branch effects."""

import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_mode_bit import FRESH_LABELS, LABELS, build, opposite_rule_cases, score, write
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk

DEPTH = 7
TEST_LABELS = (
    "stone cloud storm thunder",
    "train truck bus car",
    "circle square triangle star",
    "ocean reef coast bay",
    "salt pepper rice wheat",
    "clock mirror lamp chair",
)
PROJECTION_SEED = 58172
RECIPIENT = torch.tensor([0, 1, 4, 5])


def cohort(tok):
    raw = build(tok, label_sets=LABELS[:12], force_style=0)
    raw += build(tok, label_sets=FRESH_LABELS, offset=16, force_style=0)
    raw += build(tok, label_sets=TEST_LABELS, offset=20, force_style=0)
    grouped = defaultdict(list)
    for r in raw:
        grouped[r["group"]].append(r)
    for group, rows in grouped.items():
        split = "mask_train" if group < 8 else "oracle_train" if group < 20 else "test"
        for family, variants in (("alias", rows), ("context", opposite_rule_cases(tok, rows))):
            yield group, split, family, variants


def cache_units(cfg):
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    width = end - start
    block = cfg.n_layers_per_attn_res_block
    assert width == 2 * block
    names = ["prelude", *[f"pass{p}.block{b}" for p in range(1, DEPTH + 1) for b in (2, 3)], "coda"]
    by_layer = [0] * start + [1] * block + [2] * block + [len(names) - 1] * (cfg.num_hidden_layers - end)
    by_layer += [i for p in range(2, DEPTH + 1) for i in (2 * p - 1, 2 * p) for _ in range(block)]
    return names, by_layer


def fork_cache(cache, idx, dev):
    """Copy immutable prefix tensors and the mutable convolution bookkeeping for a batch."""
    result = copy(cache)
    result.layers = []
    for orig in cache.layers:
        layer = copy(orig)
        for name in ("keys", "values"):
            value = getattr(orig, name)
            setattr(layer, name, value.index_select(0, idx.to(value.device)).to(dev))
        for name in ("conv_states", "recurrent_states"):
            src = getattr(orig, name)
            setattr(
                layer,
                name,
                {
                    i: None if v is None else v.index_select(0, idx.to(v.device)).to(dev)
                    for i, v in src.items()
                },
            )
        for name in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            setattr(layer, name, dict(getattr(orig, name)))
        if hasattr(layer, "_sliding_window_tensor"):
            layer._sliding_window_tensor = layer._sliding_window_tensor.to(dev)
        layer.device = torch.device(dev)
        result.layers.append(layer)
    return result


def extract(c, column, size):
    pos = c.keys.shape[-2] - (size - column)
    if pos < 0:
        raise ValueError("Requested cue position outside cached attention window")
    return pos


class CueBatch:
    def __init__(self, model, rows, units, layers, identity):
        self.model, self.unit_names, self.unit = model, units, layers
        self.group, self.split, self.family = identity
        self.bits = torch.cat([r["branches"] for r in rows])
        self.ids = rows[0]["ids"]
        assert all(row["ids"] == self.ids for row in rows)
        self.cue = rows[0]["cue"]
        assert all(row["cue"] == self.cue for row in rows)
        tokens = torch.stack([r["tokens"] for r in rows]).repeat_interleave(2, 0).to(model.device)
        self.length = tokens.size(1)
        with torch.no_grad(), budget(model, DEPTH):
            native = model(input_ids=tokens, use_cache=True, logits_to_keep=1).cache
            assert len(native.layers) == len(layers)
            self.cache = fork_cache(native, torch.arange(8), "cpu")
        self.source = rows
        with torch.no_grad(), budget(model, DEPTH):
            trace = (
                model(input_ids=self.bits.to(model.device), cache=native, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
            self.clean = [
                score(z, row["ids"], row["mode"] ^ b)
                for i, row in enumerate(rows)
                for b, z in enumerate(trace[2 * i : 2 * i + 2])
            ]
        self.eligible = all(r["qualified"] for r in self.clean)

    def forward(self, masks, source="opposite", channel="both", cue_offset=0):
        """Apply a donor fraction at one K/V column and run the original cached continuation."""
        n = masks.shape[0]
        dest = RECIPIENT.repeat(n)
        source_rows = dest ^ (4 if source == "opposite" else 2)
        dev = self.model.device
        fork = fork_cache(self.cache, dest, dev)
        for i, (old, new) in enumerate(zip(self.cache.layers, fork.layers, strict=True)):
            pos = extract(old, self.cue + cue_offset, self.length)
            ix = torch.tensor([pos], device=dev)
            weight = masks[:, self.unit[i]].repeat_interleave(len(RECIPIENT)).view(-1, 1, 1, 1)
            for kind in ("keys", "values"):
                if channel != "both" and kind != channel:
                    continue
                original = getattr(new, kind)
                donor = getattr(old, kind)[source_rows, :, pos : pos + 1].to(dev)
                patch = torch.lerp(original[:, :, pos : pos + 1], donor, weight.to(original.dtype))
                setattr(new, kind, original.index_copy(2, ix, patch))
        with budget(self.model, DEPTH):
            logits = (
                self.model(input_ids=self.bits[dest].to(dev), cache=fork, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        return (
            logits[:, self.ids].reshape(n, 2, 2, 2),
            logits.softmax(-1)[:, self.ids].sum(-1).reshape(n, 2, 2),
            logits.argmax(-1).reshape(n, 2, 2),
        )

    @torch.no_grad()
    def targets(self):
        m = torch.stack([torch.zeros(len(self.unit_names)), torch.ones(len(self.unit_names))]).to(
            self.model.device
        )
        logits, mass, tokens = self.forward(m)
        old = torch.tensor([r["p"] for r in self.clean])[RECIPIENT].reshape(2, 2, 2)
        self.screen_drift = float((logits[0].softmax(-1).cpu() - old).abs().max())
        assert tokens[0].flatten().tolist() == [self.clean[j]["greedy"] for j in RECIPIENT]
        self.baseline = logits[0].softmax(-1)[..., 0].cpu()
        self.target = logits[1].softmax(-1)[..., 0].cpu()
        self.full_mass = mass[1].cpu()

    def features(self, source="opposite", cue_offset=0):
        """Extract cue deltas before any edited answer token is computed."""
        gen = torch.Generator().manual_seed(PROJECTION_SEED)
        rows = RECIPIENT[::2]
        donors = rows ^ (4 if source == "opposite" else 2)
        by_unit = defaultdict(list)
        for i, layer in enumerate(self.cache.layers):
            pos = extract(layer, self.cue + cue_offset, self.length)
            out = []
            for key in ("keys", "values"):
                x = getattr(layer, key)[:, :, pos].flatten(1).float()
                base = x[rows]
                moved = x[donors]
                difference = moved - base
                proj = torch.randn(x.shape[-1], 4, generator=gen) / x.shape[-1] ** 0.5
                out.extend(
                    (
                        difference.square().mean(-1, keepdim=True).sqrt(),
                        difference @ proj,
                        torch.nn.functional.cosine_similarity(base, moved)[:, None],
                    )
                )
            by_unit[self.unit[i]].append(torch.cat(out, dim=-1))
        return torch.stack(
            [torch.stack(by_unit[i], dim=1).mean(1) for i in range(len(self.unit_names))], dim=1
        )


def train_mask(model, cases, units, steps, path):
    dev = model.device
    ranks = torch.nn.Parameter(torch.zeros(len(units), device=dev))
    opt = torch.optim.Adam([ranks], lr=0.11)
    rng = torch.Generator().manual_seed(93845)
    with path.open("x", buffering=1) as sink:
        for j in range(steps):
            s = cases[j % len(cases)]
            k = (2, 4, 8, 12)[int(torch.randint(4, (1,), generator=rng))]
            weights = sigmoid_topk(ranks, k)
            z, mass, _ = s.forward(weights[None])
            # The target covers opposite signed shifts and each direction's actual magnitude.
            base = s.baseline.to(dev)
            delta = z[0].softmax(-1)[..., 0] - base
            target = s.target.to(dev) - base
            branch = (delta - target).square().mean()
            interaction = ((delta[:, 0] - delta[:, 1]) - (target[:, 0] - target[:, 1])).square().mean()
            loss = branch + 0.5 * interaction + 0.05 * (mass[0] - s.full_mass.to(dev)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert ranks.grad is not None and torch.isfinite(ranks.grad).all()
            write(
                sink,
                dict(
                    step=j,
                    group=s.group,
                    family=s.family,
                    k=k,
                    loss=float(loss.detach()),
                    gradient=float(ranks.grad.norm()),
                ),
            )
            opt.step()
            if (j + 1) % 4 == 0:
                print("Mask optimization", j + 1, steps, flush=True)
    return ranks.detach().cpu().argsort(descending=True)


def cut(size, order, k):
    v = torch.zeros(size)
    v[order[:k]] = 1
    return v


@torch.no_grad()
def evaluate(model, cases, order, units, outcome):
    u = len(units)
    rng = torch.Generator().manual_seed(44029)
    original = torch.arange(u)
    all_units, empty = torch.ones(u), torch.zeros(u)
    with outcome.open("x", buffering=1) as sink:
        for sample in cases:
            if sample.split == "mask_train":
                continue
            arms = [("clean", empty), ("full", all_units)]
            arms += [(f"learned{k}", cut(u, order, k)) for k in (2, 4, 8)]
            arms += [(f"complement{k}", 1 - cut(u, order, k)) for k in (2, 4, 8)]
            arms += [
                (f"random{k}_{j}", cut(u, torch.randperm(u, generator=rng), k))
                for k in (2, 4, 8)
                for j in range(3)
            ]
            arms += [(f"only.{name}", cut(u, torch.tensor([j]), 1)) for j, name in enumerate(units)]
            arms += [
                ("late_passes", cut(u, original.flip(0), 4)),
                ("prelude_only", cut(u, original, 1)),
                ("coda_only", cut(u, original.flip(0), 1)),
            ]
            batches = [(arms[i : i + 4], "opposite", "both", 0) for i in range(0, len(arms), 4)]
            batches += [
                ([(name, all_units)], src, ch, offset)
                for name, src, ch, offset in (
                    ("same_mode", "same", "both", 0),
                    ("keys_only", "opposite", "keys", 0),
                    ("values_only", "opposite", "values", 0),
                    ("preceding_token", "opposite", "both", -1),
                )
            ]
            for options, src, chan, off in batches:
                masks = torch.stack([empty, *[v for _, v in options], *[empty] * (4 - len(options))]).to(
                    model.device
                )
                p, c_mass, top = sample.forward(masks, src, chan, off)
                features = sample.features(src, off)
                reference = p[0].softmax(-1)[..., 0].cpu()
                assert top[0].flatten().tolist() == [sample.clean[j]["greedy"] for j in RECIPIENT]
                for j, (label, mask) in enumerate(options, 1):
                    prob = p[j].softmax(-1)[..., 0].cpu()
                    for direction in (0, 1):
                        clean_donor = [
                            sample.clean[k]["p"][0] for k in ((direction ^ 1) * 4, (direction ^ 1) * 4 + 1)
                        ]
                        write(
                            sink,
                            dict(
                                group=sample.group,
                                split=sample.split,
                                family=sample.family,
                                recipient_mode=direction,
                                condition=label,
                                source_mode=direction ^ (src == "opposite"),
                                channel=chan,
                                cue_offset=off,
                                mask=mask.tolist(),
                                clean=reference[direction].tolist(),
                                reference_drift=float(
                                    (reference[direction] - sample.baseline[direction]).abs().max()
                                ),
                                natural_donor=clean_donor,
                                full=sample.target[direction].tolist(),
                                edited=prob[direction].tolist(),
                                mass=c_mass[j, direction].tolist(),
                                greedy=top[j, direction].tolist(),
                                ids=sample.ids,
                                preanswer_cue=features[direction].tolist(),
                            ),
                        )
            print("Recorded hard cue interventions", sample.group, sample.family, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=28)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    examples = list(cohort(tok))
    a.out.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"])
    units, by_layer = cache_units(model.model.language_model.config)
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(
                checkpoint=manifest["commit"],
                depth=DEPTH,
                steps=a.steps,
                unit_names=units,
                physical_units=by_layer,
                groups=[(g, s, f, [r["label"] for r in v]) for g, s, f, v in examples],
            ),
            indent=2,
        )
        + "\n"
    )
    with (a.out / "qualification.jsonl").open("x", buffering=1) as sink:

        def prepare(training):
            for g, s, f, rows in examples:
                if (s == "mask_train") != training:
                    continue
                item = CueBatch(model, rows, units, by_layer, (g, s, f))
                if item.eligible:
                    item.targets()
                for j, q in enumerate(item.clean):
                    write(
                        sink,
                        dict(
                            group=g,
                            split=s,
                            family=f,
                            alias=j // 2,
                            bit=j % 2,
                            eligible=item.eligible,
                            screen_drift=getattr(item, "screen_drift", None),
                            **q,
                        ),
                    )
                print("Screened", g, f, "eligible", item.eligible, flush=True)
                if item.eligible:
                    yield item

        train = list(prepare(True))
        assert train
        order = train_mask(model, train, units, a.steps, a.out / "mask_fit.jsonl")
        del train
        (a.out / "mask.json").write_text(
            json.dumps(dict(indices=order.tolist(), ranking=[units[i] for i in order]), indent=2) + "\n"
        )
        evaluate(model, prepare(False), order, units, a.out / "hard_replays.jsonl")


if __name__ == "__main__":
    main()
