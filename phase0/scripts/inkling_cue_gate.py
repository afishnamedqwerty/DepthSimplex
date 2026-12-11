"""Gate one cached cue so matched-size hidden value contrasts cannot affect the clean logits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import DEPTH, PROJECTION_SEED, cache_units, fork_cache
from inkling_cue_twins import CueTwins, groups, max_gap, write
from phase0.analysis.inkling import budget, load_checkpoint

LEVELS = (0.5, 1.0)
MAX_NORM_GAP = 0.02
MAX_CLEAN_GAP = 0.002


def value_columns(twin, level):
    """Two directions with the same change in length in each rounded cache column."""
    columns, observed, prototypes = [], defaultdict(list), defaultdict(list)
    total = torch.zeros(2)
    max_gap = 0.0
    gen = torch.Generator().manual_seed(PROJECTION_SEED)
    for i, (pos, _, value) in enumerate(twin.columns):
        base = value[twin.recipient]
        diffs = value[[twin.opposite, twin.same]].float() - base.float()
        lengths = diffs.flatten(1).norm(dim=-1)
        scales = level * lengths.min() / lengths.clamp_min(1e-10)
        mixed = (base.float() + diffs * scales.view(2, 1, 1, 1)).to(base)
        columns.append((pos, mixed))

        delta = (mixed.float() - base.float()).flatten(1).cpu()
        reference = diffs[0].flatten().cpu()
        norms = delta.norm(dim=-1)
        total += norms.square()
        max_gap = max(max_gap, float((norms[0] - norms[1]).abs() / norms.max().clamp_min(1e-6)))
        matrix = torch.randn(delta.shape[-1], 6, generator=gen) / delta.shape[-1] ** 0.5
        observed[twin.unit[i]].append(
            torch.cat([torch.zeros(2, 7), norms[:, None] / delta.shape[-1] ** 0.5, delta @ matrix], 1)
        )
        prototypes[twin.unit[i]].append(torch.cat([torch.zeros(8), reference @ matrix]))
    features = torch.stack([torch.stack(observed[j]).mean(0) for j in range(len(twin.units))], 1)
    proto = torch.stack([torch.stack(prototypes[j]).mean(0) for j in range(len(twin.units))])
    return columns, features.tolist(), proto.tolist(), total.sqrt().tolist(), max_gap


def replay(twin, columns):
    # Per pair: both occluded, both visible, and exact repetitions of the occluded pair.
    idx = torch.tensor([twin.recipient * 2, twin.recipient * 2 + 1], device=twin.dev).repeat(6)
    cache = fork_cache(twin.cache, idx, twin.dev)
    mask = torch.ones((len(idx), twin.length + twin.branch.size(1)), dtype=torch.long, device=twin.dev)
    mask[[0, 1, 2, 3, 8, 9, 10, 11], twin.cue] = 0
    for item, (pos, mixed) in zip(cache.layers, columns, strict=True):
        column = torch.tensor([pos], device=twin.dev)
        item.values = item.values.index_copy(2, column, mixed.repeat_interleave(2, 0).repeat(3, 1, 1, 1))
    with budget(twin.model, DEPTH):
        z = (
            twin.model(
                input_ids=twin.branch.repeat(6, 1),
                attention_mask=mask,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
            .reshape(6, 2, -1)
        )
    lp = z.log_softmax(-1)
    observed = [
        dict(
            p=z[i, :, twin.ids].softmax(-1)[:, 0].tolist(),
            mass=lp[i, :, twin.ids].exp().sum(-1).tolist(),
            greedy=z[i].argmax(-1).tolist(),
            top_logp=lp[i].topk(12, dim=-1).values.tolist(),
        )
        for i in range(len(z))
    ]
    identity = float((lp[:2] - lp[4:]).abs().max())
    clean = float((lp[0] - lp[1]).abs().max())
    return observed[:2], observed[2:4], identity, clean


@torch.no_grad()
def collect(model, examples, out):
    units, by_layer = cache_units(model.model.language_model.config)
    with (
        (out / "screen.jsonl").open("x", buffering=1) as screen,
        (out / "twins.jsonl").open("x", buffering=1) as results,
    ):
        for group, split, family, rows in examples:
            twin = CueTwins(model, rows, by_layer, units)
            qualification = twin.control()
            qualified = all(x["qualified"] for x in qualification)
            write(
                screen,
                dict(
                    group=group,
                    split=split,
                    family=family,
                    qualified=qualified,
                    tests=qualification,
                    matches=list(LEVELS) if qualified else [],
                ),
            )
            if not qualified:
                print("Gate qualification failed", group, family, flush=True)
                continue
            for pair, level in enumerate(LEVELS):
                cols, features, proto, norms, norm_gap = value_columns(twin, level)
                pre, post, identity, clean = replay(twin, cols)
                pg, mg = max_gap(*pre, "p"), max_gap(*pre, "mass")
                keep = (
                    pre[0]["greedy"] == pre[1]["greedy"]
                    and clean <= MAX_CLEAN_GAP
                    and identity <= MAX_CLEAN_GAP
                    and norm_gap <= MAX_NORM_GAP
                )
                for member, (before, after) in enumerate(zip(pre, post, strict=True)):
                    write(
                        results,
                        dict(
                            group=group,
                            split=split,
                            family=family,
                            pair=pair,
                            member=member,
                            qualified=keep,
                            pre=before,
                            post=after,
                            key_norm=0.0,
                            value_norm=norms[member],
                            clean_gap=pg,
                            mass_gap=mg,
                            identity_drift=identity,
                            full_clean_gap=clean,
                            column_norm_gap=norm_gap,
                            features=features[member],
                            prototypes=proto,
                            audit=dict(value_fraction=level, level=level, opposite=not member),
                        ),
                    )
                print(
                    "Gate replay",
                    group,
                    family,
                    level,
                    keep,
                    "clean",
                    clean,
                    "delta",
                    round(max_gap(*post, "p"), 3),
                    "norm",
                    round(norm_gap, 4),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    manifest = json.loads(a.manifest.read_text())
    tokenizer = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    examples = [ex for ex in groups(tokenizer) if ex[2] == "context"]
    a.out.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"])
    settings = dict(
        checkpoint=manifest["commit"],
        depth=DEPTH,
        intervention="gated_values",
        max_full_logp_gap=MAX_CLEAN_GAP,
        per_layer_norm_tolerance=MAX_NORM_GAP,
        levels=LEVELS,
        groups=[(g, s, f, [x["label"] for x in rs]) for g, s, f, rs in examples],
    )
    (a.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    collect(model, examples, a.out)


if __name__ == "__main__":
    main()
