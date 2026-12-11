"""Find matched cached executions and test a common key reset on both bit branches."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import itertools
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import DEPTH, PROJECTION_SEED, cache_units, extract, fork_cache
from inkling_mode_bit import FRESH_LABELS, LABELS, build, opposite_rule_cases, score, write
from phase0.analysis.inkling import budget, load_checkpoint

TEST_LABELS = (
    "garden park forest field",
    "earth moon sun space",
    "jacket boot shoe coat",
    "pencil ink book page",
    "soap brush cloth sponge",
    "plate cup bowl tray",
)
TRAIN_GROUPS = {0, 2, 4, 6, 8, 10}
CAL_GROUPS = {16, 19}
KEY_LEVELS = (0.55, 0.85, 1.0)
VALUE_LEVELS = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0)
MATCH_TOLERANCE = 0.08
MASS_TOLERANCE = 0.08
MIN_VALUE_GAP = 0.30
PAIR_LIMIT = 4
MODE = 1


@dataclass(frozen=True)
class State:
    key_source: int
    key_fraction: float
    value_fraction: float
    level: float


def mix_column(column, donor, fraction):
    weights = fraction.reshape(-1, 1, 1, 1).to(column)
    return torch.lerp(column, donor, weights)


def groups(tok):
    raw = build(tok, label_sets=LABELS[:12], force_style=0)
    raw += build(tok, label_sets=FRESH_LABELS, offset=16, force_style=0)
    raw += build(tok, label_sets=TEST_LABELS, offset=26, force_style=0)
    pairs = defaultdict(list)
    for row in raw:
        pairs[row["group"]].append(row)
    for g, rs in pairs.items():
        split = (
            "train"
            if g in TRAIN_GROUPS
            else "calibration"
            if g in CAL_GROUPS
            else "test"
            if g >= 26
            else None
        )
        if split:
            yield g, split, "alias", rs
            yield g, split, "context", opposite_rule_cases(tok, rs)


class CueTwins:
    """An immutable native prefix and two candidate contextual cue sources."""

    def __init__(self, model, rows, unit, units):
        self.model, self.rows, self.unit, self.units = model, rows, unit, units
        self.recipient = MODE * 2
        self.opposite = self.recipient ^ 2
        self.same = self.recipient ^ 1
        self.cue = rows[0]["cue"]
        self.ids = rows[0]["ids"]
        assert all(r["cue"] == self.cue and r["ids"] == self.ids for r in rows)
        self.dev = model.device
        self.tok = torch.stack([r["tokens"] for r in rows]).repeat_interleave(2, 0).to(self.dev)
        self.length = self.tok.size(1)
        self.branch = rows[self.recipient]["branches"].to(self.dev)
        with budget(model, DEPTH):
            self.cache = model(input_ids=self.tok, use_cache=True, logits_to_keep=1).cache
        assert len(self.cache.layers) == len(unit)
        self.columns = []
        for item in self.cache.layers:
            p = extract(item, self.cue, self.length)
            k = item.keys[::2, :, p : p + 1].detach()
            v = item.values[::2, :, p : p + 1].detach()
            self.columns.append((p, k, v))
        self.norms = {
            a: float(
                torch.stack(
                    [(k[a].float() - k[self.recipient].float()).square().sum() for _, k, _ in self.columns]
                )
                .sum()
                .sqrt()
            )
            for a in (self.opposite, self.same)
        }
        self.max_key = min(self.norms.values())
        self.logit_ids = None

    def pool(self):
        if self.max_key <= 1.0e-6:
            return []
        return [
            State(a, level * self.max_key / self.norms[a], value, level)
            for level, a, value in itertools.product(KEY_LEVELS, (self.opposite, self.same), VALUE_LEVELS)
        ]

    def run(self, states, reset):
        n = len(states)
        idx = torch.tensor([self.recipient * 2, self.recipient * 2 + 1], device=self.dev).repeat(n)
        cache = fork_cache(self.cache, idx, self.dev)
        key_src = torch.tensor([s.key_source for s in states], device=self.dev).repeat_interleave(2)
        key_frac = torch.tensor(
            [s.key_fraction if not r else 0.0 for s, r in zip(states, reset, strict=True)], device=self.dev
        )
        val_frac = torch.tensor([s.value_fraction for s in states], device=self.dev)
        for item, (pos, k, v) in zip(cache.layers, self.columns, strict=True):
            column = torch.tensor([pos], device=self.dev)
            for name, source, fraction in (
                ("keys", k[key_src], key_frac),
                ("values", v[self.opposite], val_frac),
            ):
                old = getattr(item, name)
                delta = mix_column(old[:, :, pos : pos + 1], source, fraction.repeat_interleave(2))
                setattr(item, name, old.index_copy(2, column, delta))
        with budget(self.model, DEPTH):
            z = (
                self.model(input_ids=self.branch.repeat(n, 1), cache=cache, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        if self.logit_ids is None:
            first = z[:2].topk(16, dim=-1).indices
            self.logit_ids = torch.unique(
                torch.cat([first.flatten(), torch.tensor(self.ids, device=self.dev)])
            ).tolist()
        logp = z.log_softmax(-1)
        return [
            dict(
                p=z[i : i + 2, self.ids].softmax(-1)[:, 0].tolist(),
                mass=logp[i : i + 2, self.ids].exp().sum(-1).tolist(),
                greedy=z[i : i + 2].argmax(-1).tolist(),
                logits=logp[i : i + 2, self.logit_ids].tolist(),
                top_logp=logp[i : i + 2].topk(12, dim=-1).values.tolist(),
            )
            for i in range(0, 2 * n, 2)
        ]

    def control(self):
        with budget(self.model, DEPTH):
            cache = fork_cache(self.cache, torch.arange(8, device=self.dev), self.dev)
            tokens = torch.cat([r["branches"] for r in self.rows]).to(self.dev)
            z = (
                self.model(input_ids=tokens, cache=cache, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        return [score(z[2 * i + b], self.ids, r["mode"] ^ b) for i, r in enumerate(self.rows) for b in (0, 1)]

    def measure(self, state):
        """Observe actual, rounded, pre-reset tensors. Construction fractions stay out of the oracle."""
        by_unit = defaultdict(list)
        natural = defaultdict(list)
        gen = torch.Generator().manual_seed(PROJECTION_SEED)
        exact_norm = [0.0, 0.0]
        for i, (_, k, v) in enumerate(self.columns):
            features, reference = [], []
            for j, (x, src, t) in enumerate(
                ((k, state.key_source, state.key_fraction), (v, self.opposite, state.value_fraction))
            ):
                start = x[self.recipient : self.recipient + 1]
                base = start.float().flatten()
                fraction = torch.tensor([t], device=x.device)
                mixed = mix_column(start, x[src : src + 1], fraction)
                delta = (mixed.float().flatten() - base).cpu()
                proto = (x[self.opposite].float().flatten() - base).cpu()
                rand = torch.randn(delta.numel(), 6, generator=gen) / delta.numel() ** 0.5
                exact_norm[j] += float(delta.square().sum())
                features.extend([float(delta.square().mean().sqrt()), *(delta @ rand).tolist()])
                reference.extend([float(proto.square().mean().sqrt()), *(proto @ rand).tolist()])
            by_unit[self.unit[i]].append(features)
            natural[self.unit[i]].append(reference)
        return (
            torch.tensor([by_unit[i] for i in range(len(self.units))]).mean(1).tolist(),
            torch.tensor([natural[i] for i in range(len(self.units))]).mean(1).tolist(),
            [x**0.5 for x in exact_norm],
        )


def max_gap(x, y, key):
    return max(abs(a - b) for a, b in zip(x[key], y[key], strict=True))


def matches(pool, forecasts):
    options = []
    for i, j in itertools.combinations(range(len(pool)), 2):
        a, b = pool[i], pool[j]
        x, y = forecasts[i], forecasts[j]
        pg, mg = max_gap(x, y, "p"), max_gap(x, y, "mass")
        if (
            a.level != b.level
            or a.key_source == b.key_source
            or abs(a.value_fraction - b.value_fraction) + 1e-6 < MIN_VALUE_GAP
        ):
            continue
        if (
            x["greedy"] != y["greedy"]
            or pg > MATCH_TOLERANCE
            or mg > MASS_TOLERANCE
            or min(x["mass"] + y["mass"]) < 0.35
        ):
            continue
        # Prefer the closest observable match. No post-reset output enters selection.
        options.append((pg + mg / 2.0, -abs(a.value_fraction - b.value_fraction), i, j))
    picked = []
    used = set()
    for _, _, i, j in sorted(options):
        if i not in used and j not in used:
            picked.append((i, j))
            used.update((i, j))
        if len(picked) >= PAIR_LIMIT:
            break
    return picked


@torch.no_grad()
def collect(model, examples, out):
    units, by_layer = cache_units(model.model.language_model.config)
    with (
        (out / "screen.jsonl").open("x", buffering=1) as screen,
        (out / "twins.jsonl").open("x", buffering=1) as results,
    ):
        for g, split, family, rows in examples:
            twin = CueTwins(model, rows, by_layer, units)
            qualification = twin.control()
            if not all(x["qualified"] for x in qualification):
                write(screen, dict(group=g, split=split, family=family, qualified=False, tests=qualification))
                print("Twins qualification failed", g, family, flush=True)
                continue
            pool = twin.pool()
            all_obs = []
            for start in range(0, len(pool), 8):
                batch = pool[start : start + 8]
                all_obs += twin.run(batch, [False] * len(batch))
            pairs = matches(pool, all_obs)
            write(
                screen,
                dict(
                    group=g,
                    split=split,
                    family=family,
                    qualified=True,
                    tests=qualification,
                    screened=len(pool),
                    matches=pairs,
                    max_key=twin.max_key,
                    grid=[
                        dict(
                            key=s.key_source,
                            value=s.value_fraction,
                            level=s.level,
                            p=p["p"],
                            mass=p["mass"],
                            greedy=p["greedy"],
                        )
                        for s, p in zip(pool, all_obs, strict=True)
                    ],
                ),
            )
            for position, (i, j) in enumerate(pairs):
                a, b = pool[i], pool[j]
                states = [a, b, a, b, a, b]
                run = twin.run(states, [False, False, True, True, False, False])
                obs, prob = run[:2], run[2:4]
                identity = max(max_gap(x, y, "p") for x, y in zip(obs, run[4:], strict=True))
                pg, mg = max_gap(*obs, "p"), max_gap(*obs, "mass")
                keep = (
                    obs[0]["greedy"] == obs[1]["greedy"]
                    and pg <= MATCH_TOLERANCE
                    and mg <= MASS_TOLERANCE
                    and min(obs[0]["mass"] + obs[1]["mass"]) >= 0.35
                )
                for member, (state, pre, post) in enumerate(zip((a, b), obs, prob, strict=True)):
                    feat, proto, norm = twin.measure(state)
                    write(
                        results,
                        dict(
                            group=g,
                            split=split,
                            family=family,
                            pair=position,
                            member=member,
                            qualified=keep,
                            pre=pre,
                            post=post,
                            key_norm=norm[0],
                            value_norm=norm[1],
                            clean_gap=pg,
                            mass_gap=mg,
                            identity_drift=identity,
                            features=feat,
                            prototypes=proto,
                            audit=dict(
                                key_source=state.key_source,
                                key_fraction=state.key_fraction,
                                value_fraction=state.value_fraction,
                                level=state.level,
                            ),
                        ),
                    )
            print("Matched candidate pairs", g, family, len(pairs), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    examples = list(groups(tok))
    a.out.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"])
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(
                checkpoint=manifest["commit"],
                depth=DEPTH,
                recipient_mode=MODE,
                match_tolerance=MATCH_TOLERANCE,
                mass_tolerance=MASS_TOLERANCE,
                min_value_gap=MIN_VALUE_GAP,
                groups=[(g, r, f, [x["label"] for x in cases]) for g, r, f, cases in examples],
            ),
            indent=2,
        )
        + "\n"
    )
    collect(model, examples, a.out)


if __name__ == "__main__":
    main()
