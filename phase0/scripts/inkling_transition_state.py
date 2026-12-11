"""Encode attended-value edits, replay their causal continuation, and trace downstream writes."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch

from inkling_context_forks import cache_layers, positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint, independent_pairs
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit, weighted_reads
from phase0.analysis.inkling import budget

ARMS = (
    "identity",
    "whole",
    "semantic",
    "complement",
    "rank4",
    "rank12",
    "rank12_complement",
    "random12",
    "tail12",
    "native_restore",
    "neighbor_restore",
    "exact_code",
    "identity_repeat",
)
BRANCHES = ((0, 1), (1, 2))
ARMS_INDEX = {name: i for i, name in enumerate(ARMS)}


def fit_basis(values, rank):
    """Fit a sitewise orthogonal codec to training prefixes, with no outcome labels."""
    x = values.reshape(len(values), -1).float()
    _, s, vt = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    return vt[: min(rank, int((s > s[0] * 1e-5).sum()))].T.contiguous()


def encode(delta, basis):
    return delta.flatten(1).float() @ basis


def decode(coordinates, basis, shape):
    return (coordinates @ basis.T).reshape(-1, *shape)


def plan_pairs(plan):
    original = list(independent_pairs(plan, False))
    test = [(g, a, b) for g, a, b in original if g != "fit"]
    held = {name[:3] for _, a, b in test for name in (a, b)}
    # Receiver and donor share the last observation. A stricter split leaves the
    # entire three-token evidence prefix out of both the codec and observer fitting.
    used = set()
    fit = []
    for _, a, b in original:
        if {a[:3], b[:3]} & (used | held):
            continue
        fit.extend((("fit", a, b), ("fit", b, a)))
        used.update((a[:3], b[:3]))
    allowed = sorted(set(plan["fit"]) - {h for h in plan["fit"] if h[:3] in held})
    for a, b in product(allowed, repeat=2):
        if len(fit) >= 12:
            break
        if a[:3] == b[:3] or a[-1] != b[-1] or {a[:3], b[:3]} & used:
            continue
        fit.extend((("fit", a, b), ("fit", b, a)))
        used.update((a[:3], b[:3]))
    one_per_prefix = {h[:3]: h for h in reversed(allowed)}
    return fit + test, sorted(one_per_prefix.values())


class TraceTap:
    def __init__(self, sites, native, neighbor, watched, basis, random, dev, *, persist=True):
        self.sites = sites
        self.native = set(native)
        self.neighbor = set(neighbor)
        self.watched = set(watched)
        self.basis = basis
        self.random = random
        self.active = persist
        self.device = dev
        self.modes = torch.tensor(
            [
                2
                if x in ("complement", "rank12_complement", "native_restore", "neighbor_restore")
                else 1
                if x == "semantic"
                else 3
                if x in ("identity", "identity_repeat")
                else 0
                for x in ARMS
            ],
            device=dev,
        ).repeat_interleave(len(BRANCHES))
        self.meta, self.nodes = {}, {}

    def values(self, slot, weights, gate, projection, output_weight, baseline, donor):
        n = len(BRANCHES)
        basis = self.basis[slot]
        natural = donor.float() - baseline.float()
        clean_shape = natural.shape[1:]
        # Encode before the query-dependent complement and before any downstream write.
        raw = natural[:n]
        coords = encode(raw, basis)
        control = encode(raw, self.random[slot])
        decoded = decode(coords, basis, clean_shape)
        expanded = natural.clone()
        index = lambda name: slice(n * ARMS_INDEX[name], n * (ARMS_INDEX[name] + 1))
        expanded[index("rank4")] = decode(coords[:, :4], basis[:, :4], clean_shape)
        expanded[index("rank12")] = decoded
        expanded[index("rank12_complement")] = decoded
        expanded[index("random12")] = decode(control, self.random[slot], clean_shape)
        expanded[index("tail12")] -= decoded
        expanded[index("exact_code")] = raw
        selected = (baseline.float() + expanded).to(baseline)
        chosen = matched_value_edit(
            weights, gate, projection, output_weight.float(), baseline, selected, self.modes
        )
        change = weighted_reads(weights, chosen.float() - baseline.float()) * gate[:, None]
        residual = change.sum(1) @ output_weight.float().T
        measured = change @ projection
        self.meta[slot] = dict(
            code=coords.detach().cpu(),
            random=control.detach().cpu(),
            full=raw.detach().flatten(1).cpu(),
            measured=measured.flatten(1).norm(dim=-1).cpu(),
            write=residual.norm(dim=-1).cpu(),
        )
        return chosen

    def write(self, slot, value):
        if slot not in self.watched:
            return value
        if self.active:
            for where, name in ((self.native, "native_restore"), (self.neighbor, "neighbor_restore")):
                if slot in where:
                    value = value.clone()
                    i = ARMS_INDEX[name] * len(BRANCHES)
                    value[i : i + len(BRANCHES)] = value[: len(BRANCHES)]
        self.nodes[slot] = value[:, -1].detach().float().cpu()
        return value


def selected_sites(cfg, depth, old):
    slots = tuple(i for p in range(3, depth + 1) for i in cache_layers(cfg, p))
    evidence = sorted(old["order"]["evidence"][:3])
    after = [i for i in old["order"]["native"] if i > max(evidence)]
    native = sorted(after[:3])
    neighbor = [j for j in range(max(evidence) + 1, len(slots)) if j not in native][: len(native)]
    before = list(range(max(0, min(evidence) - 2), min(evidence)))
    watch = sorted(set(before + evidence + native + neighbor))
    if len(native) != len(neighbor):
        raise ValueError("Each selected downstream reader needs a distinct later control")
    return tuple([slots[i] for i in ids] for ids in (evidence, native, neighbor, watch)), watch


@torch.no_grad()
def gather_banks(model, rows, names, sites):
    all_banks = {}
    for n in range(0, len(names), 5):
        block = [rows[h] for h in names[n : n + 5]]
        tokens = torch.stack([r["tokens"] for r in block])
        _, _, cache = read_forward(model, tokens, use_cache=True)
        values = {}
        for s in sites:
            layer = cache.layers[s]
            i = [layer.values.shape[-2] - (len(block[0]["tokens"]) - j) for j in positions(block[0])]
            assert min(i) >= 0
            values[s] = layer.values[:, :, i].contiguous().cpu()
        for k, r in enumerate(block):
            all_banks[str(r["history"])] = {s: x[k : k + 1].clone() for s, x in values.items()}
    return all_banks


def packed_sources(bank, batch, dev):
    return {(s, "values"): x.to(dev).expand(batch, -1, -1, -1) for s, x in bank.items()}


@torch.no_grad()
def experiment(model, rows, writer_head, out, depth, prior, old_plan, only=None):
    out.mkdir(parents=True, exist_ok=True)
    model_info = json.loads((prior / f"depth{depth}" / "mask_fit.json").read_text())
    posterior = torch.load(prior / f"depth{depth}" / "posterior_heads.pt", weights_only=True)
    paired, names = plan_pairs(old_plan)
    reader = EvidenceReader(model)
    (sites, native, neighbor, watch), units = selected_sites(reader.core.config, depth, model_info)
    query_names = sorted(set(names) | {h for _, a, b in paired for h in (a, b)})
    bank = gather_banks(model, rows, query_names, sites)
    basis = {s: fit_basis(torch.cat([bank[h][s] for h in names]), 12).to(model.device) for s in sites}
    generator = torch.Generator().manual_seed(172)
    random = {
        s: torch.linalg.qr(torch.randn(b.shape, generator=generator))[0].to(b) for s, b in basis.items()
    }
    torch.save({s: x.cpu() for s, x in basis.items()}, out / "codec.pt")
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                depth=depth,
                arms=ARMS,
                branches=BRANCHES,
                pairs=paired,
                calibration=names,
                edit_cache_slots=sites,
                native_restore_slots=native,
                neighbor_restore_slots=neighbor,
                watched_slots=watch,
                watched_units=units,
                codec_ranks={s: x.shape[1] for s, x in basis.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    for group, a, b in paired:
        if only and group != only:
            continue
        file = out / f"{group}_{a}_{b}.pt"
        if file.exists():
            continue
        row = rows[a]
        h, z, cache = read_forward(model, row["tokens"][None], use_cache=True)
        belief = writer_head(h[0, 2:4].float())[0].softmax(0).cpu()
        # The actual recipient baseline comes from the singleton checkpoint for every lane.
        n = len(BRANCHES)
        count = n * len(ARMS)
        dev = model.device
        source = packed_sources(bank[b], count, dev)
        alpha = torch.zeros((depth - 2) * len(reader.layers), device=dev)
        x1, x2 = [
            torch.tensor([row["ids"][f[j]] for f in BRANCHES], device=dev).repeat(len(ARMS))[:, None]
            for j in (0, 1)
        ]
        first = TraceTap(sites, native, neighbor, watch, basis, random, dev)
        state = fork_cache(cache, torch.zeros(count, dtype=torch.long), dev)
        h, z, next_cache, _ = reader.forward(
            x1, state, positions(row), source=source, alpha=alpha, tap=first, capture=False
        )
        w1 = endpoint(z, h, row, posterior, 1)
        result = []
        for schedule in ("persistent", "carry"):
            active = schedule == "persistent"
            tap = TraceTap(sites, native, neighbor, watch, basis, random, dev, persist=active)
            mid = fork_cache(next_cache, torch.arange(count), dev)
            h, z, end, _ = reader.forward(
                x2,
                mid,
                positions(row),
                source=source if active else None,
                alpha=alpha,
                tap=tap,
                capture=False,
            )
            del mid, end
            w2 = endpoint(z, h, row, posterior, 2)
            for name, w in (("first", w1), (schedule, w2)):
                for key in ("native", "post", "post_check"):
                    tensor = w[key].unflatten(0, (len(ARMS), n))
                    torch.testing.assert_close(tensor[0], tensor[-1], atol=1e-6, rtol=0)
                    torch.testing.assert_close(
                        tensor[ARMS_INDEX["whole"]], tensor[ARMS_INDEX["exact_code"]], atol=1e-6, rtol=0
                    )
            result.append(dict(schedule=schedule, endpoint=w2, sites=tap.nodes, codec=tap.meta))
        temp = file.with_suffix(".part")
        torch.save(
            dict(
                group=group,
                receiver=a,
                donor=b,
                belief=belief,
                endpoint=w1,
                sites=first.nodes,
                codec=first.meta,
                continuations=result,
            ),
            temp,
        )
        temp.replace(file)
        print("Transport replay", depth, group, a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    p.add_argument("--only", choices=("fit", "anchors", "close"))
    a = p.parse_args()
    prior = Path("results/inkling_reconstruct")
    model, rows, heads, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    old_plan = json.loads(Path("results/inkling_reassess/plan.json").read_text())
    for depth in a.depths:
        with budget(model, depth):
            experiment(model, rows, heads[1], a.out / f"depth{depth}", depth, prior, old_plan, a.only)


if __name__ == "__main__":
    main()
