"""Test position-factored and sparse residual codes on the held-out transition forks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_context_forks import positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_reconstruct_score import diff_tv
from inkling_transition import probe, simplex
from inkling_transition_state import BRANCHES, decode, encode, fit_basis, gather_banks, packed_sources
from inkling_transition_state_score import aggregate, score_prediction
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader
from phase0.analysis.inkling import budget

SPARSE = (64, 256, 1024)
ARMS = (
    "identity",
    "whole",
    "flat12",
    "factored",
    *(f"factored_sparse{k}" for k in SPARSE),
    "identity_repeat",
)


def factor(x, axes):
    old = x.transpose(1, 2)
    return torch.stack(
        [decode(encode(old[:, i], base), base, old.shape[2:]) for i, base in enumerate(axes)], 1
    ).transpose(1, 2)


def sparse_roundtrip(residual, count):
    flat = residual.flatten(1)
    indices = flat.abs().topk(min(count, flat.shape[-1])).indices
    stored = flat.gather(1, indices)
    return torch.zeros_like(flat).scatter(1, indices, stored).reshape_as(residual)


class FactoredTap:
    def __init__(self, flat, axes):
        self.flat, self.axes = flat, axes
        self.columns = {}
        self.norms = {}

    def values(self, slot, weights, gate, projection, output_weight, baseline, donor):
        n = len(BRANCHES)
        diff = (donor.float() - baseline.float())[:n]
        flat = decode(encode(diff, self.flat[slot]), self.flat[slot], diff.shape[1:])
        structured = factor(diff, self.axes[slot])
        remainder = diff - structured
        payload = [torch.zeros_like(diff), diff, flat, structured]
        payload += [structured + sparse_roundtrip(remainder, k) for k in SPARSE]
        payload.append(payload[0])
        values = (baseline.float() + torch.cat(payload)).to(baseline)
        self.columns[slot] = values.detach().cpu()
        self.norms[slot] = raw_error(payload, diff).cpu()
        return values

    def write(self, slot, value):
        return value


def raw_error(payload, diff):
    scale = diff.flatten(1).norm(dim=1).clamp_min(1e-9)
    return torch.stack([(x - diff).flatten(1).norm(dim=1) / scale for x in payload])


def semantics(banks, names, sites):
    """Read token identities from the effective columns before the attention write."""

    def coordinate(values, p):
        return torch.cat([values[s][:, :, p].flatten(1).float() for s in sites], 1)

    heads = []
    for p in range(3):
        features = torch.cat([coordinate(banks[h], p) for h in names])
        label = torch.eye(3)[["ABC".index(h[p]) for h in names]]
        scale = features.std(0, unbiased=False).clamp_min(0.01)
        w, b = probe(features / scale, label, 0.14)
        heads.append((w / scale[:, None], b))

    def read(columns):
        return torch.stack([simplex(coordinate(columns, p) @ w + b) for p, (w, b) in enumerate(heads)], 1)

    return read, heads


def outcome(node):
    y = torch.cat((node["native"], node["post_check"]), 1).unflatten(0, (len(ARMS), len(BRANCHES)))
    return y - y[:1]


def qualification(node, minimum):
    measured = outcome(node)[1]
    check = node["post"].unflatten(0, (len(ARMS), len(BRANCHES)))
    q = check[1] - check[0]
    mass = node["mass"].unflatten(0, (len(ARMS), len(BRANCHES)))[:2].min(0).values
    return (
        (diff_tv(measured) >= minimum).all(1)
        & (q.abs().sum(-1) / 2 >= minimum)
        & ((q - measured[:, 3:]).abs().sum(-1) / 2 <= 0.04)
        & (F.cosine_similarity(q, measured[:, 3:]) >= 0.7)
        & (mass >= 0.35)
    )


@torch.no_grad()
def experiment(model, rows, out, depth, prior):
    config = json.loads((out / "settings.json").read_text())
    locations = config["edit_cache_slots"]
    held = [(x, y) for part, x, y in config["pairs"] if part != "fit"]
    names = config["calibration"]
    all_names = sorted(set(names) | {h for _, x, y in config["pairs"] for h in (x, y)})
    banks = gather_banks(model, rows, all_names, locations)
    flat = {s: v.to(model.device) for s, v in torch.load(out / "codec.pt", weights_only=True).items()}
    axes = {
        s: [
            fit_basis(torch.cat([banks[h][s][:, :, p] for h in names]), 12).to(model.device) for p in range(3)
        ]
        for s in locations
    }
    decode_source, readout = semantics(banks, names, locations)
    torch.save(
        dict(
            axes={s: [v.cpu() for v in these] for s, these in axes.items()},
            source_heads=readout,
            sites=locations,
        ),
        out / "factored_codec.pt",
    )
    heads = torch.load(prior / f"depth{depth}" / "posterior_heads.pt", weights_only=True)
    reader = EvidenceReader(model)
    table, provenance, coverage = defaultdict(list), defaultdict(list), defaultdict(list)
    branches = []
    n = len(BRANCHES)
    batch = len(ARMS) * n
    for a, b in held:
        row = rows[a]
        src = packed_sources(banks[b], batch, model.device)
        _, _, initial = read_forward(model, row["tokens"][None], use_cache=True)
        state = fork_cache(initial, torch.zeros(batch, dtype=torch.long), model.device)
        alpha = torch.zeros((depth - 2) * len(reader.layers), device=model.device)
        data = []
        projections = []
        for s in range(2):
            x = torch.tensor([row["ids"][f[s]] for f in BRANCHES], device=model.device).repeat(len(ARMS))[
                :, None
            ]
            tap = FactoredTap(flat, axes)
            h, z, state, _ = reader.forward(
                x, state, positions(row), source=src, alpha=alpha, tap=tap, capture=False
            )
            measured = endpoint(z, h, row, heads, s + 1)
            for key in ("native", "post", "post_check"):
                values = measured[key].unflatten(0, (len(ARMS), n))
                torch.testing.assert_close(values[0], values[-1], atol=1e-6, rtol=0)
            q_src = decode_source(tap.columns).unflatten(0, (len(ARMS), n))
            source_truth = torch.tensor(
                [
                    ["ABC".index(c) for c in (a if j in (0, len(ARMS) - 1) else b)[:3]]
                    for j in range(len(ARMS))
                ]
            )[:, None]
            correct = (q_src.argmax(-1) == source_truth).all(-1)
            projections.append(
                dict(
                    semantic=q_src.tolist(),
                    exact=correct,
                    reconstruction_norm=torch.stack(list(tap.norms.values())).mean(0),
                )
            )
            data.append(measured)
        delta = [outcome(node) for node in data]
        y = [x[1] for x in delta]
        for k in (0.005, 0.015):
            rated = [qualification(node, k) for node in data]
            for j, label in enumerate(ARMS):
                pred = [x[j] for x in delta]
                table[k, label].append(score_prediction(y, rated, pred))
                matches = [
                    ((diff_tv(p - t) <= diff_tv(t) / 2).all(-1) & v & proj["exact"][j])
                    for p, t, v, proj in zip(pred, y, rated, projections, strict=True)
                ]
                coverage[k, label].append(int((matches[0] & matches[1]).sum()))
        for k, result in enumerate(projections):
            for j, label in enumerate(ARMS):
                provenance[k, label].append(result["exact"][j])
        branches.append(
            dict(
                receiver=a,
                donor=b,
                endpoint=[{k: v.tolist() for k, v in x.items()} for x in data],
                source_probabilities=[x["semantic"] for x in projections],
                reconstruction_norm=[x["reconstruction_norm"].tolist() for x in projections],
            )
        )
        print("Position codec", depth, a, b, flush=True)
    summary = dict(
        codec_width={s: [x.shape[-1] for x in these] for s, these in axes.items()},
        arms=ARMS,
        scores={
            f"{k}/{label}": aggregate(x) | dict(complete_with_source=sum(coverage[k, label]))
            for (k, label), x in table.items()
        },
        source={
            f"{k + 1}/{label}": dict(exact=int(torch.cat(x).sum()), total=sum(len(p) for p in x))
            for (k, label), x in provenance.items()
        },
        cases=branches,
    )
    (out / "factored.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    a = p.parse_args()
    model, rows, _, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    for depth in a.depths:
        with budget(model, depth):
            experiment(model, rows, a.root / f"depth{depth}", depth, Path("results/inkling_reconstruct"))


if __name__ == "__main__":
    main()
