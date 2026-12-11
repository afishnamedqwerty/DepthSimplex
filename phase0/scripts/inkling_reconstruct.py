"""Collect native two-step forks with independent writer and attended-value interventions."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from inkling_belief_transport import replace_writes
from inkling_context_forks import (
    cache_layers,
    choose_alt,
    columns,
    directions,
    overwrite,
    pack_bank,
    positions,
    scored,
)
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_transition import probe, simplex
from inkling_transition_cases import MESS3
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader
from phase0.analysis.inkling import budget
from phase0.processes.filter import run_filter

ARMS = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (0, 2))
BRANCHES = tuple((x, y) for x, y in product(range(3), repeat=2) if x != y)


def batch_indices(n):
    return torch.arange(n).repeat_interleave(3)


def branched_tokens(rows):
    first = torch.tensor([r["ids"] for r in rows], device=rows[0]["tokens"].device).reshape(-1, 1)
    second = torch.tensor([r["ids"][y] for r in rows for x, y in BRANCHES], device=first.device)[:, None]
    return first, second


def truth(name, step):
    base = ["ABC".index(x) for x in name]
    suffix = [(i,) for i in range(3)] if step == 1 else BRANCHES
    sym = np.array([base + list(f) for f in suffix])
    return torch.from_numpy(run_filter(MESS3, sym)["b"][:, -1]).float()


def follow(
    reader, row, cache, tokens, *, step, arms=None, bank=None, layers=None, physical=False, verify=False
):
    if step == 2:
        cache = fork_cache(cache, torch.arange(len(tokens) // 2).repeat_interleave(2), reader.model.device)
    else:
        cache = fork_cache(cache, batch_indices(len(tokens) // 3), reader.model.device)
    source, alpha = None, None
    if arms is not None:
        repeats = 3 if step == 1 else len(BRANCHES)
        source = pack_bank(bank, arms, repeats=repeats)
        if physical:
            overwrite(cache, row, layers, source, field="values")
            source = None
        else:
            n_sites = (reader.core.config.loop_num_passes - 2) * len(reader.layers)
            alpha = torch.zeros(n_sites, device=tokens.device)
    return reader.forward(tokens, cache, positions(row), source=source, alpha=alpha, verify=verify)


def fit_posterior(records, step, role):
    rr = [r for r in records if r["role"] == role]
    return probe(
        torch.cat([r[f"h{step}"] for r in rr]), torch.cat([truth(r["name"], step) for r in rr]), 0.20
    )


def read_posterior(hidden, fit):
    return simplex(hidden[:, -2:].flatten(1).float().cpu() @ fit[0] + fit[1])


@torch.no_grad()
def calibrate(reader, rows):
    capture = []
    examples = [r for r in rows.values() if r["role"] in ("design", "verify")]
    for j in range(0, len(examples), 6):
        block = examples[j : j + 6]
        row = block[0]
        tok = torch.stack([r["tokens"] for r in block])
        a, b = branched_tokens(block)
        _, _, cache = read_forward(reader.model, tok, use_cache=True)
        h1, _, carry, r1 = follow(reader, row, cache, a, step=1, verify=j == 0)
        h2, _, _, r2 = follow(reader, row, carry, b, step=2, verify=j == 0)
        if j == 0:
            error = max(r1["bf16_error"], r2["bf16_error"])
            print("Attention decomposition relative error", error, flush=True)
            if error > 0.01:
                raise RuntimeError("Captured value contribution does not reproduce native attention")
        for k, r in enumerate(block):
            a_ix, b_ix = slice(3 * k, 3 * k + 3), slice(6 * k, 6 * k + 6)
            capture.append(
                dict(
                    name=str(r["history"]),
                    role=r["role"],
                    h1=h1[a_ix, -2:].flatten(1).float().cpu(),
                    h2=h2[b_ix, -2:].flatten(1).float().cpu(),
                    a1=r1["used"][a_ix].half(),
                    a2=r2["used"][b_ix].half(),
                )
            )
        print("Clean calibration", j + len(block), len(examples), flush=True)
    return capture


def bank_at(cache, row, layers):
    return {k: x[:1].clone() for k, x in columns(cache, row, layers).items() if k[1] == "values"}


def endpoint(z, h, row, heads, step):
    a = scored(z, row["ids"])
    return dict(
        native=a["native"],
        mass=a["mass"],
        greedy=a["greedy"],
        post=read_posterior(h, heads[0][step - 1]),
        post_check=read_posterior(h, heads[1][step - 1]),
    )


def trace_block(record, i, size):
    ix = slice(i * size, (i + 1) * size)
    return {k: v[ix].half() if k in ("used", "routed") else v[ix] for k, v in record.items() if v is not None}


def independent_pairs(all_plan, small):
    fit = [r["pair"] for r in all_plan["effects"]]
    # Extra fitting pairs use unique histories and share the observation adjacent to the writer.
    extra = [("ABAB", "CCBB"), ("AACC", "CBBC"), ("ACAA", "CACA"), ("BBAA", "CCAA")]
    occupied = {n for u in fit for n in u}
    eligible = set(all_plan["fit"])
    fit += [u for u in extra if all(n in eligible - occupied for n in u)]
    if small:
        fit = fit[:1]
    for a, b in fit:
        yield "fit", a, b
        yield "fit", b, a
    for group in ("anchors", "close"):
        if small and group == "close":
            continue
        for a, b in directions(all_plan[group]):
            yield group, a, b


@torch.no_grad()
def collect(reader, rows, plan, writer_head, heads, out, small):
    model, cfg = reader.model, reader.core.config
    layers = tuple(i for p in range(3, cfg.loop_num_passes + 1) for i in cache_layers(cfg, p))
    done = set()
    natural = {}
    for group, a, b in independent_pairs(plan, small):
        path = out / f"{group}_{a}_{b}.pt"
        if path.exists():
            continue
        row, donor, alt = rows[a], rows[b], choose_alt(rows, a, b)
        names = [a, b, str(alt["history"])]
        shape = len(ARMS)
        writes, banks = [], []
        for current in (row, donor, alt):
            name = str(current["history"])
            if name not in natural:
                h, _, c = read_forward(
                    model, current["tokens"][None].expand(shape, -1).contiguous(), use_cache=True
                )
                natural[name] = h[0, 2:4].cpu(), {k: v.cpu() for k, v in bank_at(c, current, layers).items()}
                del c
            h, v = natural[name]
            writes.append(h.to(model.device))
            banks.append({k: x.to(model.device) for k, x in v.items()})
        tokens = row["tokens"][None].expand(shape, -1).contiguous()
        first, second = branched_tokens([row] * shape)
        w = torch.stack([writes[w] for w, _ in ARMS], 1)
        with replace_writes(model, w):
            start, z0, carry = read_forward(model, tokens, use_cache=True)
        b0 = torch.stack([writer_head(h[2:4].float())[0].softmax(0).cpu() for h in start])
        pre = scored(z0, row["ids"])["native"]
        first_sources = [e for _, e in ARMS]
        # Use the same branch layout for all matched runs, including exact duplicate identities.
        h1, z1, shared, x1 = follow(reader, row, carry, first, step=1, arms=first_sources, bank=banks)
        e1 = endpoint(z1, h1, row, heads, 1)
        torch.testing.assert_close(e1["native"][:3], e1["native"][12:15], atol=1e-6, rtol=0)
        if group not in done:
            # Value-cache replacement is an independent implementation of the same edit.
            _, true, _, _ = follow(
                reader,
                row,
                carry,
                first,
                step=1,
                arms=first_sources,
                bank=banks,
                layers=layers,
                physical=True,
            )
            delta = (scored(true, row["ids"])["native"] - e1["native"]).abs().sum(-1) / 2
            print(
                "Gated surgery versus physical value swap TV",
                float(delta.mean()),
                float(delta.max()),
                flush=True,
            )
            if float(delta.max()) > 0.003:
                raise RuntimeError("Surgical and physical value swaps disagree")
            (out / f"physical_{group}.json").write_text(
                json.dumps(dict(mean=float(delta.mean()), max=float(delta.max())))
            )
            done.add(group)
        v1 = scored(z1, row["ids"])["native"]
        records = []
        for switch, choices in (
            (False, first_sources),
            (True, [1 - e if e < 2 else 0 for e in first_sources]),
        ):
            h2, z2, finished, x2 = follow(reader, row, shared, second, step=2, arms=choices, bank=banks)
            del finished
            e2 = endpoint(z2, h2, row, heads, 2)
            torch.testing.assert_close(e2["native"][:6], e2["native"][24:30], atol=1e-6, rtol=0)
            for i, (w, e) in enumerate(ARMS):
                if i == 4:
                    continue
                records.append(
                    dict(
                        lane=i,
                        switch=switch,
                        writer=w,
                        first_source=names[e],
                        second_source=names[choices[i]],
                        b=b0[i],
                        pre=pre[i],
                        stages=[
                            trace_block(x1 | e1 | dict(before=v1), i, 3),
                            trace_block(x2 | e2, i, len(BRANCHES)),
                        ],
                    )
                )
        temp = path.with_suffix(".part")
        torch.save(dict(group=group, recipient=a, donor=b, third=names[2], records=records), temp)
        temp.replace(path)
        del carry, shared
        print("Two-step attended-value fork", cfg.loop_num_passes, group, a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    manifest = Path("runs/inkling_chat_pilot/manifest.json")
    model, rows, heads, _ = load_inputs(manifest, Path("results/inkling_belief_transport"))
    plan = json.loads(Path("results/inkling_reassess/plan.json").read_text())
    reader = EvidenceReader(model)
    for depth in a.depths:
        out = a.out / f"depth{depth}"
        out.mkdir(parents=True, exist_ok=True)
        with budget(model, depth):
            cal = out / "calibration.pt"
            if cal.exists():
                calibration = torch.load(cal, weights_only=True)
            else:
                calibration = calibrate(reader, rows)
                torch.save(calibration, cal)
            fits = [
                [fit_posterior(calibration, step, role) for step in (1, 2)] for role in ("design", "verify")
            ]
            torch.save(fits, out / "posterior_heads.pt")
            (out / "settings.json").write_text(
                json.dumps(
                    dict(
                        depth=depth,
                        branches=BRANCHES,
                        revision=json.loads(manifest.read_text())["commit"],
                        design=list(independent_pairs(plan, a.small)),
                    ),
                    indent=2,
                )
                + "\n"
            )
            collect(reader, rows, plan, heads[1], fits, out, a.small)


if __name__ == "__main__":
    main()
