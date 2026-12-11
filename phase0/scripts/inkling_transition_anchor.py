"""Extend the earlier independently verified pass-two Mess3 writer swaps to two observations."""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_belief_transport import load_heads, prepare, replace_writes
from inkling_cue_mattr import fork_cache
from inkling_edges import message_hook
from inkling_mode_bit import write
from inkling_transition import architecture, make_basis, probe, simplex
from inkling_transition_cases import semantic_follow
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget, load_checkpoint

DEPTHS = (3, 5, 7, 10)


def continuations(model, inputs, cache):
    core, ends = architecture(model)
    capture = []
    with ExitStack() as hooks:
        for i in ends:
            handle = core.layers[i].register_forward_hook(lambda _, args, o: capture.append(o.detach()))
            hooks.callback(handle.remove)
        logits = model(input_ids=inputs, cache=cache, use_cache=True, logits_to_keep=2).logits.float()
    return torch.cat(capture[-2:], dim=-1), logits


@torch.no_grad()
def calibrate(model, rows):
    training = [r for r in rows.values() if r["role"] == "verify"]
    collected = []
    truth = []
    with budget(model, 10):
        for i in range(0, len(training), 7):
            chunk = training[i : i + 7]
            tok = torch.stack([r["tokens"] for r in chunk])
            _, _, cache = read_forward(model, tok, use_cache=True)
            cache = fork_cache(cache, torch.arange(len(chunk)).repeat_interleave(3), model.device)
            inputs = torch.tensor([[a, r["ids"][1]] for r in chunk for a in r["ids"]], device=model.device)
            states, _ = continuations(model, inputs, cache)
            collected.append(states.cpu().reshape(len(chunk), 3, 2, -1))
            truth.append(torch.stack([semantic_follow("mess3", r["truth"][0].cpu(), r)[1] for r in chunk]))
    x = torch.cat(collected)
    y = torch.cat(truth)
    return [probe(x[:, :, j].flatten(0, 1).float(), y[:, :, j].flatten(0, 1), 0.25) for j in (0, 1)]


@torch.no_grad()
def run(model, rows, pairs, design, verify, out):
    after = calibrate(model, rows)
    w = design[1].weight.detach().float().cpu().T
    basis = make_basis(w - w.mean(1, keepdims=True)).to(model.device)
    with (out / "replays.jsonl").open("x", buffering=1) as sink:
        for depth in DEPTHS:
            with budget(model, depth):
                ready = {p: prefill(model, rows[p]) for p in {a for pair in pairs for a in pair}}
                for a, b in pairs:
                    row, donor = rows[a], rows[b]
                    clean, bank, cached = ready[a]
                    donor_write = ready[b][0][0, 2:4].float()
                    start = clean[0, 2:4].float()
                    diff = (donor_write - start).flatten()
                    null = diff - basis @ (basis.T @ diff)
                    null *= diff.norm() / null.norm().clamp_min(1e-8)
                    for arm, edit, restore in (
                        ("identity", None, None),
                        ("writer", donor_write, None),
                        ("restore_all", donor_write, bank),
                        ("null", start + null.reshape_as(start), None),
                    ):
                        s, _, cache = (
                            (clean, bank, cached) if edit is None else prefill(model, row, edit, restore)
                        )
                        packed = fork_cache(cache, torch.arange(3), model.device)
                        toks = torch.tensor([[a, row["ids"][1]] for a in row["ids"]], device=model.device)
                        last, z = continuations(model, toks, packed)
                        v = verify(s[0, 2:4].float())[0].softmax(0).cpu()
                        delta = verify(clean[0, 2:4].float())[0].softmax(0).cpu()
                        f, posterior = semantic_follow("mess3", v, row)
                        f0, p0 = semantic_follow("mess3", delta, row)
                        decoded = torch.stack(
                            [simplex(last[:, j].float().cpu() @ after[j][0] + after[j][1]) for j in (0, 1)], 1
                        )
                        write(
                            sink,
                            dict(
                                depth=depth,
                                recipient=a,
                                donor=b,
                                arm=arm,
                                state=row["truth"][0].tolist(),
                                target=donor["truth"][0].tolist(),
                                verified=v.tolist(),
                                baseline=delta.tolist(),
                                native=z[..., row["ids"]].softmax(-1).cpu().tolist(),
                                candidate_mass=z.softmax(-1)[..., row["ids"]].sum(-1).cpu().tolist(),
                                analytic=f.tolist(),
                                clean_analytic=f0.tolist(),
                                decoded=decoded.tolist(),
                                posterior=posterior.tolist(),
                                clean_posterior=p0.tolist(),
                                exact_target=semantic_follow("mess3", donor["truth"][0].cpu(), row)[
                                    1
                                ].tolist(),
                                exact_clean=semantic_follow("mess3", row["truth"][0].cpu(), row)[1].tolist(),
                            ),
                        )
                print("Anchored two-observation writer replay", depth, flush=True)


def prefill(model, row, edit=None, restore=None):
    bank = []

    def reader(i, y):
        bank.append(y[:, -1].detach().clone())
        if restore is not None:
            z = y.clone()
            z[:, -1] = restore[i].to(y)
            return z
        return None

    inputs = row["tokens"][None].expand(3, -1).contiguous()
    with replace_writes(model, edit) if edit is not None else nullcontext(), message_hook(model, 3, reader):
        s, _, cache = read_forward(model, inputs, use_cache=True)
    return s, bank, cache


def from_prior(model, tok, prior, out):
    meta = json.loads((prior / "transport.jsonl").open().readline())
    trained = sum(role in ("design", "verify") for role in meta["training"].values())
    rows = prepare(tok, model.device, meta["seed"], trained, include_screen=True)
    assert all(rows[h]["role"] == kind for h, kind in meta["training"].items())
    screen = [
        json.loads(line) for line in (prior / "screened" / "qualification.jsonl").read_text().splitlines()
    ]
    pairs = [p for r in screen if r["chosen"] for p in (tuple(r["pair"]), tuple(reversed(r["pair"])))]
    assert len(pairs) == 4
    before, verify, *_ = load_heads(prior / "heads.pt", model.device)
    out.mkdir(parents=True, exist_ok=False)
    run(model, rows, pairs, before, verify, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    from_prior(load_checkpoint(m["commit"], m["packed_snapshot"]), tok, a.prior, a.out)


if __name__ == "__main__":
    main()
