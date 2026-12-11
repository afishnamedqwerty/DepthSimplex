"""Rank clean-run attention windows before exhaustive signed causal verification."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_blind_events import DEPTH, FRESH, partitions, qualified, score
from inkling_cue_mattr import fork_cache
from phase0.analysis.inkling import budget, load_checkpoint

SPAN = 8
BANDS = ((0, 2), (2, 4), (4, 6))
PROJECTION = 16
SEED = 77539
BATCH = 4
NOMINATIONS = 3


def grid(length):
    return [
        (q0, q1, j, min(j + SPAN, length))
        for q0, q1 in BANDS for j in range(0, length, SPAN)
    ]


def mask_for(windows, length, steps):
    mask = torch.zeros((steps, length), dtype=torch.bool)
    for q0, q1, s0, s1 in windows:
        mask[q0:q1, s0:s1] = True
    return mask


class NaturalRun:
    def __init__(self, model, rows, recipient, basis):
        self.model = model
        self.core = model.model.language_model
        self.dev = model.device
        self.ids = rows[0]["ids"]
        self.mode = recipient // 2
        self.cue = rows[0]["cue"]
        self.rows = rows
        self.recipient = recipient
        self.reference = (recipient, recipient ^ 2, recipient ^ 1)
        x = torch.stack([r["tokens"] for r in rows]).to(self.dev)
        self.length = x.size(1)
        self.native = model(input_ids=x, use_cache=True, logits_to_keep=1).cache
        self.suffix = rows[recipient]["branches"].to(self.dev)
        assert self.suffix.shape == (2, BANDS[-1][1])
        self.positions = grid(self.length)
        self.pad = (-self.length) % SPAN
        self.spans = (self.length + self.pad) // SPAN
        self.projections = [
            layer.self_attn.o_proj.linear.weight.detach().float().T @ basis
            for layer in self.core.layers
        ]

    def clean(self):
        jobs = torch.arange(4).repeat_interleave(2)
        cache = fork_cache(self.native, jobs, self.dev)
        suffix = torch.cat([r["branches"] for r in self.rows]).to(self.dev)
        z = self.model(input_ids=suffix, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        return qualified(z, self.ids).tolist()

    def run(self, jobs, capture=False):
        """Jobs are pairs of a prefix/query mask and a natural donor role index."""
        origin = torch.full((2 * len(jobs),), self.recipient, dtype=torch.long)
        forks = fork_cache(self.native, origin, self.dev)
        edit = torch.stack([mask for mask, _ in jobs]).to(self.dev).repeat_interleave(2, 0)
        active_edit = bool(edit.any())
        role = torch.tensor([i for _, i in jobs], device=self.dev).repeat_interleave(2)
        gates = {}
        n = len(origin)
        evidence = {}
        calls = set()

        def gate_hook(i, module, args, output):
            gates[i] = output.float().sigmoid()

        def inspect(i, module, args, kwargs, result):
            slot = i + kwargs.get("cache_offset", 0)
            if slot in calls:
                raise RuntimeError("Cache layer was visited more than once")
            calls.add(slot)
            past = self.native.layers[slot].values
            active = forks.layers[slot].values
            donor = past[list(self.reference)]
            weights = result[1]
            if active.shape[-2] != weights.shape[-1] or past.shape[-2] != self.length:
                raise RuntimeError("Expected full cached prefix and eager query probabilities")
            gate = gates[i]
            groups = module.num_key_value_groups
            if capture:
                # This detector has no access to the audit mask, edited output,
                # cue index or answer. Render a natural value contrast at each
                # actual clean query, using the recipient's weights and gate.
                delta = repeat_kv((donor[1:2].float() - donor[0:1].float()), groups)[0]
                d = torch.nn.functional.pad(delta, (0, 0, 0, self.pad))
                d = d.unflatten(1, (self.spans, SPAN))
                a = torch.nn.functional.pad(weights[..., :self.length].float(), (0, self.pad))
                a = a.unflatten(-1, (self.spans, SPAN))
                raw = torch.einsum("bhqsp,hspd->bqshd", a, d).flatten(-2)
                projected = (raw * gate[:, :, None]) @ self.projections[i]
                evidence[slot] = dict(
                    write=projected.float().square().sum(-1).mean(0).cpu(),
                    attention=a.sum(-1).mean((0, 1)).cpu(),
                    cache=d.float().square().sum((0, 2, 3)).cpu(),
                )
                return
            selected = donor[role]
            delta = repeat_kv(selected.float() - active[:, :, :self.length].float(), groups)
            # Independently perform the value interchange in the native eager
            # kernel. Each audit job can select different source spans at each
            # query token. Existing K/Q and other writes evolve normally.
            if active_edit:
                copies = repeat_kv(active, groups)
                hybrid = (
                    copies[:, :, None].float() + torch.nn.functional.pad(
                        delta[:, :, None] * edit[:, None, :, :, None], (0, 0, 0, active.size(-2) - self.length)
                    )
                ).to(copies)
                # All unedited queries bypass this recomputation and retain the
                # native write exactly. Edited queries use the same head sum.
                heads = (weights.unsqueeze(-2) @ hybrid).squeeze(-2).transpose(1, 2).flatten(2)
                write = module.o_proj.linear((heads.float() * gate).to(heads))
                return torch.where(edit.any(-1)[..., None], write, result[0]), weights

        with ExitStack() as hooks:
            for i, layer in enumerate(self.core.layers):
                attention = layer.self_attn
                hooks.callback(
                    attention.o_proj.gate_proj.register_forward_hook(partial(gate_hook, i)).remove
                )
                hooks.callback(
                    attention.register_forward_hook(partial(inspect, i), with_kwargs=True).remove
                )
            z = self.model(input_ids=self.suffix.repeat(len(jobs), 1), cache=forks,
                           use_cache=True, logits_to_keep=1).logits[:, -1].float()
        if len(calls) != len(self.native.layers):
            raise RuntimeError("Missed a native attention reader")
        assert z.shape[0] == n
        out = {k: v.reshape(-1, 2).tolist() for k, v in score(z, self.ids).items()}
        return [dict(zip(out, v, strict=True)) for v in zip(*out.values(), strict=True)], evidence

    def nominations(self):
        _, layers = self.run([(mask_for([], self.length, self.suffix.size(1)), 0)], capture=True)
        stack = {k: torch.stack([layer[k] for layer in layers.values()]) for k in ("write", "cache", "attention")}
        candidates = []
        for q0, q1, j, _ in self.positions:
            idx = j // SPAN
            candidates.append(dict(
                write=float(stack["write"][:, q0:q1, idx].mean().sqrt()),
                attention=float(stack["attention"][:, q0:q1, idx].mean()),
                cache=float(stack["cache"][:, idx].mean().sqrt()),
            ))
        return candidates, {
            k: sorted(range(len(candidates)), key=lambda j: (-candidates[j][k], j))
            for k in ("write", "attention", "cache")
        }

    def audit(self, masks, donor):
        empty = mask_for([], self.length, self.suffix.size(1))
        all_jobs = [(empty, 0), *((m, donor) for m in masks), (empty, 0)]
        if len(masks) < BATCH:
            all_jobs[1:1] = [(empty, 0)] * (BATCH - len(masks))
        result, _ = self.run(all_jobs)
        if result[0] != result[-1]:
            raise RuntimeError("In-batch duplicate identity failed")
        return result[-1 - len(masks):-1], result[0]


def rows_for_group(tok, limit, offset):
    selected = [g for g in partitions(tok) if g[0] == "test"]
    return selected[offset:offset + limit]


@torch.no_grad()
def collect(model, rows, out):
    cfg = model.model.language_model.config
    gen = torch.Generator().manual_seed(SEED)
    basis = torch.randn((cfg.hidden_size, PROJECTION), generator=gen).to(model.device) / PROJECTION ** 0.5
    with (
        (out / "nominations.jsonl").open("x", buffering=1) as pre,
        (out / "interventions.jsonl").open("x", buffering=1) as audit,
        budget(model, DEPTH),
    ):
        for _, g, variants in rows:
            # Balance the two recipient directions without selecting on the audited effects.
            run = NaturalRun(model, variants, 2 * (g % 2), basis)
            clean = run.clean()
            if not all(clean):
                pre.write(json.dumps(dict(group=g, clean=clean, qualified=False)) + "\n")
                continue
            scores, orders = run.nominations()
            prefix = run.rows[run.recipient]["tokens"]
            donor = run.rows[run.reference[1]]["tokens"]
            joined = [bool(torch.equal(prefix[s0:s1], donor[s0:s1])) for _, _, s0, s1 in run.positions]
            pre.write(json.dumps(dict(
                group=g, mode=run.mode, ids=run.ids, cue_for_audit=run.cue, windows=run.positions, clean=clean,
                qualified=True, scores=scores, orders=orders, same_literal=joined,
            ), allow_nan=False) + "\n")
            pre.flush()
            # Evaluate all windows regardless of which observer nominated them.
            masks = [mask_for([w], run.length, run.suffix.size(1)) for w in run.positions]
            for start in range(0, len(masks), BATCH):
                these = masks[start:start + BATCH]
                opposite, baseline = run.audit(these, 1)
                sham, sham_base = run.audit(these, 2)
                for j, (a, b) in enumerate(zip(opposite, sham, strict=True), start=start):
                    audit.write(json.dumps(dict(
                        group=g, kind="window", index=j, opposite=a, baseline=baseline,
                        sham=b, sham_baseline=sham_base,
                    ), allow_nan=False) + "\n")
            random = torch.randperm(len(masks), generator=gen)[:NOMINATIONS].tolist()
            choices = {"whole": list(range(len(masks))), "random": random}
            choices.update({k: v[:NOMINATIONS] for k, v in orders.items()})
            items = list(choices.items())
            for j in range(0, len(items), BATCH):
                these = items[j:j + BATCH]
                joint = [mask_for([run.positions[i] for i in ids], run.length, run.suffix.size(1)) for _, ids in these]
                results, clean = run.audit(joint, 1)
                for (name, ids), q in zip(these, results, strict=True):
                    audit.write(json.dumps(dict(
                        group=g, kind="joint", method=name, windows=ids, opposite=q, baseline=clean,
                    ), allow_nan=False) + "\n")
            print("Nominated and exhaustively audited native windows", g, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=6, choices=range(1, len(FRESH) + 1))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(manifest["packed_snapshot"])
    rows = rows_for_group(tokenizer, a.limit, a.offset)
    if not rows:
        p.error("Select at least one group")
    (a.out / "settings.json").write_text(json.dumps(dict(
        checkpoint=manifest["commit"], groups=[g for _, g, _ in rows], bands=BANDS, depth=DEPTH,
        span=SPAN, top_k=NOMINATIONS, projection=PROJECTION, seed=SEED,
    ), indent=2) + "\n")
    model = load_checkpoint(manifest["commit"], manifest["packed_snapshot"])
    collect(model, rows, a.out)


if __name__ == "__main__":
    main()
