"""Fit target-specific nested masks on actual gated reads and test hard held-out restorations."""

import argparse
import json
from pathlib import Path

import torch

from inkling_context_forks import cache_layers, pack_bank, positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import bank_at, independent_pairs
from inkling_reconstruct_score import fit_semantic_reads, structured_read_features
from inkling_transition import simplex
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader
from phase0.analysis.inkling import budget
from phase0.analysis.mattr import sigmoid_topk

GOALS = ("evidence", "posterior", "native")


class Restoration:
    def __init__(self, reader, depth, fit, labels):
        self.reader = reader
        self.fit = [[tuple(a.to(reader.model.device) for a in h) for h in q] for q in fit]
        self.labels = tuple(x.to(reader.model.device) for x in labels)
        self.device = reader.model.device
        self.slots = tuple(i for p in range(3, depth + 1) for i in cache_layers(reader.core.config, p))
        self.size = len(self.slots)

    @torch.no_grad()
    def setup(self, row, donor):
        sources = []
        for r in (row, donor):
            _, _, cache = read_forward(self.reader.model, r["tokens"][None], use_cache=True)
            sources.append(bank_at(cache, r, self.slots))
            if r is row:
                start = cache
        return start, sources

    def run(self, row, start, source, masks, first, second, *, grad=False, clean=False, stage2=True):
        n = len(first)
        choices = [row["ids"][i] for i in first]
        x1 = torch.tensor(choices, device=self.device)[:, None]
        x2 = torch.tensor([row["ids"][i] for i in second], device=self.device)[:, None]
        cache = fork_cache(start, torch.zeros(n, dtype=torch.long), self.device)
        payload = None if clean else pack_bank((source,), [0] * n, repeats=1)
        h1, _, c, used = self.reader.forward(
            x1,
            cache,
            positions(row),
            source=payload,
            alpha=masks,
            grad_capture=grad,
            capture=True,
        )
        feature = structured_read_features(used["used"].to(self.device), "early")
        evidence = feature @ self.labels[0] + self.labels[1]
        anchor = simplex(evidence[:, :3])
        symbols = simplex(evidence[:, 3:].unflatten(-1, (3, 3))).flatten(1)
        results = {"evidence": torch.cat((anchor, symbols), dim=1)}
        for j, tag in enumerate(("posterior", "posterior_check")):
            fit = self.fit[j][0]
            results[tag] = simplex(h1[:, -2:].flatten(1).float() @ fit[0] + fit[1])
        if stage2:
            _, logits, _, _ = self.reader.forward(
                x2,
                c,
                positions(row),
                source=payload,
                alpha=masks,
                capture=False,
            )
            results["native"] = logits[:, row["ids"]].softmax(-1)
        return results


def learn(sim, rows, train, steps):
    prepared = {}
    out = {}
    diagnostics = []
    for objective in GOALS:
        weights = torch.nn.Parameter(torch.zeros(sim.size, device=sim.device))
        optimizer = torch.optim.Adam([weights], lr=0.15)
        for t in range(steps):
            a, b = train[t % len(train)]
            key = (a, b)
            if key not in prepared:
                prepared[key] = sim.setup(rows[a], rows[b])
            cache, sources = prepared[key]
            first = [(t + t // len(train)) % 3]
            second = [(first[0] + 1 + t % 2) % 3]
            later = objective == "native"
            with torch.no_grad():
                target = sim.run(rows[a], cache, sources[0], None, first, second, clean=True, stage2=later)[
                    objective
                ]
            k = (2, 4, max(5, sim.size // 3))[t % 3]
            soft = sigmoid_topk(weights, k)
            current = sim.run(rows[a], cache, sources[1], soft, first, second, grad=True, stage2=later)[
                objective
            ]
            loss = ((current - target) / (0.05 if objective != "evidence" else 0.1)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if weights.grad is None or not torch.isfinite(weights.grad).all():
                raise RuntimeError(f"Non-finite mask gradient for {objective}")
            optimizer.step()
            diagnostics.append(
                dict(
                    obj=objective,
                    step=t,
                    k=k,
                    a=a,
                    b=b,
                    loss=float(loss.detach()),
                    grad=float(weights.grad.norm()),
                )
            )
            if (t + 1) % 4 == 0:
                print("Read MAttr", objective, t + 1, steps, flush=True)
        out[objective] = weights.detach().cpu().argsort(descending=True)
    return out, diagnostics


@torch.no_grad()
def evaluate(sim, rows, pairs, order, k):
    gen = torch.Generator().manual_seed(128)
    names = [
        "identity",
        "donor",
        *GOALS,
        "native_complement",
        "neighbor",
        "random0",
        "random1",
        "identity_repeat",
    ]
    masks = torch.zeros(len(names), sim.size)
    masks[0] = masks[-1] = 1
    for i, objective in enumerate(GOALS, 2):
        masks[i, order[objective][:k]] = 1
    masks[5] = 1 - masks[4]
    neigh = [int(x) + 1 if (int(x) + 1) % 12 else int(x) - 1 for x in order["native"][:k]]
    occupied = list(dict.fromkeys(neigh))
    for x in range(sim.size):
        if len(occupied) == k:
            break
        if x not in occupied:
            occupied.append(x)
    masks[6, occupied] = 1
    for index in (7, 8):
        masks[index, torch.randperm(sim.size, generator=gen)[:k]] = 1
    all_rows = []
    for a, b in pairs:
        cache, sources = sim.setup(rows[a], rows[b])
        first = [0, 1, 2] * len(names)
        second = [1, 2, 0] * len(names)
        r = sim.run(rows[a], cache, sources[1], masks.repeat_interleave(3, 0).to(sim.device), first, second)
        r = {name: x.reshape(len(names), 3, -1).cpu() for name, x in r.items()}
        for x in r.values():
            torch.testing.assert_close(x[0], x[-1], atol=1e-6, rtol=0)
        y = {name: {obj: x[i].tolist() for obj, x in r.items()} for i, name in enumerate(names)}
        all_rows.append(dict(recipient=a, donor=b, measurements=y))
        print("Held-out hard restorations", a, b, flush=True)
    return all_rows


def summarize(rows):
    scores = {}
    for tag in rows[0]["measurements"]:
        scores[tag] = {}
        for x in (*GOALS, "posterior_check"):
            delta = [
                torch.tensor(r["measurements"][tag][x]) - torch.tensor(r["measurements"]["identity"][x])
                for r in rows
            ]
            d = torch.stack(delta)
            if x == "evidence":
                d = d.reshape(-1, 4, 3)
            scores[tag][x] = float(d.abs().sum(-1).mean() / 2)
    return scores


@torch.no_grad()
def complement_test(sim, rows, pairs, order):
    # Select before opening the held-out replays. The last block is outside the causal oracle window.
    unit = next(int(j) for j in order["evidence"] if j < sim.size - sim.reader.block)
    slot = sim.slots[unit]
    names = ("whole", "projected", "complement", "identity", "identity_repeat")
    masks = torch.zeros(sim.size, device=sim.device)
    travel = []
    for a, b in pairs:
        row = rows[a]
        start, sources = sim.setup(row, rows[b])
        cache = fork_cache(start, torch.zeros(15, dtype=torch.long), sim.device)
        x1 = torch.tensor(row["ids"], device=sim.device).repeat(len(names))[:, None]
        x2 = torch.tensor([row["ids"][k] for k in (1, 2, 0)], device=sim.device).repeat(len(names))[:, None]
        payload = {(slot, "values"): sources[1][slot, "values"].expand(len(x1), -1, -1, -1).contiguous()}
        modes = torch.tensor([0, 1, 2, 3, 3], device=sim.device).repeat_interleave(3)
        h1, z1, mid, use = sim.reader.forward(
            x1, cache, positions(row), source=payload, alpha=masks, edit_modes=modes
        )
        h2, z2, _, _ = sim.reader.forward(x2, mid, positions(row), capture=False)
        targets = {}
        for j, (h, z) in enumerate(((h1, z1), (h2, z2))):
            q = sim.fit[1][j]
            targets[f"p{j + 1}"] = z[:, row["ids"]].softmax(-1)
            targets[f"q{j + 1}"] = simplex(h[:, -2:].flatten(1).float() @ q[0] + q[1])
        targets = {k: v.cpu().reshape(5, 3, -1) for k, v in targets.items()}
        for v in targets.values():
            torch.testing.assert_close(v[3], v[4], atol=1e-6, rtol=0)
        physical = use["edit_norms"].reshape(5, 3, 2)
        travel.append(
            dict(
                recipient=a,
                donor=b,
                unit=unit,
                norms=physical.tolist(),
                measures={k: ((v - v[3]).abs().sum(-1) / 2).tolist() for k, v in targets.items()},
            )
        )
        print("State-preserving read complement", a, b, "site", unit, flush=True)
    norms = torch.tensor([x["norms"] for x in travel]).mean((0, 2))
    means = {
        k: torch.tensor([x["measures"][k] for x in travel]).mean((0, 2)).tolist()
        for k in travel[0]["measures"]
    }
    return dict(arms=names, norms=norms.tolist(), mean_tv=means, cases=travel)


def local_response(sim, row, donor, order, k):
    """Compare a projected native/semantic Jacobian with actual finite replays."""
    cache, sources = sim.setup(row, donor)

    def read(alpha):
        outcome = sim.run(row, cache, sources[1], alpha, (1,), (2,))
        return torch.cat((outcome["posterior_check"][0], outcome["native"][0]))

    center = torch.full((sim.size,), 0.5, device=sim.device, requires_grad=True)
    value = read(center)
    jacobian = torch.stack(
        [torch.autograd.grad(y, center, retain_graph=i < len(value) - 1)[0] for i, y in enumerate(value)]
    )
    estimates = {}
    with torch.no_grad():
        for key in ("native", "evidence"):
            direction = torch.zeros_like(center)
            direction[order[key][:k]] = 1
            target = jacobian @ direction
            finite = {}
            for scale in (0.05, 0.5):
                a, b = read(center + scale * direction), read(center - scale * direction)
                finite[str(scale)] = ((a - b) / (2 * scale)).cpu().tolist()
            estimates[key] = dict(derivative=target.cpu().tolist(), finite=finite)
    return dict(
        recipient=str(row["history"]), donor=str(donor["history"]), first="B", second="C", estimates=estimates
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--jacobian-only", action="store_true")
    a = p.parse_args()
    model, rows, _, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    plan = json.loads(Path("results/inkling_reassess/plan.json").read_text())
    pair = list(independent_pairs(plan, False))
    train = [(x, y) for s, x, y in pair if s == "fit"]
    test = [(x, y) for s, x, y in pair if s == "anchors"]
    reader = EvidenceReader(model)
    for depth in a.depths:
        path = a.out / f"depth{depth}"
        cal = torch.load(path / "calibration.pt", weights_only=True)
        label = fit_semantic_reads(cal, 1, "early")
        fit = torch.load(path / "posterior_heads.pt", weights_only=True)
        with budget(model, depth):
            sim = Restoration(reader, depth, fit, label)
            if a.jacobian_only:
                settings = json.loads((path / "mask_fit.json").read_text())
                a0, b0 = test[0]
                result = local_response(sim, rows[a0], rows[b0], settings["order"], settings["k"])
                (path / "jacobian.json").write_text(json.dumps(result, indent=2) + "\n")
                continue
            order, steps = learn(sim, rows, train, a.steps)
            k = 3 if depth == 3 else 6
            (path / "mask_fit.json").write_text(
                json.dumps(dict(order={x: v.tolist() for x, v in order.items()}, steps=steps, k=k), indent=2)
                + "\n"
            )
            result = evaluate(sim, rows, test, order, k)
            complement = complement_test(sim, rows, test, order)
        (path / "mask_replays.json").write_text(
            json.dumps(
                dict(
                    cases=result,
                    scores=summarize(result),
                    state_complement=complement,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
