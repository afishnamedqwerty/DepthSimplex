"""Replay independently verified state interventions with common future evidence."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import cache_units, fork_cache
from inkling_mode_bit import write
from inkling_transition_cases import arithmetic_cases, mess3_cases, paired, semantic_follow
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk

DEPTH = 7
EDIT_ARMS = ("identity", "natural", "projected", "set", "null", "same")


def probe(x, y, penalty):
    """Fit a centered ridge in the sample dual, preserving the state coordinates."""
    x, y = x.float(), y.float()
    center = x.mean(0)
    xc = x - center
    gram = xc @ xc.T
    system = gram + penalty * gram.diag().mean().clamp_min(1e-8) * torch.eye(len(x))
    w = xc.T @ torch.linalg.solve(system, y - y.mean(0))
    return w, y.mean(0) - center @ w


def simplex(z):
    z = z.clamp_min(1e-8)
    return z / z.sum(-1, keepdim=True)


def flatten(values):
    return torch.cat([v.reshape(len(v), -1).float() for v in values], dim=1)


def make_basis(w):
    u, s, _ = torch.linalg.svd(w, full_matrices=False)
    return u[:, s > s.max() * 1e-4]


@torch.no_grad()
def prefill(model, rows, span, size):
    bins = defaultdict(list)
    for row in rows:
        bins[len(row["prefix"])].append(row)
    for values in bins.values():
        for i in range(0, len(values), size):
            chunk = values[i : i + size]
            x = torch.stack([r["prefix"] for r in chunk]).to(model.device)
            out = model(input_ids=x, use_cache=True, logits_to_keep=1)
            native = fork_cache(out.cache, torch.arange(len(chunk)), "cpu")
            vectors = flatten([l.values[:, :, -span:] for l in native.layers])
            for j, (row, v) in enumerate(zip(chunk, vectors, strict=True)):
                row.update(cache=native, index=j, x=v, pre=out.logits[j, -1, row["ids"]].float().cpu())
            print("Prefill", [(r["name"], r["role"]) for r in chunk], flush=True)


def layer_slices(example, span):
    sizes = [l.values[0, :, -span:].numel() for l in example["cache"].layers]
    edges = [0, *torch.tensor(sizes).cumsum(0).tolist()]
    return tuple(slice(a, b) for a, b in zip(edges, edges[1:]))


def edits(a, b, same, basis, design):
    difference = b["x"] - a["x"]
    projected = basis @ (basis.T @ difference)
    null = difference - projected
    null *= projected.norm() / null.norm().clamp_min(1e-8)
    weight = design[0]
    target = b["truth"] - (a["x"] @ weight + design[1])
    correction = torch.linalg.pinv(weight.T @ basis, rtol=0.002) @ target
    setter = basis @ correction
    setter *= (difference.norm() / setter.norm().clamp_min(1e-8)).clamp_max(1)
    return dict(
        identity=torch.zeros_like(difference),
        natural=difference,
        projected=projected,
        set=setter,
        null=null,
        same=same["x"] - a["x"],
    )


def architecture(model):
    config = model.model.language_model.config
    end = config.loop_layer_index_end
    return model.model.language_model, (end - config.n_layers_per_attn_res_block - 1, end - 1)


class Replay:
    def __init__(self, model, example, span):
        self.model, self.span = model, span
        self.dev = model.device
        self.names, self.by_layer = cache_units(model.model.language_model.config)
        self.slices = layer_slices(example, span)
        self.core, self.block_ends = architecture(model)

    def branch(self, row, delta, restore, numbers, *, capture=False, logit_steps=1):
        """Apply an actual BF16 value edit with all recipient keys and other positions preserved."""
        count = len(delta)
        host = row["cache"]
        bs = len(numbers)
        inputs = torch.stack([row["suffix"][j] for j in numbers]).repeat(count, 1).to(self.dev)
        cache = fork_cache(host, torch.full((count * bs,), row["index"]), self.dev)
        cached = []
        for l, unit, segment in zip(cache.layers, self.by_layer, self.slices, strict=True):
            original = l.values
            v = original[:, :, -self.span :]
            patch = delta[:, segment].reshape(count, *v.shape[1:]).repeat_interleave(bs, dim=0)
            mix = (1 - restore[:, unit]).repeat_interleave(bs).reshape(-1, 1, 1, 1)
            mixed = (v.float() + mix * patch).to(v)
            l.values = torch.cat([original[:, :, : -self.span], mixed], 2)
            if capture:
                cached.append(mixed.detach()[::bs].cpu())
        layer_states = []
        with ExitStack() as hooks:
            if capture:
                for i in self.block_ends:
                    hook = self.core.layers[i].register_forward_hook(
                        lambda _, args, o: layer_states.append(o.detach())
                    )
                    hooks.callback(hook.remove)
            result = self.model(input_ids=inputs, cache=cache, use_cache=True, logits_to_keep=logit_steps)
        z = result.logits.float()
        shape = (count, bs, logit_steps)
        return (
            z[..., row["ids"]].reshape(*shape, -1).softmax(-1),
            z.softmax(-1)[..., row["ids"]].sum(-1).reshape(*shape),
            z.argmax(-1).reshape(*shape),
            torch.cat(layer_states[-2:], dim=-1)[:, -logit_steps:].reshape(count, bs, logit_steps, -1).cpu()
            if capture
            else None,
            flatten(cached) if capture else None,
        )

    def fork(self, row, delta, restore, *, capture=True):
        bins = defaultdict(list)
        for j, t in enumerate(row["suffix"]):
            bins[len(t)].append(j)
        results = {}
        for nums in bins.values():
            outcome = self.branch(
                row, delta, restore, nums, capture=capture, logit_steps=2 if "updated" in row else 1
            )
            for i, j in enumerate(nums):
                results[j] = [a[:, i] for a in outcome[:4]]
            x = outcome[4]
        return [
            torch.stack([v[i] for _, v in sorted(results.items())], 1).detach().cpu() for i in range(4)
        ] + [x]

    def grouped_contribution(self, change, verify):
        w, _ = verify
        values = torch.zeros(len(self.names), w.shape[1])
        for unit, s in zip(self.by_layer, self.slices, strict=True):
            values[unit] += change[s] @ w[s]
        return values


def choose_control(a, b, rows, task):
    pool = [r for r in rows if r["role"] == a["role"] and r["name"] != a["name"]]
    if task == "arithmetic":
        choices = [r for r in pool if r["value"] == a["value"]]
        candidates = [r for r in pool if r["value"] == b["value"] and r["name"] != b["name"]]
    else:
        choices = [r for r in pool if r["cue"] == a["cue"] and r["name"] != b["name"]]
        choices.sort(key=lambda r: (r["truth"] - a["truth"]).abs().sum().item())
        choices = choices[:1]
        candidates = [r for r in pool if r["cue"] == a["cue"] and r["name"] != b["name"]]
        candidates.sort(key=lambda r: (r["truth"] - b["truth"]).abs().sum().item())
        candidates = candidates[:1]
    return (choices[0] if choices else a, candidates[0] if candidates else b)


def batch_edits(sim, a, arms):
    delta = torch.stack([v for _, v, _ in arms]).to(sim.dev)
    restore = torch.stack([m for _, _, m in arms]).to(sim.dev)
    return sim.fork(a, delta, restore)


def record(sim, task, a, donor, split, arms, pack, verify, design, post, sink, extra=None):
    p, mass, argmax, states, actual = pack
    base = a["x"] @ verify[0] + verify[1]
    for j, (arm, _, mask) in enumerate(arms):
        estimate = simplex(actual[j] @ verify[0] + verify[1])
        prediction, posterior = semantic_follow(task, estimate, a)
        prior, prior_post = semantic_follow(task, simplex(base), a)
        native = p[j].squeeze(1) if task == "arithmetic" else p[j]
        oracle_states = states[j]
        record = dict(
            recipient=a["name"],
            donor=donor["name"],
            split=split,
            arm=arm,
            estimate=estimate.tolist(),
            design_estimate=simplex(actual[j] @ design[0] + design[1]).tolist(),
            base_estimate=simplex(base).tolist(),
            state=a["truth"].tolist(),
            target=donor["truth"].tolist(),
            native=native.tolist(),
            clean=p[0].squeeze(1).tolist() if task == "arithmetic" else p[0].tolist(),
            argmax=argmax[j].tolist(),
            mass=mass[j].tolist(),
            ids=a["ids"],
            mask=mask.tolist(),
            goals=a["goals"].tolist(),
            donor_goals=donor["goals"].tolist(),
            oracle=prediction.tolist(),
            oracle_clean=prior.tolist(),
            contributions=sim.grouped_contribution(actual[j] - a["x"], verify).tolist(),
            raw_base=base.tolist(),
            edit_norm=float((actual[j] - a["x"]).norm()),
            design_pre=a["pre"].softmax(0).tolist(),
            donor_pre=donor["pre"].softmax(0).tolist(),
        )
        if task == "mess3":
            record.update(
                decoded_post=simplex(oracle_states.float() @ post[0] + post[1]).tolist(),
                expected_post=donor["updated"].tolist(),
                clean_post=a["updated"].tolist(),
                analytic_post=posterior.tolist(),
                analytic_clean_post=prior_post.tolist(),
            )
        if extra:
            record.update(extra)
        write(sink, record)


def fit_mask(sim, train, target_arm, steps, path):
    score = torch.nn.Parameter(torch.zeros(len(sim.names), device=sim.dev))
    opt = torch.optim.Adam([score], lr=0.12)
    with path.open("x", buffering=1) as sink:
        for i in range(steps):
            case = train[i % len(train)]
            a, vect, base = case["row"], case["edit"][target_arm], case["base"]
            choices = 2 if len(a["suffix"]) == 6 else 3
            branch = (i // len(train) + i) % choices
            k = (2, 4, 8)[i % 3]
            m = sigmoid_topk(score, k)
            delta = torch.stack((torch.zeros_like(vect), vect)).to(sim.dev)
            restore = torch.stack((torch.zeros_like(m), m))
            p, *_ = sim.branch(a, delta, restore, [branch], logit_steps=base.shape[1])
            loss = (p[1, 0] - p[0, 0].detach()).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert score.grad is not None and torch.isfinite(score.grad).all()
            opt.step()
            write(
                sink,
                dict(
                    step=i,
                    recipient=a["name"],
                    branch=branch,
                    k=k,
                    loss=float(loss.detach()),
                    gradient=float(score.grad.norm()),
                ),
            )
            if i % 4 == 3:
                print("MAttr restoration", i + 1, steps, flush=True)
    return score.detach().cpu().argsort(descending=True)


def fit_post(sim, verify_rows):
    states, targets = [], []
    zeros = torch.zeros(1, len(sim.names), device=sim.dev)
    for a in verify_rows:
        ids = range(3)
        _, _, _, v, _ = sim.branch(
            a, torch.zeros(1, len(a["x"]), device=sim.dev), zeros, ids, capture=True, logit_steps=2
        )
        states.append(v[0].flatten(0, 1))
        targets.append(a["updated"].flatten(0, 1))
    return probe(torch.cat(states), torch.cat(targets), 0.25)


def run(model, tok, task, out, seed, steps, cap, checkpoint, *, questions=None, span=None):
    options = questions or {}
    rows = list((arithmetic_cases if task == "arithmetic" else mess3_cases)(tok, seed, **options))
    span = span or (3 if task == "arithmetic" else 1)
    if span > min(r["prefix"].numel() for r in rows):
        raise ValueError("Intervention span exceeds the cached prefix")
    if task == "arithmetic":
        tail = rows[0]["prefix"][-span:]
        if any(not torch.equal(tail, r["prefix"][-span:]) for r in rows):
            raise ValueError("The arithmetic edit spans differing literal tokens")
    with budget(model, DEPTH):
        prefill(model, rows, span, 8)
        sim = Replay(model, rows[0], span)
        cohorts = {k: [r for r in rows if r["role"] == k] for k in ("design", "verify", "effects", "test")}

        def readout(cohort, penalty):
            return probe(
                torch.stack([r["x"] for r in cohort]), torch.stack([r["truth"] for r in cohort]), penalty
            )

        design = readout(cohorts["design"], 0.12)
        verify = readout(cohorts["verify"], 0.3)
        basis = make_basis(design[0])
        with torch.no_grad():
            posterior = fit_post(sim, cohorts["verify"]) if task == "mess3" else None
        plan = list(paired(rows, task))
        zero = torch.zeros(len(sim.names))
        available = defaultdict(list)
        (out / "settings.json").write_text(
            json.dumps(
                dict(
                    task=task,
                    depth=DEPTH,
                    checkpoint=checkpoint,
                    seed=seed,
                    units=sim.names,
                    basis_dimension=basis.shape[-1],
                    span=span,
                    questions=questions,
                    split={k: [r["name"] for r in v] for k, v in cohorts.items()},
                    planned_pairs=[(s, a["name"], b["name"]) for s, a, b in plan],
                ),
                indent=2,
            )
            + "\n"
        )
        with torch.no_grad(), (out / "replays.jsonl").open("x", buffering=1) as sink:
            for split, a, b in plan:
                if len(available[split]) >= cap:
                    continue
                same, alt = choose_control(a, b, rows, task)
                v = edits(a, b, same, basis, design)
                arm = [(k, v[k], zero) for k in EDIT_ARMS]
                arm += [
                    ("alternate", edits(a, alt, same, basis, design)["set"], zero),
                    ("repeat", v["identity"], zero),
                ]
                pack = batch_edits(sim, a, arm)
                p, mass, top, _, _ = pack
                torch.testing.assert_close(p[0], p[-1], rtol=0, atol=1e-6)
                torch.testing.assert_close(mass[0], mass[-1], rtol=0, atol=1e-6)
                torch.testing.assert_close(top[0], top[-1], rtol=0, atol=0)
                record(
                    sim,
                    task,
                    a,
                    b,
                    split,
                    arm,
                    pack,
                    verify,
                    design,
                    posterior,
                    sink,
                    dict(
                        same=same["name"],
                        same_target=same["truth"].tolist(),
                        alternate=alt["name"],
                        alternate_target=alt["truth"].tolist(),
                        identity_drift=float((p[0] - p[-1]).abs().max()),
                        identity_mass_drift=float((mass[0] - mass[-1]).abs().max()),
                        **({"alternate_post": alt["updated"].tolist()} if task == "mess3" else {}),
                    ),
                )
                available[split].append(dict(row=a, donor=b, edit=v, base=p[0], p=p))
                print(task, "replay", split, a["name"], b["name"], flush=True)
        candidates = available["effects"]
        if not candidates:
            return
        # The dense edit is chosen using only the effects cohort. Hard test masks never inform ranking.
        fidelity = {}
        for arm in ("set", "projected", "natural"):
            j = EDIT_ARMS.index(arm)
            fidelity[arm] = float(
                torch.stack([(r["p"][j] - r["base"]).abs().mean() for r in candidates]).mean()
            )
        arm = next(
            (a for a in ("set", "projected", "natural") if fidelity[a] >= 0.025),
            max(fidelity, key=fidelity.get),
        )
        order = fit_mask(sim, candidates, arm, steps, out / "mask_fit.jsonl")
        (out / "mask.json").write_text(
            json.dumps(
                dict(
                    arm=arm,
                    mean_dense_effect=fidelity,
                    indices=order.tolist(),
                    units=[sim.names[i] for i in order],
                ),
                indent=2,
            )
            + "\n"
        )
        rng = torch.Generator().manual_seed(9181)
        with torch.no_grad(), (out / "masks.jsonl").open("x", buffering=1) as sink:
            k = 4
            selected = torch.zeros_like(zero)
            selected[order[:k]] = 1
            matched = torch.zeros_like(zero)
            matched[torch.randperm(len(zero), generator=rng)[:k]] = 1
            for item in available["effects"] + available["test"]:
                a, b = item["row"], item["donor"]
                vector = item["edit"][arm]
                controls = [
                    ("identity", item["edit"]["identity"], zero),
                    ("dense", vector, zero),
                    ("selected4", vector, selected),
                    ("random4", vector, matched),
                    ("complement4", vector, 1 - selected),
                    ("full", vector, 1 - zero),
                ]
                data = batch_edits(sim, a, controls)
                torch.testing.assert_close(data[0][0], data[0][-1], rtol=0, atol=1e-6)
                record(
                    sim,
                    task,
                    a,
                    b,
                    a["role"],
                    controls,
                    data,
                    verify,
                    design,
                    posterior,
                    sink,
                    dict(dense_edit=arm),
                )
                print(task, "held mask", a["role"], a["name"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("task", choices=("arithmetic", "mess3"))
    p.add_argument("--seed", type=int, default=8412)
    p.add_argument("--steps", type=int, default=9)
    p.add_argument("--cap", type=int, default=8)
    a = p.parse_args()
    if a.cap < 2 or a.steps < 1:
        p.error("Require at least two directed replays and one mask step")
    m = json.loads(a.manifest.read_text())
    tokenizer = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    a.out.mkdir(parents=True, exist_ok=False)
    run(
        load_checkpoint(m["commit"], m["packed_snapshot"]),
        tokenizer,
        a.task,
        a.out,
        a.seed,
        a.steps,
        a.cap,
        m["commit"],
    )


if __name__ == "__main__":
    main()
