"""Train and hard-test task-relative MAttr groups on natural GF(3) donor states."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from linsys_family_audit import LENGTH, N, P, SEED, trajectory, write
from linsys_family_fit import read_jsonl, tv
from linsys_natural_repairs import decode, equations
from phase0.analysis.mattr import sigmoid_topk

UNITS = ("rhs_token", "rest_of_equation", "incident_answers", "other_answers", "related_equations", "other_context")
H = (1, 4, 8)
GROUPS = len(UNITS)


def membership(a, row):
    touch = a[row] != 0
    groups = torch.full((LENGTH,), 5, dtype=torch.long)
    for j in range(N):
        if j != row and ((a[j] != 0) & touch).any():
            groups[j * 11:(j + 1) * 11] = 4
    groups[row * 11:(row + 1) * 11] = 1
    groups[row * 11 + 9] = 0
    groups[-N:] = torch.where(touch, 2, 3)
    return groups


def prob_satisfied(p, a, b):
    """Differentiable product-marginal probability of a constraint being satisfied."""
    result = p.new_zeros((len(p), N, P))
    result[..., 0] = 1
    unit = torch.zeros_like(result)
    unit[..., 0] = 1
    for j in range(N):
        v = p[:, j, None].expand_as(result)
        q = torch.where(a[..., j, None] == 2, v[..., [0, 2, 1]], v)
        q = torch.where(a[..., j, None] == 0, unit, q)
        result = sum(result.roll(k, dims=-1) * q[..., k, None] for k in range(P))
    return result.gather(2, b[..., None]).squeeze(-1)


def continue_model(model, base, donor, e, mask, horizons):
    x = torch.lerp(base, donor, mask[..., None])
    result = []
    for h in range(1, max(horizons) + 1):
        x = model.step(x, e)
        if h in horizons:
            code, p = decode(model, x, N, P)
            result.append((code, p))
    return result


@torch.no_grad()
def capture(model, task, systems, sign):
    for system in systems:
        bodies = [r for r in system.get("traces", []) if r["branch"] == "rhs_joint"][:2]
        if not bodies:
            continue
        a, b = np.asarray(system["a"]), np.asarray(system["b"])
        g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256((system["id"] + "mask").encode()).digest()[:4], "big"))
        initial = torch.zeros(1, LENGTH, model.config.n_embd)
        initial[:, -N:] = torch.randn(initial[:, -N:].shape, generator=g) * model.config.init_std
        targets = [r["row"] for r in bodies]
        changed = b[None].repeat(len(targets) + 1, axis=0)
        changed[1 + np.arange(len(targets)), targets] = (changed[1 + np.arange(len(targets)), targets] + sign) % P
        states, enc = trajectory(model, task, a[None].repeat(len(changed), 0), changed, initial)
        answer, _ = decode(model, states[-1, 0], N, P)
        if answer.tolist() != system["solution"]:
            continue
        for j, r in enumerate(bodies, 1):
            t, eq = r["t"], r["row"]
            yield dict(id=system["id"], family=system["family"], t=t, row=eq, a=torch.from_numpy(a),
                       b=torch.from_numpy(b), e=enc[0], x=states[t, 0], donor=states[t, j],
                       group=membership(torch.from_numpy(a), eq))


def combine(rows, keys):
    return [torch.stack([r[key] for r in rows]) for key in keys]


def learn(model, samples, out, steps):
    rng = np.random.default_rng(SEED + 909)
    x, donor, e, unit, a, b = combine(samples, ("x", "donor", "e", "group", "a", "b"))
    with torch.no_grad():
        whole = torch.stack([p for _, p in continue_model(model, x, donor, e, torch.ones_like(unit).float(), H[:2])])
        target_semantic = torch.stack([prob_satisfied(p, a, b) for p in whole])
    result = {}
    with (out / "mask_fit.jsonl").open("x", buffering=1) as file:
        for method in ("native", "semantic"):
            ranks = torch.nn.Parameter(torch.zeros(GROUPS))
            opt = torch.optim.Adam([ranks], lr=0.12)
            for i in range(steps):
                pick = rng.choice(len(samples), size=min(6, len(samples)), replace=False)
                budget = int(rng.integers(1, GROUPS))
                scale = sigmoid_topk(ranks, budget)
                output = torch.stack([p for _, p in continue_model(
                    model, x[pick], donor[pick], e[pick], scale[unit[pick]], H[:2]
                )])
                if method == "native":
                    loss = (output - whole[:, pick]).square().mean()
                else:
                    p = torch.stack([prob_satisfied(y, a[pick], b[pick]) for y in output])
                    loss = (p - target_semantic[:, pick]).square().mean()
                loss = loss * 100
                opt.zero_grad()
                loss.backward()
                if not torch.isfinite(ranks.grad).all():
                    raise ValueError("Nonfinite MAttr gradient")
                opt.step()
                write(file, dict(method=method, step=i, budget=budget, loss=float(loss.detach()),
                                 gradient=float(ranks.grad.norm())))
            result[method] = ranks.detach().argsort(descending=True).tolist()
            print("Learned", method, [UNITS[i] for i in result[method]], flush=True)
    return result


@torch.no_grad()
def verify(model, samples, ranks, out):
    rng = np.random.default_rng(SEED + 910)
    summaries = defaultdict(list)
    with (out / "hard_replays.jsonl").open("x", buffering=1) as file:
        for s in samples:
            roles = s["group"]
            arms = {"base": torch.zeros(LENGTH), "full": torch.ones(LENGTH)}
            for name, order in ranks.items():
                for k in (2, 4):
                    selected = torch.isin(roles, torch.tensor(order[:k])).float()
                    arms[f"{name}{k}"] = selected
                    arms[f"{name}{k}_complement"] = 1 - selected
                    for r in range(2):
                        i = rng.choice(LENGTH, size=int(selected.sum()), replace=False)
                        mask = torch.zeros(LENGTH)
                        mask[i] = 1
                        arms[f"{name}{k}_token_null{r}"] = mask
            for k in (2, 4):
                for r in range(3):
                    arms[f"random{k}_{r}"] = torch.isin(roles, torch.from_numpy(rng.choice(GROUPS, size=k, replace=False))).float()
            masks = torch.stack(list(arms.values()))
            for h, (code, p) in zip(H, continue_model(
                model, s["x"][None], s["donor"][None], s["e"][None], masks, H
            ), strict=True):
                flat = p.flatten(1).numpy()
                ref = flat[1] - flat[0]
                effects = flat - flat[:1]
                effect_size = float(tv(ref, np.zeros_like(ref))[0])
                error = tv(effects, ref)
                ok = equations(s["a"], s["b"], code, P)
                signals = {}
                for j, name in enumerate(arms):
                    signals[name] = dict(tokens=int(masks[j].sum()), error=float(error[j]), matching_answer=bool(
                        (code[j] == code[1]).all()), same_row=bool(ok[j, s["row"]] == ok[1, s["row"]]))
                    summaries[h, name].append((effect_size, float(error[j]), bool(ok[j, s["row"]] == ok[1, s["row"]]),
                                               bool(ok[0, s["row"]] != ok[1, s["row"]]), int(masks[j].sum())))
                write(file, dict(id=s["id"], family=s["family"], t=s["t"], row=s["row"], horizon=h,
                                 full_effect=effect_size, arms=signals))
    report = {}
    for (h, name), values in summaries.items():
        a = np.asarray(values)
        keep = a[:, 0] >= .05
        row_change = a[:, 3] == 1
        report.setdefault(str(h), {})[name] = dict(
            n=len(a), substantial=int(keep.sum()), mean_error_points=100 * float(a[:, 1].mean()),
            affected_error_points=100 * float(a[keep, 1].mean()) if keep.any() else None,
            numeric_pass=int((keep & (a[:, 1] <= a[:, 0] / 2)).sum()),
            row_effects=int(row_change.sum()), row_effects_matched=int(a[row_change, 2].sum()),
            mean_tokens=float(a[:, 4].mean()),
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=64)
    a = p.parse_args()
    from loopscape.linsys import LoopedTransformer, task

    a.out.mkdir(parents=True, exist_ok=True)
    model = LoopedTransformer.from_checkpoint(a.checkpoint).requires_grad_(False)
    fitting = list(capture(model, task, read_jsonl(a.fit / "systems.jsonl"), 1))
    ranks = learn(model, fitting, a.out, a.steps)
    (a.out / "frozen_masks.json").write_text(json.dumps(dict(
        ranks=ranks, groups=UNITS, fitting_cases=len(fitting), fitting_systems=len({x["id"] for x in fitting}),
        steps=a.steps,
    ), indent=2) + "\n")
    test = list(capture(model, task, read_jsonl(a.test / "systems.jsonl"), 2))
    results = verify(model, test, ranks, a.out)
    (a.out / "summary.json").write_text(json.dumps(dict(
        test_cases=len(test), test_systems=len({x["id"] for x in test}), results=results,
    ), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
