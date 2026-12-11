"""Precommit two-event counterfactual rollouts on fresh native GF(3) trajectories."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from linsys_family_audit import LENGTH, N, P, SEED, WINDOW, packed_state, public_features, support, trajectory, write
from linsys_family_fit import FORECASTERS, PROB, event_scores, read_jsonl, rollout, tv
from linsys_natural_repairs import decode, equations

ARM_NAMES = ("identity", "drop_first", "drop_second", "ordered", "reversed")
DEADLINES = (1, 4, 8)


def select_events(entries, scores):
    rank = sorted(range(len(entries)), key=lambda i: (-scores[i], i))
    candidates = [entries[i] for i in rank if entries[i]["change"] == 1]
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if a["row"] != b["row"] and abs(a["t"] - b["t"]) >= 2:
                return sorted((a, b), key=lambda r: r["t"])
    return []


def schedule(rows):
    r, s = rows
    return [(None, None), (None, s), (r, None), (r, s), (s, r)]


def record_descriptions(rows, time):
    return [dict(t=time, row=0 if r is None else r, branch="identity" if r is None else "rhs_joint")
            for r in rows]


def splice(z, donor, a, row):
    """Apply the abstraction of exactly the same physical row/answer transplant."""
    if row is None:
        return
    slots = np.flatnonzero(a[row])
    for j in slots:
        z[j * P:(j + 1) * P] = donor[j * P:(j + 1) * P]
    if len(z) == PROB:
        return
    w = (len(z) - PROB) // (2 * N)
    q = PROB + row * w
    z[q:q + w] = donor[q:q + w]
    for j in slots:
        v = PROB + N * w + j * w
        z[v:v + w] = donor[v:v + w]


def abstract_branches(a, b, times, recipes, base, donor, artifact):
    result = {}
    first, second = times
    for name in FORECASTERS:
        cut = np.repeat(base[None], len(recipes), axis=0)
        first_rows, second_rows = zip(*recipes, strict=True)
        for i, row in enumerate(first_rows):
            if row is not None:
                splice(cut[i], donor[row][0], a, row)
        z = rollout(name, cut, a, b, record_descriptions(first_rows, first), artifact, second - first)
        mid = z[:, -1].copy()
        for i, row in enumerate(second_rows):
            if row is not None:
                splice(mid[i], donor[row][1], a, row)
        y = rollout(name, mid, a, b, record_descriptions(second_rows, second), artifact, max(DEADLINES))
        result[name] = y[..., :PROB]
    return {k: v.tolist() for k, v in result.items()}


@torch.no_grad()
def native_branches(model, states, e, a, b, times, recipes, donors, basis):
    first, second = times
    x = states[first].repeat(len(recipes), 1, 1)
    matrix = torch.from_numpy(a)
    for stage, time in enumerate(times):
        for j, r in enumerate(recipes):
            row = r[stage]
            if row is not None:
                idx = support(matrix[row], row)["joint"]
                x[j, idx] = donors[row][stage, idx]
        if stage == 0:
            for _ in range(second - first):
                x = model.step(x, e)
    outputs, residues = [], []
    for h in range(max(DEADLINES) + 1):
        z, _ = decode(model, x, N, P)
        if h:
            native, _ = decode(model, states[second + h], N, P)
            torch.testing.assert_close(z[0], native, atol=0, rtol=0)
        outputs.append(packed_state(model, x, basis)[..., :PROB])
        residues.append(equations(matrix, torch.from_numpy(b), z, P))
        if h < max(DEADLINES):
            x = model.step(x, e)
    return torch.stack(outputs, 1).tolist(), torch.stack(residues, 1).int().tolist()


def summarize(cases):
    result = dict(
        screened=len(cases), competent=sum(r["competent"] for r in cases),
        eligible_event_pair=sum("native" in r for r in cases), comparisons={},
    )
    categories = defaultdict(list)
    strict = defaultdict(lambda: [0, 0])
    for r in cases:
        if "native" not in r:
            continue
        native = np.asarray(r["native"])
        refs = [("whole", 3, 0), ("remove_first", 3, 1), ("remove_second", 3, 2), ("reverse", 3, 4)]
        for h in DEADLINES:
            for name, forecast in r["open"].items():
                z = np.asarray(forecast)
                passes = []
                for label, arm, control in refs:
                    d = native[arm, h] - native[control, h]
                    effect = float(tv(d, np.zeros_like(d))[0])
                    error = float(tv(z[arm, h] - z[control, h], d)[0])
                    categories[label, h, name].append((effect, error))
                    if effect >= .05:
                        passes.append(error <= effect / 2)
                if len(passes) >= 2:
                    strict[h, name][0] += 1
                    strict[h, name][1] += all(passes)
    for (label, h, method), rows in categories.items():
        a = np.asarray(rows)
        keep = a[:, 0] >= .05
        k = f"{label}/{h}"
        value = result["comparisons"].setdefault(k, dict(
            n=len(a), substantial=int(keep.sum()), mean_native_effect_points=float(100 * a[:, 0].mean())
        ))
        value[method] = dict(mean_error_points=float(100 * a[:, 1].mean()),
                             half_effect_pass=int((keep & (a[:, 1] <= a[:, 0] / 2)).sum()))
    result["all_substantial_contrasts"] = {f"{h}/{m}": dict(eligible=n, passed=k) for (h, m), (n, k) in strict.items()}
    return result


@torch.no_grad()
def run(model, task, rope, systems, artifact, out):
    basis = torch.randn((model.config.n_embd, 6), generator=torch.Generator().manual_seed(SEED + 3))
    basis /= model.config.n_embd ** 0.5
    rng = np.random.default_rng(SEED + 300)
    output = []
    with ((out / "commits.jsonl").open("x", buffering=1) as pre, (out / "replays.jsonl").open("x", buffering=1) as post):
        for row in systems:
            a = np.asarray(row["a"])
            b = np.asarray(row["b"])
            sol = row["solution"]
            seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:4], "big")
            x0 = torch.zeros(1, LENGTH, model.config.n_embd)
            x0[:, -N:] = torch.randn((1, N, model.config.n_embd), generator=torch.Generator().manual_seed(seed))
            x0 *= model.config.init_std
            states, e = trajectory(model, task, a[None], b[None], x0)
            states = states[:, 0]
            y, _ = decode(model, states[-1], N, P)
            rec = dict(id=row["id"], family=row["family"], competent=y.tolist() == sol)
            if rec["competent"]:
                entries, _ = public_features(model, states, e, torch.from_numpy(a), torch.from_numpy(b), rope, basis)
                candidates = select_events(entries, event_scores(entries, artifact, rng)["all"])
                if candidates:
                    times = [v["t"] for v in candidates]
                    roles = [v["row"] for v in candidates]
                    recipes = schedule(roles)
                    new_b = b[None].repeat(2, axis=0)
                    new_b[np.arange(2), roles] = (new_b[np.arange(2), roles] + 2) % P
                    hidden, _ = trajectory(model, task, a[None].repeat(2, axis=0), new_b, x0, loops=WINDOW)
                    donors = {r: hidden[times, j] for j, r in enumerate(roles)}
                    semantic_donors = {r: packed_state(model, x, basis).numpy() for r, x in donors.items()}
                    base = packed_state(model, states[times[0]], basis).numpy()
                    pred = abstract_branches(a, b, times, recipes, base, semantic_donors, artifact)
                    pre_fields = dict(id=row["id"], times=times, rows=roles, arms=ARM_NAMES, open=pred)
                    write(pre, pre_fields)
                    pre.flush()
                    native, residues = native_branches(model, states, e, a, b, times, recipes, donors, basis)
                    rec.update(pre_fields, native=native, residues=residues)
            write(post, rec)
            output.append(rec)
    (out / "summary.json").write_text(json.dumps(summarize(output), indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("heldout", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit-per-family", type=int, default=10)
    args = p.parse_args()
    from loopscape.linsys import LoopedTransformer, task
    from loopscape.linsys.model import _rope

    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.heldout / "settings.json").read_text())
    if metadata["observer_sha256"] != hashlib.sha256(args.frozen.read_bytes()).hexdigest():
        raise ValueError("Run composition with the same frozen observer")
    systems = defaultdict(list)
    for s in read_jsonl(args.heldout / "systems.jsonl"):
        systems[s["family"]].append(s)
    selected = [r for rs in systems.values() for r in rs[:args.limit_per_family]]
    (args.out / "settings.json").write_text(json.dumps(dict(
        ids=[s["id"] for s in selected], observer_sha256=metadata["observer_sha256"],
        deadlines=DEADLINES, arms=ARM_NAMES,
    ), indent=2) + "\n")
    run(LoopedTransformer.from_checkpoint(args.checkpoint), task, _rope, selected,
        json.loads(args.frozen.read_text()), args.out)


if __name__ == "__main__":
    main()
