"""Find endogenous constraint repairs in Loopscape and test them by latent rollback."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SEED = 103412
CUTOFF = 64
EARLY = 16
HORIZONS = (1, 4)
TOP = 5


def decode(model, state, n, p):
    logits = model.decode(state[..., -n:, :])
    return logits.argmax(-1) % p, logits[..., :p].softmax(-1)


def equations(a, b, x, p):
    return (torch.einsum("...ij,...j->...i", a, x) - b).remainder(p) == 0


def proposed(states, candidates, probabilities, a, b, p):
    """Scores over every answer slot and audited loop on the untouched execution."""
    prev, after = candidates[:EARLY], candidates[1:EARLY + 1]
    n = prev.shape[-1]
    time = torch.arange(EARLY).repeat_interleave(n)
    slot = torch.arange(n).repeat(EARLY)
    entropy = -(probabilities.clamp_min(1e-9).log() * probabilities).sum(-1)
    score_state = (states[1:EARLY + 1, -n:] - states[:EARLY, -n:]).norm(dim=-1)
    hybrid = prev[time].clone()
    hybrid[torch.arange(len(time)), slot] = after[time, slot]
    before = equations(a, b, prev[time], p)
    hypothetical = equations(a, b, hybrid, p)
    repaired = hypothetical & ~before
    lost = ~hypothetical & before
    baseline = (repaired.sum(1) - lost.sum(1)).float() + 0.01 * probabilities[1:EARLY + 1].amax(-1).flatten()
    return dict(
        latent_update=score_state.flatten(),
        entropy_drop=(entropy[:EARLY] - entropy[1:EARLY + 1]).flatten(),
        candidate_change=(after != prev).float().flatten() + 0.01 * probabilities[1:EARLY + 1].amax(-1).flatten(),
        symbolic_one_slot=baseline,
    ), repaired


@torch.no_grad()
def verify(model, e, states, candidates, repaired, a, b, p, generator):
    """Resume the exact model with one answer-slot state rolled back in time."""
    n = len(b)
    relevant = torch.where(repaired.any(1))[0]
    results = []
    for batch in relevant.split(64):
        n_cases = len(batch)
        if n_cases == 0:
            continue
        times, slots = batch // n + 1, batch % n
        current = states[times]
        previous = states[times - 1, -n + slots]
        native_value = current[torch.arange(n_cases), -n + slots]
        delta = previous - native_value
        random = torch.randn(delta.shape, generator=generator)
        noise = random / random.norm(dim=1, keepdim=True).clamp_min(1e-9) * delta.norm(dim=1, keepdim=True)
        branches = current.repeat(3, 1, 1)
        branches[torch.arange(n_cases), -n + slots] = previous
        branches[n_cases + torch.arange(n_cases), -n + slots] = native_value + noise
        for h in range(1, max(HORIZONS) + 1):
            branches = model.step(branches, e)
            if h not in HORIZONS:
                continue
            predicted, _ = decode(model, branches, n, p)
            rollback, rand, control = predicted.reshape(3, n_cases, n)
            target = candidates[times + h]
            torch.testing.assert_close(control, target, atol=0, rtol=0)
            witness = repaired[batch] & equations(a, b, target, p)
            native_persists = target[torch.arange(n_cases), slots] == candidates[times, slots]
            lost_rollback = witness & ~equations(a, b, rollback, p)
            lost_random = witness & ~equations(a, b, rand, p)
            reverted = rollback[torch.arange(n_cases), slots] == candidates[times - 1, slots]
            supported = witness.any(1) & native_persists & reverted & (lost_rollback.sum(1) > lost_random.sum(1))
            for i, code in enumerate(batch.tolist()):
                results.append(dict(
                    index=code, loop=int(times[i]), slot=int(slots[i]), horizon=h,
                    clean_new=int(candidates[times[i], slots[i]]), clean_previous=int(candidates[times[i] - 1, slots[i]]),
                    rollback_value=int(rollback[i, slots[i]]), random_value=int(rand[i, slots[i]]),
                    candidate_repairs=torch.where(repaired[code])[0].tolist(),
                    surviving_repairs=torch.where(witness[i])[0].tolist(),
                    broken_by_rollback=torch.where(lost_rollback[i])[0].tolist(),
                    broken_by_random=torch.where(lost_random[i])[0].tolist(),
                    supported=bool(supported[i]),
                ))
    return results


@torch.no_grad()
def verify_joint(model, e, states, candidates, a, b, p, generator):
    """Compare whole answer-state rollback with the phase-delay positive control."""
    n = len(b)
    before = equations(a, b, candidates[:EARLY], p)
    after = equations(a, b, candidates[1:EARLY + 1], p)
    times = torch.where((after & ~before).any(1))[0] + 1
    if not len(times):
        return []
    current = states[times]
    previous = states[times - 1]
    answer = current.clone()
    answer[:, -n:] = previous[:, -n:]
    delta = previous[:, -n:] - current[:, -n:]
    noise = torch.randn(delta.shape, generator=generator)
    noise = noise * (delta.flatten(1).norm(dim=1) / noise.flatten(1).norm(dim=1))[:, None, None]
    sham = current.clone()
    sham[:, -n:] += noise
    lanes = torch.cat((answer, previous, sham, current))
    rows = []
    for h in range(1, max(HORIZONS) + 1):
        lanes = model.step(lanes, e)
        if h not in HORIZONS:
            continue
        decoded, _ = decode(model, lanes, n, p)
        answer, rollback, sham, control = decoded.reshape(4, len(times), n)
        target = candidates[times + h]
        torch.testing.assert_close(control, target, atol=0, rtol=0)
        torch.testing.assert_close(rollback, candidates[times + h - 1], atol=0, rtol=0)
        witness = (after & ~before)[times - 1] & equations(a, b, target, p)
        loss = [(witness & ~equations(a, b, x, p)).sum(1) for x in (answer, rollback, sham)]
        for j, time in enumerate(times.tolist()):
            v, d, r = [int(x[j]) for x in loss]
            rows.append(dict(loop=time, horizon=h, surviving=int(witness[j].sum()), answer_rollback=v,
                             full_delay=d, norm_matched=r))
    return rows


def summarize(runs):
    n = len(runs[0]["solution"])
    audited = [r for r in runs if r["selected"]]
    horizons = {}
    for h in HORIZONS:
        total = sum(s["supported"] for r in audited for s in r["audit"] if s["horizon"] == h)
        methods = {}
        names = list(audited[0]["ranks"]) if audited else []
        for name in names:
            hits = 0
            exact_first_loop = 0
            for r in audited:
                supported = [s for s in r["audit"] if s["horizon"] == h and s["supported"]]
                chosen = set(r["ranks"][name][:TOP])
                hit = [s for s in supported if s["index"] in chosen]
                hits += len(hit)
                exact_first_loop += bool(hit) and min(s["loop"] for s in hit) == min(s["loop"] for s in supported)
            methods[name] = dict(hits=hits, nominated=len(audited) * TOP, earliest_supported_loop=exact_first_loop)
        groups = sum(any(s["supported"] and s["horizon"] == h for s in r["audit"]) for r in audited)
        horizons[str(h)] = dict(
            native_repairs_supported=total, episodes_with_support=groups, methods=methods,
        )
    joint = {}
    for h in HORIZONS:
        rows = [s for r in audited for s in r.get("joint", []) if s["horizon"] == h]
        joint[str(h)] = dict(
            candidates=len(rows), persistent_clean_repairs=sum(s["surviving"] > 0 for s in rows),
            answer_rollback=sum(s["answer_rollback"] > 0 for s in rows),
            answer_rollback_exceeds_sham=sum(s["answer_rollback"] > s["norm_matched"] for s in rows),
            full_phase_delay=sum(s["full_delay"] > 0 for s in rows),
            norm_matched=sum(s["norm_matched"] > 0 for s in rows),
        )
    return dict(
        screened=len(runs), competence={str(t): sum(r["status"][str(t)] for r in runs) for t in (16, 32, CUTOFF)},
        audited=len(audited), windows=len(audited) * EARLY * n, top_per_solver=TOP,
        symbolic_candidate_windows=sum(s["horizon"] == HORIZONS[0] for r in audited for s in r["audit"]),
        core_variables=Counter(r["n_core"] for r in audited), horizons=horizons, joint_rollback=joint,
    )


@torch.no_grad()
def collect(model, task, count, limit, out, joint=False):
    rng = np.random.default_rng(SEED)
    init = torch.Generator().manual_seed(SEED + 1)
    null = torch.Generator().manual_seed(SEED + 2)
    null_joint = torch.Generator().manual_seed(SEED + 3)
    plans = [task.sample_instance(rng, split="test") for _ in range(count)]
    n, p = task.N, task.P
    n_selected = 0
    cases = []
    with (out / "nominations.jsonl").open("x", buffering=1) as pre, (out / "runs.jsonl").open("x", buffering=1) as sink:
        for begin in range(0, len(plans), 8):
            block = plans[begin:begin + 8]
            tokens = torch.tensor([task.encode(a, b) for a, b, _ in block])
            e = model.wte(tokens)
            x = torch.randn(e.shape, generator=init) * model.config.init_std * (tokens == task.SLOT)[..., None]
            history = [x]
            z = model(tokens, loops=CUTOFF, init_x=x, on_iter=lambda _, state: history.append(state))
            torch.testing.assert_close(z, model.decode(history[-1]), atol=0, rtol=0)
            states = torch.stack(history)
            candidates, probabilities = decode(model, states, n, p)
            for j, (a, b, x) in enumerate(block):
                good = {str(t): candidates[t, j].tolist() == x.tolist() for t in (16, 32, CUTOFF)}
                selected = good[str(CUTOFF)] and n_selected < limit
                row = dict(
                    system=begin + j, a=a.tolist(), b=b.tolist(), solution=x.tolist(),
                    n_core=int((task.peel_depths(a) < 0).sum()), status=good, selected=selected,
                )
                if selected:
                    n_selected += 1
                    a, b = torch.from_numpy(a), torch.from_numpy(b)
                    scores, repaired = proposed(states[:, j], candidates[:, j], probabilities[:, j], a, b, p)
                    ranks = {k: val.argsort(descending=True, stable=True).tolist() for k, val in scores.items()}
                    ranks["random"] = np.random.default_rng(SEED + begin + j).permutation(EARLY * n).tolist()
                    pre.write(json.dumps(dict(system=row["system"], ranks=ranks)) + "\n")
                    pre.flush()
                    row.update(
                        ranks=ranks, natural=candidates[:, j].tolist(),
                        audit=verify(model, e[j:j+1], states[:, j], candidates[:, j], repaired, a, b, p, null),
                    )
                    if joint:
                        row["joint"] = verify_joint(
                            model, e[j:j+1], states[:, j], candidates[:, j], a, b, p, null_joint
                        )
                cases.append(row)
                sink.write(json.dumps(row, allow_nan=False) + "\n")
            print("Audited natural GF(3) runs", len(cases), "of", len(plans), flush=True)
    (out / "summary.json").write_text(json.dumps(summarize(cases), indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--audit", type=int, default=12)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    from loopscape.linsys import LoopedTransformer, task

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "settings.json").write_text(json.dumps(dict(
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_commit=args.source_commit, seeds=SEED, horizon=CUTOFF, early_loops=EARLY,
        count=args.count, audit=args.audit, probe_horizons=HORIZONS, joint=args.joint,
    ), indent=2) + "\n")
    collect(LoopedTransformer.from_checkpoint(args.checkpoint), task, args.count, args.audit, args.out, args.joint)


if __name__ == "__main__":
    main()
