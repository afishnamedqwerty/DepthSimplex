"""Fit orthonormal Depth-3 boundary subspaces on composition and invariance objectives."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import journal, line_records, render
from inkling_depth3_vertical import call, capture_frame, cases, changes, guarded_prefix
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from phase0.analysis.inkling import budget

RANKS = (8, 32, 128)
SCOPES = {f"P{p}": (f"write:P{p}B2", f"write:P{p}B3") for p in (1, 2)}
PAIRS = ((0, 1), (1, 0), (6, 2), (7, 3))


def split_cases():
    # Reused A-route prompts never collide with the C same-intermediate donor, whose input is even.
    return {"design": list(range(75, 123, 2)), "test": list(range(127, 175, 2))}


def basis_name(scope, rank):
    return f"{scope}_rank{rank}"


def packet(model, tokenizer, x):
    case = cases(tokenizer, x, alternate_op1=True)
    t = case["tokens"]
    tokens = torch.stack([*t, t[0], t[1]]).to(model.device)
    frame = capture_frame(model, tokens, case["regions"])
    frame["case"] = case
    return frame


def bank_matrix(bank, keys):
    return torch.cat([bank[key].float().flatten(1) for key in keys], dim=-1)


def splice(bank, keys, basis, pairs):
    matrix = bank_matrix(bank, keys)
    rank = basis.shape[1]
    edits = {k: {} for k in keys}
    for t, d in pairs:
        clean = matrix[t]
        delta = matrix[d] - clean
        displacement = (delta @ basis) @ basis.T if rank else torch.zeros_like(delta)
        parts = (clean + displacement).split([bank[key][t].numel() for key in keys])
        for key, part in zip(keys, parts, strict=True):
            edits[key][t] = part.reshape_as(bank[key][t]).to(bank[key])
    return edits


def target_ids(case):
    return [case["ids"][answer] for answer in case["novel"]]


def pair_metrics(base, edited, case):
    p = base.softmax(-1)
    q = edited.softmax(-1)
    ids = target_ids(case)
    factual = case["ids"][case["final"]]
    rows = []
    for i, j in enumerate(ids):
        gain = float(100 * (q[i, j] - p[i, j]))
        invariant = float(tv(q[i + 6] - p[i]))
        correct = int(edited[i].argmax()) == j
        same = int(edited[i + 6].argmax()) == factual
        rows.append(
            dict(
                novel_gain=gain,
                novel_target=j,
                novel_answer=correct,
                same_answer=same,
                same_tv=invariant,
                qualifies=gain >= 25 and correct and same and invariant <= 5,
            )
        )
    return rows


def initializer(banks, keys, rank, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    vectors = []
    for bank in banks:
        h = bank_matrix(bank, keys)
        vectors.extend((h[4] - h[0], h[5] - h[1]))
    d = torch.stack(vectors).to(device)
    _, _, u = torch.linalg.svd(d, full_matrices=False)
    build = torch.randn((d.shape[1], rank), generator=rng, device=d.device)
    informative = min(rank, len(u))
    build[:, :informative] = u[:informative].T
    return torch.linalg.qr(build).Q.contiguous()


@torch.no_grad()
def evaluate(model, frame, keys, basis):
    bank = frame["local"] if frame["accepted"] else frame["ws"]
    context = frame["packet"] if frame["accepted"] else frame["tokens"]
    edited, _ = call(model, context, edits=splice(bank, keys, basis, PAIRS))
    result = pair_metrics(frame["full"], edited, frame["case"])
    if frame["accepted"] and any(r["qualifies"] for r in result):
        intact, _ = call(model, frame["tokens"], edits=splice(frame["ws"], keys, basis, PAIRS))
        distance = tv(edited.softmax(-1) - intact.softmax(-1))
        exact = pair_metrics(frame["full"], intact, frame["case"])
        for i, r in enumerate(result):
            r["reentry_tv"] = float(max(distance[i], distance[i + 6]))
            r["qualifies"] = r["qualifies"] and exact[i]["qualifies"] and r["reentry_tv"] < 0.001
    return result


def train(model, paths, banks, keys, rank, seed):
    with torch.no_grad():
        initial = initializer(banks, keys, rank, seed, model.device)
    raw = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([raw], lr=0.008)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(2):
        events = []
        for j in rng.permutation(len(paths)):
            f = torch.load(paths[int(j)], map_location=model.device, weights_only=False)
            R = torch.linalg.qr(raw, mode="reduced").Q
            z, _ = call(model, f["packet"], edits=splice(f["local"], keys, R, PAIRS), differentiable=True)
            targets = target_ids(f["case"])
            logp = z.log_softmax(-1)
            comp = -0.5 * (logp[0, targets[0]] + logp[1, targets[1]])
            invariant = F.kl_div(logp[6:8], f["tail"][:2].softmax(-1), reduction="batchmean")
            loss = comp + 2 * invariant
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(raw.grad).all():
                raise FloatingPointError("Nonfinite DAS gradient")
            torch.nn.utils.clip_grad_norm_([raw], 5)
            optimizer.step()
            events.append([float(comp.detach()), float(invariant.detach())])
        history.append(np.mean(events, axis=0).tolist())
        print("DAS optimization", rank, epoch + 1, history[-1], flush=True)
    with torch.no_grad():
        basis = torch.linalg.qr(raw).Q
    return basis.detach(), initial, history


def criterion(rows):
    return (
        sum(r["qualifies"] for r in rows),
        float(np.mean([r["novel_gain"] - max(0, r["same_tv"] - 5) for r in rows])),
    )


def fit_panel(model, tokenizer, split, out, *, smoke=False):
    design = split["design"][:2] if smoke else split["design"]
    data = out / "training_frames"
    data.mkdir(exist_ok=True)
    eligible = []
    banks = []
    kept = []
    with torch.no_grad():
        for x in design:
            destination = data / f"{x}.pt"
            info = data / f"{x}_boundary.pt"
            if not info.exists():
                f = packet(model, tokenizer, x)
                ok = f["accepted"] and all(
                    int(f["full"][i].argmax()) == f["case"]["ids"][v] for i, v in enumerate(f["case"]["gold"])
                )
                if ok:
                    wanted = {k for ks in SCOPES.values() for k in ks}
                    f["local"] = {k: v for k, v in f["local"].items() if k in wanted}
                    f["ws"] = {k: v for k, v in f["ws"].items() if k in wanted}
                    del f["kv"]
                    torch.save(f, destination)
                boundary = {k: v.cpu() for k, v in f["local"].items()} if ok else {}
                torch.save(boundary, info)
                del f
            boundary = torch.load(info, map_location="cpu", weights_only=True)
            if boundary:
                eligible.append(destination)
                banks.append(boundary)
                kept.append(x)
    if not eligible:
        raise ValueError("No exact and natively competent design frames")
    print("DAS training frames", len(eligible), "of", len(design), flush=True)
    for name, keys in SCOPES.items():
        for rank in (8,) if smoke else RANKS:
            label = basis_name(name, rank)
            target = out / f"{label}.pt"
            if target.exists() and not smoke:
                continue
            basis, init, history = train(model, eligible, banks, keys, rank, 718433 + rank)
            with torch.no_grad():
                fit = []
                seed = []
                for item in eligible:
                    f = torch.load(item, map_location=model.device, weights_only=False)
                    fit.extend(evaluate(model, f, keys, basis))
                    seed.extend(evaluate(model, f, keys, init))
            if not smoke:
                torch.save(
                    dict(
                        basis=basis.cpu(),
                        initial=init.cpu(),
                        history=history,
                        fit=fit,
                        seed_control=seed,
                        eligible=kept,
                    ),
                    target,
                )
            print("DAS design result", label, criterion(fit), criterion(seed), flush=True)
        if smoke:
            break


def load_bases(model, out):
    return {
        basis_name(s, r): torch.load(
            out / f"{basis_name(s, r)}.pt", map_location=model.device, weights_only=True
        )
        for s in SCOPES
        for r in RANKS
    }


@torch.no_grad()
def test_fp32(model, tokenizer, split, out):
    bases = load_bases(model, out)
    winners = {
        s: max((k for k in bases if k.startswith(s)), key=lambda k: criterion(bases[k]["fit"]))
        for s in SCOPES
    }
    winners_path = out / "bf16_frozen_selection.json"
    if not winners_path.exists():
        save(winners_path, winners)
    rng = torch.Generator(device=model.device).manual_seed(9131718)
    random = {
        label: torch.linalg.qr(torch.randn(v["basis"].shape, generator=rng, device=model.device)).Q
        for label, v in bases.items()
    }
    path = out / "das_test_fp32.jsonl"
    known = {d["x"] for d in line_records(path)}
    for x in split["test"]:
        if x in known:
            continue
        frame = packet(model, tokenizer, x)
        native = [
            int(frame["full"][i].argmax()) == frame["case"]["ids"][value]
            for i, value in enumerate(frame["case"]["gold"])
        ]
        effects = {}
        for label, fit in bases.items():
            keys = SCOPES[label.split("_")[0]]
            effects[label] = {
                "trained": evaluate(model, frame, keys, fit["basis"]),
                "random_equal_rank": evaluate(model, frame, keys, random[label]),
            }
        journal(path, dict(x=x, native=native, reference_tv=frame["drift"], effects=effects))
        print("DAS held-out FP32", x, flush=True)


@torch.no_grad()
def test_bf16(model, tokenizer, split, out):
    chosen = json.loads((out / "bf16_frozen_selection.json").read_text())
    bases = load_bases(model, out)
    path = out / "das_test_guarded_bf16.jsonl"
    known = {r["x"] for r in line_records(path)}
    for x in split["test"]:
        if x in known:
            continue
        case = cases(tokenizer, x, alternate_op1=True)
        rows = []
        for tokens in case["tokens"][:4]:
            tokens = tokens[None].to(model.device)
            tape, bank = {}, {}
            with guarded_prefix(model, tape, capture=True):
                z, r = call(model, tokens, stash=bank, trace=True)
            rows.append(dict(tokens=tokens, tape=tape, bank=bank, z=z[0], route=r))
        # Match the indexed FP32 lanes. Only base routes and invariance donors need batch-1 captures.
        lanes = rows + [rows[0]] * 2 + rows[:2]
        bank = {k: torch.cat([f["bank"][k] for f in lanes]) for k in rows[0]["bank"]}
        base = torch.stack([f["z"] for f in lanes])
        effects = {}
        for scope, label in chosen.items():
            edits = splice(bank, SCOPES[scope], bases[label]["basis"], PAIRS)
            altered = base.clone()
            costs = {}
            for lane, _ in PAIRS:
                f = rows[lane % 2]
                patch = {k: {0: values[lane]} for k, values in edits.items()}
                with guarded_prefix(model, f["tape"]):
                    z, r = call(model, f["tokens"], edits=patch, trace=True)
                altered[lane] = z[0]
                costs[lane] = changes(f["route"], r)
            effect = pair_metrics(base, altered, case)
            for i, r in enumerate(effect):
                earliest = max(costs[i]["before_receiver"], costs[i + 6]["before_receiver"])
                r.update(before_receiver=earliest, qualifies=r["qualifies"] and earliest == 0)
            effects[label] = effect
        native = [int(f["z"].argmax()) == case["ids"][y] for f, y in zip(rows, case["gold"][:4], strict=True)]
        journal(path, dict(x=x, native=native, effects=effects))
        print("DAS held-out prefix-replayed BF16", x, flush=True)


@torch.no_grad()
def different_operand_control(model, tokenizer, out):
    """Keep the recipient's operands fixed and change the donor starting value."""
    path = out / "das_different_operand_fp32.jsonl"
    primary = line_records(out / "das_test_fp32.jsonl")
    if not any(r["qualifies"] for d in primary for spec in d["effects"].values() for r in spec["trained"]):
        return
    split = split_cases()["test"]
    known = {r["x"] for r in line_records(path)}
    if known.issuperset(split):
        return
    chosen = json.loads((out / "bf16_frozen_selection.json").read_text())
    bases = load_bases(model, out)
    bank = {}
    for x in split:
        c = cases(tokenizer, x, alternate_op1=True)
        values = {}
        t = c["tokens"]
        call(model, torch.stack([*t, t[0], t[1]]).to(model.device), stash=values)
        bank[x] = {k: v[:2].cpu() for keys in SCOPES.values() for k in keys for v in (values[k],)}
    for i, x in enumerate(split):
        if x in known:
            continue
        donor = split[(i + 7) % len(split)]
        c = cases(tokenizer, x, alternate_op1=True)
        t = c["tokens"]
        tensor = torch.stack([*t, t[0], t[1]]).to(model.device)
        local = {}
        base, _ = call(model, tensor, stash=local)
        checks = {}
        for boundary, label in chosen.items():
            keys = SCOPES[boundary]
            both = {k: torch.cat((local[k], bank[donor][k].to(model.device))) for k in keys}
            z, _ = call(
                model,
                tensor,
                edits=splice(both, keys, bases[label]["basis"], ((0, 9), (1, 8), (6, 2), (7, 3))),
            )
            cases_here = []
            for route in (0, 1):
                wanted = (4 * donor, donor + 6)[route]
                same_x = (4 * x, x + 6)[route]
                _, ids = integer_slot(
                    tokenizer,
                    render(tokenizer, x, ((0, 1), (1, 2))[route])[0],
                    (wanted, same_x, 2 * donor + 4),
                )
                prob = z[route].softmax(-1)
                gain = float(100 * (prob[ids[0]] - base[route].softmax(-1)[ids[0]]))
                same = float(tv(z[6 + route].softmax(-1) - base[route].softmax(-1)))
                exact = int(z[route].argmax()) == ids[0]
                invariant = int(z[6 + route].argmax()) == int(base[route].argmax())
                cases_here.append(
                    dict(
                        expected=wanted,
                        recipient_operand_only=same_x,
                        donor_final=2 * donor + 4,
                        expected_probability=float(prob[ids[0]]),
                        same_operand_probability=float(prob[ids[1]]),
                        donor_final_probability=float(prob[ids[2]]),
                        novel_gain=gain,
                        same_tv=same,
                        novel_answer=exact,
                        predicted=tokenizer.decode([int(z[route].argmax())]),
                        same_answer=invariant,
                        qualifies=exact and gain >= 25 and same <= 5 and invariant,
                    )
                )
            checks[label] = cases_here
        journal(path, dict(x=x, donor_x=donor, effects=checks))
    print("DAS different-operand donor control completed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", required=True, choices=("smoke", "fp32", "bf16"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    split = split_cases()
    if not (args.out / "split.json").exists():
        save(args.out / "split.json", split)
    model, tokenizer = load_runner()
    with budget(model, 3):
        if args.arm == "bf16":
            test_bf16(model, tokenizer, split, args.out)
        else:
            float32_arithmetic(model)
            fit_panel(model, tokenizer, split, args.out, smoke=args.arm == "smoke")
            if args.arm == "fp32":
                test_fp32(model, tokenizer, split, args.out)


if __name__ == "__main__":
    main()
