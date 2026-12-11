"""Separate donor-value transfer from operator switching in Depth-3 Inkling."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import journal, line_records, render
from inkling_depth3_das import bank_matrix, splice
from inkling_depth3_provenance import final_row_experts
from inkling_depth3_vertical import call, capture_frame, changes, guarded_prefix
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget

SCOPES = {f"P{i}": (f"write:P{i}B2", f"write:P{i}B3") for i in (1, 2, 3)}
RANKS = (8, 16, 32)
FACTOR_RANKS = {"data": RANKS, "op1": (8,), "op2": (8,)}
OPS = ((0, 1), (0, 2), (1, 1), (1, 2))


def plan():
    rng = np.random.default_rng(531309)
    operands = rng.permutation(np.arange(44, 236, 4)).tolist()
    panels = {}
    for name, values in (("design", operands[:24]), ("test", operands[24:])):
        # Two independently assigned donors per operand. No held-out operand can be a training donor.
        panels[name] = [
            dict(x=x, donor=values[(j + 7) % len(values)], alternate_donor=values[(j + 13) % len(values)])
            for j, x in enumerate(values)
        ]
    return panels


def fixture(tok, group, *, alternate=False):
    x = group["x"]
    donor = group["alternate_donor" if alternate else "donor"]
    jobs = [(x, ops) for ops in OPS]
    jobs += [(donor, OPS[3]), (donor, OPS[0]), ((x + 2) // 2, OPS[3]), (2 * x - 2, OPS[0])]
    gold = [apply(b, apply(a, n)) for n, (a, b) in jobs]
    stages = {
        "data": [
            (0, 4, 6, 4 * donor, (4 * x, gold[0], gold[4])),
            (3, 5, 7, donor + 6, (x + 6, gold[3], gold[5])),
        ],
        **{
            name: [(i, i ^ 3, i ^ (3 ^ bit), gold[i ^ bit], (gold[i], gold[i ^ 3])) for i in range(4)]
            for name, bit in (("op1", 2), ("op2", 1))
        },
    }
    for records in stages.values():
        assert all(target not in foils for _, _, _, target, foils in records)
    assert apply(1, jobs[6][0]) == apply(0, x) and apply(0, jobs[7][0]) == apply(1, x)
    values = sorted(set(gold).union(record[3] for arm in stages.values() for record in arm))
    renders = [render(tok, n, ops) for n, ops in jobs]
    encoded = [integer_slot(tok, prompt, values) for prompt, _ in renders]
    if any(e[1] != encoded[0][1] or r[1] != renders[0][1] for e, r in zip(encoded, renders, strict=True)):
        raise ValueError(f"Model prompt coordinates differ for {group}")
    tokens = [e[0] for e in encoded]
    return dict(
        group=group,
        tokens=tokens + tokens[:4],
        gold=gold,
        stages=stages,
        ids=dict(zip(values, encoded[0][1], strict=True)),
        regions=renders[0][1],
    )


def pairs(fixture, factor):
    return [
        pair
        for receiver, donor, equal, _, _ in fixture["stages"][factor]
        for pair in ((receiver, donor), (receiver + 8, equal))
    ]


def training_loss(quoted, base, case, factor):
    entries = case["stages"][factor]
    ids = case["ids"]
    cuts = [e[0] for e in entries]
    targets = [ids[e[3]] for e in entries]
    factual = quoted[cuts]
    target = factual.gather(1, torch.tensor(targets, device=factual.device)[:, None]).flatten()
    cross_entropy = (factual.logsumexp(-1) - target).mean()
    margins = torch.stack(
        [
            F.softplus(factual[i, [ids[v] for v in dict.fromkeys(e[4])]] - target[i] + 2).mean()
            for i, e in enumerate(entries)
        ]
    ).mean()
    invariance = F.kl_div(
        quoted[[i + 8 for i in cuts]].log_softmax(-1),
        base[cuts].softmax(-1),
        reduction="batchmean",
    )
    return cross_entropy + 0.5 * margins + 2 * invariance


def scores(base, edited, case, factor):
    p, q = base.softmax(-1), edited.softmax(-1)
    rows = []
    for i, donor, _, target, foils in case["stages"][factor]:
        j = case["ids"][target]
        gold = case["ids"][case["gold"][i]]
        gain = float(100 * (q[i, j] - p[i, j]))
        invariant = float(tv(q[i + 8] - p[i]))
        probabilities = {str(c): float(q[i, case["ids"][c]]) for c in dict.fromkeys(foils)}
        good = int(q[i].argmax()) == j and int(q[i + 8].argmax()) == gold
        rows.append(
            dict(
                recipient=i,
                donor=donor,
                target=target,
                target_gain=gain,
                invariant_tv=invariant,
                target_top1=int(q[i].argmax()) == j,
                foil_probability=probabilities,
                qualifies=good and gain >= 25 and invariant <= 5,
            )
        )
    return rows


def exact_frame(model, tok, group, alternate=False):
    case = fixture(tok, group, alternate=alternate)
    frame = capture_frame(model, torch.stack(case["tokens"]).to(model.device), case["regions"])
    frame["case"] = case
    frame["native"] = frame["full"][:8].argmax(-1).tolist() == [case["ids"][n] for n in case["gold"]]
    keep = {k for members in SCOPES.values() for k in members}
    for bank in ("ws", "local"):
        frame[bank] = {k: v for k, v in frame[bank].items() if k in keep}
    del frame["kv"]
    return frame


def prepare(model, tok, groups, root, *, alternate=False):
    root.mkdir(exist_ok=True)
    frames = []
    for g in groups:
        path = root / f"{g['x']}_{int(alternate)}.pt"
        metadata = path.with_suffix(".json")
        if not metadata.exists():
            frame = exact_frame(model, tok, g, alternate)
            ready = frame["native"] and frame["accepted"]
            if ready:
                torch.save(frame, path)
                torch.save(
                    {"case": frame["case"], "local": {k: v.cpu() for k, v in frame["local"].items()}},
                    path.with_suffix(".boundary.pt"),
                )
            save(metadata, dict(ready=ready, native=frame["native"], reference_tv=frame["drift"]))
            print("Captured", g["x"], alternate, ready, flush=True)
        if json.loads(metadata.read_text())["ready"]:
            frames.append(path)
    return frames


def basis_seed(paths, keys, factor, rank, rng):
    deltas = []
    for p in paths:
        small = p.with_suffix(".boundary.pt")
        f = torch.load(small if small.exists() else p, map_location="cpu", weights_only=False)
        h = bank_matrix(f["local"], keys)
        deltas.extend(h[d] - h[i] for i, d, *_ in f["case"]["stages"][factor])
    matrix = torch.stack(deltas).to(rng.device)
    _, _, directions = torch.linalg.svd(matrix, full_matrices=False)
    columns = torch.randn((matrix.shape[1], rank), device=rng.device, generator=rng)
    take = min(rank, len(directions))
    columns[:, :take] = directions[:take].T
    return torch.linalg.qr(columns, mode="reduced").Q


def train(model, paths, keys, factor, rank, seed, epochs):
    rng = torch.Generator(device=model.device).manual_seed(seed)
    random = np.random.default_rng(seed)
    start = basis_seed(paths, keys, factor, rank, rng)
    parameter = torch.nn.Parameter(start.clone())
    optimizer = torch.optim.Adam([parameter], lr=0.008)
    losses = []
    by_operand = {}
    for path in paths:
        by_operand.setdefault(path.stem.split("_")[0], []).append(path)
    for epoch in range(epochs):
        epoch_loss = []
        selected = [variants[epoch % len(variants)] for variants in by_operand.values()]
        for index in random.permutation(len(selected)):
            f = torch.load(selected[int(index)], map_location=model.device, weights_only=False)
            q = torch.linalg.qr(parameter, mode="reduced").Q
            z, _ = call(
                model,
                f["packet"],
                edits=splice(f["local"], keys, q, pairs(f["case"], factor)),
                differentiable=True,
            )
            loss = training_loss(z, f["tail"], f["case"], factor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError("DAS gradient is nonfinite")
            torch.nn.utils.clip_grad_norm_([parameter], 5)
            optimizer.step()
            epoch_loss.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_loss)))
        print(factor, rank, epoch + 1, losses[-1], flush=True)
    with torch.no_grad():
        return torch.linalg.qr(parameter, mode="reduced").Q.detach(), losses


@torch.no_grad()
def verify(model, frame, keys, basis, factor, *, full_check=True):
    full, bank = frame["full"], frame["local"]
    case = frame["case"]
    edited, _ = call(model, frame["packet"], edits=splice(bank, keys, basis, pairs(case, factor)))
    result = scores(full, edited, case, factor)
    if full_check and any(r["qualifies"] for r in result):
        monolithic, _ = call(
            model,
            frame["tokens"],
            edits=splice(frame["ws"], keys, basis, pairs(case, factor)),
        )
        comparator = scores(full, monolithic, case, factor)
        drift = tv(edited.softmax(-1) - monolithic.softmax(-1))
        for row, independent in zip(result, comparator, strict=True):
            i = row["recipient"]
            row["reentry_tv"] = float(max(drift[i], drift[i + 8]))
            row["qualifies"] &= row["reentry_tv"] < 0.001 and independent["qualifies"]
    return result


def fp32(model, tok, out, *, smoke=False):
    groups = plan()
    design = groups["design"][:2] if smoke else groups["design"]
    paths = prepare(model, tok, design, out / "frames")
    if not smoke:
        paths += prepare(model, tok, design, out / "frames", alternate=True)
    if not paths:
        raise ValueError("No exact and competent design cases")
    # A fixed calibration subset chooses precision replicates without inspecting held-out effects.
    calibration = paths[:2] if smoke else paths[::6]
    fits = [p for p in paths if p not in calibration] or paths
    selection = {}
    bases = {}
    for boundary, keys in list(SCOPES.items())[:1] if smoke else SCOPES.items():
        for factor, ranks in (("data", (8,)),) if smoke else FACTOR_RANKS.items():
            candidates = {}
            for rank in ranks:
                name = f"{boundary}_{factor}_{rank}"
                artifact = out / f"{name}.pt"
                if artifact.exists() and not smoke:
                    fit = torch.load(artifact, map_location=model.device, weights_only=True)
                    basis, evidence = fit["basis"], fit["calibration"]
                else:
                    basis, history = train(model, fits, keys, factor, rank, 40199 + rank, 1 if smoke else 2)
                    evidence = [
                        row
                        for p in calibration
                        for row in verify(
                            model,
                            torch.load(p, map_location=model.device, weights_only=False),
                            keys,
                            basis,
                            factor,
                            full_check=False,
                        )
                    ]
                    torch.save(dict(basis=basis.cpu(), calibration=evidence, losses=history), artifact)
                candidates[name] = (
                    sum(e["qualifies"] for e in evidence),
                    float(np.mean([e["target_gain"] - max(0, e["invariant_tv"] - 5) for e in evidence])),
                )
                bases[name] = basis
                print("Calibration", name, candidates[name], flush=True)
            selection[f"{boundary}_{factor}"] = max(candidates, key=candidates.get)
    if not smoke:
        stored = out / "frozen.json"
        if not stored.exists():
            save(stored, selection)
        elif json.loads(stored.read_text()) != selection:
            raise ValueError("Frozen calibration selection changed")
    result = out / "fp32.jsonl"
    known = {r["x"] for r in line_records(result)}
    random = torch.Generator(device=model.device).manual_seed(79113)
    shams = {
        n: torch.linalg.qr(torch.randn(q.shape, device=model.device, generator=random)).Q
        for n, q in bases.items()
    }
    for g in groups["test"][:1] if smoke else groups["test"]:
        if g["x"] in known:
            continue
        f = exact_frame(model, tok, g)
        evidence = {}
        if f["accepted"] and f["native"]:
            for name, basis in bases.items():
                boundary, factor, _ = name.split("_")
                evidence[name] = dict(
                    trained=verify(model, f, SCOPES[boundary], basis, factor),
                    random=verify(model, f, SCOPES[boundary], shams[name], factor),
                )
        journal(result, dict(**g, native=f["native"], reference_tv=f["drift"], effects=evidence))
        print("Held-out FP32", g["x"], len(evidence), flush=True)


@torch.no_grad()
def bf16(model, tok, out):
    selected = json.loads((out / "frozen.json").read_text())
    bases = {
        name: torch.load(out / f"{name}.pt", map_location=model.device, weights_only=True)["basis"]
        for name in selected.values()
    }
    path = out / "bf16.jsonl"
    done = {v["x"]: v for v in line_records(path)}
    data_fits = {spec for key, spec in selected.items() if key.endswith("_data")}
    fp = {r["x"]: r for r in line_records(out / "fp32.jsonl")}
    for group in plan()["test"]:
        previous_effects = done.get(group["x"], {}).get("effects", {})
        if not fp[group["x"]]["effects"] or data_fits.issubset(previous_effects):
            continue
        case = fixture(tok, group)
        needed = {
            key: spec
            for key, spec in selected.items()
            if spec not in previous_effects
            and (spec in data_fits or any(r["qualifies"] for r in fp[group["x"]]["effects"][spec]["trained"]))
        }
        if not needed:
            journal(path, dict(**group, effects={}, fp32_qualified=False))
            continue
        frames = []
        for ids in case["tokens"][:8]:
            tape, bank = {}, {}
            ids = ids[None].to(model.device)
            with guarded_prefix(model, tape, capture=True):
                z, route = call(model, ids, stash=bank, trace=True)
            with guarded_prefix(model, tape), final_row_experts(model, True):
                sham, sr = call(model, ids, trace=True)
            if float(tv(z[0].softmax(-1) - sham[0].softmax(-1))) or changes(route, sr)["sites"]:
                raise ValueError("Batch-1 BF16 sham did not reproduce the native logits and route")
            frames.append(dict(ids=ids, tape=tape, bank=bank, logits=z[0], route=route))
        lanes = frames + frames[:4]
        bank = {k: torch.cat([r["bank"][k] for r in lanes]) for k in lanes[0]["bank"]}
        base = torch.stack([r["logits"] for r in lanes])
        evidence = dict(previous_effects)
        for key, name in needed.items():
            boundary, factor = key.split("_")
            prior = fp[group["x"]]["effects"][name]["trained"]
            qualified = {row["recipient"] for row in prior if factor == "data" or row["qualifies"]}
            recipes = [(i, j) for i, j in pairs(case, factor) if i in qualified or i - 8 in qualified]
            edits = splice(bank, SCOPES[boundary], bases[name], recipes)
            altered = base.clone()
            flips = {}
            for i, _ in recipes:
                f = lanes[i]
                patch = {site: {0: value[i]} for site, value in edits.items()}
                with guarded_prefix(model, f["tape"]), final_row_experts(model, True):
                    z, route = call(model, f["ids"], edits=patch, trace=True)
                altered[i] = z[0]
                flips[i] = changes(f["route"], route)
            rows = scores(base, altered, case, factor)
            compet = base[:8].argmax(-1).tolist() == [case["ids"][n] for n in case["gold"]]
            for row, previous in zip(rows, prior, strict=True):
                i = row["recipient"]
                row["tested"] = factor == "data" or previous["qualifies"]
                if not row["tested"]:
                    row.update(qualifies=False, target_top1=None, target_gain=None, invariant_tv=None)
                    continue
                row["pre_edit_flips"] = max(flips[i]["before_receiver"], flips[i + 8]["before_receiver"])
                row["at_edit_flips"] = flips[i]["at_receiver"]
                row["bf16_qualifies"] = row["qualifies"] and compet and row["pre_edit_flips"] == 0
                row["qualifies"] = row["bf16_qualifies"] and previous["qualifies"]
            evidence[name] = rows
        journal(path, dict(**group, effects=evidence, fp32_qualified=True))
        print("Held-out BF16", group["x"], len(evidence), flush=True)


def summarize(out):
    factual = line_records(out / "fp32.jsonl")
    portable = list({g["x"]: g for g in line_records(out / "bf16.jsonl")}.values())
    selected = json.loads((out / "frozen.json").read_text())
    summary = {}
    for boundary in SCOPES:
        for factor, ranks in FACTOR_RANKS.items():
            for rank in ranks:
                name = f"{boundary}_{factor}_{rank}"
                exact = [g["effects"][name] for g in factual if name in g["effects"]]
                n = 2 if factor == "data" else 4
                selection = selected[f"{boundary}_{factor}"] == name
                bf = [g["effects"][name] for g in portable if name in g["effects"]]
                summary[name] = dict(
                    fp32_eligible=len(exact),
                    fp32_by_direction=[sum(g["trained"][i]["qualifies"] for g in exact) for i in range(n)],
                    random_by_direction=[sum(g["random"][i]["qualifies"] for g in exact) for i in range(n)],
                    bf16_qualified_by_direction=[sum(g[i]["qualifies"] for g in bf) for i in range(n)]
                    if selection
                    else None,
                    standalone_bf16_data_by_direction=[
                        sum(g[i]["bf16_qualifies"] for g in bf) for i in range(n)
                    ]
                    if selection and factor == "data"
                    else None,
                    bf16_replayed_groups=len(bf) if selection else None,
                )
    overlap = {}
    for boundary in SCOPES:
        bases = {
            name: torch.load(
                out / f"{selected[f'{boundary}_{name}']}.pt", weights_only=True, map_location="cpu"
            )["basis"]
            for name in FACTOR_RANKS
        }
        for a, b in (("data", "op1"), ("data", "op2"), ("op1", "op2")):
            matrix = bases[a].T @ bases[b]
            overlap[f"{boundary}_{a}_{b}"] = dict(
                max_principal_cosine=float(torch.linalg.svdvals(matrix).max()),
                mean_projected_energy=float(matrix.square().sum() / min(matrix.shape)),
            )
    destination = out / "summary.json"
    if destination.exists():
        destination = out / "bf16_expanded_summary.json"
    if not destination.exists():
        save(
            destination,
            dict(groups=len(factual), bf16_groups=len(portable), scores=summary, overlap=overlap),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--arm", choices=("smoke", "fp32", "bf16"), required=True)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not (args.out / "split.json").exists():
        save(args.out / "split.json", plan())
    model, tok = load_runner()
    with budget(model, 3):
        if args.arm == "bf16":
            bf16(model, tok, args.out)
            summarize(args.out)
        else:
            float32_arithmetic(model)
            fp32(model, tok, args.out, smoke=args.arm == "smoke")


if __name__ == "__main__":
    main()
