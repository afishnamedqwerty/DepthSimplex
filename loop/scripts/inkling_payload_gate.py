"""Clamp downstream control signals and test held-out spectral payload reconstructions."""

import argparse
import json
from pathlib import Path

import torch

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_native_ledger import p_read, references, ridge, write
from inkling_open_loop import load_circuit
from inkling_writer_groups import execute, jsonable, partition_projections, program, RECIPES, taps_for
from inkling_writer_groups_eval import previously_captured
from phase0.analysis.inkling import budget


CLAMPS = ("live", "gates", "router", "both")
RANKS = (("live", 2, 4, 8), ("live", 16, 32, "zero"))


def case_groups(source):
    design = list(previously_captured(source / "calibrate_nominations.jsonl").values())
    test = list(previously_captured(source / "test_nominations.jsonl").values())[:12]

    def prefixes(rows):
        return {w[:3] for r in rows for w in (r["history"], *r["donors"])}

    if len(design) < 12 or len(test) != 12 or prefixes(design) & prefixes(test):
        raise ValueError("Need disjoint design and test recipient and donor prefix families")
    return design, test


def pool(circuit, rows):
    names = list(dict.fromkeys(w for row in rows for w in (row["history"], *row["donors"])))
    captures = taps_for(circuit, {"payload": names}, ("payload",))["payload"]["writers"][:, :2, :2]
    for row in rows:
        indexes = [names.index(w) for w in (row["history"], *row["donors"])]
        yield dict(history=row["history"], sources=row["sources"], writers=captures[indexes], donors=row["donors"])


def replay(circuit, labels, case, arms, basis=None):
    lanes = program()
    for method in ("geometry", "fiber", "left_block", "right_block"):
        lanes.extend((method, recipe, None) for recipe in RECIPES)
    out = execute(
        circuit, labels["post"], case, lanes, projections=partition_projections(labels["writer"]),
        matched_writer=True, control_plane=True, payload_arms=arms, payload_basis=basis,
    )
    payload = out["payload"]
    writers = payload.pop("actual_writers")
    chart = {}
    for recipe, states in writers.items():
        pairs = torch.stack([p_read(states[:, block], head[block]) for head in labels["writer"] for block in range(2)])
        chart[recipe] = float((50 * (pairs[:, :, 1] - pairs[:, :, 0]).abs().sum(-1)).max())
    return dict(
        history=case["history"], donors=case["donors"], sources=case["sources"],
        no_op_tv=out["identity"], mix_reconstruction_max_abs=out["control_plane"]["mix_reconstruction_max_abs"],
        chart_drift_tv=chart, **payload,
    )


def collect(circuit, labels, cases, root):
    deltas = []
    test_cases = []
    for split, cohort in zip(("design", "test"), cases, strict=True):
        with (root / f"{split}_clamps.jsonl").open("x", buffering=1) as out:
            for case in pool(circuit, cohort):
                if split == "test":
                    test_cases.append(case)
                row = replay(circuit, labels, case, CLAMPS)
                delta = row.pop("delta")
                if row["no_op_tv"] > 0.05:
                    raise RuntimeError(f"Payload no-op drift in {case['history']}")
                write(out, jsonable(row))
                deltas.append(dict(split=split, **{k: row[k] for k in ("history", "donors", "sources")}, delta=delta))
                print("Payload clamp", split, case["history"], flush=True)
    torch.save(deltas, root / "bank.pt")
    return test_cases


def fit(root):
    rows = torch.load(root / "bank.pt", weights_only=True)
    design = torch.cat([d.flatten(0, 1) for r in rows if r["split"] == "design" for d in r["delta"].values()])
    _, singular, right = torch.linalg.svd(design.float(), full_matrices=False)
    basis = right[:32].T.contiguous()
    energy = singular.square().cumsum(0) / singular.square().sum()
    test = {r["history"]: {recipe: [
        float(((delta @ basis[:, :k]).square().sum() / delta.square().sum())) for k in (2, 4, 8, 16, 32)
    ] for recipe, delta in r["delta"].items()} for r in rows if r["split"] == "test"}
    torch.save(basis, root / "basis.pt")
    with (root / "spectrum.json").open("x") as out:
        json.dump(dict(singular_values=singular.tolist(), training_energy=energy.tolist(),
                       held_out_energy=test, probes=semantic_probes(rows, basis)), out, indent=2)


def semantic_probes(rows, basis):
    """Held-out donor and preceding-symbol probes conditional on factual belief."""
    records = {split: [] for split in ("design", "test")}
    for row in rows:
        word = row["history"]
        clean = torch.as_tensor(references(word), dtype=torch.float32)
        for recipe, delta in row["delta"].items():
            order = (0, 1) if recipe == "both" else (1, 0)
            for t, donor_index in enumerate(order):
                donor = row["donors"][donor_index]
                source = row["sources"][donor_index]
                donor_symbol = "ABC".index(donor[source])
                previous_symbol = "ABC".index(word[2 + t])
                current = torch.nn.functional.one_hot(torch.tensor("ABC".index(word[3 + t])), 3).float()
                context = torch.cat((clean[t], current, torch.tensor([t, source], dtype=torch.float32)))
                records[row["split"]].append((context, delta[t] @ basis, (donor_symbol, previous_symbol)))
    arrays = {
        split: (torch.stack(context), torch.stack(projected), torch.tensor(labels))
        for split, rows in records.items() for context, projected, labels in [zip(*rows, strict=True)]
    }
    base, vectors, answers = arrays["design"]
    base_test, vectors_test, answers_test = arrays["test"]
    result = {}
    for index, target in enumerate(("donor_symbol", "preceding_factual_symbol")):
        y = torch.nn.functional.one_hot(answers[:, index], 3).float()
        result[target] = {}
        for rank in (0, 2, 4, 8, 16, 32):
            train = torch.cat((base, vectors[:, :, :rank].flatten(1)), dim=-1)
            test = torch.cat((base_test, vectors_test[:, :, :rank].flatten(1)), dim=-1)
            scale = train.std(0).clamp_min(1e-4)
            w, intercept = ridge(train / scale, y, 0.1)
            predicted = (test / scale @ w + intercept).argmax(-1)
            result[target][rank] = dict(correct=int((predicted == answers_test[:, index]).sum()), total=len(predicted))
    return result


def rank_test(circuit, labels, cases, root, cached=None):
    basis = torch.load(root / "basis.pt", weights_only=True).to(circuit.model.device)
    cohort = cached if cached is not None else list(pool(circuit, cases[1]))
    for part, arms in enumerate(RANKS):
        with (root / f"ranks_{part}.jsonl").open("x", buffering=1) as out:
            for case in cohort:
                row = replay(circuit, labels, case, arms, basis)
                row.pop("delta")
                if row["no_op_tv"] > 0.05:
                    raise RuntimeError(f"Rank replay no-op drift in {case['history']}")
                write(out, jsonable(row))
                print("Payload rank sweep", part, case["history"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/inkling_writer_groups"))
    parser.add_argument("--precision", choices=("bf16", "fp32"), required=True)
    parser.add_argument("--phase", choices=("collect", "fit", "ranks", "all"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args.out)
        return
    datasets = case_groups(args.source)
    circuit, revision = load_circuit(cpu_expert_layers=CPU_EXPERT_LAYERS)
    manifest = json.loads((args.source / "frozen.json").read_text())
    if revision != manifest["checkpoint"]:
        raise ValueError("Research checkpoint changed")
    run_config = dict(checkpoint=revision, precision=args.precision, historical_test_histories=12,
                      independent_design_histories=len(datasets[0]), width=30,
                      fp32_uses_bf16_rounded_expert_weights=args.precision == "fp32")
    config_path = args.out / "configuration.json"
    if args.phase in ("collect", "all"):
        with config_path.open("x") as sink:
            json.dump(run_config, sink, indent=2)
    elif json.loads(config_path.read_text()) != run_config:
        raise ValueError("The rank sweep must use the same checkpoint and precision as the payload bank")
    labels = torch.load(args.source / "heads.pt", weights_only=True)
    if args.precision == "fp32":
        float32_arithmetic(circuit.model)
    with budget(circuit.model, 3):
        if args.phase in ("collect", "all"):
            cached = collect(circuit, labels, datasets, args.out)
            if args.phase == "all":
                fit(args.out)
                rank_test(circuit, labels, datasets, args.out, cached=cached)
        elif args.phase == "ranks":
            rank_test(circuit, labels, datasets, args.out)


if __name__ == "__main__":
    main()
