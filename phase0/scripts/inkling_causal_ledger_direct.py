"""Fit a simpler ranking directly to replay loss and compare it in matched packets."""

import argparse
import json
from pathlib import Path

import torch

from inkling_causal_ledger import load_circuit, replay
from inkling_native_ledger import write
from inkling_native_ledger_score import row_files
from phase0.analysis.inkling import budget

WIDTHS = (8, 18, 30)


def loss_rows(rows, histories):
    sites, controls, costs = [], [], []
    for row in rows:
        if row["history"] not in histories:
            continue
        masks, effects = row["mask"].float()[1:], row["effect"][1:]
        full = row["effect"][0]
        # The loss compares the full signed vectors. Same-TV effects pointing
        # in the wrong direction receive a large discrepancy.
        tv = (effects - full).abs().sum(-1).mean((1, 2, 3))
        scale = full.abs().sum(-1).mean().clamp_min(0.02)
        fraction = masks.mean(1, keepdim=True)
        nuisance = torch.zeros(len(masks), len(histories))
        nuisance[:, histories.index(row["history"])] = 1
        controls.append(torch.cat((fraction, fraction.square(), nuisance), dim=1))
        sites.append(masks - fraction)
        costs.append(tv / scale)
    return torch.cat(sites), torch.cat(controls), torch.cat(costs)


def fit(root):
    rows = torch.load(root / "training.pt", weights_only=True) + torch.load(
        root / "training_singletons.pt", weights_only=True
    )
    held = json.loads((root / "fit.json").read_text())["surrogate_check_prefixes"]
    histories = sorted({r["history"] for r in rows if r["history"][:3] not in held})
    x, nuisance, y = loss_rows(rows, histories)
    design = torch.cat((x, nuisance), dim=1)
    gram = design.T @ design
    penalty = torch.tensor([4.0] * x.shape[1] + [0.05] * nuisance.shape[1])
    coefficients = torch.linalg.solve(gram + torch.diag(penalty), design.T @ y)
    scores = -coefficients[: x.shape[1]]
    order = scores.argsort(descending=True)
    (root / "direct_fit.json").write_text(
        json.dumps(
            dict(
                order=order.tolist(),
                coefficients=scores.tolist(),
                training_histories=len(histories),
                training_rows=len(y),
                widths=WIDTHS,
            ),
            indent=2,
        )
        + "\n"
    )


def evaluate(root):
    cfg = json.loads((root / "frozen.json").read_text())
    direct = json.loads((root / "direct_fit.json").read_text())["order"]
    alternative = torch.tensor(direct)
    primary = torch.load(root / "effect_mask.pt", weights_only=True)["order"]
    roles = ["full"] + [f"{name}{k}" for name in ("direct", "causal") for k in WIDTHS]
    groups = [torch.arange(len(primary)), *[order[:k] for order in (alternative, primary) for k in WIDTHS]]
    semantic = torch.load(root / "semantic_fit.pt", weights_only=True)
    circuit, revision = load_circuit()
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed since training")
    pairs = row_files(root, "test_nominations")
    with budget(circuit.model, 3), (root / "direct_test.jsonl").open("x", buffering=1) as out:
        for word in cfg["histories"]["test"]:
            record = replay(circuit, word, pairs[word]["pair"], groups, semantic["heads"])
            write(
                out,
                dict(
                    history=word,
                    mass=record["mass"].tolist(),
                    effect={k: m.tolist() for k, m in zip(roles, record["delta"], strict=True)},
                ),
            )
            print("Same-packet direct-loss rank comparison", word, flush=True)
    from inkling_causal_ledger_edges import writer_audit

    with budget(circuit.model, 3):
        writer_audit(root, circuit, cfg["histories"], primary, semantic["heads"], matched=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--evaluate", action="store_true")
    a = p.parse_args()
    (evaluate if a.evaluate else fit)(a.root)
