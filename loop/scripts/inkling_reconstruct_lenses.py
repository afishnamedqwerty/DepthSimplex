"""Compare raw, tuned, and contextual coda readouts on held-out continuation prefixes."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_reassess_clean import load_inputs
from inkling_reconstruct_cot import EPISODES
from inkling_reconstruct import BRANCHES
from inkling_transition import probe
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget, trace


def suffix(row, indices):
    return torch.cat((row["tokens"], row["tokens"].new_tensor([row["ids"][j] for j in indices])))


@torch.no_grad()
def fit_lenses(model, rows):
    train = [r for r in rows.values() if r["role"] == "design"]
    result = []
    for stage in (1, 2):
        h = []
        y = []
        for j in range(0, len(train), 7):
            batch = train[j : j + 7]
            toks = torch.stack(
                [suffix(r, BRANCHES[(j + i) % len(BRANCHES)][:stage]) for i, r in enumerate(batch)]
            )
            x, z, _ = read_forward(model, toks)
            h.append(x[:, 1::2].float().cpu())
            logs = torch.stack([z[i, r["ids"]].cpu() for i, r in enumerate(batch)])
            y.append(logs.log_softmax(-1))
        x, y = torch.cat(h), torch.cat(y)
        result.append([probe(v, y, 0.20) for v in x.unbind(dim=1)])
    return result


@torch.no_grad()
def evaluate(model, rows, depth, tuned):
    records = []
    for name, branch in EPISODES:
        row = rows[name]
        for stage in (1, 2):
            tokens = suffix(row, BRANCHES[branch][:stage])[None]
            out = trace(model, tokens, depth, coda_depths=tuple(range(1, depth + 1)))
            native = out["logits"][row["ids"]].softmax(-1)
            core = model.model.language_model
            xs = out["states"][:, 1]
            norm = core.norm(xs.to(model.lm_head.weight)).to(model.lm_head.weight)
            candidate_weight = model.lm_head.weight[row["ids"]]
            direct = model.logit_softcap(F.linear(norm, candidate_weight).float()).softmax(-1).cpu()
            calibrated = torch.stack(
                [x.float() @ w + b for x, (w, b) in zip(xs, tuned[stage - 1], strict=True)]
            ).softmax(-1)
            early = torch.stack([out["coda_logits"][p][row["ids"]] for p in range(1, depth + 1)]).softmax(-1)
            records.append(
                dict(
                    history=name,
                    observations=BRANCHES[branch][:stage],
                    native=native.tolist(),
                    raw=direct.tolist(),
                    tuned=calibrated.tolist(),
                    coda=early.tolist(),
                )
            )
    native = torch.tensor([r["native"] for r in records])
    mean = {
        k: ((torch.tensor([r[k] for r in records]) - native[:, None]).abs().sum(-1).mean(0) / 2).tolist()
        for k in ("raw", "tuned", "coda")
    }
    return dict(depth=depth, count=len(records), candidate_tv=mean, cases=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 7])
    a = p.parse_args()
    model, rows, _, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    for depth in a.depths:
        with budget(model, depth):
            result = evaluate(model, rows, depth, fit_lenses(model, rows))
        (a.out / f"depth{depth}" / "forecast_lenses.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Forecast lenses verified", depth, flush=True)


if __name__ == "__main__":
    main()
