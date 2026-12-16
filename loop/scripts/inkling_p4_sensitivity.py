"""Post hoc P4 sensitivity analyses. Does not change the frozen capture plan."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def sensitivity(plan, frames, mode):
    data = []
    for row in frames:
        mask = np.arange(len(row["tokens"])) <= min(row["eos_positions"], default=23)
        matched = np.array(row["tokens"]) == np.array(row["final"])
        if mode == "exclude_mismatched_rollouts" and not matched.all():
            continue
        if mode == "exclude_mismatched_positions":
            mask &= matched
        raw = np.array(row["features"])[mask]
        z = (raw - raw.mean(0)) / raw.std(0).clip(min=1e-4)
        data.append(
            dict(
                uid=row["uid"],
                mixed=z @ np.array([-0.65, 0.25, 0.1]),
                negative=-raw[:, 0],
                position=np.array(plan["position"][row["family"]])[mask],
                flips=np.array(row["flips"])[mask] >= 3,
            )
        )
    y = np.concatenate([r["flips"] for r in data])
    report = dict(rollouts=len(data), tokens=len(y), flips=int(y.sum()), scores={})
    for name in ("mixed", "negative", "position"):
        hits = []
        for r in data:
            chosen = np.argsort(-r[name], kind="stable")[:4]
            hits.append(int(r["flips"][chosen].sum()))
        s = np.concatenate([r[name] for r in data])
        report["scores"][name] = dict(
            auc=float(roc_auc_score(y, s)), hits=sum(hits), selections=len(data) * 4
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    frames = json.loads((args.folder / "p4_frames.json").read_text())
    plan = json.loads((args.folder / "p4_plan.json").read_text())
    out = {
        m: sensitivity(plan, frames, m)
        for m in ("through_eos", "exclude_mismatched_positions", "exclude_mismatched_rollouts")
    }
    (args.folder / "p4_sensitivity.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
