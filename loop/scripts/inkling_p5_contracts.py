"""Recheck archived F5 faults and P4 chronological acquisition using the current contracts."""

import json
from pathlib import Path
from unittest.mock import patch
import torch
from inkling_p3_pillars import serving, stress, read
from loop_interp import RolloutMonitorTrace, MultiTokenConfig, localize_decision_tokens


def replay(frames):
    out = []
    for row in frames:
        trace = RolloutMonitorTrace(row["uid"], 7)
        limit = min(row["eos_positions"], default=len(row["tokens"]) - 1)
        for i, t in enumerate(row["tokens"][: limit + 1]):
            trace.append(i, t, dict(depth=7, features=row["features"][i]))
        # P4 archived the three scalars rather than the complete hook tensors.
        with patch("loop_interp.multitoken._token_compute_scalars", lambda r: r["features"]):
            chosen = localize_decision_tokens(trace, MultiTokenConfig(top_k_tokens=4))
        flips = [i for i, t in enumerate(row["flips"][: limit + 1]) if t >= 3]
        positions = [item["token_pos"] for item in chosen]
        out.append(
            dict(
                uid=row["uid"],
                n=limit + 1,
                positions=positions,
                flips=len(flips),
                hits=len(set(flips) & set(positions)),
                random_expectation=len(flips) * len(chosen) / (limit + 1),
            )
        )
    return dict(
        rows=out,
        selected=sum(len(r["positions"]) for r in out),
        **{k: sum(r[k] for r in out) for k in ("n", "hits", "flips", "random_expectation")},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    maps = {
        d: {r["uid"]: r for r in read(Path(f"results/inkling_f5_multitask/f5_traj_d{d}.pt"))} for d in (1, 7)
    }
    s = dict(
        serving=serving(),
        sentinel=stress(maps),
        chronological=replay(json.loads(Path("../docs/p4_frames.json").read_text())),
    )
    Path("../docs/p5_contracts.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
