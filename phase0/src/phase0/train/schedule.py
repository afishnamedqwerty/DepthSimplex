"""Checkpoint schedules: step 0 (initialization), 40 log-spaced steps, and the final step."""
from __future__ import annotations

import numpy as np


def log_spaced_steps(total: int, n: int = 40) -> list[int]:
    """``n`` distinct integer steps, log-spaced in [1, total]; collisions at the low end are pushed up."""
    raw = np.geomspace(1, total, n)
    out: list[int] = []
    for v in raw:
        s = int(round(v))
        if out and s <= out[-1]:
            s = out[-1] + 1
        out.append(min(s, total))
    out = sorted(set(out))
    return out


def checkpoint_steps(total: int, n: int = 40) -> list[int]:
    """Step 0 (random init, used as the readout-lift baseline), n log-spaced steps, and ``total``."""
    return sorted(set([0] + log_spaced_steps(total, n) + [total]))


def extension_steps(start: int, total: int, every: int = 5000) -> list[int]:
    """Checkpoints added when a Q1 run is extended past its planned length."""
    return list(range(start + every, total + 1, every))
