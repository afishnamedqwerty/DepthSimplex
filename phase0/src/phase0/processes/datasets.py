"""Materialized datasets: fixed held-out evaluation sequences and probe splits, keyed by process hash.

Training data is never stored: it streams from ``mess3.sample_batch`` keyed by (data seed, step).
"""
from __future__ import annotations

import json

import numpy as np

from phase0 import DATA
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process, counter_rng, to_model_tokens

EVAL_DATA_SEED = 999_999  # disjoint from every training data seed (1000 + seed)
EVAL_STREAM, PROBE_STREAM, ANALYSIS_STREAM = 1, 2, 3


def process_dir(process: Process):
    d = DATA / f"{process.name}_{process.hash}"
    d.mkdir(parents=True, exist_ok=True)
    meta = d / "process.json"
    if not meta.exists():
        meta.write_text(json.dumps({**process.to_dict(), "hash": process.hash}, indent=1))
    return d


def _materialize(process: Process, n: int, stream: int, with_beliefs: bool):
    raw, comp = process.sample(n, process.context - 1, counter_rng(EVAL_DATA_SEED, 0, stream))
    out = {"tokens": to_model_tokens(raw), "component": comp.astype(np.int8)}
    losses, beliefs = [], []
    for i in range(0, n, 512):
        f = run_filter(process, raw[i:i + 512])
        losses.append(f["loss"].astype(np.float32))
        if with_beliefs:
            beliefs.append(f["b"].astype(np.float32))
    out["bayes_loss"] = np.concatenate(losses)  # [n, L] loss of token t given x_<t
    if with_beliefs:
        out["belief"] = np.concatenate(beliefs)  # [n, L+1, S] aligned with positions
    return out


def eval_set(process: Process, n: int = 4096) -> dict:
    """Held-out loss set (fixed across all runs on a process)."""
    path = process_dir(process) / f"eval_{n}.npz"
    if not path.exists():
        np.savez(path, **_materialize(process, n, EVAL_STREAM, False))
    return dict(np.load(path))


def probe_set(process: Process, n: int = 2048) -> dict:
    """Probe split used for the training-time belief R² (emergence tracking only)."""
    path = process_dir(process) / f"probe_{n}.npz"
    if not path.exists():
        np.savez(path, **_materialize(process, n, PROBE_STREAM, True))
    return dict(np.load(path))


def analysis_set(process: Process, n: int, name: str = "analysis", stream: int = ANALYSIS_STREAM) -> dict:
    """Held-out natural sequences for readouts, tuning maps and Set D (beliefs included)."""
    path = process_dir(process) / f"{name}_{n}.npz"
    if not path.exists():
        np.savez(path, **_materialize(process, n, stream, True))
    return dict(np.load(path))
