"""Run registry (registry/runs.parquet) and content addressing.

run_id = sha256(resolved config JSON + git commit)[:16]. Rows are appended under a file lock so concurrent
jobs can register safely. Columns follow the spec's registry table.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd

from phase0 import REGISTRY, ROOT

COLUMNS = ["run_id", "kind", "name", "parent_run", "process", "model_cfg", "seeds", "env",
           "checkpoint_paths", "bayes_gap", "status", "prereg_hash", "created", "extra"]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def run_id_for(config: dict, commit: str | None = None) -> str:
    commit = commit or git_commit()
    return sha256_bytes((canonical(config) + commit).encode())[:16]


_ENV_CACHE: dict | None = None


def env_record() -> dict:
    global _ENV_CACHE
    if _ENV_CACHE is None:
        import torch

        rec = {"python": platform.python_version(), "torch": torch.__version__,
               "cuda": torch.version.cuda, "host": platform.node()}
        if torch.cuda.is_available():
            rec["gpu"] = torch.cuda.get_device_name(0)
        try:
            rec["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
        except Exception:
            rec["driver"] = "unknown"
        lock = ROOT / "uv.lock"
        rec["lockfile_sha256"] = file_hash(lock) if lock.exists() else None
        _ENV_CACHE = rec
    return _ENV_CACHE


def prereg_hash(step: int | str) -> str | None:
    p = ROOT / "prereg" / f"step{step}.yaml"
    return file_hash(p)[:16] if p.exists() else None


def register(kind: str, name: str, config: dict, *, parent_run: str | None = None, process: str | None = None,
             model_cfg: dict | None = None, seeds: dict | None = None, checkpoint_paths: dict | None = None,
             bayes_gap=None, status: str = "completed", prereg: str | None = None, extra: dict | None = None,
             run_id: str | None = None) -> str:
    REGISTRY.mkdir(parents=True, exist_ok=True)
    rid = run_id or run_id_for({"kind": kind, "name": name, **config})
    row = {"run_id": rid, "kind": kind, "name": name, "parent_run": parent_run, "process": process,
           "model_cfg": canonical(model_cfg) if model_cfg is not None else None,
           "seeds": canonical(seeds) if seeds is not None else None, "env": canonical(env_record()),
           "checkpoint_paths": canonical(checkpoint_paths) if checkpoint_paths is not None else None,
           "bayes_gap": canonical(bayes_gap) if bayes_gap is not None else None, "status": status,
           "prereg_hash": prereg, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "extra": canonical(extra) if extra is not None else None}
    path = REGISTRY / "runs.parquet"
    lock = REGISTRY / ".lock"
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if path.exists():
            df = pd.read_parquet(path)
            older = (df["name"] == name) & (df["kind"] == kind) & (df["status"] != "superseded")
            df.loc[older, "status"] = "superseded"  # reason: re-run of the same job (newest row is authoritative)
            df = pd.concat([df, pd.DataFrame([row], columns=COLUMNS)], ignore_index=True)
        else:
            df = pd.DataFrame([row], columns=COLUMNS)
        df.to_parquet(path, index=False)
        fcntl.flock(lf, fcntl.LOCK_UN)
    return rid


def load_registry() -> pd.DataFrame:
    path = REGISTRY / "runs.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
