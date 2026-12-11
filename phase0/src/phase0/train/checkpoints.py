"""Checkpoint IO (safetensors) and run-directory layout.

runs/<group>/<run_name>/
    config.json                   resolved config (process, model, train, seeds)
    seed{s}/step{N:06d}.safetensors
    metrics.jsonl                 eval rows every eval_every steps
    manifest.json                 checkpoint paths + sha256, status, final metrics
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from phase0 import RUNS
from phase0.model.transformer import ModelConfig, Transformer
from phase0.registry import file_hash


def run_dir(group: str, name: str) -> Path:
    return RUNS / group / name


def save_state(state: dict[str, torch.Tensor], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous().cpu() for k, v in state.items()}, str(path))
    return file_hash(path)


def ckpt_path(rdir: Path, seed: int, step: int) -> Path:
    return rdir / f"seed{seed}" / f"step{step:06d}.safetensors"


def list_checkpoints(rdir: Path, seed: int) -> list[int]:
    return sorted(int(p.stem[4:]) for p in (rdir / f"seed{seed}").glob("step*.safetensors"))


def load_config(rdir: Path) -> dict:
    return json.loads((rdir / "config.json").read_text())


def load_model(rdir: Path, seed: int, step: int | None = None, device="cuda") -> Transformer:
    cfg = load_config(rdir)
    mcfg = ModelConfig(**cfg["model"])
    model = Transformer(mcfg)
    if step is None:
        step = list_checkpoints(rdir, seed)[-1]
    sd = load_file(str(ckpt_path(rdir, seed, step)))
    model.load_state_dict(sd)
    return model.to(device).eval()


def manifest(rdir: Path) -> dict:
    p = rdir / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_manifest(rdir: Path, data: dict) -> None:
    (rdir / "manifest.json").write_text(json.dumps(data, indent=1, default=str))
