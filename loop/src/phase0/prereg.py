"""Preregistration files (prereg/stepN.yaml) and the deviations log (prereg/deviations.yaml).

A prereg file freezes primary statistics, thresholds and decision rules plus the sha256 of the analysis code that
computes them, before the step's models are analysed. Changes after results are seen are appended to the
deviations log with what changed, why, and both original and revised values.
"""
from __future__ import annotations

import hashlib
import time

import yaml

from phase0 import PREREG, ROOT


def code_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.encode())
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def freeze(step: str, content: dict, code: list[str]) -> dict:
    """Write prereg/<step>.yaml unless it already exists (frozen files are never rewritten)."""
    PREREG.mkdir(exist_ok=True)
    path = PREREG / f"{step}.yaml"
    if path.exists():
        return yaml.safe_load(path.read_text())
    doc = {"step": step, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "analysis_code": code,
           "analysis_code_sha256": code_hash(code), **content}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return doc


def load(step: str) -> dict:
    return yaml.safe_load((PREREG / f"{step}.yaml").read_text())


def deviation(step: str, what: str, why: str, original=None, revised=None, seen_results: bool = False) -> None:
    PREREG.mkdir(exist_ok=True)
    path = PREREG / "deviations.yaml"
    log = yaml.safe_load(path.read_text()) if path.exists() else []
    entry = {"step": step, "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "what": what, "why": why,
             "original": original, "revised": revised, "after_results_seen": seen_results}
    if not any(e.get("step") == step and e.get("what") == what for e in log):
        log.append(entry)
        path.write_text(yaml.safe_dump(log, sort_keys=False))
