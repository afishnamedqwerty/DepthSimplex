"""CPU regression checks on the matched TML-d24 panels and frozen transfer policy."""

import hashlib
import json
from pathlib import Path

import pytest

from inkling_p3_score import analyze
import inkling_p4_position_transfer as transfer

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def read_panels():
    return [
        json.loads(p.read_text())
        for p in sorted((ROOT / "loop/results/inkling_p3_matched").glob("[0-9]*.json"))
    ]


def controls():
    return json.loads((DOCS / "p3_controls.json").read_text())


def test_replay_endpoint_identity():
    result = analyze(read_panels(), controls())
    old = result["P1_admitted"]["legacy"]
    assert old["candidate_flips"] == 58 and old["unrestricted_flips"] == 0
    assert old["frozen_6of6_hits"] == 10 and old["supported"] == 0
    aligned = result["P1_admitted"]["slot"]
    assert aligned["unrestricted_flips"] == 72 and aligned["candidate_flips"] == 70
    assert aligned["frozen_6of6_hits"] == 17
    assert result["routes"]["now"]["resolved"] == 64
    assert result["routes"]["now"]["contrast"]["matched_core"]["mean"] == pytest.approx(0.0665071, abs=1e-6)
    assert result["mask_ceiling"]["hindsight_best_of_13"]["at_most_5"] == 58


def test_duplicate_operand_rejected():
    panels = read_panels()
    with pytest.raises(AssertionError):
        analyze(panels[:-1] + panels[:1], controls())


def test_misaligned_suffix_rejected():
    panels = read_panels()
    panels[0]["endpoints"]["spaced"]["suffix"].pop()
    with pytest.raises(AssertionError):
        analyze(panels, controls())


def test_frozen_p4_plan_and_chronological_cap():
    plan = json.loads((DOCS / "p4_plan.json").read_text())
    assert plan["code_sha256"] == hashlib.sha256(Path(transfer.__file__).read_bytes()).hexdigest()
    # Every token qualifies. The only late change is after the fourth acquisition.
    trace = [
        dict(
            uid=uid,
            family=family,
            tokens=[3] * 24,
            final=[3] * 24,
            flips=[1] * 23 + [4],
            eos_positions=[],
            features=[[0, 0, 0]] * 24,
        )
        for uid, family, _, _ in plan["prompts"]
    ]
    scores = transfer.evaluate(plan, trace)["pass_3_plus"]["chronological_rho"]["all"]
    assert scores["selections"] == 48 and scores["hits"] == 0


def test_transfer_reproducible():
    design = json.loads((DOCS / "p4_plan.json").read_text())
    frames = json.loads((DOCS / "p4_frames.json").read_text())
    reported = json.loads((DOCS / "p4_transfer.json").read_text())
    assert transfer.evaluate(design, frames) == reported
