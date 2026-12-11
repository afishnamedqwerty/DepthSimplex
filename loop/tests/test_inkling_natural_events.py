"""Check spatiotemporal coverage and the independent signed audit gate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inkling_natural_events import grid, mask_for
from inkling_natural_events_score import operational


def test_windows_tile_prefix_by_query_without_intersections():
    windows = grid(17)
    assert len(windows) == 9
    covered = sum(mask_for([w], 17, 6) for w in windows)
    assert (covered == 1).all()
    assert mask_for([windows[-1]], 17, 6).nonzero().tolist() == [[4, 16], [5, 16]]


def test_effect_gate_checks_both_bits_the_same_rule_sham_and_literal_match():
    reference = dict(p=[0.8, 0.2], mass=[0.6, 0.7], token=[11, 12])
    perturbation = dict(p=[0.69, 0.28], mass=[0.6, 0.7], token=[11, 12])
    row = dict(index=0, baseline=reference, opposite=perturbation, sham=reference, sham_baseline=reference)
    context = dict(mode=0, ids=[11, 12], same_literal=[False])
    assert operational(row, context, 0.05)
    assert not operational(row, context, 0.1)
    assert not operational(row, context, 0.05, require_literal=True)
    assert not operational(dict(row, sham=perturbation), context, 0.05)
