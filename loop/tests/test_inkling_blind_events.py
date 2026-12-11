"""Guard timing, causal event labels, and pre-answer observation inputs."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inkling_blind_events import recipe
from inkling_blind_events_score import active_opposite, effects, event, features, timed


def test_transient_pulse_restores_the_original_cache_next_window():
    case = dict(family="pulse", origin=0, onset=1, strength=0.7)
    assert [recipe(case, t) for t in range(3)] == [(0, 0, 0.0), (2, 0, 0.7), (0, 0, 0.0)]


def test_causal_event_requires_both_oriented_effects_and_candidate_mass():
    r = dict(
        recipient=0, candidate_ids=[11, 12], stage=1,
        audit=dict(family="pulse", onset=1),
        outcomes={
            "reset": dict(token=[11, 12], p=[0.8, 0.2], mass=[0.9, 0.9]),
            "target": dict(token=[11, 12], p=[0.7, 0.3], mass=[0.9, 0.9]),
        },
    )
    assert active_opposite(r)
    np.testing.assert_allclose(effects(r), [0.1, 0.1])
    assert event(r)
    r["outcomes"]["target"]["mass"][0] = 0.3
    assert not event(r)


def test_sensor_inputs_exclude_the_recipe_and_future_measurements():
    r = dict(
        recipient=0, stage=0, clean=dict(p=[0.8, 0.2], mass=[0.9, 0.9]),
        activation=np.arange(4 * 16 * 18).reshape(4, 16, 18),
    )
    a = features(r, "all", list(range(16)))
    b = features(dict(r, audit={"onset": 0}, outcomes={"target": {"p": [0.1, 0.9]}}),
                 "all", list(range(16)))
    np.testing.assert_array_equal(a, b)


def test_early_alarm_does_not_count_as_exact_onset():
    rows = [dict(group=2, episode=1, stage=i) for i in range(3)]
    d = timed(rows, [False, True, False], [True, True, False])
    assert d["early_alarm"] == 1
    assert d["exact_onset"] == 0
    assert d["ever_hit"] == 1
