"""Matching must preserve the prefix-only and four-bucket controls."""

from inkling_native_matching import freeze_pairs


def test_four_bucket_matching_rejects_confidence_leakage():
    rows = [
        dict(word="ABCAABCA", split="test", regime=0),
        dict(word="BCABABCA", split="test", regime=1),
    ]
    observed = {
        "ABCAABCA": dict(probabilities=[0.2, 0.3, 0.5], candidate_mass=0.9),
        "BCABABCA": dict(probabilities=[0.2, 0.3, 0.5], candidate_mass=0.8),
    }
    permissive = freeze_pairs(rows, observed)
    assert len(permissive) == 1
    assert permissive[0]["native_immediate_tv"] == 0
    assert permissive[0]["immediate_four_bucket_tv"] > 9.99
    assert freeze_pairs(rows, observed, full_buckets=True) == []
    observed["BCABABCA"]["candidate_mass"] = 0.899
    exact = freeze_pairs(rows, observed, full_buckets=True)
    assert len(exact) == 1
    assert exact[0]["immediate_four_bucket_tv"] < 0.11
    assert exact == freeze_pairs(list(reversed(rows)), observed, full_buckets=True)
