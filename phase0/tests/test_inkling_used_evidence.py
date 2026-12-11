"""Check the grouped-head decomposition and the norm-matched read complement."""

from pathlib import Path

import torch


def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from inkling_used_evidence import matched_value_edit, weighted_reads

    return matched_value_edit, weighted_reads


def test_grouped_values_sum_to_native_attention(monkeypatch):
    _, weighted_reads = reader(monkeypatch)
    generator = torch.Generator().manual_seed(48)
    scores = torch.randn(4, 6, 5, generator=generator).softmax(-1)
    values = torch.randn(4, 2, 5, 11, generator=generator)
    expected = (scores[:, :, None] @ values.repeat_interleave(3, 1)).transpose(1, 2).flatten(2)[:, 0]
    torch.testing.assert_close(weighted_reads(scores, values).sum(1), expected)


def test_query_specific_complement_keeps_coordinates_and_matches_write_norm(monkeypatch):
    split, weighted_reads = reader(monkeypatch)
    gen = torch.Generator().manual_seed(49)
    source = torch.randn(1, 2, 3, 8, generator=gen).repeat(4, 1, 1, 1)
    dest = torch.randn(1, 2, 3, 8, generator=gen).repeat(4, 1, 1, 1)
    weights = torch.randn(1, 4, 3, generator=gen).softmax(-1).repeat(4, 1, 1)
    gate = torch.randn(1, 32, generator=gen).sigmoid().repeat(4, 1)
    output = torch.randn(24, 32, generator=gen)
    projection = output.T @ torch.randn(24, 5, generator=gen)
    edited = split(weights, gate, projection, output, source, dest, torch.arange(4))
    contributions = weighted_reads(weights, edited - source) * gate[:, None]
    torch.testing.assert_close(edited[0], dest[0])
    torch.testing.assert_close(edited[3], source[3])
    torch.testing.assert_close(contributions[2] @ projection, torch.zeros(3, 5), atol=2e-5, rtol=0)
    norm = (contributions.sum(1) @ output.T).norm(dim=1)
    torch.testing.assert_close(norm[1:3], norm[0].expand(2))
