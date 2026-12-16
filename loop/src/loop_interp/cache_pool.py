"""Append-only attention summaries for fixed external cache readers.

Each instance represents one immutable prefix for one fixed set of readout
weights. Fork by retaining the old object. Eviction, prefix edits, or changes
to the weights require recomputation from an appropriate saved prefix.
"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class AttentionSummary:
    maximum: torch.Tensor
    mass: torch.Tensor
    weighted_value: torch.Tensor
    weighted_score: torch.Tensor

    @classmethod
    def from_chunk(cls, keys, values, queries, projections, valid):
        """K,V [batch,layer,head,time,width], Q,P [layer,head,query,width], mask [batch,time]."""
        if (
            keys.ndim != 5
            or values.shape != keys.shape
            or queries.ndim != 4
            or queries.shape != projections.shape
        ):
            raise ValueError("Invalid cache or reader dimensions")
        b, l, h, t, d = keys.shape
        if (
            queries.shape[:2] != (l, h)
            or queries.shape[-1] != d
            or t < 1
            or valid.shape != (b, t)
            or valid.dtype != torch.bool
        ):
            raise ValueError("Incompatible reader or mask")
        mask = valid[:, None, None, None, :]
        s = torch.einsum("lhmd,blhtd->blhmt", queries.float(), keys.float()) * d**-0.5
        v = torch.einsum("lhmd,blhtd->blhmt", projections.float(), values.float())
        m = s.masked_fill(~mask, -torch.inf).amax(-1)
        a = torch.exp((s - m.unsqueeze(-1)).masked_fill(~mask, -torch.inf))
        return cls(m, a.sum(-1), (a * v.masked_fill(~mask, 0)).sum(-1), (a * s.masked_fill(~mask, 0)).sum(-1))

    def merge(self, other):
        """Merge disjoint sets of keys. A fully padded chunk contributes zero mass."""
        if self.mass.shape != other.mass.shape:
            raise ValueError("Incompatible summaries")
        m = torch.maximum(self.maximum, other.maximum)

        def weight(part):
            return torch.exp(torch.where(part.mass > 0, part.maximum - m, -torch.inf))

        a, b = weight(self), weight(other)
        return AttentionSummary(
            m,
            *[
                a * x + b * y
                for x, y in zip(
                    (self.mass, self.weighted_value, self.weighted_score),
                    (other.mass, other.weighted_value, other.weighted_score),
                    strict=True,
                )
            ],
        )

    def features(self):
        if not torch.all(self.mass > 0):
            raise ValueError("No observed tokens")
        return torch.cat(
            (
                (self.weighted_value / self.mass).flatten(1),
                (self.maximum + self.mass.log() - self.weighted_score / self.mass).flatten(1),
            ),
            dim=1,
        )
