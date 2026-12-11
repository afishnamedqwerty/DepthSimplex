"""Ephemeral FULL capture to fp16 memory-mapped shards under scratch/, plus massive-activation tracking.

Captures are regenerated from a checkpoint and stored token ids, consumed shard by shard, and deleted when
every declared consumer is done. Only fitted objects persist; the registry records each capture and deletion.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase0 import SCRATCH
from phase0.model.hooks import capture_hook, hooked


@dataclass
class Capture:
    root: Path
    sites: list[str]
    n_seq: int
    shard: int
    shapes: dict = field(default_factory=dict)
    consumers: set = field(default_factory=set)

    def shard_paths(self, site: str) -> list[Path]:
        return sorted((self.root / site).glob("shard*.npy"))

    def iter_shards(self, site: str):
        """Yield (first_sequence_index, fp16 memmap [n, T, ...])."""
        for i, p in enumerate(self.shard_paths(site)):
            meta = json.loads(p.with_suffix(".json").read_text())
            arr = np.memmap(p, dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
            yield i * self.shard, arr

    def load(self, site: str) -> np.ndarray:
        return np.concatenate([np.asarray(a) for _, a in self.iter_shards(site)])

    def release(self, consumer: str):
        self.consumers.discard(consumer)
        if not self.consumers:
            self.delete()

    def delete(self):
        if self.root.exists():
            shutil.rmtree(self.root)


@torch.no_grad()
def capture(model, tokens: np.ndarray, sites: list[str], tag: str, shard: int = 1024, batch: int = 256,
            positions=None, consumers=("default",), device="cuda") -> Capture:
    """Run ``model`` over ``tokens`` and write each site to scratch/<tag>/<site>/shard{k}.npy (fp16)."""
    root = SCRATCH / tag
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    cap = Capture(root, list(sites), len(tokens), shard, consumers=set(consumers))
    for k, s0 in enumerate(range(0, len(tokens), shard)):
        bufs: dict[str, list] = {s: [] for s in sites}
        for b0 in range(s0, min(s0 + shard, len(tokens)), batch):
            store: dict = {}
            tk = torch.as_tensor(tokens[b0:min(b0 + batch, s0 + shard, len(tokens))]).to(device)
            with hooked(model, [(s, capture_hook(store, positions, dtype=torch.float16)) for s in sites]):
                model(tk)
            for s in sites:
                bufs[s].append(store[s].cpu().numpy())
        for s in sites:
            arr = np.concatenate(bufs[s])
            d = root / s
            d.mkdir(exist_ok=True)
            p = d / f"shard{k:04d}.npy"
            mm = np.memmap(p, dtype=np.float16, mode="w+", shape=arr.shape)
            mm[:] = arr
            mm.flush()
            del mm
            p.with_suffix(".json").write_text(json.dumps({"shape": list(arr.shape)}))
            cap.shapes[s] = arr.shape[1:]
    return cap


@torch.no_grad()
def massive_activation_scan(model, tokens: np.ndarray, batch: int = 256, factor: float = 10.0,
                            device="cuda") -> pd.DataFrame:
    """Per residual site: RMS denominators, per-dimension max |x| at BOS and elsewhere, and flagged dims
    whose magnitude exceeds ``factor`` x the median dimension magnitude."""
    sites = model.residual_sites()
    norm_sites = [n for n in model.site_names() if n.startswith("norm_scale")]
    d = model.cfg.d_model
    mx_bos = {s: torch.zeros(d, device=device) for s in sites}
    mx_rest = {s: torch.zeros(d, device=device) for s in sites}
    mean_abs = {s: torch.zeros(d, device=device, dtype=torch.float64) for s in sites}
    norm_sum = {s: torch.zeros(2, device=device, dtype=torch.float64) for s in norm_sites}  # BOS, rest
    count = 0
    for b0 in range(0, len(tokens), batch):
        tk = torch.as_tensor(tokens[b0:b0 + batch]).to(device)
        store: dict = {}
        with hooked(model, [(s, capture_hook(store)) for s in sites + norm_sites]):
            model(tk)
        for s in sites:
            x = store[s].abs()
            mx_bos[s] = torch.maximum(mx_bos[s], x[:, 0].amax(0))
            mx_rest[s] = torch.maximum(mx_rest[s], x[:, 1:].amax((0, 1)))
            mean_abs[s] += x[:, 1:].double().sum((0, 1))
        for s in norm_sites:
            v = store[s][..., 0].double()
            norm_sum[s][0] += v[:, 0].sum()
            norm_sum[s][1] += v[:, 1:].sum()
        count += tk.shape[0]
    T = tokens.shape[1]
    rows = []
    for s in sites:
        ma = (mean_abs[s] / (count * (T - 1))).float()
        med = ma.median()
        flagged_rest = torch.nonzero(ma > factor * med).flatten().tolist()
        bos_med = mx_bos[s].median()
        flagged_bos = torch.nonzero(mx_bos[s] > factor * bos_med).flatten().tolist()
        rows.append({"site": s, "max_abs_bos": float(mx_bos[s].max()), "max_abs_rest": float(mx_rest[s].max()),
                     "median_dim_mean_abs": float(med), "flagged_dims": flagged_rest, "flagged_dims_bos": flagged_bos,
                     "n_flagged": len(flagged_rest), "n_flagged_bos": len(flagged_bos)})
    for s in norm_sites:
        rows.append({"site": s, "rms_denominator_bos": float(norm_sum[s][0] / count),
                     "rms_denominator_rest": float(norm_sum[s][1] / (count * (T - 1)))})
    return pd.DataFrame(rows)
