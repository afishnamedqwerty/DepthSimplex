"""Verify grouped attention summaries on retained P8 K/V against P8's dense implementation."""

import json
from pathlib import Path
import torch
from inkling_p8_simulator import OUT_DIR, CacheVirtualReader
from loop_interp.cache_pool import AttentionSummary


@torch.no_grad()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(905)
    model = CacheVirtualReader().eval()
    panel = torch.load(OUT_DIR / "kv_caches.pt", mmap=True, map_location="cpu", weights_only=False)
    results = {}
    for d in ["d1", "d2"]:
        largest = 0.0
        pred = 0.0
        for j in range(0, 256, 16):
            k, v = [panel[s + "_" + d][j : j + 16].float() for s in ("K", "V")]
            lens = torch.tensor(panel["len_" + d][j : j + 16])
            feat = []
            handle = model.norm.register_forward_pre_hook(lambda m, a: feat.append(a[0]))
            try:
                ref = model(k, v, lens)
            finally:
                handle.remove()
            state = None
            for start in range(0, k.shape[-2], 11):
                indices = torch.arange(start, min(start + 11, k.shape[-2]))
                part = AttentionSummary.from_chunk(
                    k[:, :, :, indices],
                    v[:, :, :, indices],
                    model.queries,
                    model.val_proj,
                    indices[None, :] < lens[:, None],
                )
                state = part if state is None else state.merge(part)
            y = state.features()
            largest = max(largest, float((y - feat[0]).abs().max()))
            pred = max(pred, float((model.head(model.norm(y)).flatten() - ref).abs().max()))
        results[d] = dict(max_feature_error=largest, max_logit_error=pred)
    Path("../docs/p9_stream.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    check()
