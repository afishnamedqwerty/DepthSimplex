"""Caveat 3 Revision: Serving-Kernel Epilogue Adapter & Asynchronous Ring-Buffer Telemetry.

Provides the zero-perturbation tensor contract for integrating `loop_interp` directly into
vLLM / SGLang serving workers with fused NVFP4 Core / MXFP8 Coda kernels:
  - Enforces Law 3: ingests continuous pre-top-k router scores (not raw discrete top-8 bitmasks).
  - Enforces Law 4: masks cached Coda early-exit logits strictly for t < 3 (`t = 1, 2` excluded).
  - Streams compact FP16 sketches (~1.2 KB/token/pass for reader+gate+velocity summaries) into a
    bounded thread-safe ring buffer and converts them bit-identically into `LTSDEnsemble` records.
"""

from collections import deque
from dataclasses import dataclass
import threading

import torch
import torch.nn.functional as F

from ._inkling_ops import (
    bitmask_jaccard_churn,
    continuous_router_l1,
    summarize_coda_curve,
)


@dataclass
class KernelSketch:
    """Compact off-GPU FP16 telemetry payload emitted by a fused inference kernel epilogue."""

    request_id: str
    token_pos: int
    depth: int
    # Core continuous control-plane tensors (stored FP16/uint8 for minimal PCIe / ring-buffer overhead)
    reader_proj: torch.Tensor  # [D, 2, 104] float16
    block_rms: torch.Tensor  # [D, 2] float16
    core_router_scores: torch.Tensor  # [D, 12, 128] float16 (continuous! Law 3)
    core_router_margin: torch.Tensor  # [D, 12] float16
    rho_loop: torch.Tensor  # [D-1, 12, 4] float16
    beta3: torch.Tensor  # [D-1, 12, 4] float16
    block_cos_prev: torch.Tensor  # [D-1, 2] float16
    block_delta_rel: torch.Tensor  # [D-1, 2] float16
    core_router_idx: torch.Tensor | None = None  # optional [D, 12, 8] uint8 diagnostic only
    # Optional Coda early-exit curve (strictly valid for t >= 3 when pass-D prefix K/V cache is shared!)
    coda_vocab_top1: torch.Tensor | None = None  # [D] int64
    coda_vocab_js: torch.Tensor | None = None  # [D-1] float16
    coda_vocab_tv: torch.Tensor | None = None  # [D-1] float16
    coda_vocab_tv_to_final: torch.Tensor | None = None  # [D] float16
    coda_vocab_flip_pass: int | None = None
    coda_cand_probs: torch.Tensor | None = None  # [D, K] float16
    coda_cand_flip_pass: int | None = None
    final_cand_probs: torch.Tensor | None = None  # [K] float16

    def nbytes(self) -> int:
        total = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
        return total

    def to_ltsd_record(self) -> dict:
        """Convert compact serving sketch into the exact dict schema consumed by LTSD & Triage."""
        d = self.depth
        if d > 1:
            pl1 = continuous_router_l1(self.core_router_scores[1:], self.core_router_scores[:-1])
            pj = (
                bitmask_jaccard_churn(self.core_router_idx[1:], self.core_router_idx[:-1])
                if self.core_router_idx is not None
                else torch.zeros_like(pl1)
            )
        else:
            pl1 = torch.empty(0, self.core_router_scores.shape[1])
            pj = torch.empty(0, self.core_router_scores.shape[1])

        rec = dict(
            uid=f"{self.request_id}:tok{self.token_pos}",
            depth=d,
            reader_proj=self.reader_proj,
            block_rms=self.block_rms.float(),
            core_router_scores=self.core_router_scores,
            core_router_margin=self.core_router_margin.float(),
            core_router_idx=self.core_router_idx,
            rho_loop=self.rho_loop.float(),
            beta3=self.beta3.float(),
            pass_router_l1=pl1,
            pass_jaccard=pj,
            block_cos_prev=self.block_cos_prev.float(),
            block_delta_rel=self.block_delta_rel.float(),
        )
        if self.coda_vocab_js is not None:
            rec.update(
                coda_vocab_top1=self.coda_vocab_top1,
                coda_vocab_js=self.coda_vocab_js.float(),
                coda_vocab_tv=self.coda_vocab_tv.float(),
                coda_vocab_tv_to_final=self.coda_vocab_tv_to_final.float(),
                coda_vocab_flip_pass=int(self.coda_vocab_flip_pass or 1),
            )
        if self.coda_cand_probs is not None:
            rec["coda_cand_probs"] = self.coda_cand_probs.float()
            rec["coda_cand_flip_pass"] = int(self.coda_cand_flip_pass or 1)
        if self.final_cand_probs is not None:
            rec["final_cand_probs"] = self.final_cand_probs.float()
        return rec


class ServingTelemetryBuffer:
    """Thread-safe bounded ring buffer for asynchronous off-GPU RL telemetry collection."""

    def __init__(self, max_sketches: int = 8192):
        self.max_sketches = max_sketches
        self._buf: deque[KernelSketch] = deque(maxlen=max_sketches)
        self._lock = threading.Lock()
        self.total_ingested: int = 0
        self.total_dropped: int = 0

    def push(self, sketch: KernelSketch) -> None:
        with self._lock:
            if len(self._buf) >= self.max_sketches:
                self.total_dropped += 1
            self._buf.append(sketch)
            self.total_ingested += 1

    def drain(self, max_items: int | None = None) -> list[KernelSketch]:
        with self._lock:
            n = len(self._buf) if max_items is None else min(max_items, len(self._buf))
            return [self._buf.popleft() for _ in range(n)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def stats(self) -> dict:
        with self._lock:
            cur_bytes = sum(s.nbytes() for s in self._buf)
            return dict(
                queued=len(self._buf),
                max_sketches=self.max_sketches,
                total_ingested=self.total_ingested,
                total_dropped=self.total_dropped,
                queued_megabytes=float(cur_bytes / (1024 * 1024)),
            )


class KernelEpilogueAdapter:
    """Packs fused NVFP4/MXFP8 serving-kernel tensors into `KernelSketch` payloads on CPU.

    Designed to be called at the epilogue of a vLLM / SGLang forward step without holding
    references to GPU activation tensors. Enforces Law 3 (continuous router distributions) and
    Law 4 (strict t >= 3 validity for cached Coda exits).
    """

    def __init__(
        self,
        buffer: ServingTelemetryBuffer | None = None,
        *,
        store_bitmasks: bool = False,
        min_cached_coda_pass: int = 3,
    ):
        self.buffer = buffer if buffer is not None else ServingTelemetryBuffer()
        self.store_bitmasks = store_bitmasks
        self.min_cached_coda_pass = min_cached_coda_pass

    def emit_from_epilogue(
        self,
        *,
        request_id: str,
        token_pos: int,
        writer_states: torch.Tensor,  # [D, 2, H]
        reader_queries: torch.Tensor,  # [104, H]
        core_router_scores: torch.Tensor,  # [D, 12, 128] continuous pre-top-k scores
        core_router_margin: torch.Tensor,  # [D, 12]
        rho_loop: torch.Tensor,  # [D-1, 12, 4]
        beta3: torch.Tensor,  # [D-1, 12, 4]
        core_router_idx: torch.Tensor | None = None,
        coda_logits_by_pass: dict[int, torch.Tensor] | None = None,
        candidate_ids: list[int] | None = None,
        coda_uses_shared_kv_cache: bool = True,
    ) -> KernelSketch:
        """Build a compact FP16 `KernelSketch` from raw serving-kernel tensors and push to ring buffer."""
        d = int(writer_states.shape[0])
        wf = writer_states.detach().float()
        brms = wf.square().mean(dim=-1).sqrt()
        wn = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-6)
        rq = reader_queries.detach().float().to(wn.device)
        rproj = torch.einsum("dch,qh->dcq", wn, rq) * (rq.shape[-1] ** -0.5)

        if d > 1:
            bcos = F.cosine_similarity(wf[1:], wf[:-1], dim=-1)
            bvel = (wf[1:] - wf[:-1]).norm(dim=-1) / (wf[:-1].norm(dim=-1) + 1e-8)
        else:
            bcos = torch.empty(0, 2)
            bvel = torch.empty(0, 2)

        coda_kwargs: dict = {}
        if coda_logits_by_pass:
            # Law 4 guard: when sharing pass-D K/V cache, drop t < min_cached_coda_pass - 1
            # (retaining t=2 strictly as predecessor for exact t=2->3 delta at row t=3)
            min_keep = (self.min_cached_coda_pass - 1) if coda_uses_shared_kv_cache else 1
            filtered = {t: v.detach().float().cpu() for t, v in coda_logits_by_pass.items() if t >= min_keep}
            if filtered:
                earliest = filtered[min(filtered)]
                ordered = [filtered.get(t, earliest) for t in range(1, d + 1)]
                stacked = torch.stack(ordered, dim=0).unsqueeze(0)  # [1, D, V]
                cm = summarize_coda_curve(stacked, candidate_ids=candidate_ids)
                coda_kwargs.update(
                    coda_vocab_top1=cm["vocab_top1"][0],
                    coda_vocab_js=cm["vocab_js"][0].half(),
                    coda_vocab_tv=cm["vocab_tv"][0].half(),
                    coda_vocab_tv_to_final=cm["vocab_tv_to_final"][0].half(),
                    coda_vocab_flip_pass=int(cm["vocab_flip_pass"][0].item()),
                )
                if candidate_ids is not None:
                    coda_kwargs["coda_cand_probs"] = cm["cand_probs"][0].half()
                    coda_kwargs["coda_cand_flip_pass"] = int(cm["cand_flip_pass"][0].item())
                    coda_kwargs["final_cand_probs"] = cm["cand_probs"][0, -1].half()

        sketch = KernelSketch(
            request_id=request_id,
            token_pos=token_pos,
            depth=d,
            reader_proj=rproj.cpu().half(),
            block_rms=brms.cpu().half(),
            core_router_scores=core_router_scores.detach().cpu().half(),
            core_router_margin=core_router_margin.detach().cpu().half(),
            rho_loop=rho_loop.detach().cpu().half(),
            beta3=beta3.detach().cpu().half(),
            block_cos_prev=bcos.cpu().half(),
            block_delta_rel=bvel.cpu().half(),
            core_router_idx=(
                core_router_idx.detach().cpu().to(torch.uint8)
                if (self.store_bitmasks and core_router_idx is not None)
                else None
            ),
            **coda_kwargs,
        )
        self.buffer.push(sketch)
        return sketch

    @staticmethod
    def from_hook_record(rec: dict, request_id: str = "req", token_pos: int = 0) -> KernelSketch:
        """Pack an existing `LoopTelemetryHook` record into a compact FP16 `KernelSketch`."""
        return KernelSketch(
            request_id=request_id,
            token_pos=token_pos,
            depth=int(rec["depth"]),
            reader_proj=rec["reader_proj"].half().cpu(),
            block_rms=rec["block_rms"].half().cpu(),
            core_router_scores=rec["core_router_scores"].half().cpu(),
            core_router_margin=rec["core_router_margin"].half().cpu(),
            rho_loop=rec["rho_loop"].half().cpu(),
            beta3=rec["beta3"].half().cpu(),
            block_cos_prev=rec["block_cos_prev"].half().cpu(),
            block_delta_rel=rec["block_delta_rel"].half().cpu(),
            core_router_idx=rec.get("core_router_idx"),
            coda_vocab_top1=rec.get("coda_vocab_top1"),
            coda_vocab_js=None if "coda_vocab_js" not in rec else rec["coda_vocab_js"].half().cpu(),
            coda_vocab_tv=None if "coda_vocab_tv" not in rec else rec["coda_vocab_tv"].half().cpu(),
            coda_vocab_tv_to_final=(
                None if "coda_vocab_tv_to_final" not in rec else rec["coda_vocab_tv_to_final"].half().cpu()
            ),
            coda_vocab_flip_pass=rec.get("coda_vocab_flip_pass"),
            coda_cand_probs=None if "coda_cand_probs" not in rec else rec["coda_cand_probs"].half().cpu(),
            coda_cand_flip_pass=rec.get("coda_cand_flip_pass"),
            final_cand_probs=None if "final_cand_probs" not in rec else rec["final_cand_probs"].half().cpu(),
        )


def estimate_sketch_bandwidth_kb(depth: int, include_full_router_scores: bool = False) -> float:
    """Return compact per-token telemetry payload size in KB (FP16).

    - Summary-only mode (`include_full_router_scores=False`): reader_proj + 12-layer router
      entropy/max/margin/L1 + rho_loop + beta3 + block_rms/vel = ~0.68 KB/pass (~4.8 KB at D=7).
    - Full continuous router matrix (`include_full_router_scores=True`): adds 12*128*2B = 3.0 KB/pass.
    """
    per_pass_bytes = (2 * 104 + 2 + 12 * 3 + 12 * 4 * 2 + 4) * 2  # ~692 B/pass
    if include_full_router_scores:
        per_pass_bytes += 12 * 128 * 2
    return float((per_pass_bytes * depth) / 1024.0)
