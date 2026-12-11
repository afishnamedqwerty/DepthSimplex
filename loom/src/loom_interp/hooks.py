"""Zero-perturbation dual-stream telemetry hooks for LoomFormer / LoomPythia (arXiv:2611.30634).

Captures continuous per-layer trajectories across layers l = 1..L separating:
  1. Vector Stream (Control): state RMS, layer-to-layer cosine & relative velocity
  2. Per-Token Matrix Memory Stream (Content): Frobenius norm, spectral entropy / effective rank,
     and layer-to-layer matrix velocity
  3. Vertical Circuit Rewiring: dual-stream injection ratio rho_loom, vertical attention / MRead /
     MWrite gate norms, and continuous layer-to-layer vertical churn
  4. Optional Early-Exit Logit Curve: unembedding projection per layer (with configurable min_exit_layer
     masking analogous to Inkling's t >= 3 Coda rule).
"""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import LoomArchMap, get_submodule_by_path, inspect_loom_architecture


def tv_points(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 50.0 * (p.float() - q.float()).abs().sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p.float().clamp_min(eps)
    q = q.float().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=-1) + (q * (q.log() - m.log())).sum(dim=-1))


def _matrix_spectral_stats(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summarize per-token matrix memory [B, R, C] -> (frob_norm, eff_rank, top1_energy_ratio)."""
    mf = mat.float()
    if mf.ndim == 2:
        mf = mf.unsqueeze(-1)
    elif mf.ndim > 3:
        mf = mf.reshape(mf.shape[0], mf.shape[1], -1)
    frob = mf.flatten(1).norm(dim=-1)
    # Compact singular values (fast on per-token memory matrices)
    sv = torch.linalg.svdvals(mf)  # [B, min(R, C)]
    energy = sv.square()
    p = energy / energy.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(dim=-1)
    eff_rank = ent.exp()
    top1_ratio = p[:, 0]
    return frob, eff_rank, top1_ratio


def _extract_stream_tensors(output, seqlen: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Robustly unpack a LoomFormer layer output into (vector_last [B, H], matrix_last [B, ...]).

    Handles both single-stream `(hidden, ...)` (mHC/standard Pythia) and dual-stream
    `(hidden, matrix_mem, ...)` or dict outputs containing a 4D `[B, S, R, C]` / 3D matrix state.
    """
    tensors: list[torch.Tensor] = []
    if isinstance(output, torch.Tensor):
        tensors = [output]
    elif isinstance(output, (tuple, list)):
        tensors = [x for x in output if isinstance(x, torch.Tensor)]
    elif isinstance(output, dict):
        for k in ("hidden_states", "vector_stream", "matrix_memory", "memory", "matrix_stream"):
            v = output.get(k)
            if isinstance(v, torch.Tensor):
                tensors.append(v)

    vec, mat = None, None
    for t in tensors:
        if t.ndim == 3 and t.shape[1] == seqlen and vec is None:
            vec = t[:, -1].detach().float()
        elif t.ndim >= 4 and t.shape[1] == seqlen and mat is None:
            mat = t[:, -1].detach().float()
        elif t.ndim == 3 and t.shape[1] != seqlen and mat is None and vec is not None:
            # Per-token carried matrix memory [B, R, C] (already at last token or single-step)
            mat = t.detach().float()
    return vec, mat


@dataclass
class LoomHookConfig:
    """Configuration for LoomTelemetryHook."""

    capture_early_exit: bool = True
    min_exit_layer: int = 0  # Mask early-exit features below this 0-based layer (analogous to t>=3)
    pos_mode: str = "entry_exit"  # "entry_exit" (l, L-l) | "dual" (l, L-l, l/L) | "phase" (l/L)


class LoomTelemetryHook:
    """Attach zero-perturbation dual-stream (Vector + Matrix Memory) hooks to a LoomFormer model."""

    def __init__(self, model, config: LoomHookConfig | None = None, arch_map: LoomArchMap | None = None):
        self.model = model
        self.config = config or LoomHookConfig()
        self.arch = arch_map or inspect_loom_architecture(model)
        self.layers = get_submodule_by_path(model, self.arch.layer_list_path)
        self.final_norm = (
            get_submodule_by_path(model, self.arch.final_norm_path) if self.arch.final_norm_path else None
        )
        self.lm_head = get_submodule_by_path(model, self.arch.lm_head_path) if self.arch.lm_head_path else None

    @torch.no_grad()
    def capture(
        self,
        tokens: torch.Tensor,
        *,
        candidate_ids: list[int] | None = None,
        capture_early_exit: bool | None = None,
    ) -> list[dict]:
        """Run one forward pass and emit one compact per-layer dual-stream telemetry dict per batch item."""
        do_exit = self.config.capture_early_exit if capture_early_exit is None else capture_early_exit
        bsz, seqlen = tokens.shape
        n_layers = len(self.layers)

        vec_states: list[torch.Tensor] = []
        mat_states: list[torch.Tensor | None] = []
        vertical_norms: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers)}

        def make_layer_hook(lidx: int):
            def hook(mod, args, out):
                vec, mat = _extract_stream_tensors(out, seqlen)
                if vec is None:
                    raise RuntimeError(f"Layer {lidx} did not emit a [B, S, H] vector stream tensor")
                vec_states.append(vec.cpu())
                mat_states.append(None if mat is None else mat.cpu())
            return hook

        def make_vert_hook(lidx: int):
            def hook(mod, args, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor):
                    if t.ndim >= 3 and t.shape[1] == seqlen:
                        t_last = t[:, -1].detach().float()
                    else:
                        t_last = t.detach().float()
                    vertical_norms[lidx].append(t_last.reshape(bsz, -1).norm(dim=-1).cpu())
            return hook

        with ExitStack() as hooks:
            for lidx, layer in enumerate(self.layers):
                hooks.callback(layer.register_forward_hook(make_layer_hook(lidx)).remove)
                layer_prefix = f"{self.arch.layer_list_path}.{lidx}."
                for vpath in self.arch.vertical_modules:
                    if vpath.startswith(layer_prefix):
                        vmod = get_submodule_by_path(self.model, vpath)
                        hooks.callback(vmod.register_forward_hook(make_vert_hook(lidx)).remove)

            out = self.model(input_ids=tokens, use_cache=False)
            logits_raw = out.logits if hasattr(out, "logits") else out[0]
            final_logits = logits_raw[:, -1].detach().float().cpu()

        # Vector stream trajectory: [B, L, H]
        vecs = torch.stack(vec_states, dim=1)
        vec_rms = vecs.square().mean(dim=-1).sqrt()  # [B, L]
        if n_layers > 1:
            vec_cos = F.cosine_similarity(vecs[:, 1:], vecs[:, :-1], dim=-1)  # [B, L-1]
            vec_vel = (vecs[:, 1:] - vecs[:, :-1]).norm(dim=-1) / (vecs[:, :-1].norm(dim=-1) + 1e-8)
        else:
            vec_cos = torch.empty(bsz, 0)
            vec_vel = torch.empty(bsz, 0)

        # Matrix memory stream trajectory (zero-filled cleanly on single-stream mHC/Pythia baselines)
        has_mat = any(m is not None for m in mat_states)
        mat_frob = torch.zeros(bsz, n_layers)
        mat_rank = torch.zeros(bsz, n_layers)
        mat_top1 = torch.zeros(bsz, n_layers)
        mat_vel = torch.zeros(bsz, max(0, n_layers - 1))
        mat_cos = torch.ones(bsz, max(0, n_layers - 1))

        if has_mat:
            prev_m = None
            for lidx, m in enumerate(mat_states):
                if m is None:
                    continue
                frob, erank, t1 = _matrix_spectral_stats(m)
                mat_frob[:, lidx] = frob
                mat_rank[:, lidx] = erank
                mat_top1[:, lidx] = t1
                if prev_m is not None and prev_m.shape == m.shape and lidx > 0:
                    pf = prev_m.reshape(bsz, -1)
                    cf = m.reshape(bsz, -1)
                    mat_vel[:, lidx - 1] = (cf - pf).norm(dim=-1) / (pf.norm(dim=-1) + 1e-8)
                    mat_cos[:, lidx - 1] = F.cosine_similarity(cf, pf, dim=-1)
                prev_m = m

        # Vertical circuit injection ratio rho_loom = ||vertical_out|| / (||vec_state|| + eps)
        vert_norm = torch.zeros(bsz, n_layers)
        for lidx in range(n_layers):
            if vertical_norms[lidx]:
                vert_norm[:, lidx] = torch.stack(vertical_norms[lidx], dim=-1).mean(dim=-1)
        vec_l2 = vecs.norm(dim=-1).clamp_min(1e-8)
        rho_loom = vert_norm / vec_l2  # [B, L]
        vert_churn = (
            (rho_loom[:, 1:] - rho_loom[:, :-1]).abs() if n_layers > 1 else torch.empty(bsz, 0)
        )

        # Optional per-layer early-exit logit curve (tuned/logit lens through final_norm + lm_head)
        exit_top1 = exit_js = exit_tv = exit_tv_to_final = exit_flip_layer = None
        exit_cand_probs = None
        if do_exit and self.lm_head is not None:
            head_dev = next(self.lm_head.parameters()).device
            head_dt = next(self.lm_head.parameters()).dtype
            layer_logits = []
            for lidx in range(n_layers):
                if lidx == n_layers - 1:
                    layer_logits.append(final_logits)
                else:
                    h = vecs[:, lidx].to(device=head_dev, dtype=head_dt)
                    if self.final_norm is not None:
                        h = self.final_norm(h)
                    layer_logits.append(self.lm_head(h).float().cpu())
            stacked = torch.stack(layer_logits, dim=1)  # [B, L, V]
            probs = stacked.softmax(dim=-1)
            exit_top1 = stacked.argmax(dim=-1)  # [B, L]
            exit_tv_to_final = tv_points(probs, probs[:, -1:].expand_as(probs))  # [B, L]
            if n_layers > 1:
                exit_js = js_divergence(probs[:, 1:], probs[:, :-1])  # [B, L-1]
                exit_tv = tv_points(probs[:, 1:], probs[:, :-1])  # [B, L-1]
                changed = exit_top1[:, 1:] != exit_top1[:, :-1]
                exit_flip_layer = torch.ones(bsz, dtype=torch.long)
                for b in range(bsz):
                    idx = torch.nonzero(changed[b], as_tuple=False)
                    if len(idx):
                        exit_flip_layer[b] = int(idx[-1].item()) + 2
            else:
                exit_js = torch.empty(bsz, 0)
                exit_tv = torch.empty(bsz, 0)
                exit_flip_layer = torch.ones(bsz, dtype=torch.long)
            if candidate_ids is not None:
                exit_cand_probs = stacked[:, :, candidate_ids].softmax(dim=-1)

        records = []
        for b in range(bsz):
            rec = dict(
                num_layers=n_layers,
                has_matrix_memory=has_mat,
                final_top1=int(final_logits[b].argmax().item()),
                vec_rms=vec_rms[b],
                vec_cos_prev=vec_cos[b],
                vec_delta_rel=vec_vel[b],
                mat_frob=mat_frob[b],
                mat_eff_rank=mat_rank[b],
                mat_top1_energy=mat_top1[b],
                mat_cos_prev=mat_cos[b],
                mat_delta_rel=mat_vel[b],
                vert_norm=vert_norm[b],
                rho_loom=rho_loom[b],
                vert_churn=vert_churn[b],
            )
            if candidate_ids is not None:
                rec["final_cand_logits"] = final_logits[b, candidate_ids]
                rec["final_cand_probs"] = final_logits[b, candidate_ids].softmax(dim=-1)
            if exit_top1 is not None:
                rec.update(
                    exit_vocab_top1=exit_top1[b],
                    exit_vocab_js=exit_js[b],
                    exit_vocab_tv=exit_tv[b],
                    exit_vocab_tv_to_final=exit_tv_to_final[b],
                    exit_flip_layer=int(exit_flip_layer[b].item()),
                )
                if exit_cand_probs is not None:
                    rec["exit_cand_probs"] = exit_cand_probs[b]
            records.append(rec)
        return records


def extract_layer_features(
    rec: dict,
    channel: str = "dual_stream_plus_exit",
    pos_mode: str = "entry_exit",
    min_exit_layer: int = 0,
) -> np.ndarray:
    """Convert one Loom telemetry record into a depth-agnostic per-layer matrix [L, F].

    Channels:
      - "dual_stream_continuous": Vector (3) + Matrix (5) + Vertical rewiring (3) + pos
      - "dual_stream_plus_exit":  dual_stream_continuous + 7 label-free early-exit dims (masked < min_exit_layer) + pos
      - "vector_only":            Vector stream only (3) + pos (control-stream ablation)
      - "matrix_only":            Matrix memory + vertical stream (8) + pos (content-stream ablation)
      - "static_last_layer":      Single final-layer vector [1, F] (static probe baseline)
    """
    L = int(rec["num_layers"])
    v_rms = rec["vec_rms"].float().numpy()[:, None]
    if L > 1:
        v_cos = np.concatenate([[1.0], rec["vec_cos_prev"].float().numpy()])[:, None]
        v_vel = np.concatenate([[0.0], rec["vec_delta_rel"].float().numpy()])[:, None]
        m_cos = np.concatenate([[1.0], rec["mat_cos_prev"].float().numpy()])[:, None]
        m_vel = np.concatenate([[0.0], rec["mat_delta_rel"].float().numpy()])[:, None]
        v_ch = np.concatenate([[0.0], rec["vert_churn"].float().numpy()])[:, None]
    else:
        v_cos = np.ones((1, 1), np.float32)
        v_vel = np.zeros((1, 1), np.float32)
        m_cos = np.ones((1, 1), np.float32)
        m_vel = np.zeros((1, 1), np.float32)
        v_ch = np.zeros((1, 1), np.float32)

    vec_feats = np.concatenate([v_rms, v_cos, v_vel], axis=-1)  # [L, 3]
    mat_feats = np.concatenate(
        [
            rec["mat_frob"].float().numpy()[:, None],
            rec["mat_eff_rank"].float().numpy()[:, None],
            rec["mat_top1_energy"].float().numpy()[:, None],
            m_cos,
            m_vel,
        ],
        axis=-1,
    )  # [L, 5]
    vert_feats = np.concatenate(
        [
            rec["vert_norm"].float().numpy()[:, None],
            rec["rho_loom"].float().numpy()[:, None],
            v_ch,
        ],
        axis=-1,
    )  # [L, 3]
    dual_cont = np.concatenate([vec_feats, mat_feats, vert_feats], axis=-1)  # [L, 11]

    if "exit_vocab_js" in rec:
        ejs = np.concatenate([[0.0], rec["exit_vocab_js"].float().numpy()])[:, None] if L > 1 else np.zeros((1, 1), np.float32)
        etv = np.concatenate([[0.0], rec["exit_vocab_tv"].float().numpy()])[:, None] if L > 1 else np.zeros((1, 1), np.float32)
        etv_fin = rec["exit_vocab_tv_to_final"].float().numpy()[:, None] / 100.0
        et1 = rec["exit_vocab_top1"].long().numpy()
        t1_chg = np.concatenate([[0.0], (et1[1:] != et1[:-1]).astype(np.float32)])[:, None] if L > 1 else np.zeros((1, 1), np.float32)
        if "exit_cand_probs" in rec:
            cp = np.sort(rec["exit_cand_probs"].float().numpy(), axis=-1)[:, ::-1]
            c_top1 = cp[:, :1]
            c_gap = (cp[:, :1] - cp[:, 1:2]) if cp.shape[1] >= 2 else np.zeros((L, 1), np.float32)
            c_ent = -(np.clip(cp, 1e-8, None) * np.log(np.clip(cp, 1e-8, None))).sum(axis=-1, keepdims=True)
        else:
            c_top1 = np.zeros((L, 1), np.float32)
            c_gap = np.zeros((L, 1), np.float32)
            c_ent = np.zeros((L, 1), np.float32)
        exit_feats = np.concatenate([ejs, etv / 100.0, etv_fin, t1_chg, c_top1, c_gap, c_ent], axis=-1)
        if min_exit_layer > 0:
            exit_feats[: min(min_exit_layer, L)] = 0.0
    else:
        exit_feats = np.zeros((L, 7), np.float32)

    ls = np.arange(1, L + 1, dtype=np.float32)
    l_abs = (ls / max(1.0, float(L)))[:, None]
    l_rem = ((L - ls) / max(1.0, float(L)))[:, None]
    is_entry = (ls == 1).astype(np.float32)[:, None]
    is_exit = (ls == L).astype(np.float32)[:, None]
    if pos_mode == "entry_exit":
        pos = np.concatenate([l_abs, l_rem, is_entry, is_exit], axis=-1)
    elif pos_mode == "dual":
        pos = np.concatenate([l_abs, l_rem, (ls / float(L))[:, None], is_entry, is_exit], axis=-1)
    elif pos_mode == "phase":
        pos = np.concatenate([(ls / float(L))[:, None], is_entry, is_exit], axis=-1)
    else:
        raise ValueError(f"Unknown pos_mode={pos_mode!r}")

    if channel == "dual_stream_continuous":
        return np.concatenate([dual_cont, pos], axis=-1).astype(np.float32)
    if channel == "dual_stream_plus_exit":
        return np.concatenate([dual_cont, exit_feats, pos], axis=-1).astype(np.float32)
    if channel == "vector_only":
        return np.concatenate([vec_feats, pos], axis=-1).astype(np.float32)
    if channel == "matrix_only":
        return np.concatenate([mat_feats, vert_feats, pos], axis=-1).astype(np.float32)
    if channel == "static_last_layer":
        return np.concatenate([dual_cont[-1:], pos[-1:]], axis=-1).astype(np.float32)
    raise ValueError(f"Unknown channel={channel!r}")
