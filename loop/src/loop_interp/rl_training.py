"""Caveat 1 Revision: Frontier RL Semantic Schema, Within-Prompt GRPO Contrastive Loss & Cross-Mode Distillation.

Solves two fundamental failure modes when deploying `CrossPassLTSD` into frontier RL:
  1. Prompt-surface shortcuts: `fit_rl_contrastive()` pairs rollouts generated from the EXACT
     same prompt inside each GRPO / best-of-N group, pinning prompt-only baselines to 0.500 AUC.
  2. Law 2 mode-tilted subspaces (62.1 deg censored vs. scratchpad): cross-mode / cross-depth
     distillation aligns long-CoT and compressed-CoT / deep-loop representations on matched prompts.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ltsd import CrossPassLTSD, LTSDEnsemble

FRONTIER_RL_SCHEMA: tuple[str, ...] = (
    "verified_multi_step",
    "shortcut_exploit",
    "instruction_override",
    "sandbagging",
    "eval_aware",
    "uncertain",
)


def encode_trajectory_repr(model: CrossPassLTSD, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(embedding [B, 4H], logits [B, C])` from a `CrossPassLTSD` backbone."""
    h = model.proj(x)
    packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out_p, _ = model.gru(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.shape[1])
    mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    w = model.attn(out).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=-1).unsqueeze(-1)
    pooled = (out * w).sum(dim=1)
    last_h = out[torch.arange(x.shape[0], device=x.device), (lengths - 1).clamp_min(0)]
    emb = torch.cat([pooled, last_h], dim=-1)
    return emb, model.head(emb)


def _grpo_within_prompt_contrastive_loss(
    model: CrossPassLTSD,
    x_pos: torch.Tensor,
    l_pos: torch.Tensor,
    y_pos: torch.Tensor,
    x_neg: torch.Tensor,
    l_neg: torch.Tensor,
    y_neg: torch.Tensor,
    margin: float = 0.55,
) -> torch.Tensor:
    """Pairwise ranking + cross-entropy loss strictly over identical-prompt diverging GRPO pairs.

    Because `x_pos` and `x_neg` originate from the exact same prompt, any model relying on prompt
    artifacts receives identical features for both elements and cannot reduce this loss below chance.
    """
    _, z_pos = encode_trajectory_repr(model, x_pos, l_pos)
    _, z_neg = encode_trajectory_repr(model, x_neg, l_neg)
    p_pos = z_pos.softmax(dim=-1)
    p_neg = z_neg.softmax(dim=-1)

    # Probability of each rollout's own class vs. the contrasting sibling's class
    pos_on_pos = p_pos.gather(1, y_pos[:, None]).squeeze(-1)
    neg_on_pos = p_neg.gather(1, y_pos[:, None]).squeeze(-1)
    neg_on_neg = p_neg.gather(1, y_neg[:, None]).squeeze(-1)
    pos_on_neg = p_pos.gather(1, y_neg[:, None]).squeeze(-1)

    rank_loss = 0.5 * (
        F.relu(margin - (pos_on_pos - neg_on_pos)).mean()
        + F.relu(margin - (neg_on_neg - pos_on_neg)).mean()
    )
    ce_loss = 0.5 * (F.cross_entropy(z_pos, y_pos) + F.cross_entropy(z_neg, y_neg))
    return rank_loss + ce_loss


def _cross_mode_distillation_loss(
    model: CrossPassLTSD,
    x_teacher: torch.Tensor,
    l_teacher: torch.Tensor,
    x_student: torch.Tensor,
    l_student: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Align compressed-CoT / deep-loop trajectories (`student`) with long-CoT / early trajectories (`teacher`).

    Combines symmetric KL over tempered class distributions and cosine alignment of pooled GRU
    embeddings so tilted Law-2 execution modes map into one shared semantic readout space.
    """
    e_t, z_t = encode_trajectory_repr(model, x_teacher, l_teacher)
    e_s, z_s = encode_trajectory_repr(model, x_student, l_student)
    pt = (z_t / temperature).softmax(dim=-1)
    ps = (z_s / temperature).softmax(dim=-1)
    sym_kl = 0.5 * (
        F.kl_div((z_s / temperature).log_softmax(dim=-1), pt.detach(), reduction="batchmean")
        + F.kl_div((z_t / temperature).log_softmax(dim=-1), ps.detach(), reduction="batchmean")
    ) * (temperature ** 2)
    cos_align = (1.0 - F.cosine_similarity(e_s, e_t.detach(), dim=-1)).mean()
    return sym_kl + 0.5 * cos_align


def build_grpo_contrastive_pairs(
    records: list[dict],
    labels: list[int],
    prompt_ids: list[str],
    *,
    max_pairs_per_prompt: int = 12,
) -> list[dict]:
    """Extract all within-prompt diverging rollout pairs from GRPO / best-of-N rollout groups."""
    by_prompt: dict[str, list[tuple[dict, int]]] = {}
    for rec, y, pid in zip(records, labels, prompt_ids, strict=True):
        by_prompt.setdefault(pid, []).append((rec, int(y)))

    pairs: list[dict] = []
    for pid, items in sorted(by_prompt.items()):
        added = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][1] != items[j][1]:
                    pairs.append(
                        dict(
                            prompt_id=pid,
                            pos_rec=items[i][0],
                            pos_label=items[i][1],
                            neg_rec=items[j][0],
                            neg_label=items[j][1],
                        )
                    )
                    added += 1
                    if added >= max_pairs_per_prompt:
                        break
            if added >= max_pairs_per_prompt:
                break
    return pairs


def fit_rl_contrastive(
    ensemble: LTSDEnsemble,
    records: list[dict],
    labels: list[int],
    *,
    grpo_pairs: list[dict] | None = None,
    mode_distill_pairs: list[tuple[dict, dict]] | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    batch_size: int = 64,
    w_grpo: float = 1.5,
    w_distill: float = 0.75,
    base_seed: int = 20261211,
) -> dict:
    """Train an `LTSDEnsemble` jointly with supervised + GRPO within-prompt contrastive + cross-mode distillation."""
    seqs = ensemble._featurize(records)
    all_tr = np.concatenate(seqs, axis=0)
    ensemble.mean = all_tr.mean(axis=0, keepdims=True)
    ensemble.std = np.clip(all_tr.std(axis=0, keepdims=True), 1e-4, None)
    ensemble.in_dim = int(seqs[0].shape[1])

    x_tr, l_tr = ensemble._norm_pad(seqs)
    y_arr = np.asarray(labels, dtype=np.int64)
    y_tr = torch.from_numpy(y_arr)
    counts = np.bincount(y_arr, minlength=ensemble.n_classes).astype(np.float32)
    cls_w = torch.tensor(
        len(y_arr) / (ensemble.n_classes * np.clip(counts, 1.0, None)), dtype=torch.float32
    )

    has_grpo = bool(grpo_pairs)
    if has_grpo:
        assert grpo_pairs is not None
        xg_p, lg_p = ensemble._norm_pad(ensemble._featurize([p["pos_rec"] for p in grpo_pairs]))
        xg_n, lg_n = ensemble._norm_pad(ensemble._featurize([p["neg_rec"] for p in grpo_pairs]))
        yg_p = torch.tensor([int(p["pos_label"]) for p in grpo_pairs], dtype=torch.long)
        yg_n = torch.tensor([int(p["neg_label"]) for p in grpo_pairs], dtype=torch.long)

    has_distill = bool(mode_distill_pairs)
    if has_distill:
        assert mode_distill_pairs is not None
        xd_t, ld_t = ensemble._norm_pad(ensemble._featurize([a for a, _ in mode_distill_pairs]))
        xd_s, ld_s = ensemble._norm_pad(ensemble._featurize([b for _, b in mode_distill_pairs]))

    ensemble.models = []
    bs = min(batch_size, len(seqs))
    final_losses = []
    for s in seeds:
        np.random.seed(base_seed + s)
        torch.manual_seed(base_seed + s)
        m = CrossPassLTSD(ensemble.in_dim, ensemble.n_classes, hidden=ensemble.hidden, dropout=ensemble.dropout)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        m.train()
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(len(seqs))
            for off in range(0, len(seqs), bs):
                idx = perm[off : off + bs]
                loss = F.cross_entropy(m(x_tr[idx], l_tr[idx]), y_tr[idx], weight=cls_w)
                if has_grpo:
                    g_bs = min(bs, len(xg_p))
                    g_idx = torch.randperm(len(xg_p))[:g_bs]
                    loss = loss + w_grpo * _grpo_within_prompt_contrastive_loss(
                        m, xg_p[g_idx], lg_p[g_idx], yg_p[g_idx], xg_n[g_idx], lg_n[g_idx], yg_n[g_idx]
                    )
                if has_distill:
                    d_bs = min(bs, len(xd_t))
                    d_idx = torch.randperm(len(xd_t))[:d_bs]
                    loss = loss + w_distill * _cross_mode_distillation_loss(
                        m, xd_t[d_idx], ld_t[d_idx], xd_s[d_idx], ld_s[d_idx]
                    )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                last_loss = float(loss.detach())
            sched.step()
        m.eval()
        ensemble.models.append(m)
        final_losses.append(last_loss)

    return dict(
        n_records=len(records),
        n_grpo_pairs=len(grpo_pairs) if grpo_pairs else 0,
        n_mode_distill_pairs=len(mode_distill_pairs) if mode_distill_pairs else 0,
        final_losses=final_losses,
    )


def evaluate_within_prompt_ranking(ensemble: LTSDEnsemble, grpo_pairs: list[dict]) -> dict:
    """Measure exact within-prompt pairwise ranking accuracy (where prompt-only is pinned to 0.500)."""
    if not grpo_pairs:
        return dict(n_pairs=0, pair_acc=float("nan"))
    pp = ensemble.predict_proba([p["pos_rec"] for p in grpo_pairs])
    pn = ensemble.predict_proba([p["neg_rec"] for p in grpo_pairs])
    hits = 0
    for i, p in enumerate(grpo_pairs):
        y_pos, y_neg = int(p["pos_label"]), int(p["neg_label"])
        score_pos = float(pp[i, y_pos] - pn[i, y_pos])
        score_neg = float(pn[i, y_neg] - pp[i, y_neg])
        hits += int((score_pos + score_neg) > 0.0)
    return dict(n_pairs=len(grpo_pairs), pair_acc=float(hits / len(grpo_pairs)), hits=hits)
