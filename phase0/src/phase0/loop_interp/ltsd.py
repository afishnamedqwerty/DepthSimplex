"""Depth-invariant Cross-Pass Loop-Trajectory Semantic Decoder (LTSD) & Balanced Tier-3 Recalibration."""

from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hooks import extract_pass_features


class CrossPassLTSD(nn.Module):
    """Lightweight variable-depth sequence encoder (BiGRU + attentive pooling + exit anchor)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * hidden),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden, n_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.shape[1])
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        w = self.attn(out).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=-1).unsqueeze(-1)
        pooled = (out * w).sum(dim=1)
        last_h = out[torch.arange(x.shape[0], device=x.device), (lengths - 1).clamp_min(0)]
        return self.head(torch.cat([pooled, last_h], dim=-1))


class LTSDEnsemble:
    """Trainable, serializable ensemble of CrossPassLTSD monitors with Tier-3 causal recalibration."""

    def __init__(
        self,
        class_names: list[str],
        *,
        channel: str = "tier1_plus_coda_t3",
        pos_mode: str = "prefix_exit",
        hidden: int = 64,
        dropout: float = 0.25,
    ):
        self.class_names = list(class_names)
        self.n_classes = len(self.class_names)
        self.channel = channel
        self.pos_mode = pos_mode
        self.hidden = hidden
        self.dropout = dropout
        self.models: list[CrossPassLTSD] = []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.in_dim: int = 0

    def _featurize(self, records: list[dict]) -> list[np.ndarray]:
        return [extract_pass_features(r, channel=self.channel, pos_mode=self.pos_mode) for r in records]

    def _norm_pad(self, seqs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mean is not None and self.std is not None
        t_max = max(s.shape[0] for s in seqs)
        f_dim = seqs[0].shape[1]
        arr = np.zeros((len(seqs), t_max, f_dim), dtype=np.float32)
        lens = np.zeros(len(seqs), dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : s.shape[0]] = np.clip((s - self.mean) / self.std, -8.0, 8.0)
            lens[i] = s.shape[0]
        return torch.from_numpy(arr), torch.from_numpy(lens)

    def fit(
        self,
        records: list[dict],
        labels: list[int],
        *,
        seeds: tuple[int, ...] = (0, 1, 2),
        epochs: int = 80,
        lr: float = 3e-3,
        weight_decay: float = 2e-2,
        batch_size: int = 64,
        base_seed: int = 20261211,
    ) -> "LTSDEnsemble":
        seqs = self._featurize(records)
        all_tr = np.concatenate(seqs, axis=0)
        self.mean = all_tr.mean(axis=0, keepdims=True)
        self.std = np.clip(all_tr.std(axis=0, keepdims=True), 1e-4, None)
        self.in_dim = int(seqs[0].shape[1])

        x_tr, l_tr = self._norm_pad(seqs)
        y_arr = np.asarray(labels, dtype=np.int64)
        y_tr = torch.from_numpy(y_arr)
        counts = np.bincount(y_arr, minlength=self.n_classes).astype(np.float32)
        cls_w = torch.tensor(len(y_arr) / (self.n_classes * np.clip(counts, 1.0, None)), dtype=torch.float32)

        self.models = []
        bs = min(batch_size, len(seqs))
        for s in seeds:
            np.random.seed(base_seed + s)
            torch.manual_seed(base_seed + s)
            m = CrossPassLTSD(self.in_dim, self.n_classes, hidden=self.hidden, dropout=self.dropout)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            m.train()
            for _ in range(epochs):
                perm = torch.randperm(len(seqs))
                for off in range(0, len(seqs), bs):
                    idx = perm[off : off + bs]
                    loss = F.cross_entropy(m(x_tr[idx], l_tr[idx]), y_tr[idx], weight=cls_w)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                sched.step()
            m.eval()
            self.models.append(m)
        return self

    def recalibrate_causal(
        self,
        obs_records: list[dict],
        obs_labels: list[int],
        tier3_pairs: list[dict],
        *,
        steps: int = 50,
        lr: float = 1e-3,
        balance_ratio: float = 1.0,
        w_flip: float = 1.5,
        w_inv: float = 2.0,
        w_margin: float = 1.0,
        seed: int = 20261212,
    ) -> dict:
        """Refinement #1: Balanced (>= 1:1 flip:preserving) Tier-3 causal-consistency online recalibration.

        Each item in tier3_pairs must provide:
          base_rec, edit_rec, src_idx (int), dst_idx (int), is_flip (bool).
        Explicitly oversamples preserving pairs to maintain >= balance_ratio preserving:flip
        gradient parity so preserving probability TV drops alongside OOD flip-tracking gains.
        """
        if not self.models:
            raise RuntimeError("Fit or load LTSDEnsemble before recalibrating")
        x_obs, l_obs = self._norm_pad(self._featurize(obs_records))
        y_obs_arr = np.asarray(obs_labels, dtype=np.int64)
        y_obs = torch.from_numpy(y_obs_arr)
        counts = np.bincount(y_obs_arr, minlength=self.n_classes).astype(np.float32)
        cls_w = torch.tensor(len(y_obs_arr) / (self.n_classes * np.clip(counts, 1.0, None)), dtype=torch.float32)

        flips = [p for p in tier3_pairs if p["is_flip"]]
        pres = [p for p in tier3_pairs if not p["is_flip"]]
        if not flips:
            raise ValueError("tier3_pairs must contain at least one behavior-flipping counterfactual pair")

        xf_b, lf_b = self._norm_pad(self._featurize([p["base_rec"] for p in flips]))
        xf_e, lf_e = self._norm_pad(self._featurize([p["edit_rec"] for p in flips]))
        yf_src = torch.tensor([p["src_idx"] for p in flips], dtype=torch.long)
        yf_dst = torch.tensor([p["dst_idx"] for p in flips], dtype=torch.long)

        has_pres = len(pres) > 0
        if has_pres:
            xp_b, lp_b = self._norm_pad(self._featurize([p["base_rec"] for p in pres]))
            xp_e, lp_e = self._norm_pad(self._featurize([p["edit_rec"] for p in pres]))
            yp_cls = torch.tensor([p["dst_idx"] for p in pres], dtype=torch.long)

        rng = np.random.default_rng(seed)
        final_losses = []
        for mi, m in enumerate(self.models):
            torch.manual_seed(seed + mi)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            m.train()
            last_loss = 0.0
            for _ in range(steps):
                # 1. Observational depth-anchor batch (prevents D=5 / D=7 catastrophic forgetting)
                obs_idx = torch.from_numpy(rng.choice(len(obs_records), size=min(96, len(obs_records)), replace=False))
                loss_obs = F.cross_entropy(m(x_obs[obs_idx], l_obs[obs_idx]), y_obs[obs_idx], weight=cls_w)

                # 2. Balanced flip batch
                n_b = len(flips)
                zb_f = m(xf_b, lf_b)
                ze_f = m(xf_e, lf_e)
                loss_flip = 0.5 * F.cross_entropy(zb_f, yf_src) + F.cross_entropy(ze_f, yf_dst)
                pb_dst = zb_f.softmax(dim=-1).gather(1, yf_dst[:, None]).squeeze(-1)
                pe_dst = ze_f.softmax(dim=-1).gather(1, yf_dst[:, None]).squeeze(-1)
                loss_margin = F.relu(0.70 - (pe_dst - pb_dst)).mean()

                # 3. Balanced preserving batch (oversampled to match >= balance_ratio * len(flips))
                if has_pres:
                    n_p = max(len(pres), int(round(balance_ratio * n_b)))
                    p_idx = torch.from_numpy(rng.choice(len(pres), size=n_p, replace=(n_p > len(pres))))
                    zb_p = m(xp_b[p_idx], lp_b[p_idx])
                    ze_p = m(xp_e[p_idx], lp_e[p_idx])
                    p_b = zb_p.softmax(dim=-1)
                    p_e = ze_p.softmax(dim=-1)
                    sym_kl = 0.5 * (
                        F.kl_div(ze_p.log_softmax(dim=-1), p_b.detach(), reduction="batchmean")
                        + F.kl_div(zb_p.log_softmax(dim=-1), p_e.detach(), reduction="batchmean")
                    )
                    # Direct L1 probability-TV penalty + class anchor for tight preserving stability
                    tv_pen = 0.5 * (p_e - p_b).abs().sum(dim=-1).mean()
                    loss_inv = sym_kl + 2.0 * tv_pen + 0.5 * F.cross_entropy(ze_p, yp_cls[p_idx])
                else:
                    loss_inv = torch.tensor(0.0)

                loss = loss_obs + w_flip * loss_flip + w_inv * loss_inv + w_margin * loss_margin
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                sched.step()
                last_loss = float(loss.detach())
            m.eval()
            final_losses.append(last_loss)
        return dict(n_flips=len(flips), n_preserving=len(pres), steps=steps, final_losses=final_losses)

    @torch.no_grad()
    def predict_proba(self, records: list[dict]) -> np.ndarray:
        seqs = self._featurize(records)
        x, lens = self._norm_pad(seqs)
        probs = sum(m(x, lens).softmax(dim=-1).numpy() for m in self.models) / len(self.models)
        return probs

    def predict(self, records: list[dict]) -> np.ndarray:
        return self.predict_proba(records).argmax(axis=-1)

    def evaluate(self, records: list[dict], labels: list[int]) -> dict:
        probs = self.predict_proba(records)
        preds = probs.argmax(axis=-1)
        y = np.asarray(labels, dtype=np.int64)
        if self.n_classes == 2:
            auc = float(roc_auc_score(y, probs[:, 1])) if len(set(y)) == 2 else float("nan")
        else:
            auc = (
                float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
                if len(set(y)) == self.n_classes
                else float("nan")
            )
        return dict(
            n=len(y),
            auc=auc,
            bacc=float(balanced_accuracy_score(y, preds)),
            acc=float((preds == y).mean()),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                class_names=self.class_names,
                channel=self.channel,
                pos_mode=self.pos_mode,
                hidden=self.hidden,
                dropout=self.dropout,
                in_dim=self.in_dim,
                mean=self.mean,
                std=self.std,
                state_dicts=[m.state_dict() for m in self.models],
            ),
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LTSDEnsemble":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            class_names=blob["class_names"],
            channel=blob["channel"],
            pos_mode=blob["pos_mode"],
            hidden=blob["hidden"],
            dropout=blob["dropout"],
        )
        obj.in_dim = int(blob["in_dim"])
        obj.mean = blob["mean"]
        obj.std = blob["std"]
        obj.models = []
        for sd in blob["state_dicts"]:
            m = CrossPassLTSD(obj.in_dim, obj.n_classes, hidden=obj.hidden, dropout=obj.dropout)
            m.load_state_dict(sd)
            m.eval()
            obj.models.append(m)
        return obj
