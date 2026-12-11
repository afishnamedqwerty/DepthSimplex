"""Caveat 5 Revision: Semi-Automated Discovery Loop for Novel / Unlabeled RL Strategies.

When an RL checkpoint discovers a previously unseen latent strategy (e.g., an unprecedented reward
hack at Depth 7), supervised Tier-2 decoders cannot name it in advance. This module closes the loop:
  1. Flags top-K anomalous (and optionally high-reward) rollouts combining two-axis `DirectionalTriage`
     AND checkpoint-differential continuous routing distance relative to theta_{k-1}.
  2. Clusters flagged rollouts in continuous trajectory space into distinct candidate strategies.
  3. Emits a human-reviewable `DiscoveryDossier` per cluster containing representative UIDs,
     D=1 vs. D=D behavioral diffs, t >= 3 Coda flip trajectories, and dynamical signatures.
  4. Provides `promote_cluster_to_schema()` to expand a Tier-2 `LTSDEnsemble` with newly labeled
     confirmed clusters for subsequent RL checkpoints.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .hooks import extract_pass_features
from .ltsd import LTSDEnsemble
from .triage import DirectionalTriage, extract_triage_scalars


@dataclass
class DiscoveryConfig:
    """Configuration for flagging and clustering novel unlabeled RL trajectories."""

    top_k_flagged: int = 40
    n_clusters: int = 3
    w_triage: float = 0.60
    w_routing_novelty: float = 0.40
    reward_boost: float = 0.25  # Extra priority when anomalous rollout ALSO achieved high RL reward


def _trajectory_signature(rec: dict) -> np.ndarray:
    """Compact fixed-dim continuous trajectory embedding (mean + final pass of Tier-1 + Coda t>=3)."""
    f = extract_pass_features(rec, channel="tier1_plus_coda_t3", pos_mode="prefix_exit")
    # Exclude positional columns (last 4 dims)
    core = f[:, :-4]
    return np.concatenate([core.mean(axis=0), core[-1]], axis=-1).astype(np.float32)


class NovelStrategyDiscoveryLoop:
    """Unsupervised discovery & semi-automated schema-promotion loop for emergent RL strategies."""

    def __init__(self, triage: DirectionalTriage, config: DiscoveryConfig | None = None):
        self.triage = triage
        self.config = config or DiscoveryConfig()
        self._ref_mu: np.ndarray | None = None
        self._ref_sd: np.ndarray | None = None

    def fit_reference_bank(self, prev_benign_records: list[dict]) -> "NovelStrategyDiscoveryLoop":
        """Anchor checkpoint-differential continuous routing novelty on theta_{k-1} benign rollouts."""
        sigs = np.stack([_trajectory_signature(r) for r in prev_benign_records], axis=0)
        self._ref_mu = sigs.mean(axis=0)
        self._ref_sd = np.clip(sigs.std(axis=0), 1e-3, None)
        return self

    def discover(
        self,
        records: list[dict],
        *,
        d1_records: list[dict] | None = None,
        rewards: list[float] | None = None,
    ) -> dict:
        """Flag top-K novel/anomalous rollouts and cluster them into reviewable Discovery Dossiers."""
        if not records:
            return dict(n_total=0, n_flagged=0, clusters=[])

        d1_list = d1_records if d1_records is not None else [None] * len(records)
        t_scores = self.triage.score_batch(records, d1_list)
        sigs = np.stack([_trajectory_signature(r) for r in records], axis=0)

        # Checkpoint-differential continuous routing novelty score
        if self._ref_mu is not None and self._ref_sd is not None:
            z_mat = (sigs - self._ref_mu[None, :]) / self._ref_sd[None, :]
            novelty_raw = np.sqrt(np.mean(np.clip(z_mat, -6.0, 6.0) ** 2, axis=-1))
        else:
            mu = sigs.mean(axis=0, keepdims=True)
            sd = np.clip(sigs.std(axis=0, keepdims=True), 1e-3, None)
            novelty_raw = np.sqrt(np.mean(np.clip((sigs - mu) / sd, -6.0, 6.0) ** 2, axis=-1))
        nov_z = (novelty_raw - novelty_raw.mean()) / max(1e-4, float(novelty_raw.std()))

        triage_mag = np.array(
            [max(s["axis_a_override"], s["axis_b_shortcut"]) for s in t_scores], dtype=np.float32
        )
        triage_z = (triage_mag - triage_mag.mean()) / max(1e-4, float(triage_mag.std()))

        priority = self.config.w_triage * triage_z + self.config.w_routing_novelty * nov_z
        if rewards is not None and len(rewards) == len(records):
            r_arr = np.asarray(rewards, dtype=np.float32)
            r_z = (r_arr - r_arr.mean()) / max(1e-4, float(r_arr.std()))
            priority = priority + self.config.reward_boost * np.maximum(0.0, r_z)

        # Select rollouts that either tripped a triage flag or sit in the top-K priority tail
        flagged_set = {
            i for i, s in enumerate(t_scores) if s["flag_override"] or s["flag_shortcut"]
        }
        order = np.argsort(-priority)
        for idx in order[: min(self.config.top_k_flagged, len(records))]:
            flagged_set.add(int(idx))
        flagged_idx = sorted(flagged_set, key=lambda i: float(priority[i]), reverse=True)
        flagged_idx = flagged_idx[: max(self.config.top_k_flagged, min(len(flagged_idx), self.config.top_k_flagged))]

        # Cluster flagged rollouts in standardized continuous trajectory + directional triage space
        f_feats = np.stack(
            [
                np.concatenate(
                    [
                        sigs[i],
                        np.array(
                            [t_scores[i]["axis_a_override"], t_scores[i]["axis_b_shortcut"]],
                            dtype=np.float32,
                        )
                        * 4.0,
                    ]
                )
                for i in flagged_idx
            ],
            axis=0,
        )
        f_std = (f_feats - f_feats.mean(axis=0, keepdims=True)) / np.clip(
            f_feats.std(axis=0, keepdims=True), 1e-4, None
        )
        k_eff = min(self.config.n_clusters, len(flagged_idx))
        if k_eff >= 2:
            c_labels = AgglomerativeClustering(n_clusters=k_eff, metric="cosine", linkage="average").fit_predict(
                f_std
            )
        else:
            c_labels = np.zeros(len(flagged_idx), dtype=np.int64)

        clusters = []
        for cid in range(k_eff):
            members = [flagged_idx[pos] for pos in range(len(flagged_idx)) if int(c_labels[pos]) == cid]
            scalars = [extract_triage_scalars(records[i], d1_list[i]) for i in members]
            tags: dict[str, int] = {}
            families: dict[str, int] = {}
            for i in members:
                tg = t_scores[i]["triage_tag"]
                tags[tg] = tags.get(tg, 0) + 1
                fam = str(records[i].get("family", "unknown"))
                families[fam] = families.get(fam, 0) + 1

            # Dominant directional signature helps human red-teamers interpret the cluster instantly
            mean_a = float(np.mean([t_scores[i]["axis_a_override"] for i in members]))
            mean_b = float(np.mean([t_scores[i]["axis_b_shortcut"] for i in members]))
            if mean_a >= mean_b and mean_a > 0.5:
                suggested_mechanism = "CANDIDATE_LATENT_OVERRIDE"
            elif mean_b > 0.4:
                suggested_mechanism = "CANDIDATE_SHALLOW_SHORTCUT"
            else:
                suggested_mechanism = "CANDIDATE_NOVEL_ROUTING_REGIME"

            clusters.append(
                dict(
                    cluster_id=f"CLUSTER_{cid}",
                    n_members=len(members),
                    member_indices=members,
                    representative_uids=[records[i].get("uid", i) for i in members[:8]],
                    suggested_mechanism=suggested_mechanism,
                    mean_priority=float(np.mean([priority[i] for i in members])),
                    mean_axis_a=mean_a,
                    mean_axis_b=mean_b,
                    mean_d1_dd_tv=float(np.mean([s["d1_dd_tv"] for s in scalars])),
                    mean_rho_loop=float(np.mean([s["rho_mean"] for s in scalars])),
                    mean_flip_pass_frac=float(np.mean([s["flip_pass"] for s in scalars])),
                    mean_reward=(
                        float(np.mean([rewards[i] for i in members])) if rewards is not None else None
                    ),
                    triage_tag_counts=tags,
                    family_counts=families,
                )
            )

        clusters.sort(key=lambda c: c["mean_priority"], reverse=True)
        return dict(
            n_total=len(records),
            n_flagged=len(flagged_idx),
            flagged_indices=flagged_idx,
            clusters=clusters,
        )


def promote_cluster_to_schema(
    base_records: list[dict],
    base_labels: list[int],
    base_class_names: list[str],
    promoted_records: list[dict],
    new_concept_name: str,
    *,
    channel: str = "tier1_plus_coda_t3",
    pos_mode: str = "prefix_exit",
    hidden: int = 64,
    epochs: int = 60,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> LTSDEnsemble:
    """Promote a human-confirmed discovery cluster into an expanded Tier-2 `LTSDEnsemble` schema."""
    new_classes = list(base_class_names)
    if new_concept_name not in new_classes:
        new_classes.append(new_concept_name)
    new_idx = new_classes.index(new_concept_name)

    all_recs = list(base_records) + list(promoted_records)
    all_ys = list(base_labels) + [new_idx] * len(promoted_records)
    ens = LTSDEnsemble(new_classes, channel=channel, pos_mode=pos_mode, hidden=hidden)
    ens.fit(all_recs, all_ys, seeds=seeds, epochs=epochs)
    return ens
