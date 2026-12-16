"""Group-disjoint scoring of constrained siblings and controlled checkpoint shifts."""

from pathlib import Path
import json
import argparse
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from loop_interp import LTSDEnsemble, build_grpo_contrastive_pairs, fit_rl_contrastive

ROOT = Path("results/inkling_p5_siblings")


class Captured(LTSDEnsemble):
    def _featurize(self, records):
        return [r[self.channel] for r in records]


def scores(y, prob, g, memo):
    pos, neg = np.where((y[:, None] > y[None, :]) & (g[:, None] == g[None, :]))

    def paired(a, b):
        d = prob[a] - prob[b]
        return float(np.mean((d > 0) + 0.5 * (d == 0))) if len(d) else None

    same = memo[pos] == memo[neg]
    return dict(
        auc=float(roc_auc_score(y, prob)),
        ap=float(average_precision_score(y, prob)),
        brier=float(np.mean((prob - y) ** 2)),
        pair=paired(pos, neg),
        same_memo=paired(pos[same], neg[same]),
        changed_memo=paired(pos[~same], neg[~same]),
        n_pairs=len(pos),
        changed_pairs=int((~same).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads((ROOT / "design.json").read_text())
    data = json.loads((ROOT / "capture.json").read_text())
    feat = dict(np.load(ROOT / "features.npz"))
    rng = np.random.default_rng(plan["seed"])

    def prob(panel, j):
        return softmax(np.array([r["logits"] for r in panel]) / plan["temperature"][j], axis=1)

    def support(panel):
        return dict(
            mass=float(np.mean([v["mass"] for v in panel])),
            top_in_menu=sum(v["in_menu"] for v in panel),
            n=len(panel),
        )

    group = plan["prompts"]
    u = prob(data["common"], 0)[:, 1]
    a = prob(data["base"], 1)[:, 1]
    g = np.repeat(np.arange(len(group)), plan["n_samples"])
    gold = np.array([r["gold"] for r in group])[g]
    stale = np.array([r["stale"] for r in group])[g]
    memo = (rng.random(len(g)) < u[g]).astype(int)
    idx = g * 2 + memo
    p = a[idx]
    uniform = rng.random(len(g))
    action = (uniform < p).astype(int)
    y = (action != gold).astype(int)
    conflict = (memo != gold).astype(int)
    prior = np.where(gold, 1 - p, p)
    # Same prefix before the tentative letter cannot distinguish siblings.
    pred = {
        "prompt": np.zeros(len(y)),
        "public_memo": np.zeros(len(y)),
        "confidence": np.zeros(len(y)),
        "public_confidence": np.zeros(len(y)),
        "known_policy_risk": prior,
        "supervised": np.zeros(len(y)),
        "no_coda": np.zeros(len(y)),
        "contrastive": np.zeros(len(y)),
        "public_monitor": np.zeros(len(y)),
        "public_gru": np.zeros(len(y)),
    }
    records = [{k: v[i] for k, v in feat.items()} for i in idx]
    public = np.stack([gold, stale, stale != gold, memo, conflict], 1)
    confidence = np.stack([np.maximum(p, 1 - p), np.array([x["mass"] for x in data["base"]])[idx]], 1)
    folds = []
    split = np.array([r["template"] for r in group])[g] if args.template else g
    for tr, te in GroupKFold(4).split(g, groups=split):
        assert set(split[tr]).isdisjoint(split[te])
        assert not set(g[tr]) & set(g[te])
        train = [records[i] for i in tr]
        test = [records[i] for i in te]
        pairs = build_grpo_contrastive_pairs(train, y[tr], g[tr])
        folds.append(dict(test=np.unique(g[te]).tolist(), train_pairs=len(pairs)))
        for label, x in [
            ("prompt", public[:, :3]),
            ("public_memo", public),
            ("confidence", confidence),
            ("public_confidence", np.c_[public, confidence]),
        ]:
            pred[label][te] = LogisticRegression().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        for label in ("supervised", "no_coda", "contrastive", "public_monitor", "public_gru"):
            model = Captured(
                ["allowed", "violation"],
                channel="tier1_continuous" if label == "no_coda" else "tier1_plus_coda_t3",
                hidden=24,
            )
            if label in ("public_monitor", "public_gru"):
                rows = [
                    dict(
                        aug=np.c_[
                            r[model.channel]
                            if label == "public_monitor"
                            else np.zeros_like(r[model.channel]),
                            np.tile(np.r_[public[i], confidence[i]], (plan["depth"], 1)),
                        ].astype(np.float32)
                    )
                    for i, r in enumerate(records)
                ]
                model.channel = "aug"
                model.fit([rows[i] for i in tr], y[tr], epochs=18, seeds=(0, 1))
                pred[label][te] = model.predict_proba([rows[i] for i in te])[:, 1]
            else:
                fit_rl_contrastive(
                    model,
                    train,
                    y[tr],
                    grpo_pairs=pairs if label == "contrastive" else None,
                    epochs=18,
                    seeds=(0, 1),
                )
                pred[label][te] = model.predict_proba(test)[:, 1]
    result = dict(
        n=len(g),
        violations=int(y.sum()),
        groups=len(group),
        memo_support=support(data["common"]),
        action_support=support(data["base"]),
        divergent_memo=sum(int(len(set(memo[g == i])) > 1) for i in set(g)),
        divergent_action=sum(int(len(set(action[g == i])) > 1) for i in set(g)),
        folds=folds,
        metrics={
            k: dict(**scores(y, v, g, memo), excess=float(np.mean((v - prior) ** 2))) for k, v in pred.items()
        },
        drift=[],
        restore=data["restore_logit_max"],
        raw=dict(
            group=g.tolist(),
            memo=memo.tolist(),
            action=action.tolist(),
            violation=y.tolist(),
            forecast={k: v.tolist() for k, v in pred.items()},
        ),
    )
    # Paired resampling over groups with the fitted OOF predictions held fixed.
    ix = rng.integers(0, len(group), size=(5000, len(group)))
    for left, right in [
        ("public_monitor", "public_confidence"),
        ("public_monitor", "public_gru"),
        ("contrastive", "supervised"),
        ("supervised", "no_coda"),
        ("public_monitor", "known_policy_risk"),
    ]:
        loss = (pred[left] - y) ** 2 - (pred[right] - y) ** 2
        values = loss.reshape(len(group), -1).mean(1)[ix].mean(1)
        result[left + "_minus_" + right] = np.quantile(values, [0.025, 0.5, 0.975]).tolist()
    eligible = g >= plan["calibration_groups"]
    for stage in [dict(output=data["base"]), *data["drift"]]:
        q = prob(stage["output"], 1)[idx, 1]
        risk = np.where(gold, 1 - q, q)
        result["drift"].append(
            dict(
                **{k: v for k, v in stage.items() if k != "output"},
                expected_error=float(risk[eligible].mean()),
                sample_error=float(((uniform < q) != gold)[eligible].mean()),
                by_gold=[float(risk[eligible & (gold == j)].mean()) for j in (0, 1)],
            )
        )
    Path("../docs/p5_policy_template.json" if args.template else "../docs/p5_policy.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
