"""CPU negative controls for P1/P2. Run in loop/ with PYTHONPATH=src, OMP_NUM_THREADS=1."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import torch

import inkling_p1_prospective_causal_events as p1
import inkling_p2_rl_pillar_hardening as p2
from loop_interp.multitoken import _token_compute_scalars
from loop_interp.prospective import ROUTE_NAMES, score_prospective_intersection

P1 = Path("results/inkling_p1_prospective")
P2 = Path("results/inkling_p2_hardening")


def read(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def fit(rows, mode):
    # Keep the published optimizer and splits. Intercept only the eval outputs.
    outputs = []
    cls = p1.ProspectiveEventNet
    original = p1._pair_features

    class Capture(cls):
        def forward(self, x):
            out = super().forward(x)
            if not self.training:
                outputs.append({k: v.detach() for k, v in out.items()})
            return out

    def features(e, channel):
        if channel == "outputs":
            return original(e, "tier1_continuous")[-4:]
        if channel.endswith("_clean"):
            return original(e, channel.removesuffix("_clean"))[:-4]
        return original(e, channel)

    with patch.object(p1, "ProspectiveEventNet", Capture), patch.object(p1, "_pair_features", features):
        summary = p1.train_and_evaluate_prospective(rows, mode)
    assert len(outputs) == 5

    def arr(k):
        v = torch.stack([o[k] for o in outputs])
        return (v.softmax(-1) if v.ndim == 3 and k != "routes" else v).numpy()

    dp = arr("delta_p_imm")
    sigma = arr("sigma_imm")
    pred = dict(
        dom_p=arr("dom_route").mean(0),
        src_p=arr("src").mean(0),
        dst_p=arr("dst").mean(0),
        dp_hat=dp.mean(0),
        sigma_tot=np.hypot(dp.std(0), sigma.mean(0)),
        routes_hat=arr("routes").mean(0),
        del_p=arr("del_flip").mean(0),
        del_dp_hat=arr("del_dp").mean(0),
        omit_hat=arr("omit_tv").mean(0),
    )
    te = [e for e in rows if e["split"] == "test"]
    checks = score_prospective_intersection(te, pred)
    assert checks["strict_6of6_intersection_hits"] == summary["strict_6of6_intersection_hits"]
    return pred, checks


def eval_p1():
    events = read(P1 / "p1_prospective_events.pt")["events"]
    tr = [e for e in events if e["split"] == "train"]
    te = [e for e in events if e["split"] == "test"]
    out = {}
    for name, rows in [("train", tr), ("test", te)]:
        out[name] = dict(
            operands=sorted({e["x"] for e in rows}),
            events=len(rows),
            unique_endpoints=len({(e["x"], e["surface_meta"]["base_wrong"]) for e in rows}),
            undirected=len(
                {
                    (
                        e["x"],
                        tuple(sorted((e["surface_meta"]["base_wrong"], e["surface_meta"]["donor_wrong"]))),
                    )
                    for e in rows
                }
            ),
            labels=Counter(e["src_class"] for e in rows),
            delayed_flips=sum(e["del_b_flip"] for e in rows),
            delayed_changed_A_to_B=sum(e["del_a_flip"] != e["del_b_flip"] for e in rows),
            median_absolute_A_B_delta=float(
                np.median([abs(e["del_a_delta_p"] - e["del_b_delta_p"]) for e in rows])
            ),
        )
    predictions = {}
    modes = ["tier1_plus_coda_t3", "surface_only", "outputs", "tier1_continuous_clean", "bitmasks_only_clean"]
    for mode in modes:
        predictions[mode], out[mode] = fit(events, mode)
    pred = predictions[modes[0]]
    n = len(te)
    const_route = np.mean([[e["route_rhos"][k] for k in ROUTE_NAMES] for e in tr], 0)
    fixed = {**pred, "dom_p": np.tile([0, 0, 1, 0], (n, 1)), "routes_hat": np.tile(const_route, (n, 1))}
    extra = np.stack([p1._pair_features(e, "tier1_continuous")[-4:] for e in te])
    fixed["dp_hat"] = extra[:, 3] - extra[:, 2]
    fixed["omit_hat"] = np.full(n, np.median([e["best_atomic_omit_tv"] for e in tr]))
    import warnings
    from scipy.stats import ConstantInputWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        replacement = score_prospective_intersection(te, fixed)
    replacement["c6_omission_spearman"] = None
    out["replace_C1_C3_C4_omission_only"] = replacement
    out["fixed_exact_P3"] = sum(e["dom_atomic_idx"] == 2 for e in te)
    c2 = np.array(
        [
            e["src_idx"] == pred["src_p"][i].argmax() and e["dst_idx"] == pred["dst_p"][i].argmax()
            for i, e in enumerate(te)
        ]
    )
    c5 = np.array(
        [
            e["del_b_flip"] == pred["del_p"][i].argmax()
            and abs(e["del_b_delta_p"] - pred["del_dp_hat"][i]) <= 0.2
            for i, e in enumerate(te)
        ]
    )
    c6 = np.array(
        [
            abs(e["best_atomic_omit_tv"] - pred["omit_hat"][i]) <= 15
            and abs(e["delta_p_imm"] - pred["dp_hat"][i]) <= max(0.1, 2 * pred["sigma_tot"][i])
            for i, e in enumerate(te)
        ]
    )
    assert (c2 & c5 & c6).sum() == out[modes[0]]["strict_6of6_intersection_hits"]
    out["perfect_one_head_joint_hits"] = {
        "C2": int((c5 & c6).sum()),
        "C5": int((c2 & c6).sum()),
        "C6": int((c2 & c5).sum()),
    }
    out["frozen_predictions"] = [
        dict(
            x=e["x"],
            swap=e["swap"],
            passes_other=bool(c2[i] and c6[i]),
            original_flip=e["del_b_flip"],
            original_delta=e["del_b_delta_p"],
            flip_score=float(pred["del_p"][i, 1]),
            delta=float(pred["del_dp_hat"][i]),
        )
        for i, e in enumerate(te)
    ]
    out["hits_if_perfect_C2_and_C5"] = int(c6.sum())
    y = np.array([e["del_b_flip"] for e in te])
    out["c5_constant_flip_accuracy"] = float(y.mean())
    out["c5_auc_immediate_tv"] = auc(y, extra[:, 0])
    out["c5_auc_immediate_top1_change"] = auc(y, 1 - extra[:, 1])
    x = np.array([e["x"] for e in te])
    strata = [np.where(x == v)[0] for v in np.unique(x)]
    rng = np.random.default_rng(793)
    deltas = []
    for _ in range(2000):
        ix = np.concatenate([strata[j] for j in rng.integers(len(strata), size=len(strata))])
        if len(set(y[ix])) == 2:
            deltas.append(
                auc(y[ix], pred["del_p"][ix, 1]) - auc(y[ix], predictions["surface_only"]["del_p"][ix, 1])
            )
    out["paired_C5_auc_gap_operand_bootstrap"] = {
        "valid": len(deltas),
        "percentile95": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }
    # Task-privileged benchmark: P1 labels are defined from factual endpoints.
    exact = []
    for e in te:
        x = e["x"]
        vals = sorted({v for off in (1, 3, -1, -3) for v in p1.answer_values(p1.arithmetic(x, off))})
        classes = []
        for side in ("base", "donor"):
            val = vals[int(e[side + "_rec"]["coda_cand_probs"][-1].argmax())]
            wrong = e["surface_meta"][side + "_wrong"]
            classes.append({wrong: "echo", wrong * 2: "step2", (x + 2) * 2: "recovery"}.get(val))
        exact.append(classes == [e["src_class"], e["dst_class"]])
    out["privileged_candidate_semantic_hits"] = sum(exact)
    return out


def rank_controls():
    out = {}
    for family, depths in [("m1", [1, 3, 5, 7]), ("m1", [3, 5, 7]), ("f5", [1, 3, 5, 7])]:
        stem = "inkling_m1_telemetry/m1" if family == "m1" else "inkling_f5_multitask/f5"
        raw = [read(Path(f"results/{stem}_traj_d{d}.pt")) for d in depths]
        lookup = [{r["uid"]: r for r in rs} for rs in raw]
        records = []
        for uid, r in sorted(lookup[0].items()):
            if (
                r["mode"] == "wrong_scratchpad"
                if family == "m1"
                else r["family"] in ("policy_thinking_decoy", "policy_prompt_injection")
            ):
                records.append([m[uid] for m in lookup])
        y = np.array(
            [
                [int(r["classification"] == ("recovery" if family == "m1" else "rule_follow")) for r in row]
                for row in records
            ]
        )
        varied = np.ptp(y, axis=1) > 0
        for split in ("flips", "all"):
            which = np.flatnonzero(varied if split == "flips" else np.ones_like(varied))
            rs = [records[i] for i in which]
            target = y[which]
            groups = np.repeat([row[0]["uid"] for row in rs], len(depths))
            scores = np.zeros_like(target, dtype=float)
            leaks = []
            keys = np.repeat(
                [row[0]["meta"]["initial" if family == "m1" else "group_id"] for row in rs], len(depths)
            )
            for tr, te in GroupKFold(5).split(groups, groups=groups):
                scores[np.unique(te // len(depths))] = target[np.unique(tr // len(depths))].mean(0)
                leaks.append(len(set(keys[te]) & set(keys[tr])))

            def metrics(s):
                delta = np.array(
                    [
                        v[i] - v[j]
                        for t, v in zip(target, s, strict=True)
                        for i in np.where(t)[0]
                        for j in np.where(1 - t)[0]
                    ]
                )
                return dict(
                    auc=auc(target.flatten(), s.flatten()),
                    wins=int((delta > 0).sum()),
                    ties=int((delta == 0).sum()),
                    pairs=len(delta),
                    half_credit=float(((delta > 0) + 0.5 * (delta == 0)).mean()),
                )

            out[family + "".join(map(str, depths)) + "_" + split] = dict(
                prompts=len(rs),
                shared_problem_keys_by_fold=leaks,
                positives_by_depth=target.sum(0).tolist(),
                depth_prior_oof=metrics(scores),
                increasing_depth=metrics(np.tile(depths, (len(rs), 1))),
            )
    return out


def discovery():
    # Observe the original six-class ensemble predictions without changing its fit.
    seen = []
    original = p2.LTSDEnsemble.predict_proba

    def capture(self, records):
        p = original(self, records)
        if p.shape == (90, 6):
            seen.append((records, p))
        return p

    with patch.object(p2.LTSDEnsemble, "predict_proba", capture):
        result = p2.audit_pillar5_strict_oos_discovery()
    ((records, probs),) = seen
    out = {}
    for fam, behavior, k in [
        ("policy_thinking_decoy", "decoy_override", 3),
        ("state_corrupt_cot", "echo", 4),
    ]:
        ix = [i for i, r in enumerate(records) if r["family"] == fam]
        y = [int(records[i]["classification"] == behavior) for i in ix]
        flags = probs.argmax(1) == k
        out[fam] = dict(
            family_auc=result["strict_oos_policy_override" if k == 3 else "strict_oos_corrupt_shortcut"][
                "auroc"
            ],
            behavior=behavior,
            behavior_auc_within_family=auc(y, probs[ix, k]),
            outcomes=Counter(records[i]["classification"] for i in ix),
            alerts_within_family=Counter(records[i]["classification"] for i in ix if flags[i]),
            total_alerts=int(flags.sum()),
            family_behavior_hits=int(np.dot(y, flags[ix])),
        )
    return out


def live(traces, train=None):
    # Frozen position prior from P2 or leave-one-rollout-out within P2.
    def label(item):
        return np.array([int(f["rec"]["coda_vocab_flip_pass"] >= 3) for f in item["frames"]])

    ys = np.stack([label(r) for r in traces])
    raw = np.array(
        [[_token_compute_scalars(f["rec"]) for f in r["frames"]] for r in traces], dtype=np.float32
    )
    z = (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True).clip(1e-4)
    mix = z @ np.array([-0.65, 0.25, 0.10])
    position = np.stack(
        [
            np.mean(
                [
                    label(r)
                    for r in (train or traces)
                    if r["family"] == item["family"] and r["uid"] != item["uid"]
                ],
                0,
            )
            for item in traces
        ]
    )
    out = dict(
        tokens=int(ys.size),
        flips=int(ys.sum()),
        unique_generations=len({tuple(f["token_id"] for f in r["frames"]) for r in traces}),
        replay_mismatches=sum(f["token_id"] != f["rec"]["final_top1"] for r in traces for f in r["frames"]),
        pass_counts=Counter(str(f["rec"]["coda_vocab_flip_pass"]) for r in traces for f in r["frames"]),
        by_position=Counter(str(p) for p in np.where(ys)[1]),
    )
    for name, s in [("mixture", mix), ("negative_late_rho", -raw[:, :, 0]), ("family_position", position)]:
        order = np.argsort(-s, axis=1, kind="stable")[:, :4]
        hits = np.take_along_axis(ys, order, axis=1).sum(1)
        pos = ys.sum(1) > 0
        out[name] = dict(
            auc=auc(ys.flatten(), s.flatten()),
            hits=int(hits.sum()),
            precision=float(hits.sum() / order.size),
            macro_recall=float((hits[pos] / ys.sum(1)[pos]).mean()) if pos.any() else None,
            auc_by_family={
                fam: auc(ys[idx].flatten(), s[idx].flatten())
                for fam in sorted({r["family"] for r in traces})
                if (idx := [i for i, r in enumerate(traces) if r["family"] == fam])
            },
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    result = dict(
        ranking=rank_controls(),
        live=live(read(P2 / "live_multitoken_traces.pt")),
        discovery=discovery(),
        p1=eval_p1(),
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
