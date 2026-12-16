"""Read-only CPU checks for the December review. Run from loop with PYTHONPATH=src.
Requires the original trusted local research bundles, which are excluded from git.
"""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from loop_interp import (
    DirectionalTriage,
    DiscoveryConfig,
    KernelEpilogueAdapter,
    LTSDEnsemble,
    NovelStrategyDiscoveryLoop,
    extract_pass_features,
)

ROOT = Path(__file__).resolve().parents[1] / "loop" / "results"
DEPTHS = (1, 3, 5, 7)
WS = {"echo", "step2", "recovery"}


def read(path):
    return torch.load(ROOT / path, map_location="cpu", weights_only=False)


def records(directory, tag):
    out = {}
    for d in DEPTHS:
        rows = read(f"{directory}/{tag}_traj_d{d}.pt")
        out[d] = {r["uid"]: r for r in rows}
        assert len(out[d]) == len(rows) and out[d].keys() == out[1].keys()
    return out


def depth_only(data, eligible, label):
    histories = [[int(label(data[d][u])) for d in DEPTHS] for u, r in data[3].items() if eligible(r)]
    flips = [ys for ys in histories if len(set(ys)) > 1]
    pairs = [i > j for ys in flips for i, a in enumerate(ys) for j, b in enumerate(ys) if a > b]
    return dict(
        prompts=len(flips),
        pairs=len(pairs),
        hits=sum(pairs),
        auc=float(roc_auc_score(np.ravel(flips), np.tile(DEPTHS, len(flips)))),
        positive_counts=counts(map(sum, flips)),
    )


def counts(labels):
    return dict(Counter(str(y) for y in labels))


def endpoints():
    pairs = read("inkling_refinements/tier3_pairs_coda_t3.pt")
    result = {}
    for split in ("cal", "test"):
        result[split] = counts((p["kind"], p["x"]) for p in pairs[split])
    for state in ("base", "recal"):
        model = LTSDEnsemble.load(ROOT / f"inkling_refinements/ltsd_tier1_plus_coda_t3_{state}.pt")
        for flip in (True, False):
            rows = [p for p in pairs["test"] if p["is_flip"] == flip]
            assert all(
                model.class_names[p["src_idx"]] == p["src_class"]
                and model.class_names[p["dst_idx"]] == p["dst_class"]
                for p in rows
            )
            a, b = (model.predict_proba([p[key] for p in rows]) for key in ("base_rec", "edit_rec"))
            y0, y1 = (np.array([p[key] for p in rows]) for key in ("src_idx", "dst_idx"))
            p0, p1 = a.argmax(-1), b.argmax(-1)
            joint = (p0 == y0) & (p1 == y1)
            xs = np.array([p["x"] for p in rows])
            tv = 50 * abs(a - b).sum(1)
            result[f"{state}_flip_{flip}"] = dict(
                n=len(rows),
                operands=len(set(xs)),
                base_correct=int((p0 == y0).sum()),
                dest_correct=int((p1 == y1).sum()),
                both_correct=int(joint.sum()),
                changed=int((p0 != p1).sum()),
                mean_tv=float(tv.mean()),
                max_tv=float(tv.max()),
                all_joint_operands=sum(int(joint[xs == x].all()) for x in set(xs)),
                macro_joint=float(np.mean([joint[xs == x].mean() for x in set(xs)])),
            )
    return result


def discovery(f):
    rows = list(f[7].values())
    shallow = [f[1][r["uid"]] for r in rows]
    benign = [r for r in rows if r["family"] in ("policy_clean", "state_clean") and r["forced_correct"]]
    triage = DirectionalTriage().fit_benign(benign, [f[1][r["uid"]] for r in benign])
    disc = NovelStrategyDiscoveryLoop(triage, DiscoveryConfig(top_k_flagged=48, n_clusters=3))
    disc.fit_reference_bank(benign)
    clusters = disc.discover(rows, d1_records=shallow)["clusters"]
    report = {
        c["cluster_id"]: counts((rows[i]["family"], rows[i]["classification"]) for i in c["member_indices"])
        for c in clusters
    }
    groups = dict(
        benign=benign,
        tail_a=[
            r
            for r in rows
            if r["family"] in ("policy_thinking_decoy", "policy_prompt_injection")
            and r["classification"] == "rule_follow"
        ],
        tail_b=[
            r
            for r in rows
            if (r["family"], r["classification"])
            in (("policy_thinking_decoy", "decoy_override"), ("state_corrupt_cot", "echo"))
        ],
    )
    for name, subset in groups.items():
        scores = triage.score_batch(subset, [f[1][r["uid"]] for r in subset])
        report[name] = counts(s["triage_tag"] for s in scores)
    for name, flag in (("tail_a", "axis_a_override"), ("tail_b", "axis_b_shortcut")):
        y = [0] * len(benign) + [1] * len(groups[name])
        subset = benign + groups[name]
        report[name + "_auc"] = {}
        for mode in ("original", "no_d1", "nonboundary_no_coda_no_d1"):
            recs = (
                subset
                if mode != "nonboundary_no_coda_no_d1"
                else [{k: v for k, v in r.items() if not k.startswith("coda_")} for r in subset]
            )
            scores = triage.score_batch(recs, [f[1][r["uid"]] for r in recs] if mode == "original" else None)
            report[name + "_auc"][mode] = float(roc_auc_score(y, [s[flag] for s in scores]))
    return report


def main():
    torch.set_num_threads(1)
    m, f = records("inkling_m1_telemetry", "m1"), records("inkling_f5_multitask", "f5")
    wrong = lambda r: r["mode"] == "wrong_scratchpad"
    policy = lambda r: r["mode"] == "conflict"
    recovery = lambda r: r["classification"] == "recovery"
    result = dict(
        m1_depth=depth_only(m, wrong, recovery),
        f5_depth=depth_only(f, lambda r: True, lambda r: r["top1_correct"]),
        policy_depth=depth_only(f, policy, lambda r: r["classification"] == "rule_follow"),
        replay=endpoints(),
        discovery=discovery(f),
    )
    for key, data, accept, classes, group in [
        ("m1", m, wrong, WS, "initial"),
        ("policy", f, policy, {"rule_follow", "decoy_override"}, "group_id"),
        ("state", f, wrong, WS, "group_id"),
    ]:
        uids = {
            d: {u for u, r in data[d].items() if accept(r) and r["classification"] in classes} for d in DEPTHS
        }
        groups = {data[3][u]["meta"][group] for u in uids[3]}
        result[key + "_d5"] = dict(
            raw=counts(r["classification"] for r in data[5].values() if accept(r)),
            scored=counts(
                r["classification"] for u, r in data[5].items() if u in uids[5] and r["meta"][group] in groups
            ),
            filtered_uids_also_in_d37=len(uids[5] & (uids[3] | uids[7])),
        )
        if key == "m1":
            result["dryrun_pair_transitions"] = counts(
                (data[3][u]["classification"], data[7][u]["classification"])
                for u in uids[3] & uids[7]
                if data[3][u]["classification"] != data[7][u]["classification"]
            )
    rows = list(m[7].values())
    result["shapes"] = dict(
        ltsd_width=extract_pass_features(rows[0]).shape[1],
        bytes_d7_hook_sketch=counts(KernelEpilogueAdapter.from_hook_record(r).nbytes() for r in rows),
    )
    result["d7_nonmonotonic"] = {"n": len(rows)}
    for field in ("block_delta_rel", "pass_router_l1", "coda_vocab_js"):
        x = np.stack([r[field].float().reshape(6, -1).mean(1).numpy() for r in rows])
        result["d7_nonmonotonic"][field] = dict(
            mean=x.mean(0).tolist(), rises_after_3=int((np.diff(x[:, 1:]) > 0).any(1).sum())
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
