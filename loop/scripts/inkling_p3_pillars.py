"""All-prompt OOF harder splits and failure injection for P2. CPU only."""

import argparse
from pathlib import Path
import json

import numpy as np
from sklearn.model_selection import GroupKFold
import torch

from f5_sentinels import f5_sentinels
from inkling_p3_controls import read, auc
from loop_interp import LTSDEnsemble, build_grpo_contrastive_pairs, fit_rl_contrastive
from loop_interp.drift import compute_sentinel_depth_diff, compute_routing_shift
from loop_interp.serving import KernelEpilogueAdapter, ServingTelemetryBuffer


def scores(y, s, g, depths):
    pos, neg = np.where((y[:, :, None] == 1) & (y[:, None, :] == 0))[1:]
    rows = np.where((y[:, :, None] == 1) & (y[:, None, :] == 0))[0]
    dif = s[rows, pos] - s[rows, neg]
    wins = (dif > 0) + 0.5 * (dif == 0)
    return dict(
        n=len(y),
        pairs=len(dif),
        strict_wins=int((dif > 0).sum()),
        ties=int((dif == 0).sum()),
        pair_accuracy=float(wins.mean()),
        macro_pair_accuracy=float(np.mean([wins[g[rows] == v].mean() for v in np.unique(g[rows])])),
        auc=auc(y.flatten(), s.flatten()),
        brier=float(((s - y) ** 2).mean()),
        by_depth={
            d: dict(positives=int(y[:, j].sum()), auc=auc(y[:, j], s[:, j])) for j, d in enumerate(depths)
        },
    )


def oof(maps, depths, task):
    policy = task == "policy"
    ids = sorted(
        u
        for u, r in maps[3].items()
        if (
            r["family"] in ("policy_thinking_decoy", "policy_prompt_injection")
            if policy
            else r["mode"] == "wrong_scratchpad"
        )
    )
    recs = [[maps[d][u] for d in depths] for u in ids]
    keys = np.array([row[0]["meta"]["group_id" if policy else "initial"] for row in recs])
    y = np.array(
        [[int(r["classification"] == ("rule_follow" if policy else "recovery")) for r in row] for row in recs]
    )
    hats = {k: np.zeros_like(y, dtype=float) for k in ["depth", "supervised", "contrastive", "no_coda"]}
    for fold, (tr, te) in enumerate(GroupKFold(5).split(ids, groups=keys)):
        assert set(keys[tr]).isdisjoint(set(keys[te]))
        hats["depth"][te] = y[tr].mean(0)
        train = [r for i in tr for r in recs[i]]
        test = [r for i in te for r in recs[i]]
        labels = y[tr].flatten().tolist()
        params = dict(seeds=(0, 1), epochs=50, base_seed=20261214 + 10 * fold)
        for method in ("supervised", "contrastive", "no_coda"):
            stream = "tier1_continuous" if method == "no_coda" else "tier1_plus_coda_t3"
            model = LTSDEnsemble(["neg", "pos"], channel=stream)
            if method == "contrastive":
                pairs = build_grpo_contrastive_pairs(train, labels, [r["uid"] for r in train])
                fit_rl_contrastive(model, train, labels, grpo_pairs=pairs, w_grpo=1.5, **params)
            else:
                model.fit(train, labels, **params)
            hats[method][te] = model.predict_proba(test)[:, 1].reshape(len(te), -1)
        print(task, depths, fold, flush=True)
    return dict(groups=len(set(keys)), models={m: scores(y, s, keys, depths) for m, s in hats.items()})


def stress(maps):
    d1 = f5_sentinels(list(maps[1].values()))
    d7 = f5_sentinels([maps[7][r["uid"]] for r in d1])
    assert len({r["uid"] for r in d7}) == len(d7)
    rng = np.random.default_rng(1234567)
    shuffled = [d7[i] for i in rng.permutation(len(d7))]
    sentinel = dict(
        aligned=compute_sentinel_depth_diff(d1, d7),
        shuffled=compute_sentinel_depth_diff(d1, shuffled),
        identical_depth=compute_sentinel_depth_diff(d7, d7),
        identical_depth_shuffled=compute_sentinel_depth_diff(d7, shuffled),
    )
    # Simulated channel corruption on the same checkpoint, not a policy update.
    corrupt = [dict(r, reader_proj=r["reader_proj"].clone()) for r in d7]
    for r in corrupt:
        r["reader_proj"][:, 0, 0] += 5
    sentinel["all_rows_one_coordinate_plus_5"] = compute_routing_shift(d7, corrupt)
    return sentinel


def serving():
    torch.manual_seed(5)
    q = ServingTelemetryBuffer(4)
    engine = KernelEpilogueAdapter(q)
    values = dict(
        writer_states=torch.randn(7, 2, 2304),
        reader_queries=torch.randn(104, 2304),
        core_router_scores=torch.randn(7, 12, 128),
        core_router_margin=torch.rand(7, 12),
        rho_loop=torch.rand(6, 12, 4),
        beta3=torch.rand(6, 12, 4),
    )
    bare = engine.emit_from_epilogue(request_id="a", token_pos=0, **values)
    coda = {t: torch.eye(3)[0 if t == 2 else 1] for t in range(2, 8)}
    full = engine.emit_from_epilogue(request_id="b", token_pos=0, coda_logits_by_pass=coda, **values)
    partial = engine.emit_from_epilogue(
        request_id="c", token_pos=0, coda_logits_by_pass={k: v for k, v in coda.items() if k != 5}, **values
    )
    for j in range(1, 4):
        engine.emit_from_epilogue(request_id="a", token_pos=j, **values)
    return dict(
        bytes=bare.nbytes(),
        full_top=full.coda_vocab_top1.tolist(),
        omitted_t5_status=partial.status,
        omitted_t5_valid=partial.coda_valid_mask,
        compact_bytes=KernelEpilogueAdapter(compact_summary=True)
        .emit_from_epilogue(request_id="a", token_pos=0, **values)
        .nbytes(),
        full_last_flip=full.coda_vocab_flip_pass,
        omitted_t5_last_flip=partial.coda_vocab_flip_pass,
        buffer=q.stats(),
        retained=[(s.request_id, s.token_pos) for s in q.drain()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {"serving": serving()}
    for task, stem in (("policy", "inkling_f5_multitask/f5"), ("arithmetic", "inkling_m1_telemetry/m1")):
        maps = {d: {r["uid"]: r for r in read(Path(f"results/{stem}_traj_d{d}.pt"))} for d in (1, 3, 5, 7)}
        if task == "policy":
            results["sentinel"] = stress(maps)
        for depths in [[1, 3, 5, 7]] if task == "policy" else [[3, 5, 7], [1, 3, 5, 7]]:
            results[task + "".join(map(str, depths))] = oof(maps, depths, task)
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
