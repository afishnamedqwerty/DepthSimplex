"""Test whether pre-answer cue state predicts paired responses to one fixed intervention."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from inkling_cue_oracle import fit_oracle, read

MIN_RESPONSE_GAP = 0.10
ORDER_TIE_TOLERANCE = 1.0e-6


def eligible_rows(path, gated):
    groups = defaultdict(list)
    for r in read(path):
        groups[r["group"], r["family"], r["pair"]].append(r)
    records = []
    for index, items in sorted(groups.items()):
        a, b = sorted(items, key=lambda x: x["member"])
        assert a["member"] == 0 and b["member"] == 1 and a["split"] == b["split"]
        assert a["audit"]["level"] == b["audit"]["level"]
        if gated:
            assert a["audit"]["opposite"] != b["audit"]["opposite"]
        else:
            assert a["audit"]["key_source"] != b["audit"]["key_source"]
        assert a["qualified"] == b["qualified"]
        relative = abs(a["key_norm"] - b["key_norm"]) / max(a["key_norm"], b["key_norm"], 1.0e-8)
        if a["qualified"] and relative <= 0.02:
            records.extend((a, b))
    return records, len(groups)


def inputs(rows, train, order, name):
    cue = torch.tensor([r["features"] for r in rows]).float()
    proto = torch.tensor([r["prototypes"] for r in rows]).float()
    clean = torch.tensor(
        [[*r["pre"]["p"], *r["pre"]["mass"], *[x for b in r["pre"]["top_logp"] for x in b]] for r in rows]
    ).float()
    prompt = torch.tensor([[r["family"] == "context"] for r in rows]).float()
    norm = torch.tensor([[r["key_norm"], r["value_norm"]] for r in rows]).float()
    public = torch.cat((prompt, clean), 1)
    magnitudes = torch.cat((public, norm, cue[:, :, [0, 7]].flatten(1)), 1)
    if name == "recipe":
        return prompt
    if name == "clean":
        return public
    if name == "reset_norm":
        return torch.cat((public, norm[:, :1]), 1)
    if name == "value_norm":
        return torch.cat((public, norm[:, 1:]), 1)
    if name == "cue_norm":
        return magnitudes
    if name == "hidden_value_weight":
        return torch.cat((public, torch.tensor([[r["audit"]["value_fraction"]] for r in rows])), 1)
    if name in ("shuffled", "direction_shuffled"):
        ix = torch.arange(len(cue))
        other = ix ^ 1
        other[train] = ix[train]
        cue = cue[other]
    if name in (
        "direction",
        "direction_shuffled",
        "norm_and_direction",
        "mode_geometry",
        "reference_geometry",
    ):
        value = cue[:, :, 8:]
        inv = proto[:, :, 8:]
        if name == "mode_geometry":
            a = [i for i in train if rows[i]["audit"]["opposite"]]
            b = [i for i in train if not rows[i]["audit"]["opposite"]]
            basis = torch.nn.functional.normalize((value[a] - value[b]).mean(0), dim=-1)
            gv = (value * basis).sum(-1)
        elif name != "reference_geometry":
            basis = torch.nn.functional.normalize(inv[train].mean(0), dim=-1)
            gv = (value * basis).sum(-1)
        else:
            # Constructed upper control. The held-out reference donor is supplied explicitly.
            gv = (value * inv).sum(-1) / inv.square().sum(-1).clamp_min(1.0e-8)
        return torch.cat((magnitudes if name == "norm_and_direction" else public, gv), 1)
    if name in (
        "selected4",
        "selected8",
        "random4",
        "random8",
        "values_only",
        "keys_only",
        "shuffled",
        "all",
    ):
        if name.startswith(("selected", "random")):
            k = int(name[-1])
            active = (
                order[:k]
                if name.startswith("selected")
                else torch.randperm(cue.shape[1], generator=torch.Generator().manual_seed(6523))[:k]
            )
            cue = cue[:, active]
        elif name == "keys_only":
            cue = cue[:, :, :7]
        elif name == "values_only":
            cue = cue[:, :, 7:]
        return torch.cat((public, cue.flatten(1)), 1)
    raise ValueError(name)


def summarize(out, masks):
    settings = json.loads((out / "settings.json").read_text())
    gated = settings.get("intervention") == "gated_values"
    rows, n_pairs = eligible_rows(out / "twins.jsonl", gated)
    splits = {k: [i for i, r in enumerate(rows) if r["split"] == k] for k in ("train", "calibration", "test")}
    test, train, cal = (splits[k] for k in ("test", "train", "calibration"))

    def ids(ix):
        return sorted({rows[i]["group"] for i in ix})

    screen = read(out / "screen.jsonl")
    summary = dict(
        id_layout={k: ids(v) for k, v in splits.items()},
        rows_by_split={k: len(v) for k, v in splits.items()},
        prior_pairs=n_pairs,
        paired_groups=[(r["group"], r["family"], len(r.get("matches", [])), r["qualified"]) for r in screen],
        settings=settings,
    )
    if not train or not test or not cal:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return
    assert all(set(ids(v)).isdisjoint(ids(w)) for v, w in ((test, train), (test, cal), (train, cal)))
    order = torch.tensor(json.loads(masks.read_text())["indices"])
    pre = torch.tensor([r["pre"]["p"] for r in rows])
    post = torch.tensor([r["post"]["p"] for r in rows])
    y = post - pre
    observed = y[test].reshape(-1, 2, 2)
    contrast = observed[:, 0] - observed[:, 1]
    # The reversal effect on flip recipients is +B on input B and +A on input A after a copy transplant.
    oriented = (contrast[:, 0] - contrast[:, 1]) * 0.5
    consequential = oriented.abs() >= MIN_RESPONSE_GAP
    summary.update(
        identity_drift=max(r["identity_drift"] for r in rows),
        match_gap=mean(rows[i]["clean_gap"] for i in test[::2]),
        max_match_gap=max(rows[i]["clean_gap"] for i in test),
        mean_key_mismatch=mean(
            abs(rows[i]["key_norm"] - rows[i ^ 1]["key_norm"])
            / max(rows[i]["key_norm"], rows[i ^ 1]["key_norm"], 1.0e-8)
            for i in test[::2]
        ),
        nontrivial_pairs=int(consequential.sum()),
        response_gap=float(oriented.abs().mean()),
        different_edited_choices=sum(
            rows[i]["post"]["greedy"] != rows[i ^ 1]["post"]["greedy"] for i in test[::2]
        ),
    )
    if gated:
        summary.update(
            max_full_clean_gap=max(rows[i]["full_clean_gap"] for i in test),
            max_column_norm_gap=max(rows[i]["column_norm_gap"] for i in test),
        )
    method_names = [
        "recipe",
        "clean",
        "reset_norm",
        "value_norm",
        "cue_norm",
        "direction",
        "direction_shuffled",
        "norm_and_direction",
        "all",
        "selected4",
        "selected8",
        "random4",
        "random8",
        "shuffled",
        "keys_only",
        "values_only",
        "reference_geometry",
    ]
    method_names += ["mode_geometry"] if gated else ["hidden_value_weight"]
    scores = {}
    with (out / "predictions.jsonl").open("w", buffering=1) as sink:
        for name in method_names:
            z = inputs(rows, train, order, name)
            for nonlinear in (
                (False, True)
                if name
                in ("clean", "cue_norm", "all", "selected4", "selected8", "random4", "random8", "shuffled")
                else (False,)
            ):
                key = name + ("_mlp" if nonlinear else "")
                val, raw = fit_oracle(z[train], y[train], [z[cal], z[test]], nonlinear=nonlinear)
                estim = raw if name == "recipe" else (pre[test] + raw).clamp(0, 1) - pre[test]
                pair = estim.reshape(-1, 2, 2)
                diff = pair[:, 0] - pair[:, 1]
                estimated = (diff[:, 0] - diff[:, 1]) * 0.5
                # Ties fail ordering because they do not distinguish the two matched executions.
                ok = ((estimated * oriented) > 0) & (estimated.abs() > ORDER_TIE_TOLERANCE)
                per_pair = []
                for j, i in enumerate(test[::2]):
                    r = rows[i]
                    record = dict(
                        method=key,
                        group=r["group"],
                        family=r["family"],
                        pair=r["pair"],
                        actual=observed[j].tolist(),
                        predicted=pair[j].tolist(),
                        observed_oriented_gap=float(oriented[j]),
                        predicted_oriented_gap=float(estimated[j]),
                        correct_order=bool(ok[j]),
                        consequential=bool(consequential[j]),
                    )
                    sink.write(json.dumps(record) + "\n")
                    per_pair.append(record)
                groups = {g: [j for j, r in enumerate(per_pair) if r["group"] == g] for g in ids(test)}
                scores[key] = dict(
                    response_mae=float((estim - y[test]).abs().mean()),
                    paired_mae=float((diff - contrast).abs().mean()),
                    oriented_mae=float((estimated - oriented).abs().mean()),
                    order_correct=int(ok.sum()),
                    order_n=len(ok),
                    consequential_correct=int((ok & consequential).sum()),
                    consequential_n=int(consequential.sum()),
                    cal_mae=float((((pre[cal] + val).clamp(0, 1) - pre[cal]) - y[cal]).abs().mean()),
                    group_order={g: [int(ok[ix].sum()), len(ix)] for g, ix in groups.items()},
                    group_oriented_mae={
                        g: float((estimated[ix] - oriented[ix]).abs().mean()) for g, ix in groups.items()
                    },
                )
    scores["zero_contrast"] = dict(
        paired_mae=float(contrast.abs().mean()),
        oriented_mae=float(oriented.abs().mean()),
        order_correct=0,
        order_n=len(oriented),
        consequential_correct=0,
        consequential_n=int(consequential.sum()),
        group_oriented_mae={
            g: mean(float(oriented[j].abs()) for j, i in enumerate(test[::2]) if rows[i]["group"] == g)
            for g in ids(test)
        },
    )
    summary["scores"] = scores
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--mask", type=Path, default=Path("results/inkling_cue_mattr/mask.json"))
    a = p.parse_args()
    summarize(a.out, a.mask)


if __name__ == "__main__":
    main()
