"""Audit the paired P5 panel, cross-fit activation readouts and learn nested mask orders."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path("results/inkling_p5_coda")


def compress():
    a = torch.load(ROOT / "activations.pt", map_location="cpu", weights_only=True)
    result = {}
    for name in ("resid", "b4", "literal_values"):
        x = a[name].double()
        result[name] = (x @ x.T).numpy()
    for label, e in {
        "interaction": a["mask_30"] - a["mask_14"] - a["mask_16"] + a["mask_0"],
        "produced_vs_donor_b4": a["produced"] - a["mask_16"],
        "produced_vs_restored": a["produced"] - a["restored"],
    }.items():
        result[label] = (50 * e.abs().sum(-1)).numpy()
    np.savez(ROOT / "statistics.npz", **result)


def readouts(plan, runs, stats, ok):
    # Two query-specific heads for the change at the donor's indicated answer.
    # The operator and named answer are public in this structured diagnostic.
    rows = plan["rows"]
    n = len(rows)
    src = np.arange(n)
    dst = src ^ 1
    keys = ("application", "alternate")
    slots = np.array([[plan["values"].index(rows[j][k]) for j in dst] for k in keys])
    delta = np.array(runs["mask_16"]["candidate_p"]) - np.array(runs["mask_0"]["candidate_p"])
    y = np.take_along_axis(delta, slots[:, :, None], axis=-1).squeeze(-1).T
    w = np.array([r["written"] for r in rows])
    x = np.array(
        [
            [
                r["written"] / 100,
                r["initial"] / 100,
                int("* 2) +" in r["question"]),
                int("103." in r["question"]),
            ]
            for r in rows
        ]
    )
    features = {"public": x @ x.T, **{k: stats[k] for k in ("resid", "b4", "literal_values")}}

    def fit(k, y, train, test):
        # Center and scale using training rows only. Dual ridge has a free intercept.
        m = k[train].mean(0)
        kc = k - m[:, None] - m[None, :] + m[train].mean()
        kc /= max(kc.diagonal()[train].mean(), 1e-10)
        return kc[np.ix_(test, train)] @ np.linalg.solve(
            kc[np.ix_(train, train)] + np.eye(len(train)) * 0.01, y[train] - y[train].mean(0)
        ) + y[train].mean(0)

    out = {}
    for name, channels in {
        **{k: [k] for k in features},
        "joint": ["resid", "b4"],
        "public_joint": ["public", "resid", "b4"],
        "mean": [],
        "shuffled_joint": ["resid", "b4"],
    }.items():
        pred = np.zeros_like(y)
        written = np.zeros(n)
        for i in src[ok & (src % 2 == 0)]:
            tr = src[ok & (src // 2 != i // 2)]
            te = [i, i + 1]
            gram = np.zeros((n, n))
            for key in channels:
                k = features[key]
                scale = k.diagonal()[tr].mean() - k[np.ix_(tr, tr)].mean()
                gram += k / max(scale, 1e-10)
            # Paired predictor sees both factual states. Include a difference embedding.
            pair = 2 * gram + 2 * gram[dst][:, dst] - gram[dst] - gram[:, dst]
            order = src.copy()
            if name == "shuffled_joint":
                order[tr] = np.roll(tr, 2)
            pred[te] = fit(pair, y[order], tr, te)
            written[te] = fit(gram, w[order], tr, te)
        out[name] = dict(
            written_mae=float(abs(written - w)[ok].mean()),
            mae=abs(pred - y)[ok].mean(0).tolist(),
            rmse=np.sqrt(((pred - y)[ok] ** 2).mean(0)).tolist(),
            pred=pred[ok].tolist(),
        )
    out["zero"] = dict(mae=abs(y[ok]).mean(0).tolist(), rmse=np.sqrt((y[ok] ** 2).mean(0)).tolist())
    out["actual"] = y[ok].tolist()
    return out


def learned_order(loss, bits, byte_fraction):
    # Fixed-size Gibbs masks. Learn one logit per group, shared at all budgets.
    logits = torch.zeros(6, dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.12)
    m = torch.tensor(bits, dtype=torch.double)
    targets = torch.tensor(loss / 100 + 0.01 * byte_fraction)
    for _ in range(160):
        opt.zero_grad()
        scores = m @ logits
        total = sum(scores[m.sum(1) == k].softmax(0) @ targets[m.sum(1) == k] for k in range(1, 6))
        (total + 1.0e-4 * logits.square().sum()).backward()
        opt.step()
    return np.cumsum(1 << np.argsort(-logits.detach().numpy(), kind="stable"))


def masks(runs, cost, ok):
    bits = (np.arange(64)[:, None] >> np.arange(6)) & 1
    size = bits @ cost
    omitted = np.stack([runs[f"mask_{m}"]["omitted"] for m in range(64)]).max(1)
    selected = [[], [], []]
    ix = np.where(ok)[0]
    for i in ix[::2]:
        tr = ok & (np.arange(len(ok)) // 2 != i // 2)
        loss = omitted[:, tr].mean(1)
        order = learned_order(loss, bits, size / size.max())
        ids = [order, np.array([np.where(bits.sum(1) == k, loss, np.inf).argmin() for k in range(1, 7)])]
        for j in [i, i + 1]:
            for a, b in zip(selected[:2], ids, strict=True):
                a.append(b)
            selected[2].append(
                [np.where(bits.sum(1) == k, omitted[:, j], np.inf).argmin() for k in range(1, 7)]
            )
    result = {}
    for label, sel in zip(("nested", "train_best", "hindsight"), selected, strict=True):
        err = omitted[np.array(sel), ix[:, None]]
        result[label] = dict(
            masks=np.array(sel).tolist(),
            mean_worst=err.mean(0).tolist(),
            within5=(err <= 5).sum(0).tolist(),
            mean_bytes=size[np.array(sel)].mean(0).tolist(),
        )
    return result


def expanded(plan, capture, stats, ok):
    """Rank the actually executed interventions under a nominal byte cap.

    Kernel ridge predicts both signed residual energy along donor-base and
    worst reader TV. No intervention results for the held-out pair enter fitting.
    """
    cost = np.array(capture["state_bytes"])
    sizes = {f"mask_{m}": sum(cost[g] for g in range(6) if m & (1 << g)) for m in range(64)}
    n = plan["cut"]
    fractions = dict(
        key=0.5, value=0.5, literal=1 / n, tail=(n - plan["source"] - 1) / n, before=plan["source"] / n
    )
    for label in capture["runs"]:
        if label.startswith("core"):
            group, detail = label[4:].split("_")
            sizes[label] = sizes["mask_" + group] + round(cost[4] * fractions.get(detail, 1 / 6))
    names = list(sizes)
    sizes = np.array(list(sizes.values()))
    actual = [capture["runs"][label] for label in names]
    omega = np.array([r["omitted"] for r in actual]).max(1)
    dots = np.array([r["dot"] for r in actual])
    denom = np.array(actual[0]["norm_sq"])
    # Absolute signed misses in L2 probability points, with a small denominator floor.
    signed = 100 * (denom - dots) / np.sqrt(np.maximum(denom, 1.0e-10))
    error = np.maximum(omega, abs(signed).max(1))
    ids = np.arange(len(ok))
    dst = ids ^ 1
    features = []
    for k in ["b4", "resid"]:
        gram = stats[k]
        # Similarity of donor displacements, made swap invariant.
        distance = gram - gram[dst] - gram[:, dst] + gram[dst][:, dst]
        features.append(distance**2)
    results = []
    for cap in [
        cost[4] // 6,
        cost[4] // 2,
        cost[4],
        cost[4] + cost[3],
        cost[1:5].sum(),
        cost[:5].sum(),
        cost.sum(),
    ]:
        valid = sizes <= cap
        choices = {"constant": [], "conditioned": [], "hindsight": []}
        for i in ids[ok]:
            tr = ids[ok & (ids // 2 != i // 2)]
            y = error[:, tr].T
            kernel = sum(k / max(k.diagonal()[tr].mean(), 1.0e-12) for k in features)
            val = kernel[i, tr] @ np.linalg.solve(
                kernel[np.ix_(tr, tr)] + np.eye(len(tr)), y - y.mean(0)
            ) + y.mean(0)
            for key, v in zip(choices, (y.mean(0), val, error[:, i]), strict=True):
                choices[key].append(np.where(valid, v, np.inf).argmin())
        row = dict(cap=int(cap))
        for key, idx in choices.items():
            sel = (idx, ids[ok])
            row[key] = dict(
                selected=[names[j] for j in idx],
                bytes=float(sizes[idx].mean()),
                mean_worst_tv=float(omega[sel].mean()),
                within5=int((omega[sel] <= 5).sum()),
                worst_abs_signed_mean=float(abs(signed).max(1)[sel].mean()),
                loss=float(error[sel].mean()),
            )
        results.append(row)
    return results


def evaluate(plan, c, stats, limit):
    runs = c["runs"]
    parity = np.array(c["parity_by_lane"])
    ok = (parity.max(0).reshape(-1, 2).max(1) <= limit).repeat(2)
    assert all(np.isfinite(parity.flatten())) and ok.sum() >= 6
    rows = plan["rows"]
    ids = plan["ids"]

    def hits(run, h, key, donor=False):
        return np.array(
            [run["top"][h][i] == ids[plan["values"].index(rows[i ^ int(donor)][key])] for i in range(len(ok))]
        )

    def report(run, subset):
        def data(key):
            return np.array(run[key])[:, subset]

        n = data("norm_sq").sum(1)
        return dict(
            effect=data("effect").mean(1).tolist(),
            omitted=data("omitted").mean(1).tolist(),
            within5=int((data("omitted").max(0) <= 5).sum()),
            rho=np.divide(data("dot").sum(1), n, out=np.zeros_like(n), where=n > 1e-10).tolist(),
            top_changes=(data("top") != np.array(runs["mask_0"]["top"])[:, subset]).sum(1).tolist(),
            mass=data("candidate_p").sum(2).mean(1).tolist(),
            top_application=int(hits(run, 0, "application")[subset].sum()),
            top_final=int(hits(run, 0, "final")[subset].sum()),
            top_alternate=int(hits(run, 1, "alternate")[subset].sum()),
        )

    labels = [
        "mask_0",
        "mask_14",
        "mask_16",
        "mask_30",
        "mask_31",
        "mask_32",
        "mask_46",
        "mask_48",
        "mask_62",
        "mask_63",
        "produced",
        "restored",
        "both_restored",
        "reinstalled",
        "core0_literal",
        "value_null",
        "value_random",
    ]
    types = {}
    for kind in sorted({r["kind"] for r in rows}):
        subset = ok & np.array([r["kind"] == kind for r in rows])
        if not any(subset):
            continue
        types[kind] = dict(n=int(subset.sum()), runs={l: report(runs[l], subset) for l in labels})
    # Only score semantic contrasts when the two predictions differ.
    eligible = ok & np.array([r["written"] != rows[i ^ 1]["written"] for i, r in enumerate(rows)])
    contrasts = {}
    for label in labels:
        contrasts[label] = {
            f"{h}_{k}": int(hits(runs[label], h, k, True)[eligible].sum())
            for h in (0, 1)
            for k in ("final", "application", "alternate", "written")
        }
    return dict(
        n=int(ok.sum()),
        excluded_pairs=np.where(~ok[::2])[0].tolist(),
        eligible=int(eligible.sum()),
        donor_hits=contrasts,
        routes={l: report(r, ok) for l, r in runs.items()},
        by_kind=types,
        comparisons={k: v[:, ok].mean(1).tolist() for k, v in stats.items() if v.shape[0] == 2},
        max_readback_change={
            l: float(abs(np.array(runs[l]["readback_delta"])[ok]).max())
            for l in ("value_null", "value_random")
        },
        charts=readouts(plan, runs, stats, ok),
        expanded=expanded(plan, c, stats, ok),
        acquisition=masks(runs, c["state_bytes"], ok),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compress", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.compress:
        compress()
    plan = json.loads((ROOT / "design.json").read_text())
    c = json.loads((ROOT / "capture.json").read_text())
    assert (
        c["parent_drift"] <= 0.001
        and np.max(c["runs"]["mask_63"]["omitted"]) <= 0.001
        and np.max(c["runs"]["mask_0"]["effect"]) <= 0.001
    )
    stats = dict(np.load(ROOT / "statistics.npz"))
    result = {k: evaluate(plan, c, stats, c[k + "_limit"]) for k in ("primary", "sensitivity")}
    Path("../docs/p5_coda.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
