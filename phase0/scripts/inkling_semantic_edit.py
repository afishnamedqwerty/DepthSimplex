"""Interchange the first pass-3 value reader's decoded contrast and its complement."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_belief_transport import load_heads, prepare
from inkling_reader_trace import continue_forecasts, single
from phase0.analysis.inkling import load_checkpoint


def inputs(manifest, transport, reader):
    meta = json.loads(manifest.read_text())
    old = json.loads((transport / "transport.jsonl").open().readline())
    info = json.loads((reader / "settings.json").read_text())
    assert meta["commit"] == old["checkpoint"] == info["checkpoint"]
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    rows = prepare(tok, model.device, old["seed"], len(info["train"]), include_screen=True)
    fits = torch.load(reader / "site_heads.pt", map_location="cpu", weights_only=True)
    old_readers = load_heads(transport / "heads.pt", model.device)[2]
    return model, rows, info, fits, old_readers


def project(delta, direction):
    return float(delta @ direction / direction.square().sum().clamp_min(1e-12))


@torch.no_grad()
def run(model, rows, info, pack, branches, out):
    order, fits = pack["order"], pack["fits"]
    i = order.index((0, "v.input"))
    heads = {r: (v[0][i], v[1][i]) for r, v in fits.items()}
    w, _ = heads["design"]
    basis = w[:, :2] - w[:, 2:]
    basis, _ = torch.linalg.qr(basis)

    def prob(z, role):
        mat, bias = heads[role]
        return (z @ mat + bias).softmax(-1)

    def capture(row, **kw):
        seq = len(row["tokens"])
        return single(model, row, block_positions=range(seq - 4, seq - 1), **kw)

    def site(rec):
        return rec["features"][0, "v.input"][0]

    names = [h for h in sorted(rows) if h not in info["train"]]
    witnesses = {}
    for name in names:
        rec = capture(rows[name])
        witnesses[name] = (site(rec), rec["writer"], rec["logits"][0, rows[name]["ids"]].cpu())
    historical = {h for pair in info["pairs"] for h in pair}
    prospective = []
    for a, b in combinations((h for h in names if h not in historical), 2):
        if a[-1] != b[-1]:
            continue
        true = rows[b]["truth"][0].cpu() - rows[a]["truth"][0].cpu()
        if true.norm() < 0.14:
            continue
        delta = witnesses[b][0] - witnesses[a][0]
        change = basis @ (basis.T @ delta)
        no_belief = delta - change
        if no_belief.norm() <= change.norm():
            continue
        control = no_belief * (change.norm() / no_belief.norm())
        z0, z1 = witnesses[a][0], witnesses[b][0]
        # Choose prospective pairs using clean inputs and frozen heads before forecast replay.
        shifts = [
            project(prob(z + d, "verify") - prob(z, "verify"), target)
            for z, d, target in ((z0, change, true), (z1, -change, -true))
        ]
        nulls = [
            abs(project(prob(z + d, "verify") - prob(z, "verify"), target))
            for z, d, target in ((z0, control, true), (z1, -control, -true))
        ]
        prospective.append((min(shifts) - max(nulls), a, b))
    chosen, used = [], set()
    for score, a, b in sorted(prospective, reverse=True):
        if {a, b} & used:
            continue
        chosen.extend(((a, b), (b, a)))
        used.update((a, b))
        if len(used) == 4:
            break
    pairs = [tuple(p) for p in info["pairs"]] + chosen
    (out / "edit_settings.json").write_text(
        json.dumps(
            dict(
                checkpoint=info["checkpoint"],
                historical=info["pairs"],
                prospective=chosen,
                screened_pairs=len(prospective),
                eligible_histories=len(names),
            ),
            indent=2,
        )
        + "\n"
    )
    with (out / "post_gate.jsonl").open("x", buffering=1) as f:
        for a, b in pairs:
            row, donor = rows[a], rows[b]
            u, _, _ = witnesses[a]
            v, writer, _ = witnesses[b]
            natural = v - u
            signal = basis @ (basis.T @ natural)
            null = natural - signal
            null *= signal.norm() / null.norm().clamp_min(1e-8)
            clean_out = None
            for name, edit, send in (
                ("clean", None, None),
                ("identity", u, None),
                ("writer", None, writer),
                ("full_reader", v, None),
                ("belief_half", u + 0.5 * signal, None),
                ("belief", u + signal, None),
                ("null_half", u + 0.5 * null, None),
                ("null", u + null, None),
            ):
                rec = capture(row, writer=send, value_edit=edit)
                v_actual = site(rec)
                if edit is not None:
                    torch.testing.assert_close(v_actual, edit.to(torch.bfloat16).float(), atol=0, rtol=0)
                later = continue_forecasts(model, row, rec, branches)
                p0 = rec["logits"][0, row["ids"]].softmax(-1).tolist()
                if name == "clean":
                    clean_out = (p0, later)
                if name == "identity":
                    assert (p0, later) == clean_out
                features = {}
                for key in [
                    (0, x)
                    for x in ("v.input", "attention.write", "attention.convolved", "mlp.write", "layer.write")
                ] + [(5, "layer.write"), (11, "layer.write")]:
                    j = order.index(key)
                    z = rec["features"][key][0]
                    features[f"{key[0] + 7}.{key[1]}"] = {
                        r: (z @ x[j] + y[j]).softmax(-1).tolist() for r, (x, y) in fits.items()
                    }
                f.write(
                    json.dumps(
                        dict(
                            recipient=a,
                            donor=b,
                            cohort="prospective" if (a, b) in chosen else "historical",
                            condition=name,
                            recipient_exact=row["truth"].tolist(),
                            donor_exact=donor["truth"].tolist(),
                            edit_norm=float((v_actual - u).norm()),
                            features=features,
                            first_native=p0,
                            **later,
                        )
                    )
                    + "\n"
                )
            print("Post-gate pair", a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior_transport", type=Path)
    p.add_argument("prior_reader", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(*inputs(a.manifest, a.prior_transport, a.prior_reader), a.out)


if __name__ == "__main__":
    main()
