"""Aggregate independent-site readouts and paired causal effects for the pass-3 reader trace."""

import argparse
import json
from pathlib import Path

import numpy as np

from inkling_belief_transport_report import fraction, phi, tv

READERS = ("q", "k", "v", "mlp")
STAGES = ("routed", "gain_payload", "mixed", "input")
WRITES = ("attention.write", "attention.convolved", "mlp.write", "layer.write")
ROLES = ("design", "verify")
EMISSION_CONTRAST = 0.22
COMPARISONS = {
    "writer": ("writer", "clean"),
    "writer_with_observations_masked": ("obs_mask_writer", "obs_mask_clean"),
    "writer_with_context_masked": ("other_mask_writer", "other_mask_clean"),
    "writer_with_donor_kv": ("obs_kv_writer", "obs_kv_clean"),
    "donor_kv_only": ("obs_kv_clean", "clean"),
    "writer_and_donor_kv": ("obs_kv_writer", "clean"),
    "writer_and_first_block_kv": ("obs_kv_first6", "clean"),
    "writer_and_last_block_kv": ("obs_kv_last6", "clean"),
    "writer_with_clean_payloads": ("restore_payload", "clean"),
    "added_donor_kv_given_writer": ("obs_kv_writer", "writer"),
}


def load(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [(r["recipient"], r["donor"], r["condition"]) for r in records]
    assert len(set(keys)) == len(keys)
    return dict(zip(keys, records, strict=True))


def unpack(row, role):
    return np.asarray(row["heads"][role])


def summarize(out):
    settings = json.loads((out / "settings.json").read_text())
    pairs = [tuple(pair) for pair in settings["pairs"]]
    assert all(h not in settings["train"] for pair in pairs for h in pair)
    sites, paths = (load(out / f"{f}.jsonl") for f in ("sites", "paths"))
    assert sites.keys() == paths.keys()
    assert len(sites) == len(pairs) * 12
    order = list(map(tuple, next(iter(sites.values()))["metadata"]))
    assert len(order) == 12 * 28
    exact = np.asarray([paths[*p, "clean"]["donor_exact"] for p in pairs]) - np.asarray(
        [paths[*p, "clean"]["recipient_exact"] for p in pairs]
    )
    b0 = np.asarray([paths[*p, "clean"]["recipient_exact"][0] for p in pairs])
    patch_stats = []
    for i, p in enumerate(pairs):
        clean, patched, identity = (paths[*p, key] for key in ("clean", "writer", "identity"))
        assert all(
            clean[k] == identity[k]
            for k in ("native", "posterior", "writer_verify", "next_symbol", "candidate_mass")
        )
        assert np.allclose(
            unpack(sites[*p, "identity"], "verify")[0],
            unpack(sites[*p, "clean"], "verify")[0],
            atol=0,
            rtol=0,
        )
        patch_stats.append(
            float(fraction(np.array(patched["writer_verify"]) - clean["writer_verify"], exact[i, 0]))
        )

    beta = np.asarray([[paths[*p, "writer"]["beta"][str(l)] for l in range(12)] for p in pairs])
    gamma = np.asarray(
        [[paths[*p, "writer"]["gains"][f"{l}.{t}"][0] for l in range(12) for t in READERS] for p in pairs]
    )
    per_site = []
    for i, (layer, name) in enumerate(order):
        records = [sites[*p, "writer"] for p in pairs]
        readings = {}
        for role in ROLES:
            pred, clean = np.moveaxis(np.stack([unpack(r, role)[:, i] for r in records]), 1, 0)
            pr = fraction(pred - clean, exact[:, 0])
            readings[role] = dict(projection=pr.tolist(), clean_tv=tv(clean, b0).tolist())
        alignment = [r["native_direction"][i] for r in records]
        if name.endswith(".routed"):
            np.testing.assert_allclose(alignment, 1, atol=2e-6, rtol=0)
        per_site.append(dict(layer=layer + 7, name=name, alignment=alignment, **readings))

    by_condition = {}
    targets = EMISSION_CONTRAST * exact[:, 1:]
    clean_native = np.asarray([paths[*p, "clean"]["native"] for p in pairs])
    donor_native = np.asarray([paths[*p[::-1], "clean"]["native"] for p in pairs])
    clean_exact = np.asarray([paths[*p, "clean"]["recipient_exact"][1:] for p in pairs])
    natural_delta = donor_native - clean_native
    for name, (on, off) in COMPARISONS.items():
        later = {}
        for key in ("native", "posterior", "candidate_mass", "next_symbol"):
            later[key] = np.asarray([paths[*p, on][key] for p in pairs]) - np.asarray(
                [paths[*p, off][key] for p in pairs]
            )
        acts = {}
        for role in ROLES:
            diff = np.asarray(
                [unpack(sites[*p, on], role)[0] - unpack(sites[*p, off], role)[0] for p in pairs]
            )
            acts[role] = fraction(diff, exact[:, :1]).tolist()
        terms = {}
        for k in ("kept", "payload", "mixed"):
            terms[k] = [
                [
                    first[k] - second[k]
                    for first, second in zip(
                        sites[*p, on]["logodds_terms"], sites[*p, off]["logodds_terms"], strict=True
                    )
                ]
                if off != "clean"
                else [r[k] for r in sites[*p, on]["logodds_terms"]]
                for p in pairs
            ]
        np.testing.assert_allclose(
            np.asarray(terms["payload"]) + terms["kept"], terms["mixed"], atol=3e-4, rtol=3e-4
        )
        by_condition[name] = dict(
            native=fraction(later["native"], targets).tolist(),
            native_vs_whole_history=fraction(later["native"], natural_delta).tolist(),
            native_change=later["native"].tolist(),
            native_early=fraction(later["next_symbol"], EMISSION_CONTRAST * exact[:, 0]).tolist(),
            mass_change=later["candidate_mass"].tolist(),
            posterior=fraction(later["posterior"], exact[:, 1:]).tolist(),
            sites=acts,
            logodds=terms,
        )

    # The evaluation sites are defined by architecture, before comparing against forecast effects.
    witnesses = [(0, "v.routed"), (0, "v.input"), (0, "layer.write"), (5, "layer.write"), (11, "layer.write")]
    forecasts = {}
    effect = np.asarray(by_condition["writer"]["native_change"])
    for name in ("zero_change", "verified_writer", "exact_writer", *[f"{l + 7}.{s}" for l, s in witnesses]):
        cases = {}
        for role in ROLES:
            if name == "zero_change":
                pred = np.zeros_like(effect)
            elif name == "exact_writer":
                pred = targets
            elif name == "verified_writer":
                pred = EMISSION_CONTRAST * np.stack(
                    [
                        phi(paths[*p, "writer"]["writer_verify"]) - phi(paths[*p, "clean"]["writer_verify"])
                        for p in pairs
                    ]
                )
            else:
                layer, site = next((l, s) for l, s in witnesses if name == f"{l + 7}.{s}")
                i = order.index((layer, site))
                pred = EMISSION_CONTRAST * np.stack(
                    [
                        phi(patched) - phi(clean)
                        for p in pairs
                        for patched, clean in [unpack(sites[*p, "writer"], role)[:, i]]
                    ]
                )
            # Agreement is the sign of the observed change along the forecasted direction.
            dot = (pred * effect).sum(axis=-1)
            cases[role] = dict(error=tv(effect, pred).tolist(), positive_direction=(dot > 0).tolist())
        forecasts[name] = cases

    attention = {}
    for condition in (
        "clean",
        "writer",
        "obs_mask_clean",
        "obs_mask_writer",
        "other_mask_clean",
        "other_mask_writer",
    ):
        attention[condition] = [[paths[*p, condition]["attention"][str(l)] for l in range(12)] for p in pairs]
    assert np.asarray(attention["obs_mask_writer"])[..., 0].max() == 0
    assert np.asarray(attention["other_mask_writer"])[..., 1].max() == 0
    cache_control = {}
    cache_file = out / "cache_scope.jsonl"
    if cache_file.exists():
        cache_runs = [json.loads(line) for line in cache_file.read_text().splitlines()]
        indexed = {(r["recipient"], r["donor"], r["prefill_donor"], r["decode_donor"]): r for r in cache_runs}
        assert len(indexed) == len(cache_runs) == len(pairs) * 4
        original = np.asarray([indexed[*p, False, False]["native"] for p in pairs])
        for name, prefill, decode in (
            ("prefill_only", True, False),
            ("decode_only", False, True),
            ("both", True, True),
        ):
            replay = np.asarray([indexed[*p, prefill, decode]["native"] for p in pairs])
            difference = replay - original
            cache_control[name] = dict(
                change_vs_writer=fraction(difference, targets).tolist(),
                tv_vs_writer=tv(replay, original).tolist(),
                total_projection=fraction(replay - clean_native, targets).tolist(),
            )
    return dict(
        pairs=pairs,
        writer_fraction=patch_stats,
        beta=beta.tolist(),
        gamma=gamma.tolist(),
        per_site=per_site,
        pathways=by_condition,
        forecasts=forecasts,
        attention=attention,
        native_clean_error=tv(clean_native, 0.26 + EMISSION_CONTRAST * clean_exact).tolist(),
        whole_history_projection=fraction(natural_delta, targets).tolist(),
        cache_scope=cache_control,
    )


def figure(result, out):
    import matplotlib.pyplot as plt

    by_site = {(r["layer"], r["name"]): r for r in result["per_site"]}
    ls = range(7, 19)
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.8), layout="constrained")
    for ax, reader in zip(axs.flat, (*READERS, "writes", "native"), strict=True):
        ax.axhline(0, color="0.7", linewidth=0.8)
        if reader == "native":
            names = (
                "writer",
                "writer_with_observations_masked",
                "writer_with_context_masked",
                "writer_with_donor_kv",
                "donor_kv_only",
                "writer_and_donor_kv",
                "writer_with_clean_payloads",
            )
            native = [np.asarray(result["pathways"][k]["native"]) for k in names]
            ax.bar(np.arange(len(native)), [v.mean() for v in native], color="#397788")
            for j, v in enumerate(native):
                ax.scatter([j] * len(v), v.mean(axis=1), color="#1b313a", s=13, zorder=3)
            ax.set_xticks(
                range(len(names)),
                (
                    "Writer",
                    "Obs. mask",
                    "Ctx. mask",
                    "Writer | KV",
                    "KV only",
                    "Writer + KV",
                    "Clean payload",
                ),
                rotation=35,
                ha="right",
            )
            ax.set_title("Native next-symbol effect after a new observation")
            ax.set_ylabel("Projected native effect / exact contrast")
            continue
        if reader == "writes":
            names = dict(
                zip(
                    WRITES,
                    ("Attention output", "After convolution", "MoE write", "Layer output"),
                    strict=True,
                )
            )
        else:
            names = {
                f"{reader}.{s}": label
                for s, label in zip(
                    STAGES, ("Routed", "Gain × message", "Gated mix", "Sublayer input"), strict=True
                )
            }
        for key, label in names.items():
            verify = [np.mean(by_site[l, key]["verify"]["projection"]) for l in ls]
            design = [np.mean(by_site[l, key]["design"]["projection"]) for l in ls]
            (line,) = ax.plot(ls, verify, marker=".", label=label)
            ax.fill_between(ls, verify, design, color=line.get_color(), alpha=0.15)
        ax.axvline(12.5, color="0.7", linestyle=":", linewidth=1)
        ax.set_xticks(list(ls))
        ax.set_xlabel("Transformer layer (one-based)")
        ax.set_title(
            {
                "q": "Query reader",
                "k": "Key reader",
                "v": "Value reader",
                "mlp": "MoE reader",
                "writes": "Downstream writes",
            }[reader]
        )
        ax.set_ylabel("Decoded fraction of exact belief contrast")
        ax.legend(loc="best", fontsize=8)
    fig.savefig(out / "reader_trace.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    summary = summarize(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(summary, out)


if __name__ == "__main__":
    main()
