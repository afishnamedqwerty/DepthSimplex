"""Score writer state verification, Bayesian update fidelity, and reader restoration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from phase0.processes.mess3 import mess3_ops


def tv(p, q):
    return np.abs(np.asarray(p) - q).sum(axis=-1) / 2


def phi(p):
    v = np.einsum("i,aij->aj", np.asarray(p), mess3_ops(0.15, 0.6))
    return v / v.sum(axis=1, keepdims=True)


def fraction(effect, target):
    numerator = (effect * target).sum(axis=-1)
    denominator = (target**2).sum(axis=-1)
    return numerator / np.maximum(denominator, 1e-12)


def score(settings, rows):
    by_trial = defaultdict(dict)
    for r in rows:
        key = (r["depth"], r["recipient"], r["donor"])
        assert r["condition"] not in by_trial[key]
        by_trial[key][r["condition"]] = r
    records = []
    for (depth, a, b), runs in sorted(by_trial.items()):
        if "identity" not in runs:
            continue
        clean = runs["clean"]
        for k in ("design", "verify", "posterior", "native", "argmax", "candidate_mass"):
            assert runs["identity"][k] == clean[k]
        natural = runs["natural"]
        assert natural["source_verify"] == natural["verify"]
        exact_a = np.asarray(clean["exact_recipient"])
        exact_b = np.asarray(clean["exact_donor"])
        theo = exact_b - exact_a
        clean_verify = np.asarray(clean["verify"])
        for condition, r in runs.items():
            writer = np.asarray(r["verify"])
            design = np.asarray(r["design"])
            verify_delta = writer - clean_verify
            exact_progress = float(fraction(verify_delta, theo[0]))
            actual_target = float(tv(writer, exact_b[0]))
            gate = settings["verification_gate"]
            verified = actual_target <= gate["tv"] and exact_progress >= gate["minimum_direction"]
            # Independent writer measurement predicts the change each possible symbol should produce.
            implied = phi(writer) - phi(clean_verify)
            posterior = np.asarray(r["posterior"]) - clean["posterior"]
            native = np.asarray(r["native"]) - clean["native"]
            record = dict(
                depth=depth,
                recipient=a,
                donor=b,
                condition=condition,
                verified=verified,
                design_tv_to_target=float(tv(design, exact_b[0])),
                verify_tv_to_target=actual_target,
                writer_progress=exact_progress,
                writer_tv_from_clean=float(tv(writer, clean_verify)),
                pre_observation_exit_progress=float(fraction(posterior[0], theo[0])),
                pre_observation_native_progress=float(fraction(native[0], 0.22 * theo[0])),
                exact_update_progress=fraction(posterior[1:], theo[1:]).tolist(),
                native_update_progress=fraction(native[1:], 0.22 * theo[1:]).tolist(),
                update_error_vs_exact=tv(posterior[1:], theo[1:]).tolist(),
                update_error_vs_verified_writer=tv(posterior[1:], implied).tolist(),
                unchanged_error_vs_verified_writer=tv(np.zeros_like(implied), implied).tolist(),
                clean_posterior_tv=tv(clean["posterior"], exact_a).tolist(),
                clean_native_tv=tv(clean["native"], 0.26 + 0.22 * exact_a).tolist(),
                native_effect_tv=tv(native, 0).tolist(),
                oracle_effect_tv=tv(posterior, 0).tolist(),
                native_update_error_vs_verified_writer=tv(native[1:], 0.22 * implied).tolist(),
                unchanged_native_error_vs_verified_writer=tv(np.zeros_like(implied), 0.22 * implied).tolist(),
                native_argmax_changed=[x != y for x, y in zip(r["argmax"], clean["argmax"], strict=True)],
            )
            records.append(record)
    group = defaultdict(list)
    for r in records:
        group[r["depth"], r["condition"]].append(r)
    summaries = []
    for (depth, name), results in sorted(group.items()):
        keys = (
            "design_tv_to_target",
            "verify_tv_to_target",
            "writer_progress",
            "writer_tv_from_clean",
            "pre_observation_exit_progress",
            "pre_observation_native_progress",
            "exact_update_progress",
            "native_update_progress",
            "update_error_vs_exact",
            "update_error_vs_verified_writer",
            "unchanged_error_vs_verified_writer",
            "clean_posterior_tv",
            "clean_native_tv",
            "native_effect_tv",
            "oracle_effect_tv",
            "native_update_error_vs_verified_writer",
            "unchanged_native_error_vs_verified_writer",
        )
        summary = {k: np.mean([r[k] for r in results], axis=0).tolist() for k in keys}
        summaries.append(
            dict(
                depth=depth,
                condition=name,
                pairs=len(results),
                verified=sum(r["verified"] for r in results),
                update_better_than_unchanged=sum(
                    e < z
                    for r in results
                    for e, z in zip(
                        r["update_error_vs_verified_writer"],
                        r["unchanged_error_vs_verified_writer"],
                        strict=True,
                    )
                ),
                argmax_changes=np.sum([r["native_argmax_changed"] for r in results], axis=0).tolist(),
                **summary,
            )
        )
    return dict(settings=settings, cases=records, summary=summaries)


def figure(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["cases"]
    values = [r for r in rows if r["condition"] in ("natural", "designed")]
    fig, axis = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for kind, color, label in [
        ("natural", "#1e6391", "Natural donor writes"),
        ("designed", "#a64b2a", "Designed log-odds edit"),
    ]:
        selected = [r for r in values if r["condition"] == kind]
        axis[0].scatter(
            [r["design_tv_to_target"] for r in selected],
            [r["verify_tv_to_target"] for r in selected],
            s=35,
            alpha=0.65,
            color=color,
            label=label,
        )
        for j, sym in enumerate("ABC"):
            axis[1].scatter(
                [r["writer_progress"] for r in selected],
                [r["exact_update_progress"][j] for r in selected],
                s=28,
                marker=("o", "s", "^")[j],
                color=color,
                alpha=0.68,
                label=sym if kind == "natural" else None,
            )
    axis[0].axhline(0.10, color=".5", ls="--", lw=1)
    axis[0].set(
        xlabel="Design decoder error to donor (TV)",
        ylabel="Independent decoder error to donor (TV)",
        title="Was the belief actually set?",
    )
    axis[1].axvline(0.80, color=".5", ls="--", lw=1)
    axis[1].axhline(1, color=".5", ls="--", lw=1)
    axis[1].axhline(0, color=".7", lw=0.8)
    axis[1].set(
        xlabel="Writer fraction of predicted belief change",
        ylabel="Post-observation fraction of predicted change",
        title="Did it survive the next observation?",
    )
    axis[0].legend(frameon=False, fontsize=8)
    axis[1].legend(frameon=False, fontsize=8, title="New symbol", title_fontsize=8)
    for ax in axis:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    settings, *rows = [json.loads(s) for s in (a.out / "transport.jsonl").read_text().splitlines()]
    deliverable = score(settings, rows)
    (a.out / "summary.json").write_text(json.dumps(deliverable, indent=2, allow_nan=False) + "\n")
    figure(deliverable, a.out / "verified_transport.png")


if __name__ == "__main__":
    main()
