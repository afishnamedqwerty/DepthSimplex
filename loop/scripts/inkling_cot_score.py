"""Align independently read-off traversal events with the pre-emission states of a three-pass rollout."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

LETTERS = "ABCDEFGHIJKLMNOP"
# Delimit the first stated traversal after the model has finished transcribing the graph.
# These anchors were chosen by reading only the four generated texts.
TRAVERSAL_START = {
    "0_base": "Start at J, apply 4 times:",
    "0_same": "Start at J. Follow 4 links:",
    "4_base": "Need start at M and follow 4 links:",
    "4_same": "We need start at M and follow 4 links:",
}


def annotate(run, out):
    m = json.loads((run / "settings.json").read_text())
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    events = {}
    for line in (run / "outputs.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["key"]
        raw = row["raw"]
        emitted = torch.load(run / f"{key}_rollout.pt")["emitted"]
        pieces = [tok.decode([t]) for t in emitted]
        if "".join(pieces) != raw:
            raise ValueError("Cannot map decoded characters to emitted tokens one-to-one")
        start = raw.index(TRAVERSAL_START[key]) + len(TRAVERSAL_START[key])
        end = raw.index("<|end_message|>", start)
        offset_to_token = [i for i, p in enumerate(pieces) for c in p]
        # Follow the verbalized assertions irrespective of whether the graph agrees.
        current = row["route"][0]
        predicted = []
        positions = []
        for match in re.finditer(r"\b([A-P])\s*->\s*([A-P])\b", raw[start:end]):
            source, dest = match.groups()
            if source != current:
                continue
            idx = offset_to_token[start + match.start(2)]
            assert pieces[idx].strip() == dest
            current = dest
            positions.append(idx)
            predicted.append(dest)
            if len(predicted) == 4:
                break
        if len(predicted) != 4:
            raise ValueError(f"Unresolved explicit traversal for {key}: {predicted}")
        events[key] = dict(
            positions=positions,
            said="".join(predicted),
            truth="".join(row["route"][1:]),
            final=row["answer"].strip(),
            anchor=TRAVERSAL_START[key],
        )
    (out / "events.json").write_text(json.dumps(events, indent=2) + "\n")


def score(run, out):
    events = json.loads((out / "events.json").read_text())
    predictions = []
    for key, ev in events.items():
        run_states = torch.load(run / f"{key}_rollout.pt")
        lens = torch.load(out / f"{key}_probe.pt")
        rows = [json.loads(l) for l in (out / f"{key}_oracle.jsonl").read_text().splitlines()]
        lookup = {(r["condition"], r["t"]): r for r in rows}
        for cond in ("true", "paired_swap", "question_only", "graph_as_text", "native_qwen"):
            r = lookup[cond, 0]
            predictions.append(
                dict(
                    key=key,
                    method="AO_" + cond,
                    when="before_text",
                    route=r["predictions"],
                    account=r["narrative"],
                )
            )
        letters = []
        for hop, t in enumerate(ev["positions"]):
            letters.append(lookup["true", t]["predictions"][hop])
        predictions.append(dict(key=key, method="AO_true", when="before_each_letter", route="".join(letters)))
        for site in run_states["core_exit_offsets"] + [lens.shape[1] - 1]:
            for label, ts in [("before_text", [0] * 4), ("before_each_letter", ev["positions"])]:
                path = "".join(LETTERS[int(lens[t, site, h].argmax())] for h, t in enumerate(ts))
                predictions.append(dict(key=key, method="probe_site_" + str(site), when=label, route=path))
    for r in predictions:
        ev = events[r["key"]]
        r["matches_text"] = sum(a == b for a, b in zip(r["route"], ev["said"], strict=True))
        r["matches_graph"] = sum(a == b for a, b in zip(r["route"], ev["truth"], strict=True))
    (out / "reconstructions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in predictions))


def filter_trajectory(run, out):
    """Attempt to recover all four Bayesian updates from the one pre-CoT state."""
    from inkling_cot_belief import data
    from inkling_cot_readout import dual_fit
    from phase0.processes.mess3 import Process, load_process
    from phase0.processes.filter import run_filter
    import numpy as np

    names, _, _, training = data()
    sequences = np.array([["ABC".index(c) for c in h] for h in names])
    truth = run_filter(Process("single", [load_process("p2").components[0]], [1], 5), sequences)["b"]
    # The project filter includes the prior at index zero.
    assert truth.shape == (len(names), 5, 3)
    truth = torch.from_numpy(truth[:, 1:]).float()
    states = torch.load(run / "belief_features.pt")["states"]
    y = truth.log()
    y -= y.mean(-1, keepdim=True)
    with (out / "belief_trajectory.jsonl").open("w") as f:
        for label, x in [("pass3_b3", states[:, -1]), ("pass3_both", states[:, -2:].flatten(1))]:
            fit = dual_fit(x[training], y[training].flatten(1))
            items = [(names[j], "batched", x[j]) for j in torch.where(~training)[0].tolist()]
            live = torch.load(run / "belief_masked_states.pt")
            for (h, k), v in live.items():
                if k == 48:
                    items.append((h, "singleton", v.reshape(2, -1)[1] if label == "pass3_b3" else v))
            for history, execution, value in items:
                estimate = fit(value).reshape(4, 3).softmax(-1)
                expected = truth[names.index(history)]
                f.write(
                    json.dumps(
                        dict(
                            history=history,
                            execution=execution,
                            decoder=label,
                            truth=expected.tolist(),
                            estimate=estimate.tolist(),
                            tv=((expected - estimate).abs().sum(-1) / 2).tolist(),
                        )
                    )
                    + "\n"
                )


def belief_figure(run, out):
    """Compare the pre-CoT decoded belief with the exact filter under donor-reader interventions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from inkling_cot_belief import data
    from inkling_cot_readout import dual_fit

    names, _, y, train = data()
    xs = torch.load(run / "belief_features.pt")["states"]
    changed = torch.load(run / "belief_masked_states.pt")
    log_target = y.log()
    log_target -= log_target.mean(1, keepdim=True)
    fit_block = dual_fit(xs[train, -1], log_target[train])
    fit_both = dual_fit(xs[train, -2:].flatten(1), log_target[train])
    with (out / "belief_crosscheck.jsonl").open("w") as f:
        for (history, k), state in changed.items():
            truth = y[names.index(history)]
            for name, pred in [
                ("b3", fit_block(state.reshape(2, -1)[1]).softmax(0)),
                ("both", fit_both(state).softmax(0)),
            ]:
                f.write(
                    json.dumps(
                        dict(
                            history=history,
                            k=k,
                            decoder=name,
                            p=pred.tolist(),
                            tv_truth=float((pred - truth).abs().sum() / 2),
                        )
                    )
                    + "\n"
                )
    masks = [json.loads(l) for l in (out / "belief_masks.jsonl").read_text().splitlines()]
    truths = {
        r["history"]: r["truth"]
        for r in map(json.loads, (out / "belief_estimates.jsonl").read_text().splitlines())
    }
    corners = np.array([[0.5, np.sqrt(3) / 2], [0.0, 0.0], [1.0, 0.0]])
    fig, axs = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, history, donor in zip(axs, ["BBBA", "CCCA"], ["CCCA", "BBBA"], strict=True):
        ax.plot(*corners[[0, 1, 2, 0]].T, color=".65", lw=0.8)
        for (x, y), name in zip(corners, "ABC", strict=True):
            ax.text(x, y + 0.027, name, ha="center", fontsize=10)
        for h, mark, label, col in [
            (history, "o", "Exact recipient", "#212121"),
            (donor, "o", "Exact donor", "#aaa"),
        ]:
            ax.scatter(*(truths[h] @ corners), s=50, marker=mark, facecolor=col, label=label, zorder=3)
        selected = {r["k"]: r for r in masks if r["base"] == history and r["condition"] == "selected"}
        for k, mark, label, col in [
            (48, "x", "Decoded clean", "#007f83"),
            (0, "+", "All donor readers", "#b74718"),
            (1, "s", "One clean reader", "#915bab"),
        ]:
            ax.scatter(
                *(selected[k]["decoded"] @ corners),
                s=90,
                marker=mark,
                color=col,
                label=label,
                lw=1.6,
                alpha=0.85,
            )
        ax.set_title(f"{history} recipient, {donor} donor", fontsize=11)
        ax.set(aspect="equal", ylim=(-0.06, 1.0), xlim=(-0.05, 1.05))
        ax.axis("off")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=3, fontsize=8)
    fig.savefig(out / "belief_edits.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("events", "score", "figure", "trajectory"))
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"events": annotate, "score": score, "figure": belief_figure, "trajectory": filter_trajectory}[
        args.stage
    ](args.run, args.out)


if __name__ == "__main__":
    main()
