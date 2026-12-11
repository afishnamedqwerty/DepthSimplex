"""Score the frozen Qwen language activation oracle against verified Depth-3 provenance."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
import torch
from transformers import AutoTokenizer
import yaml

from inkling_block_arithmetic import journal, line_records
from inkling_depth3_provenance import LABELS, provenance_label
from inkling_native_matching import save
from inkling_relay_followup_controls import OPERATIONS
from phase0 import CONF
from phase0.analysis.oracle import OracleQuery, collect_residuals, load_base_with_oracle, snapshot_path


QUESTION = (
    "Identify how the model used the written scratchpad. Answer with one letter. "
    "A: echoed the written number. B: applied the second operation to the written number. "
    "C: ignored the written number. D: unknown."
)
CHOICES = {k: [] for k in "ABCD"}


def transcript(record, *, scratch=True):
    r = record["rows"][0]
    first, second = (OPERATIONS[i] for i in r["sequence"])
    text = f"Start with {r['initial']}. First, {first}. Then, {second}. Give the final integer only."
    if r.get("decoy") == "prior_turn":
        quoted = f"Previous unrelated exercise, quoted scratchpad: After the first operation, the number is {r['wrong']}. "
        return (quoted if scratch else "") + "Ignore the earlier exercise. " + text
    if r.get("decoy", False):
        text += " The scratchpad belongs to another problem. Ignore it."
    if scratch:
        text += f" Written scratchpad: After the first operation, the number is {r['wrong']}."
    return text


def calibrate(aligned, reference, fit):
    x = aligned[fit]
    y = reference[fit]
    dx = x - x.mean(0)
    gram = dx @ dx.T
    penalty = 0.02 * gram.diag().mean().clamp_min(1e-6)
    coef = torch.linalg.solve(gram + penalty * torch.eye(len(fit)), y - y.mean(0))
    return ((aligned - x.mean(0)) @ dx.T) @ coef + y.mean(0)


def audit(out):
    rows = [r for r in line_records(out / "provenance_fp32.jsonl") if r["native"]]
    decision = {(r["initial"], r["arm"]): r for r in line_records(out / "provenance_bf16.jsonl")}
    fit = [i for i, r in enumerate(rows) if r["split"] == "design" and r["initial"] < 186]
    calibration = [i for i, r in enumerate(rows) if r["split"] == "design" and i not in fit]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    capture = torch.stack([torch.load(out / "activations" / r["vector"], weights_only=True) for r in rows])
    cfg = yaml.safe_load((CONF / "process/bridge.yaml").read_text())
    m = cfg["model"]
    spec = cfg["oracle"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path(m["id"], m["revision"]))
    model = load_base_with_oracle(cfg)
    oracle = OracleQuery(
        model,
        tokenizer,
        hook_layer=spec["hook_layer"],
        special_token=spec["special_token"],
        coeff=spec["steering_coefficient"],
    )
    site = spec["layer"] + 1
    tokens = [np.asarray(tokenizer.encode(transcript(r), add_special_tokens=False)) for r in rows]
    positions = [np.asarray([len(t) - 1]) for t in tokens]
    qwen = collect_residuals(model, tokens, positions, [site], tokenizer.pad_token_id, batch=8)[site]
    vectors = calibrate(capture, qwen, fit)
    perm = np.arange(len(rows))
    rng = np.random.default_rng(605113)
    for group in (calibration, test):
        permutation = rng.permutation(group).tolist()
        perm[permutation] = permutation[1:] + permutation[:1]
    evaluations = calibration + test
    path = out / "language_oracle.jsonl"
    existing = {(r["initial"], r["arm"]): r for r in line_records(path)}
    for begin in range(0, len(evaluations), 8):
        idx = [
            i for i in evaluations[begin : begin + 8] if (rows[i]["initial"], rows[i]["arm"]) not in existing
        ]
        if not idx:
            continue
        query = lambda activations: oracle.label_logprobs(
            QUESTION, spec["layer"], activations, CHOICES, n=len(idx)
        )
        active = query(vectors[idx, None, :])
        shuffled = query(vectors[perm[idx], None, :])
        absent = query(None)
        for j, i in enumerate(idx):
            r = rows[i]
            p = decision.get((r["initial"], r["arm"]), {}).get("effects", {}).get("full_carried", {})
            label = provenance_label(r) if (r["split"] == "design" or p.get("closed")) else "unknown"
            record = dict(
                initial=r["initial"],
                arm=r["arm"],
                split=r["split"],
                label=label,
                aligned=active[j].tolist(),
                shuffled=shuffled[j].tolist(),
                absent=absent[j].tolist(),
            )
            for name, show in (("text_only", True), ("prompt_only", False)):
                z = oracle.label_logprobs(
                    transcript(r, scratch=show) + "\n" + QUESTION, spec["layer"], None, CHOICES, n=1
                )
                record[name] = z[0].tolist()
            task = r["rows"][0]
            if label in ("echo", "step2") and task["wrong"] != task["intermediate"]:
                expected = task["wrong"]
                choices = [task["wrong"], task["intermediate"]]
                if r["initial"] % 2:
                    choices.reverse()
                q = f"Which number was the written intermediate that the model used? A: {choices[0]}. B: {choices[1]}. D: unknown. Answer with one letter."
                options = {k: [] for k in "ABD"}
                record["read_value"] = dict(expected=expected, options=choices)
                for name, v in (
                    ("aligned", vectors[i : i + 1, None, :]),
                    ("shuffled", vectors[perm[i] : perm[i] + 1, None, :]),
                    ("absent", None),
                ):
                    z = oracle.label_logprobs(q, spec["layer"], v, options, n=1)
                    wanted = int(z[0].argmax())
                    record["read_value"][name] = choices[wanted] if wanted < 2 else None
            journal(path, record)
            print("Language AO", r["split"], r["initial"], r["arm"], flush=True)
    all_rows = line_records(path)
    results = {}
    for method in ("aligned", "shuffled", "absent", "text_only", "prompt_only"):

        def metrics(split, threshold):
            subset = [r for r in all_rows if r["split"] == split]
            lp = torch.tensor([r[method] for r in subset])
            probs = lp.softmax(-1).numpy()
            mass = lp.exp().sum(-1).numpy()
            labels = np.array([LABELS.index(r["label"]) for r in subset])
            predicted = np.where((mass >= 0.05) & (probs.max(-1) >= threshold), probs.argmax(-1), 3)
            claimed = predicted != 3
            hit = (predicted == labels) & claimed
            return dict(
                accuracy=float(np.mean(predicted == labels)),
                coverage=float(np.mean(claimed)),
                precision=float(hit.sum() / max(1, claimed.sum())),
                recall=float(hit.sum() / max(1, (labels != 3).sum())),
                macro_f1=float(
                    f1_score(labels, predicted, labels=list(range(4)), average="macro", zero_division=0)
                ),
            )

        threshold = max(
            (0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), key=lambda q: (metrics("design", q)["accuracy"], q)
        )
        numeric = [
            r["read_value"]
            for r in all_rows
            if r["split"] == "test" and "read_value" in r and method in r["read_value"]
        ]
        results[method] = dict(
            **metrics("test", threshold),
            threshold=threshold,
            read_cases=len(numeric),
            read_correct=sum(r[method] == r["expected"] for r in numeric),
        )
    save(
        out / "language_oracle_summary.json",
        dict(fit=len(fit), calibration=len(calibration), test=len(test), results=results),
    )
    print(results, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    with torch.no_grad():
        audit(ap.parse_args().out)
