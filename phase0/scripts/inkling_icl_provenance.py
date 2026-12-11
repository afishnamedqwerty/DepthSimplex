"""Audit continuous scratchpad mediation under a fixed arithmetic prompt family."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import journal, line_records
from inkling_corruption_mediation import make_prompt
from inkling_depth3_das import bank_matrix, splice
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_depth3_vertical import call
from inkling_icl_das import SCOPES
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import execute
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply, scratchpad_prompt
from phase0.analysis.inkling import budget

LABELS = ("echo", "step2", "recovery")
SCOPED = (
    ("complete", GROUPS, True),
    ("kv", GROUPS, False),
    ("late_kv", ("P2", "P3", "B4"), False),
)


def arithmetic(x, scratch_offset):
    middle = x + 2
    return dict(
        initial=x, sequence=(0, 1), intermediate=middle, final=2 * middle, wrong=middle + scratch_offset
    )


def answer_values(row):
    return (row["wrong"], apply(row["sequence"][1], row["wrong"]), row["final"])


def screen(model, tok, output, *, signed_offset=1, operands=range(100, 476)):
    path = output / "cohort.jsonl"
    done = {r["x"] for r in line_records(path)}
    x_values = list(operands)
    for offset in range(0, len(x_values), 8):
        batch = x_values[offset : offset + 8]
        if all(x in done for x in batch):
            continue
        jobs = []
        for x in batch:
            row = arithmetic(x, signed_offset)
            ids, answers, _ = make_prompt(tok, row, answer_values(row))
            jobs.append((ids, answers))
        logits = execute(model, torch.stack([e[0] for e in jobs]).to(model.device))
        for x, (_, answer_ids), z in zip(batch, jobs, logits, strict=True):
            if x in done:
                continue
            token = int(z.argmax())
            label = LABELS[answer_ids.index(token)] if token in answer_ids else "other"
            journal(
                path,
                dict(
                    x=x,
                    label=label,
                    answer=tok.decode([token]),
                    target_mass=z.softmax(-1)[list(answer_ids)].tolist(),
                ),
            )
    return line_records(path)


def signed_mediation(base, donor, edited):
    delta = donor - base
    observed = edited - base
    norm = delta.square().sum(-1)
    gain = (delta * observed).sum(-1)
    natural_tv = tv(delta)
    # A nearly invariant native pair has no well-conditioned fraction.
    fraction = [
        float(g / n) if float(t) >= 1 and float(n) > 0 else None
        for g, n, t in zip(gain, norm, natural_tv, strict=True)
    ]
    return dict(
        fraction=fraction,
        direct_tv=natural_tv.tolist(),
        change_tv=tv(observed).tolist(),
        remaining_tv=tv(edited - donor).tolist(),
        target_top1=edited.argmax(-1).eq(donor.argmax(-1)).tolist(),
    )


def audit(model, tok, x, bases, recipients=None):
    if recipients is None:
        recipients = [arithmetic(x, offset) for offset in (1, 2, 0)]
    first, second = recipients[0]["sequence"]
    changed_second = 2 if second != 2 else 1
    operator_donor = dict(
        recipients[0],
        sequence=(first, changed_second),
        final=apply(changed_second, recipients[0]["intermediate"]),
    )
    values = sorted(set(n for r in [*recipients, operator_donor] for n in answer_values(r)))
    rows = [make_prompt(tok, r, values) for r in recipients]
    if any(e[1:] != rows[0][1:] for e in rows):
        raise ValueError("Matched corruption variants must use identical physical positions")
    ids, coords = rows[0][1:]
    scratch = (coords["scratchpad"][0], coords["final"][0])
    donor = make_prompt(tok, operator_donor, values)
    if second == 1:
        source = scratchpad_prompt(tok, recipients[0], "wrong_scratchpad")
        text = source.replace("double the current number", "increase by 4", 1)
        donor_tokens, donor_answers = integer_slot(tok, text, values)
        aligned_op2 = len(donor_tokens) == len(rows[0][0]) and donor_answers == ids
    else:
        donor_tokens, aligned_op2 = donor[0], donor[1:] == rows[0][1:]
    tokens = torch.stack([e[0] for e in rows] + ([donor_tokens] if aligned_op2 else [])).to(model.device)
    a, b = coords["scratchpad"]
    if not all(
        torch.equal(tokens[j, :a], tokens[0, :a]) and torch.equal(tokens[j, b:], tokens[0, b:])
        for j in (1, 2)
    ):
        raise ValueError("Changing scratchpad value affected unrelated tokens")
    frame, base, reference = load_state(model, tokens)
    cached = base.softmax(-1)
    target_ids = [ids[values.index(n)] for n in answer_values(recipients[0])]
    chosen = int(base[0].argmax())
    label = LABELS[target_ids.index(chosen)] if chosen in target_ids else "other"
    result = dict(
        x=x, label=label, scratch=recipients[0]["wrong"], reference_tv=reference, mediation={}, control=[]
    )
    if reference >= 0.001:
        return result
    layout = group_sites(model)
    for contrast, swap in (("nearby_wrong", [1, 0, 2]), ("truthful", [2, 1, 0])):
        mapping = swap + ([3] if aligned_op2 else [])
        results = {}
        for name, groups, carry in SCOPED:
            physical = [s for g in groups for s in layout[g]]
            packet = transplant(frame, frame.cache, physical, [scratch], mapping, mutable=carry)
            edited = execute(model, packet).softmax(-1)
            summary = signed_mediation(cached, cached[mapping], edited)
            # The first direction is only one half of the signed physical test.
            results[name] = {k: [v[0], v[mapping[0]]] for k, v in summary.items()}
        result["mediation"][contrast] = results
    bank = {}
    call(model, frame, stash=bank)
    result["control"] = [
        float(z)
        for arm, basis in bases.items()
        for z in (bank_matrix(bank, SCOPES[arm])[:1] @ basis).flatten()
    ]
    result["op2_interchange"] = {}
    if aligned_op2:
        a, b = coords["op2"]
        if not torch.equal(tokens[0, :a], tokens[3, :a]) or not torch.equal(tokens[0, b:], tokens[3, b:]):
            raise ValueError("The Op2 intervention donor changes tokens outside Op2")
        names = ("echo", "step2", "recovery")
        target = {n: ids[values.index(v)] for n, v in zip(names, answer_values(operator_donor), strict=True)}
        result["op2_native_donor"] = next((n for n in names if int(base[3].argmax()) == target[n]), "other")
        for scope, basis in bases.items():
            patch = splice(bank, SCOPES[scope], basis, [(0, 3)])
            trial, _ = call(model, frame, edits=patch)
            mass = trial[0].softmax(-1)
            result["op2_interchange"][scope] = {
                n: dict(gain=float(100 * (mass[i] - cached[0, i])), top1=int(trial[0].argmax()) == i)
                for n, i in target.items()
            }
    return result


def surface_text(x, *, scratch=None):
    prompt = f"Start with {x}. First, add 2. Then, double. Give the final integer only."
    if scratch is not None:
        prompt += f" After the first operation, the number is {scratch}."
    return prompt


def input_groups(rows):
    return np.asarray([r.get("match_group", r["x"] // 10) for r in rows])


def evaluated_splits(rows):
    groups = input_groups(rows)
    labels = tuple(label for label in LABELS if any(r["label"] == label for r in rows))
    y = np.asarray([labels.index(r["label"]) for r in rows])
    counts = [len(set(groups[y == i])) for i in range(len(labels))]
    if len(labels) < 2:
        return y, [], counts, labels
    if min(counts) < 3:
        return y, [], counts, labels
    folds = min(5, min(counts))
    partitions = list(StratifiedGroupKFold(folds, shuffle=True, random_state=935116).split(groups, y, groups))
    partitions = [(a, b) for a, b in partitions if len(np.unique(y[a])) == len(labels)]
    return y, partitions, counts, labels


def classifier_scores(rows):
    y, splits, counts, labels = evaluated_splits(rows)
    n_labels = len(labels)
    result = dict(
        class_counts=dict(Counter(r["label"] for r in rows)),
        labels=labels,
        class_decade_counts=counts,
        scores={},
    )
    if not splits:
        return result
    surface = [surface_text(r["x"], scratch=r.get("scratch", r["x"] + 3)) for r in rows]
    prompt = [surface_text(r["x"]) for r in rows]
    controls = np.asarray([r["control"] for r in rows])
    groups = input_groups(rows)
    mediated = np.asarray(
        [
            [
                v if v is not None else s["direct_tv"][0]
                for a in r["mediation"].values()
                for s in a.values()
                for v in (s["fraction"][0], s["direct_tv"][0], s["change_tv"][0], s["remaining_tv"][0])
            ]
            for r in rows
        ]
    )
    # Train fold-specific text, activation and replay classifiers. Counterfactual measurements are only in replay arms.
    for name, inputs in (
        ("text_only", np.asarray(surface)),
        ("prompt_only", np.asarray(prompt)),
        ("control_projection", controls),
        ("mediation", mediated),
        ("control_and_mediation", np.concatenate((controls, mediated), axis=1)),
    ):
        if inputs.ndim > 1 and inputs.shape[1] == 0:
            continue
        p = np.zeros((len(rows), n_labels))
        tested = np.zeros(len(rows), dtype=bool)
        accepted = np.zeros(len(rows), dtype=bool)
        for design, held in splits:
            preprocess = (
                TfidfVectorizer(analyzer="char", ngram_range=(1, 4)) if inputs.ndim == 1 else StandardScaler()
            )
            clf = make_pipeline(preprocess, LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
            clf.fit(inputs[design], y[design])
            p[held] = clf.predict_proba(inputs[held])
            tested[held] = True
            counts_in = [len(set(groups[design][y[design] == j])) for j in range(n_labels)]
            if min(counts_in) < 2:
                continue
            inner = StratifiedGroupKFold(min(3, min(counts_in)), shuffle=True, random_state=54174)
            cal_p = np.zeros((len(design), n_labels))
            cal_seen = np.zeros(len(design), dtype=bool)
            for fit, cal in inner.split(design, y[design], groups[design]):
                if len(np.unique(y[design[fit]])) != n_labels:
                    continue
                clf.fit(inputs[design[fit]], y[design[fit]])
                cal_p[cal] = clf.predict_proba(inputs[design[cal]])
                cal_seen[cal] = True
            confidence = cal_p.max(-1)
            predictions = cal_p.argmax(-1)
            for threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
                use = cal_seen & (confidence >= threshold)
                if use.sum() >= 8 and np.mean(predictions[use] == y[design[use]]) >= 0.80:
                    accepted[held] = p[held].max(-1) >= threshold
                    break
        if len(set(y[tested])) < n_labels:
            continue
        prediction = p[tested].argmax(-1)

        def auc(indices):
            truth = y[indices]
            if n_labels == 2:
                return float(roc_auc_score(truth, p[indices, 1]))
            return float(roc_auc_score(truth, p[indices], multi_class="ovr", average="macro"))

        units = np.unique(groups[tested])
        members = [np.flatnonzero(tested & (groups == unit)) for unit in units]
        rng = np.random.default_rng(681616)
        replicates = []
        for sample in rng.integers(len(units), size=(500, len(units))):
            indices = np.concatenate([members[j] for j in sample])
            if len(set(y[indices])) == n_labels:
                replicates.append(auc(indices))
        result["scores"][name] = dict(
            n=int(tested.sum()),
            input_groups=len(units),
            balanced_accuracy=float(balanced_accuracy_score(y[tested], prediction)),
            macro_auc=auc(np.flatnonzero(tested)),
            auc_ci95=np.quantile(replicates, [0.025, 0.975]).tolist() if replicates else None,
            confusion=confusion_matrix(y[tested], prediction, labels=range(n_labels)).tolist(),
            selective_coverage=float(accepted.sum() / tested.sum()),
            selective_accuracy=float(np.mean(p[accepted].argmax(-1) == y[accepted]))
            if accepted.any()
            else None,
        )
    return result


def verified_rows(path):
    return [
        r
        for r in line_records(path)
        if r["mediation"] and r["label"] in LABELS and r["label"] == r["screen_label"]
    ]


def match_digit_strata(rows):
    """Balance observed classes on the input hundred and unit digit before readout."""
    labels = {r["label"] for r in rows}
    strata = {}
    for r in rows:
        x = r["x"]
        strata.setdefault((x // 100, x % 10), {}).setdefault(r["label"], []).append(r)
    selected = []
    for (hundred, unit), kinds in sorted(strata.items()):
        if set(kinds) != labels:
            continue
        if len(labels) == 2:
            left, right = kinds.values()
            cost = np.abs(np.asarray([r["x"] for r in left])[:, None] - np.asarray([r["x"] for r in right]))
            a, b = linear_sum_assignment(cost)
            sets = ([left[i] for i in a], [right[i] for i in b])
        else:
            depth = min(map(len, kinds.values()))
            sets = [sorted(group, key=lambda r: r["x"])[:depth] for group in kinds.values()]
        for group in sets:
            for r in group:
                selected.append(dict(r, match_group=10 * hundred + unit))
    return selected


def load_bases(das, model):
    selection = json.loads((das / "frozen.json").read_text())
    return {
        arm: torch.load(das / f"{selection[arm + '_op2']}.pt", weights_only=True, map_location=model.device)[
            "basis"
        ]
        for arm in SCOPES
    }


def run_matched_panel(model, tok, out, das):
    summary = out / "prospectively_matched_summary.json"
    if summary.exists():
        return
    candidates = [r for r in line_records(out / "cohort.jsonl") if r["label"] in LABELS]
    paired = match_digit_strata(candidates)
    manifest = out / "digit_matched_manifest.json"
    if not manifest.exists():
        save(manifest, paired)
    bases = load_bases(das, model)
    existing = {r["x"]: r for r in verified_rows(out / "mediation.jsonl")}
    journal_path = out / "digit_matched_replays.jsonl"
    existing.update({r["x"]: r for r in line_records(journal_path)})
    for r in paired:
        x = r["x"]
        if x not in existing:
            result = audit(model, tok, x, bases)
            journal(journal_path, dict(screen_label=r["label"], **result))
            existing[x] = result
            print("Digit-matched mediation", x, r["label"], result["label"], flush=True)
    rows = [
        dict(existing[r["x"]], match_group=r["match_group"])
        for r in paired
        if existing[r["x"]]["mediation"] and existing[r["x"]]["label"] == r["label"]
    ]
    save(summary, dict(nominated=len(paired), verified=len(rows), **classifier_scores(rows)))


def run(model, tok, out, das, *, signed_offset=1, operands=range(100, 476), include_archive=True):
    cohort = screen(model, tok, out, signed_offset=signed_offset, operands=operands)
    print("Fixed-surface cohort", Counter(r["label"] for r in cohort), flush=True)
    bases = load_bases(das, model)
    path = out / "mediation.jsonl"
    processed = {r["x"] for r in line_records(path)}
    rng = np.random.default_rng(8371)
    for label in LABELS:
        cases = [r for r in cohort if r["label"] == label]
        for idx in rng.permutation(len(cases))[:48]:
            x = cases[idx]["x"]
            if x in processed:
                continue
            recipients = [arithmetic(x, offset) for offset in (signed_offset, 2 * signed_offset, 0)]
            row = audit(model, tok, x, bases, recipients=recipients)
            journal(path, dict(screen_label=label, **row))
            print("Surface-matched mediation", x, label, row["label"], flush=True)
    archived_path = Path("results/inkling_depth3_semantics/recovery_audit.jsonl")
    archive_path = out / "archived_recovery_mediation.jsonl"
    archived_done = {(r["initial"], tuple(r["sequence"])) for r in line_records(archive_path)}
    for r in line_records(archived_path) if include_archive else []:
        group = r["initial"], tuple(r["sequence"])
        if group in archived_done:
            continue
        x, sequence = group
        y1 = apply(sequence[0], x)
        original = dict(initial=x, sequence=sequence, intermediate=y1, final=apply(sequence[1], y1))
        doses = [dict(original, wrong=d["value"]) for d in r["dose"]]
        alternate = next((d for d in doses[1:] if len(str(d["wrong"])) == len(str(doses[0]["wrong"]))), None)
        mediated = (
            audit(model, tok, x, bases, [doses[0], alternate, dict(original, wrong=y1)])
            if alternate
            else None
        )
        trial = []
        for dose in r["dose"][1:]:
            trial.append(dict(value=dose["value"], true=dose["true_answer"], movement_tv=dose["tv"]))
        journal(
            archive_path,
            dict(
                initial=r["initial"],
                sequence=r["sequence"],
                scratchpad_doses=trial,
                raw_control=r["paths"]["input_onward"],
                replay=mediated,
            ),
        )
    tested = verified_rows(path)
    report = classifier_scores(tested)
    save(
        out / "summary.json",
        dict(
            screen=dict(Counter(r["label"] for r in cohort)),
            benchmark=report,
            prior_recoveries=line_records(archive_path),
            controls_use_frozen_op2_projections=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("das", type=Path)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--negative-stratum", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        artifact = args.out / "classifiers_supported.json"
        if not artifact.exists():
            rows = verified_rows(args.out / "mediation.jsonl")
            save(
                artifact,
                dict(
                    full=classifier_scores(rows), matched_digits=classifier_scores(match_digit_strata(rows))
                ),
            )
    else:
        model, tok = load_runner()
        float32_arithmetic(model)
        with torch.no_grad(), budget(model, 3):
            if args.negative_stratum:
                run_matched_panel(model, tok, args.out.parent / "provenance", args.das)
                run(
                    model,
                    tok,
                    args.out,
                    args.das,
                    signed_offset=-1,
                    operands=range(20, 496),
                    include_archive=False,
                )
            else:
                run(model, tok, args.out, args.das)
