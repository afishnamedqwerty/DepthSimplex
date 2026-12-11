"""Score blinded schedule discovery independently of numerical counterfactual replay."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_blind_reader_replay import ALTERNATIVES, COUNTERFACTUALS, MODES, REPLAY_CASES
from inkling_transition_cases import MESS3
from phase0.processes.filter import futures, run_filter

REFS = (0, 2, 3, 4)
THRESHOLDS = (.005, .015)


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def tv(z):
    return np.abs(z).sum(-1) / 2


def check(pred, label, seen):
    scope = set(label["slots"])
    reported = set(pred["slots"])
    available = scope & seen
    return (
        scope == reported,
        available == reported,
        label["source"] == pred["source"],
        bool(reported),
        pred["accepted"],
    )


def truth_effect(stage, j, alt, floor):
    actual = np.stack(stage[:2], axis=2)
    # Dimensions are intervention by scheduled lane by channel by symbol.
    native_verifier = actual[1, j] - actual[alt, j]
    posterior = np.array(stage[2])
    mass = np.array(stage[3])
    primary = posterior[1, j] - posterior[alt, j]
    confirm = native_verifier[-1]
    denominator = np.linalg.norm(primary) * np.linalg.norm(confirm)
    cos = (primary @ confirm) / max(denominator, 1e-12)
    substantial = ((tv(native_verifier) >= floor).all() and tv(primary) >= floor
                   and tv(primary - confirm) <= .04 and cos >= .7
                   and min(mass[1, j], mass[alt, j]) >= .35)
    return native_verifier, bool(substantial)


def ideal_forecasts(receiver, suffix, observations):
    names = []
    for t in range(2):
        texts = []
        for test in COUNTERFACTUALS:
            offset = test[t]
            for mode in REPLAY_CASES:
                name = None if offset is None else observations[offset][MODES.index(mode)]["source"]
                history = (name or receiver[:3]) + receiver[-1] + suffix[:t + 1]
                texts.append(["ABC".index(x) for x in history])
        p = run_filter(MESS3, np.asarray(texts))["b"][:, -1]
        p = p.reshape(len(COUNTERFACTUALS), len(REPLAY_CASES), 3)
        names.append([futures(MESS3, p, 1), p])
    return names


def belief(text):
    if text is None:
        return None
    return run_filter(MESS3, np.asarray([["ABC".index(x) for x in text]]))["b"][0, -1].tolist()


def score(pre, post, frozen):
    events, windows, replays, by_mode = Counter(), Counter(), Counter(), Counter()
    summaries = defaultdict(list)
    example = []
    full_errors = []
    belief_errors = defaultdict(list)
    for before, after in zip(pre, post, strict=True):
        assert before["receiver"] == after["receiver"]
        full_errors.append(after["max_factual_probability_delta"])
        fold = str(before["fold"])
        masks = frozen["selected"][fold]["masks"]
        for observer, obs in before["observations"].items():
            seen = set(masks[observer])
            for step, (recorded, targets) in enumerate(zip(obs, after["truth"], strict=True)):
                for r, q in zip(recorded, targets, strict=True):
                    scope, visible, source, active, accepts = check(r, q, seen)
                    category = q["category"]
                    events[observer, category, "windows"] += 1
                    events[observer, category, "full_scope"] += scope
                    events[observer, category, "observed_scope"] += visible
                    events[observer, category, "called_active"] += active
                    events[observer, category, "accepted_active"] += accepts and active
                    events[observer, category, "source_correct"] += source
                    events[observer, category, "labelled_accepted"] += accepts and active and source
                    events[observer, category, "full_scope_and_label"] += scope and source and accepts
                    events[observer, category, "readers_required"] += len(q["slots"])
                    events[observer, category, "readers_recovered"] += len(set(q["slots"]) & set(r["slots"]))
                    events[observer, category, "reader_false_alarms"] += len(set(r["slots"]) - set(q["slots"]))
                    if category == "coherent" and active:
                        belief_errors[observer].append(tv(np.array(belief(r["source"])) - belief(q["source"])))
                    windows[observer, category, step + 1, "n"] += 1
                    windows[observer, category, step + 1, "active"] += active
            for j, mode in enumerate(MODES):
                if mode in ("mosaic", "complement"):
                    continue
                control = [check(obs[t][j], after["truth"][t][j], seen) for t in range(2)]
                by_mode[observer, mode, "episodes"] += 1
                by_mode[observer, mode, "timing"] += all(
                    x[3] == bool(after["truth"][t][j]["slots"]) for t,x in enumerate(control))
                by_mode[observer, mode, "scope"] += all(x[0] for x in control)
                by_mode[observer, mode, "source"] += all(x[2] for x in control)
                by_mode[observer, mode, "full"] += all(x[0] and x[2] and x[4] for x in control)
        oracle_source = before["observations"]["all"]
        predictions_by_method = dict(before["replay"], simplex_filter=ideal_forecasts(
            before["receiver"], before["suffix"], oracle_source), oracle_filter=ideal_forecasts(
            before["receiver"], before["suffix"], after["truth"]))
        for observer, predictions in predictions_by_method.items():
            for j, mode in enumerate(REPLAY_CASES):
                obs = before["observations"].get(observer, oracle_source)
                stage = MODES.index(mode)
                seen = set(masks.get(observer, masks["all"]))
                control = [check(obs[t][stage], after["truth"][t][stage], seen) for t in range(2)]
                label = all(x[0] and x[2] and x[4] for x in control)
                label_forced = all(x[0] and x[2] for x in control)
                full_scope = all(x[0] for x in control)
                aud = np.stack(predictions[1], axis=2)
                for floor in THRESHOLDS:
                    stages = []
                    for t in range(2):
                        measured, use = truth_effect(after["replay"][t], j, 0, floor)
                        q = np.stack(predictions[t], axis=2)
                        stage_error = tv((q[1, j] - q[0, j]) - measured)
                        stages.append((use, bool((stage_error <= tv(measured) / 2).all())))
                    both = all(v[0] for v in stages)
                    forecast_both = all(v[1] for v in stages)
                    replays[observer, mode, str(floor), "two_observations", "eligible"] += both
                    replays[observer, mode, str(floor), "two_observations", "numerical"] += both and forecast_both
                    replays[observer, mode, str(floor), "two_observations", "accepted_semantic"] += both and forecast_both and label
                    qualified, passes, effects, errors = [], [], [], []
                    for alt, which in zip(REFS, ALTERNATIVES, strict=True):
                        y, gate = truth_effect(after["replay"][1], j, alt, floor)
                        guess = aud[1, j] - aud[alt, j]
                        actual = tv(y)
                        error = tv(guess - y)
                        good = bool((error <= actual / 2).all())
                        if floor == THRESHOLDS[0]:
                            summaries[observer, mode, which, "actual"].append(actual)
                            summaries[observer, mode, which, "error"].append(error)
                        effects.append((100 * actual).tolist())
                        errors.append((100 * error).tolist())
                        qualified.append(gate)
                        passes.append(good)
                        replays[observer, mode, str(floor), which, "eligible"] += gate
                        replays[observer, mode, str(floor), which, "passed"] += gate and good
                    eligible = sum(qualified) >= 2
                    passed = eligible and all(not a or b for a,b in zip(qualified, passes, strict=True))
                    for z in (mode, "all"):
                        replays[observer, z, str(floor), "composition", "eligible"] += eligible
                        replays[observer, z, str(floor), "composition", "numerical"] += passed
                        replays[observer, z, str(floor), "composition", "forced_semantic"] += passed and label_forced
                        replays[observer, z, str(floor), "composition", "accepted_semantic"] += passed and label
                        replays[observer, z, str(floor), "composition", "eligible_full_scope"] += eligible and full_scope
                        replays[observer, z, str(floor), "composition", "passed_incomplete_scope"] += passed and not full_scope
                    if floor == THRESHOLDS[0] and eligible:
                        example.append(dict(
                            receiver=before["receiver"], suffix=before["suffix"], mode=mode, observer=observer,
                            detected=[dict(obs[t][stage], reference_belief=belief(obs[t][stage]["source"]))
                                      for t in range(2)],
                            truth=[after["truth"][t][stage] for t in range(2)],
                            eligible=qualified, passed=passes, label=label, complete=passed,
                            effect_points=effects, error_points=errors,
                            predicted=[np.asarray(x)[:, :, j].tolist() for x in predictions],
                            target=[np.asarray(x[:3])[:, :, j].tolist() for x in after["replay"]],
                        ))
    def nested(store):
        result = {}
        for keys, value in store.items():
            cursor = result
            for k in keys[:-1]:
                cursor = cursor.setdefault(str(k), {})
            cursor[str(keys[-1])] = int(value)
        return result
    means = {"/".join(k): (100*np.stack(v).mean(0)).tolist() for k,v in summaries.items()}
    return (dict(n=len(pre), events=nested(events), windows=nested(windows), traces=nested(by_mode),
                 replay=nested(replays), mean_points=means,
                 detected_source_simplex_error_points={k:100 * float(np.mean(v)) for k,v in belief_errors.items()},
                 max_factual_probability_delta=max(full_errors),
                 factual_hook_native_max_by_receiver=dict(zip((r["receiver"] for r in pre), full_errors, strict=True))),
            example)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--matched-layout", type=Path)
    args = p.parse_args()
    root = args.out
    frozen = json.loads((root / "settings.json").read_text())
    pre, post = [read(root / f"{n}.jsonl") for n in ("commitments", "measurements")]
    d, chosen = score(pre, post, frozen)
    usable = [(a, b) for a,b in zip(pre, post, strict=True) if b["max_factual_probability_delta"] <= .005]
    if usable:
        a, b = zip(*usable, strict=True)
        check, _ = score(a, b, frozen)
        d["matched_factual_subset"] = dict(n=len(usable), replay=check["replay"])
    if args.matched_layout is not None:
        layout = read(args.matched_layout)
        d["same_layout_factual_replay"] = dict(receivers=len(layout), prediction={})
        for method in layout[0]["difference_points"]:
            effects = np.array([r["difference_points"][method] for r in layout]).reshape(-1,2)
            d["same_layout_factual_replay"]["prediction"][method] = dict(
                endpoints=len(effects), exact=int((effects == 0).all(1).sum()),
                mean_tv_points=effects.mean(0).tolist(), max_tv_points=effects.max(0).tolist())
    (root / "summary.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    with (root / "structured_traces.jsonl").open("w") as sink:
        for x in chosen:
            sink.write(json.dumps(x, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
