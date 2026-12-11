"""Score acquisition cost, hidden reader coverage, coherence, and signed physical replay."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_adaptive_reader import COHERENT, COMPARE, RECIPES, read
from inkling_blind_reader_score import belief, truth_effect, tv
from inkling_transition_cases import MESS3
from phase0.processes.filter import futures, run_filter

FLOORS = (.005, .015)
REFS = (0, 2, 3, 4)


def lump(values):
    out = {}
    for key, value in values.items():
        cell = out
        for bit in key[:-1]:
            cell = cell.setdefault(str(bit), {})
        cell[str(key[-1])] = int(value)
    return out


def exact_filter(pre, truth):
    result = []
    for t in range(2):
        full = []
        for recipe in RECIPES:
            for mode in COHERENT:
                source = truth[recipe[t]][mode]["source"] if recipe[t] is not None else None
                h = (source or pre["receiver"][:3]) + pre["receiver"][-1] + pre["suffix"][:t+1]
                full.append(["ABC".index(c) for c in h])
        state = run_filter(MESS3, np.asarray(full))["b"][:, -1].reshape(len(RECIPES), len(COHERENT),3)
        result.append([futures(MESS3,state,1), state])
    return result


def agrees(record):
    return bool(record["slots"]) and all(
        s["prefix"] + "ABC"[int(np.argmax(s["scores"]))] == record["source"] for s in record["sensors"].values()
    )


def event_stats(name, mode, record, truth, costs, sensors, beliefs):
    k, site = len(record["opened"]), set(record["slots"])
    scope, acquired = set(truth["slots"]), set(record["opened"])
    group = truth["category"]
    correct = record["source"] == truth["source"]
    joint = record["coherence"] and record["identity"]
    unanimous = agrees(record)
    keys = ["all",group,mode, f"budget-{k}"]
    if mode in COHERENT:
        keys.append("replay_windows")
    for key in dict.fromkeys(keys):
        q = (name,key)
        costs[q+("windows",)] += 1
        costs[q+("reads",)] += k
        costs[q+("omitted",)] += bool(scope - acquired)
        costs[q+("full_scope",)] += site == scope
        costs[q+("observable_scope",)] += site == scope & acquired
        costs[q+("early",)] += k < 6
        costs[q+("early_omission",)] += k < 6 and bool(scope - acquired)
        costs[q+("any_edit",)] += bool(site)
        costs[q+("coherence_accept",)] += record["coherence"]
        costs[q+("identity_accept",)] += record["identity"]
        costs[q+("coherence_correct_identity",)] += record["coherence"] and correct
        costs[q+("identity_correct",)] += record["identity"] and correct
        costs[q+("joint_accept",)] += joint
        costs[q+("forced_correct",)] += bool(site) and correct
        costs[q+("joint_correct",)] += joint and correct
        costs[q+("joint_wrong",)] += joint and not correct
        costs[q+("unanimous_accept",)] += joint and unanimous
        costs[q+("unanimous_correct",)] += joint and unanimous and correct
        if group == "coherent" and record["source"] is not None:
            for index, (a,b) in enumerate(zip(record["source"], truth["source"], strict=True), 1):
                costs[q+(f"symbol_{index}_correct",)] += a == b
        if k < 6:
            sensors[q].append(record["omission_risk"])
    if group == "coherent" and record["source"] is not None:
        beliefs[name, "forced"].append(100 * tv(np.array(belief(truth["source"])) - np.array(belief(record["source"]))))
        if record["coherence"] and record["identity"]:
            beliefs[name,"accepted"].append(beliefs[name,"forced"][-1])


def paired_summary(commits, traces):
    by_case = defaultdict(list)
    for r in traces:
        by_case[r["receiver"],r["method"]].append(r["numerical"])
    rng = np.random.default_rng(18345)
    indices = rng.integers(len(commits), size=(3000,len(commits)))
    result = {}
    for candidate, baseline in (("adaptive_05","all"),("adaptive_15","fixed5")):
        rows = []
        for p in commits:
            costs = [sum(len(stage[m]["opened"]) for stage in p["decisions"][name] for m in COHERENT)
                     for name in (candidate,baseline)]
            a,b = (by_case[p["receiver"],name] for name in (candidate,baseline))
            assert len(a) == len(b)
            rows.append(((costs[0]-costs[1])/(2*len(COHERENT)),sum(a)-sum(b),len(a)))
        rows = np.asarray(rows)
        samples = rows[indices].sum(axis=1)
        rates = 100*samples[:,1]/np.maximum(1,samples[:,2])
        result[f"{candidate}/{baseline}"] = dict(
            reads_delta=rows[:,0].mean(), reads_interval=np.quantile(samples[:,0]/len(rows),[.025,.975]).tolist(),
            pass_delta_pp=100*rows[:,1].sum()/max(1,rows[:,2].sum()),
            pass_interval_pp=np.quantile(rates,[.025,.975]).tolist())
    return result


def score(commits, targets, frozen):
    costs, stats, families = Counter(), Counter(), defaultdict(list)
    risk, beliefs = defaultdict(list), defaultdict(list)
    physical, traces, reference_cost = [], [], []
    for pre, measured in zip(commits,targets,strict=True):
        assert pre["receiver"] == measured["receiver"]
        truth = measured["truth"]
        forecast0 = pre["replay"]
        physical.append(measured["matched_factual_max"])
        order = frozen["policies"][str(pre["fold"])]["order"]
        for t in truth:
            for y in t.values():
                reference_cost.append(max([3, *[order.index(q)+1 for q in y["slots"]]]))
        for name, pair in pre["decisions"].items():
            for t, window in enumerate(pair):
                for mode, r in window.items():
                    event_stats(name,mode,r,truth[t][mode],costs,risk,beliefs)
        augmented = dict(forecast0, true_source_simplex=exact_filter(pre,truth))
        for name, values in augmented.items():
            w = pre["decisions"].get(name,pre["decisions"]["all"])
            pred = np.stack(values[1], axis=2)
            for j,m in enumerate(COHERENT):
                proposed = [w[t][m] for t in range(2)]
                known = [truth[t][m] for t in range(2)]
                scope = all(set(a["slots"]) == set(b["slots"]) for a,b in zip(proposed,known,strict=True))
                label = all(a["source"] == b["source"] for a,b in zip(proposed,known,strict=True))
                both = all(not b["slots"] or (a["coherence"] and a["identity"])
                           for a,b in zip(proposed,known,strict=True))
                unanimous = all(not t["slots"] or agrees(a) for a,t in zip(proposed,known,strict=True))
                for floor in FLOORS:
                    good, errors, refs, gate = [], [], [], []
                    for c,l in zip(REFS,COMPARE,strict=True):
                        target, yes = truth_effect(measured["physical"][1], j, c, floor)
                        guess = pred[1,j] - pred[c,j]
                        error, size = tv(guess-target), tv(target)
                        success = bool((error <= size/2).all())
                        refs.append((100*size).tolist())
                        errors.append((100*error).tolist())
                        gate.append(bool(yes))
                        good.append(success)
                        stats[name,m,floor,l,"substantial"] += yes
                        stats[name,m,floor,l,"numerical"] += yes and success
                    valid = sum(gate)>=2
                    numerical = valid and all(not a or b for a,b in zip(gate,good,strict=True))
                    for mode in ("all",m):
                        at = (name,mode,floor,"completion")
                        stats[at+("eligible",)] += valid
                        stats[at+("numerical",)] += numerical
                        stats[at+("forced_semantic",)] += numerical and scope and label
                        stats[at+("accepted_semantic",)] += numerical and scope and label and both
                        stats[at+("unanimous_semantic",)] += numerical and scope and label and both and unanimous
                    if floor==FLOORS[0] and valid:
                        families[name,"eligible"].append(pre["receiver"])
                        if numerical:
                            families[name,"numerical"].append(pre["receiver"])
                        if numerical and scope and label and both:
                            families[name,"accepted"].append(pre["receiver"])
                        traces.append(dict(receiver=pre["receiver"],suffix=pre["suffix"],method=name,mode=m,
                             known=known,decisions=[dict(x,source_belief=belief(x["source"])) for x in proposed],
                             eligible=gate,passed=good,effect_points=refs,error_points=errors,
                             numerical=numerical,correct_scope=scope,correct_identity=label,accepted=both,
                             unanimous=unanimous))
    costs = lump(costs)
    replays = lump(stats)
    summary = dict(cases=len(commits), sensor_windows=costs, physical_layout_max=max(physical),
        exact_layout_cases=physical.count(0), scope_oracle_mean_reads=float(np.mean(reference_cost)),
        mean_predicted_early_risk={"/".join(k):float(np.mean(v)) for k,v in risk.items()},
        source_simplex_error_points={"/".join(k):float(np.mean(v)) for k,v in beliefs.items()},
        counterfactuals=replays, receivers={"/".join(k):len(set(v)) for k,v in families.items()},
        paired_receiver_bootstrap=paired_summary(commits,traces))
    equal_cost = {}
    for m in ("adaptive_05","adaptive_15"):
        cost = costs[m]["all"]["reads"] / costs[m]["all"]["windows"]
        task_cost = costs[m]["replay_windows"]["reads"] / costs[m]["replay_windows"]["windows"]
        pure = np.asarray([replays[k]["all"]["0.005"]["completion"]["numerical"] for k in ("fixed3","fixed4","fixed5","all")])
        mixtures = [(float(np.interp(task_cost,[i,j],[pure[i-3],pure[j-3]])), i, j)
                    for i in range(3,6) for j in range(i+1,7) if i<=task_cost<=j]
        best_passes, low, high = max(mixtures)
        equal_cost[m] = dict(mean_reads=cost, fixed_mixture_expected_passes=float(np.interp(cost,[3,4,5,6],pure)),
                             mean_replay_reads=task_cost,
                             fixed_mixture_expected_at_replay_cost=float(np.interp(task_cost,[3,4,5,6],pure)),
                             best_fixed_mixture_expected_at_replay_cost=best_passes,
                             best_mixture_budgets=[low,high])
    summary["equal_cost"] = equal_cost
    return summary,traces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    root = args.out
    inputs = [read(root/f"{f}.jsonl") for f in ("commitments","measurements")]
    frozen = json.loads((root/"frozen.json").read_text())
    data,traces = score(*inputs,frozen)
    consistent = [(a,b) for a,b in zip(*inputs,strict=True) if b["matched_factual_max"] <= .005]
    if consistent:
        a,b = zip(*consistent,strict=True)
        sub,_ = score(a,b,frozen)
        data["matched_factual_subset"] = dict(cases=len(a),counterfactuals=sub["counterfactuals"])
    (root/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    with (root/"structured_traces.jsonl").open("w") as sink:
        for x in traces:
            sink.write(json.dumps(x,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
