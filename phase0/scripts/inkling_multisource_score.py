"""Measure source-map hypotheses, blend recovery, and actual stopping error."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from inkling_adaptive_policy import BUDGETS, confidence
from inkling_adaptive_reader import read
from inkling_blind_reader_score import belief, truth_effect, tv
from inkling_effect_stopping import REFERENCE, effect_omission, empirical_stop_fit
from inkling_multisource_replay import MODES

POSITIONS = ("whole","drop_first","drop_second","reverse")
METHODS = ("one_source","local","partition")
FLOORS = (.005,.015)


def expose_counts(values):
    out = {}
    for key, value in values.items():
        cell = out
        for bit in key[:-1]:
            cell = cell.setdefault(str(bit), {})
        cell[str(key[-1])] = int(value)
    return out


def discrete(truth):
    if truth["kind"] == "blend":
        return None
    return {str(s):terms[0][0] for s,terms in truth["sources"].items()}


def source_counts(frame, truth, keys, summary, presence, k):
    # Reader-site assignment and cardinality only have a literal ground truth
    # for discrete payloads. Blends are scored as separate component fits.
    correct = discrete(truth)
    if truth["kind"] != "quiet":
        legacy = confidence(frame,presence,k)
        for group in keys:
            summary[(*group,"legacy","windows")] += 1
            summary[(*group,"legacy","accepted_single")] += legacy["coherence"] and legacy["identity"]
    if correct is not None:
        for m in METHODS:
            found = frame[m]
            proposed = set(found.values())
            reference = set(correct.values())
            overlap = sum(found.get(s)==label for s,label in correct.items())
            for group in keys:
                tag = (*group,m)
                summary[tag+("windows",)] += 1
                summary[tag+("scope_exact",)] += set(found) == set(correct)
                summary[tag+("map_exact",)] += found == correct
                summary[tag+("sites",)] += len(correct)
                summary[tag+("sites_correct",)] += overlap
                summary[tag+("count_correct",)] += len(proposed) == len(reference)
                summary[tag+("label_set_correct",)] += proposed == reference
                summary[tag+("forced_single",)] += len(proposed)==1
                summary[tag+("overfragmented",)] += len(proposed)>len(reference)
    for group in keys:
        mixture = frame["mixtures"]
        summary[(*group,"mixture_veto","windows")] += 1
        summary[(*group,"mixture_veto","single")] += (len(set(frame["partition"].values()))==1
                                                      and not any(q["flagged"] for q in mixture.values()))


def blend_counts(frame, truth, tally, errors):
    for s,v in truth["sources"].items():
        exists = len(v)==2
        u = frame["mixtures"].get(s)
        label = "blend" if exists else "pure"
        tally[label,"sites"] += 1
        if u is None:
            continue
        tally[label,"acquired_sites"] += 1
        tally[label,"flagged"] += u["flagged"]
        if exists:
            actual = {p[:2]:a for p,a in v}
            # Different held-fold triples always have distinct two-symbol contexts.
            correct = set(actual) == set(u["prefixes"])
            tally[label,"correct_pair"] += correct
            tally[label,"correct_pair_and_flag"] += correct and u["flagged"]
            if correct:
                errors["all_correct_pairs"].append(abs(u["other"]-actual[u["prefixes"][1]]))
                if u["flagged"]:
                    errors["flagged_correct_pairs"].append(errors["all_correct_pairs"][-1])


def tv_list(effect):
    return (100*tv(effect)).tolist()


def score(commits, measures, frozen):
    acquisition, outcomes, maps, blends, comparison = (Counter() for _ in range(5))
    fits, omission, costs = defaultdict(list), defaultdict(list), defaultdict(list)
    examples = []
    paired = defaultdict(dict)
    factual = []
    for record, other in zip(commits,measures,strict=True):
        assert record["receiver"]==other["receiver"]
        case = record["receiver"]
        physical = other["physical"]
        forecasts, decisions = record["forecasts"],record["decisions"]
        truth, route = other["truth"], record["budget"]
        fit = frozen["fit"][str(record["fold"])]
        order = fit["presence"]["order"]
        factual.append(other["factual_max_probability_difference"])
        max_omission = {k: effect_omission(forecasts["6"],forecasts[str(k)]) for k in BUDGETS}
        raw = {k: np.stack(forecasts[str(k)][1],axis=2) for k in BUDGETS}
        for k in BUDGETS:
            for t,w in enumerate(decisions[str(k)]):
                for mode, frame in w.items():
                    target = truth[t][mode]
                    keys = [(f"fixed{k}",mode),(f"fixed{k}","discrete" if target["kind"]!="blend" else "contains_blend")]
                    if target["kind"] != "quiet":
                        keys.append((f"fixed{k}",target["kind"]))
                    source_counts(frame,target,dict.fromkeys(keys),maps,fit["presence"],k)
                    if k==6 and mode!="quiet":
                        blend_counts(frame,target,blends,fits)
        for j, mode in enumerate(MODES):
            target = [r[mode] for r in truth]
            scope_needed = max([3, *(order.index(s)+1 for r in target for s in r["slots"])])
            effect_needed = min(k for k in BUDGETS if max_omission[k][j] <= .5)
            for g in (mode,"all"):
                costs["scope_oracle",g].append(scope_needed)
                costs["effect_oracle",g].append(effect_needed)
            for k in BUDGETS[:-1]:
                pred = route[mode]["predicted"][str(k)]
                bound = fit["effect"]["residual"]
                true = max_omission[k][j]
                stratum = "old_style_single" if mode in ("dense","sparse","switch") else "new_multi_or_blended"
                for g in ("all",stratum):
                    comparison[g,"n"] += 1
                    comparison[g,"covered_90"] += true <= pred+bound
                    fits[g,"absolute_prediction_error"].append(abs(true-pred))
            for method,k in route[mode]["depths"].items():
                d = [r[mode] for r in decisions[str(k)]]
                physical_scope = all(set(a["slots"])==set(s["slots"]) for a,s in zip(d,target,strict=True))
                source_error = max_omission[k][j]
                # For a blend, accurate two-symbol component recovery remains a
                # separately reported claim, never an exact three-symbol map.
                semantics = {m: all(discrete(q) is not None and v[m]==discrete(q) for v,q in zip(d,target,strict=True))
                             for m in METHODS}
                stable_partition = semantics["partition"] and not any(
                    mix["flagged"] for a in d for mix in a["mixtures"].values()
                )
                for group in (mode,"all"):
                    p = (method,group)
                    acquisition[p+("episodes",)] += 1
                    acquisition[p+("early",)] += k<6
                    acquisition[p+("material_omission",)] += source_error>.5
                    acquisition[p+("early_material_omission",)] += k<6 and source_error>.5
                    acquisition[p+("full_scope",)] += physical_scope
                    costs[p].append(k)
                    omission[p].append(float(source_error))
                paired[case].setdefault(method,{}).setdefault(mode,[k,0,0])
                for tol in FLOORS:
                    est = raw[k]
                    valid,correct,errors,size = [],[],[],[]
                    for q,l in zip(REFERENCE,POSITIONS,strict=True):
                        value, substantial = truth_effect(physical[1],j,q,tol)
                        prediction = est[1,j]-est[q,j]
                        accurate = bool((tv(prediction-value) <= tv(value)/2).all())
                        valid.append(substantial)
                        correct.append(accurate)
                        size.append(tv_list(value))
                        errors.append(tv_list(prediction-value))
                        outcomes[method,mode,tol,l,"eligible"] += substantial
                        outcomes[method,mode,tol,l,"numerical"] += substantial and accurate
                    eligible = sum(valid)>=2
                    numerical = eligible and all(not u or v for u,v in zip(valid,correct,strict=True))
                    for group in (mode,"all"):
                        base = (method,group,tol,"composition")
                        outcomes[base+("eligible",)] += eligible
                        outcomes[base+("numerical",)] += numerical
                        for m,b in semantics.items():
                            outcomes[base+(m+"_semantic",)] += numerical and b
                        outcomes[base+("partition_accepted",)] += numerical and stable_partition
                    if tol==FLOORS[0]:
                        paired[case][method][mode][1:] = [int(eligible),int(numerical)]
                        if eligible:
                            examples.append(dict(receiver=case, suffix=record["suffix"], method=method, mode=mode,k=k,
                                    truth=target,numerical=numerical,exact_scope=physical_scope,semantic=semantics,
                                    maximal_omission_points=float(source_error),effects=size,errors=errors,
                                    trace=[dict(partition=a["partition"],mixtures=a["mixtures"],opened=a["opened"],
                                                beliefs={s:belief(p) for s,p in a["partition"].items()}) for a in d]))
    matched = [x for x in factual if x==0]
    means = {"/".join(k):float(np.mean(v)) for k,v in (costs | fits).items() if isinstance(k,tuple)}
    gain = {"mean_omission_points":{"/".join(k):float(np.mean(v)) for k,v in omission.items()},
            "factual_max_probability_difference":max(factual),"exact_factual_layout_recipients":len(matched)}
    result = dict(n=len(commits), acquisition=expose_counts(acquisition), outcomes=expose_counts(outcomes),
                  maps=expose_counts(maps),blend=expose_counts(blends),effect_prediction=expose_counts(comparison),
                  blend_alpha_mae={k:float(np.mean(v)) for k,v in fits.items() if isinstance(k,str)},
                  means=means, **gain)
    result["paired"] = paired_summary(paired)
    return result,examples


def paired_summary(paired):
    out = {}
    rng = np.random.default_rng(5124)
    idx = rng.integers(len(paired),size=(3000,len(paired)))
    for a,b in (("effect_point","presence"),("effect_screen","presence"),("effect_guarded","all")):
        rows = []
        for case in paired.values():
            a0,a1,a2 = np.array(list(case[a].values())).sum(0)
            b0,_,b2 = np.array(list(case[b].values())).sum(0)
            rows.append(((a0-b0)/len(MODES),a1,a2-b2))
        v = np.array(rows)
        boot = v[idx].sum(axis=1)
        out[a+"/"+b] = dict(mean_reads_delta=float(v[:,0].mean()), reads_interval=np.quantile(
            boot[:,0]/len(v),[.025,.975]).tolist(),numerical_pass_change=int(v[:,2].sum()),
            numerical_rate_interval_pp=np.quantile(100*boot[:,2]/np.maximum(boot[:,1],1),[.025,.975]).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--previous",type=Path,default=Path("results/inkling_adaptive_reader/run"))
    parser.add_argument("--blend-thresholds",type=Path)
    args = parser.parse_args()
    p = args.out
    q = json.loads((p/"frozen.json").read_text())
    commits, measurements = read(p/"commitments.jsonl"),read(p/"measurements.jsonl")
    old = read(args.previous/"commitments.jsonl")
    calibration = {f:empirical_stop_fit(old,fit["effect"]) for f,fit in q["fit"].items()}
    for row in commits:
        picked = calibration[str(row["fold"])]["selection"]
        for plan in row["budget"].values():
            plan["depths"]["effect_empirical"] = next(
                (k for k in BUDGETS[:-1] if picked is not None and
                 plan["predicted"][str(k)]<=picked["threshold"]),6)
    result, traces = score(commits,measurements,q)
    result["empirical_calibration"] = calibration
    same = [(a,b) for a,b in zip(commits,measurements,strict=True) if b["factual_max_probability_difference"]<=.005]
    if same:
        a,b = zip(*same,strict=True)
        check,_ = score(a,b,q)
        result["factual_sensitivity"] = dict(n=len(a),outcomes=check["outcomes"])
    if args.blend_thresholds is not None:
        threshold = json.loads(args.blend_thresholds.read_text())
        for r in commits:
            gate = threshold[str(r["fold"])][r["receiver"][-1]]
            for frames in r["decisions"].values():
                for window in frames:
                    for frame in window.values():
                        for s,u in frame["mixtures"].items():
                            u["flagged"] = u["gain"]>gate[s]["threshold"]
        crossfit, _ = score(commits,measurements,q)
        result["crossfit_blend"] = dict(blend=crossfit["blend"],alpha_mae=crossfit["blend_alpha_mae"],
                                        outcomes=crossfit["outcomes"],
                                        mixture_veto={a:{b:d["mixture_veto"] for b,d in v.items()}
                                                      for a,v in crossfit["maps"].items()})
    (p/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (p/"structured_traces.jsonl").open("w") as f:
        for x in traces:
            f.write(json.dumps(x,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
