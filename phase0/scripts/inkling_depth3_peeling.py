"""Find class-stable Depth-3 corruption controls and peel complete functional-span caches."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner, with_error
from inkling_block_arithmetic import block_sites, journal, line_records
from inkling_corruption_mediation import OUTCOMES, crossed_recipes, expected, setup
from inkling_cue_mattr import fork_cache
from inkling_depth3_vertical import restoration_controls
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import ReplayPacket, branch_snapshot, execute, new_snapshot
from inkling_native_matching import save
from inkling_operator_milestones import arithmetic_rows
from inkling_relay_followup_controls import apply, arithmetic
from phase0.analysis.inkling import budget


def reconvergent_panel():
    rows=[]
    for x in range(74,110):
        for f,g in ((0,1),(1,2),(1,0),(2,1)):
            mid=apply(f,x)
            final=apply(g,mid)
            rows.append(dict(initial=x,sequence=(f,g),intermediate=mid,final=final,wrong=mid+1,
                             corrupt_final=apply(g,mid+1),reverse_final=apply(f,apply(g,x))))
    return rows


def native_panel(model,tokenizer,out):
    families={"two_operator_small":arithmetic_rows(range(74,110)),
              "reconvergent_large":[with_error(r,"large") for r in reconvergent_panel()]}
    for name,rows in families.items():
        path=out/f"{name}.json"
        if path.exists():
            result=json.loads(path.read_text())
        else:
            result=arithmetic(model,tokenizer,rows,arms=("wrong_scratchpad",))
            save(path,result)
        yield name,result["records"]
        print("Depth-3 expansion",name,result["arms"],flush=True)


def archive_diagnostic(model,tokenizer,out):
    path=out/"archived_large_recovery.json"
    if path.exists():
        return
    source=Path("results/inkling_block_arithmetic/depth/reconvergent_3_large.json")
    rows=[r for r in json.loads(source.read_text())["records"] if r["classification"]=="true_answer"]
    candidates=[]
    for r in rows:
        for nudge in (-2,-1,1,2):
            wrong=r["wrong"]+nudge
            shifted=dict(r,wrong=wrong,corrupt_final=apply(r["sequence"][1],wrong),nudge=nudge)
            if len({shifted["final"],wrong,shifted["corrupt_final"]})==3:
                candidates.append({k:v for k,v in shifted.items() if k not in
                                   ("arm","choice","classification","greedy_token","greedy_space","answer_mass")})
    variant=arithmetic(model,tokenizer,candidates,arms=("wrong_scratchpad",))
    grouped=Counter(tuple(r["sequence"]) for r in rows)
    counts=Counter(tuple(r["sequence"]) for r in variant["records"] if r["classification"]=="true_answer")
    save(path,dict(archived=len(rows),routes={str(k):v for k,v in grouped.items()},
                   nearby_recoveries={str(k):v for k,v in counts.items()},attempted=len(candidates),variants=variant))


def choose_donors(model,tokenizer,row):
    recipes=crossed_recipes(row)
    observations=[]
    for offset in range(0,len(recipes),2):
        combinations=[(recipe,setup(tokenizer,row,recipe)) for recipe in recipes[offset:offset+2]]
        prompts=[t for _,(_,_,_,_,all_tokens) in combinations for t in all_tokens]
        z=execute(model,torch.stack(prompts).to(model.device))
        for i,(recipe,(variants,values,ids,_,_)) in enumerate(combinations):
            labels=[expected(r,row["classification"]) for r in variants]
            desired=[ids[values.index(k)] for k in labels]
            got=z[4*i:4*i+4].argmax(-1).tolist()
            observations.append(dict(recipe=recipe,expected=desired,observed=got,stable=got==desired))
        stable=next((item["recipe"] for item in observations if item["stable"]),None)
        if stable is not None:
            return stable,observations
    return None,observations


def cohorts(model,tokenizer,out,panel):
    path=out/"class_stability.jsonl"
    records=line_records(path)
    done={(r["family"],r["initial"],tuple(r["sequence"])) for r in records}
    rng=np.random.default_rng(377314)
    for label in ("true_answer","apply_second_to_wrong","echo"):
        sample=[dict(row,family=f) for f,rows in panel for row in rows if row["classification"]==label and row["greedy_space"]]
        for i in rng.permutation(len(sample)):
            row=sample[i]
            key=(row["family"],row["initial"],tuple(row["sequence"]))
            if key in done:
                continue
            if label!="true_answer" and sum(r["classification"]==label and r["recipe"] is not None for r in records)>=6:
                break
            recipe,observations=choose_donors(model,tokenizer,row)
            record=dict(row,recipe=recipe,observations=observations)
            records.append(record)
            journal(path,record)
            print("Counterfactual preflight",label,row["family"],row["initial"],row["sequence"],recipe,flush=True)
    return records


def load_state(model,tokens):
    cut=tokens.shape[-1]-1
    cache=new_snapshot(model.model.language_model.config)
    z=execute(model,tokens,snapshot=(cut,cache))
    branch=ReplayPacket(tokens,cut,cache)
    resumed=execute(model,branch)
    return branch,z,float(tv(resumed.softmax(-1)-z.softmax(-1)).max())


def transplant(frame,source,sites,spans,order,*,mutable=False):
    # The same indexed readout keeps the physical prefix token positions and untouched state intact.
    next_cache=branch_snapshot(frame.cache)
    for i in sites:
        factual, donor, result=frame.cache.layers[i],source.layers[i],next_cache.layers[i]
        if factual.keys.shape[-2]!=frame.prefix:
            raise ValueError("Short prompt does not fit the full visible prefix cache")
        for field in ("keys","values"):
            value=getattr(factual,field).clone()
            origin=getattr(donor,field)
            for start,end in spans:
                value[...,start:end,:]=origin[order,...,start:end,:]
            setattr(result,field,value)
        if mutable:
            for field in ("conv_states","recurrent_states"):
                setattr(result,field,{j:None if v is None else v[order].clone() for j,v in getattr(donor,field).items()})
    return ReplayPacket(frame.tokens,frame.prefix,next_cache)


def family_spans(regions):
    return {"scratchpad_only":(regions["scratchpad"],),
            "cot_and_answer_prefix":((regions["scratchpad"][0],regions["final"][0]),),
            "raw_with_op1":(regions["input"],regions["op1"])}


def outcome(logit,original,mapping):
    p=logit.softmax(-1)
    reference=original[mapping].softmax(-1)
    error=tv(p-reference)
    natural=tv(original.softmax(-1)-reference)
    decision=logit.argmax(-1)==original[mapping].argmax(-1)
    return dict(install_error=float(error[0]),restore_error=float(error[mapping[0]]),
                per_cell_error=error.tolist(),native_effect=natural.tolist(),decisions=decision.tolist(),
                moved=tv(p-original.softmax(-1)).tolist(),closed=bool(decision.all() and error.max()<2))


def all_state(model,frame,native,order):
    index=torch.tensor(order,device=frame.tokens.device)
    transplanted=fork_cache(frame.cache,index,frame.tokens.device)
    if not torch.equal(frame.tokens[index,frame.prefix:],frame.tokens[:,frame.prefix:]):
        raise ValueError("A complete-state control changes the query token")
    restored=execute(model,ReplayPacket(frame.tokens,frame.prefix,transplanted))
    return outcome(restored,native,order)


def peel_case(model,tokenizer,row,recipe):
    rows,values,ids,regions,prompts=setup(tokenizer,row,recipe)
    p=torch.stack(prompts).to(model.device)
    frame,native,gap=load_state(model,p)
    layout=block_sites(model)
    groups={"B1":layout["B1"],
            **{f"P{k}":layout[f"P{k}B2"]+layout[f"P{k}B3"] for k in (1,2,3)},"B4":layout["B4"]}
    paths=family_spans(regions)
    mapping={"cot_and_answer_prefix":[2,3,0,1],"scratchpad_only":[2,3,0,1],"raw_with_op1":[1,0,3,2]}
    targets=[ids[values.index(expected(r,row["classification"]))] for r in rows]
    result=dict(reference=gap,class_stable=native.argmax(-1).tolist()==targets,whole={},paths={})
    if gap>=0.001:
        return result
    for name in ("cot_and_answer_prefix","raw_with_op1"):
        result["whole"][name]=all_state(model,frame,native,mapping[name])
    def run(name,parts,mutable):
        sites=[site for part in parts for site in groups[part]]
        trial=transplant(frame,frame.cache,sites,paths[name],mapping[name],mutable=mutable)
        return outcome(execute(model,trial),native,mapping[name])
    for name in paths:
        branch=run(name,tuple(groups),False)
        result["paths"][name]={"kv":branch}
        if name=="scratchpad_only":
            continue
        with_carry=run(name,tuple(groups),True)
        result["paths"][name]["kv_and_carried"]=with_carry
        if not(branch["closed"] or with_carry["closed"]) or max(branch["native_effect"])<10:
            continue
        mutable=not branch["closed"]
        remaining=list(groups)
        trials=[]
        while True:
            previous=remaining.copy()
            for component in previous:
                proposed=[p for p in remaining if p!=component]
                test=run(name,proposed,mutable)
                trials.append(dict(remove=component,keep=proposed,**test))
                if test["closed"]:
                    remaining=proposed
            if remaining==previous:
                break
        result["paths"][name].update(peel=trials,remaining=remaining,carried=mutable)
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model,tokenizer=load_runner()
    float32_arithmetic(model)
    with budget(model,3):
        restoration_controls(model,tokenizer,args.out.parent)
        panel=list(native_panel(model,tokenizer,args.out))
        archive_diagnostic(model,tokenizer,args.out)
        records=cohorts(model,tokenizer,args.out,panel)
        # Keep every stable recovery, plus four distinct design replicates of each dominant scratchpad regime.
        design=[]
        for label in OUTCOMES:
            stable=[q for q in records if q["classification"]==label and q["recipe"] is not None]
            design.extend(stable if label=="true_answer" else stable[:4])
        if not any(r["classification"]=="true_answer" for r in design):
            unstable=next((r for r in records if r["classification"]=="true_answer"),None)
            if unstable:
                design.append(dict(unstable,recipe=unstable["observations"][0]["recipe"],unstable_control=True))
        path=args.out/"peeling_design.jsonl"
        done={(r["family"],r["initial"],tuple(r["sequence"])) for r in line_records(path)}
        for r in design:
            key=(r["family"],r["initial"],tuple(r["sequence"]))
            if key in done:
                continue
            result=peel_case(model,tokenizer,r,r["recipe"])
            journal(path,dict(family=key[0],initial=key[1],sequence=key[2],classification=r["classification"],
                              recipe=r["recipe"],**result))
            print("Top-down restoration",key,r["classification"],result["class_stable"],
                  [(name,round(branch["kv"]["restore_error"],3),branch["kv"]["closed"])
                   for name,branch in result["paths"].items()],flush=True)
        summary={k:{"native":sum(r["classification"]==k for _,rs in panel for r in rs),
                    "screened":sum(r["classification"]==k for r in records),
                    "stable":sum(r["classification"]==k and r["recipe"] is not None for r in records)} for k in OUTCOMES}
        interventions=line_records(path)
        closure={}
        for label in OUTCOMES:
            tag="raw_with_op1" if label=="true_answer" else "cot_and_answer_prefix"
            selected=[v for v in interventions if v["classification"]==label and v["class_stable"] and tag in v["paths"]]
            closure[label]=dict(stable_audited=len(selected),
                full_kv=sum(v["paths"][tag]["kv"]["closed"] and min(v["paths"][tag]["kv"]["native_effect"])>=10 for v in selected),
                full_kv_with_carried=sum(v["paths"][tag]["kv_and_carried"]["closed"] and
                    min(v["paths"][tag]["kv"]["native_effect"])>=10 for v in selected),
                peeled=sum(len(v["paths"][tag].get("remaining",[0]*5))<5 for v in selected))
        ceiling=[max(r["per_cell_error"]) for result in interventions for r in result["whole"].values()]
        save(args.out/"peeling_summary.json",dict(panel=sum(len(rs) for _,rs in panel),behaviors=summary,design=len(design),
                                                  closure=closure,full_state_max_tv=max(ceiling,default=None)))
        print(summary,flush=True)


if __name__=="__main__":
    main()
