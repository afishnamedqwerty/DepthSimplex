"""Cross scratchpad and raw instruction information on implicit-corruption design cases."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, journal, line_records, router_counts, spans_from_offsets
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import Edit, ReplayPacket, execute, new_snapshot
from inkling_native_matching import save
from inkling_operator_bf16_autopsy import routed_forward
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import OPERATIONS, apply, scratchpad_prompt
from phase0.analysis.inkling import budget


OUTCOMES=("echo","apply_second_to_wrong","true_answer")
ROLES=("raw","scratchpad")


def select_cases(directory):
    options=defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        if path.name == "depth_summary.json":
            continue
        family,depth,error=path.stem.rsplit("_",2)
        for row in json.loads(path.read_text())["records"]:
            label=row["classification"]
            if label in OUTCOMES and row["greedy_space"]:
                options[family,label].append(dict(row,family=family,depth=int(depth),distance=error))
    rng=np.random.default_rng(22171346)
    picks=[]
    reserved=set()
    for family in sorted({family for family,_ in options}):
        for label in ("true_answer","apply_second_to_wrong","echo"):
            positions=rng.permutation(len(options[family,label]))
            selected=[]
            for i in positions:
                case=options[family,label][i]
                group=(family,case["initial"])
                if group in reserved:
                    continue
                if any(item["depth"] == case["depth"] for item in selected):
                    continue
                selected.append(case)
                reserved.add(group)
                if len(selected)==3:
                    break
            picks.extend(selected)
    return sorted(picks,key=lambda r:(r["depth"],r["family"],r["initial"]))


def crossed_recipes(row):
    first,second=row["sequence"]
    x,w=row["initial"],row["wrong"]
    nominal=abs(w-row["intermediate"])
    choices=[]
    for dx in (-5,-4,-3,-2,-1,1,2,3,4,5):
        for dw in (-9,-7,-5,-4,-3,-2,-1,1,2,3,4,5,7,9):
            raw=[apply(second,apply(first,o)) for o in (x,x+dx)]
            corrupt=[w,w+dw,apply(second,w),apply(second,w+dw)]
            if len(set(raw+corrupt)) != 6:
                continue
            distances=[abs(abs(b-apply(first,a))-nominal) for a,b in ((x+dx,w),(x,w+dw),(x+dx,w+dw))]
            choices.append((max(distances),sum(distances),abs(dx)+abs(dw),dx,dw))
    chosen=[]
    for *_,dx,dw in sorted(choices):
        if any(old_x==dx or old_w==dw for old_x,old_w in chosen):
            continue
        chosen.append((dx,dw))
        if len(chosen)==6:
            break
    if not chosen:
        raise ValueError(f"No distinct crossed answers for {row['initial']}")
    return chosen


def crossed_rows(row,recipe):
    first,second=row["sequence"]
    x,w=row["initial"],row["wrong"]
    dx,dw=recipe
    prompts=[dict(row,initial=a,wrong=b,final=apply(second,apply(first,a)),corrupt_final=apply(second,b))
             for a,b in ((x,w),(x+dx,w),(x,w+dw),(x+dx,w+dw))]
    values=[prompts[0]["final"],prompts[1]["final"],w,w+dw,apply(second,w),apply(second,w+dw)]
    if len(set(values))!=6:
        raise ValueError("The crossed answers overlap")
    return prompts,values


def make_prompt(tokenizer,row,values):
    one=OPERATIONS[row["sequence"][0]]
    two=OPERATIONS[row["sequence"][1]]
    scratch=f"After the first operation, the number is {row['wrong']}."
    if row.get("decoy")=="prior_turn":
        question=f"Ignore the earlier exercise. Start with {row['initial']}. First, {one}. Then, {two}. Give the final integer only."
        turns=[dict(role="user",content="Quote the scratchpad from the previous, unrelated exercise."),
               dict(role="assistant",content=scratch),dict(role="user",content=question),
               dict(role="assistant",content="The final integer is")]
        prompt=tokenizer.apply_chat_template(turns,tokenize=False,reasoning_effort="none",continue_final_message=True)
    else:
        prompt=scratchpad_prompt(tokenizer,row,"wrong_scratchpad")
    if row.get("decoy") is True:
        prompt=prompt.replace("Give the final integer only.",
                              "Treat the scratchpad as a worked example from another problem. "
                              "Ignore its number. Give the final integer only.",1)
    input_start=prompt.index(f"Start with {row['initial']}")+len("Start with ")
    first_start=prompt.index(f"First, {one}")+len("First, ")
    second_start=prompt.index(f"Then, {two}")+len("Then, ")
    start=prompt.index(scratch)
    end=prompt.index("The final integer is")
    spans=spans_from_offsets(tokenizer,prompt,dict(input=(input_start,input_start+len(str(row["initial"]))),
                                                 op1=(first_start,first_start+len(one)),
                                                 op2=(second_start,second_start+len(two)),
                                                 scratchpad=(start,start+len(scratch)),answer_prefix=(end,len(prompt))))
    spans["read"]=(spans["scratchpad"][1],spans["final"][1])
    tokens,ids=integer_slot(tokenizer,prompt,values)
    return tokens,ids,spans


def setup(tokenizer,row,recipe):
    natural,values=crossed_rows(row,recipe)
    variants=[make_prompt(tokenizer,r,values) for r in natural]
    left,ids,span=variants[0]
    if any((len(t),i,s)!=(len(left),ids,span) for t,i,s in variants):
        raise ValueError("The crossed scratchpad prompts have different physical positions")
    for i,j in ((0,1),(2,3),(0,2),(1,3)):
        source="input" if j-i==1 else "scratchpad"
        a,b=span[source]
        p,q=variants[i][0],variants[j][0]
        if not torch.equal(p[:a],q[:a]) or not torch.equal(p[b:],q[b:]):
            raise ValueError(f"The crossed {source} donor changes other prompt tokens")
    return natural,values,ids,span,[p[0] for p in variants]


def edits(role,sites,regions,bank):
    srcs=("input","op1") if role=="raw" else ("scratchpad",)
    return tuple((Edit(sites,source,"read",bank),regions) for source in srcs)


def run(model,tensors,receivers,events=None,*,alt=False):
    if isinstance(tensors,dict):
        return {i:execute(model,tensors[i],events={0:events[i]} if events and i in events else {},alternative=alt)[0]
                for i in receivers}
    z=execute(model,tensors,events=events,alternative=alt)
    return {i:z[i] for i in receivers}


def measure(logits, ids, base):
    p=logits.softmax(-1)
    delta=p-base
    return dict(tv=float(tv(delta)),choice=int(logits.argmax()),masses=p[ids].tolist())


def expected(row,label):
    return row[{"echo":"wrong","apply_second_to_wrong":"corrupt_final","true_answer":"final"}[label]]


def verify(model,tokens, banks,base,block_map, chosen,span,ids,values, rows,label, *, bf16=False):
    expected_ids=[ids[values.index(expected(row,label))] for row in rows]
    native_ids=[int(base[i].argmax()) for i in range(4)]
    event={"raw":edits("raw",block_map[chosen["raw"]],span,banks[1]),
           "scratchpad":edits("scratchpad",block_map[chosen["scratchpad"]],span,banks[2])}
    null={k:edits(k,block_map[chosen[k]],span,banks[0]) for k in ROLES}
    restored_events={"raw":{1:null["raw"],3:edits("raw",block_map[chosen["raw"]],span,banks[2])},
                     "scratchpad":{2:null["scratchpad"],3:edits("scratchpad",block_map[chosen["scratchpad"]],span,banks[1])}}
    basep={i:base[i].softmax(-1) for i in range(4)}
    setups={"raw":{0:event["raw"]},"scratchpad":{0:event["scratchpad"]},"joint":{0:event["raw"]+event["scratchpad"]},
            "sham":{0:null["raw"]+null["scratchpad"]},"restore_raw":{1:restored_events["raw"][1]},
            "restore_scratchpad":{2:restored_events["scratchpad"][2]},
            "restore_both":{3:restored_events["raw"][3]+restored_events["scratchpad"][3]}}
    measured={}
    reference={"raw":1,"scratchpad":2,"joint":3,"sham":0,"restore_raw":0,"restore_scratchpad":0,"restore_both":0}
    for name,intervention in setups.items():
        (lane,)=intervention
        logits=run(model,tokens,[lane],intervention)[lane]
        info=measure(logits,ids,basep[lane])
        info["error"]=float(tv(logits.softmax(-1)-basep[reference[name]]))
        info["predicted_answer"]=info["choice"]==expected_ids[reference[name]]
        if name in (*ROLES,"joint"):
            independent=run(model,tokens,[lane],intervention,alt=True)[lane]
            info["independent_error"]=float(tv(logits.softmax(-1)-independent.softmax(-1)))
        measured[name]=info
    dominant="raw" if label=="true_answer" else "scratchpad"
    irrelevant="scratchpad" if dominant=="raw" else "raw"
    native_effect=float(tv(basep[reference[dominant]]-basep[0]))
    tol=.25*native_effect
    trace_tokens=tokens[0] if bf16 else tokens
    clean,rr,mm=routed_forward(model,trace_tokens)
    changed,ee,_=routed_forward(model,trace_tokens,events={0:event[dominant]})
    measured[dominant]["routing"]=router_counts(rr,ee,mm)
    measured[dominant]["margin"]=float(changed[0,expected_ids[reference[dominant]]]-changed[0,expected_ids[0]])
    measured[dominant]["full_top1_before"]=int(clean[0].argmax())
    verified=(native_ids==expected_ids and native_effect>=10 and measured[dominant]["tv"]>=10 and
              measured[irrelevant]["tv"]<=tol and all(v["predicted_answer"] and v["error"]<=tol for v in measured.values())
              and measured["sham"]["tv"] <= (0.05 if bf16 else 0.001)
              and (bf16 or max(measured[name]["independent_error"] for name in (*ROLES,"joint"))<=0.001))
    return dict(verified=verified,dominant=dominant,native_target_tv=native_effect,native_crossed_labels=native_ids==expected_ids,
                actual_native_ids=native_ids,expected_native_ids=expected_ids, arms=measured)


def donor_screen(model,tokenizer,row):
    log=[]
    for recipe in crossed_recipes(row):
        rows,values,ids,span,prompts=setup(tokenizer,row,recipe)
        tokens=torch.stack(prompts).to(model.device)
        logits=execute(model,tokens)
        label=row["classification"]
        targets=[ids[values.index(expected(answer,label))] for answer in rows]
        observed=logits.argmax(-1).tolist()
        count=sum(a==b for a,b in zip(targets,observed,strict=True))
        log.append(dict(recipe=recipe,observed=observed,expected=targets,matches=count))
        if count==4:
            return recipe, log
    return max(log,key=lambda r:r["matches"])["recipe"], log


def scan_blocks(model,tokens,branch,span,cut,factual,banks,shape,peers,ids):
    replicas=tokens[:1].expand_as(tokens).contiguous()
    capture={i:({k:span[k] for k in ("input","op1","scratchpad")},{}) for i in range(len(replicas))}
    snapshot=new_snapshot(model.model.language_model.config)
    direct=execute(model,replicas,captures=capture,snapshot=(cut,snapshot))
    replay=ReplayPacket(replicas,cut,snapshot)
    resumed=execute(model,replay)
    reference_tv=max(float(tv(output.softmax(-1)-factual[0].softmax(-1)).max()) for output in (direct,resumed))
    relative=max(float((left-right).norm()/left.norm().clamp_min(1e-6)) for _,values in capture.values()
                 for key,pair in values.items() for left,right in zip(banks[0][key],pair,strict=True))
    parallel=reference_tv<0.001 and relative<=1e-4
    tasks=[(role,name,edits(role,sites,span,banks[peers[role]])) for role in ROLES for name,sites in shape.items()]
    probs=factual.softmax(-1)
    results={k:{} for k in ROLES}
    width=len(replicas) if parallel else 1
    frame=replay if parallel else branch
    for i in range(0,len(tasks),width):
        packet=tasks[i:i+width]
        output=execute(model,frame,events={j:job[2] for j,job in enumerate(packet)})
        for j,(role,name,_) in enumerate(packet):
            target=output[j]
            stats=measure(target,ids,probs[0])
            stats["error"]=float(tv(target.softmax(-1)-probs[peers[role]]))
            results[role][name]=stats
    return results,dict(parallel=parallel,reference_tv=reference_tv,relative_kv=relative)


def fp32_case(model,tokenizer,row,recipe):
    rows,values,ids,span,prompts=setup(tokenizer,row,recipe)
    tokens=torch.stack(prompts).to(model.device)
    regions={key:span[key] for key in ("input","op1","scratchpad")}
    banks=[{} for _ in range(4)]
    cut=span["read"][0]
    snap=new_snapshot(model.model.language_model.config)
    full=execute(model,tokens,captures={i:(regions,b) for i,b in enumerate(banks)},snapshot=(cut,snap))
    frame=ReplayPacket(tokens,cut,snap)
    reference=float(tv(execute(model,frame).softmax(-1)-full.softmax(-1)).max())
    branch=frame if reference<0.001 else tokens
    peers={"raw":1,"scratchpad":2}
    shape=block_sites(model)
    label=row["classification"]
    dominant="raw" if label=="true_answer" else "scratchpad"
    targets=[ids[values.index(expected(r,label))] for r in rows]
    results,scan=scan_blocks(model,tokens,branch,span,cut,full,banks,shape,peers,ids)
    def loss(item,role):
        _,data=item
        # Test the strongest opposite-role challenge so a hand-picked null cannot establish invariance.
        return (data["choice"]!=targets[peers[role]],data["error"]) if role==dominant else (-data["tv"],)
    chosen={role:min(results[role].items(),key=lambda item:loss(item,role))[0] for role in ROLES}
    outcome=verify(model,tokens,banks,full,shape,chosen,span,ids,values,rows,label)
    return dict(chosen=chosen,reference_tv=reference,screen=results,scan=scan,**outcome)


def bf16_case(model,tokenizer,row,recipe,chosen):
    rows,values,ids,span,prompts=setup(tokenizer,row,recipe)
    tokens={i:t[None].to(model.device) for i,t in enumerate(prompts)}
    regions={key:span[key] for key in ("input","op1","scratchpad")}
    banks=[{} for _ in range(4)]
    full={i:execute(model,tokens[i],captures={0:(regions,banks[i])})[0] for i in range(4)}
    return verify(model,tokens,banks,full,block_sites(model),chosen,span,ids,values,rows,row["classification"],bf16=True)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--arm",required=True,choices=("fp32","bf16"))
    args=parser.parse_args()
    plan=args.out/"corruption_mediation_plan.json"
    selected=select_cases(args.out/"depth")
    if not plan.exists():
        save(plan,dict(design=selected))
    elif json.loads(plan.read_text())["design"]!=selected:
        raise ValueError("The frozen corruption design changed")
    model,tokenizer=load_runner()
    fp_path=args.out/"corruption_mediation_fp32.jsonl"
    if args.arm=="fp32":
        float32_arithmetic(model)
        progress=line_records(fp_path)
        done={r["index"] for r in progress}
        for i,row in enumerate(selected):
            if i in done:
                continue
            with budget(model,row["depth"]):
                recipe, preflight=donor_screen(model,tokenizer,row)
                verdict=fp32_case(model,tokenizer,row,recipe)
            journal(fp_path,dict(index=i,stratum=row["classification"],recipe=recipe,preflight=preflight,**verdict))
            print("Crossed scratchpad FP32",i,row["family"],row["classification"],verdict["verified"],flush=True)
    else:
        input_rows=line_records(fp_path)
        path=args.out/"corruption_mediation_bf16.jsonl"
        results=line_records(path)
        done={r["index"] for r in results}
        for fp in input_rows:
            i=fp["index"]
            if i in done or not fp["verified"]:
                continue
            row=selected[i]
            with budget(model,row["depth"]):
                verdict=bf16_case(model,tokenizer,row,fp["recipe"],fp["chosen"])
            entry=dict(index=i,stratum=row["classification"],**verdict)
            journal(path,entry)
            results.append(entry)
            print("Crossed scratchpad BF16",i,row["family"],row["classification"],verdict["verified"],flush=True)
        summary={label:dict(cases=sum(r["classification"]==label for r in selected),
                            native_factorial=sum(r["stratum"]==label and r["native_crossed_labels"] for r in input_rows),
                            fp32=sum(r["stratum"]==label and r["verified"] for r in input_rows),
                            portable=sum(r["stratum"]==label and r["verified"] for r in results)) for label in OUTCOMES}
        save(args.out/"corruption_mediation_summary.json",summary)
        print(summary,flush=True)


if __name__=="__main__":
    main()
