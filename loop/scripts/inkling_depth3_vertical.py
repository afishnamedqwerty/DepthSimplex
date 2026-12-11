"""Test answer-position cross-loop interchange with compositional arithmetic controls."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, journal, line_records, render
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import Edit, ReplayPacket, branch_snapshot, execute, new_snapshot
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget


PLAN = Path("results/inkling_block_arithmetic/block_plan.json")
RESTORE_SPANS = ("input", "op1")


def cases(tokenizer, x, *, alternate_op1=False):
    """Six matched prompts, with the two unedited reconvergent prompts reused in the last lanes."""
    routes = ((0,1),(1,2))
    final = 2*x+4
    novel = (4*x,x+6)
    if x%2==0:
        same_a=((x+2)//2,(1,2))
    elif alternate_op1:
        same_a=(x-2,(2,2))
    else:
        same_a=(x,(0,2))
    same = (same_a, (2*x-2,(0,1)))
    jobs = ((x,routes[0]),(x,routes[1]),*same,(x,(1,1)),(x,(0,2)))
    gold = [apply(b,apply(a,n)) for n,(a,b) in jobs]
    assert gold[:2] == [final,final] and tuple(gold[4:]) == novel
    assert [apply(ops[0],n) for n,ops in same] == [x+2,2*x]
    assert all(gold[i] != final for i in (2,3))
    values = list(dict.fromkeys(gold))
    rendered = [render(tokenizer,n,ops) for n,ops in jobs]
    tokens = [integer_slot(tokenizer,prompt,values) for prompt,_ in rendered]
    region = rendered[0][1]
    if any(s!=region or ids!=tokens[0][1] for (_,s),(_,ids) in zip(rendered,tokens,strict=True)):
        raise ValueError(f"Prompt coordinates differ on group {x}")
    return dict(x=x,tokens=[t for t,_ in tokens],ids=dict(zip(values,tokens[0][1],strict=True)),
                regions=region,gold=gold,novel=novel,final=final,same_opcode_controls=(same_a[1][0]==0,False))


def interfaces(blocks):
    writes = {k:(f"write:{k}",) for k in blocks}
    layers = {p:tuple(f"message:{p}:{l}" for l in range(12)) for p in (2,3)}
    specs = {"block1_reused":writes["B1"], "block1_to_first_pass":("entry:pass1",),
             "pass1_to_2":writes["P1B2"]+writes["P1B3"], "pass2_to_3":writes["P2B2"]+writes["P2B3"],
             "pass3_to_coda":writes["P3B2"]+writes["P3B3"], "coda_output_control":writes["B4"]}
    specs.update({k:v for k,v in writes.items() if k.startswith("P")})
    for p, keys in layers.items():
        specs[f"p{p}_all_messages"] = keys
        specs[f"p{p}_block2_messages"] = keys[:6]
        specs[f"p{p}_block3_messages"] = keys[6:]
        specs.update({key:(key,) for key in keys})
    return specs


def call(model, tokens, *, edits=None, stash=None, captures=None, snapshot=None, events=None, alternative=False,
         trace=False, differentiable=False):
    """Read and set the final row of native Layer and message outputs."""
    core = model.model.language_model
    cfg = core.config
    blocks = block_sites(model)
    writers = {sites[-1]:name for name,sites in blocks.items()}
    width = (tokens.tokens if isinstance(tokens,ReplayPacket) else tokens).shape[0]
    turns = defaultdict(int)
    router_turns = defaultdict(int)
    rosters = {}
    msg_calls = 0

    def apply_site(name, output):
        if stash is not None:
            stash[name] = output[:,-1].clone()
        if edits and name in edits:
            modified = output.clone()
            for lane,payload in edits[name].items():
                modified[lane,-1] = payload.to(output)
            return modified
        return output

    def site_for(physical, turn):
        return physical if turn == 0 else cfg.num_hidden_layers + (turn-1)*12+physical-cfg.loop_layer_index_start

    def writer(physical):
        def capture(_module, _args, output):
            turn = turns[physical]
            turns[physical] += 1
            return apply_site(f"write:{writers[site_for(physical,turn)]}",output)
        return capture

    def message(_module,args,output):
        nonlocal msg_calls
        p, within = divmod(msg_calls,12)
        msg_calls += 1
        if args[2] != within or output.ndim != 4 or output.shape[2] != 4:
            raise ValueError("Unexpected Q/K/V/MoE message layout")
        return apply_site(f"message:{p+2}:{within}",output)

    def first_pass(_module,args,kwargs):
        if kwargs.get("cache_offset",0)==0:
            return (apply_site("entry:pass1",args[0]),*args[1:]), kwargs
        return None

    def router(physical):
        def inspect(module,_args,output):
            turn = router_turns[physical]
            router_turns[physical] += 1
            selected = output[2].reshape(width,-1,module.top_k)
            rosters[site_for(physical,turn)] = selected.sort(-1).values
        return inspect

    with ExitStack() as handles:
        for physical in (5,11,17,23):
            handles.callback(core.layers[physical].register_forward_hook(writer(physical)).remove)
        handles.callback(core.layers[cfg.loop_layer_index_start].register_forward_pre_hook(first_pass,with_kwargs=True).remove)
        handles.callback(core.message_input.register_forward_hook(message).remove)
        if trace:
            for physical,layer in enumerate(core.layers):
                handles.callback(layer.mlp.gate.register_forward_hook(router(physical)).remove)
        if differentiable:
            if not isinstance(tokens,ReplayPacket) or any((captures,snapshot,events,alternative,trace,stash)):
                raise ValueError("Differentiable replay requires an intact, uninstrumented prefix snapshot")
            cache=branch_snapshot(tokens.cache)
            logits=model(input_ids=tokens.tokens[:,tokens.prefix:],cache=cache,use_cache=True,
                         logits_to_keep=1).logits[:,-1].float()
        else:
            logits = execute(model,tokens,captures=captures,snapshot=snapshot,events=events,alternative=alternative)
    return logits, {site:values.cpu() for site,values in rosters.items()}


def changes(before,after):
    rows = {}
    for site,left in before.items():
        right = after[site]
        different = (left != right).any(-1)
        if bool(different.any()):
            rows[site] = [int(different[:,:-1].sum()),int(different[:,-1].sum())]
    return dict(before_receiver=sum(r[0] for r in rows.values()),at_receiver=sum(r[1] for r in rows.values()),sites=rows)


def capture_frame(model,tokens,region,*,trace=False,limit=0.001):
    cut = tokens.shape[-1]-1
    cache = new_snapshot(model.model.language_model.config)
    ws, kv = {}, [{} for _ in tokens]
    sources = {s:region[s] for s in RESTORE_SPANS}
    args = dict(stash=ws,captures={i:(sources,bank) for i,bank in enumerate(kv)},trace=trace)
    direct,routes = call(model,tokens,**args,snapshot=(cut,cache))
    packet = ReplayPacket(tokens,cut,cache)
    local = {}
    resumed, tail_routes = call(model,packet,stash=local,trace=trace)
    gap = float(tv(direct.softmax(-1)-resumed.softmax(-1)).max())
    state = max(float((local[k].float()-ws[k].float()).norm()/ws[k].float().norm().clamp_min(1e-6)) for k in ws)
    return dict(tokens=tokens,packet=packet,full=direct,tail=resumed,ws=ws,local=local,kv=kv,drift=gap,state=state,
                accepted=gap<limit and state<0.001,routes=routes,tail_routes=tail_routes)


def setting(keys,bank,pairs):
    return {key:{target:bank[key][donor] for target,donor in pairs} for key in keys}


def distribution(logit, case):
    p = logit.float().softmax(-1)
    return dict(choice=int(logit.argmax()), masses={str(k):float(p[v]) for k,v in case["ids"].items()})


def result(case, route, base, novel, invariant, restored, edit_base):
    answer = case["ids"][case["final"]]
    target = case["ids"][case["novel"][route]]
    p = base.softmax(-1)
    q = novel.softmax(-1)
    delta = float(100*(q[target]-p[target]))
    invariant_tv = float(tv(invariant.softmax(-1)-p))
    restoration_tv = float(tv(restored.softmax(-1)-p))
    edit_effect = float(tv(edit_base.softmax(-1)-p))
    return dict(novel_gain=delta, novel_answer=int(novel.argmax())==target, same_answer=int(invariant.argmax())==answer,
                same_tv=invariant_tv, restored_answer=int(restored.argmax())==answer, restoration_tv=restoration_tv,
                edit_effect=edit_effect, novel_distribution=distribution(novel,case),
                semantic=delta>=10 and int(novel.argmax())==target and int(invariant.argmax())==answer and invariant_tv<=5,
                restoration=int(restored.argmax())==answer and restoration_tv<=0.25*edit_effect)


def restoration_kv(model,case,interface,frame,pairs):
    blocks=block_sites(model)
    if "pass1_to_2"==interface or interface.startswith(("P1","p2_","message:2")):
        downstream=("P2B2","P2B3","P3B2","P3B3","B4")
    elif "pass2_to_3"==interface or interface.startswith(("P2","p3_","message:3")):
        downstream=("P3B2","P3B3","B4")
    else:
        downstream=("B4",)
    if interface.startswith("block1"):
        downstream=tuple(k for k in blocks if k!="B1")
    sites=tuple(site for k in downstream for site in blocks[k])
    region=case["regions"]
    return {target:tuple((Edit(sites,s,"final",frame["kv"][donor]),region) for s in RESTORE_SPANS) for target,donor in pairs}


def fp32_case(model,case,scope,*,restoration_diagnostic=False):
    t = case["tokens"]
    tokens = torch.stack([*t,t[0],t[1]]).to(model.device)
    frame = capture_frame(model,tokens,case["regions"])
    probs=frame["full"]
    ids=case["ids"]
    native=[int(v.argmax())==ids[answer] for v,answer in zip(probs[:6],case["gold"],strict=True)]
    armed=frame["packet"] if frame["accepted"] else tokens
    bank=frame["local"] if frame["accepted"] else frame["ws"]
    pairs=((0,1),(1,0),(6,2),(7,3),(4,0),(5,1))
    all_rows={}
    for name,keys in scope.items():
        z,_ = call(model,armed,edits=setting(keys,bank,pairs))
        effects=[result(case,i,probs[i],z[i],z[i+6],z[i+4],probs[i+4]) for i in (0,1)]
        if restoration_diagnostic or (all(native) and any(r["semantic"] for r in effects)):
            edits=setting(keys,frame["ws"],pairs)
            intact,_=call(model,tokens,edits=edits)
            combined,_=call(model,tokens,edits=edits,events=restoration_kv(model,case,name,frame,((4,0),(5,1))))
            kv_only,_=call(model,tokens,events=restoration_kv(model,case,name,frame,((4,0),(5,1))))
            for i,row in enumerate(effects):
                independent=result(case,i,probs[i],intact[i],intact[i+6],intact[i+4],probs[i+4])
                closure=max(float(tv(z[j].softmax(-1)-intact[j].softmax(-1))) for j in (i,i+4,i+6))
                extra=result(case,i,probs[i],intact[i],intact[i+6],combined[i+4],probs[i+4])
                row.update(independent=independent,reentry_tv=closure,kv_restoration_tv=extra["restoration_tv"],
                           kv_restored_answer=extra["restored_answer"],kv_restoration=extra["restoration"],
                           kv_only_tv=float(tv(kv_only[i+4].softmax(-1)-probs[i].softmax(-1))),
                           verified=row["semantic"] and independent["semantic"] and closure<0.001
                           and (independent["restoration"] or extra["restoration"]))
        all_rows[name]=effects
    return dict(x=case["x"],native=native,same_opcode_controls=case["same_opcode_controls"],drift=frame["drift"],
                state_drift=frame["state"],snapshot_used=frame["accepted"],answers=case["gold"],novel=case["novel"],effects=all_rows)


def restoration_controls(model,tokenizer,out):
    split=json.loads(PLAN.read_text())
    available=interfaces(block_sites(model))
    names=("block1_reused","pass1_to_2","pass2_to_3","pass3_to_coda","p2_all_messages","p3_all_messages")
    scope={name:available[name] for name in names}
    path=out/"vertical_restoration_diagnostic.jsonl"
    known={r["x"] for r in line_records(path)}
    for x in (4,*split["design"][:4]):
        if x in known:
            continue
        d=fp32_case(model,cases(tokenizer,x,alternate_op1=True),scope,restoration_diagnostic=True)
        journal(path,d)
        print("Vertical K/V bypass control",x,d["native"],flush=True)


def bf16_case(model,case,scope):
    frames=[capture_frame(model,t[None].to(model.device),case["regions"],trace=True,limit=0.05) for t in case["tokens"]]
    native=[int(f["full"][0].argmax())==case["ids"][a] for f,a in zip(frames,case["gold"],strict=True)]
    rows={}
    def splice(target,donor,keys,protected=False):
        a,b=frames[target],frames[donor]
        k="local" if protected else "ws"
        state={name:{0:b[k][name][0]} for name in keys}
        changed,route=call(model,a["packet"] if protected else a["tokens"],edits=state,trace=True)
        return changed[0],changes(a["tail_routes"] if protected else a["routes"],route)
    for name,keys in scope.items():
        records=[]
        for i in (0,1):
            q,qroute=splice(i,1-i,keys)
            s,sroute=splice(i,2+i,keys)
            r,rroute=splice(i+4,i,keys)
            native_result=result(case,i,frames[i]["full"][0],q,s,r,frames[i+4]["full"][0])
            native_result.update(routing=dict(novel=qroute,same=sroute,restore=rroute))
            if all(frames[j]["accepted"] for j in (i,1-i,2+i,4+i)):
                q,qr=splice(i,1-i,keys,True)
                s,sr=splice(i,2+i,keys,True)
                r,rr=splice(i+4,i,keys,True)
                protected=result(case,i,frames[i]["tail"][0],q,s,r,frames[i+4]["tail"][0])
                native_result["protected"]=dict(**protected,routing=dict(novel=qr,same=sr,restore=rr))
            records.append(native_result)
        rows[name]=records
    return dict(x=case["x"],native=native,drifts=[f["drift"] for f in frames],accepted=[f["accepted"] for f in frames],effects=rows)


@contextmanager
def guarded_prefix(model,tape,*,capture=False):
    """Replay each factual prefix before the next layer and before the post-MoE convolution."""
    visits=defaultdict(int)
    def hook(physical,kind):
        def keep(_module,_args,output):
            key=(physical,kind,visits[physical,kind])
            visits[physical,kind]+=1
            if capture:
                tape[key]=output[:,:-1].clone()
                return output
            output=output.clone()
            output[:,:-1]=tape[key]
            return output
        return keep
    with ExitStack() as stack:
        for i,layer in enumerate(model.model.language_model.layers):
            stack.callback(layer.mlp.register_forward_hook(hook(i,"mlp")).remove)
            stack.callback(layer.register_forward_hook(hook(i,"layer")).remove)
        yield


def guarded_bf16_case(model,case,scope):
    frames=[]
    for tokens in case["tokens"]:
        tokens=tokens[None].to(model.device)
        tape,bank={},{}
        with guarded_prefix(model,tape,capture=True):
            z,r=call(model,tokens,stash=bank,trace=True)
        with guarded_prefix(model,tape):
            control,r_control=call(model,tokens,trace=True)
        frames.append(dict(tokens=tokens,tape=tape,bank=bank,z=z[0],routes=r,
                           control=float(tv(z[0].softmax(-1)-control[0].softmax(-1))),
                           control_routes=changes(r,r_control)))
    def edit(target,source,keys):
        a,b=frames[target],frames[source]
        with guarded_prefix(model,a["tape"]):
            z,r=call(model,a["tokens"],edits=setting(keys,b["bank"],((0,0),)),trace=True)
        return z[0],changes(a["routes"],r)
    audit={}
    for name,keys in scope.items():
        checks=[]
        for i in (0,1):
            q,qr=edit(i,1-i,keys)
            s,sr=edit(i,2+i,keys)
            r,rr=edit(i+4,i,keys)
            check=result(case,i,frames[i]["z"],q,s,r,frames[i+4]["z"])
            checks.append(dict(**check,routing=dict(novel=qr,same=sr,restore=rr)))
        audit[name]=checks
    return dict(x=case["x"],native=[int(f["z"].argmax())==case["ids"][a] for f,a in zip(frames,case["gold"],strict=True)],
                no_op_tv=[f["control"] for f in frames],no_op_routes=[f["control_routes"] for f in frames],effects=audit)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--precision",choices=("fp32","bf16"),required=True)
    parser.add_argument("--prefix-replay",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    split=json.loads(PLAN.read_text())
    model,tokenizer=load_runner()
    with budget(model,3):
        scope=interfaces(block_sites(model))
        if args.prefix_replay:
            if args.precision!="bf16":
                raise ValueError("The guarded replay is a standalone BF16 control")
            names=("pass1_to_2","pass2_to_3","pass3_to_coda")
            guard={n:scope[n] for n in names}
            for x in (4,104):
                result_row=guarded_bf16_case(model,cases(tokenizer,x),guard)
                journal(args.out/"guarded_bf16_diagnostic.jsonl",result_row)
                print("Guarded BF16",x,result_row["native"],flush=True)
            return
        if args.precision=="fp32":
            float32_arithmetic(model)
            path=args.out/"vertical_design_fp32.jsonl"
            runner=fp32_case
            groups=split["design"][:4]
        else:
            path=args.out/"vertical_design_bf16.jsonl"
            runner=bf16_case
            groups=split["design"][:4]
            fp=line_records(args.out/"vertical_design_fp32.jsonl")
            best=max(scope,key=lambda k:sum(max(0,r["novel_gain"]) for d in fp for r in d["effects"][k]))
            names={"block1_reused","pass1_to_2","pass2_to_3","pass3_to_coda","coda_output_control",best}
            names.update(k for d in fp for k,rows in d["effects"].items() if any(r.get("verified") for r in rows))
            scope={k:v for k,v in scope.items() if k in names}
        prior=line_records(path)
        done={r["x"] for r in prior}
        for x in groups:
            if x in done:
                continue
            measured=runner(model,cases(tokenizer,x),scope)
            journal(path,measured)
            prior.append(measured)
            print(args.precision,x,measured["native"],[(k,sum(r["semantic"] for r in rows)) for k,rows in measured["effects"].items()
                  if any(r["semantic"] for r in rows)],flush=True)
        if args.precision=="fp32":
            active={k:v for k,v in scope.items() if any(all(d["native"]) and any(r.get("verified") for r in d["effects"][k]) for d in prior)}
        else:
            active={k:v for k,v in scope.items() if any(all(d["native"]) and any(r["semantic"] and r["restoration"]
                    and r["routing"]["novel"]["before_receiver"]==0 for r in d["effects"][k]) for d in prior)}
            for tag in list(active):
                if not any(any(r.get("verified") for r in d["effects"][tag]) for d in fp):
                    del active[tag]
        save(args.out/f"vertical_scope_{args.precision}.json",dict(active=active,design=groups,interfaces=list(scope)))
        if active:
            test_path=args.out/f"vertical_test_{args.precision}.jsonl"
            tested={r["x"] for r in line_records(test_path)}
            for x in split["test"]:
                if x in tested:
                    continue
                journal(test_path,runner(model,cases(tokenizer,x),active))
                print(args.precision,"vertical holdout",x,flush=True)


if __name__=="__main__":
    main()
