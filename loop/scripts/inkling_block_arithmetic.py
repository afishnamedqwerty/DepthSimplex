"""Run a prospective six-layer block/span audit of censored reconvergent arithmetic."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import Edit, ReplayPacket, execute, new_snapshot, passes, score, standardized, train_ranker
from inkling_native_matching import save
from inkling_operator_bf16_autopsy import routed_forward, switches
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget

OPS = ("increase by 2", "multiply by 2", "increase by 4")
SPANS = ("input", "op1", "op2", "answer_prefix")
WINDOWS = ("op2", "answer_prefix")
METHODS = ("attention", "projection", "gate_router", "recency", "block_mattr_style", "rank_fusion", "random")
REFERENCE_TV = 0.001


@dataclass(frozen=True)
class Case:
    initial: int
    route: int
    tokens: torch.Tensor
    donor: torch.Tensor
    twin: torch.Tensor
    regions: dict
    ids: list
    answers: tuple


def spans_from_offsets(tokenizer, rendered, literals):
    tokens = tokenizer(rendered + " ", add_special_tokens=False, return_offsets_mapping=True)
    spans = {}
    for name, (start, stop) in literals.items():
        indices = [i for i, (a, b) in enumerate(tokens["offset_mapping"]) if a < stop and b > start]
        if not indices or indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"Noncontiguous {name} span")
        spans[name] = (indices[0], indices[-1] + 1)
    spans["final"] = (len(tokens["input_ids"]) - 1, len(tokens["input_ids"]))
    if any(end > spans["final"][0] for key, (_, end) in spans.items() if key != "final"):
        raise ValueError("A semantic span overlaps the final read")
    return spans


def render(tokenizer, initial, ops, scratch=None):
    first, second = (OPS[i] for i in ops)
    prefix = f"Start with {initial}. First, "
    between = ". Then, "
    question = prefix + first + between + second + ". Give the final integer only."
    assistant = dict(role="assistant", content="The final integer is")
    if scratch is not None:
        assistant["reasoning_content"] = f"After the first operation, the number is {scratch}."
    rendered = tokenizer.apply_chat_template([dict(role="user", content=question), assistant], tokenize=False,
                                             reasoning_effort="none", continue_final_message=True)
    start = rendered.index(question)
    input_start = start + len("Start with ")
    op1_start = start + len(prefix)
    op2_start = op1_start + len(first + between)
    answer_start = rendered.rindex(assistant["content"])
    parts = dict(input=(input_start, input_start + len(str(initial))),
                 op1=(op1_start, op1_start + len(first)), op2=(op2_start, op2_start + len(second)),
                 answer_prefix=(answer_start, len(rendered)))
    if scratch is not None:
        scratch_start = rendered.index(assistant["reasoning_content"])
        parts["scratchpad"] = (scratch_start, scratch_start + len(assistant["reasoning_content"]))
    return rendered, spans_from_offsets(tokenizer, rendered, parts)


def case_for(tokenizer, initial, route):
    first, second = ((0, 1), (1, 2))[route]
    middle = apply(first, initial)
    alternate = apply(1-first, initial)
    answers = (apply(second, middle), apply(second, alternate))
    if middle == alternate or answers[0] == answers[1]:
        raise ValueError("A counterfactual answer collides with the clean answer")
    options = ((first, second), (1-first, second), ((1, 2), (0, 1))[route])
    rendered = [render(tokenizer, initial, ops) for ops in options]
    tokens = [integer_slot(tokenizer, prompt, answers) for prompt, _ in rendered]
    regions = rendered[0][1]
    if any(spans != regions or ids != tokens[0][1] for (_, spans), (_, ids) in zip(rendered, tokens, strict=True)):
        raise ValueError("The matched operator prompts have different token positions")
    factual, donor, twin = (t for t, _ in tokens)
    start, end = regions["op1"]
    if not torch.equal(factual[:start], donor[:start]) or not torch.equal(factual[end:], donor[end:]):
        raise ValueError("The fixed-step-2 donor changes tokens outside operator 1")
    return Case(initial, route, factual, donor, twin, regions, tokens[0][1], answers)


def block_sites(model):
    cfg = model.model.language_model.config
    start, end, n = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.num_hidden_layers
    sites = {"B1": tuple(range(start))}
    for loop in range(cfg.loop_num_passes):
        left = start if loop == 0 else n + (loop-1)*(end-start)
        for block in (2, 3):
            p = left + (block-2)*6
            sites[f"P{loop+1}B{block}"] = tuple(range(p, p+6))
    sites["B4"] = tuple(range(end,n))
    if any(len(site) != 6 for site in sites.values()):
        raise ValueError("The checkpoint does not have the expected six-layer block lattice")
    return sites


def probabilities(logits, lane, case):
    return logits[lane, case.ids].softmax(-1)


def base_packet(model, cases):
    tokens = torch.stack([t for case in cases for t in (case.tokens, case.donor)]).to(model.device)
    regions = [{k:v for k,v in c.regions.items() if k != "final"} for c in cases]
    banks = [{} for _ in range(len(tokens))]
    captures = {i: (regions[i//2], bank) for i, bank in enumerate(banks)}
    cut = min(case.regions["op2"][0] for case in cases)
    snapshot = new_snapshot(model.model.language_model.config)
    intact = execute(model, tokens, captures=captures, snapshot=(cut,snapshot))
    packet = ReplayPacket(tokens, cut, snapshot)
    branch_logits = execute(model, packet)
    discrepancy = float(tv(branch_logits.softmax(-1)-intact.softmax(-1)).max())
    branch = packet if discrepancy < REFERENCE_TV else tokens
    return tokens, branch, intact, banks, discrepancy


def hook_for(case, sites, source, receiver, bank):
    return Edit(sites, source, receiver, bank), case.regions


def scripted_candidates(blocks):
    return [(b, s, "final") for s in SPANS for b in blocks] + [(b,"op1",w) for w in WINDOWS for b in blocks]


def telemetry(model, branch, cases, blocks, source, receiver):
    collected = [{} for _ in cases]
    hooks = {}
    for i, case in enumerate(cases):
        direction = (model.lm_head.weight[case.ids[1]] - model.lm_head.weight[case.ids[0]]).float()
        direction /= direction.norm().clamp_min(1e-8)
        hooks[2*i] = (case.regions[receiver],case.regions[source],direction,collected[i])
    execute(model, branch, telemetry=hooks, router_probe=True)
    out = []
    for case, observed in zip(cases, collected, strict=True):
        features = {}
        for j, (name, sites) in enumerate(blocks.items()):
            values = np.asarray([observed[s] for s in sites])
            leverage = np.log1p(values[:, 2]*100) + np.log1p(values[:, 4])
            proximity = case.regions[source][1] + j / len(blocks)
            features[name,source,receiver] = [float(values[:,0].mean()), float(values[:,1].mean()),
                                               float(leverage.mean()), proximity]
        out.append(features)
    return out


def screen(model, branch, base, banks, cases, blocks, choices):
    results = [{} for _ in cases]
    for j in range(max(map(len, choices), default=0)):
        pending = [(i, candidates[j]) for i, candidates in enumerate(choices) if j < len(candidates)]
        edits = {}
        for i,(b,source,receiver) in pending:
            read = [(site,source) for site in blocks[b]]
            if any(not torch.equal(left,right) for key in read
                   for left,right in zip(banks[2*i][key],banks[2*i+1][key],strict=True)):
                edits[i*2]=hook_for(cases[i],blocks[b],source,receiver,banks[2*i+1])
        z = execute(model, branch, events=edits) if edits else base
        for i, key in pending:
            case, lane = cases[i], 2*i
            clean = probabilities(base,lane,case)
            reference = probabilities(base,lane+1,case) - clean
            delta=probabilities(z,lane,case)-clean if lane in edits else torch.zeros_like(clean)
            results[i][key] = score(delta, reference)
    return results


def line_records(path):
    return list(map(json.loads,path.read_text().splitlines())) if path.exists() else []


def journal(path, data):
    with path.open("a",buffering=1) as file:
        print(json.dumps(data), file=file, flush=True)


def key_for(choice):
    return ":".join(choice)


def design_summary(rows, blocks):
    ranking = {}
    for window in WINDOWS:
        def largest(row, source, receiver):
            values = [row["effects"][key_for((b,source,receiver))] for b in blocks]
            return max((v["tv"] for v in values if v["cosine"] >= 0.7),default=0)
        early = [largest(r,"op1",window) for r in rows if r["eligible"]]
        late = [largest(r,window,"final") for r in rows if r["eligible"]]
        values = [min(a,b) for a,b in zip(early,late,strict=True)]
        ranking[window] = dict(both=sum(x >= 10 for x in values), average=float(np.mean(values)) if values else 0)
    window = max(WINDOWS, key=lambda w: (ranking[w]["both"],ranking[w]["average"]))
    fitted = {}
    for stage, source, receiver in (("early","op1",window),("late",window,"final"),("direct",None,"final")):
        records=[]
        for row in rows:
            selected = [key for key in row["features"] if key.split(":")[-1] == receiver
                        and (source is None or key.split(":")[1] == source)]
            x = [row["features"][key] for key in selected]
            y = [row["effects"][key]["tv"]*row["effects"][key]["cosine"]/100 for key in selected]
            records.append((torch.tensor(standardized(x),dtype=torch.float32),torch.tensor(y,dtype=torch.float32)))
        with torch.enable_grad():
            fitted[stage] = train_ranker(records).tolist()
    return dict(window=window, design_scores=ranking, weights=fitted)


def nominate(case, choices, values, weights, stage):
    x = np.asarray([values[c] for c in choices])
    learned = standardized(x) @ np.asarray(weights)
    ranks = np.argsort(np.argsort(-np.column_stack([x[:,:3],learned.T]),axis=0,kind="stable"),axis=0,kind="stable")
    fused = (1/(10+ranks)).sum(1)
    scores = [*x.T, learned, fused]
    result = {m:choices[int(np.argmax(v))] for m,v in zip(METHODS,scores,strict=False)}
    rng = np.random.default_rng(2101 + case.initial*43 + case.route*7 + sum(map(ord,stage)))
    result["random"] = choices[int(rng.integers(len(choices)))]
    unflagged = sorted(set(choices)-set(result.values()))
    if unflagged:
        result["unflagged"] = unflagged[int(rng.integers(len(unflagged)))]
    return result


def router_counts(before, after, margins):
    change = switches(before,after,margins)
    return {"decisions":change["changed_decisions"], "experts":change["replaced_experts"],
            "first":next(iter(change["changes"]),None)}


def closure(model, tokens, lane, case, paired_case, base, banks, blocks, early, late):
    before, natural, margins = routed_forward(model,tokens)
    factual = probabilities(before,lane,case)
    reference = probabilities(before,lane+1,case)-factual
    b0,source,window = early
    b1,_,end = late
    actual = {}
    e = hook_for(case,blocks[b0],source,window,banks[lane+1])
    install = {lane:e}
    came, rr, _ = routed_forward(model,tokens,events=install,captures={lane:({window:case.regions[window]},actual)})
    counter = {lane:hook_for(case,blocks[b1],window,end,banks[lane+1])}
    donor = execute(model,tokens,events=counter)
    introduced = {lane:hook_for(case,blocks[b1],window,end,actual)}
    mediated, med_routes, _ = routed_forward(model,tokens,events=introduced)
    restore = hook_for(case,blocks[b1],window,end,banks[lane])
    recovered, recovered_routes, _ = routed_forward(model,tokens,events={lane:(e,restore)})
    sham = execute(model,tokens,events={lane:hook_for(case,blocks[b0],source,window,banks[lane])})
    independent = execute(model,tokens,events=install,alternative=True)
    independent_med = execute(model,tokens,events=introduced,alternative=True)
    twin_lane = lane + (2 if case.route == 0 else -2)
    if not torch.equal(tokens[twin_lane].cpu(),case.twin):
        raise ValueError("The reconvergent control is missing from the packet")
    twin_edit = hook_for(case,blocks[b0],source,window,banks[twin_lane])
    twin_result = execute(model,tokens,events={lane:twin_edit})
    cross_receiver = twin_lane + 1
    cross_read = hook_for(paired_case,blocks[b1],window,end,actual)
    cross = execute(model,tokens,events={cross_receiver:cross_read})
    cross_clean = probabilities(before,cross_receiver,paired_case)
    cross_after = probabilities(cross,cross_receiver,paired_case)
    cross_tv = float(tv(cross_after-cross_clean))
    cross_transfer = int(cross_clean.argmax())==1 and int(cross_after.argmax())==0 and cross_tv>=10
    scores = {name:score(probabilities(z,lane,case)-factual,reference)
              for name,z in (("early",came),("late",donor),("mediated",mediated),("restored",recovered))}
    err = {"clean":float(tv(before[lane].softmax(-1)-base[lane].softmax(-1))),
           "sham":float(tv(sham[lane].softmax(-1)-before[lane].softmax(-1))),
           "independent_install":float(tv(came[lane].softmax(-1)-independent[lane].softmax(-1))),
           "independent_mediation":float(tv(mediated[lane].softmax(-1)-independent_med[lane].softmax(-1)))}
    tolerance = .25*scores["early"]["tv"]
    mediated_error = float(tv(probabilities(came,lane,case)-probabilities(mediated,lane,case)))
    twin_error = float(tv(probabilities(came,lane,case)-probabilities(twin_result,lane,case)))
    fresh = probabilities(mediated,lane,case)
    margin = float(fresh[1]-fresh[0])
    flip = int(factual.argmax())==0 and int(fresh.argmax())==1
    verified = (all(passes(scores[k]) for k in ("early","late","mediated")) and mediated_error <= tolerance
                and scores["restored"]["tv"] <= tolerance and max(err.values()) < REFERENCE_TV
                and twin_error <= tolerance and cross_transfer)
    return dict(scores=scores, verified=verified, numerical=err, mediated_error=mediated_error,
                twin_error=twin_error, cross_transfer=cross_transfer, cross_tv=cross_tv,
                margin=margin, decision=flip, routing=dict(early=router_counts(natural,rr,margins),
                                                          mediated=router_counts(natural,med_routes,margins),
                                                          restored=router_counts(natural,recovered_routes,margins)))


def packet_cases(tokenizer, initial):
    return [case_for(tokenizer,x,r) for x in initial for r in (0,1)]


def packet_features(model, branch, cases, blocks, candidates):
    sets = [dict() for _ in cases]
    for source, target in sorted({(s,t) for _,s,t in candidates}):
        features = telemetry(model,branch,cases,blocks,source,target)
        for out,new in zip(sets,features,strict=True):
            out.update(new)
    return sets


def native_qualified(base, case, i):
    lane = 2*i
    agree = (all(int(base[lane+j].argmax()) == case.ids[j] for j in (0,1))
             and int(base[2*(i^1)].argmax()) == case.ids[0])
    ref = probabilities(base,lane+1,case)-probabilities(base,lane,case)
    return agree and float(tv(ref)) >= 50


def packets(xs):
    return [xs[i:i+2] for i in range(0,len(xs),2)]


def fp32(model, tokenizer, split, out):
    blocks = block_sites(model)
    lattice = scripted_candidates(blocks)
    calibration_path = out/"block_design.jsonl"
    design = line_records(calibration_path)
    completed = {(r["initial"],r["route"]) for r in design}
    for xs in packets(split["design"]):
        if all((x,r) in completed for x in xs for r in (0,1)):
            continue
        cases = packet_cases(tokenizer,xs)
        _,branch,base,banks,drift = base_packet(model,cases)
        features = packet_features(model,branch,cases,blocks,lattice)
        outcomes = screen(model,branch,base,banks,cases,blocks,[lattice]*len(cases))
        for i, case in enumerate(cases):
            if (case.initial,case.route) in completed:
                continue
            row = dict(initial=case.initial, route=case.route, drift=drift, eligible=native_qualified(base,case,i),
                       features={key_for(k):v for k,v in features[i].items()},
                       effects={key_for(k):v for k,v in outcomes[i].items()})
            journal(calibration_path,row)
            design.append(row)
        print("Block-span design",len(design),"of",2*len(split["design"]),flush=True)
    plan_path=out/"frozen_block_rankers.json"
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
    else:
        plan=design_summary(design,blocks)
        save(plan_path,plan)
    print("Frozen block-span design",plan,flush=True)
    window=plan["window"]
    options={"early":[(b,"op1",window) for b in blocks],
             "late":[(b,window,"final") for b in blocks],
             "direct":[x for x in lattice if x[-1]=="final"]}
    commitments = out/"block_nominations.jsonl"
    committed = {(r["initial"],r["route"]):r for r in line_records(commitments)}
    effects_path = out/"block_effects.jsonl"
    effects = line_records(effects_path)
    completed = {(r["initial"],r["route"]) for r in effects}
    for xs in packets(split["test"]):
        if all((x,r) in completed for x in xs for r in (0,1)):
            continue
        cases = packet_cases(tokenizer,xs)
        tokens,branch,base,banks,drift = base_packet(model,cases)
        features = packet_features(model,branch,cases,blocks,[x for sub in options.values() for x in sub])
        ranks = []
        runs = []
        for i, case in enumerate(cases):
            rank = {stage:nominate(case,c,features[i],plan["weights"][stage],stage) for stage,c in options.items()}
            item = dict(initial=case.initial,route=case.route,nominations={st:{m:list(c) for m,c in r.items()} for st,r in rank.items()})
            prior=committed.get((case.initial,case.route))
            if prior is None:
                journal(commitments,item)
            elif prior != item:
                raise ValueError("A saved prospective nomination changed")
            ranks.append(rank)
            runs.append(sorted({x for r in rank.values() for x in r.values()}))
        measured = screen(model,branch,base,banks,cases,blocks,runs)
        for i, case in enumerate(cases):
            if (case.initial,case.route) in completed:
                continue
            eligible = native_qualified(base,case,i)
            per_method = {}
            tested = {}
            for method in METHODS:
                e,l = (ranks[i][stage][method] for stage in ("early","late"))
                if eligible and passes(measured[i][e]) and passes(measured[i][l]):
                    signature=key_for(e)+"|"+key_for(l)
                    if signature not in tested:
                        tested[signature]=closure(model,tokens,2*i,case,cases[i^1],base,banks,blocks,e,l)
                    per_method[method]=signature
            row=dict(initial=case.initial, route=case.route, drift=drift, eligible=eligible,
                     same_answer_target=case.answers[0], alternative=case.answers[1],
                     effects={key_for(k):v for k,v in measured[i].items()},
                     methods=per_method, closures=tested)
            journal(effects_path,row)
            effects.append(row)
        print("Block-span held out",len(effects),"of",2*len(split["test"]),flush=True)
    save(out/"block_fp32.json",dict(design=plan, all_sites=blocks, effects=effects))


def bf16(model, tokenizer, out):
    fp = json.loads((out/"block_fp32.json").read_text())
    path = out/"block_bf16.jsonl"
    records = line_records(path)
    done = {(r["initial"],r["route"],r["signature"]) for r in records}
    blocks = block_sites(model)
    for row in fp["effects"]:
        candidate = case_for(tokenizer,row["initial"],row["route"])
        for signature, baseline in row["closures"].items():
            label=(candidate.initial,candidate.route,signature)
            if not baseline["verified"] or label in done:
                continue
            paired_case=case_for(tokenizer,candidate.initial,1-candidate.route)
            answer = standalone_closure(model,blocks,candidate,paired_case,signature)
            record=dict(initial=label[0],route=label[1],signature=signature,methods=[m for m,s in row["methods"].items() if s==signature],
                        **answer)
            records.append(record)
            journal(path,record)
            print("Standalone arithmetic",label,answer["verified"],flush=True)
    summarize(fp,records,out)


def standalone_closure(model, blocks, case, paired_case, signature):
    first, second = (tuple(s.split(":")) for s in signature.split("|"))
    b0,source,window = first
    b1,_,end = second
    f,d = {},{}
    left,right = (v[None].to(model.device) for v in (case.tokens,case.donor))
    region = {name:case.regions[name] for name in (source,window)}
    factual, routes, margins = routed_forward(model,left,captures={0:(region,f)})
    target = execute(model,right,captures={0:(region,d)})
    original = probabilities(factual,0,case)
    reference=probabilities(target,0,case)-original
    edited={}
    relay=hook_for(case,blocks[b0],source,window,d)
    early,early_routes,_=routed_forward(model,left,events={0:relay},captures={0:({window:case.regions[window]},edited)})
    insert=hook_for(case,blocks[b1],window,end,edited)
    restored=hook_for(case,blocks[b1],window,end,f)
    late,late_routes,_=routed_forward(model,left,events={0:insert})
    restored_out=execute(model,left,events={0:(relay,restored)})
    sham=execute(model,left,events={0:hook_for(case,blocks[b0],source,window,f)})
    crossed = paired_case.donor[None].to(model.device)
    cross_read = hook_for(paired_case,blocks[b1],window,end,edited)
    cross_clean = probabilities(execute(model,crossed),0,paired_case)
    cross_after = probabilities(execute(model,crossed,events={0:cross_read}),0,paired_case)
    cross_tv = float(tv(cross_after-cross_clean))
    cross_transfer = int(cross_clean.argmax())==1 and int(cross_after.argmax())==0 and cross_tv>=10
    scores={name:score(probabilities(z,0,case)-original,reference)
            for name,z in (("early",early),("mediated",late),("restored",restored_out))}
    error=float(tv(probabilities(early,0,case)-probabilities(late,0,case)))
    null=float(tv(sham[0].softmax(-1)-factual[0].softmax(-1)))
    mediation=probabilities(late,0,case)
    decision=int(original.argmax())==0 and int(mediation.argmax())==1
    tolerance=.25*scores["early"]["tv"]
    verified=(passes(scores["early"]) and passes(scores["mediated"]) and scores["restored"]["tv"] <= tolerance
              and error <= tolerance and null <= 0.05 and decision and cross_transfer)
    return dict(verified=verified,scores=scores,no_op=null,decision=decision,mediated_error=error,
                answer_margin=float(mediation[1]-mediation[0]),cross_transfer=cross_transfer,cross_tv=cross_tv,
                routing=dict(early=router_counts(routes,early_routes,margins),mediated=router_counts(routes,late_routes,margins)))


def summarize(fp, records, out):
    groups=sorted({r["initial"] for r in fp["effects"]})
    found={role:{r["initial"] for r in records if r["verified"] and role in r["methods"]} for role in METHODS}
    portable={r["initial"] for r in records if r["verified"]}
    rng=np.random.default_rng(9281113)
    idx=rng.integers(len(groups),size=(5000,len(groups)))
    comparisons={}
    fused=np.array([float(x in found["rank_fusion"]) for x in groups])
    for name in ("random","attention","recency"):
        hits=np.array([float(x in found[name]) for x in groups])
        comparisons[name]=np.quantile((fused-hits)[idx].mean(1),[.025,.975]).tolist()
    result=dict(test_groups=len(groups), eligible_routes=sum(r["eligible"] for r in fp["effects"]),
                eligible_group_count=len({r["initial"] for r in fp["effects"] if r["eligible"]}),
                fp32_chain_groups=len({r["initial"] for r in fp["effects"] if any(v["verified"] for v in r["closures"].values())}),
                portable_chain_groups=len(portable), by_selector={m:len(gs) for m,gs in found.items()},
                paired_gain_intervals=comparisons,
                tournament_ready=len(portable)>=25 and all(ci[0]>0 for ci in comparisons.values()))
    save(out/"block_summary.json",result)
    print(result,flush=True)


def boundary_control(model,tokenizer,design,out):
    """Distinguish K/V reads from writing the actual block-exit tensor on design cases."""
    blocks=block_sites(model)
    cfg=model.model.language_model.config
    writers={sites[-1]:name for name,sites in blocks.items()}
    physical=list(range(cfg.loop_layer_index_start-1,cfg.num_hidden_layers,6))
    evidence=[]
    for xs in packets(design[:4]):
        cases=packet_cases(tokenizer,xs)
        tokens=torch.stack([t for c in cases for t in (c.tokens,c.donor)]).to(model.device)
        bank={}
        def forward(selected=None,window=None,restore=False,no_op=False):
            seen=defaultdict(int)
            def replace(index):
                def visit(_module,_args,value):
                    turn=seen[index]
                    seen[index]+=1
                    site=index if turn==0 else cfg.num_hidden_layers+(turn-1)*12+index-cfg.loop_layer_index_start
                    name=writers[site]
                    if selected is None:
                        bank[name]=value.clone()
                    elif name==selected:
                        value=value.clone()
                        for i,c in enumerate(cases):
                            a,b=(c.regions["op1"][1],c.regions["op2"][0]) if window=="separator" else c.regions[window]
                            target,source=(2*i+1,2*i) if restore else (2*i,2*i+1)
                            value[target,a:b]=bank[name][target if no_op else source,a:b]
                    return value
                return visit
            with ExitStack() as hooks:
                for index in physical:
                    hooks.callback(model.model.language_model.layers[index].register_forward_hook(replace(index)).remove)
                return execute(model,tokens)
        baseline=forward()
        clean=[probabilities(baseline,i*2,c) for i,c in enumerate(cases)]
        donor=[probabilities(baseline,i*2+1,c) for i,c in enumerate(cases)]
        report=[dict(initial=c.initial,route=c.route,arms={}) for c in cases]
        for site in blocks:
            for window in ("separator","op2","final"):
                changed=forward(site,window)
                for i,c in enumerate(cases):
                    ref=donor[i]-clean[i]
                    read=score(probabilities(changed,i*2,c)-clean[i],ref)
                    report[i]["arms"][site+":"+window]=read
                if any(passes(r["arms"][site+":"+window]) for r in report):
                    restored=forward(site,window,restore=True)
                    sham=forward(site,window,no_op=True)
                    for i,c in enumerate(cases):
                        row=report[i]["arms"][site+":"+window]
                        row["reverse_tv"]=float(tv(probabilities(restored,i*2+1,c)-donor[i]))
                        row["sham_full_tv"]=float(tv(sham[i*2].softmax(-1)-baseline[i*2].softmax(-1)))
        evidence.extend(report)
    save(out/"boundary_design_control.json",dict(cases=evidence))
    print("Boundary design control complete",len(evidence),flush=True)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--arm",required=True,choices=("smoke","fp32","bf16","boundary"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    indices=np.random.default_rng(942130).permutation(np.arange(74,138)).tolist()
    split=dict(design=indices[:16],test=indices[16:])
    plan=args.out/"block_plan.json"
    if not plan.exists():
        save(plan,dict(**split,spans=SPANS,receivers=WINDOWS,operations=OPS))
    model,tokenizer=load_runner()
    if args.arm!="bf16":
        float32_arithmetic(model)
    with budget(model,3):
        if args.arm=="bf16":
            bf16(model,tokenizer,args.out)
        elif args.arm=="fp32":
            fp32(model,tokenizer,split,args.out)
        elif args.arm=="boundary":
            boundary_control(model,tokenizer,split["design"],args.out)
        else:
            sample=packet_cases(tokenizer,split["design"][:1])
            tokens,branch,base,banks,error=base_packet(model,sample)
            blocks=block_sites(model)
            queries=[(b,"op1","final") for b in blocks]
            print("Snapshot TV",error, "native",[native_qualified(base,c,i) for i,c in enumerate(sample)],flush=True)
            print("Features",packet_features(model,branch,sample,blocks,queries)[0],flush=True)
            print("Effects",screen(model,branch,base,banks,sample,blocks,[queries]*len(sample))[0],flush=True)
            print("Closure control",closure(model,tokens,0,sample[0],sample[1],base,banks,blocks,
                                           ("P3B3","op1","answer_prefix"),("B4","answer_prefix","final")),flush=True)


if __name__ == "__main__":
    main()
