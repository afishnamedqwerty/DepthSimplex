"""Run an exact-layout, matched-budget relay audit without segmented prefill."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.inkling2_loop import modeling_inkling2_loop as ink

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_group_discovery import operator_cohort
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_operator_cut_audit import prompt_data
from inkling_symmetric_operator import SYMBOLS, WIDTH, messages
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.inkling_control_plane import rms_tangent
from phase0.analysis.mattr import sigmoid_topk

COHORT = Path("results/inkling_operator_milestones/scaled")
BUDGETS = (1, 2, 3, 6)
WINDOWS = ("turn_delimiter", "check_answer", "query_header", "query_tail", "answer_prefix")
METHODS = ("attention", "projection", "gate_proxy", "recency")
FLOOR = 10
TOL = 0.001


@dataclass(frozen=True)
class Edit:
    sites: tuple
    source: str
    receiver: str
    bank: dict


@dataclass(frozen=True)
class ReplayPacket:
    tokens: torch.Tensor
    prefix: int
    cache: object


def new_snapshot(cfg):
    cache=DynamicCache(config=cfg)
    block=cache.layers[cfg.loop_layer_index_start:cfg.loop_layer_index_end]
    cache.layers.extend(deepcopy(layer) for layer in block*(cfg.loop_num_passes-1))
    return cache


def branch_snapshot(snapshot):
    branch = copy(snapshot)
    branch.layers = []
    for source in snapshot.layers:
        layer = copy(source)
        # Dynamic K/V updates replace the tensors. Convolution and recurrent updates write in place.
        for name in ("conv_states", "recurrent_states"):
            setattr(layer, name, {key: None if value is None else value.clone()
                                  for key,value in getattr(source,name).items()})
        for name in ("is_conv_states_initialized", "is_recurrent_states_initialized",
                     "has_previous_state", "conv_kernel_size"):
            setattr(layer, name, dict(getattr(source,name)))
        branch.layers.append(layer)
    return branch


def packet_rows(tok):
    """Rebuild the exact packet and lane order used for the archived Query-2 probabilities."""
    p = json.loads((COHORT / "plan.json").read_text())
    buckets = defaultdict(list)
    for r in p["design"] + p["held_out"]:
        for mode in (0, 1):
            prompt = tok.apply_chat_template(messages(r,mode,2,4,balanced=True,separated=True),tokenize=False,
                                             reasoning_effort="none",continue_final_message=True)
            tokens, ids = candidate_ids(tok,prompt,SYMBOLS)
            buckets[len(tokens)].append((r["group"],mode,tokens,ids))
    return [b[i:i+WIDTH]+[b[min(i+WIDTH,len(b))-1]]*max(0,WIDTH-len(b[i:i+WIDTH]))
            for b in buckets.values() for i in range(0,len(b),WIDTH)]


def spans(tok, pair):
    a, b, ids, roles, cuts = prompt_data(tok,pair)
    q1,q2,end=cuts.values()
    windows = dict(cue=roles[0], final=(end,end+1),
                   turn_delimiter=(q1-8,q1), check_answer=(q2-8,q2),
                   query_header=(q2,q2+8), query_tail=(q2+8,q2+16), answer_prefix=(end-8,end))
    if min(start for name,(start,_) in windows.items() if name not in ("cue","final")) < roles[0][-1]:
        raise ValueError("The candidate temporal window overlaps the cue")
    return (a,b), ids, windows


def core_groups(model):
    cfg=model.model.language_model.config
    start,end=cfg.loop_layer_index_start,cfg.loop_layer_index_end
    length=end-start
    passes=(tuple(range(start,end)),tuple(range(cfg.num_hidden_layers,cfg.num_hidden_layers+length)),
            tuple(range(cfg.num_hidden_layers+length,cfg.num_hidden_layers+2*length)))
    groups={k:[idx[i:i+k] for idx in passes for i in range(0,len(idx)-k+1,6 if k==6 else 1)] for k in BUDGETS}
    return passes, groups


def row_param(param, lane, start, end):
    if param is None:
        return None
    which = lane if param.shape[0] > 1 else 0
    return param[which:which+1,:,start:end,:]


@contextmanager
def attention_hook(model, events, captures, telemetry, *, before=0, total=0, alternative=False, snapshot=None,
                   router_probe=False):
    native = ink.eager_attention_forward
    visits = defaultdict(int)
    hidden = {}
    pending = {}
    router_pending = {}
    norm_input = {}
    handles=[]
    if telemetry:
        def save_input(module,args,kwargs):
            hidden[module.layer_idx]=kwargs["hidden_states"]

        def gate_hook(physical):
            def apply_gate(module, args):
                x, message = args
                for lane in telemetry:
                    if (physical,lane) not in pending:
                        continue
                    site, start, end, tangent, values = pending.pop((physical,lane))
                    actual, incoming = x[lane,start:end].float(), message[lane,start:end].float()
                    down = module.down_proj.weight.float()
                    factual = torch.cat((module.norm(actual),module.norm(incoming)), dim=-1) @ down.T
                    delta = rms_tangent(actual,tangent,module.norm.eps) @ down[:,:actual.shape[-1]].T
                    keep,gain = [m.weight.float() for m in (module.forget_gate_proj,module.message_gate_proj)]
                    k = (1-(factual@keep.T).tanh().square()) * (delta@keep.T)
                    g = (1-(factual@gain.T).tanh().square()) * (delta@gain.T)
                    values[site][2] = float((k.square().mean()+g.square().mean()).sqrt())
            return apply_gate

        def router_hook(physical, norm):
            def inspect(module, _args, result):
                x = norm_input.pop(physical)
                logits = result[0].reshape(x.shape[0], x.shape[1], -1)
                for lane in telemetry:
                    key = (physical, lane)
                    if key not in router_pending:
                        continue
                    site, a, b, tangent, values = router_pending.pop(key)
                    base = logits[lane, a:b]
                    factual = module.score_fn(base) + module.e_score_correction_bias
                    best = factual.topk(module.top_k + 1)
                    indices = best.indices[:, -2:]
                    local = rms_tangent(x[lane, a:b], tangent, norm.variance_epsilon) * norm.weight.float()
                    delta = torch.einsum("qed,qd->qe", module.weight[indices].float(), local)
                    changed = module.score_fn(base.gather(-1, indices) + delta) + module.e_score_correction_bias[indices]
                    margin = best.values[:, -2] - best.values[:, -1]
                    predicted = changed[:, 0] - changed[:, 1]
                    values[site].append(float(((margin - predicted).clamp_min(0) / margin.clamp_min(1e-5)).mean()))
            return inspect

        for i, layer in enumerate(model.model.language_model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(save_input,with_kwargs=True))
            if hasattr(layer,"mlp_message_gate"):
                handles.append(layer.mlp_message_gate.register_forward_pre_hook(gate_hook(i)))
            if router_probe:
                norm = layer.post_attention_layernorm
                handles.append(norm.register_forward_pre_hook(lambda _m, args, i=i: norm_input.update({i: args[0]})))
                handles.append(layer.mlp.gate.register_forward_hook(router_hook(i, norm)))
    cfg = model.model.language_model.config
    if snapshot is not None:
        cut, saved = snapshot

        def retain_conv(module,args,kwargs):
            value=args[0] if args else kwargs["hidden_states"]
            window=module.conv_kernel_size
            states=value[:,cut-window:cut].transpose(1,2).contiguous()
            index=module.layer_idx+kwargs.get("cache_offset",0)
            saved.update_conv_state(states,index,state_idx=module.conv_idx,conv_kernel_size=window)

        for module in model.model.language_model.modules():
            if isinstance(module,(ink.Inkling2LoopShortConvolution,ink.Inkling2LoopDynamicShortConvolution)):
                handles.append(module.register_forward_pre_hook(retain_conv,with_kwargs=True))

    def site_for(module):
        depth=visits[module.layer_idx]
        visits[module.layer_idx]+=1
        return (module.layer_idx if depth==0 else cfg.num_hidden_layers+
                (depth-1)*(cfg.loop_layer_index_end-cfg.loop_layer_index_start)+
                module.layer_idx-cfg.loop_layer_index_start)

    def transform(module,query,key,value,attention_mask,scaling,**kwargs):
        y, weights = native(module,query,key,value,attention_mask,scaling,**kwargs)
        if not isinstance(module,(ink.Inkling2LoopSlidingAttention,ink.Inkling2LoopFullAttention)):
            return y,weights
        site=site_for(module)
        shift=total-key.shape[-2]
        if snapshot is not None:
            cut,saved=snapshot
            saved.update(key[...,:cut,:],value[...,:cut,:],site)
        for lane, (regions, storage) in captures.items():
            for name,(start,end) in regions.items():
                a,b=start-shift,end-shift
                if a<0 or b>key.shape[-2]:
                    raise ValueError("A frozen source fell outside the cached key frame")
                storage[site,name]=(key[lane,:,a:b].clone(),value[lane,:,a:b].clone())
        for lane,(receiver,source,axis,storage) in telemetry.items():
            a,b=(i-before for i in receiver)
            u,v=(i-shift for i in source)
            w=weights[lane,:,a:b,u:v].float()
            mass=w.sum(-1)
            if not mass.numel():
                continue
            context=y[lane,a:b].float()
            vectors=ink.repeat_kv(value[lane:lane+1,:,u:v].float(),module.num_key_value_groups)[0]
            weighted=torch.einsum("hqt,htd->qhd",w,vectors)
            renorm=(mass.T[...,None]*context-weighted)/(1-mass.T[...,None]).clamp_min(1e-4)
            gate=module.o_proj.gate_proj(hidden[module.layer_idx][lane,a:b]).float().sigmoid()
            tangent=(renorm.flatten(1)*gate)@module.o_proj.linear.weight.float().T
            projected=tangent.norm(dim=-1) if axis is None else (tangent@axis).abs()
            storage[site]=[float(mass.mean()),float(projected.mean()),0.0,float(site)]
            if site>=cfg.num_hidden_layers:
                pending[module.layer_idx,lane]=(site,a,b,tangent,storage)
            if router_probe:
                router_pending[module.layer_idx,lane]=(site,a,b,tangent,storage)
        hidden.pop(module.layer_idx,None)
        for lane, payload in events.items():
            items = (payload,) if isinstance(payload[0],Edit) else payload
            by_query = defaultdict(list)
            for edit, regions in items:
                if site not in edit.sites:
                    continue
                a,b=(i-before for i in regions[edit.receiver])
                u,v=(i-shift for i in regions[edit.source])
                dk,dv=(x.to(query.device) for x in edit.bank[site,edit.source])
                if torch.equal(key[lane,:,u:v],dk) and torch.equal(value[lane,:,u:v],dv):
                    continue
                by_query[a,b].append((u,v,dk,dv))
            for (a,b), replacements in by_query.items():
                if alternative:
                    # Reconstruct the exact softmax renormalization, including the unobserved zero-valued sink.
                    q=query[lane,:,a:b].float()
                    denom=1
                    correction=0
                    for u,v,dk,dv in replacements:
                        difference=ink.repeat_kv((dk-key[lane,:,u:v])[None].float(),module.num_key_value_groups)[0]
                        ratio=(q@difference.transpose(-1,-2)*scaling).exp()
                        factual=weights[lane,:,a:b,u:v].float()
                        denom=denom+(factual*(ratio-1)).sum(-1)
                        vnew=ink.repeat_kv(dv[None].float(),module.num_key_value_groups)[0]
                        vold=ink.repeat_kv(value[lane:lane+1,:,u:v].float(),module.num_key_value_groups)[0]
                        correction=correction+(factual*ratio)@vnew-factual@vold
                    y[lane,a:b]=((y[lane,a:b].float().transpose(0,1)+correction)/denom[...,None]).transpose(0,1)
                else:
                    kh,vh=key[lane:lane+1].clone(),value[lane:lane+1].clone()
                    for u,v,dk,dv in replacements:
                        kh[0,:,u:v],vh[0,:,u:v]=dk,dv
                    config={name:row_param(kwargs.get(name),lane,a,b) for name in ("position_bias","sinks")}
                    shape=row_param(attention_mask,lane,a,b)
                    selected,_=native(module,query[lane:lane+1,:,a:b],kh,vh,shape,scaling,**config)
                    y[lane,a:b]=selected[0]
        return y, weights
    ink.eager_attention_forward=transform
    try:
        yield
    finally:
        ink.eager_attention_forward=native
        for h in handles:
            h.remove()


@torch.no_grad()
def execute(model,tokens,events=None,captures=None,telemetry=None,*,alternative=False,snapshot=None,router_probe=False):
    if isinstance(tokens,ReplayPacket):
        a=tokens.prefix
        full=tokens.tokens
        cache=branch_snapshot(tokens.cache)
    else:
        a=0
        full=tokens
        cache=None
    with attention_hook(model,events or {},captures or {},telemetry or {},before=a,total=full.shape[-1],
                        alternative=alternative,snapshot=snapshot,router_probe=router_probe):
        return model(input_ids=full[:,a:],cache=cache,use_cache=cache is not None,logits_to_keep=1).logits[:,-1].float()


def p(z,lane,ids):
    return z[lane,ids].softmax(-1)


def score(delta, reference):
    return dict(tv=float(tv(delta)),cosine=float(torch.nn.functional.cosine_similarity(delta,reference,dim=0)),
                direction=delta.tolist())


def passes(s):
    return s["tv"]>=FLOOR and s["cosine"]>=0.7


def feature(group, metrics):
    return np.mean([metrics[k] for k in group],axis=0)


def split_pairs(pool):
    inds=np.random.default_rng(479603).permutation(len(pool)).tolist()
    selected=[pool[i] for i in inds]
    return ({r["operator"]["group"] for r in selected[:12]},
            {r["operator"]["group"] for r in selected[12:]})


def contexts(model,tok,pack,pool,window=None):
    locations={(job[0],job[1]):lane for lane,job in reversed(list(enumerate(pack)))}
    present=sorted({row[0] for row in pack}&set(pool))
    tokens=torch.stack([row[2] for row in pack]).to(model.device)
    if not present:
        return tokens,{}
    fields={}
    capture={}
    for g in present:
        case=pool[g]
        pair,ids,win=spans(tok,case)
        a,b=[locations[g,i] for i in (0,1)]
        assert torch.equal(tokens[a].cpu(),pair[0]) and torch.equal(tokens[b].cpu(),pair[1])
        factual,donor={},{}
        region={k:v for k,v in win.items() if k!="final"}
        capture[a]=(region,factual)
        capture[b]=(region,donor)
        labels=case["operator"]["delayed_answers"]
        weight=model.lm_head.weight
        axis=(weight[ids[labels[1]]]-weight[ids[labels[0]]]).float()
        axis=axis/axis.norm().clamp_min(1e-6)
        fields[g]=dict(a=a,b=b,ids=ids,win=win,factual=factual,donor=donor,axis=axis,
                       names=case["histories"])
    options=WINDOWS if window is None else (window,)
    start=min(c["win"][w][0] for c in fields.values() for w in options)
    cache=new_snapshot(model.model.language_model.config)
    direct=execute(model,tokens,captures=capture,snapshot=(start,cache))
    if cache.get_seq_length()!=start:
        raise ValueError("The intact-prompt snapshot has an incorrect token count")
    frame=ReplayPacket(tokens,start,cache)
    cached_capture={lane:(regions,{}) for lane,(regions,_) in capture.items()}
    resumed=execute(model,frame,captures=cached_capture)
    active=sorted({c[key] for c in fields.values() for key in ("a","b")})
    drift=tv(resumed.softmax(-1)-direct.softmax(-1))
    state_drift={}
    for lane,(_,intact) in capture.items():
        obs=cached_capture[lane][1]
        max_relative=torch.stack([(v-w).norm()/v.norm().clamp_min(1e-6)
                                  for key in intact for v,w in zip(intact[key],obs[key],strict=True)]).max()
        state_drift[lane]=float(max_relative)
    carry=float(drift[active].max())<TOL and max(state_drift.values())<=1e-4
    if carry:
        tokens=frame
    del frame, cache
    clean=resumed if carry else direct
    for g,c in fields.items():
        if carry:
            c["factual"]=cached_capture[c["a"]][1]
            c["donor"]=cached_capture[c["b"]][1]
        c["baseline"]=p(clean,c["a"],c["ids"])
        c["baseline_full"]=clean[c["a"]].softmax(-1)
        c["reference"]=p(clean,c["b"],c["ids"])-c["baseline"]
        archive=torch.tensor(pool[g]["direction"],device=model.device)
        c["hygiene"]=max(float(tv(c["reference"]-archive)),float(tv(clean[c["a"]].softmax(-1)-direct[c["a"]].softmax(-1))),
                         float(tv(clean[c["b"]].softmax(-1)-direct[c["b"]].softmax(-1))))
        c["segmented"]=carry
        c["unaccepted_drift"]=float(max(drift[c["a"]],drift[c["b"]]))
        c["snapshot_relative_kv_drift"]=max(state_drift[c["a"]],state_drift[c["b"]])
    return tokens,fields


def jobs_from(fields, choices):
    """Pack independent interventions while preserving all factual lane assignments."""
    length=max(map(len,choices.values()),default=0)
    for j in range(length):
        jobs={}
        names={}
        for g,c in fields.items():
            if j<len(choices[g]):
                name,edit=choices[g][j]
                jobs[c["a"]]=(edit,c["win"])
                names[g]=name
        yield jobs,names


def single(model,tokens,fields,choices):
    result=defaultdict(dict)
    for jobs,names in jobs_from(fields,choices):
        z=execute(model,tokens,events=jobs)
        for g,name in names.items():
            c=fields[g]
            result[g][name]=score(p(z,c["a"],c["ids"])-c["baseline"],c["reference"])
    return result


def edit(c,sites,hop,window,bank=None):
    return Edit(tuple(sites),"cue" if hop==1 else window,window if hop==1 else "final",
                c["donor"] if bank is None else bank)


def calibration(model,tok,packets,pool,ids,all_core,out):
    path=out/"design_scope.jsonl"
    broad={r["group"]:r for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    with path.open("a",buffering=1) as sink:
        for pack in packets:
            pending={g:pool[g] for g in ids if g not in broad}
            t,fields=contexts(model,tok,pack,pending)
            if not fields:
                continue
            choices={g:[(f"{hop}:{win}",edit(c,all_core,hop,win)) for win in WINDOWS for hop in (1,2)]
                     for g,c in fields.items()}
            scores=single(model,t,fields,choices)
            for g,c in fields.items():
                record=dict(group=g,scores=scores[g],hygiene=c["hygiene"],segmented=c["segmented"])
                broad[g]=record
                print(json.dumps(record),file=sink,flush=True)
            print("Temporal design",len(broad),"of",len(ids),flush=True)
    summaries={}
    for win in WINDOWS:
        pairs=[(r["scores"][f"1:{win}"],r["scores"][f"2:{win}"]) for r in broad.values() if r["hygiene"]<0.001]
        summaries[win]=dict(joint=sum(passes(a) and passes(b) for a,b in pairs),
                            lower_mean=float(np.mean([min(a["tv"]*max(a["cosine"],0),
                                                          b["tv"]*max(b["cosine"],0)) for a,b in pairs])))
    window=max(WINDOWS,key=lambda x:(summaries[x]["joint"],summaries[x]["lower_mean"]))
    return window, summaries, broad


def make_telemetry(model, tokens, fields, window, hop):
    observed={}
    hooks={}
    for g,c in fields.items():
        receive=c["win"][window if hop==1 else "final"]
        source=c["win"]["cue" if hop==1 else window]
        observed[g]={}
        hooks[c["a"]]=(receive,source,c["axis"],observed[g])
    execute(model,tokens,telemetry=hooks)
    return observed


def train_ranker(records):
    """Fit nested group scores against measured signed effects on design packets."""
    weights=torch.nn.Parameter(torch.zeros(4))
    optim=torch.optim.Adam([weights],lr=0.1)
    for it in range(100):
        x,y=records[it%len(records)]
        for count in (1,min(3,len(x)-1)):
            scores=x@weights
            sel=sigmoid_topk(scores,count)
            objective=-(sel*y).sum()/count
            loss=objective+0.02*weights.square().sum()
            optim.zero_grad()
            loss.backward()
            optim.step()
    return weights.detach().numpy()


def standardized(x):
    x=np.asarray(x,dtype=float)
    v=np.sign(x)*np.log1p(np.abs(x))
    return (v-v.mean(0))/(v.std(0)+1e-6)


def learn(model,tok,packets,pool,ids,window,groups,out):
    path=out/"design_fit.jsonl"
    features=defaultdict(list)
    done=set()

    def collect(record):
        group, hop=record["group"],record["hop"]
        done.add((group,hop))
        features[hop].extend((torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32))
                             for x,y in record["observations"])

    if path.exists():
        for line in path.read_text().splitlines():
            collect(json.loads(line))
    with path.open("a",buffering=1) as sink:
        for pack in packets:
            pending={g:pool[g] for g in ids if any((g,h) not in done for h in (1,2))}
            t,fields=contexts(model,tok,pack,pending,window)
            if not fields:
                continue
            for h in (1,2):
                pending_hop={g:c for g,c in fields.items() if (g,h) not in done}
                if not pending_hop:
                    continue
                observed=make_telemetry(model,t,pending_hop,window,h)
                choices={}
                arrays={}
                for g,c in pending_hop.items():
                    choices[g]=[]
                    arrays[g]={}
                    for k in BUDGETS:
                        options=groups[k]
                        x=np.stack([feature(group,observed[g]) for group in options])
                        sample=sorted(set(np.argmax(x[:,:3],axis=0).tolist()) |
                                      {int(np.random.default_rng(g+k+h).integers(len(x)))})
                        arrays[g][k]=(x[sample],sample)
                        choices[g].extend((f"{k}:{i}",edit(c,options[i],h,window)) for i in sample)
                outcome=single(model,t,pending_hop,choices)
                for g,rows in arrays.items():
                    observations=[]
                    for k,(x,sample) in rows.items():
                        y=[outcome[g][f"{k}:{i}"]["tv"]*outcome[g][f"{k}:{i}"]["cosine"]/100 for i in sample]
                        observations.append((standardized(x).tolist(),y))
                    record=dict(group=g,hop=h,observations=observations)
                    print(json.dumps(record),file=sink,flush=True)
                    collect(record)
                print("Selector design",len(done),"of",2*len(ids),"pair-hops",flush=True)
    with torch.enable_grad():
        return {h:train_ranker(records) for h,records in features.items()}


def nominate(model,t,fields,window,groups,learned):
    nominations=defaultdict(dict)
    choices={g:[] for g in fields}
    for h in (1,2):
        obs=make_telemetry(model,t,fields,window,h)
        for g,c in fields.items():
            for k in BUDGETS:
                options=groups[k]
                data=np.stack([feature(s,obs[g]) for s in options])
                learned_score=standardized(data)@learned[h]
                best={name:int(np.argmax(data[:,i])) for i,name in enumerate(METHODS)}
                best["group_mattr_style"]=int(np.argmax(learned_score))
                omitted=sorted(set(range(len(options)))-set(best.values()))
                best["unflagged"]=int(np.random.default_rng(64073+g+10*k+h).choice(omitted)) if omitted else None
                nominations[g][f"{h}:{k}"]=best
                for i in sorted({q for q in best.values() if q is not None}):
                    choices[g].append((f"{h}:{k}:{i}",edit(c,options[i],h,window)))
    return nominations,choices


def relative_write(c,window,sites,registered):
    numerator=denominator=0.0
    for site in sites:
        now=registered[site,window]
        actual=c["donor"][site,window]
        clean=c["factual"][site,window]
        for x,y,z in zip(now,actual,clean,strict=True):
            numerator+=float((x-y).float().square().sum())
            denominator+=float((y-z).float().square().sum())
    return (numerator/max(denominator,1e-30))**0.5


def chain(model,t,fields,window,selection,*,precision="fp32"):
    combined={}
    for g,(early,late) in selection.items():
        c=fields[g]
        a=c["a"]
        storage={}
        reference=c["reference"]
        e=edit(c,early,1,window)
        future=edit(c,late,2,window)
        eargs={a:(e,c["win"])}
        largs={a:(future,c["win"])}
        def diff(logits):
            return p(logits,a,c["ids"])-c["baseline"]
        early_z=execute(model,t,events=eargs,captures={a:({window:c["win"][window]},storage)})
        late_z=execute(model,t,events=largs)
        insertion=execute(model,t,events={a:(edit(c,late,2,window,storage),c["win"])})
        restored_z=execute(model,t,events={a:((e,c["win"]),(edit(c,late,2,window,c["factual"]),c["win"]))})
        early_independent=execute(model,t,events=eargs,alternative=True)
        late_independent=execute(model,t,events=largs,alternative=True)
        no_op=execute(model,t,events={a:(edit(c,early,1,window,c["factual"]),c["win"])})
        errors=dict(early=float(tv(early_z[a].softmax(-1)-early_independent[a].softmax(-1))),
                    late=float(tv(late_z[a].softmax(-1)-late_independent[a].softmax(-1))),
                    no_op=float(tv(no_op[a].softmax(-1)-c["baseline_full"])))
        row=dict(early=score(diff(early_z),reference),late=score(diff(late_z),reference),
                 mediator_insert=score(diff(insertion),reference),restored=score(diff(restored_z),reference),
                 write_relative_error=relative_write(c,window,late,storage),
                 insertion_donor_tv=float(tv(diff(insertion)-diff(late_z))),numerical=errors)
        closure = max(errors.values())<=TOL if precision=="fp32" else errors["no_op"]<=0.05
        row["verified"]=(all(passes(row[k]) for k in ("early","late","mediator_insert")) and row["restored"]["tv"]<=2
                         and row["insertion_donor_tv"]<=2 and row["write_relative_error"]<=0.15 and closure)
        combined[g]=row
    return combined


def evaluate(model,tok,packets,pool,tests,window,groups,learned,out):
    path=out/"effects.jsonl"
    log_path=out/"commitments.jsonl"
    all_rows=list(map(json.loads,path.read_text().splitlines())) if path.exists() else []
    done={r["group"] for r in all_rows}
    frozen={r["group"]:r["nominations"] for r in map(json.loads,log_path.read_text().splitlines())} if log_path.exists() else {}
    with log_path.open("a",buffering=1) as log, path.open("a",buffering=1) as effects:
        for pack in packets:
            t,fields=contexts(model,tok,pack,{g:pool[g] for g in tests-done},window)
            if not fields:
                continue
            nominations, choices=nominate(model,t,fields,window,groups,learned)
            for g,data in nominations.items():
                if g in frozen:
                    if frozen[g]!=data:
                        raise ValueError("The prior prospective nomination changed")
                else:
                    print(json.dumps(dict(group=g,nominations=data)),file=log,flush=True)
            observed=single(model,t,fields,choices)
            selected={}
            for g,data in observed.items():
                if fields[g]["hygiene"]>=0.001:
                    continue
                picked=[]
                for h in (1,2):
                    names=[name for name in data if int(name.split(":")[0])==h and int(name.split(":")[1])<=3
                           and passes(data[name]) and any(i==int(name.split(":")[2]) for name2,d in nominations[g].items()
                                                          if name2==name.rsplit(":",1)[0]
                                                          for m,i in d.items() if m!="unflagged")]
                    if names:
                        best=max(names,key=lambda n:data[n]["tv"])
                        _,k,i=map(int,best.split(":"))
                        picked.append(groups[k][i])
                if len(picked)==2:
                    selected[g]=picked
            linked=chain(model,t,fields,window,selected) if selected else {}
            for g,c in fields.items():
                result=dict(group=g,histories=c["names"],hygiene=c["hygiene"],effects=observed[g],
                            nominations=nominations[g],chain=linked.get(g),sites=selected.get(g),
                            segmented=c["segmented"],unaccepted_drift=c["unaccepted_drift"],
                            snapshot_relative_kv_drift=c["snapshot_relative_kv_drift"])
                print(json.dumps(result),file=effects,flush=True)
                all_rows.append(result)
            print("Relay packets completed",len(all_rows),"pairs",len(selected),"compact chain candidates",flush=True)
    return all_rows


def summary(rows):
    results={}
    rng=np.random.default_rng(73380)
    sample=rng.integers(len(rows),size=(5000,len(rows)))
    for h in (1,2):
        for k in BUDGETS:
            key=f"{h}:{k}"
            calls={}
            effects={}
            for mode in (*METHODS,"group_mattr_style","unflagged"):
                detects=[]
                aligned=[]
                for r in rows:
                    i=r["nominations"][key][mode]
                    row=r["effects"][f"{key}:{i}"] if i is not None else None
                    detects.append(row is not None and r["hygiene"]<TOL and passes(row))
                    aligned.append(row["tv"]*row["cosine"] if row is not None and r["hygiene"]<TOL else 0.0)
                calls[mode]=np.asarray(detects,dtype=float)
                effects[mode]=np.asarray(aligned)/k
            results[key]={mode:dict(hits=int(hits.sum()),sites=k,
                sites_fraction=k/48,mean_signed_tv_per_site=float(effects[mode].mean()),
                gain_vs_attention_95=np.quantile((hits-calls["attention"])[sample].mean(1),[0.025,0.975]).tolist(),
                effect_advantage_per_site_95=np.quantile((effects[mode]-effects["attention"])[sample].mean(1),
                                                         [0.025,0.975]).tolist())
                          for mode,hits in calls.items()}
            candidate_count=3*(2 if k==6 else 13-k)
            flags=[r["nominations"][key] for r in rows if r["hygiene"]<TOL]
            results[key]["sampling_control"]=dict(sampled=sum(d["unflagged"] is not None for d in flags),
                estimated_missed=sum((candidate_count-len({i for method,i in r["nominations"][key].items()
                                                            if method!="unflagged"}))*hit
                                     for r,hit in zip(rows,calls["unflagged"],strict=True)))
    return dict(pairs=len(rows),hygiene_pass=sum(r["hygiene"]<0.001 for r in rows),
                maximum_hygiene_error_tv=max(r["hygiene"] for r in rows),
                segmented_packets_accepted=sum(r["segmented"] for r in rows),
                verified_fp32_chains=sum(bool(r["chain"] and r["chain"]["verified"]) for r in rows),
                compact_joint_candidates=sum(r["chain"] is not None for r in rows),matched_budgets=results)


def standalone(model,tok,pair):
    pair_tokens,ids,windows=spans(tok,pair)
    factual,donor={},{}
    capture={k:v for k,v in windows.items() if k!="final"}
    left_tokens,right_tokens=[t[None].to(model.device) for t in pair_tokens]
    left=execute(model,left_tokens,captures={0:(capture,factual)})
    right=execute(model,right_tokens,captures={0:(capture,donor)})
    base=p(left,0,ids)
    return left_tokens,dict(a=0,ids=ids,win=windows,factual=factual,donor=donor,baseline=base,
                           baseline_full=left[0].softmax(-1),reference=p(right,0,ids)-base)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--arm",choices=("smoke","fp32","bf16"),required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    mf=json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok=AutoTokenizer.from_pretrained(mf["packed_snapshot"])
    model=load_checkpoint(mf["commit"],mf["packed_snapshot"],cpu_expert_layers=(*CPU_EXPERT_LAYERS,21,22,23))
    _,entries=operator_cohort(COHORT)
    fit,tests=split_pairs(entries)
    pool={r["operator"]["group"]:r for r in entries}
    packets=packet_rows(tok)
    with budget(model,3),torch.no_grad():
        if a.arm=="bf16":
            fp=json.loads((a.out/"prospective.json").read_text())
            win=fp["window"]
            records=[]
            for row in fp["rows"]:
                if not row["chain"] or not row["chain"]["verified"]:
                    continue
                g=row["group"]
                tokens,c=standalone(model,tok,pool[g])
                outcome=chain(model,tokens,{g:c},win,{g:row["sites"]},precision="bf16")[g]
                preserved=all(torch.nn.functional.cosine_similarity(torch.tensor(outcome[k]["direction"]),
                                                                        torch.tensor(row["chain"][k]["direction"]),dim=0)>=0.7
                              for k in ("early","late","mediator_insert"))
                outcome["verified"] = outcome["verified"] and preserved
                records.append(dict(group=g,**outcome))
            reference=json.loads((a.out/"design.json").read_text())
            broad=[]
            core=tuple(i for stage in core_groups(model)[0] for i in stage)
            eligible=[int(g) for g,r in reference["broad"].items()
                      if all(passes(r["scores"][f"{h}:{win}"]) for h in (1,2))]
            for g in sorted(eligible)[:6]:
                tokens,c=standalone(model,tok,pool[g])
                options={g:[("early",edit(c,core,1,win)),("late",edit(c,core,2,win))]}
                found=single(model,tokens,{g:c},options)[g]
                broad.append(dict(group=g,**found))
                print("Standalone broad control",g,found,flush=True)
            save(a.out/"bf16.json",dict(cases=records,portable=sum(r["verified"] for r in records),
                                       broad_design_diagnostics=broad))
            return
        float32_arithmetic(model)
        passes_core,groups=core_groups(model)
        core=tuple(i for group in passes_core for i in group)
        if a.arm=="smoke":
            g=min(tests)
            pack=next(b for b in packets if g in {r[0] for r in b})
            t,fields=contexts(model,tok,pack,{g:pool[g]})
            c=fields[g]
            print("Smoke hygiene",g,c["hygiene"],c["segmented"],c["unaccepted_drift"],
                  c["snapshot_relative_kv_drift"],flush=True)
            print(single(model,t,fields,{g:[("cue_header",edit(c,core,1,"query_header"))]}),flush=True)
            print(chain(model,t,fields,"query_header",{g:(groups[3][0],groups[3][-1])}),flush=True)
            return
        design_file=a.out/"design.json"
        if design_file.exists():
            d=json.loads(design_file.read_text())
            window=d["window"]
            learned={int(k):np.array(v) for k,v in d["weights"].items()}
        else:
            window,scopes,broad=calibration(model,tok,packets,pool,fit,core,a.out)
            learned=learn(model,tok,packets,pool,fit,window,groups,a.out)
            save(design_file,dict(window=window,scopes=scopes,broad=broad,weights={k:v.tolist() for k,v in learned.items()},
                                  design=sorted(fit),held_out=sorted(tests)))
            print("Frozen temporal window",window,scopes,flush=True)
        result=evaluate(model,tok,packets,pool,tests,window,groups,learned,a.out)
        save(a.out/"prospective.json",dict(window=window,summary=summary(result),rows=result))
        print(summary(result),flush=True)


if __name__=="__main__":
    main()
