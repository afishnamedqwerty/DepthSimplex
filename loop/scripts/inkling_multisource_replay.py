"""Recover reader-specific sources and test stopping calibrated on omitted causal effects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from inkling_adaptive_policy import BUDGETS, READERS, aggregate
from inkling_adaptive_reader import RECIPES, read
from inkling_blind_reader_replay import Sample, decode_window, lens_bank, novelty_model, short_patches, write
from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_effect_stopping import budgets_for, fit_effect
from inkling_heldout_sources import FOLDS
from inkling_reader_sources import blend_fit, blend_model, candidates, fit_blend, fit_partitions, infer_blend, select
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_summed_trace import PREFIXES
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader
from phase0.analysis.inkling import budget

SEED = 472029
MODES = ("dense","sparse","switch","minority","split","triple","blend")
WIDTH = len(MODES)*len(RECIPES)
LANES = {"quiet":0, **{m:len(MODES)+j for j,m in enumerate(MODES)}}


def plans():
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(FOLDS.numpy()==i).tolist() for i in range(3)]
    out = []
    for j in range(9):
        for f, g in enumerate(groups):
            home = g[j]
            donor = [v for v in g if v!=home]
            a,b,c = map(int,rng.choice(donor,3,replace=False))
            order = rng.permutation(READERS).tolist()
            split = rng.permutation(READERS).tolist()
            half = rng.permutation(READERS).tolist()
            out.append(dict(home=home, fold=f, donors=[a,b,c], last="ABC"[(j+f+2)%3],
                            suffix=("AB","CA","BB")[(j+f)%3], masks=[order[:2],order[2:5]],
                            points=order[-2:], split=[split[:2],half[:2]],
                            minority=[split[-1],half[-1]], blend=half[1:3], shuffle=split))
    return out


def assignments(p, t):
    home = p["home"]
    a,b,c = [p["donors"][j] for j in ((0,1,2) if t==0 else (1,2,0))]
    masks = dict(quiet=(),dense=READERS,sparse=[p["points"][t]],switch=p["masks"][t])
    result = {m:{s:[(a if s in slots else home,1.)] for s in READERS} for m,slots in masks.items()}
    result["minority"] = {s:[(b if s==p["minority"][t] else a,1.)] for s in READERS}
    result["split"] = {s:[(b if s in p["split"][t] else a,1.)] for s in READERS}
    result["triple"] = {s:[((a,b,c)[(p["shuffle"].index(s)+t)%3],1.)] for s in READERS}
    result["blend"] = {s:[(a,.8),(b,.2)] if s==p["blend"][0] else
                         [(a,.55),(b,.45)] if s==p["blend"][1] else [(a,1.)] for s in READERS}
    return result


def source_truth(code, home):
    truth = {}
    for m,scope in code.items():
        named = {str(s):[(PREFIXES[i],a) for i,a in terms] for s,terms in scope.items() if terms != [(home,1.)]}
        count = len({p for terms in named.values() for p,_ in terms})
        truth[m] = dict(slots=sorted(map(int,named)), source_count=count, sources=named,
                        kind="blend" if any(len(q)>1 for q in named.values()) else
                        "quiet" if not named else "single" if count==1 else "mixed")
    return truth


def tokens(model,row,symbol):
    return torch.full((WIDTH,1),row["ids"]["ABC".index(symbol)],device=model.device)


def packed_endpoint(y,h,row,heads,t):
    data = endpoint(y,h,row,heads,t)
    return [data[k] for k in ("native","post_check","post","mass")]


@torch.no_grad()
def capture(model,reader,heads,row,start,bank,clean,case):
    cache = fork_cache(start,torch.zeros(WIDTH,dtype=torch.long),model.device)
    alpha = torch.zeros(len(reader.layers),device=model.device)
    observations, targets, truth = [], [], []
    for t,symbol in enumerate(case["suffix"]):
        code = assignments(case,t)
        patch = {}
        for s in READERS:
            v = clean[s].expand(WIDTH,-1,-1,-1).clone()
            for m,lane in LANES.items():
                terms = code[m][s]
                value = bank[s][terms[0][0]] if len(terms)==1 else sum(bank[s][i].float()*a for i,a in terms)
                v[lane] = value.to(v)
            patch[s,"values"] = v
        sample = Sample()
        h,y,cache,_ = reader.forward(tokens(model,row,symbol),cache,positions(row),source=patch,alpha=alpha,
                                     capture=False,observers={s:sample.at(s) for s in READERS})
        observations.append(sample)
        targets.append(packed_endpoint(y,h,row,heads,t+1))
        truth.append(source_truth(code,case["home"]))
    return observations,targets,truth


def read_frames(sensor,clean,lexical,blends,order,penalty):
    # Calculate each reader's packet features once; a partial frame can consume
    # only entries belonging to its opened prefix.
    info, decoded, mixtures = {},{},{}
    for s in READERS:
        rows,values = decode_window({s:sensor.packets[s]},clean,lexical)
        info[s] = rows
        decoded[s] = values[s]
        mixtures[s] = infer_blend(decoded[s],blends[s])
    budget_frames, value_frames = {},{}
    for k in BUDGETS:
        seen = order[:k]
        data, payload = {},{}
        for mode,lane in LANES.items():
            sensors = {}
            for s in seen:
                sensors.update(info[s][lane].get("sensors",{}))
            record = aggregate(sensors)
            active,local,choices = candidates(record)
            selected = select(choices,penalty)
            data[mode] = dict(**record,opened=seen,local=local,partition=selected,
                              mixtures={s:mixtures[s][lane] for s in active},
                              one_source=choices[0][2] if choices else {})
            payload[mode] = {s:decoded[s][lane] for s in seen}
        budget_frames[k] = data
        value_frames[k] = payload
    return budget_frames,value_frames


@torch.no_grad()
def replay(model,heads,row,start,clean,carried,suffix):
    cache = fork_cache(start,torch.zeros(WIDTH,dtype=torch.long),model.device)
    out = []
    for t,symbol in enumerate(suffix):
        bundle = {}
        for s in READERS:
            anchor = clean[s][0]
            values = [torch.stack([stage[m].get(s,anchor) for m in MODES]) for stage in carried]
            home = anchor.expand_as(values[0])
            bundle[s,"values"] = torch.cat([home if r[t] is None else values[r[t]] for r in RECIPES])
        overwrite(cache,row,READERS,bundle,field="values")
        h,y,cache = read_forward(model,tokens(model,row,symbol),cache=cache,use_cache=True)
        out.append([v.reshape(len(RECIPES),len(MODES),*v.shape[1:]) for v in packed_endpoint(y,h,row,heads,t+1)])
    return out


@torch.no_grad()
def run_case(model,reader,heads,rows,banks,case,fit,pre,post):
    identity = PREFIXES[case["home"]]+case["last"]
    row = rows[identity]
    _,_,start = read_forward(model,row["tokens"][None],use_cache=True)
    raw = columns(start,row,READERS)
    clean = {s:raw[s,"values"] for s in READERS}
    bank = lens_bank(banks,READERS,case["last"],model.device)
    for s in READERS:
        bank[s][case["home"]] = clean[s][0]
    train = (FOLDS != case["fold"]).to(model.device)
    early = short_patches(bank,READERS,train)
    lex = {s:novelty_model(bank,s,train,early) for s in READERS}
    blends = {s:blend_fit(early[s],bank[s],train) for s in READERS}
    sensors,native,truth = capture(model,reader,heads,row,start,bank,clean,case)
    per_stage = [read_frames(q,clean,lex,blends,fit["presence"]["order"],fit["partition"]["penalty"]) for q in sensors]
    plans_by_mode,table,decisions = {},{},{}
    for mode in LANES:
        frames = {k:[s[0][k][mode] for s in per_stage] for k in BUDGETS}
        plans_by_mode[mode] = budgets_for(frames,fit["effect"],fit["presence"])
    for k in BUDGETS:
        structures = [s[0][k] for s in per_stage]
        values = [s[1][k] for s in per_stage]
        decisions[k] = structures
        data = replay(model,heads,row,start,clean,values,case["suffix"])
        table[k] = [[x.tolist() for x in r[:2]] for r in data]
    write(pre,dict(receiver=identity,fold=case["fold"],suffix=case["suffix"],budget=plans_by_mode,
                   decisions=decisions, forecasts=table,
                   blend_cutoffs={str(s):blends[s]["cutoff"] for s in READERS}))
    actual = [{m:{s:q.raw[s][LANES[m]] for s in READERS} for m in MODES} for q in sensors]
    truth_endpoints = replay(model,heads,row,start,clean,actual,case["suffix"])
    max_delta = max(float((x[1]-y[[LANES[m] for m in MODES]]).abs().max())
                    for a,b in zip(truth_endpoints,native,strict=True) for x,y in zip(a[:2],b[:2],strict=True))
    write(post,dict(receiver=identity,truth=truth,physical=[[x.tolist() for x in r] for r in truth_endpoints],
                    factual_max_probability_difference=max_delta))
    print("Precommitted multi-source trace",identity,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path,default=Path("results/inkling_adaptive_reader/run"))
    p.add_argument("--limit",type=int,choices=range(1,28),default=27)
    p.add_argument("--calibrate-blends",action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    old = read(a.previous/"commitments.jsonl")
    settings = json.loads((a.previous/"frozen.json").read_text())
    fit = {str(f):dict(effect=fit_effect(old,f),partition=fit_partitions(old,settings,f),
                       presence=settings["policies"][str(f)]) for f in range(3)}
    runs = plans()[:a.limit]
    (a.out/"frozen.json").write_text(json.dumps(dict(seed=SEED,cases=runs,fit=fit,modes=MODES,lanes=LANES,
        source_sha256={name:hashlib.sha256((a.previous/name).read_bytes()).hexdigest()
                       for name in ("commitments.jsonl","frozen.json")},
        checkpoint=json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())["commit"]),
        indent=2,allow_nan=False)+"\n")
    print("Frozen omission-error bounds and partition penalties",
          {f:(r["effect"]["residual"],r["partition"]["penalty"]) for f,r in fit.items()},flush=True)
    model,rows,_,_ = load_inputs(Path("runs/inkling_chat_pilot/manifest.json"),Path("results/inkling_belief_transport"))
    heads = torch.load("results/inkling_reconstruct/depth3/posterior_heads.pt",weights_only=True)
    with budget(model,3):
        reader = EvidenceReader(model)
        assert tuple(cache_layers(model.model.language_model.config,3)[:6])==READERS
        banks = gather_banks(model,rows,[p+l for p in PREFIXES for l in "ABC"],READERS)
        if a.calibrate_blends:
            leaveout_blend_thresholds(banks,model.device,a.out)
            return
        with ((a.out/"commitments.jsonl").open("x",buffering=1) as pre,
              (a.out/"measurements.jsonl").open("x",buffering=1) as post):
            for case in runs:
                run_case(model,reader,heads,rows,banks,case,fit[str(case["fold"])],pre,post)


@torch.no_grad()
def leaveout_blend_thresholds(banks,device,out):
    table = {}
    for fold in range(3):
        table[str(fold)] = {}
        allowed = (FOLDS != fold).to(device)
        for last in "ABC":
            bank = lens_bank(banks,READERS,last,device)
            score = {s:[] for s in READERS}
            for i in torch.where(allowed)[0].tolist():
                mask = allowed.clone()
                mask[i] = False
                prototypes = short_patches(bank,READERS,mask)
                for s in READERS:
                    observed = bank[s][i:i+1,:,:2].float().transpose(1,2).flatten(1).double()
                    gain = fit_blend(observed,blend_model(prototypes[s]))["gain"].item()
                    score[s].append(gain)
            table[str(fold)][last] = {s:dict(sample=q, threshold=float(np.quantile(q,.95)))
                                      for s,q in score.items()}
    (out/"blend_thresholds.json").write_text(json.dumps(table,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
