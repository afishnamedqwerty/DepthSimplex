"""Represent independent, shared, and blended Mess3 evidence across readers."""

from itertools import combinations
import numpy as np
import torch

from inkling_adaptive_reader import assignment
from inkling_adaptive_policy import READERS
from inkling_summed_trace import PREFIXES

PREFIX2 = tuple(sorted({p[:2] for p in PREFIXES}))
PENALTIES = (.05,.20,.50,1.,2.,4.,8.)
SETS = {k: np.array(list(combinations(range(len(PREFIXES)),k))) for k in (1,2,3)}


def lexical_cost(rows):
    cost = []
    for r in rows:
        score = np.asarray(r["scores"])
        drop = score.max() - score
        cost.append([2 * sum(a != b for a,b in zip(p[:2],r["prefix"],strict=True))
                     + drop["ABC".index(p[-1])] for p in PREFIXES])
    return np.asarray(cost)


def candidates(frame):
    slots = sorted(map(int,frame.get("sensors",{})))
    if not slots:
        return slots, {}, []
    c = lexical_cost([frame["sensors"][str(s)] for s in slots])
    local = dict(zip(slots,[PREFIXES[j] for j in c.argmin(1)],strict=True))
    options = []
    for k in range(1,min(3,len(slots))+1):
        selections = SETS[k]
        by_set = c[:, selections]
        which = int(by_set.min(-1).sum(0).argmin())
        chosen = by_set[:,which].argmin(1)
        name = [PREFIXES[selections[which,x]] for x in chosen]
        score = float(by_set[:,which].min(1).sum())
        options.append((k, score, dict(zip(slots,name,strict=True))))
    return slots, local, options


def select(options, penalty):
    if not options:
        return {}
    return min(options,key=lambda z:z[1]+(z[0]-1)*penalty)[-1]


def fit_partitions(records, setting, fold):
    lookup = {PREFIXES[p["home"]]+p["last"]:p for p in setting["cases"]}
    train = []
    for r in records:
        if r["fold"] == fold:
            continue
        case = lookup[r["receiver"]]
        if case["fold"] != r["fold"]:
            raise ValueError("Source-fold mismatch")
        for t,frame in enumerate(r["decisions"]["all"]):
            recipe, truth = assignment(case, READERS, t)
            for mode, labels in recipe.items():
                if mode == "blend" or not truth[mode]["slots"]:
                    continue
                tag = "mixed" if mode in ("minority","striped") else "single"
                expected = {s:PREFIXES[labels[s][0]] for s in truth[mode]["slots"]}
                _, _, options = candidates(frame[mode])
                train.append((tag,expected,options))
    quality = {}
    for penalty in PENALTIES:
        by_kind = {"mixed":[],"single":[]}
        for tag, expected, options in train:
            estimate = select(options,penalty)
            site = sum(estimate.get(s) == y for s,y in expected.items()) / len(expected)
            family = len(set(estimate.values())) == len(set(expected.values()))
            by_kind[tag].append(.6*site + .4*family)
        quality[str(penalty)] = float(np.mean([np.mean(z) for z in by_kind.values()]))
    winner = max(PENALTIES,key=lambda x:quality[str(x)])
    return dict(penalty=winner,quality=quality,n=len(train))


def blend_model(early):
    prototypes = torch.cat([early[0][1].repeat_interleave(3,0),early[1][1]],dim=1).double()
    first, second = torch.triu_indices(len(prototypes),len(prototypes),offset=1,device=prototypes.device)
    a,b = prototypes[first], prototypes[second]
    return dict(prototypes=prototypes, first=first,second=second,origin=a, direction=b-a)


def blend_fit(early, bank, train):
    p = blend_model(early)
    observed = bank[train,:,:2].float().transpose(1,2).flatten(1).double()
    control = fit_blend(observed,p)
    p["cutoff"] = float(torch.quantile(control["gain"],.95))
    return p


def fit_blend(z, model):
    a, d = model["origin"], model["direction"]
    dz = z[:,None] - a
    fraction = ((dz*d).sum(-1)/d.square().sum(-1).clamp_min(1e-12)).clamp(.10,.90)
    d2 = (dz-fraction[...,None]*d).square().sum(-1)
    best,index = d2.min(1)
    single = (z[:,None]-model["prototypes"]).square().sum(-1).min(1).values
    gain = (single-best)/z.square().sum(1).clamp_min(1e-12)
    return dict(gain=gain, index=index, fraction=fraction.gather(1,index[:,None])[:,0])


def infer_blend(selected, model):
    z = selected[:,:,:2].float().transpose(1,2).flatten(1).double()
    d = fit_blend(z, model)
    return [dict(prefixes=(PREFIX2[model["first"][j]],PREFIX2[model["second"][j]]), other=float(w),
                 gain=float(g), flagged=float(g)>model["cutoff"])
            for j,w,g in zip(d["index"].tolist(),d["fraction"].tolist(),d["gain"].tolist(),strict=True)]
