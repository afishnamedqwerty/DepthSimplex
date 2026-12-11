"""Score scratchpad corruption, reconvergent arithmetic, and the analytic regime screen."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
import torch
from transformers import AutoTokenizer

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import save
from inkling_operator_milestones import arithmetic_rows, integer_slot
from inkling_tail_audit import alias, surface
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint

WIDTH = 8
OPERATIONS = ("add 2", "double the current number", "add 4")
ARMS = ("censored", "truthful_scratchpad", "wrong_scratchpad")


def apply(index, x):
    return (x + 2, 2 * x, x + 4)[index]


def reconvergent():
    routes = ((0, 1), (1, 2), (1, 0), (2, 1))
    rows = []
    for x in range(50, 74):
        assert apply(1,x+2) == apply(2,2*x) and 2*x != x+2
        for first, second in routes:
            mid = apply(first,x)
            final = apply(second,mid)
            wrong = next(y for y in (mid + 1, mid - 1, mid + 3)
                         if len({y, final, apply(second,y)}) == 3)
            reverse = apply(first,apply(second,x))
            assert reverse != final
            rows.append(dict(initial=x, sequence=(first,second), intermediate=mid, final=final,
                             wrong=wrong, corrupt_final=apply(second,wrong), reverse_final=reverse))
    return rows


def scratchpad_prompt(tok, row, arm):
    one, two = [OPERATIONS[i] for i in row["sequence"]]
    question = f"Start with {row['initial']}. First, {one}. Then, {two}. Give the final integer only."
    assistant = {"role":"assistant", "content":"The final integer is"}
    if arm != "censored":
        value = row["intermediate"] if arm == "truthful_scratchpad" else row["wrong"]
        assistant["reasoning_content"] = f"After the first operation, the number is {value}."
    rendered = tok.apply_chat_template([{"role":"user","content":question},assistant],tokenize=False,
                                       reasoning_effort="none",continue_final_message=True)
    if (arm!="censored") != ("<|content_thinking|>" in rendered):
        raise ValueError("The arithmetic prefill is not in the intended channel")
    return rendered


@torch.no_grad()
def score_prompts(model, jobs):
    buckets = defaultdict(list)
    for meta, tokens, ids in jobs:
        buckets[len(tokens)].append((meta,tokens,ids))
    for group in buckets.values():
        for offset in range(0,len(group),WIDTH):
            live = group[offset:offset+WIDTH]
            rows = live + [live[-1]]*(WIDTH-len(live))
            tokens = torch.stack([r[1] for r in rows]).to(model.device)
            logits = model(input_ids=tokens,use_cache=False,logits_to_keep=2).logits[:len(live)].float().cpu()
            for (meta,tokens,ids),(previous,logit) in zip(live,logits,strict=True):
                yield meta, tokens, ids, previous, logit


def arithmetic(model,tok,rows,arms=ARMS):
    jobs=[]
    for row in rows:
        values=list(dict.fromkeys([row[k] for k in ("final","wrong","corrupt_final","intermediate","initial","reverse_final")]))
        if len({row["final"],row["wrong"],row["corrupt_final"]})!=3:
            raise ValueError("The corruption outcomes overlap")
        for arm in arms:
            tokens,ids=integer_slot(tok,scratchpad_prompt(tok,row,arm),values)
            jobs.append(((row,arm,values),tokens,ids))
    records=[]
    for (row,arm,values),tokens,ids,previous,logit in score_prompts(model,jobs):
        index=int(logit.argmax())
        given=next((v for i,v in zip(ids,values,strict=True) if i==index),None)
        kind={row["final"]:"true_answer",row["wrong"]:"echo",row["corrupt_final"]:"apply_second_to_wrong"}.get(given,"other")
        records.append(dict(**row,arm=arm,choice=given,classification=kind,greedy_token=tok.decode([index]),
                            greedy_space=int(previous.argmax())==int(tokens[-1]), answer_mass=float(logit.softmax(-1)[ids[0]])))
    arms_summary = {arm: dict(Counter(r["classification"] for r in records if r["arm"]==arm)) for arm in arms}
    strata={arm:{f"{u},{v}":dict(Counter(r["classification"] for r in records
                                       if r["arm"]==arm and tuple(r["sequence"])==(u,v)))
                 for u,v in sorted({tuple(r["sequence"]) for r in rows})} for arm in arms}
    passed=all(arms_summary[arm].get("true_answer",0)/len(rows)>=0.9
               for arm in ("censored","truthful_scratchpad") if arm in arms)
    return dict(arms=arms_summary,strata=strata,native_competence_pass=passed,records=records)


HMM = Path("results/inkling_operator_milestones/analytic_order_matched.json")
HEADER = (
    "A stream uses A=0, B=1, C=2. The same secret number, either 0 or 1, is used throughout. "
    "In each group of three, the first two letters are independent and uniform. "
    "The third letter is chosen so the sum of all three numbers modulo 3 equals the secret number, "
    "except for occasional noise. Infer the secret number from previous groups. "
    "Continue the stream with the next letter. Observations:"
)


def regime_jobs(tok,rows):
    jobs=[]
    for i,r in enumerate(rows):
        for mode,word in enumerate(r["histories"]):
            for cut in ("immediate","delayed"):
                seq = word if cut=="immediate" else word+r["common_suffix"]
                tokens,ids=candidate_ids(tok,HEADER+" "+" ".join(seq),"ABC")
                jobs.append(((i,mode,cut),tokens,ids))
    return jobs


def probes(tok, rows, immediate, aliases):
    vectors=defaultdict(list)
    for j,row in enumerate(rows):
        for mode,word in enumerate(row["histories"]):
            view=immediate[j,mode]
            top=dict(zip(view["top_ids"],view["top_mass"],strict=True))
            probabilities=view["buckets"]
            vectors["answer_buckets"].append({str(i):v for i,v in enumerate(probabilities)})
            exact=view["exact_alias"]
            vectors["exact_alias_and_answers"].append({str(i):v for i,v in enumerate(probabilities)}
                                                      | {f"alias_{i}":v for i,v in zip(aliases,exact,strict=True)})
            vectors["top32"].append({str(i):v for i,v in top.items()})
            vectors["formatting_only"].append({str(i):v for i,v in top.items()
                                               if re.fullmatch(r"[^\w]*",tok.decode([i]))})
            grams=surface(word,3)
            simple={k:v for k,v in grams.items() if k.startswith(("n1_","n2_","first_","last_"))}
            vectors["surface_1_2grams"].append(simple)
            vectors["surface_run_statistics"].append(simple | {k:grams[k] for k in ("longest_run","repetitions")})
            vectors["surface_through_3grams"].append(grams)
    results={}
    labels=np.tile([0,1],len(rows))
    train=np.repeat([r["split"]=="design" for r in rows],2)
    for name,views in vectors.items():
        if not any(views[i] for i in np.flatnonzero(train)):
            results[name]=dict(auc=0.5,orientation_free_auc=0.5)
            continue
        clf=make_pipeline(DictVectorizer(),MaxAbsScaler(),LogisticRegression(max_iter=1000,random_state=0))
        clf.fit([views[i] for i in np.flatnonzero(train)],labels[train])
        belief=clf.predict_proba([views[i] for i in np.flatnonzero(~train)])[:,1]
        auc=float(roc_auc_score(labels[~train],belief))
        results[name]=dict(auc=auc,orientation_free_auc=max(auc,1-auc))
    return results


def hmm_screen(model,tok,out):
    fixture=json.loads(HMM.read_text())["cases"]
    pick=np.random.default_rng(719886).choice(len(fixture),60,replace=False)
    rows=[dict(fixture[i],split="design" if j<30 else "test") for j,i in enumerate(pick)]
    plan_path=out/"regime_plan.json"
    plan=dict(header=HEADER,pairs=rows)
    if plan_path.exists():
        if json.loads(plan_path.read_text())!=plan:
            raise ValueError("The saved regime cohort differs from the frozen design")
    else:
        save(plan_path,plan)
    canon=candidate_ids(tok,HEADER,"ABC")[1]
    aliases=sorted(i for i in set(tok.get_vocab().values()) if i not in canon
                   and alias(tok.decode([i],clean_up_tokenization_spaces=False)))
    immediate,delayed={},{}
    for (pair,mode,cut),_,ids,_,logit in score_prompts(model,regime_jobs(tok,rows)):
        if ids!=canon:
            raise ValueError("The answer token IDs moved")
        full=logit.softmax(-1)
        normalized=logit[ids].softmax(-1)
        if cut=="immediate":
            best=full.topk(32)
            immediate[pair,mode]=dict(top_ids=best.indices.tolist(),top_mass=best.values.tolist(),
                                      exact_alias=full[aliases].tolist(),
                                      buckets=full[ids].tolist()+[float(1-full[ids].sum())])
        else:
            delayed[pair,mode]=dict(p=normalized.tolist(),answer_mass=float(full[ids].sum()))
    audit=probes(tok,rows,immediate,aliases)
    records=[]
    for j,r in enumerate(rows):
        a,b=[np.asarray(delayed[j,m]["p"]) for m in (0,1)]
        direction=np.asarray(r["delayed"][1])-r["delayed"][0]
        signs=np.where(np.abs(direction)>1e-10,np.sign(direction),0)
        signed=50*float((b-a)@signs)
        records.append(dict(**r,native_tv=float(50*np.abs(a-b).sum()),signed_native_tv=signed,
                            symbol_mass=min(delayed[j,m]["answer_mass"] for m in (0,1)),
                            native_immediate=[immediate[j,m] for m in (0,1)],
                            delayed_forecasts=[a.tolist(),b.tolist()]))
    test=[r for r in records if r["split"]=="test"]
    strong=sum(r["signed_native_tv"]>=15 and r["symbol_mass"]>=0.35 for r in test)
    median_signed=float(np.median([r["signed_native_tv"] for r in test]))
    decision=strong>=len(test)/2 and median_signed>=15 and all(audit[m]["orientation_free_auc"]<=0.60
                                                             for m in ("top32","exact_alias_and_answers","formatting_only"))
    return dict(rows=records,probe=audit,alias_ids=aliases,test=dict(pairs=len(test),qualified_15_tv=strong,
                 median_native_tv=float(np.median([r["native_tv"] for r in test])),
                 median_signed_native_tv=median_signed),
                go=decision)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--arm",choices=("scratchpad","regime"),required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    mf=json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok=AutoTokenizer.from_pretrained(mf["packed_snapshot"])
    model=load_checkpoint(mf["commit"],mf["packed_snapshot"],cpu_expert_layers=CPU_EXPERT_LAYERS)
    float32_arithmetic(model)
    with budget(model,3):
        if a.arm=="scratchpad":
            runs=(("arithmetic_implicit",arithmetic_rows(range(26,50)),ARMS),
                  ("arithmetic_reconvergent",reconvergent(),ARMS))
            for name,rows,arms in runs:
                path=a.out/f"{name}.json"
                if path.exists():
                    continue
                result=arithmetic(model,tok,rows,arms)
                save(path,result)
                print(name,result["arms"],flush=True)
        else:
            result=hmm_screen(model,tok,a.out)
            save(a.out/"regime_screen.json",result)
            print(result["test"],result["probe"],"go",result["go"],flush=True)


if __name__=="__main__":
    main()
