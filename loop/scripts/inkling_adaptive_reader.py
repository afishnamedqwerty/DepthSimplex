"""Test cost and causal fidelity of adaptively opening blinded Inkling readers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from inkling_adaptive_policy import METHODS, READERS, RISK, aggregate, confidence, fit_policy, risk_for, stop_budget
from inkling_blind_reader_replay import Sample, decode_window, lens_bank, novelty_model, short_patches, write
from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_heldout_sources import FOLDS
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_summed_trace import PREFIXES
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader
from phase0.analysis.inkling import budget

SEED = 62419
COHERENT = ("whole", "scatter", "localized", "delayed", "carry")
NOVEL = ("striped", "minority", "blend")
MODES = ("quiet", *COHERENT, *NOVEL)
LANES = dict(zip(MODES, (0, 5, 6, 7, 8, 9, 1, 2, 3), strict=True))
RECIPES = ((None, None), (0, 1), (None, 1), (0, None), (1, 0))
COMPARE = ("whole", "drop_first", "drop_second", "reverse")
WIDTH = len(COHERENT) * len(RECIPES)


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def plans(slots):
    rng = np.random.default_rng(SEED)
    families = [np.flatnonzero(FOLDS.numpy() == f).tolist() for f in range(3)]
    plan = []
    for i in range(9):
        for f, names in enumerate(families):
            home = names[i]
            donor_pool = [z for z in names if z != home and PREFIXES[z][:2] != PREFIXES[home][:2]]
            a, b = map(int, rng.choice(donor_pool, 2, replace=False))
            scope = rng.permutation(slots).tolist()
            lone = int(rng.choice(slots))
            delayed = sorted(rng.choice(slots, int(rng.integers(1, 4)), replace=False).tolist())
            plan.append(dict(fold=f, home=home, a=a, b=b, last="ABC"[(i+f+1)%3],
                             suffix=("BC","AA","CB")[(i+f)%3], lone=lone,
                             disjoint=[sorted(scope[:2]), sorted(scope[2:5])], delayed=delayed,
                             minority=[int(rng.choice(slots)), int(rng.choice(slots))]))
    return plan


def assignment(plan, slots, time):
    a, b = (plan["a"], plan["b"]) if time == 0 else (plan["b"], plan["a"])
    home = plan["home"]
    partial_mask = dict(scatter=[plan["lone"]] if time == 0 else plan["disjoint"][1],
                        localized=plan["disjoint"][time], delayed=[] if time == 0 else plan["delayed"],
                        carry=slots if time == 0 else [], whole=slots)
    code, truth = {}, {}
    for k, scope in partial_mask.items():
        code[k] = {s: (a if s in scope else home, None) for s in slots}
        truth[k] = dict(source=PREFIXES[a] if scope else None, slots=scope,
                        category="coherent" if scope else "quiet")
    code["quiet"] = {s:(home,None) for s in slots}
    truth["quiet"] = dict(source=None, slots=[], category="quiet")
    for k in NOVEL:
        for s in slots:
            swapped = (s % 2 != time) if k == "striped" else s == plan["minority"][time]
            code.setdefault(k, {})[s] = (a,b) if k == "blend" else (b if swapped else a,None)
        truth[k] = dict(source=None, slots=slots, category=k)
    return code, truth


def tokens(model, row, symbol):
    return torch.full((WIDTH,1), row["ids"]["ABC".index(symbol)], device=model.device)


class PacketAccess:
    """A benchmark broker. Each policy's frame only includes its opened packets."""

    def __init__(self, packets, clean, lexical):
        self.packets = packets
        self.clean = clean
        self.lexical = lexical
        self.cache = {}

    def open(self, slot):
        if slot not in self.cache:
            report, selected = decode_window({slot: self.packets[slot]}, self.clean, self.lexical)
            self.cache[slot] = report, selected[slot]
        return self.cache[slot]

    def frame(self, lane, order):
        sensors = {}
        for s in order:
            reports, _ = self.open(s)
            sensors.update(reports[lane].get("sensors", {}))
        return aggregate(sensors)

    def selected(self, lane, order):
        return {s: self.open(s)[1][lane] for s in order}


@torch.no_grad()
def factual(model, reader, row, heads, start, slots, bank, clean, plan):
    cache = fork_cache(start, torch.zeros(WIDTH,dtype=torch.long), model.device)
    alpha = torch.zeros(len(reader.layers), device=model.device)
    observed, truths, nodes = [], [], []
    for t, symbol in enumerate(plan["suffix"]):
        code, truth = assignment(plan, slots, t)
        destination = {}
        for s in slots:
            patch = clean[s].expand(WIDTH,-1,-1,-1).clone()
            for m in MODES:
                a, b = code[m][s]
                value = bank[s][a] if b is None else torch.lerp(bank[s][a].float(), bank[s][b].float(), .35).to(patch)
                patch[LANES[m]] = value
            destination[s,"values"] = patch
        sample = Sample()
        h,z,cache,_ = reader.forward(tokens(model,row,symbol), cache, positions(row), source=destination,
                                     alpha=alpha, capture=False, observers={s:sample.at(s) for s in slots})
        observed.append(sample)
        truths.append(truth)
        nodes.append(endpoint(z,h,row,heads,t+1))
    return observed, truths, nodes


@torch.no_grad()
def replay(model, row, heads, start, slots, clean, values, suffix):
    n = len(COHERENT)
    cache = fork_cache(start, torch.zeros(WIDTH,dtype=torch.long), model.device)
    outputs = []
    for t, symbol in enumerate(suffix):
        destination = {}
        for s in slots:
            home = clean[s].expand(n,-1,-1,-1)
            x,y = values[s]
            banks = (x,y)
            destination[s,"values"] = torch.cat([home if r[t] is None else banks[r[t]] for r in RECIPES])
        overwrite(cache,row,slots,destination,field="values")
        h,z,cache = read_forward(model,tokens(model,row,symbol),cache=cache,use_cache=True)
        out = endpoint(z,h,row,heads,t+1)
        outputs.append({k:v.reshape(len(RECIPES),n,*v.shape[1:]) for k,v in out.items()})
    return outputs


def payload(recovered, clean, slots):
    return {s: [torch.stack([d[k].get(s,clean[s][0]) for k in COHERENT]) for d in recovered] for s in slots}


@torch.no_grad()
def run_case(model, reader, row, heads, plan, all_banks, slots, fit, pre, post):
    _,_,start = read_forward(model,row["tokens"][None],use_cache=True)
    x = columns(start,row,slots)
    clean = {s:x[s,"values"] for s in slots}
    bank = lens_bank(all_banks,slots,plan["last"],model.device)
    for s in slots:
        bank[s][plan["home"]] = clean[s][0]
    allowed = (FOLDS != plan["fold"]).to(model.device)
    short = short_patches(bank,slots,allowed)
    lexical = {s:novelty_model(bank,s,allowed,short) for s in slots}
    observed, truths, native = factual(model,reader,row,heads,start,slots,bank,clean,plan)
    accesses = [PacketAccess(s.packets,clean,lexical) for s in observed]
    identity = dict(receiver=PREFIXES[plan["home"]]+plan["last"], fold=plan["fold"], suffix=plan["suffix"])
    decisions, forecasts = {}, {}
    order = fit["order"]
    for method in METHODS:
        output, recovered = [], []
        for access in accesses:
            records, snapshots = {}, {}
            for mode, lane in LANES.items():
                frames = {}
                def frame_at(k):
                    if k not in frames:
                        frames[k] = access.frame(lane, order[:k])
                    return frames[k]
                k = stop_budget(method,fit,frame_at)
                r = frame_at(k)
                records[mode] = dict(**r, **confidence(r,fit,k), opened=order[:k], omission_risk=risk_for(fit,k,r))
                if mode in COHERENT:
                    snapshots[mode] = access.selected(lane,order[:k])
            output.append(records)
            recovered.append(snapshots)
        decisions[method] = output
        replayed = replay(model,row,heads,start,slots,clean,payload(recovered,clean,slots),plan["suffix"])
        forecasts[method] = [[r[k].tolist() for k in ("native","post_check")] for r in replayed]
    write(pre,dict(**identity,decisions=decisions,replay=forecasts))
    actual = [{k:{s:sample.raw[s][LANES[k]] for s in slots} for k in COHERENT} for sample in observed]
    targets = replay(model,row,heads,start,slots,clean,payload(actual,clean,slots),plan["suffix"])
    missing = [(r[k][1]-f[k][[LANES[m] for m in COHERENT]]).abs().max().item()
               for r,f in zip(targets,native,strict=True) for k in ("native","post_check")]
    measured = [[r[k].tolist() for k in ("native","post_check","post","mass")] for r in targets]
    write(post,dict(**identity,truth=truths,physical=measured,matched_factual_max=max(missing)))
    print("Precommitted and verified", identity["receiver"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--previous", type=Path, default=Path("results/inkling_blind_reader_replay/run"))
    p.add_argument("--limit", type=int, default=27)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    prev = args.previous
    settings = json.loads((prev/"settings.json").read_text())
    fit = fit_policy(read(prev/"commitments.jsonl"),read(prev/"measurements.jsonl"),settings,read(prev/"mask_fit.jsonl"))
    cases = plans(READERS)[:args.limit]
    (args.out/"frozen.json").write_text(json.dumps(dict(seed=SEED, risk=RISK, policies=fit, cases=cases,
        modes=MODES, coherent=COHERENT, recipes=RECIPES, lanes=LANES, checkpoint=json.loads(
            Path("runs/inkling_chat_pilot/manifest.json").read_text())["commit"],
        training_sha256={name:hashlib.sha256((prev/name).read_bytes()).hexdigest()
                         for name in ("commitments.jsonl","measurements.jsonl","mask_fit.jsonl","settings.json")}),
        indent=2,allow_nan=False)+"\n")
    print("Frozen opening order and confidence gates", {f:r["order"] for f,r in fit.items()}, flush=True)
    model,rows,_,_ = load_inputs(Path("runs/inkling_chat_pilot/manifest.json"),Path("results/inkling_belief_transport"))
    heads = torch.load("results/inkling_reconstruct/depth3/posterior_heads.pt",weights_only=True)
    with budget(model,3):
        reader = EvidenceReader(model)
        slots = cache_layers(model.model.language_model.config,3)[:6]
        assert tuple(slots)==READERS
        banks = gather_banks(model,rows,[p+l for p in PREFIXES for l in "ABC"],slots)
        with ((args.out/"commitments.jsonl").open("x",buffering=1) as pre,
              (args.out/"measurements.jsonl").open("x",buffering=1) as post):
            for c in cases:
                row = rows[PREFIXES[c["home"]]+c["last"]]
                run_case(model,reader,row,heads,c,banks,slots,fit[str(c["fold"])],pre,post)


if __name__ == "__main__":
    main()
