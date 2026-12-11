"""Audit hidden evidence schedules under causal reader budgets in three-pass Inkling."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import torch

from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_heldout_sources import FOLDS
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_summed_semantics import view_fit
from inkling_summed_trace import ALPHABET, PREFIXES, fit_chart, projected_endpoint
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit, weighted_reads
from phase0.analysis.inkling import budget

MODES = ("quiet", "ordered", "reversed", "sparse", "delayed", "carry", "mosaic", "complement")
ALTERNATIVES = ("whole", "remove_first", "remove_second", "reverse")
# Each comparison uses the same text continuation.
COUNTERFACTUALS = ((None, None), (0, 1), (None, 1), (0, None), (1, 0))
REPLAY_CASES = ("ordered", "reversed", "sparse", "delayed", "carry")
CHANGE_FLOOR = .002
EARLY_TOLERANCE = .02


def write(sink, record):
    sink.write(json.dumps(record, allow_nan=False) + "\n")


def plans():
    result = []
    for fold in range(3):
        peers = torch.where(FOLDS == fold)[0].tolist()
        for i, home in enumerate(peers):
            result.append(dict(fold=fold, home=home, a=peers[(i + 2) % 9], b=peers[(i + 4) % 9],
                               last=ALPHABET[(i + fold) % 3], suffix=("AC", "BA", "CC")[(i + fold) % 3]))
    return result


def lens_bank(banks, slots, last, device):
    return {s: torch.cat([banks[p + last][s] for p in PREFIXES]).to(device) for s in slots}


def short_patches(pool, slots, keep):
    heads = {}
    for slot in slots:
        heads[slot] = []
        index = torch.where(keep)[0].tolist()
        for pos in (0, 1):
            prefixes = sorted({PREFIXES[j][:pos + 1] for j in index})
            mats = []
            for p in prefixes:
                ids = [i for i in index if PREFIXES[i].startswith(p)]
                mats.append(pool[slot][ids, :, pos].float().flatten(1).mean(0))
            if len(mats) != 3 ** (pos + 1):
                raise RuntimeError("Shorter prefixes must have support in the fitting sample")
            heads[slot].append((prefixes, torch.stack(mats)))
    return heads


def novelty_model(pool, slot, fit, short):
    # Leave one prefix out of templates. Compare the best final-column match
    # consistent with its earlier context against the best unconditional match.
    data = pool[slot][:, :, 2].float().flatten(1)
    train = torch.where(fit)[0].tolist()
    d = torch.cdist(data[fit], data[fit], compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(torch.inf)
    gaps = []
    for row, i in enumerate(train):
        allowed = [r for r, j in enumerate(train) if j != i and PREFIXES[j][:2] == PREFIXES[i][:2]]
        gaps.append(d[row, allowed].min() - d[row].min())
    limit = float(torch.quantile(torch.stack(gaps), .95))
    return dict(data=data[fit], prefix=[PREFIXES[x] for x in train],
                limit=limit, early=short[slot], chart=fit_chart(pool, [slot], fit))


class Mixed:
    """Target construction. Its lane and donor metadata never enter the observer."""

    def __init__(self, active, mosaic, alternate):
        self.active, self.mosaic, self.alternate = active, mosaic, alternate

    def values(self, slot, weights, gate, projection, matrix, clean, donor):
        output = donor.clone()
        idx = MODES.index("mosaic")
        output[idx, :, 2] = self.mosaic[slot][0, :, 2]
        loc = slice(MODES.index("complement"), MODES.index("complement") + 1)
        output[loc] = matched_value_edit(weights[loc], gate[loc], projection, matrix.float(), clean[loc],
                                         self.alternate[slot], torch.full((1,), 2, device=clean.device))
        return torch.where(self.active[slot][:, None, None, None], output, clean)

    def write(self, slot, x):
        return x


class Sample:
    def __init__(self):
        self.packets, self.raw = {}, {}

    def at(self, slot):
        def capture(weights, gate, matrix, used):
            self.packets[slot] = (weights, weighted_reads(weights, used).sum(1))
            self.raw[slot] = used
        return capture


def decode_window(packets, home, lexical):
    """The observer is passed the selected sites' packets, a home bank, and fitted readers."""
    selected, active, evidence = {}, {}, {}
    for s, (w, p) in packets.items():
        # The inversion uses only the three recorded head mixtures. No second
        # query is assumed to have a stable copy of this trial's unknown source.
        b, h, j = w.shape
        shape = (b, h // j, j, p.shape[-1] // h)
        v, condition = view_fit([(w, p)], shape, rounded=False)
        v = v.to(home[s])
        anchor = home[s]
        rel = (v.float() - anchor.float()).flatten(1).norm(dim=1) / anchor.float().flatten(1).norm(dim=1)
        act = rel > CHANGE_FLOOR
        selected[s] = torch.where(act[:, None, None, None], v, anchor)
        active[s] = act
        helper = lexical[s]
        early = []
        for j, (names, reference) in enumerate(helper["early"]):
            sample = v[:, :, j].float().flatten(1)
            d = torch.cdist(sample, reference, compute_mode="donot_use_mm_for_euclid_dist")
            val, k = d.min(dim=1)
            early.append((names, k.tolist(), (val / sample.norm(dim=1).clamp_min(1e-8)).tolist()))
        center, weight, bias = helper["chart"][2]
        x = v[:, :, 2].float().flatten(1)
        prediction = (x - center) @ weight + bias
        distances = torch.cdist(x, helper["data"], compute_mode="donot_use_mm_for_euclid_dist")
        prefix = [early[1][0][i] for i in early[1][1]]
        same = torch.tensor([[q.startswith(t) for q in helper["prefix"]] for t in prefix], device=x.device)
        gap = distances.masked_fill(~same, torch.inf).min(1).values - distances.min(1).values
        evidence[s] = dict(
            prefix=prefix, scores=prediction[:, 3:].tolist(), relative_delta=rel.tolist(),
            early_error=[max(x, y) for x, y in zip(early[0][2], early[1][2], strict=True)],
            gap=gap.tolist(), gap_limit=helper["limit"], condition=condition.tolist(),
        )
    records = []
    for i in range(len(next(iter(active.values())))):
        observed = [k for k in selected if bool(active[k][i])]
        if not observed:
            records.append(dict(slots=[], source=None, accepted=True))
            continue
        votes = [evidence[k]["prefix"][i] for k in observed]
        prefix = max(sorted(set(votes)), key=votes.count)
        pooled = [sum(evidence[k]["scores"][i][j] for k in observed) for j in range(3)]
        label = prefix + ALPHABET[max(range(3), key=pooled.__getitem__)]
        stable = [evidence[k]["early_error"][i] <= EARLY_TOLERANCE
                  and evidence[k]["gap"][i] <= evidence[k]["gap_limit"] for k in observed]
        accepted = votes.count(prefix) == len(votes) and sum(stable) > len(stable) / 2
        records.append(dict(slots=observed, source=label, accepted=accepted,
                            sensors={str(k): {q: v[i] if isinstance(v, list) else v for q,v in evidence[k].items()}
                                     for k in observed}))
    return records, selected


@torch.no_grad()
def replay(model, row, heads, start, slots, payload, token_path):
    n = len(REPLAY_CASES)
    cache = fork_cache(start, torch.zeros(n * len(COUNTERFACTUALS), dtype=torch.long), model.device)
    result = []
    for t in range(2):
        vals = {}
        for s in slots:
            home, first, second = payload[s]
            vals[s, "values"] = torch.stack([home if u[t] is None else (first, second)[u[t]]
                                             for u in COUNTERFACTUALS]).flatten(0, 1)
        overwrite(cache, row, slots, vals, field="values")
        tokens = torch.full((n * len(COUNTERFACTUALS), 1), row["ids"][ALPHABET.index(token_path[t])],
                            device=model.device)
        h, z, cache = read_forward(model, tokens, cache=cache, use_cache=True)
        x = endpoint(z, h, row, heads, t + 1)
        a = {k: v.unflatten(0, (len(COUNTERFACTUALS), n)) for k,v in x.items()}
        result.append(a)
    return result


def as_payload(first, second, anchor, slots):
    chosen = [MODES.index(k) for k in REPLAY_CASES]
    return {s: (anchor[s].expand(len(chosen), -1, -1, -1),
                first.get(s, anchor[s].expand(len(MODES), -1, -1, -1))[chosen],
                second.get(s, anchor[s].expand(len(MODES), -1, -1, -1))[chosen]) for s in slots}


@torch.no_grad()
def mask_trial(model, row, heads, data, banks, slots):
    _, _, start = read_forward(model, row["tokens"][None], use_cache=True)
    clean = columns(start, row, slots)
    donor = banks[PREFIXES[data["a"]] + data["last"]]
    masks = [(), slots, *combinations(slots, 3)]
    cache = fork_cache(start, torch.zeros(len(masks), dtype=torch.long), model.device)
    override = { (s, "values"): torch.cat([donor[s].to(model.device) if s in m else clean[s, "values"]
                                          for m in masks]) for s in slots}
    overwrite(cache, row, slots, override, field="values")
    token = torch.full((len(masks), 1), row["ids"][ALPHABET.index(data["suffix"][0])], device=model.device)
    h, z, _ = read_forward(model, token, cache=cache, use_cache=True)
    y = projected_endpoint(endpoint(z, h, row, heads, 1))
    # The shared recipient baseline cancels in the signed-effect error.
    err = (50 * (y[2:] - y[1]).abs().unflatten(1,(2,3)).sum(-1))
    return dict(fold=data["fold"], receiver=PREFIXES[data["home"]]+data["last"], masks=masks[2:],
                errors=err.tolist(), full_effect=(50*(y[1]-y[0]).abs().unflatten(-1,(2,3)).sum(-1)).tolist())


def design(data, slots):
    a, b, home = (data[k] for k in ("a", "b", "home"))
    single = (slots[(home + 1) % len(slots)],)
    triple = tuple(slots[i % len(slots)] for i in range(home, home + 3))
    first = [(home, ()), (a, slots), (b, slots), (a, single), (home, ()), (a, slots), (a, slots), (a, slots)]
    second = [(home, ()), (b, slots), (a, slots), (b, triple), (b, triple), (home, ()), (a, slots), (a, slots)]
    return (first, second)


@torch.no_grad()
def capture_factual(model, reader, row, heads, plan, banks, slots):
    _, _, start = read_forward(model, row["tokens"][None], use_cache=True)
    home = plan["home"]
    q = columns(start, row, slots)
    anchor = {s: q[s, "values"] for s in slots}
    pool = lens_bank(banks, slots, plan["last"], model.device)
    keep = (FOLDS != plan["fold"]).to(model.device)
    for s in slots:
        pool[s][home] = anchor[s][0]
    tape = design(plan, slots)
    nodes, reads = [], []
    cache = fork_cache(start, torch.zeros(len(MODES), dtype=torch.long), model.device)
    alpha = torch.zeros(len(reader.layers), device=model.device)
    for stage, spec in enumerate(tape):
        sources = { (s, "values"): torch.stack([pool[s][j] if s in at else anchor[s][0] for j, at in spec]) for s in slots}
        active = {s: torch.tensor([s in at for _, at in spec], device=model.device) for s in slots}
        other = plan["b"] if PREFIXES[plan["a"]][:2] != PREFIXES[plan["b"]][:2] else next(
            j for j, p in enumerate(PREFIXES) if FOLDS[j] == plan["fold"] and p[:2] != PREFIXES[plan["a"]][:2])
        alternative = {s: pool[s][other:other + 1] for s in slots}
        comp = {s: pool[s][plan["a"]:plan["a"] + 1] for s in slots}
        token = torch.full((len(MODES), 1), row["ids"][ALPHABET.index(plan["suffix"][stage])], device=model.device)
        sensor = Sample()
        h, z, cache, _ = reader.forward(token, cache, positions(row), source=sources, alpha=alpha, capture=False,
                                       observers={s: sensor.at(s) for s in slots}, tap=Mixed(active, alternative, comp))
        nodes.append(endpoint(z, h, row, heads, stage + 1))
        reads.append(sensor)
    return start, anchor, pool, keep, tape, nodes, reads


@torch.no_grad()
def evaluate(model, reader, row, heads, plan, banks, slots, masks, pre, post):
    start, anchor, pool, keep, tape, nodes, reads = capture_factual(model, reader, row, heads, plan, banks, slots)
    # Only the held-fold recipient's own value was replaced in the library.
    short = short_patches(pool, slots, keep)
    lex = {s: novelty_model(pool, s, keep, short) for s in slots}
    home = plan["home"]
    observed, predictions = {}, {}
    for name, keep in masks.items():
        d = [decode_window({s: sensor.packets[s] for s in keep}, anchor, lex) for sensor in reads]
        observed[name] = [d[0][0], d[1][0]]
        guesses = as_payload(d[0][1], d[1][1], anchor, slots)
        p = replay(model, row, heads, start, slots, guesses, plan["suffix"])
        predictions[name] = [[x[k].tolist() for k in ("native", "post_check")] for x in p]
    ident = PREFIXES[home] + plan["last"]
    write(pre, dict(receiver=ident, fold=plan["fold"], suffix=plan["suffix"], observations=observed, replay=predictions))
    actual_payload = as_payload(reads[0].raw, reads[1].raw, anchor, slots)
    measured = replay(model, row, heads, start, slots, actual_payload, plan["suffix"])
    reference = [[x[k].tolist() for k in ("native", "post_check", "post", "mass")] for x in measured]
    factual = max(float((x["native"][1] - y["native"][[MODES.index(k) for k in REPLAY_CASES]]).abs().max())
                  for x,y in zip(measured, nodes, strict=True))
    truth = [[dict(source=PREFIXES[j] if at and name not in ("mosaic", "complement") else None,
                   slots=at, category=name if name in ("mosaic", "complement") else ("coherent" if at else "quiet"))
              for name, (j, at) in zip(MODES,spec,strict=True)] for spec in tape]
    write(post, dict(receiver=ident, truth=truth, replay=reference, max_factual_probability_delta=factual))
    print("Committed and checked", ident, flush=True)


@torch.no_grad()
def matched_factual(model, reader, row, heads, case, banks, slots, masks):
    start, anchor, pool, keep, _, native, reads = capture_factual(model, reader, row, heads, case, banks, slots)
    short = short_patches(pool, slots, keep)
    lex = {s: novelty_model(pool, s, keep, short) for s in slots}
    values = {"direct": [s.raw for s in reads]}
    for key in ("all", "causal3"):
        values[key] = [decode_window({s: a.packets[s] for s in masks[key]}, anchor, lex)[1] for a in reads]
    differences = {}
    for name, plan in values.items():
        cache = fork_cache(start, torch.zeros(len(MODES), dtype=torch.long), model.device)
        out = []
        for t, recorded in enumerate(plan):
            override = {(s,"values"): recorded.get(s, anchor[s].expand(len(MODES), -1, -1, -1)) for s in slots}
            overwrite(cache, row, slots, override, field="values")
            token = torch.full((len(MODES), 1), row["ids"][ALPHABET.index(case["suffix"][t])], device=model.device)
            h, z, cache = read_forward(model, token, cache=cache, use_cache=True)
            out.append((50 * (projected_endpoint(endpoint(z, h, row, heads, t + 1))
                              - projected_endpoint(native[t])).abs().unflatten(-1, (2, 3)).sum(-1)).tolist())
        differences[name] = out
    return dict(receiver=PREFIXES[case["home"]] + case["last"], modes=MODES, difference_points=differences)


def learned_masks(calibration, slots):
    results = {}
    for f in range(3):
        train = [r for r in calibration if r["fold"] != f]
        masks = train[0]["masks"]
        quality = torch.tensor([r["errors"] for r in train]).mean((0,2))
        best = int(quality.argmin())
        results[f] = dict(masks={"all":slots, "causal3":masks[best], "early3":slots[:3],
                                 "late3":slots[-3:], "interleaved3":slots[::2]},
                          training=[r["receiver"] for r in train], scores=quality.tolist())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=27)
    parser.add_argument("--matched-settings", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out
    model, rows, _, _ = load_inputs(Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport"))
    heads = torch.load("results/inkling_reconstruct/depth3/posterior_heads.pt", weights_only=True)
    with budget(model, 3):
        reader = EvidenceReader(model)
        slots = cache_layers(model.model.language_model.config, 3)[:6]
        cases = plans()
        banks = gather_banks(model, rows, [p+last for p in PREFIXES for last in ALPHABET], slots)
        if args.matched_settings is not None:
            settings = json.loads(args.matched_settings.read_text())
            with (out / "factual_layout.jsonl").open("x", buffering=1) as stream:
                for i in (0, 1, 2, 9, 10, 11, 21, 22, 23):
                    case = cases[(i % 3) * 9 + i // 3]
                    row = rows[PREFIXES[case["home"]] + case["last"]]
                    info = matched_factual(model, reader, row, heads, case, banks, slots,
                                           settings["selected"][str(case["fold"])]["masks"])
                    write(stream, info)
                    print("Checked matched layout", info["receiver"], flush=True)
            return
        with (out / "mask_fit.jsonl").open("x", buffering=1) as stream:
            fit = []
            for c in cases:
                row = rows[PREFIXES[c["home"]] + c["last"]]
                r = mask_trial(model, row, heads, c, banks, slots)
                fit.append(r)
                write(stream, r)
        frozen = learned_masks(fit, slots)
        (out / "settings.json").write_text(json.dumps(dict(cases=cases, modes=MODES, alternatives=ALTERNATIVES,
            counterfactuals=COUNTERFACTUALS, replay_cases=REPLAY_CASES, selected=frozen, limit=args.limit,
            change_floor=CHANGE_FLOOR, early_tolerance=EARLY_TOLERANCE), indent=2) + "\n")
        print("Reader masks frozen", {k:v["masks"] for k,v in frozen.items()}, flush=True)
        with ((out / "commitments.jsonl").open("x", buffering=1) as pre,
              (out / "measurements.jsonl").open("x", buffering=1) as post):
            for i in range(min(args.limit, len(cases))):
                case = cases[(i % 3) * 9 + i // 3]
                row = rows[PREFIXES[case["home"]] + case["last"]]
                evaluate(model, reader, row, heads, case, banks, slots, frozen[case["fold"]]["masks"], pre, post)


if __name__ == "__main__":
    main()
