"""Prospective span-level K/V discovery on the disjoint Mess3 method-check cohort."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_coda_localization import append, effect, install_read, job, read_lines
from inkling_cue_mattr import fork_cache
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import Replay, prefill, tv
from inkling_native_matching import save
from inkling_symmetric_operator import SYMBOLS, messages
from inkling_two_pass import candidate_ids, read_forward
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk

SOURCE = Path("results/inkling_nonergodic_four_bucket_matching")
DESIGN_FAMILIES = {"AAAB", "ABAA", "ABAB", "ABBB"}
SPANS = ((0, 4), (4, 8), (0, 8))
WIDTH = 13
TOP = 5
K_GRID = (4, 8, 12, 24, 36, 48)
OMISSION = 2.0


def cohort():
    rows = json.loads((SOURCE / "evaluation.json").read_text())["pairs"]
    design = [r for r in rows if r["qualified"] and set(r["families"]) <= DESIGN_FAMILIES]
    test_all = [r for r in rows if set(r["families"]).isdisjoint(DESIGN_FAMILIES)]
    tests = [r for r in test_all if r["qualified"]]
    quiet = [r for r in test_all if not r["qualified"]]
    rng = np.random.default_rng(7669)
    controls = [quiet[i] for i in rng.choice(len(quiet), 4, replace=False)]
    archived = json.loads(Path("results/inkling_nonergodic_macro_shadow/cohort.json").read_text())["cases"]
    archived_words = {w for r in archived for w in r["histories"]}
    if archived_words & {w for r in design + tests + controls for w in r["histories"]}:
        raise ValueError("A prefix was already used for physical screening")
    return design, tests + controls


def operator_cohort(root):
    plan = json.loads((root / "plan.json").read_text())
    evaluation = json.loads((root / "evaluation.json").read_text())
    if not json.loads((root / "gate.json").read_text())["passes"] or evaluation["cohorts"]["test"]["native_qualified"] < 35:
        raise ValueError("The frozen operator run must pass its vocabulary and 35-pair competence gates")
    forecasts = json.loads((root / "delayed.json").read_text())
    admitted = {r["group"] for r in evaluation["results"] if r["native_qualified"]}

    def compile_pair(row):
        p, q = (np.asarray(arm["probabilities"]) for arm in forecasts[str(row["group"])])
        name = " ".join(row["tags"])
        return dict(histories=[f"{name} mode 0", f"{name} mode 1"], families=[name], operator=row,
                    qualified=row["group"] in admitted, direction=(q - p).tolist())

    design = [compile_pair(r) for r in plan["design"] if r["group"] in admitted][:5]
    if len(design) != 5:
        raise ValueError("The operator run did not supply five qualifying design pairs")
    test = [compile_pair(r) for r in plan["held_out"] if r["group"] in admitted]
    return design, test


class OperatorReplay(Replay):
    """Run Query 2 on two token-aligned bindings with clean cue and register spans."""

    def __init__(self, model, tokenizer, pair, width):
        self.model = model
        self.core = model.model.language_model
        self.width = width
        self.ids = torch.arange(width, device=model.device)
        prompts = [tokenizer.apply_chat_template(messages(pair["operator"], mode, 2, 4, balanced=True, separated=True),
                                                 tokenize=False, reasoning_effort="none", continue_final_message=True)
                   for mode in (0, 1)]
        (factual, self.abcs), (donor, alternatives) = [candidate_ids(tokenizer, p, SYMBOLS) for p in prompts]
        if factual.shape != donor.shape or self.abcs != alternatives or not torch.equal(factual[-2:], donor[-2:]):
            raise ValueError("Operator pair has unequal token cuts or answer IDs")
        neutral, *other = [self.span(tokenizer, p) for p in prompts]
        if neutral != other[0]:
            raise ValueError("Operator roles do not occupy the same token spans")
        self.origin = neutral[0][0]
        end = neutral[-1][1] - self.origin
        self.spans = tuple((a - self.origin, b - self.origin) for a, b in neutral) + ((0, end),)
        self.full_span = (0, end)
        self.tokens = factual[-2:].to(model.device).expand(width, -1).contiguous()
        with torch.no_grad():
            one = prefill(model, factual[:-2][None], 1)
            self.initial = fork_cache(one, torch.zeros_like(self.ids), model.device)
            self.donor = prefill(model, donor[:-2][None], 1)
        cfg = self.core.config
        self.start, self.end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
        self.layers = tuple(range(self.end - cfg.n_layers_per_attn_res_block, self.end))

    @staticmethod
    def span(tokenizer, text):
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        ranges = (("Tags in order:", ". Use the first tag only."),
                  ("The operand register contains", ". Retain it"),
                  ("The check register contains", ". Report the check"))
        result = []
        for opening, closing in ranges:
            start = text.rindex(opening)
            end = text.index(closing, start)
            indexes = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
            result.append((indexes[0], indexes[-1] + 1))
        return tuple(result)


def init_replay(model, tokenizer, pair, width=None):
    if "operator" in pair:
        return OperatorReplay(model, tokenizer, pair, width or 5)
    run = Replay(model, tokenizer, pair, width or WIDTH, {})
    run.spans, run.full_span = SPANS, (0, 8)
    return run


def candidates(run):
    cfg = run.core.config
    scopes = run.scope_layers()
    lookup = {i: i for i in range(cfg.num_hidden_layers)}
    for name in ("pass2", "pass3"):
        lookup.update(zip(scopes[name], range(run.start, run.end), strict=True))
    sites = [(lookup[i], i) for i in sorted(lookup)]
    groups = {(f"{i}:{a}-{b}"): ((l, i, a, b),) for l, i in sites for a, b in run.spans}
    for name, layers in (("coda", scopes["coda"]), ("core_all", scopes["core_all"]),
                         ("core_coda", scopes["core_all"] + scopes["coda"]),
                         ("all", scopes["all_cache"])):
        groups[name] = tuple((lookup[i], i, *run.full_span) for i in layers)
    return sites, groups


def before_final(run):
    with torch.no_grad():
        cache, run.initial = run.initial, None
        for token in run.tokens[:, :-1].unbind(1):
            _, _, cache = read_forward(run.model, token[:, None], cache=cache, use_cache=True)
        return cache


def fork(run, checkpoint):
    return fork_cache(checkpoint, run.ids, run.model.device)


def output(run, cache):
    return read_forward(run.model, run.tokens[:, -1:], cache=cache, use_cache=True)[1]


def factual_features(run, checkpoint, sites, groups):
    """Differentiate two scalar readouts with respect to factual attention writes."""
    tape = {}
    gates, routers = [], []

    def tap(physical):
        def capture(module, args, kwargs, out):
            index = physical + kwargs.get("cache_offset", 0)
            vectors, weights = out
            if not vectors.requires_grad:
                vectors = vectors.detach().requires_grad_(True)
            with torch.no_grad():
                coeff = weights[0, :, -1].float()
                values = repeat_kv(kwargs["cache"].layers[index].values[:1].float(), module.num_key_value_groups)[0]
                factual = (coeff.unsqueeze(-1) * values).sum(1)
                local = {}
                gain = states[physical]
                for a, b in run.spans:
                    span = slice(run.origin + a, run.origin + b)
                    probabilities = coeff[:, span]
                    mass = probabilities.sum(1)
                    numerator = (probabilities[..., None] * values[:, span]).sum(1)
                    renorm = (mass[:, None] * factual - numerator) / (1 - mass[:, None]).clamp_min(1e-5)
                    delta = (renorm.flatten() * gain) @ module.o_proj.linear.weight.float().T
                    deletion = (-numerator.flatten() * gain) @ module.o_proj.linear.weight.float().T
                    local[a, b] = (delta, deletion, float(mass.mean()))
                tape[index] = (vectors, local)
            return vectors, weights
        return capture

    def out_gain(physical):
        def capture(module, args, result):
            states[physical] = result[0, -1].detach().float().sigmoid()
        return capture

    def router(module, args, out):
        score = module.score_fn(out[0]) + module.e_score_correction_bias
        top = score[0].topk(module.top_k + 1).values
        routers.append((top[-2] - top[-1] + 1e-3).log())

    def gate(module, args, out):
        gates.append(out[0, -1].float().tanh().square().mean())

    states = {}
    with torch.enable_grad(), ExitStack() as stack:
        for physical in sorted({l for l, _ in sites}):
            layer = run.core.layers[physical]
            hooks = ((layer.self_attn.o_proj.gate_proj, out_gain(physical)), (layer.mlp.gate, router))
            for module, function in hooks:
                stack.callback(module.register_forward_hook(function).remove)
            stack.callback(layer.self_attn.register_forward_hook(tap(physical), with_kwargs=True).remove)
            for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                if hasattr(layer, name):
                    item = getattr(layer, name)
                    for sub in (item.forget_gate_proj, item.message_gate_proj):
                        stack.callback(sub.register_forward_hook(gate).remove)
        z = output(run, fork(run, checkpoint))[0, run.abcs]
        top = z.detach().topk(2).indices
        nodes = tuple(tape[i][0] for _, i in sites)
        target = torch.autograd.grad(z[top[0]] - z[top[1]], nodes, retain_graph=True, allow_unused=True)
        margin = torch.autograd.grad(sum(routers), nodes, retain_graph=bool(gates), allow_unused=True)
        gain = torch.autograd.grad(sum(gates), nodes, allow_unused=True) if gates else [None] * len(nodes)
    grads = dict(zip((i for _, i in sites), zip(target, margin, gain, strict=True), strict=True))
    features = {}
    for name, cells in groups.items():
        norm = mass = projection = renorm_projection = narrowing = gate_shift = 0.0
        for _, index, a, b in cells:
            renorm, delete, attention = tape[index][1][a, b]
            dy, dm, dg = (g[0, -1].detach().float() if g is not None else torch.zeros_like(renorm)
                          for g in grads[index])
            norm += float(delete.norm())
            mass += attention
            projection += float(dy @ delete)
            renorm_projection += float(dy @ renorm)
            narrowing += float(-(dm @ renorm))
            gate_shift += float(dg @ renorm)
        count = len(cells)
        features[name] = dict(projected=abs(projection), renorm=abs(renorm_projection), write=norm / count,
                              attention=mass / count, router=max(0.0, narrowing), gate=abs(gate_shift),
                              recency=sum(b + 0.01 * a for _, _, a, b in cells) / count)
    return features


def rank(features, seed):
    names = ("projected", "renorm", "write", "attention", "recency", "router", "gate")
    order = {mode: sorted(features, key=lambda k: (-features[k][mode], len(k), k)) for mode in names}
    pos = {mode: {k: i for i, k in enumerate(order[mode], 1)} for mode in order}
    order["fusion"] = sorted(features, key=lambda k: (-sum(1 / (20 + pos[m][k])
                                                          for m in ("renorm", "router", "gate")), k))
    order["random"] = np.random.default_rng(seed).permutation(list(features)).tolist()
    return order


@contextmanager
def transient_update(run, cache, selections, *, alpha=None):
    """Replace only the K/V returned to the selected reader; leave stored cache rows factual."""
    initial_update = cache.update
    edits = defaultdict(list)
    for lane, cells in selections.items():
        for layer, index, start, end in cells:
            edits[index].append((lane, slice(run.origin + start, run.origin + end)))
    positions = {i: j for j, i in enumerate(sorted(edits))}

    def update(key, value, index, *args, **kwargs):
        factual_keys, factual_values = initial_update(key, value, index, *args, **kwargs)
        if index not in edits:
            return factual_keys, factual_values
        ks, vs = factual_keys.clone(), factual_values.clone()
        donor = run.donor.layers[index]
        for lane, span in edits[index]:
            dk, dv = donor.keys[0, :, span], donor.values[0, :, span]
            if alpha is None:
                ks[lane, :, span], vs[lane, :, span] = dk, dv
            else:
                weight = alpha[positions[index]]
                ks[lane, :, span] = factual_keys[lane, :, span] * (1 - weight) + dk * weight
                vs[lane, :, span] = factual_values[lane, :, span] * (1 - weight) + dv * weight
        return ks, vs

    cache.update = update
    try:
        yield cache
    finally:
        del cache.update


@torch.no_grad()
def physical(run, checkpoint, selections, *, native=False, restore=False):
    cache = fork(run, checkpoint)
    if not native:
        with transient_update(run, cache, selections):
            return output(run, cache)
    hook = install_read(run, [job((1, l, index, pos), lane) for lane, cells in selections.items()
                              for l, index, a, b in cells for pos in range(a, b)], restored=restore)
    with ExitStack() as stack:
        hook(stack, 1, cache)
        return output(run, cache)


def full_keys(run, sites):
    a, b = run.full_span
    return [f"{i}:{a}-{b}" for _, i in sites]


def grouped_inputs(run, features, sites):
    rows = [features[key] for key in full_keys(run, sites)]
    vals = np.log1p(np.array([list(x.values()) for x in rows]))
    vals = (vals - vals.mean(0)) / (vals.std(0) + 1e-5)
    coordinates = np.array([[l / 23, i >= 24, i >= 36, l >= 18] for l, i in sites], dtype=float)
    return torch.tensor(np.c_[vals, coordinates], dtype=torch.float32)


def train_mask(model, tokenizer, pairs):
    """Fit nested masks with exact signed-output omission loss on disjoint design histories."""
    weights = torch.nn.Parameter(torch.zeros(11, device=model.device))
    optimizer = torch.optim.Adam([weights], lr=0.07)
    design = []
    for pair in pairs:
        run = init_replay(model, tokenizer, pair, width=1)
        checkpoint = before_final(run)
        sites, groups = candidates(run)
        features = factual_features(run, checkpoint, sites, groups)
        x = grouped_inputs(run, features, sites).to(model.device)
        with torch.no_grad():
            target = physical(run, checkpoint, {0: groups["all"]})[0, run.abcs].softmax(-1)
        design.append((run, checkpoint, sites, groups, x, target))
    history = []
    for t in range(8 * len(design)):
        run, checkpoint, _, groups, x, target = design[t % len(design)]
        k = (4, 8, 12, 24)[(t // len(design)) % 4]
        alpha = sigmoid_topk(x @ weights, k)
        cache = fork(run, checkpoint)
        with transient_update(run, cache, {0: groups["all"]}, alpha=alpha):
            logits = output(run, cache)
        forecast = logits[0, run.abcs].softmax(-1)
        loss = (forecast - target).square().sum() + 1e-5 * weights.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    return weights.detach(), history


def nested(run, checkpoint, sites, groups, features, weights, *, seeded):
    x = grouped_inputs(run, features, sites).to(run.model.device)
    keys = full_keys(run, sites)
    by = {
        "group_mattr": torch.argsort(x @ weights, descending=True, stable=True).tolist(),
        "attention": sorted(range(len(sites)), key=lambda j: -features[keys[j]]["attention"]),
        "random": np.random.default_rng(seeded).permutation(len(sites)).tolist(),
    }
    selections = {}
    for method, ordering in by.items():
        for k in K_GRID:
            selections[method, k] = tuple(groups["all"][i] for i in ordering[:k])
    results = {}
    full = physical(run, checkpoint, {1: groups["all"]})
    full_p = full[1, run.abcs].softmax(-1)
    packet_size = run.width - 2
    for t in range(0, len(selections), packet_size):
        packet = list(selections.items())[t:t + packet_size]
        logits = physical(run, checkpoint, {i: row for i, (_, row) in enumerate(packet, 1)})
        for i, ((method, k), _) in enumerate(packet, 1):
            error = float(tv(logits[i, run.abcs].softmax(-1) - full_p))
            results.setdefault(method, {})[k] = error
    return results


def design_stopping(model, tokenizer, pairs, weights):
    records = []
    for pair in pairs:
        run = init_replay(model, tokenizer, pair)
        checkpoint = before_final(run)
        sites, groups = candidates(run)
        feat = factual_features(run, checkpoint, sites, groups)
        records.append(nested(run, checkpoint, sites, groups, feat, weights, seeded=977))
    chosen = {name: next(k for k in K_GRID if max(r[name][k] for r in records) <= OMISSION)
              for name in records[0]}
    return chosen, records


def nominated_groups(groups, order, seed):
    wanted = {name for a in order.values() for name in a[:TOP]}
    unseen = sorted(set(groups) - wanted - {"all"})
    random_sample = np.random.default_rng(seed).choice(unseen, size=min(12, len(unseen)), replace=False).tolist()
    return wanted, unseen, random_sample


def audit_pair(model, tokenizer, pair, weights, calibration, sink, commitments, seed, frozen=None):
    start = perf_counter()
    run = init_replay(model, tokenizer, pair)
    checkpoint = before_final(run)
    sites, groups = candidates(run)
    feat = factual_features(run, checkpoint, sites, groups)
    order = rank({k: v for k, v in feat.items() if k != "all"}, seed)
    full_span = full_keys(run, sites)
    score = (grouped_inputs(run, feat, sites).to(model.device) @ weights).tolist()
    order["group_mattr"] = sorted(full_span, key=dict(zip(full_span, score, strict=True)).__getitem__, reverse=True)
    order["full_span_attention"] = sorted(full_span, key=lambda k: -feat[k]["attention"])
    wanted, unseen, sampled = nominated_groups(groups, order, seed)
    nomination = dict(histories=pair["histories"], families=pair["families"], top={k: v[:TOP] for k,v in order.items()},
                      physical_untested=len(unseen) - len(sampled), sampled=sampled,
                      inclusion_probability=len(sampled) / len(unseen), features=feat)
    if frozen is None:
        append(commitments, nomination)
    elif any(frozen[key] != nomination[key] for key in ("histories", "top", "sampled")):
        raise ValueError("A resumed case disagrees with its saved nomination")
    # The natural donor direction enters after all nominations and sample positions are committed.
    reference = torch.tensor(pair["direction"], device=model.device)
    clean = physical(run, checkpoint, {})
    base_p = clean[0, run.abcs].softmax(-1)
    if float(tv(clean[0].softmax(-1) - clean[-1].softmax(-1))) > 0.05:
        raise RuntimeError("Duplicate factual lanes disagree")
    scored = {}
    keys = sorted(wanted | set(sampled))
    packet_size = run.width - 2
    for t in range(0, len(keys), packet_size):
        packet = keys[t:t + packet_size]
        selections = {i: groups[k] for i, k in enumerate(packet, 1)}
        predicted = physical(run, checkpoint, selections)
        if float(tv(predicted[0].softmax(-1) - clean[0].softmax(-1))) > 0.05:
            raise RuntimeError("The intervention changed an unedited lane")
        passes = []
        for i, k in enumerate(packet, 1):
            signed = predicted[i, run.abcs].softmax(-1) - base_p
            scored[k] = effect(signed[None], reference)
            scored[k]["read_sites"] = len(groups[k])
            if scored[k]["qualifies"]:
                passes.append(k)
        if passes:
            actual = physical(run, checkpoint, selections, native=True)
            restored = physical(run, checkpoint, selections, native=True, restore=True)
            se = tv(predicted.softmax(-1) - actual.softmax(-1))
            re = tv(restored.softmax(-1) - clean.softmax(-1))
            for i, k in enumerate(packet, 1):
                if k in passes:
                    scored[k].update(shadow_error=float(se[i]), restoration_error=float(re[i]))
    nested_scores = nested(run, checkpoint, sites, groups, feat, weights, seeded=977)
    append(sink, dict(histories=pair["histories"], families=pair["families"], clean_pair_qualified=pair["qualified"],
                      candidates=scored, nested=nested_scores,
                      calibrated_errors={k: nested_scores[k][calibration[k]] for k in nested_scores},
                      elapsed_seconds=perf_counter() - start))
    print("Prospective groups", *pair["histories"], len(scored), sum(x["qualifies"] for x in scored.values()), flush=True)


def attach_directions(rows):
    forecasts = json.loads((SOURCE / "delayed_forecasts.json").read_text())
    for row in rows:
        factual, donor = [np.asarray(forecasts[w + row["common_suffix"]]["probabilities"]) for w in row["histories"]]
        row["direction"] = (donor - factual).tolist()


def survival(model, tokenizer, out, pool):
    audited = read_lines(out / "group_effects.jsonl")
    by = {tuple(p["histories"]): p for p in pool}
    with (out / "standalone_bf16.jsonl").open("x") as sink:
        for r in audited:
            hits = [(k, v) for k, v in r["candidates"].items() if v["qualifies"]
                    and max(v["shadow_error"], v["restoration_error"]) <= 0.05]
            if not hits:
                continue
            run = init_replay(model, tokenizer, by[tuple(r["histories"])], width=1)
            ck = before_final(run)
            _, groups = candidates(run)
            clean = physical(run, ck, {})
            for k, target in hits:
                selection = {0: groups[k]}
                p = physical(run, ck, selection)
                n = physical(run, ck, selection, native=True)
                restore = physical(run, ck, selection, native=True, restore=True)
                response = effect(p[0, run.abcs].softmax(-1)[None] - clean[0, run.abcs].softmax(-1)[None],
                                  torch.tensor(target["signed"][-1], device=model.device))
                se, re = (float(tv(a.softmax(-1) - b.softmax(-1))[0]) for a, b in ((p, n), (restore, clean)))
                append(sink, dict(histories=r["histories"], candidate=k, **response, shadow_error=se,
                                  restoration_error=re, survived=response["qualifies"] and max(se, re) <= 0.05))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--operator", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    design, tests = operator_cohort(a.operator) if a.operator else cohort()
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    cpu_layers = (*CPU_EXPERT_LAYERS, 21, 22, 23) if a.operator else CPU_EXPERT_LAYERS
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=cpu_layers)
    with budget(model, 3):
        if a.bf16:
            survival(model, tok, a.out, tests)
            save(a.out / "precision_complete.json", dict(pairs=len(tests)))
            return
        float32_arithmetic(model)
        if a.smoke:
            run = init_replay(model, tok, tests[0], width=1)
            ck = before_final(run)
            sites, groups = candidates(run)
            print(factual_features(run, ck, sites, groups)["coda"], flush=True)
            alpha = torch.tensor([0.5] * len(sites), device=model.device, requires_grad=True)
            cache = fork(run, ck)
            with transient_update(run, cache, {0: groups["all"]}, alpha=alpha):
                logits = output(run, cache)
            print(torch.autograd.grad(logits[0, run.abcs[0]], alpha)[0].norm(), flush=True)
            return
        fit, tune = design[:3], design[3:]
        plan = a.out / "plan.json"
        spans = ("cue", "operand", "check", "complete target turn") if a.operator else SPANS
        data = dict(fit=fit, calibration=tune, test=tests, spans=spans, top_k=TOP, nested_grid=K_GRID,
                    tolerance=OMISSION, timing="final forced suffix token",
                    cohort=("Held-out token-balanced operators" if a.operator else
                            "Archived natural contrasts prequalify cases; physical effects are fresh."))
        if not plan.exists():
            save(plan, data)
        elif json.loads(plan.read_text()) != json.loads(json.dumps(data)):
            raise ValueError("The frozen group-evaluation plan changed")
        if not a.operator:
            attach_directions(tests)
        masks = a.out / "design_masks.json"
        if masks.exists():
            saved = json.loads(masks.read_text())
            calibration = saved["frozen_budget"]
            learned = torch.tensor(saved["weights"], device=model.device)
        else:
            learned, history = train_mask(model, tok, fit)
            calibration, curves = design_stopping(model, tok, tune, learned)
            save(masks, dict(weights=learned.cpu().tolist(), loss=history,
                             frozen_budget=calibration, design_errors=curves))
        effects, commits = a.out / "group_effects.jsonl", a.out / "commitments.jsonl"
        done = read_lines(effects) if effects.exists() else []
        frozen = read_lines(commits) if commits.exists() else []
        if not len(done) <= len(frozen) <= len(done) + 1:
            raise ValueError("Inconsistent continuation counts for the prospective group log")
        with effects.open("a") as sink, commits.open("a") as c:
            for i, pair in enumerate(tests):
                if i < len(done):
                    if done[i]["histories"] != pair["histories"]:
                        raise ValueError("The frozen test order changed")
                    continue
                audit_pair(model, tok, pair, learned, calibration, sink, c, 1457 + i,
                           frozen=frozen[i] if i < len(frozen) else None)


if __name__ == "__main__":
    main()
