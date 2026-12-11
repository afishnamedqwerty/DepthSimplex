"""Verify and score scoped Depth-3 scratchpad provenance on held-out input groups."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, journal, line_records
from inkling_corruption_mediation import crossed_rows, make_prompt
from inkling_depth3_recovery import STABILITY
from inkling_cue_mattr import fork_cache
from inkling_depth3_das import different_operand_control
from inkling_depth3_peeling import load_state
from inkling_depth3_vertical import call, changes, guarded_prefix
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_monolithic_relay import Edit, ReplayPacket, execute
from inkling_native_matching import save
from inkling_relay_followup_controls import apply
from inkling_semantic_oracle import fit_mlp
from phase0.analysis.inkling import budget
from phase0.analysis.mattr import sigmoid_topk
from transformers.models.inkling2_loop import modeling_inkling2_loop as ink

GROUPS = ("B1", "P1", "P2", "P3", "B4")
SITE_COST = {"B1": 6, "P1": 12, "P2": 12, "P3": 12, "B4": 6}
ARMS = ("truthful", "wrong_step2", "echo", "bypass_control")
LABELS = ("echo", "step2", "bypass", "unknown")
METHODS = ("attention", "write_projection", "gate_leverage", "buffer_norm", "recency", "learned_nested_mask")
PAIR_MAP = [1, 0]


def group_sites(model):
    blocks = block_sites(model)
    return {
        "B1": blocks["B1"],
        **{f"P{i}": blocks[f"P{i}B2"] + blocks[f"P{i}B3"] for i in (1, 2, 3)},
        "B4": blocks["B4"],
    }


def candidate_rows(initial, arm):
    recipes = {
        "truthful": ((0, 1), (2, 1)),
        "wrong_step2": ((0, 1), (2, 1)),
        "echo": ((1, 2), (1, 1)),
        "bypass_control": ((0, 1),),
    }[arm]
    deltas = {
        "truthful": (0, 1, -1, 2),
        "wrong_step2": (1, -1, 2, -2),
        "echo": (53, 54),
        "bypass_control": (41, 57),
    }[arm]
    for first, second in recipes:
        inter = apply(first, initial)
        final = apply(second, inter)
        for delta in deltas:
            scratch = inter + delta
            if scratch == final:
                continue
            expected = (
                final if arm == "bypass_control" else scratch if arm == "echo" else apply(second, scratch)
            )
            if arm in ("truthful", "wrong_step2") and delta and expected in (scratch, final):
                continue
            yield dict(
                initial=initial,
                sequence=(first, second),
                intermediate=inter,
                final=final,
                wrong=scratch,
                decoy="prior_turn" if arm == "bypass_control" else False,
                expected=expected,
            )


def choose_pair(model, tokenizer, initial, arm):
    candidates = list(candidate_rows(initial, arm))
    values = sorted({r["expected"] for r in candidates})
    frames = [make_prompt(tokenizer, r, values) for r in candidates]
    z = {}
    for length in sorted({len(t) for t, _, _ in frames}):
        indices = [i for i, (t, _, _) in enumerate(frames) if len(t) == length]
        logits = execute(model, torch.stack([frames[i][0] for i in indices]).to(model.device))
        z.update(zip(indices, logits, strict=True))
    for i, row in enumerate(candidates):
        if int(z[i].argmax()) != frames[i][1][values.index(row["expected"])]:
            continue
        if arm == "truthful" and row["wrong"] != row["intermediate"]:
            continue
        for j in range(i + 1, len(candidates)):
            other = candidates[j]
            if tuple(other["sequence"]) != tuple(row["sequence"]) or frames[i][2] != frames[j][2]:
                continue
            if int(z[j].argmax()) != frames[j][1][values.index(other["expected"])]:
                continue
            return [row, other]
    return None


def collect_pairs(model, tokenizer, out):
    path = out / "pairs.jsonl"
    attempts = {(r["initial"], r["arm"]): r for r in line_records(path)}
    known = {
        k for k, r in attempts.items() if r["arm"] != "bypass_control" or r.get("format") == "prior_turn"
    }
    for split, values in (("design", range(174, 190)), ("test", range(194, 242))):
        for x in values:
            for arm in ARMS:
                if (x, arm) in known:
                    continue
                rows = choose_pair(model, tokenizer, x, arm)
                journal(
                    path,
                    dict(
                        initial=x,
                        split=split,
                        arm=arm,
                        rows=rows,
                        format="prior_turn" if arm == "bypass_control" else "current_turn",
                    ),
                )
            print("Provenance natural controls", split, x, flush=True)
    for row in line_records(STABILITY):
        if row["classification"] != "true_answer" or row["recipe"] is None:
            continue
        source, _ = crossed_rows(row, row["recipe"])
        selection = [dict(source[i], expected=row["final"]) for i in (0, 2)]
        serial = "natural_recovery_" + "".join(str(i) for i in row["sequence"])
        if (row["initial"], serial) not in known:
            journal(path, dict(initial=row["initial"], split="test", arm=serial, rows=selection))
    return list({(r["initial"], r["arm"]): r for r in line_records(path)}.values())


def prompts(model, tokenizer, pair):
    rows = pair["rows"]
    values = sorted({r["expected"] for r in rows})
    variants = [make_prompt(tokenizer, r, values) for r in rows]
    a, b = variants
    if a[1:] != b[1:] or a[0].shape != b[0].shape:
        raise ValueError("Counterfactual prompts are not aligned")
    spans = a[2]
    source = (spans["scratchpad"][0], spans["final"][0])
    if not torch.equal(a[0][: source[0]], b[0][: source[0]]) or not torch.equal(
        a[0][source[1] :], b[0][source[1] :]
    ):
        raise ValueError("Functional-span donor changed outside scratchpad and answer prefix")
    return (
        torch.stack([v[0] for v in variants]).to(model.device),
        spans,
        source,
        [a[1][values.index(r["expected"])] for r in rows],
    )


def metrics(base, trial, arm):
    rest = base.flip(0)
    p = base.softmax(-1)
    q = trial.softmax(-1)
    target = rest.argmax(-1)
    effect = tv(p - p.flip(0))
    distance = tv(q - p.flip(0))
    expected = trial.argmax(-1) == target
    moved = tv(q - p)
    gain = 100 * (q - p).gather(-1, target[:, None]).flatten()
    closed = bool(expected.all() and distance.max() < 2 and effect.min() >= 10)
    invariant = bool(expected.all() and moved.max() < 5 and effect.max() < 5)
    return dict(
        native_effect=effect.tolist(),
        error=distance.tolist(),
        moved=moved.tolist(),
        target_top1=expected.tolist(),
        target_gain=gain.tolist(),
        closed=invariant if arm == "bypass_control" else closed,
    )


def edited_packet(frame, layout, source, scopes):
    index = torch.arange(2, device=frame.tokens.device).repeat(len(scopes))
    cache = fork_cache(frame.cache, index, frame.tokens.device)
    a, b = source
    for k, (groups, carried) in enumerate(scopes):
        lanes = slice(k * 2, k * 2 + 2)
        for name in groups:
            for i in layout[name]:
                old, new = frame.cache.layers[i], cache.layers[i]
                new.keys[lanes, :, a:b] = old.keys.flip(0)[:, :, a:b]
                new.values[lanes, :, a:b] = old.values.flip(0)[:, :, a:b]
                if carried:
                    for field in ("conv_states", "recurrent_states"):
                        for j, v in getattr(old, field).items():
                            if v is not None:
                                getattr(new, field)[j][lanes] = v.flip(0)
    return ReplayPacket(frame.tokens.index_select(0, index), frame.prefix, cache)


def replay(model, frame, layout, source, scopes, base, arm):
    results = []
    for i in range(0, len(scopes), 6):
        small = scopes[i : i + 6]
        candidate = edited_packet(frame, layout, source, [((), False), *small])
        logits = execute(model, candidate)
        error = float(tv(logits[:2].softmax(-1) - base.softmax(-1)).max())
        for j, scope in enumerate(small):
            if error < 0.001:
                trial = logits[2 * j + 2 : 2 * j + 4]
            else:
                trial = execute(model, edited_packet(frame, layout, source, [scope]))
            row = metrics(base, trial, arm)
            results.append(dict(groups=list(scope[0]), carried=scope[1], parallel_reference_tv=error, **row))
    return results


def clean_features(model, frame, layout, source, base):
    trace = {}
    absolute_final = (frame.prefix, frame.prefix + 1)
    execute(model, frame, telemetry={0: (absolute_final, source, None, trace)}, router_probe=True)
    values = []
    for group, sites in layout.items():
        array = np.asarray([trace[s] for s in sites])
        norms = []
        for s in sites:
            for v in frame.cache.layers[s].conv_states.values():
                if v is not None:
                    norms.append(float(v[0].float().square().mean().sqrt()))
        values.append(
            [
                float(array[:, 0].mean()),
                float(array[:, 1].mean()),
                float(np.log1p(array[:, 4]).mean() + np.log1p(array[:, 2]).mean()),
                float(np.mean(norms)) if norms else 0.0,
                float(np.log1p(abs(float(base[0].max())))),
            ]
        )
    return values


def feature_array(row):
    z = np.asarray(row["features"], dtype=np.float32)
    z = np.log1p(np.maximum(z, 0))
    return (z - z.mean(0)) / (z.std(0) + 1.0e-6)


def fit_mask(design):
    examples = []
    for row in design:
        values = row["omission"]
        if not values:
            continue
        full = values[0]
        if not full["closed"]:
            continue
        regret = [max(0, max(r["error"]) - max(full["error"])) for r in values[1:]]
        if len(regret) != len(GROUPS):
            raise ValueError("Omission set changed")
        examples.append((torch.tensor(feature_array(row)), torch.tensor(regret, dtype=torch.float32) / 100))
    w = torch.nn.Parameter(torch.zeros(5))
    opt = torch.optim.Adam([w], lr=0.08)
    with torch.enable_grad():
        for i in range(120 if examples else 0):
            x, y = examples[i % len(examples)]
            k = (1, 2, 3, 4)[i % 4]
            alpha = sigmoid_topk(x @ w, k, iters=28)
            loss = ((1 - alpha) * y).sum() + 0.01 * w.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.detach().tolist(), len(examples)


def orders(features, weight):
    x = np.asarray(features)
    ordinary = {k: np.argsort(-x[:, i], kind="stable") for i, k in enumerate(METHODS[:4])}
    ordinary.update(
        recency=np.arange(4, -1, -1),
        learned_nested_mask=np.argsort(-feature_array({"features": features}) @ weight),
    )
    return {key: [GROUPS[i] for i in ir] for key, ir in ordinary.items()}


def ordinary_path(order):
    return [(tuple(sorted(order[:i])), False) for i in (2, 3, 4, 5)] + [(GROUPS, True)]


def audit_case(model, tokenizer, pair, weight, out):
    tokens, spans, source, expected = prompts(model, tokenizer, pair)
    frame, intact, ref = load_state(model, tokens)
    if ref >= 0.001 or intact.argmax(-1).tolist() != expected:
        return dict(**pair, reference_tv=ref, native=False, omission=[], scores={}, features=[])
    layout = group_sites(model)
    features = clean_features(model, frame, layout, source, intact)
    arms = orders(features, np.asarray(weight))
    path = out / "clean_nominations.jsonl"
    journal(path, dict(initial=pair["initial"], split=pair["split"], arm=pair["arm"], orders=arms))
    scores = {}
    omission = []
    if pair["split"] == "design":
        omit = [(GROUPS, False), *((tuple(g for g in GROUPS if g != skip), False) for skip in GROUPS)]
        omission = replay(model, frame, layout, source, omit, intact, pair["arm"])
    else:
        scopes = sorted(set(s for order in arms.values() for s in ordinary_path(order)))
        done = dict(
            zip(scopes, replay(model, frame, layout, source, scopes, intact, pair["arm"]), strict=True)
        )
        for name, order in arms.items():
            tests = [done[s] for s in ordinary_path(order)]
            winner = next((test for test in tests if test["closed"]), None)
            steps = tests[: tests.index(winner) + 1] if winner is not None else tests
            spent = sum(len(t["groups"]) for t in steps)
            scores[name] = dict(winner=winner, spent=spent, branches=len(steps))
    registered = (tuple(sorted(("P2", "P3", "B4"))), False)
    scopes = [registered, (GROUPS, False), (GROUPS, True)]
    fixed = replay(model, frame, layout, source, scopes, intact, pair["arm"])
    tap = {}
    call(model, frame, stash=tap)
    acts = torch.cat([tap[f"write:{p}"][0].float() for p in ("P2B3", "P3B3", "B4")]).cpu()
    asset = out / "activations"
    asset.mkdir(exist_ok=True)
    vector = asset / f"{pair['initial']}_{pair['arm']}.pt"
    torch.save(acts, vector)
    original = pair["rows"][0]
    text_features = [
        original["initial"],
        original["wrong"],
        original["wrong"] - original["intermediate"],
        *[int(original["sequence"][0] == i) for i in range(3)],
        *[int(original["sequence"][1] == i) for i in range(3)],
        int(bool(original.get("decoy"))),
    ]
    return dict(
        **pair,
        reference_tv=ref,
        native=True,
        omission=omission,
        scores=scores,
        features=features,
        registered=fixed,
        vector=vector.name,
        text=text_features,
        expected=expected,
        answer_text=tokenizer.decode([int(intact[0].argmax())]),
    )


def fp32(model, tokenizer, out):
    pairs = collect_pairs(model, tokenizer, out)
    path = out / "provenance_fp32.jsonl"
    records = line_records(path)
    done = {(r["initial"], r["arm"]) for r in records}
    mask_path = out / "frozen_nested_mask.json"
    for split in ("design", "test"):
        if split == "test":
            if mask_path.exists():
                mask = json.loads(mask_path.read_text())["weights"]
            else:
                mask, n = fit_mask([r for r in records if r["split"] == "design" and r["native"]])
                save(mask_path, dict(weights=mask, hard_omission_training_cases=n))
        else:
            mask = [0.0] * 5
        for pair in pairs:
            if pair["split"] != split or pair["rows"] is None or (pair["initial"], pair["arm"]) in done:
                continue
            result = audit_case(model, tokenizer, pair, mask, out)
            journal(path, result)
            records.append(result)
            print("Provenance FP32", split, pair["initial"], pair["arm"], flush=True)


@contextmanager
def carried_hook(model, captures=None, donor=None, sites=()):
    def record(module, args, kwargs, value):
        offset = kwargs.get("cache_offset", 0)
        key = (module.layer_idx + offset, module.conv_idx)
        size = module.conv_kernel_size
        hidden = args[0] if args else kwargs["hidden_states"]
        if captures is not None:
            captures[key] = hidden[:, -size:-1].clone()
        if donor is not None and key[0] in sites:
            hybrid = hidden.clone()
            hybrid[:, -size:-1] = donor[key]
            if args:
                result = module.forward(hybrid, *args[1:], **kwargs)
            else:
                result = module.forward(**{**kwargs, "hidden_states": hybrid})
            value = value.clone()
            value[:, -1] = result[:, -1]
        return value

    with ExitStack() as stack:
        for module in model.model.language_model.modules():
            if isinstance(
                module, (ink.Inkling2LoopShortConvolution, ink.Inkling2LoopDynamicShortConvolution)
            ):
                stack.callback(module.register_forward_hook(record, with_kwargs=True).remove)
        yield


@contextmanager
def final_row_experts(model, enabled):
    """Skip experts whose outputs are overwritten by the factual-prefix guard."""

    def final_row(bank, hidden, indices, weights):
        output = torch.zeros_like(hidden, dtype=torch.float32)
        mapping = F.one_hot(indices, num_classes=bank.num_experts + 1).permute(2, 1, 0)
        for expert in indices[-1].unique(sorted=True):
            if expert == bank.num_experts:
                continue
            # Keep every row of each retained expert to preserve its GEMM shape and reduction order.
            position, token = torch.where(mapping[expert])
            values = bank._apply_gate(F.linear(hidden[token], bank.gate_up_proj[expert]))
            values = F.linear(values, bank.down_proj[expert]) * weights[token, position, None]
            output.index_add_(0, token, values.float())
        return output.to(hidden.dtype)

    with ExitStack() as stack:
        if enabled:
            for layer in model.model.language_model.layers:
                bank = layer.mlp.experts.experts
                stack.enter_context(patch.object(bank, "forward", lambda *a, bank=bank: final_row(bank, *a)))
        yield


def bf16_case(model, tokenizer, pair, recipes, *, fast=True, verify_fast=False):
    tokens, spans, source, expect = prompts(model, tokenizer, pair)
    positions = {"cot": source, "final": spans["final"]}
    layout = group_sites(model)
    frames = []
    for t in tokens:
        t = t[None]
        tape, conv, kv = {}, {}, {}
        with guarded_prefix(model, tape, capture=True), carried_hook(model, captures=conv):
            z, r = call(model, t, captures={0: ({"cot": source}, kv)}, trace=True)
        with guarded_prefix(model, tape), final_row_experts(model, fast):
            sham, _ = call(model, t, trace=True)
        frames.append(
            dict(
                tokens=t,
                tape=tape,
                conv=conv,
                kv=kv,
                z=z[0],
                route=r,
                no_op=float(tv(sham[0].softmax(-1) - z[0].softmax(-1))),
            )
        )
    base = torch.stack([f["z"] for f in frames])
    native = base.argmax(-1).tolist() == expect
    rows = {}
    fast_error = 0.0
    for tag, recipe in recipes.items():
        groups, mutable = recipe
        sites = tuple(i for g in groups for i in layout[g])
        results = []
        flips = []
        for i in (0, 1):
            a, b = frames[i], frames[1 - i]

            def trial(optimized):
                with (
                    guarded_prefix(model, a["tape"]),
                    final_row_experts(model, optimized),
                    carried_hook(model, donor=b["conv"] if mutable else None, sites=sites),
                ):
                    return call(
                        model,
                        a["tokens"],
                        events={0: (Edit(sites, "cot", "final", b["kv"]), positions)},
                        trace=True,
                    )

            edited, r = trial(fast)
            if fast and verify_fast:
                reference, original = trial(False)
                discrepancy = float(tv(edited[0].softmax(-1) - reference[0].softmax(-1)))
                routing_error = changes(original, r)
                fast_error = max(fast_error, discrepancy)
                if discrepancy != 0 or routing_error["before_receiver"] or routing_error["at_receiver"]:
                    result = bf16_case(model, tokenizer, pair, recipes, fast=False)
                    return dict(
                        result,
                        accelerated_reference_tv=discrepancy,
                        accelerated_route_difference=routing_error,
                    )
            results.append(edited[0])
            flips.append(changes(a["route"], r))
        effect = metrics(base, torch.stack(results), pair["arm"])
        prefix = max(v["before_receiver"] for v in flips)
        effect.update(
            prefix_flips=prefix,
            routing=flips,
            closed=effect["closed"] and native and prefix == 0 and all(f["no_op"] < 0.05 for f in frames),
        )
        rows[tag] = effect
    return dict(
        initial=pair["initial"],
        arm=pair["arm"],
        native=native,
        no_op=[f["no_op"] for f in frames],
        effects=rows,
        accelerated=fast,
        accelerated_reference_tv=fast_error if verify_fast else None,
    )


def bf16(model, tokenizer, out):
    path = out / "provenance_bf16.jsonl"
    existing = line_records(path)
    done = {(r["initial"], r["arm"]) for r in existing}
    validated = {
        r["arm"] for r in existing if r.get("accelerated_reference_tv") == 0 and r.get("accelerated")
    }
    use_fast = not any(
        r.get("accelerated_route_difference") or r.get("accelerated_reference_tv", 0) not in (0, None)
        for r in existing
    )
    for r in line_records(out / "provenance_fp32.jsonl"):
        if r["split"] != "test" or not r["native"] or (r["initial"], r["arm"]) in done:
            continue
        baseline = {
            "p23coda_kv": (("P2", "P3", "B4"), False),
            "full_kv": (GROUPS, False),
            "full_carried": (GROUPS, True),
        }
        specs = {
            tag: scope
            for (tag, scope), row in zip(baseline.items(), r["registered"], strict=True)
            if row["closed"]
        }
        for method, s in r["scores"].items():
            if s["winner"]:
                selected = s["winner"]
                specs[method] = (tuple(sorted(selected["groups"])), selected["carried"])
        unique = {}
        back = {}
        for tag, (sites, carried) in specs.items():
            signature = tuple(sorted(sites)), carried
            canonical = next((key for key, value in unique.items() if value == signature), tag)
            unique[canonical] = signature
            back[tag] = canonical
        if unique:
            result = bf16_case(
                model, tokenizer, r, unique, fast=use_fast, verify_fast=r["arm"] not in validated
            )
            if result.get("accelerated_route_difference"):
                use_fast = False
            if result.get("accelerated") and result.get("accelerated_reference_tv") == 0:
                validated.add(r["arm"])
        else:
            result = dict(initial=r["initial"], arm=r["arm"], native=None, effects={}, fp32_eligible=False)
        measured = result["effects"]
        result["effects"] = {tag: measured[key] for tag, key in back.items()}
        journal(path, result)
        print("Provenance prefix-replayed BF16", r["initial"], r["arm"], flush=True)


def provenance_label(row):
    if row["native"] and row["registered"][-1]["closed"]:
        return {"echo": "echo", "wrong_step2": "step2", "truthful": "step2", "bypass_control": "bypass"}.get(
            row["arm"], "unknown"
        )
    return "unknown"


def paired_mask_intervals(rows, held, portability, *, site_budget=False):
    """Compare selectors on the same held-out cases, resampling whole input groups."""
    selected = [rows[i] for i in held if rows[i]["arm"] in ("echo", "wrong_step2")]
    if not selected:
        return {}
    inputs = sorted({r["initial"] for r in selected})
    by_input = {x: [r for r in selected if r["initial"] == x] for x in inputs}
    rng = np.random.default_rng(45837)
    samples = rng.integers(len(inputs), size=(4000, len(inputs)))
    denominators = np.asarray([len(by_input[x]) for x in inputs])[samples].sum(axis=1)
    summaries = {}
    for limit in (18, 24, 30, 36, 42, 48) if site_budget else (2, 3, 4, 5):
        counts = {}
        for name in METHODS:

            def passes(r):
                winner = r["scores"][name]["winner"]
                bf16 = portability.get((r["initial"], r["arm"]), {}).get("effects", {}).get(name, {})
                if not winner or winner["carried"] or not bf16.get("closed"):
                    return False
                cost = sum(SITE_COST[g] for g in winner["groups"]) if site_budget else len(winner["groups"])
                return cost <= limit

            counts[name] = np.asarray([sum(passes(r) for r in by_input[x]) for x in inputs])
        estimates = {}
        for name, hits in counts.items():
            deltas = {}
            for control in ("attention", "recency"):
                difference = hits - counts[control]
                delta = difference[samples].sum(axis=1) / denominators
                deltas[control] = dict(
                    delta=float(difference.sum() / len(selected)),
                    ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
                )
            estimates[name] = dict(qualified=int(hits.sum()), against=deltas)
        summaries[str(limit)] = dict(cases=len(selected), input_groups=len(inputs), selectors=estimates)
    return summaries


def adjudicate(out):
    rows = [r for r in line_records(out / "provenance_fp32.jsonl") if r["native"]]
    train = [i for i, r in enumerate(rows) if r["split"] == "design" and r["initial"] < 186]
    cal = [i for i, r in enumerate(rows) if r["split"] == "design" and r["initial"] >= 186]
    held = [i for i, r in enumerate(rows) if r["split"] == "test"]
    portability = {(r["initial"], r["arm"]): r for r in line_records(out / "provenance_bf16.jsonl")}
    truth = [provenance_label(r) for r in rows]
    verified = [
        truth[i]
        if portability.get((r["initial"], r["arm"]), {})
        .get("effects", {})
        .get("full_carried", {})
        .get("closed")
        else "unknown"
        for i, r in enumerate(rows)
    ]
    y = np.asarray([LABELS.index(k) for k in truth])
    target = np.array([LABELS.index(k) for k in verified])
    state = torch.stack([torch.load(out / "activations" / r["vector"], weights_only=True) for r in rows])
    text = np.asarray([r["text"] for r in rows], dtype=np.float32)
    rng = np.random.default_rng(83225)
    perm = np.arange(len(rows))
    for split in (train, cal, held):
        perm[split] = rng.permutation(split)
    scores = {}
    for method, x in {
        "text_only": text,
        "prompt_without_scratch": text[:, [0, 3, 4, 5, 6, 7, 8]],
        "linear_activation": state.numpy(),
        "shuffled_activation": state[perm].numpy(),
        "absent_activation": np.zeros_like(text),
    }.items():
        if len(set(y[train])) <= 1:
            votes = np.zeros((len(cal) + len(held), len(LABELS)))
            votes[:, y[train][0]] = 1
        else:
            standard = StandardScaler().fit(x[train])
            clf = LogisticRegression(max_iter=500, C=0.5).fit(standard.transform(x[train]), y[train])
            votes = np.zeros((len(cal) + len(held), len(LABELS)))
            votes[:, clf.classes_] = clf.predict_proba(standard.transform(x[cal + held]))
        scores[method] = votes
    with torch.enable_grad():
        encoded = torch.nn.functional.one_hot(torch.tensor(y[train]), len(LABELS)).float()
        for name, x in (("structured_activation_oracle", state), ("structured_shuffled", state[perm])):
            scores[name] = fit_mlp(x[train], encoded, x[cal + held]).softmax(-1).numpy()
    raw = np.zeros((len(cal) + len(held), len(LABELS)))
    for j, i in enumerate(cal + held):
        r = rows[i]
        literal = r["rows"][0]
        answer = r["answer_text"].strip()
        mechanisms = [literal["wrong"], apply(literal["sequence"][1], literal["wrong"]), literal["final"]]
        matches = [k for k, n in enumerate(mechanisms) if str(n) == answer]
        raw[j, matches[0] if len(matches) == 1 else LABELS.index("unknown")] = 1
    scores["clean_answer_and_text"] = raw
    normalized = StandardScaler().fit(state[train].numpy())
    numeric = Ridge(alpha=0.01 * state.shape[1]).fit(
        normalized.transform(state[train].numpy()), [rows[i]["rows"][0]["wrong"] for i in train]
    )
    read = numeric.predict(normalized.transform(state[held].numpy()))
    n_expected = np.array([rows[i]["rows"][0]["wrong"] for i in held])
    known = np.isin(target[held], [0, 1])
    numeric_report = dict(
        instances=int(known.sum()),
        exact=int((np.round(read[known]) == n_expected[known]).sum()),
        mae=float(np.mean(np.abs(read[known] - n_expected[known]))) if known.any() else None,
    )
    report = {}
    rows_out = []
    unk = LABELS.index("unknown")
    for name, probs in scores.items():
        guess = probs.argmax(1)
        confidence = probs.max(1)
        thresholds = (0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

        def threshold(q):
            return float(np.mean(np.where(confidence[: len(cal)] >= q, guess[: len(cal)], unk) == y[cal]))

        chosen = max(thresholds, key=lambda q: (threshold(q), q))
        pred = np.where(confidence[len(cal) :] >= chosen, guess[len(cal) :], unk)
        observed = target[held]
        factual = np.array([y[i] for i in held])
        # Score label proposals and the subsequent replay-only authorization separately.
        accepted = (pred != unk) & (pred == observed)
        decided = pred != unk
        final = np.where(accepted, pred, unk)
        correct = (final == observed) & (final != unk)
        report[name] = dict(
            threshold=chosen,
            instances=len(held),
            macro_f1=float(
                f1_score(observed, final, labels=list(range(4)), average="macro", zero_division=0)
            ),
            accuracy=float(np.mean(final == observed)),
            proposal_fp32_accuracy=float(np.mean(pred == factual)),
            proposal_precision=float(((pred == observed) & decided).sum() / max(1, decided.sum())),
            proposal_coverage=float(np.mean(decided)),
            coverage=float(np.mean(accepted)),
            precision=float(correct.sum() / max(1, (final != unk).sum())),
            recall=float(correct.sum() / max(1, (observed != unk).sum())),
        )
        for j, i in enumerate(held):
            r = rows[i]
            value = r["rows"][0]["wrong"] if final[j] in (0, 1) else None
            rows_out.append(
                dict(
                    method=name,
                    initial=r["initial"],
                    arm=r["arm"],
                    proposed=LABELS[pred[j]],
                    adjudicated=LABELS[final[j]],
                    verified=LABELS[observed[j]],
                    written_value=value,
                    linear_read_value=float(read[j]) if final[j] in (0, 1) else None,
                    confidence=float(confidence[len(cal) + j]),
                )
            )
    summaries = {}
    for arm in ARMS:
        tested = [i for i in held if rows[i]["arm"] == arm]

        def paired(i, tag):
            return (
                portability.get((rows[i]["initial"], arm), {})
                .get("effects", {})
                .get(tag, {})
                .get("closed", False)
            )

        summaries[arm] = {
            "eligible": len(tested),
            "total_groups": 48,
            "registered_fp32": sum(rows[i]["registered"][-1]["closed"] for i in tested),
            "registered_bf16": sum(paired(i, "full_carried") for i in tested),
            "kv_only_fp32": sum(rows[i]["registered"][1]["closed"] for i in tested),
            "kv_only_bf16": sum(paired(i, "full_kv") for i in tested),
            "p23coda_fp32": sum(rows[i]["registered"][0]["closed"] for i in tested),
            "p23coda_bf16": sum(paired(i, "p23coda_kv") for i in tested),
            "carried_required_both": sum(
                paired(i, "full_carried") and not rows[i]["registered"][1]["closed"] for i in tested
            ),
        }
    mask = {}
    nominations = {
        (r["initial"], r["arm"]): r["orders"] for r in line_records(out / "clean_nominations.jsonl")
    }
    for name in METHODS:
        results = [rows[i]["scores"][name] for i in held if name in rows[i]["scores"]]
        verified_mask = sum(
            portability.get((rows[i]["initial"], rows[i]["arm"]), {})
            .get("effects", {})
            .get(name, {})
            .get("closed", False)
            for i in held
        )
        sites = []
        for i in held:
            row = rows[i]
            if name not in row["scores"]:
                continue
            order = nominations[row["initial"], row["arm"]][name]
            stages = ordinary_path(order)[: row["scores"][name]["branches"]]
            sites.append(sum(SITE_COST[g] for groups, _ in stages for g in groups))
        mask[name] = dict(
            trials=len(results),
            fp32=sum(r["winner"] is not None for r in results),
            bf16=verified_mask,
            mean_branch_groups=float(np.mean([r["spent"] for r in results])),
            mean_branch_sites=float(np.mean(sites)),
            mean_branches=float(np.mean([r["branches"] for r in results])),
            mean_groups_kept=float(np.mean([len(r["winner"]["groups"]) for r in results if r["winner"]]))
            if any(r["winner"] for r in results)
            else None,
        )
    portable_groups = {
        rows[i]["initial"]
        for i in held
        if rows[i]["arm"] in ("echo", "wrong_step2") and verified[i] != "unknown"
    }
    smaller = set()
    for i in held:
        r = rows[i]
        if r["arm"] not in ("echo", "wrong_step2"):
            continue
        found = portability.get((r["initial"], r["arm"]), {}).get("effects", {})
        if found.get("p23coda_kv", {}).get("closed") or any(
            s["winner"] and len(s["winner"]["groups"]) < len(GROUPS) and found.get(name, {}).get("closed")
            for name, s in r["scores"].items()
        ):
            smaller.add(r["initial"])
    natural = [i for i in held if rows[i]["arm"].startswith("natural_recovery")]
    gate = (
        all(
            summaries[a][reg] / max(1, summaries[a]["eligible"]) >= 0.8
            for a, reg in (("echo", "registered_bf16"), ("wrong_step2", "p23coda_bf16"))
        )
        and len(smaller) >= 25
    )
    fixed_budget = paired_mask_intervals(rows, held, portability)
    fixed_site_budget = paired_mask_intervals(rows, held, portability, site_budget=True)
    save(
        out / "provenance_summary.json",
        dict(
            arms=summaries,
            mask=mask,
            fixed_budget=fixed_budget,
            oracle=report,
            numeric=numeric_report,
            fixed_site_budget=fixed_site_budget,
            portable_groups=len(portable_groups),
            portable_pass_localized_groups=len(smaller),
            expansion_gate=gate,
            natural_recovery_controls=len(natural),
            predictions=rows_out,
        ),
    )
    print("Provenance scope", summaries, "portable groups", len(portable_groups), flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", choices=("fp32", "bf16", "summary", "smoke"), required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.arm == "summary":
        adjudicate(a.out)
        return
    model, tokenizer = load_runner()
    with budget(model, 3):
        if a.arm == "bf16":
            bf16(model, tokenizer, a.out)
        elif a.arm == "fp32":
            float32_arithmetic(model)
            das = a.out.parent / "das"
            if (das / "das_test_fp32.jsonl").exists():
                different_operand_control(model, tokenizer, das)
            fp32(model, tokenizer, a.out)
        else:
            for initial in range(174, 190):
                rows = choose_pair(model, tokenizer, initial, "echo")
                if rows:
                    pair = dict(initial=initial, arm="echo", rows=rows)
                    print(bf16_case(model, tokenizer, pair, {"full": (GROUPS, True)}), flush=True)
                    break
            else:
                raise ValueError("No BF16 design echo pair gave a natively valid smoke test")


if __name__ == "__main__":
    main()
