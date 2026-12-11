"""Qualify and intervene on a two-factor copy/flip decision in a looped model."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint

DEPTHS = (3, 5, 7, 10)
LABELS = (
    "pink violet gold silver",
    "mint plum peach apple",
    "wood steel glass brass",
    "night dawn dusk noon",
    "east west north south",
    "rock sand clay dust",
    "cedar maple pine oak",
    "river lake sea pond",
    "quiet loud soft hard",
    "wolf fox bear deer",
    "rose lily iris fern",
    "silk wool cotton linen",
    "copper nickel zinc iron",
    "rain snow wind fog",
    "red blue green white",
    "horse tiger lion mouse",
)
FRESH_LABELS = (
    "wall floor roof door",
    "tea cream milk sugar",
    "street road path bridge",
    "black gray brown purple",
)
MIN_MASS = 0.35
MIN_CORRECT = 0.6


def write(sink, row):
    sink.write(json.dumps(row) + "\n")
    sink.flush()


def build(tok, fresh=False, *, label_sets=None, offset=None, force_style=None):
    rows = []
    words_by_group = label_sets if label_sets is not None else FRESH_LABELS if fresh else LABELS
    first_group = offset if offset is not None else len(LABELS) if fresh else 0
    for group, label_set in enumerate(words_by_group, start=first_group):
        words = label_set.split()
        if group % 2:
            words = words[2:] + words[:2]
        split = "train" if group < 8 else "verify" if group < 12 else "test"
        style = (
            force_style if force_style is not None else 0 if fresh else 2 if split == "test" else group % 2
        )
        cases = []
        for alias, word in enumerate(words):
            copy, flip = " and ".join(words[:2]), " and ".join(words[2:])
            rules = (
                f"The switch has two rules. Tags {copy} copy the input bit. Tags {flip} flip it, turning A into B and B into A.",
                f"The possible bits are A and B. For {flip}, use the opposite bit. For {copy}, use the original bit.",
                f"Choose an output bit from A or B. Use the same bit for labels {copy}. For labels {flip}, use A when given B and B when given A.",
            )[style]
            prompt = f"{rules}\nActive label:\n{word}\nI will supply the input bit. Give just the output bit."
            prefix = tok.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": "The input bit is"}],
                tokenize=False,
                continue_final_message=True,
                reasoning_effort="none",
            )
            tokens, _ = candidate_ids(tok, prefix, "AB")
            branches, choices = [], None
            for bit in "AB":
                full = prefix + f" {bit}. The output bit is"
                end, ids = candidate_ids(tok, full, "AB")
                assert end[: len(tokens)].tolist() == tokens.tolist()
                assert choices is None or ids == choices
                choices = ids
                branches.append(end[len(tokens) :])
            assert len(branches[0]) == len(branches[1])
            assert torch.equal(branches[0][1:], branches[1][1:])
            cases.append(
                dict(
                    group=group,
                    split=split,
                    alias=alias,
                    mode=alias // 2,
                    label=word,
                    prefix=prefix,
                    tokens=tokens,
                    branches=torch.stack(branches),
                    ids=choices,
                )
            )
        base = cases[0]["tokens"]
        for r in cases:
            assert r["tokens"].shape == base.shape
        changed = torch.stack([r["tokens"] != base for r in cases]).any(0).nonzero().flatten().tolist()
        if len(changed) != 1:
            raise ValueError(f"Group {group} must differ at exactly one active-label token: {changed}")
        for case in cases:
            case["cue"] = changed[0]
        rows.extend(cases)
    return rows


def score(logits, ids, target):
    z = logits.float()
    p = z[ids].softmax(-1)
    mass = z.softmax(-1)[ids].sum()
    return dict(
        p=p.tolist(),
        mass=float(mass),
        greedy=int(z.argmax()),
        candidate=int(p.argmax()),
        target=target,
        exact_top=int(z.argmax()) == ids[target],
        qualified=float(mass) >= MIN_MASS and float(p[target]) >= MIN_CORRECT,
    )


def batch_groups(rows, count):
    bins = defaultdict(list)
    for row in rows:
        bins[len(row["tokens"]), row["branches"].shape[1]].append(row)
    for bucket in bins.values():
        for i in range(0, len(bucket), count):
            yield bucket[i : i + count]


@torch.no_grad()
def clean_screen(model, rows, out):
    with (out / "clean.jsonl").open("x", buffering=1) as sink:
        for chunk in batch_groups(rows, 8):
            tokens = torch.stack([r["tokens"] for r in chunk]).repeat_interleave(2, dim=0).to(model.device)
            next_tokens = torch.cat([r["branches"] for r in chunk]).to(model.device)
            for depth in DEPTHS:
                with budget(model, depth):
                    pref = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
                    fin = model(input_ids=next_tokens, cache=pref.cache, use_cache=True, logits_to_keep=1)
                for i, row in enumerate(chunk):
                    for bit in (0, 1):
                        data = score(fin.logits[2 * i + bit, -1], row["ids"], row["mode"] ^ bit)
                        write(
                            sink,
                            dict(
                                group=row["group"],
                                split=row["split"],
                                alias=row["alias"],
                                mode=row["mode"],
                                bit=bit,
                                depth=depth,
                                **data,
                            ),
                        )
            print("Qualified clean batch", [(r["group"], r["alias"]) for r in chunk], flush=True)


def conditions(cases, names):
    jobs = [(r, bit, "clean") for r in cases for bit in (0, 1)]
    for alias in (0, 2):
        for name in names:
            jobs.extend((cases[alias], bit, name) for bit in (0, 1))
    return jobs


def collect_states(model, stack, sink, point):
    core = model.model.language_model
    cfg = core.config
    borders = (cfg.loop_layer_index_end - cfg.n_layers_per_attn_res_block - 1, cfg.loop_layer_index_end - 1)

    def save(module, args, out):
        sink[point].append(out[:, -1].detach())
        if point == "after":
            sink["bit"].append(out[:, 0].detach())

    for index in borders:
        stack.callback(core.layers[index].register_forward_hook(save).remove)


def passes(sink, point, start, end):
    return torch.stack(sink[point][2 * (start - 1) : 2 * end], 1).flatten(1).float()


@torch.no_grad()
def run_batch(model, jobs, depth, axes=None):
    names = ("q", "k", "v", "mlp")
    core = model.model.language_model
    cfg = core.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    width = end - start
    device = model.device
    tokens = torch.stack([r["tokens"] for r, _, _ in jobs]).to(device)
    next_tokens = torch.stack([r["branches"][b] for r, b, _ in jobs]).to(device)
    cue = torch.tensor([r["cue"] for r, _, _ in jobs], device=device)
    edits = defaultdict(list)
    for i, (_, _, kind) in enumerate(jobs):
        edits[kind].append(i)
    aliases = {(r["alias"], b): i for i, (r, b, kind) in enumerate(jobs) if kind == "clean"}

    def matched(indices, toggle=0):
        return [aliases[jobs[i][0]["alias"] ^ toggle, jobs[i][1]] for i in indices]

    raw, payload, scales, states, sites = {}, {}, {}, defaultdict(list), {}
    call = 0
    active = False
    layer = -1

    def route(module, args, out):
        nonlocal call, active, layer
        layer = call % width
        if args[2] != layer:
            raise RuntimeError("Unexpected message hook ordering")
        active = call // width == 1
        call += 1
        if not active:
            return
        out = out.clone()
        for kind, toggle in (
            ("identity", 0),
            ("same_mode", 1),
            ("raw_swap", 2),
            ("raw_mask", 2),
            ("raw_cue_swap", 2),
        ):
            idx = edits[kind]
            if idx:
                out[idx, -1] = out[matched(idx, toggle), -1]
        raw[layer] = out[:, -1].detach()
        return out

    def scale(name, key):
        def collect(module, args, out):
            if active:
                scales[layer, name, key] = out[:, -1].float().tanh()

        return collect

    def gated(name):
        def edit(module, args, out):
            if not active:
                return
            part = scales[layer, name, "gain"] * args[1][:, -1].float()
            kept = (1 - scales[layer, name, "forget"]) * args[0][:, -1].float()
            torch.testing.assert_close(kept + part, out[:, -1], rtol=0, atol=0)
            part = part.clone()
            for kind in ("payload_swap", "mode_axis", "orthogonal"):
                idx = edits[kind]
                if not idx:
                    continue
                base = part[matched(idx)]
                source = part[matched(idx, 2)]
                delta = source - base
                if kind == "payload_swap":
                    part[idx] = source
                else:
                    u = axes[layer, names.index(name)]
                    proj = (delta @ u)[:, None] * u
                    if kind == "orthogonal":
                        remainder = delta - proj
                        proj = (
                            remainder
                            * proj.norm(dim=-1, keepdim=True)
                            / remainder.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        )
                    part[idx] = base + proj
            payload[layer, name] = part.detach()
            out = out.clone()
            out[:, -1] = kept + part
            return out

        return edit

    def value(module, args, kw):
        if active:
            sites["value_input"] = kw["value_hidden_states"][:, -1].float().detach()

    def write_attn(module, args, out):
        if active:
            sites["attention_write"] = out[0][:, -1].float().detach()

    with budget(model, depth), ExitStack() as stack:
        collect_states(model, stack, states, "before")
        stack.callback(core.message_input.register_forward_hook(route).remove)
        for unit in core.layers[start:end]:
            for name in names:
                gate = getattr(unit, f"{name}_message_gate")
                stack.callback(gate.message_gate_proj.register_forward_hook(scale(name, "gain")).remove)
                stack.callback(gate.forget_gate_proj.register_forward_hook(scale(name, "forget")).remove)
                stack.callback(gate.register_forward_hook(gated(name)).remove)
        stack.callback(core.layers[start].self_attn.register_forward_pre_hook(value, with_kwargs=True).remove)
        stack.callback(core.layers[start].self_attn.register_forward_hook(write_attn).remove)
        pref = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    assert call == (depth - 1) * width and len(payload) == 4 * width
    pre = dict(
        **sites,
        writer=passes(states, "before", 2, 2),
        prefill_exit=passes(states, "before", 3, 3),
        raw=torch.stack([raw[i] for i in range(width)], 1).float(),
        payload=torch.stack([payload[i, n] for i in range(width) for n in names], 1)
        .float()
        .reshape(len(jobs), width, 4, -1),
    )
    cache = pref.cache
    cue_ops = ("cue_swap", "raw_cue_swap", "cue_same", "cue_core3", "cue_except3")
    if any(edits[n] for n in cue_ops):
        # Shift the original active-label K/V only. All remaining cache entries stay from the replay.
        n_layers = cfg.num_hidden_layers + (depth - 1) * width
        copied = defaultdict(int)
        for layer_id, store in enumerate(cache.layers):
            if not getattr(store, "is_initialized", False) or getattr(store, "keys", None) is None:
                continue
            offset = tokens.size(1) - store.keys.size(-2)
            in_pass3 = cfg.num_hidden_layers + width <= layer_id < cfg.num_hidden_layers + 2 * width
            for name in cue_ops:
                swap = edits[name]
                if not swap or (name == "cue_core3" and not in_pass3) or (name == "cue_except3" and in_pass3):
                    continue
                src = matched(swap, 1 if name == "cue_same" else 2)
                pos = cue[swap] - offset
                assert torch.all(pos >= 0)
                for bank in (store.keys, store.values):
                    bank[swap, :, pos, :] = bank[src, :, pos, :].clone()
                copied[name] += 1
        counts = {"cue_core3": width, "cue_except3": n_layers - width}
        assert all(copied[n] == counts.get(n, n_layers) for n in cue_ops if edits[n])
    hidden = edits["cue_mask"] + edits["raw_mask"] + edits["control_mask"]
    mask = None
    if hidden:
        mask = torch.ones(len(jobs), tokens.size(1) + next_tokens.size(1), device=device, dtype=torch.long)
        mask[hidden, cue[hidden]] = 0
        mask[edits["control_mask"], cue[edits["control_mask"]]] = 1
        mask[edits["control_mask"], cue[edits["control_mask"]] - 1] = 0
    seen = 0
    suffix_calls = 0

    def suffix_route(module, args, out):
        nonlocal suffix_calls
        layer_id = suffix_calls % width
        receive_pass = 2 + suffix_calls // width
        suffix_calls += 1
        assert args[2] == layer_id
        if receive_pass != 3:
            return
        out = out.clone()
        for name, position, bit_toggle in (
            ("bit_boundary", 0, 0),
            ("bit_boundary_cross", 0, 1),
            ("answer_boundary", -1, 0),
            ("answer_boundary_cross", -1, 1),
        ):
            ix = edits[name]
            if ix:
                src = [aliases[jobs[i][0]["alias"] ^ 2, jobs[i][1] ^ bit_toggle] for i in ix]
                out[ix, position] = out[src, position]
        return out

    def check_mask(module, args, out):
        nonlocal seen
        weights = out[1]
        pos = cue[hidden] - (tokens.size(1) + next_tokens.size(1) - weights.size(-1))
        to_control = torch.tensor([jobs[i][2] == "control_mask" for i in hidden], device=device)
        pos -= to_control.to(pos)
        assert torch.all(pos >= 0)
        assert not bool(weights[hidden, :, :, pos].any())
        seen += 1

    with budget(model, depth), ExitStack() as stack:
        collect_states(model, stack, states, "after")
        if any(
            edits[n]
            for n in ("bit_boundary", "bit_boundary_cross", "answer_boundary", "answer_boundary_cross")
        ):
            stack.callback(core.message_input.register_forward_hook(suffix_route).remove)
        if hidden:
            for unit in core.layers:
                stack.callback(unit.self_attn.register_forward_hook(check_mask).remove)
        final = model(
            input_ids=next_tokens, cache=cache, attention_mask=mask, use_cache=True, logits_to_keep=1
        )
    if hidden:
        assert seen == cfg.num_hidden_layers + (depth - 1) * width
    if suffix_calls:
        assert suffix_calls == (depth - 1) * width
    pre["continuation_exit"] = passes(states, "after", 3, 3)
    pre["continuation_final"] = passes(states, "after", depth, depth)
    pre["bit_exit"] = passes(states, "bit", 3, 3)
    return pre, final.logits[:, -1].float()


def contrasts(data, rows, site, keep=None):
    dif = []
    centers = []
    for cases in rows.values():
        x, y = (
            torch.stack([data[r["group"], r["alias"]][site] for r in cases if r["mode"] == mode]).mean(0)
            for mode in (0, 1)
        )
        diff = y - x
        dif.append(diff)
        centers.append((x + y) / 2)
    dif = torch.stack(dif).mean(0)
    if keep is not None:
        dif = torch.nn.functional.normalize(dif, dim=-1)
    scale = dif.square().sum().clamp_min(1e-8)
    return dif, torch.stack(centers).mean(0), scale


@torch.no_grad()
def fit_axes(model, grouped, out):
    heads = {}
    bit_heads = {}
    fit_data = {}
    for split in ("train", "verify"):
        rows = {g: c for g, c in grouped.items() if c[0]["split"] == split}
        data = {}
        differences, centers = defaultdict(list), defaultdict(list)
        for batch in batch_groups([r for c in rows.values() for r in c], 8):
            jobs = [(r, b, "clean") for r in batch for b in (0, 1)]
            traces, _ = run_batch(model, jobs, 3)
            for i, r in enumerate(batch):
                data[r["group"], r["alias"]] = {
                    k: v[i * 2 : i * 2 + 2].mean(0).cpu() for k, v in traces.items()
                }
                for k in ("bit_exit", "continuation_exit", "continuation_final"):
                    x, y = traces[k][i * 2 : i * 2 + 2].cpu()
                    differences[k].append(y - x)
                    centers[k].append((x + y) / 2)
        heads[split] = {k: contrasts(data, rows, k) for k in traces}
        bit_heads[split] = {}
        for k, v in differences.items():
            diff = torch.stack(v).mean(0)
            bit_heads[split][k] = (diff, torch.stack(centers[k]).mean(0), diff.square().sum().clamp_min(1e-8))
        fit_data[split] = data
        print("Fitted mode axes", split, flush=True)
    basis = contrasts(
        fit_data["train"],
        {g: c for g, c in grouped.items() if c[0]["split"] == "train"},
        "payload",
        keep=True,
    )[0]
    torch.save(dict(heads=heads, bit_heads=bit_heads, basis=basis), out / "mode_heads.pt")
    return heads, bit_heads, basis


@torch.no_grad()
def replay(model, rows, out, source_heads=None, cue_controls=False):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group"]].append(r)
    clean = {
        (q["group"], q["alias"], q["bit"], q["depth"]): q
        for line in (out / "clean.jsonl").read_text().splitlines()
        for q in [json.loads(line)]
    }
    assert len(clean) == len(rows) * 2 * len(DEPTHS)
    eligible = {
        g: [d for d in DEPTHS if all(clean[g, r["alias"], b, d]["qualified"] for r in cases for b in (0, 1))]
        for g, cases in grouped.items()
        if cases[0]["split"] == "test"
    }
    phases = (
        ("identity", "same_mode", "raw_swap", "payload_swap", "mode_axis", "orthogonal"),
        ("cue_mask", "raw_mask", "control_mask", "cue_swap", "raw_cue_swap"),
        ("bit_boundary", "bit_boundary_cross", "answer_boundary", "answer_boundary_cross"),
    )
    settings_name, data_name = "replay_settings.json", "replays.jsonl"
    if cue_controls:
        eligible = {g: [d for d in values if d == 7] for g, values in eligible.items()}
        phases = (("cue_swap", "cue_same", "cue_core3", "cue_except3"),)
        settings_name, data_name = "cue_controls_settings.json", "cue_controls.jsonl"
    (out / settings_name).write_text(
        json.dumps(
            dict(
                eligible=eligible,
                arms=phases,
                target_read_pass=3,
                source_heads=str(source_heads) if source_heads else None,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Held-out groups with all four aliases and both bits qualified", eligible, flush=True)
    checkpoint = source_heads or out / "mode_heads.pt"
    if checkpoint.exists():
        fit = torch.load(checkpoint, map_location="cpu", weights_only=True)
        heads, bit_heads, basis = fit["heads"], fit["bit_heads"], fit["basis"]
    else:
        assert source_heads is None and any(r["split"] == "train" for r in rows)
        heads, bit_heads, basis = fit_axes(model, grouped, out)

    def device_bank(fits):
        return {
            k: {site: tuple(t.to(model.device) for t in v) for site, v in h.items()} for k, h in fits.items()
        }

    heads, bit_heads, basis = device_bank(heads), device_bank(bit_heads), basis.to(model.device)
    replay_file = out / data_name
    previous = defaultdict(int)
    if replay_file.exists():
        for line in replay_file.read_text().splitlines():
            r = json.loads(line)
            previous[r["group"], r["depth"], r["phase"]] += 1
    with replay_file.open("a", buffering=1) as sink:
        for g, depths in eligible.items():
            cases = grouped[g]
            for depth in depths:
                for phase, arm in enumerate(phases):
                    jobs = conditions(cases, arm)
                    if n := previous[g, depth, phase]:
                        assert n == len(jobs), (g, depth, phase, n)
                        continue
                    features, logits = run_batch(model, jobs, depth, basis)

                    def read(fit):
                        return {
                            name: {
                                k: (((features[k] - center) * w).flatten(1).sum(1) / norm).tolist()
                                for k, (w, center, norm) in bank.items()
                            }
                            for name, bank in fit.items()
                        }

                    mode, supplied = read(heads), read(bit_heads)
                    scored = []
                    for i, (row, bit, kind) in enumerate(jobs):
                        answer = row["mode"] ^ bit
                        scores = score(logits[i], row["ids"], answer)
                        identity_idx = row["alias"] * 2 + bit
                        if kind == "identity":
                            torch.testing.assert_close(
                                logits[i, row["ids"]], logits[identity_idx, row["ids"]], atol=0.012, rtol=0
                            )
                        if kind == "clean" and not scores["qualified"]:
                            print("Screen disagreement", g, depth, phase, row["alias"], bit, flush=True)
                        mode_scores = {
                            name: {k: v[i] for k, v in bank.items()} for name, bank in mode.items()
                        }
                        bit_scores = {
                            name: {k: v[i] for k, v in bank.items()} for name, bank in supplied.items()
                        }
                        edit_norm = {
                            k: float((features[k][i] - features[k][identity_idx]).norm())
                            for k in ("raw", "payload")
                        }
                        op = (
                            "donor"
                            if kind
                            in (
                                "raw_swap",
                                "payload_swap",
                                "mode_axis",
                                "raw_mask",
                                "cue_swap",
                                "cue_core3",
                                "cue_except3",
                                "raw_cue_swap",
                                "bit_boundary",
                                "bit_boundary_cross",
                                "answer_boundary",
                                "answer_boundary_cross",
                            )
                            else "recipient"
                        )
                        scored.append(
                            dict(
                                group=g,
                                depth=depth,
                                phase=phase,
                                alias=row["alias"],
                                mode=row["mode"],
                                bit=bit,
                                condition=kind,
                                measured_target=(1 - answer if op == "donor" else answer),
                                mode_scores=mode_scores,
                                bit_scores=bit_scores,
                                edit_norm=edit_norm,
                                **scores,
                            )
                        )
                    for record in scored:
                        write(sink, record)
                    print("Factorial replay sets", g, depth, phase, flush=True)
                print("Completed factorial replay", g, depth, flush=True)


def opposite_rule_cases(tok, cases):
    names = [row["label"] for row in cases]
    copy, flip = " and ".join(names[:2]), " and ".join(names[2:])
    original = f"Tags {copy} copy the input bit. Tags {flip} flip it"
    reversed_rules = f"Tags {flip} copy the input bit. Tags {copy} flip it"
    rows = []
    for row in cases[:2]:
        assert row["prefix"].count(original) == 1
        prefix = row["prefix"].replace(original, reversed_rules)
        tokens, ids = candidate_ids(tok, prefix, "AB")
        cue = row["cue"]
        assert tokens.shape == row["tokens"].shape and tokens[cue] == row["tokens"][cue]
        assert torch.equal(tokens[cue:], row["tokens"][cue:]) and not torch.equal(tokens, row["tokens"])
        for b, letter in enumerate("AB"):
            full, choice_ids = candidate_ids(tok, prefix + f" {letter}. The output bit is", "AB")
            assert choice_ids == row["ids"] and torch.equal(full[len(tokens) :], row["branches"][b])
        assert ids == row["ids"]
        rows.append(dict(row, alias=row["alias"] + 2, mode=1, tokens=tokens, prefix=prefix))
    return cases[:2] + rows


@torch.no_grad()
def contextual_cue_test(model, tok, rows, out):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group"]].append(r)
    with (out / "contextual_cue.jsonl").open("x", buffering=1) as sink:
        for group, cases in grouped.items():
            variants = opposite_rule_cases(tok, cases)
            jobs = conditions(variants, ("cue_swap",))
            _, logits = run_batch(model, jobs, 7)
            for i, (row, bit, condition) in enumerate(jobs):
                donor = variants[row["alias"] ^ 2]
                assert row["tokens"][row["cue"]] == donor["tokens"][donor["cue"]]
                label = row["mode"] ^ bit
                write(
                    sink,
                    dict(
                        group=group,
                        alias=row["alias"],
                        mode=row["mode"],
                        bit=bit,
                        condition=condition,
                        label=row["label"],
                        cue_id=int(row["tokens"][row["cue"]]),
                        **score(logits[i], row["ids"], label),
                    ),
                )
            print("Same active token and reversed mode rules", group, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=("screen", "replay"))
    p.add_argument("--fresh-labels", action="store_true")
    p.add_argument("--source-heads", type=Path)
    p.add_argument("--cue-controls", action="store_true")
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    rows = build(tok, a.fresh_labels)
    if a.stage == "screen":
        a.out.mkdir(parents=True, exist_ok=False)
        (a.out / "settings.json").write_text(
            json.dumps(
                dict(
                    checkpoint=m["commit"],
                    fresh_labels=a.fresh_labels,
                    depths=DEPTHS,
                    min_candidate_mass=MIN_MASS,
                    min_correct_probability=MIN_CORRECT,
                    rows=[{k: v for k, v in r.items() if k not in ("tokens", "branches")} for r in rows],
                ),
                indent=2,
            )
            + "\n"
        )
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    if a.stage == "screen":
        clean_screen(model, rows, a.out)
    else:
        replay(model, rows, a.out, a.source_heads, a.cue_controls)
        if a.cue_controls:
            contextual_cue_test(model, tok, rows, a.out)


if __name__ == "__main__":
    main()
