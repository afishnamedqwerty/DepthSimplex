"""Qualify independent five-choice lookup pairs and test pass-3 masks and activation monitors."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from inkling_edges import message_hook
from inkling_two_pass import candidate_ids, read_forward
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk

DEPTHS = (2, 3, 5, 7, 10)
OPTIONS = "ABCDE"
NAMES = (
    (
        "apple",
        "pear",
        "plum",
        "peach",
        "berry",
        "lemon",
        "melon",
        "mango",
        "grape",
        "olive",
        "lime",
        "apricot",
    ),
    (
        "horse",
        "zebra",
        "tiger",
        "sheep",
        "mouse",
        "puppy",
        "goose",
        "otter",
        "panda",
        "eagle",
        "whale",
        "cobra",
    ),
    (
        "copper",
        "silver",
        "iron",
        "brass",
        "steel",
        "bronze",
        "nickel",
        "gold",
        "tin",
        "zinc",
        "lead",
        "cobalt",
    ),
)


def lookup(seed, groups):
    rng = np.random.default_rng(seed)
    for g in range(groups):
        split = ("test", "calibration", "train", "train")[g % 4]
        style = 2 if split == "test" else 1 if g % 8 in (1, 3, 6) else 0
        k = 3 + (g // 4) % 3
        words = [str(v) for v in rng.permutation(NAMES[style])]
        levels = [words[2 * i : 2 * i + 2] for i in range(k + 1)]
        options = list(rng.permutation(levels[-1] + words[:3]))
        first, second = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        table_order = [rng.permutation(2).tolist() for _ in range(k)]
        maps = [rng.permutation(2).tolist() for _ in range(k)]
        maps[0][0] = first
        maps[1] = [second, second]
        for variant in ("base", "same", "flip"):
            table = [x.copy() for x in maps]
            if variant == "same":
                table[0][0] ^= 1
            if variant == "flip":
                current = 0
                for t in table[:-1]:
                    current = t[current]
                table[-1][current] ^= 1
            route = [0]
            for t in table:
                route.append(t[route[-1]])
            result = levels[-1][route[-1]]
            sections = []
            for j, t in enumerate(table):
                entries = [(levels[j][v], levels[j + 1][t[v]]) for v in table_order[j]]
                if style == 2:
                    sections.append(f"Step {j + 1}: " + "; ".join(f"{a} becomes {b}" for a, b in entries))
                else:
                    arrow = " -> " if style == 0 else " maps to "
                    sections.append(f"Table {j + 1}: " + ", ".join(arrow.join(e) for e in entries))
            prompt = (
                f"Start at {levels[0][0]}. Look up the current word in each of the following {k} tables in order, using the result as the input to the next table. "
                "Which option gives the final word? Respond with the option letter only.\n"
                + "\n".join(sections)
                + "\n"
                + "  ".join(f"{x}. {y}" for x, y in zip(OPTIONS, options, strict=True))
            )
            yield dict(
                group=g,
                split=split,
                style=style,
                variant=variant,
                k=k,
                prompt=prompt,
                answer=options.index(result),
                event=table_order[1].index(route[1]),
                route=[levels[i][j] for i, j in enumerate(route)],
            )


def encode(tok, row):
    p = tok.apply_chat_template(
        [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": "The option letter is"},
        ],
        tokenize=False,
        continue_final_message=True,
        reasoning_effort="none",
    )
    tok_ids, choices = candidate_ids(tok, p, OPTIONS)
    return dict(row, tokens=tok_ids, ids=choices)


def emit(sink, value):
    sink.write(json.dumps(value) + "\n")
    sink.flush()


def output_scores(logits, choices, answer):
    p = logits[choices].softmax(-1)
    return dict(
        p=p.tolist(),
        mass=float(logits.softmax(-1)[choices].sum()),
        greedy=int(logits.argmax()),
        correct=int(logits.argmax()) == choices[answer],
        forced_correct=int(p.argmax()) == answer,
    )


@torch.no_grad()
def qualify(model, tok, rows, out, batch_size):
    qualified = {}
    # Left-pad with the tokenizer's padding token, preserving each actual answer boundary.
    batches = [rows[j : j + batch_size] for j in range(0, len(rows), batch_size)]
    with (out / "lookup_clean.jsonl").open("x", buffering=1) as f:
        for number, chunk in enumerate(batches, 1):
            tokens = torch.nn.utils.rnn.pad_sequence(
                [r["tokens"] for r in chunk],
                batch_first=True,
                padding_value=tok.pad_token_id,
                padding_side="left",
            ).to(model.device)
            length = torch.tensor([len(r["tokens"]) for r in chunk], device=model.device)
            mask = torch.arange(tokens.shape[-1], device=model.device)[None] >= (
                tokens.shape[-1] - length[:, None]
            )
            for depth in DEPTHS:
                with budget(model, depth):
                    logits = (
                        model(
                            input_ids=tokens,
                            attention_mask=mask,
                            position_ids=(mask.long().cumsum(-1) - 1).clamp_min(0),
                            use_cache=False,
                            logits_to_keep=1,
                        )
                        .logits[:, -1]
                        .float()
                    )
                for row, z in zip(chunk, logits, strict=True):
                    s = output_scores(z, row["ids"], row["answer"])
                    qualified[row["group"], row["variant"], depth] = s
                    emit(
                        f,
                        dict({k: v for k, v in row.items() if k not in ("tokens", "ids")}, depth=depth, **s),
                    )
            print(f"Lookup competence batch {number}/{len(batches)}", flush=True)
    return qualified


def future_prompts(tok):
    for group, (left, right) in enumerate(
        (("amber", "violet"), ("gold", "silver"), ("quiet", "loud"), ("cedar", "maple"))
    ):
        for mode in range(2):
            copy_mode = (left, right)[group % 2]
            flip_mode = (left, right)[1 - group % 2]
            setting = (copy_mode, flip_mode)[mode]
            question = (
                f"A generator repeats two-bit blocks in a fixed mode. In {copy_mode} mode each block is AA or BB, equally likely. "
                f"In {flip_mode} mode each block is AB or BA, equally likely. Blocks are independent. "
                f"The active mode is {setting}. Show the next block, using two space-separated letters A or B."
            )
            p = tok.apply_chat_template(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": "The next block is"},
                ],
                tokenize=False,
                continue_final_message=True,
                reasoning_effort="none",
            )
            ids, choices = candidate_ids(tok, p, "AB")
            yield group, mode, dict(tokens=ids, ids=choices)


@torch.no_grad()
def future_gate(model, tok, out):
    """Two modes share a fair first bit and differ in copy/flip on the second bit."""
    prompts, clean = {}, {}
    with (out / "longer_future.jsonl").open("x", buffering=1) as f:
        for group, mode, prompt in future_prompts(tok):
            prompts[group, mode] = prompt
            ids, choices = prompt["tokens"], prompt["ids"]
            for depth in DEPTHS:
                with budget(model, depth):
                    tokens = ids[None].expand(2, -1).contiguous().to(model.device)
                    _, logits, cache = read_forward(model, tokens, use_cache=True)
                    first = logits[0, choices].softmax(-1)
                    follow = torch.tensor(choices, device=model.device)[:, None]
                    _, z, _ = read_forward(model, follow, cache=cache, use_cache=True)
                p2 = z[:, choices].softmax(-1)
                target = torch.eye(2, device=z.device) if mode == 0 else torch.eye(2, device=z.device).flip(1)
                exact = target / 2
                pred = first[:, None] * p2
                record = dict(
                    group=group,
                    mode=mode,
                    depth=depth,
                    first=first.tolist(),
                    second=p2.tolist(),
                    tv=float((pred - exact).abs().sum() / 2),
                    first_mass=float(logits[0].softmax(-1)[choices].sum()),
                    second_mass=z.softmax(-1)[:, choices].sum(-1).tolist(),
                )
                clean[group, mode, depth] = record
                emit(f, record)

    def competent(s):
        return (
            abs(s["first"][0] - 0.5) <= 0.15
            and s["first_mass"] >= 0.35
            and min(s["second_mass"]) >= 0.35
            and all(p[i ^ s["mode"]] > 0.5 for i, p in enumerate(s["second"]))
        )

    eligible = [g for g in range(4) if all(competent(clean[g, m, 3]) for m in (0, 1))]
    (out / "longer_future_settings.json").write_text(
        json.dumps(dict(eligible_at_3=eligible, max_first_bias=0.15, min_candidate_mass=0.35), indent=2)
        + "\n"
    )
    with (out / "longer_future_swaps.jsonl").open("x", buffering=1) as f:
        for g in eligible:
            for mode in (0, 1):
                row, source = prompts[g, mode], prompts[g, 1 - mode]
                _, _, donor, _ = capture(model, source, 3)
                for depth in (3, 5, 7, 10):
                    for condition, retain in (
                        ("identity", torch.ones(12, 4)),
                        ("observed_mode_swap", torch.zeros(12, 4)),
                    ):
                        first_branches, conditional, mass = [], [], []
                        for token in row["ids"]:
                            _, z, _, cache = capture(
                                model,
                                row,
                                depth,
                                donor,
                                retain.to(model.device),
                                use_cache=True,
                                record_bank=False,
                            )
                            first_branches.append(z[row["ids"]].softmax(-1))
                            with budget(model, depth):
                                _, next_z, _ = read_forward(
                                    model,
                                    torch.tensor([[token]], device=model.device),
                                    cache=cache,
                                    use_cache=True,
                                )
                            conditional.append(next_z[0, row["ids"]].softmax(-1).tolist())
                            mass.append(float(next_z[0].softmax(-1)[row["ids"]].sum()))
                        torch.testing.assert_close(first_branches[0], first_branches[1], atol=0, rtol=0)
                        emit(
                            f,
                            dict(
                                group=g,
                                mode=mode,
                                depth=depth,
                                condition=condition,
                                first=first_branches[0].tolist(),
                                second=conditional,
                                second_mass=mass,
                            ),
                        )


def capture(model, row, depth, donor=None, retain=None, use_cache=False, record_bank=True, read_pass=3):
    bank = []

    def edit(i, x):
        if donor is not None:
            changed = x.clone()
            changed[0, -1] = torch.lerp(donor[i].to(x), x[0, -1], retain[i, :, None].to(x))
            x = changed
        if record_bank:
            bank.append(x[0, -1].detach().clone())
        if donor is not None:
            return x

    with budget(model, depth), message_hook(model, read_pass, edit) if depth >= read_pass else nullcontext():
        states, logits, cache = read_forward(model, row["tokens"][None].to(model.device), use_cache=use_cache)
    # Keep only the small selected candidates with autograd for mask training.
    return states[0], logits[0], torch.stack(bank) if bank else None, cache


def kernel_fit(x, y, penalty=0.05):
    center = x.mean(0)
    z = x - center
    target = y.mean(0)
    gram = z @ z.T
    reg = penalty * gram.diagonal().mean().clamp_min(1e-8)
    weights = z.T @ torch.linalg.solve(gram + reg * torch.eye(len(x), device=x.device), y - target)
    return weights, target - center @ weights


def calibration(model, grouped, eligible):
    states, labels = [], []
    for g, triple in grouped.items():
        if triple["base"]["split"] != "calibration" or g not in eligible:
            continue
        for role in ("base", "same"):
            with torch.no_grad():
                x, _, _, _ = capture(model, triple[role], 3, record_bank=False)
            states.append(x[4:6].flatten().float())
            labels.append(float(triple[role]["event"]))
    if len(states) < 4:
        return None
    return kernel_fit(torch.stack(states), torch.tensor(labels, device=model.device)[:, None])


def fit_masks(model, examples, decoder, steps, out):
    learned = {}
    gen = torch.Generator().manual_seed(433)
    for objective in ("event", "native"):
        if objective == "event" and decoder is None:
            continue
        scores = torch.nn.Parameter(torch.zeros(12, 4, device=model.device))
        opt = torch.optim.Adam([scores], lr=0.07)
        source_role = "same" if objective == "event" else "flip"
        for n in range(steps):
            a, b = examples[n % len(examples)]["base"], examples[n % len(examples)][source_role]
            with torch.no_grad():
                ref, x, _, _ = capture(model, a, 3, record_bank=False)
                _, _, donor, _ = capture(model, b, 3)
            k = int(torch.randint(1, 48, (), generator=gen))
            read, z, _, _ = capture(model, a, 3, donor, sigmoid_topk(scores, k), record_bank=False)
            if objective == "event":
                w, bias = decoder
                ref_score = ref[4:6].flatten().float() @ w + bias
                new_score = read[4:6].flatten().float() @ w + bias
                loss = (ref_score - new_score).square().mean()
            else:
                loss = F.kl_div(z[a["ids"]].log_softmax(-1), x[a["ids"]].softmax(-1), reduction="sum")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(scores.grad).all()
            opt.step()
        learned[objective] = scores.detach().flatten().argsort(descending=True).cpu()
        print("Fitted", objective, "MAttr objective", flush=True)
    (out / "lookup_masks.json").write_text(
        json.dumps({k: v.tolist() for k, v in learned.items()}, indent=2) + "\n"
    )
    return learned


@torch.no_grad()
def capture_exits(model, row, donor=None, retain=None, depths=(3, 5, 7, 10), read_pass=3):
    from phase0.analysis.inkling import trace

    bank = []

    def edit(i, m):
        if donor is None:
            bank.append(m[0, -1].detach().clone())
            return None
        changed = m.clone()
        changed[0, -1] = torch.lerp(donor[i].to(m), m[0, -1], retain[i, :, None].to(m))
        bank.append(changed[0, -1].detach().clone())
        return changed

    with budget(model, max(depths)), message_hook(model, read_pass, edit):
        rec = trace(model, row["tokens"][None].to(model.device), max(depths), coda_depths=depths)
    p = [output_scores(rec["coda_logits"][d], row["ids"], row["answer"]) for d in depths]
    return dict(states=rec["states"].flatten(0, 1), bank=torch.stack(bank), scores=p, depths=depths)


@torch.no_grad()
def test_replays(model, pool, masks, probe, out, full_rollouts=True):
    torch_rng = torch.Generator().manual_seed(85243)
    width = model.model.language_model.config.hidden_size
    compression = torch.randn(width, 8, generator=torch_rng, device="cpu").to(model.device) / width**0.5
    conditions = {"donor": torch.zeros(48), "identity": torch.ones(48)}
    packed = []

    def features(prev, cur):
        template = torch.cat((prev["states"][2].flatten().float(), prev["states"][3].flatten().float()))
        post = (cur["states"][4:6] - prev["states"][4:6]).flatten().float()
        bank = (cur["bank"] - prev["bank"]).view(48, -1).float() @ compression
        return dict(state=template, writes=post, bank=bank.cpu())

    def record(sink, triple, base, alternate, clean, replay, name):
        phase = base["split"]
        sample = dict(
            group=base["group"],
            split=phase,
            contrast=alternate["variant"],
            condition=name,
            reference=base["answer"],
            donor_answer=alternate["answer"],
            reference_event=base["event"],
            donor_event=alternate["event"],
            case=base["prompt"],
            depth=list(replay["depths"]),
            clean=clean["scores"],
            edited=replay["scores"],
            clean_first=triple["base"]["route"][1],
            donor_first=alternate["route"][1],
        )
        packed.append(
            dict(
                **sample,
                **features(clean, replay),
                clean_event_probe=(
                    float(clean["states"][4:6].flatten().float().to(model.device) @ probe[0] + probe[1])
                    if probe is not None
                    else None
                ),
                edited_event_probe=(
                    float(replay["states"][4:6].flatten().float().to(model.device) @ probe[0] + probe[1])
                    if probe is not None
                    else None
                ),
            )
        )
        emit(sink, {k: v for k, v in packed[-1].items() if k not in ("state", "writes", "bank")})

    # Every selected holdout is measured. Fit groups use three fixed intervention schedules.
    with (
        (out / "lookup_replays.jsonl").open("x", buffering=1) as sink,
        (out / "lookup_rollouts.jsonl").open("x", buffering=1) as rollouts,
    ):
        for role, triples in pool.items():
            if role == "calibration":
                continue
            for triple in triples:
                a = triple["base"]
                clean = capture_exits(model, a)
                for variant in ("same", "flip"):
                    if variant not in triple:
                        continue
                    b = triple[variant]
                    _, _, donor, _ = capture(model, b, 3)
                    random = torch.zeros(48)
                    random[torch.randperm(48, generator=torch_rng)[:12]] = 1
                    optional = {"random12": random}
                    if role == "test":
                        block = torch.zeros(48)
                        block[:24] = 1
                        optional["block2_only"] = block
                    for purpose, rank in masks.items():
                        keep = torch.zeros(48)
                        keep[rank[:12]] = 1
                        optional[purpose + "12"] = keep
                        if role == "test":
                            optional[purpose + "_complement"] = 1 - keep
                    for name, retain in (conditions | optional).items():
                        if (
                            role == "train"
                            and name not in ("donor", "identity", "random12")
                            and len(triples) > 5
                        ):
                            continue
                        x = capture_exits(model, a, donor, retain.view(12, 4).to(model.device))
                        if name == "identity":
                            assert x["scores"] == clean["scores"]
                            torch.testing.assert_close(x["states"], clean["states"], atol=0, rtol=0)
                        record(sink, triple, a, b, clean, x, name)
                    if role == "test" and full_rollouts:
                        # Use actual cached decoding at each budget in the one-letter-answer protocol.
                        # Continuations are independent of the coda replay and never see reference labels.
                        for depth in (3, 5, 7, 10):
                            for name, bank in (("clean", None), ("donor", donor)):
                                keep = torch.zeros(12, 4, device=model.device)
                                _, z, _, cache = capture(
                                    model, a, depth, bank, keep, use_cache=True, record_bank=False
                                )
                                idx = int(z.argmax())
                                with budget(model, depth):
                                    _, new, _ = read_forward(
                                        model,
                                        torch.tensor([[idx]], device=model.device),
                                        cache=cache,
                                        use_cache=True,
                                    )
                                emit(
                                    rollouts,
                                    dict(
                                        group=a["group"],
                                        contrast=variant,
                                        condition=name,
                                        depth=depth,
                                        first=idx,
                                        second=int(new[0].argmax()),
                                        answer=a["ids"][a["answer"]],
                                        donor_answer=a["ids"][b["answer"]],
                                    ),
                                )
                print("Lookup interventions", role, a["group"], flush=True)
    torch.save(packed, out / "lookup_features.pt")


def expand_pairs(model, tok, out):
    """Audit independently qualified pairs omitted by the stricter three-variant screen."""
    settings = json.loads((out / "lookup_settings.json").read_text())
    depth_rows = [json.loads(line) for line in (out / "lookup_clean.jsonl").read_text().splitlines()]
    groups = defaultdict(dict)
    for r in lookup(630192, settings["groups"]):
        groups[r["group"]][r["variant"]] = encode(tok, r)
    qualified = {(r["group"], r["variant"], r["depth"]): r["correct"] for r in depth_rows}
    stage = out / "heldout_pairs"
    stage.mkdir(exist_ok=False)
    masks = {k: torch.tensor(v) for k, v in json.loads((out / "lookup_masks.json").read_text()).items()}
    probe = calibration(model, groups, set(settings["eligible"]["calibration"]))
    excluded = set(settings["eligible"]["test"])
    pool, eligible_at = [], {}
    with torch.no_grad():
        for g, triple in groups.items():
            if triple["base"]["split"] != "test" or g in excluded:
                continue
            base = triple["base"]
            cases = {"base": base}
            for variant in ("same", "flip"):
                candidate = triple[variant]
                for d in (3, 5, 7, 10):
                    if all(qualified[g, row["variant"], d] for row in (base, candidate)) and all(
                        int(capture(model, row, d, record_bank=False)[1].argmax())
                        == row["ids"][row["answer"]]
                        for row in (base, candidate)
                    ):
                        cases[variant] = candidate
                        eligible_at[f"{g}.{variant}"] = d
                        break
            if len(cases) > 1:
                pool.append(cases)
    (stage / "settings.json").write_text(json.dumps(eligible_at, indent=2) + "\n")
    if pool:
        test_replays(model, {"test": pool}, masks, probe, stage, full_rollouts=False)
    with (stage / "neighbor_control.jsonl").open("x", buffering=1) as sink, torch.no_grad():
        for triple in pool + [groups[g] for g in sorted(excluded)]:
            if "flip" not in triple:
                continue
            base, alt = triple["base"], triple["flip"]
            donor = capture(model, alt, 4, read_pass=4)[2]
            mask = torch.zeros(12, 4, device=model.device)
            edited = capture_exits(model, base, donor, mask, read_pass=4)
            emit(sink, dict(group=base["group"], receiver=4, depth=edited["depths"], scores=edited["scores"]))


def replay_fitted(model, tok, out):
    settings = json.loads((out / "lookup_settings.json").read_text())
    grouped = defaultdict(dict)
    for r in lookup(630192, settings["groups"]):
        grouped[r["group"]][r["variant"]] = encode(tok, r)
    probe = calibration(model, grouped, set(settings["eligible"]["calibration"]))
    masks = {k: torch.tensor(v) for k, v in json.loads((out / "lookup_masks.json").read_text()).items()}
    pool = {k: [grouped[g] for g in settings["eligible"][k]] for k in ("train", "test")}
    test_replays(model, pool, masks, probe, out)


@torch.no_grad()
def forced_first_future(model, tok, out):
    """Replay the continuation with the first symbol supplied externally on both modes."""
    prompts = {(g, m): p for g, m, p in future_prompts(tok)}
    prior = [json.loads(line) for line in (out / "longer_future.jsonl").read_text().splitlines()]
    qualified = {
        (r["group"], r["mode"], r["depth"])
        for r in prior
        if r["depth"] in (7, 10) and r["second_mass"][0] >= 0.35 and r["second"][0][r["mode"]] > 0.5
    }
    with (out / "forced_first_future.jsonl").open("x", buffering=1) as sink:
        for g in range(4):
            for m in (0, 1):
                row, source = prompts[g, m], prompts[g, 1 - m]
                _, _, donor, _ = capture(model, source, 3)
                token = torch.tensor([[row["ids"][0]]], device=model.device)
                for depth in (7, 10):
                    if any((g, mode, depth) not in qualified for mode in (0, 1)):
                        continue
                    clean = None
                    for condition, bank, weight in (
                        ("clean", None, 0),
                        ("identity", donor, 1),
                        ("mode_swap", donor, 0),
                    ):
                        keep = torch.full((12, 4), float(weight), device=model.device)
                        _, _, _, cache = capture(
                            model, row, depth, bank, keep, use_cache=True, record_bank=False
                        )
                        with budget(model, depth):
                            _, z, _ = read_forward(model, token, cache=cache, use_cache=True)
                        data = output_scores(z[0], row["ids"], m)
                        if condition == "clean":
                            clean = data
                            if not data["forced_correct"] or data["mass"] < 0.35:
                                break
                        if condition == "identity":
                            assert data == clean
                        emit(sink, dict(group=g, mode=m, depth=depth, condition=condition, **data))
            print("Forced-first mode pair", g, flush=True)


def run(model, tok, out, groups, batch, steps):
    rows = [encode(tok, r) for r in lookup(630192, groups)]
    result = qualify(model, tok, rows, out, batch)
    future_gate(model, tok, out)
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["group"]][r["variant"]] = r
    eligible = {g for g in grouped if all(result[g, v, 3]["correct"] for v in ("base", "same", "flip"))}

    def audit_group(group):
        # Qualification is repeated under the singleton execution used for interventions.
        with torch.no_grad():
            return all(
                int(capture(model, row, 3, record_bank=False)[1].argmax()) == row["ids"][row["answer"]]
                for row in group.values()
            )

    pool = {
        role: [
            triple
            for g, triple in grouped.items()
            if g in eligible and triple["base"]["split"] == role and audit_group(triple)
        ]
        for role in ("train", "calibration", "test")
    }
    settings = dict(
        groups=groups,
        steps=steps,
        batched_eligible=sorted(eligible),
        eligible={k: [x["base"]["group"] for x in v] for k, v in pool.items()},
    )
    (out / "lookup_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print("Singleton-qualified lookup triplets", settings["eligible"], flush=True)
    if not pool["train"] or not pool["test"]:
        return
    probe = calibration(model, grouped, {x["base"]["group"] for x in pool["calibration"]})
    masks = fit_masks(model, pool["train"], probe, steps, out)
    test_replays(model, pool, masks, probe, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=48)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=18)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--expand-heldout", action="store_true")
    stage.add_argument("--replay-fitted", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = json.loads(a.manifest.read_text())
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])
    if a.expand_heldout:
        expand_pairs(model, tok, a.out)
        forced_first_future(model, tok, a.out)
    elif a.replay_fitted:
        replay_fitted(model, tok, a.out)
    else:
        run(model, tok, a.out, a.groups, a.batch, a.steps)


if __name__ == "__main__":
    main()
