"""Plan, screen, and test randomized two-hop lookup in Depth-3 Inkling.

Run from phase0. The plan stage uses the pinned local tokenizer. The screen,
fp32, and bf16 stages use the pinned model and write to the same output directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, journal, line_records
from inkling_depth3_das import bank_matrix, splice
from inkling_depth3_provenance import final_row_experts
from inkling_depth3_vertical import call, capture_frame, changes, guarded_prefix
from inkling_icl_das import SCOPES, pairs, scores, train
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget

MANIFEST = Path("runs/inkling_chat_pilot/manifest.json")
SIZES = (4, 5, 6)
COUNTS = {"design": 32, "calibration": 24, "test": 48}
RANKS = (8, 16, 32)
SEED = 625821
FACTOR = "data"
FEWSHOT_NEWLINE = [
    {
        "role": "user",
        "content": (
            "Map 1:\nG -> P\nH -> Q\nI -> R\n"
            "Map 2:\nQ -> 2\nR -> 3\nP -> 1\n"
            "Start = H. Apply Map 1 to Start, then apply Map 2 to that result. Output only the final symbol."
        ),
    },
    {"role": "assistant", "content": "The final symbol is 2"},
    {
        "role": "user",
        "content": (
            "Map 1:\nH -> R\nG -> Q\nI -> P\n"
            "Map 2:\nP -> 3\nQ -> 1\nR -> 2\n"
            "Start = G. Apply Map 1 to Start, then apply Map 2 to that result. Output only the final symbol."
        ),
    },
    {"role": "assistant", "content": "The final symbol is 1"},
]


def update_summary(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    center = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * (p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5 / (1 + z ** 2 / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def permutation(rng, keys, values, fixed=None):
    result = dict(fixed or {})
    free_keys = [k for k in keys if k not in result]
    free_values = [v for v in values if v not in result.values()]
    result.update(zip(free_keys, rng.permutation(free_values).tolist(), strict=True))
    return result


def swap_values(mapping, left, right):
    return mapping | {left: mapping[right], right: mapping[left]}


def make_group(rng, size, split, index):
    start, middle, end = (tuple(rng.permutation(pool).tolist()[:size])
                          for pool in (list("ABCDEF"), list("JKLMNO"), list("UVWXYZ")))
    a, c, b = start[:3]
    f, g = permutation(rng, start, middle), permutation(rng, middle, end)
    m = f[a]
    q, third, fourth = [key for key in middle if key != m][:3]
    g_alt = swap_values(g, q, third)
    f_alt = swap_values(f, a, next(key for key in start if f[key] == q))

    def job(name, x, first, second, reverse=False):
        new_order = name in ("recipient", "changed_donor", "same_donor")
        order1 = rng.permutation(start).tolist() if new_order else first_order
        order2 = rng.permutation(middle).tolist() if new_order else second_order
        if reverse:
            order1, order2 = order1[::-1], order2[::-1]
        return dict(name=name, start=x, first=[(k, first[k]) for k in order1],
                    second=[(k, second[k]) for k in order2], middle=first[x], answer=second[first[x]])

    recipient = job("recipient", a, f, g)
    first_order = [k for k, _ in recipient["first"]]
    second_order = [k for k, _ in recipient["second"]]
    jobs = [recipient, job("different_reader", a, f, g_alt)]
    for name, key, value in (("changed_donor", c, q), ("same_donor", b, m)):
        f_donor = permutation(rng, start, middle, {key: value})
        g_donor = permutation(rng, middle, end, {value: g[fourth]})
        jobs.append(job(name, key, f_donor, g_donor))
    jobs.extend([
        job("native_target", a, f_alt, g),
        job("native_target_alternate_reader", a, f_alt, g_alt),
        job("answer_matched_different_middle", a, f_alt, swap_values(g, m, q)),
        job("row_order_control", a, f, g, reverse=True),
    ])
    return dict(group=f"{size}-{split}-{index:02d}", size=size, split=split, style=index % 2,
                starts=sorted(start), middles=sorted(middle), outputs=sorted(end), jobs=jobs)


def plan_groups():
    rng = np.random.default_rng(SEED)
    return [make_group(rng, size, split, index) for size in SIZES
            for split, count in COUNTS.items() for index in range(count)]


def encode(tok, group, framing="zero_shot"):
    connector = " -> " if (framing == "newline_2shot" or group["style"] == 0) else " maps to "
    symbols = sorted(group["middles"] + group["outputs"])
    prefill = "The final symbol is"
    tokens, regions, candidates = [], [], []
    for job in group["jobs"]:
        start = "Start = " + job["start"]
        if framing == "newline_2shot":
            table1 = "\n".join(connector.join(row) for row in job["first"])
            table2 = "\n".join(connector.join(row) for row in job["second"])
            question = (
                f"Map 1:\n{table1}\nMap 2:\n{table2}\n{start}. "
                "Apply Map 1 to Start, then apply Map 2 to that result. Output only the final symbol."
            )
            messages = FEWSHOT_NEWLINE + [dict(role="user", content=question), dict(role="assistant", content=prefill)]
        else:
            table1 = "; ".join(connector.join(row) for row in job["first"])
            table2 = "; ".join(connector.join(row) for row in job["second"])
            question = (
                f"Map 1: {table1}\nMap 2: {table2}\n{start}. "
                "Apply Map 1 to Start, then apply Map 2 to that result. Output only the final symbol."
            )
            messages = [dict(role="user", content=question), dict(role="assistant", content=prefill)]
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False, reasoning_effort="none", continue_final_message=True,
        )
        ids, options = candidate_ids(tok, prompt, symbols)
        start_pos = prompt.rindex(start) + len("Start = ")
        first_pos = prompt.rindex(table1)
        offsets = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        spans = {}
        for name, begin, end in (("input", start_pos, start_pos + 1), ("op1", first_pos, first_pos + len(table1))):
            positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > begin]
            if not positions or positions != list(range(positions[0], positions[-1] + 1)):
                raise ValueError(f"Noncontiguous {name} span in {group['group']}")
            spans[name] = (positions[0], positions[-1] + 1)
        spans["final"] = (len(ids) - 1, len(ids))
        tokens.append(ids)
        regions.append(spans)
        candidates.append(options)
    if any(r != regions[0] for r in regions) or any(ids != candidates[0] for ids in candidates):
        raise ValueError(f"Mismatched token coordinates for {group['group']}")
    gold = [job["answer"] for job in group["jobs"]]
    foils = (gold[0], gold[2], group["jobs"][2]["middle"])
    if gold[0] != gold[1] or gold[6] != gold[0] or gold[7] != gold[0]:
        raise ValueError("Native base and same-answer controls disagree")
    if gold[4] == gold[5] or any(gold[i] in foils for i in (4, 5)):
        raise ValueError("Counterfactual targets collide with controls")
    return dict(group=group["group"], tokens=tokens + tokens[:2], regions=regions[0], gold=gold,
                middle=[job["middle"] for job in group["jobs"]],
                outputs=group["outputs"],
                ids=dict(zip(symbols, candidates[0], strict=True)),
                stages={FACTOR: [(0, 2, 3, gold[4], foils), (1, 2, 3, gold[5], foils)]})


def native_scores(base, case):
    p = base[:8].softmax(-1)
    option_ids = list(case["ids"].values())
    output_ids = [case["ids"][symbol] for symbol in case["outputs"]]
    answers = [case["ids"][answer] for answer in case["gold"]]
    return dict(top1=[a == b for a, b in zip(p.argmax(-1).tolist(), answers, strict=True)],
                forced=[output_ids[i] == a for i, a in zip(p[:, output_ids].argmax(-1).tolist(), answers, strict=True)],
                output_mass=p[:, output_ids].sum(-1).tolist(),
                option_mass=p[:, option_ids].sum(-1).tolist())


@torch.no_grad()
def screen(model, tok, groups, out, framing="zero_shot"):
    base_path = out / "screen_base.jsonl"
    base = {r["group"]: r for r in line_records(base_path)}
    for group in groups:
        if group["split"] != "calibration" or group["group"] in base:
            continue
        case = encode(tok, group, framing=framing)
        logits, _ = call(model, case["tokens"][0][None].to(model.device))
        row = dict(group=group["group"], size=group["size"],
                   top1=int(logits[0].argmax()) == case["ids"][case["gold"][0]],
                   forced=max(case["outputs"], key=lambda symbol: float(logits[0, case["ids"][symbol]])) == case["gold"][0])
        journal(base_path, row)
        base[row["group"]] = row
    stats = {}
    for size in SIZES:
        records = [r for r in base.values() if r["size"] == size]
        stats[size] = dict(n=len(records), base_top1=sum(r["top1"] for r in records),
                           base_forced=sum(r["forced"] for r in records))
    path = out / "screen.jsonl"
    full = {r["group"]: r for r in line_records(path)}
    selected = None
    for size in reversed(SIZES):
        summary = stats[size]
        if not summary["n"] or summary["base_top1"] / summary["n"] < 0.85:
            continue
        for group in groups:
            if group["size"] != size or group["split"] == "test" or group["group"] in full:
                continue
            case = encode(tok, group, framing=framing)
            raw = call(model, torch.stack(case["tokens"][:8]).to(model.device))[0]
            row = dict(group=group["group"], size=size, split=group["split"], **native_scores(raw, case))
            journal(path, row)
            full[row["group"]] = row
        for split in ("calibration", "design"):
            summary[f"all_native_{split}"] = sum(all(r["top1"]) for r in full.values()
                                                  if r["split"] == split and r["size"] == size)
        if min(summary["all_native_calibration"], summary["all_native_design"]) >= 12:
            selected = size
            break
    update_summary(out / "screen.json", dict(selected_size=selected, stats=stats))


@torch.no_grad()
def fp32_frame(model, tok, group, framing="zero_shot"):
    case = encode(tok, group, framing=framing)
    frame = capture_frame(model, torch.stack(case["tokens"]).to(model.device), case["regions"])
    frame["case"] = case
    frame["competence"] = native_scores(frame["full"], case)
    keys = {key for sites in SCOPES.values() for key in sites}
    for bank in ("ws", "local"):
        frame[bank] = {key: frame[bank][key] for key in keys}
    del frame["kv"]
    return frame


@torch.no_grad()
def verify_fp32(model, frame, keys, basis):
    case = frame["case"]
    recipe = pairs(case, FACTOR)
    replay, _ = call(model, frame["packet"], edits=splice(frame["local"], keys, basis, recipe))
    intact, _ = call(model, frame["tokens"], edits=splice(frame["ws"], keys, basis, recipe))
    rows = scores(frame["full"], replay, case, FACTOR)
    other = scores(frame["full"], intact, case, FACTOR)
    drift = tv(replay.softmax(-1) - intact.softmax(-1))
    for row, direct in zip(rows, other, strict=True):
        i = row["recipient"]
        row["reference_tv"] = float(max(drift[i], drift[i + 8]))
        row["qualifies"] &= direct["qualifies"] and row["reference_tv"] < 0.001
    return rows


def get_fit_features(frame):
    charts = {name: bank_matrix(frame["ws"], keys)[:8].cpu().numpy() for name, keys in SCOPES.items()}
    labels = np.asarray(frame["case"]["middle"])
    return charts, labels


def fp32(model, tok, groups, out, framing="zero_shot"):
    from sklearn.linear_model import LogisticRegression

    screen_rows = {r["group"]: r for r in line_records(out / "screen.jsonl")}
    train_paths, cal_paths, train_features = [], [], []
    frame_dir = out / "frames"
    frame_dir.mkdir(exist_ok=True)
    for group in groups:
        if group["split"] == "test" or not all(screen_rows[group["group"]]["top1"]):
            continue
        path = frame_dir / f"{group['group']}.pt"
        if not path.exists():
            torch.save(fp32_frame(model, tok, group, framing=framing), path)
        frame = torch.load(path, weights_only=False, map_location=model.device)
        if frame["accepted"] and all(frame["competence"]["top1"]):
            if group["split"] == "design":
                train_paths.append(path)
                train_features.append(get_fit_features(frame))
            else:
                cal_paths.append(path)
        del frame
    if min(len(train_paths), len(cal_paths)) < 12:
        raise RuntimeError(f"Too few competent FP32 replay groups: {len(train_paths)} design, {len(cal_paths)} calibration")
    labels = np.concatenate([v[1] for v in train_features])
    probes = {name: LogisticRegression(max_iter=1000).fit(
        np.concatenate([charts[name] for charts, _ in train_features]), labels) for name in SCOPES}
    frozen_path = out / "frozen.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
    else:
        frozen = {}
        for name, keys in SCOPES.items():
            evaluations = {}
            for rank in RANKS:
                path = out / f"{name}_{rank}.pt"
                if not path.exists():
                    basis, loss = train(model, train_paths, keys, FACTOR, rank, SEED + rank, 3)
                    torch.save(dict(basis=basis.cpu(), loss=loss), path)
                basis = torch.load(path, weights_only=True, map_location=model.device)["basis"]
                cal = []
                for sample in cal_paths:
                    frame = torch.load(sample, weights_only=False, map_location=model.device)
                    cal.append(verify_fp32(model, frame, keys, basis))
                    del frame
                evaluations[rank] = dict(both=sum(all(r["qualifies"] for r in batch) for batch in cal),
                                         mean_gain=float(np.mean([r["target_gain"] for batch in cal for r in batch])))
            rank = max(RANKS, key=lambda r: (evaluations[r]["both"], evaluations[r]["mean_gain"], -r))
            frozen[name] = dict(rank=rank, calibration=evaluations)
        primary = max(frozen, key=lambda name: (
            frozen[name]["calibration"][frozen[name]["rank"]]["both"],
            frozen[name]["calibration"][frozen[name]["rank"]]["mean_gain"],
        ))
        save(frozen_path, dict(primary=primary, boundaries=frozen))
    bases = load_bases(model, out)
    shams = random_bases(bases)
    path = out / "fp32.jsonl"
    tested = {r["group"] for r in line_records(path)}
    for group in groups:
        if group["split"] != "test" or group["group"] in tested:
            continue
        frame = fp32_frame(model, tok, group, framing=framing)
        x, truth = get_fit_features(frame)
        guesses = {name: probe.predict(x[name]).tolist() for name, probe in probes.items()}
        effects = {}
        if frame["accepted"] and all(frame["competence"]["top1"]):
            for name, keys in SCOPES.items():
                effects[name] = {arm: verify_fp32(model, frame, keys, candidate[name])
                                 for arm, candidate in (("trained", bases), ("random", shams))}
        journal(path, dict(group=group["group"], style=group["style"], accepted=frame["accepted"], drift=frame["drift"],
                           competence=frame["competence"], middle=truth.tolist(), probes=guesses, effects=effects))


def load_bases(model, out):
    frozen = json.loads((out / "frozen.json").read_text())["boundaries"]
    return {name: torch.load(out / f"{name}_{row['rank']}.pt", weights_only=True,
                             map_location=model.device)["basis"] for name, row in frozen.items()}


def random_bases(bases):
    rng = torch.Generator(device=next(iter(bases.values())).device).manual_seed(SEED + 1)
    return {name: torch.linalg.qr(torch.randn(basis.shape, device=basis.device, generator=rng)).Q
            for name, basis in bases.items()}


def early_answer_flips(original, edited, preceding):
    return sum(int((original[i][:, -1] != edited[i][:, -1]).any(-1).sum()) for i in preceding)


@torch.no_grad()
def bf16(model, tok, groups, out, framing="zero_shot"):
    bases = load_bases(model, out)
    shams = random_bases(bases)
    path = out / "bf16.jsonl"
    tested = {r["group"] for r in line_records(path)}
    order = [site for block in block_sites(model).values() for site in block]
    end_of_block = {block: sites[-1] for block, sites in block_sites(model).items()}
    # B2 is the first edited write. B3 routers may legitimately respond to that edit.
    preceding = {name: order[:order.index(end_of_block[f"{name}B2"]) + 1] for name in SCOPES}
    for group in groups:
        if group["split"] != "test" or group["group"] in tested:
            continue
        case = encode(tok, group, framing=framing)
        lanes, no_ops = [], []
        for tokens in case["tokens"][:8]:
            ids = tokens[None].to(model.device)
            tape, bank = {}, {}
            with guarded_prefix(model, tape, capture=True):
                logits, route = call(model, ids, stash=bank, trace=True)
            with guarded_prefix(model, tape), final_row_experts(model, True):
                sham, sham_route = call(model, ids, trace=True)
            no_ops.append(torch.equal(logits, sham) and not changes(route, sham_route)["sites"])
            lanes.append(dict(ids=ids, logits=logits[0], tape=tape, route=route, bank=bank))
        lanes += lanes[:2]
        base = torch.stack([r["logits"] for r in lanes])
        competence = native_scores(base, case)
        effects = {}
        if all(no_ops) and all(competence["top1"]):
            bank = {k: torch.cat([r["bank"][k] for r in lanes]) for k in lanes[0]["bank"]}
            recipe = pairs(case, FACTOR)
            for name, keys in SCOPES.items():
                effects[name] = {}
                for arm, candidate in (("trained", bases), ("random", shams)):
                    edited = base.clone()
                    patches = splice(bank, keys, candidate[name], recipe)
                    flips = {}
                    for i, _ in recipe:
                        lane = lanes[i]
                        patch = {key: {0: values[i]} for key, values in patches.items()}
                        with guarded_prefix(model, lane["tape"]), final_row_experts(model, True):
                            z, route = call(model, lane["ids"], edits=patch, trace=True)
                        edited[i] = z[0]
                        flips[i] = changes(lane["route"], route) | {
                            "early_answer": early_answer_flips(lane["route"], route, preceding[name]),
                        }
                    result = scores(base, edited, case, FACTOR)
                    for row in result:
                        i = row["recipient"]
                        row["prefix_flips"] = max(flips[j]["before_receiver"] for j in (i, i + 8))
                        row["pre_edit_answer_flips"] = max(flips[j]["early_answer"] for j in (i, i + 8))
                        row["answer_row_flips"] = flips[i]["at_receiver"]
                        row["qualifies"] &= row["prefix_flips"] == 0 and row["pre_edit_answer_flips"] == 0
                    effects[name][arm] = result
        journal(path, dict(group=group["group"], style=group["style"], competence=competence,
                           exact_no_op=no_ops, effects=effects))


def report(out):
    fp, bf = ({r["group"]: r for r in line_records(out / f"{arm}.jsonl")} for arm in ("fp32", "bf16"))
    rows = {}
    for name in SCOPES:
        scores_by_precision = {}
        for label, arm in (("fp32", fp), ("bf16", bf)):
            if not arm:
                continue
            eligible = [r["effects"][name] for r in arm.values() if name in r["effects"]]
            trained = sum(all(v["qualifies"] for v in r["trained"]) for r in eligible)
            scores_by_precision[label] = dict(
                all_groups=len(arm), base_top1=sum(r["competence"]["top1"][0] for r in arm.values()),
                eligible_groups=len(eligible), trained_both=trained, ci95_conditional=wilson(trained, len(eligible)),
                ci95_all=wilson(trained, len(arm)),
                random_both=sum(all(v["qualifies"] for v in r["random"]) for r in eligible),
            )
        shared = [k for k in fp.keys() & bf.keys() if name in fp[k]["effects"] and name in bf[k]["effects"]]
        portable = sum(all(v["qualifies"] for arm in (fp, bf) for v in arm[k]["effects"][name]["trained"])
                       for k in shared)
        probe = dict(n_rows=8 * len(fp), correct=sum(sum(a == b for a, b in zip(r["probes"][name], r["middle"], strict=True))
                                                     for r in fp.values()),
                     answer_matched_both=sum(all(r["probes"][name][i] == r["middle"][i] for i in (0, 6))
                                             for r in fp.values()))
        rows[name] = dict(scores_by_precision, paired_eligible=len(shared), portable_both=portable, probe=probe)
    primary = json.loads((out / "frozen.json").read_text())["primary"]
    update_summary(out / "das_summary.json", dict(primary=primary, boundaries=rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("stage", choices=("plan", "screen", "fp32", "bf16"))
    cli.add_argument("--framing", choices=("zero_shot", "newline_2shot"), default="zero_shot")
    args = cli.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    groups = plan_groups()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = args.out / "plan.jsonl"
    identity = args.out / "model.json"
    if args.stage == "plan":
        tok = AutoTokenizer.from_pretrained(manifest["packed_snapshot"], local_files_only=True)
        for group in groups:
            encode(tok, group, framing=args.framing)
        with plan.open("x") as sink:
            for group in groups:
                sink.write(json.dumps(group) + "\n")
        save(identity, dict(commit=manifest["commit"], seed=SEED, groups=len(groups), framing=args.framing))
        print(f"Validated tokenizer alignment for {len(groups)} prompt groups ({args.framing})")
        return
    meta = json.loads(identity.read_text())
    if meta["commit"] != manifest["commit"]:
        raise RuntimeError("The model revision changed since the lookup plan was frozen")
    framing = meta.get("framing", args.framing)
    groups = line_records(plan)
    if not torch.cuda.is_available():
        cli.error("The pinned Inkling runner requires a visible CUDA device")
    if args.stage != "screen":
        selected_size = json.loads((args.out / "screen.json").read_text())["selected_size"]
        if selected_size is None:
            cli.error("No size passed the calibration competence and group-count gates")
        groups = [g for g in groups if g["size"] == selected_size]
    cpu_layers = tuple(range(6)) if args.stage in ("screen", "bf16") else None
    model, tok = load_runner() if cpu_layers is None else load_runner(cpu_expert_layers=cpu_layers)
    with budget(model, 3):
        if args.stage == "screen":
            screen(model, tok, groups, args.out, framing=framing)
        elif args.stage == "fp32":
            float32_arithmetic(model)
            fp32(model, tok, groups, args.out, framing=framing)
            report(args.out)
        else:
            bf16(model, tok, groups, args.out, framing=framing)
            report(args.out)


if __name__ == "__main__":
    main()
