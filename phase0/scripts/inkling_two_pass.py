"""Train native Inkling readouts and test cross-pass counterfactuals on Mess3 and Random–Random–XOR."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from inkling_cot_belief import data
from inkling_edges import message_hook
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process, load_process


def mess3():
    names, prompts, _, train = data()
    raw = np.array([[ord(symbol) - 65 for symbol in history] for history in names])
    proc = Process("mess3", [load_process("p2").components[0]], [1], 5)
    truth = run_filter(proc, raw)["b"][:, 1:]
    rows = []
    for i, history in enumerate(names):
        question = prompts[i].split(". Rank the current hidden states")[0]
        prompt = (
            question + ". Which state has the second-highest probability?\nThe second-most likely state is"
        )
        winner = int(truth[i, -1].argmax())
        axes = [j for j in range(3) if j != winner]
        contrast = truth[i, -1, axes[0]] - truth[i, -1, axes[1]]
        rows.append(
            dict(
                history=history,
                train=bool(train[i]),
                prompt=prompt,
                truth=truth[i].tolist(),
                contrast=float(contrast),
                group=[history[-1], winner],
                axes=axes,
            )
        )
    pairs = [("BBBA", "CCCA"), ("CCCA", "BBBA"), ("AAAB", "CCCB"), ("CCCB", "AAAB")]
    return rows, pairs


def rrxor():
    # Hidden states before emission: phase 0, phase 1 with u=0/1, phase 2 with parity=0/1.
    op = np.zeros((2, 5, 5))
    for bit in range(2):
        op[bit, 0, 1 + bit] = 0.5
        for first in range(2):
            op[bit, 1 + first, 3 + (first ^ bit)] = 0.5
        op[bit, 3 + bit, 0] = 1
    prior = np.array([2, 1, 1, 1, 1]) / 6
    assert np.allclose(prior @ op.sum(0), prior)
    future = np.stack([op[a] @ op[b] @ np.ones(5) for a, b in product(range(2), repeat=2)], axis=1)
    groups = defaultdict(lambda: defaultdict(list))
    for bits in product(range(2), repeat=8):
        belief = prior
        for bit in bits:
            belief = belief @ op[bit]
        if not belief.sum():
            continue
        belief = belief / belief.sum()
        joint = belief @ future
        if not np.allclose(joint[2:].sum(), 0.5):
            continue
        eq = float(joint[0] + joint[3])
        if eq not in (0.0, 0.5, 1.0):
            continue
        history = "".join(map(str, bits))
        question = (
            "A source emits repeated triples: two independent fair bits u,v followed by u XOR v. "
            "You start observing at a uniformly random phase of a triple. "
            "Observed bits in order: "
            + " ".join(history)
            + ". Continue the source with two bits. Write A for 0 and B for 1, as two space-separated letters.\nNext two bits:"
        )
        groups[history[-2:]][eq].append(
            dict(
                history=history,
                prompt=question,
                truth=[joint.tolist()],
                contrast=eq,
                group=history[-2:],
                belief=belief.tolist(),
            )
        )
    rng = np.random.default_rng(9424)
    rows, pairs = [], []
    pair_groups = []
    for classes in groups.values():
        low, high = [list(rng.permutation(classes[eq])) for eq in sorted(classes)]
        # Keep both classes balanced with the same last two bits.
        for label in (low, high):
            for i, row in enumerate(label):
                row["train"] = i >= 3
                rows.append(row)
        matched = []
        for a, b in zip(low[:3], high[:3], strict=True):
            assert abs(a["contrast"] - b["contrast"]) == 0.5
            matched.append([(a["history"], b["history"]), (b["history"], a["history"])])
        pair_groups.append(matched)
    pairs = [pair for step in zip(*pair_groups, strict=True) for direction in step for pair in direction]
    return rows, pairs


def read_forward(model, tokens, *, cache=None, use_cache=False, **forward_kwargs):
    core = model.model.language_model
    end = core.config.loop_layer_index_end
    ends = (end - core.config.n_layers_per_attn_res_block - 1, end - 1)
    states = []

    def record(module, args, output):
        states.append(output[:, -1].clone())

    with ExitStack() as hooks:
        for layer in ends:
            hooks.callback(core.layers[layer].register_forward_hook(record).remove)
        result = model(input_ids=tokens, cache=cache, use_cache=use_cache, logits_to_keep=1, **forward_kwargs)
    if len(states) != 2 * core.config.loop_num_passes:
        raise RuntimeError("Missing a block exit")
    return torch.stack(states, 1), result.logits[:, -1].float(), result.cache


def candidate_ids(tok, prompt, symbols):
    base = tok.encode(prompt, add_special_tokens=False)
    ids = []
    for symbol in symbols:
        extra = tok.encode(prompt + " " + symbol, add_special_tokens=False)
        if extra[:-1] != base:
            raise ValueError("An answer symbol must add exactly one token")
        ids.append(extra[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Answer symbols share token IDs")
    return torch.tensor(base), ids


def fit_oracle(x, y, device):
    """One categorical head per reported distribution, fit on native block writes."""
    x = x.float()
    center = x.mean(0)
    x = x - center
    target = y.clamp_min(0.005).log()
    target -= target.mean(-1, keepdim=True)
    target = target.flatten(1)
    intercept = target.mean(0)
    gram = x @ x.T
    gram.diagonal().add_(0.01 * gram.diagonal().mean().clamp_min(1e-8))
    weight = x.T @ torch.linalg.solve(gram, target - intercept)
    bias = intercept - center @ weight
    layer = torch.nn.Linear(weight.shape[0], weight.shape[1], device=device)
    with torch.no_grad():
        layer.weight.copy_(weight.T)
        layer.bias.copy_(bias)
    return torch.nn.Sequential(
        torch.nn.Flatten(start_dim=0), layer, torch.nn.Unflatten(0, tuple(y.shape[1:]))
    ).requires_grad_(False)


def capture(model, tok, rows, task, out):
    symbols = "ABC" if task == "mess3" else "AB"
    records = {}
    with torch.no_grad(), (out / f"{task}_capture.jsonl").open("x", buffering=1) as file:
        for index, row in enumerate(rows):
            tokens, choices = candidate_ids(tok, row["prompt"], symbols)
            tokens = tokens[None].to(model.device)
            if task == "rrxor":
                for symbol in symbols:
                    _, branch_choices = candidate_ids(tok, row["prompt"] + " " + symbol, symbols)
                    if branch_choices != choices:
                        raise ValueError("Bit token IDs differ after a continuation")
            by_depth, behavior = {}, {}
            for depth in (2, 3) if not row["train"] else (2,):
                with budget(model, depth):
                    states, logits, _ = read_forward(model, tokens)
                by_depth[depth] = states[0].cpu()
                behavior[depth] = dict(
                    p=logits[0, choices].softmax(0).cpu().tolist(),
                    mass=float(logits[0].softmax(0)[choices].sum()),
                    exact_token=tok.decode([int(logits.argmax())]),
                )
            if 3 in by_depth:
                row["state_match_2_vs_3"] = bool(torch.equal(by_depth[2], by_depth[3][:4]))
            records[row["history"]] = dict(
                row,
                tokens=tokens,
                choices=choices,
                states=by_depth,
                candidate_p=behavior[2]["p"],
                next_id=tok.encode(".", add_special_tokens=False)[0],
            )
            file.write(json.dumps(dict(row, behavior=behavior)) + "\n")
            if (index + 1) % 16 == 0:
                print(task, "captured", index + 1, "/", len(rows), flush=True)
    return records


def fit_and_evaluate(records, task, out, device):
    train = [r for r in records.values() if r["train"]]
    test = [r for r in records.values() if not r["train"]]
    y = torch.tensor([r["truth"] for r in train])

    def collect(site, depth=2):
        return torch.stack([r["states"][depth][site].flatten() for r in train])

    sites = {
        "writer_b2": 0,
        "writer_b3": 1,
        "reader_b2": 2,
        "reader_b3": 3,
        "writer": slice(0, 2),
        "reader": slice(2, 4),
        "all": slice(0, 4),
    }
    oracle = {name: fit_oracle(collect(site), y, device) for name, site in sites.items()}
    # A control with a broken correspondence between activation and label.
    rng = torch.Generator().manual_seed(427)
    oracle["shuffled"] = fit_oracle(
        collect(sites["reader"]), y[torch.randperm(len(y), generator=rng)], device
    )
    if task == "rrxor":
        direct = torch.tensor([r["candidate_p"] for r in train])
        output_oracle = fit_oracle(direct, y, device)
        belief_target = torch.tensor([[r["belief"]] for r in train])
        belief_oracle = fit_oracle(collect(sites["all"]), belief_target, device)
    torch.save(
        dict(
            sites={name: fit.state_dict() for name, fit in oracle.items()},
            output_shape=tuple(y.shape[1:]),
            depth=2,
            train_histories=[r["history"] for r in train],
        ),
        out / f"{task}_oracle_weights.pt",
    )

    with (out / f"{task}_oracles.jsonl").open("x") as f:
        for r in test:
            truth = torch.tensor(r["truth"])
            suffix = [i for i, s in enumerate(train) if s["history"][-2:] == r["history"][-2:]]
            measurements = {"last_two_symbols": y[suffix].mean(0), "train_mean": y.mean(0)}
            for name, fit in oracle.items():
                state = r["states"][2][sites.get(name, sites["reader"])]
                measurements[name] = fit(state.to(device).float()).softmax(-1).cpu()
            measurements["reader_2_to_3"] = (
                oracle["reader"](r["states"][3][-2:].to(device).float()).softmax(-1).cpu()
            )
            if task == "rrxor":
                measurements["native_next_symbol_only"] = (
                    output_oracle(torch.tensor(r["candidate_p"], device=device)).softmax(-1).cpu()
                )
                measurements["exact_next_symbol_only"] = y.mean(0)
                belief = belief_oracle(r["states"][2].to(device).float()).softmax(-1).cpu()[0]
                exact = torch.tensor(r["belief"])
                f.write(
                    json.dumps(
                        dict(
                            history=r["history"],
                            site="belief_all",
                            p=[belief.tolist()],
                            truth=[exact.tolist()],
                            tv=[float((belief - exact).abs().sum() / 2)],
                        )
                    )
                    + "\n"
                )
            for name, p in measurements.items():
                f.write(
                    json.dumps(
                        dict(
                            history=r["history"],
                            site=name,
                            p=p.tolist(),
                            truth=truth.tolist(),
                            tv=(p - truth).abs().sum(-1).div(2).tolist(),
                        )
                    )
                    + "\n"
                )
    return oracle["reader"]


def training_pairs(records, task):
    groups = defaultdict(list)
    for r in records.values():
        if r["train"]:
            groups[tuple(r["group"]) if task == "mess3" else r["group"]].append(r)
    selected = []
    rng = np.random.default_rng(277)
    for rows in groups.values():
        # Prefer a genuine change in the second-leading state or two-bit predictive statistic.
        candidates = [
            (a, b)
            for a in rows
            for b in rows
            if a["contrast"] < b["contrast"] and (task == "rrxor" or a["contrast"] < 0 < b["contrast"])
        ]
        chosen = rng.choice(len(candidates), min(3, len(candidates)), replace=False)
        for i in chosen:
            a, b = candidates[i]
            selected.extend([(a, b), (b, a)])
    return selected


def donor_messages(model, row):
    bank = []
    with torch.no_grad(), message_hook(model, 2, lambda i, out: bank.append(out[0, -1].detach().clone())):
        read_forward(model, row["tokens"])
    return bank


def prefill(model, row, donor=None, mask=None, cache=False):
    if donor is None:
        return read_forward(model, row["tokens"], use_cache=cache)

    def mix(i, out):
        edited = out.clone()
        edited[0, -1] = torch.lerp(donor[i].to(out), out[0, -1], mask[i, :, None].to(out))
        return edited

    with message_hook(model, 2, mix):
        return read_forward(model, row["tokens"], use_cache=cache)


def statistic(p, row, task):
    if task == "mess3":
        first, second = row["axes"]
        return p[-1, first] - p[-1, second]
    return p[-1, 0] + p[-1, 3]


def objective(row, logits, state, oracle, task):
    if task == "mess3":
        # The mask has no oracle term. It preserves the model's own three-way ranking response.
        return logits[0, row["choices"]]
    # RRXOR loss preserves the fitted four-way future distributions. Native continuation is independent.
    return oracle(state[0, 2:4].float())[-1]


def fit_mask(model, records, oracle, task, steps):
    pairs = training_pairs(records, task)
    cache = {}
    for _, row in pairs:
        key = row["history"]
        if key not in cache:
            cache[key] = donor_messages(model, row)
    shape = (len(next(iter(cache.values()))), 4)
    scores = torch.nn.Parameter(torch.zeros(shape, device=model.device))
    optimizer = torch.optim.Adam([scores], lr=0.05)
    targets = {}
    rng = torch.Generator().manual_seed(1774)
    norms = []
    for i in range(steps):
        row, donor = pairs[i % len(pairs)]
        key = row["history"]
        if key not in targets:
            with torch.no_grad():
                state, logits, _ = prefill(model, row)
                targets[key] = objective(row, logits, state, oracle, task).softmax(0)
        k = int(torch.randint(1, scores.numel(), (), generator=rng))
        state, logits, _ = prefill(model, row, cache[donor["history"]], sigmoid_topk(scores, k))
        pred = objective(row, logits, state, oracle, task)
        loss = F.kl_div(pred.log_softmax(0), targets[key], reduction="sum")
        optimizer.zero_grad()
        loss.backward()
        norms.append(float(scores.grad.norm()))
        if not np.isfinite(norms[-1]):
            raise ValueError("Non-finite mask gradient")
        optimizer.step()
        if (i + 1) % 6 == 0:
            print(task, "mask step", i + 1, "/", steps, flush=True)
    return scores.detach(), len(pairs), norms


@torch.no_grad()
def continuation(model, row, task, oracle, donor=None, mask=None):
    xs, logits, cache = prefill(model, row, donor, mask, cache=True)
    candidates = row["choices"]
    first = logits[0, candidates].softmax(0)
    if task == "rrxor":
        probabilities, masses = [], []
        for i, choice in enumerate(candidates):
            branch_cache = deepcopy(cache) if i == 0 else cache
            _, next_logits, _ = read_forward(
                model, torch.tensor([[choice]], device=model.device), cache=branch_cache, use_cache=True
            )
            probabilities.append(next_logits[0, candidates].softmax(0))
            masses.append(float(next_logits[0].softmax(0)[candidates].sum()))
        conditionals = torch.stack(probabilities)
        native = (first[:, None] * conditionals).flatten().tolist()
        secondary = dict(
            conditional=conditionals.tolist(),
            second_candidate_mass=masses,
            equal_if_first_fair=float(conditionals.diag().mean()),
        )
    else:
        native = first.tolist()
        # Append the same neutral punctuation across recipients and their edited replays.
        next_state, _, _ = read_forward(
            model, torch.tensor([[row["next_id"]]], device=model.device), cache=cache, use_cache=True
        )
        p_next = oracle(next_state[0, 2:4].float()).softmax(-1)
        secondary = dict(oracle_next=p_next.tolist(), contrast_next=float(statistic(p_next, row, task)))
    p = oracle(xs[0, 2:4].float()).softmax(-1)
    return dict(
        oracle=p.tolist(),
        contrast=float(statistic(p, row, task)),
        native=native,
        **secondary,
        candidate_mass=float(logits[0].softmax(0)[candidates].sum()),
        emitted_id=int(logits.argmax()),
    )


@torch.no_grad()
def evaluate(model, records, pairs, oracle, task, out, scores, train_count, gradients, depth=2):
    ranking = scores.flatten().argsort(descending=True)
    rng = torch.Generator().manual_seed(606)
    name = f"{task}_edits.jsonl" if depth == 2 else f"{task}_transfer.jsonl"
    with (out / name).open("x", buffering=1) as f:
        f.write(
            json.dumps(
                dict(
                    condition="fit",
                    edges=ranking.tolist(),
                    training_pairs=train_count,
                    gradient_norms=gradients,
                    depth=depth,
                )
            )
            + "\n"
        )
        for index, (recipient, source) in enumerate(pairs):
            row, donor = records[recipient], records[source]
            bank = donor_messages(model, donor)
            clean = continuation(model, row, task, oracle)
            d = donor["contrast"] - row["contrast"]
            if task == "mess3":
                winner = row["group"][1]
                alternative = donor["group"][1]
                assert winner == alternative
            f.write(
                json.dumps(dict(base=recipient, donor=source, condition="clean", k=48, direction=d, **clean))
                + "\n"
            )
            random = torch.randperm(scores.numel(), generator=rng).to(model.device)
            controls = [
                ("identity", 48, ranking),
                ("all_donor", 0, ranking),
                ("selected", 12, ranking),
                ("random", 12, random),
                ("reverse", 12, ranking.flip(0)),
                ("selected", 1, ranking),
            ]
            if depth == 3:
                controls = controls[:4]
            else:
                controls.extend(
                    [
                        ("only_selected_donor", 36, ranking.flip(0)),
                        ("only_random_donor", 36, random.flip(0)),
                    ]
                )
            for condition, k, order in controls:
                m = torch.zeros_like(scores).flatten()
                m[order[:k]] = 1
                edited = continuation(model, row, task, oracle, bank, m.view_as(scores))
                if condition == "identity" and edited != clean:
                    raise RuntimeError("Untouched replay mismatch")
                f.write(
                    json.dumps(
                        dict(
                            base=recipient,
                            donor=source,
                            condition=condition,
                            k=k,
                            kept=order[:k].tolist(),
                            direction=d,
                            **edited,
                        )
                    )
                    + "\n"
                )
            print(task, "evaluated pair", index + 1, "/", len(pairs), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("mess3", "rrxor"))
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--pair-limit", type=int, help="Limit intervention pairs during a hardware pilot")
    p.add_argument(
        "--transfer-pairs",
        type=int,
        default=0,
        help="Replay the learned pass-2 mask in three-pass generation",
    )
    p.add_argument("--replay-fit", type=Path, help="Use the reader order from an earlier matching run")
    a = p.parse_args()
    if a.steps < 1 or a.transfer_pairs < 0 or (a.pair_limit is not None and a.pair_limit < 1):
        p.error("Steps and pair limit must be positive")
    meta = json.loads(a.manifest.read_text())
    prefixes = (a.out / f"{a.task}_{kind}.jsonl" for kind in ("capture", "oracles", "edits"))
    if any(path.exists() for path in prefixes):
        p.error("Use a new results directory for each task run")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.task}_settings.json").write_text(
        json.dumps(
            dict(
                checkpoint=meta["model"],
                commit=meta["commit"],
                torch=torch.__version__,
                task=a.task,
                mask_steps=a.steps,
                test_pair_limit=a.pair_limit,
                transfer_pairs=a.transfer_pairs,
                replay_fit=str(a.replay_fit) if a.replay_fit else None,
            ),
            indent=2,
        )
        + "\n"
    )
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    rows, pairs = (mess3 if a.task == "mess3" else rrxor)()
    records = capture(model, tok, rows, a.task, a.out)
    oracle = fit_and_evaluate(records, a.task, a.out, model.device)
    with budget(model, 2):
        if a.replay_fit is None:
            scores, count, gradients = fit_mask(model, records, oracle, a.task, a.steps)
        else:
            with a.replay_fit.open() as f:
                fit = json.loads(f.readline())
            if fit["condition"] != "fit" or fit["depth"] != 2 or sorted(fit["edges"]) != list(range(48)):
                p.error("Invalid two-pass fit")
            scores = torch.empty(48, device=model.device)
            scores[fit["edges"]] = torch.arange(48, 0, -1, device=model.device, dtype=scores.dtype)
            scores = scores.view(12, 4)
            count, gradients = fit["training_pairs"], fit["gradient_norms"]
        evaluate(model, records, pairs[: a.pair_limit], oracle, a.task, a.out, scores, count, gradients)
    if a.transfer_pairs:
        with budget(model, 3):
            evaluate(
                model,
                records,
                pairs[: a.transfer_pairs],
                oracle,
                a.task,
                a.out,
                scores,
                count,
                gradients,
                depth=3,
            )


if __name__ == "__main__":
    main()
