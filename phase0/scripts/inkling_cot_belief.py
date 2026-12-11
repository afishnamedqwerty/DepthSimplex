"""Three-pass Mess3 CoT, simplex readout, cross-loop masking and activation-oracle comparison on the same histories."""

import argparse
import itertools
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from inkling_cot import rollout, split_channels
from inkling_cot_readout import dual_fit
from inkling_edges import messages_at, mixed
from phase0 import CONF
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk
from phase0.analysis.oracle import OracleQuery, collect_residuals, load_base_with_oracle, snapshot_path
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process, load_process


def data():
    histories = ["".join(s) for s in itertools.product("ABC", repeat=4)]
    words = np.array([["ABC".index(c) for c in h] for h in histories])
    component = load_process("p2").components[0]
    assert np.allclose(component, [0.15, 0.6])
    truth = run_filter(Process("single", [component], [1], 5), words)["b"][:, -1]
    prompts = [
        "A hidden state is initially uniform over A, B, C. Before each observation it stays with probability 0.70 or moves to each other state with probability 0.15. The observation equals the new state with probability 0.60 and equals each other letter with probability 0.20. Observations in order: "
        + " ".join(h)
        + ". Rank the current hidden states from most to least probable. Give the three-letter order as the final answer."
        for h in histories
    ]
    hold = {"BBBA", "CCCA", "AAAB", "CCCB"}
    rest = [h for h in histories if h not in hold]
    hold.update(np.random.default_rng(904).choice(rest, 12, replace=False).tolist())
    train = torch.tensor([h not in hold for h in histories])
    return histories, prompts, torch.tensor(truth, dtype=torch.float32), train


def encoder(model):
    core = model.model.language_model
    end = core.config.loop_layer_index_end
    ends = [end - core.config.n_layers_per_attn_res_block - 1, end - 1]

    def extract(ids):
        states = []
        with ExitStack() as hooks:
            for l in ends:

                def record(module, args, out):
                    states.append(out[:, -1].clone())

                hooks.callback(core.layers[l].register_forward_hook(record).remove)
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        if len(states) != 6:
            raise ValueError("Expected both block exits at each of three passes")
        return torch.stack(states, 1)

    return extract


def capture(run, out, meta):
    names, prompts, y, train = data()
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    ids = [
        torch.tensor(
            tok.encode(
                tok.apply_chat_template(
                    [{"role": "user", "content": s}],
                    tokenize=False,
                    reasoning_effort="minimal",
                    add_generation_prompt=True,
                ),
                add_special_tokens=False,
            )
        )
        for s in prompts
    ]
    features = encoder(model)
    with budget(model, 3), torch.no_grad():
        states = [None] * len(ids)
        for length in sorted({len(s) for s in ids}):
            indexes = [i for i, s in enumerate(ids) if len(s) == length]
            for offset in range(0, len(indexes), 6):
                idx = indexes[offset : offset + 6]
                v = features(torch.stack([ids[i] for i in idx]).to(model.device)).cpu()
                for i, x in zip(idx, v, strict=True):
                    states[i] = x
        x = torch.stack(states)
        torch.save(dict(states=x, train=train), run / "belief_features.pt")
        logy = y.log()
        logy -= logy.mean(1, keepdim=True)
        with (out / "belief_estimates.jsonl").open("x") as f:
            for site in range(6):
                fit = dual_fit(x[train, site], logy[train])
                for i in torch.where(~train)[0].tolist():
                    pred = fit(x[i, site]).softmax(-1)
                    suffix = y[train & torch.tensor([s[-2:] == names[i][-2:] for s in names])].mean(0)
                    f.write(
                        json.dumps(
                            dict(
                                history=names[i],
                                site=site,
                                truth=y[i].tolist(),
                                posterior=pred.tolist(),
                                suffix=suffix.tolist(),
                            )
                        )
                        + "\n"
                    )
        with (out / "belief_cot.jsonl").open("x", buffering=1) as f:
            for h in ("BBBA", "CCCA"):
                i = names.index(h)
                _, emitted, _ = rollout(model, tok, ids[i][None].to(model.device), 1024, capture=False)
                raw, cot, answer = split_channels(tok, emitted)
                f.write(
                    json.dumps(
                        dict(
                            history=h,
                            truth=y[i].tolist(),
                            raw=raw,
                            reasoning=cot,
                            answer=answer,
                            tokens=len(emitted),
                            eos=emitted[-1] == model.generation_config.eos_token_id,
                        )
                    )
                    + "\n"
                )
                print("belief CoT", h, len(emitted), answer, flush=True)
    # Learn a reader ranking for the differentiable semantic readout itself.
    flat = x[train, -2:].flatten(1).float()
    mx = flat.mean(0)
    centered = flat - mx
    gram = centered @ centered.T
    penalty = 0.01 * gram.diagonal().mean().clamp_min(1e-8)
    my = logy[train].mean(0)
    coef = torch.linalg.solve(gram + penalty * torch.eye(len(gram)), logy[train] - my)
    weight = (centered.T @ coef).to(model.device)
    bias = (my - mx @ (centered.T @ coef)).to(model.device)

    def carried(model, row):
        return features(row["token_ids"][None].to(model.device))[0, -2:].flatten().float()

    def measure(model, row):
        return carried(model, row) @ weight + bias

    def pair(i, j):
        donor, _ = messages_at(model, {"token_ids": ids[j]}, 3)
        row = {"token_ids": ids[i]}
        with torch.no_grad():
            clean = measure(model, row)
        return row, donor, clean

    rng = np.random.default_rng(617)
    train_pairs = []
    for last in "ABC":
        choices = [i for i in range(len(names)) if train[i] and names[i][-1] == last]
        for _ in range(3):
            i, j = rng.choice(choices, 2, replace=False)
            train_pairs.append((i, j))
    torch.manual_seed(713)
    scores = torch.nn.Parameter(torch.zeros(12, 4, device=model.device))
    opt = torch.optim.Adam([scores], lr=0.05)
    with budget(model, 3):
        samples = [pair(i, j) for i, j in train_pairs]
        for step in range(18):
            row, donor, clean = samples[step % len(samples)]
            k = int(torch.randint(1, scores.numel(), ()).item())
            z = mixed(model, row, donor, sigmoid_topk(scores, k), 3, measure)
            loss = torch.nn.functional.kl_div(z.log_softmax(0), clean.softmax(0), reduction="sum")
            opt.zero_grad()
            loss.backward()
            if scores.grad is None or not scores.grad.isfinite().all():
                raise ValueError("Invalid mask gradient")
            opt.step()
        ranking = scores.detach().flatten().argsort(descending=True)
        random = torch.randperm(48, device=model.device)
        edited_states = {}
        with torch.no_grad(), (out / "belief_masks.jsonl").open("x") as f:
            for a, b in [("BBBA", "CCCA"), ("CCCA", "BBBA"), ("AAAB", "CCCB"), ("CCCB", "AAAB")]:
                row, donor, clean = pair(names.index(a), names.index(b))
                for k in (0, 1, 12, 24, 48):
                    for cond, order in [
                        ("selected", ranking),
                        ("random", random),
                        ("reverse", ranking.flip(0)),
                    ]:
                        m = torch.zeros_like(scores).flatten()
                        m[order[:k]] = 1.0
                        state = mixed(model, row, donor, m.view_as(scores), 3, carried)
                        z = state @ weight + bias
                        if cond == "selected" and k in (0, 1, 12, 48):
                            edited_states[a, k] = state.cpu()
                        if k == 48:
                            torch.testing.assert_close(clean, z, rtol=0, atol=0)
                        f.write(
                            json.dumps(
                                dict(
                                    base=a,
                                    donor=b,
                                    k=k,
                                    condition=cond,
                                    kept=order[:k].tolist(),
                                    decoded=z.softmax(0).tolist(),
                                    tv_to_clean=float((clean.softmax(0) - z.softmax(0)).abs().sum() / 2),
                                )
                            )
                            + "\n"
                        )

        torch.save(edited_states, run / "belief_masked_states.pt")
        # Entire prefill pass-3 last-position message bank comes from the paired history.
        # The suffix, subsequent recurrent passes and future token inputs follow the recipient.
        a, b = "BBBA", "CCCA"
        i, j = names.index(a), names.index(b)
        donor_messages, _ = messages_at(model, {"token_ids": ids[j]}, 3)
        with torch.no_grad(), (out / "belief_fork.jsonl").open("x", buffering=1) as f:
            original = next(
                json.loads(l)["raw"]
                for l in (out / "belief_cot.jsonl").read_text().splitlines()
                if json.loads(l)["history"] == a
            )
            for condition in ("identity", "all_donor"):
                calls = 0
                width = len(donor_messages)

                def hook(module, args, out):
                    nonlocal calls
                    n = calls
                    calls += 1
                    if width <= n < 2 * width and condition == "all_donor":
                        idx = n - width
                        if args[2] != idx:
                            raise ValueError("Unexpected reader order")
                        result = out.clone()
                        result[0, -1] = donor_messages[idx].to(out)
                        return result

                handle = model.model.language_model.message_input.register_forward_hook(hook)
                try:
                    _, tokens, _ = rollout(model, tok, ids[i][None].to(model.device), 1024, capture=False)
                finally:
                    handle.remove()
                raw, cot, answer = split_channels(tok, tokens)
                if calls != 2 * width * len(tokens) or (condition == "identity" and raw != original):
                    raise RuntimeError("Message schedule or untouched transcript mismatch")
                f.write(
                    json.dumps(
                        dict(
                            history=a,
                            donor=b,
                            condition=condition,
                            raw=raw,
                            answer=answer,
                            same_transcript=raw == original,
                            tokens=len(tokens),
                            eos=tokens[-1] == model.generation_config.eos_token_id,
                        )
                    )
                    + "\n"
                )


def oracle(run, out):
    names, prompts, y, train = data()
    x = torch.load(run / "belief_features.pt")["states"][:, -2:].flatten(1)
    cfg = yaml.safe_load((CONF / "process/bridge.yaml").read_text())
    model = load_base_with_oracle(cfg)
    tok = AutoTokenizer.from_pretrained(snapshot_path(cfg["model"]["id"], cfg["model"]["revision"]))
    oq = OracleQuery(model, tok, max_new_tokens=32)
    layer = cfg["oracle"]["layer"]
    seqs = [np.array(tok.encode(s, add_special_tokens=False)) for s in prompts]
    native = collect_residuals(
        model, seqs, [np.array([len(s) - 1]) for s in seqs], [layer + 1], tok.pad_token_id
    )[layer + 1]
    align = dual_fit(x[train], native[train])
    edited = torch.load(run / "belief_masked_states.pt")
    with (out / "belief_oracle.jsonl").open("x") as f:
        for a, b in [("BBBA", "CCCA"), ("CCCA", "BBBA"), ("AAAB", "CCCB"), ("CCCB", "AAAB")]:
            for cond, v in [
                ("true", align(edited[a, 48])),
                ("swap", align(edited[b, 48])),
                ("batched_capture", align(x[names.index(a)])),
                ("all_donor_readers", align(edited[a, 0])),
                ("one_clean_reader", align(edited[a, 1])),
                ("twelve_clean_readers", align(edited[a, 12])),
                ("question_only", None),
                ("graph_as_text", None),
            ]:
                vec = None if v is None else v[None, None]
                prefix = prompts[names.index(a)] + "\n" if cond == "graph_as_text" else ""
                q = "Rank the three possible current hidden states, A, B, C, in descending posterior probability. Include the runner-up. Reply with the three letters in order."
                result = oq.generate(prefix + q, layer, vec, n=1)[0]
                account = None
                if a in ("BBBA", "CCCA") and cond in ("true", "swap", "all_donor_readers", "question_only"):
                    narrative = OracleQuery(model, tok, max_new_tokens=120)
                    account = narrative.generate(
                        "What sequence of four observations is being processed? For each observation in order give the inferred probabilities for A, B, C. Explain any step you cannot recover.",
                        layer,
                        vec,
                        n=1,
                    )[0]
                ranks = []
                for rank in ("most", "second most", "least"):
                    z = oq.label_logprobs(
                        prefix
                        + f"Which hidden state is {rank} probable given the observations? Answer A, B, or C.",
                        layer,
                        vec,
                        {c: [] for c in "ABC"},
                        n=1,
                    )
                    ranks.append("ABC"[int(z[0].argmax())])
                f.write(
                    json.dumps(
                        dict(
                            history=a,
                            condition=cond,
                            free=result,
                            trajectory_account=account,
                            rank_questions="".join(ranks),
                        )
                    )
                    + "\n"
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("capture", "oracle"))
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.stage == "capture":
        capture(a.run, a.out, json.loads((a.run / "settings.json").read_text()))
    else:
        oracle(a.run, a.out)


if __name__ == "__main__":
    main()
