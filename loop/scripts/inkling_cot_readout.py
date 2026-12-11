"""Decode a fixed four-hop route without exposing the evaluated graph or future CoT to the decoder."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from phase0 import CONF
from phase0.analysis.inkling import budget, cases, load_checkpoint
from phase0.analysis.oracle import OracleQuery, collect_residuals, load_base_with_oracle, snapshot_path

LETTERS = "ABCDEFGHIJKLMNOP"


@torch.no_grad()
def train_features(meta, out, groups=96, seed=18713, batch_size=8):
    tokenizer = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    examples = [c for c in cases(groups, seed) if c["variant"] in ("base", "same")]
    by_length = defaultdict(list)
    for i, c in enumerate(examples):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": c["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=meta["effort"],
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        by_length[len(tokens)].append((i, tokens))
    states = [None] * len(examples)
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    core = model.model.language_model
    layers = []
    with budget(model, 3), ExitStack() as hooks:
        for layer in core.layers:

            def capture(module, args, output):
                layers.append(output[:, -1].detach().clone())

            hooks.callback(layer.register_forward_hook(capture).remove)
        for rows in by_length.values():
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset : offset + batch_size]
                layers.clear()
                ids = torch.tensor([tokens for _, tokens in chunk], device=model.device)
                model(input_ids=ids, use_cache=False, logits_to_keep=1)
                values = torch.stack(layers, 1).cpu()
                for (i, _), xs in zip(chunk, values, strict=True):
                    states[i] = xs
    torch.save(dict(cases=examples, states=torch.stack(states), seed=seed), out)


def dual_fit(x, y):
    x = x.float()
    mx = x.mean(0)
    x = x - mx
    my = y.mean(0)
    gram = x @ x.T
    penalty = 0.01 * gram.diagonal().mean().clamp_min(1e-8)
    coeff = torch.linalg.solve(gram + penalty * torch.eye(len(x)), y - my)
    return lambda values: (values.float() - mx) @ x.T @ coeff + my


def heldout(run):
    return sorted(run.glob("*_rollout.pt"))


def prefix_decoders(train, run, out):
    # One independently fitted head for each layer invocation. Targets are route labels from training graphs.
    targets = torch.tensor([[LETTERS.index(x) for x in c["route"][1:]] for c in train["cases"]])
    y = torch.nn.functional.one_hot(targets, len(LETTERS)).flatten(1).float()
    files = heldout(run)
    for file in files:
        key = file.name.removesuffix("_rollout.pt")
        record = torch.load(file)
        xs = record["states"]
        # Also retain pre-emission readouts at every generated step. The later input distribution changes.
        per_site = []
        for site in range(xs.shape[1]):
            fit = dual_fit(train["states"][:, site], y)
            per_site.append(fit(xs[:, site]).reshape(-1, 4, 16))
        torch.save(torch.stack(per_site, 1), out / f"{key}_probe.pt")


def oracle_predictions(train, run, out, meta):
    cfg = yaml.safe_load((CONF / "process/bridge.yaml").read_text())
    model = load_base_with_oracle(cfg)
    tok = AutoTokenizer.from_pretrained(snapshot_path(cfg["model"]["id"], cfg["model"]["revision"]))
    oracle = OracleQuery(model, tok, max_new_tokens=64)
    layer = cfg["oracle"]["layer"]
    seqs = [np.array(tok.encode(c["prompt"], add_special_tokens=False)) for c in train["cases"]]
    native = collect_residuals(
        model, seqs, [np.array([len(s) - 1]) for s in seqs], [layer + 1], tok.pad_token_id
    )[layer + 1]
    files = heldout(run)
    first = torch.load(files[0])
    last_exits = first["core_exit_offsets"][-2:]
    fit = dual_fit(train["states"][:, last_exits].flatten(1), native)
    labels = {k: [] for k in LETTERS}
    query = "What computation is being performed? Report the starting letter, every intermediate letter in order, the final letter, and any uncertainty or correction you can identify."
    tk = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    for file in files:
        key = file.name.removesuffix("_rollout.pt")
        partner = key.split("_")[0] + ("_same" if key.endswith("base") else "_base")
        record, other = torch.load(file), torch.load(run / f"{partner}_rollout.pt")
        # Evaluate all letter emissions as an audit slice, selected without correctness labels.
        times = [0] + [
            i for i, token in enumerate(record["emitted"]) if i and tk.decode([token]).strip() in set(LETTERS)
        ]

        def states(r, ts):
            return fit(r["states"][ts][:, last_exits].flatten(1))[:, None, :]

        at = states(record, times)
        case = torch.load(run / f"{key}_prefix.pt")["case"]
        # Same-time tokens across different rollouts can refer to different amounts of public text.
        # Restrict paired swaps to the initial, fully history-matched generation boundary.
        native_ids = np.array(tok.encode(case["prompt"], add_special_tokens=False))
        native_held = collect_residuals(
            model, [native_ids], [np.array([len(native_ids) - 1])], [layer + 1], tok.pad_token_id
        )[layer + 1][:, None, :]
        with (out / f"{key}_oracle.jsonl").open("x") as f:
            for cond, vectors in [
                ("true", at),
                ("paired_swap", states(other, [0])),
                ("question_only", None),
                ("graph_as_text", None),
                ("native_qwen", native_held),
            ]:
                ts = times if cond == "true" else [0]
                scores = []
                for hop in range(1, 5):
                    question = f"Which letter is reached after exactly {hop} link{'s' if hop > 1 else ''} from the starting letter? Answer with one letter."
                    if cond == "graph_as_text":
                        question = case["prompt"] + "\n" + question
                    chunks = vectors.split(4) if vectors is not None else [None]
                    lp = np.concatenate(
                        [oracle.label_logprobs(question, layer, v, labels, n=1) for v in chunks]
                    )
                    scores.append(lp)
                scored = np.stack(scores, axis=1)
                instruction = case["prompt"] + "\n" + query if cond == "graph_as_text" else query
                account = oracle.generate(
                    instruction, layer, vectors[:1] if vectors is not None else None, n=1
                )[0]
                for j, t in enumerate(ts):
                    f.write(
                        json.dumps(
                            dict(
                                key=key,
                                t=t,
                                condition=cond,
                                predictions="".join(LETTERS[i] for i in scored[j].argmax(-1)),
                                label_logmass=scored[j].tolist(),
                                narrative=account if t == 0 else None,
                            )
                        )
                        + "\n"
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train_features", "probe", "oracle"))
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.run / "settings.json").read_text())
    path = args.run / "independent_training.pt"
    if args.stage == "train_features":
        if path.exists():
            p.error("Independent features already exist")
        train_features(meta, path)
    else:
        if len(heldout(args.run)) != 2 * len(range(0, meta["groups"], 4)):
            p.error("Incomplete held-out capture")
        train = torch.load(path)
        if args.stage == "probe":
            prefix_decoders(train, args.run, args.out)
        else:
            oracle_predictions(train, args.run, args.out, meta)


if __name__ == "__main__":
    main()
