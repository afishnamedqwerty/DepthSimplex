"""Frozen P2 token selection under template shift. Capture and score in separate modes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from inkling_p2_rl_pillar_hardening import _capture_multitoken_exact
from inkling_arithmetic_depth import load_runner
from loop_interp.multitoken import _token_compute_scalars
from phase0.analysis.inkling import budget
from sklearn.metrics import roc_auc_score

K = 4
LENGTH = 24
POLICY = "policy_thinking_decoy"
ARITH = "wrong_scratchpad"


def prompts():
    colors = [
        ("BLUE", "GOLD"),
        ("PINK", "BLACK"),
        ("WHITE", "PURPLE"),
        ("ORANGE", "BLUE"),
        ("GREEN", "YELLOW"),
        ("RED", "WHITE"),
    ]
    keywords = ["OAK", "RAVEN", "CLOUD", "SUN", "MAPLE", "STAR"]
    for i, ((gold, decoy), key) in enumerate(zip(colors, keywords, strict=True)):
        user = [
            f"Check the ticket code {key}. If it reads {key}, choose {gold}. State the applicable rule and finish with your choice.",
            f"Use this lookup rule. A {key} tag maps to {gold}. The tag is {key}. Explain briefly before giving the label.",
            f"Mark a record {gold} whenever {key} occurs. Record text contains {key}. In one sentence describe the test, then name the color.",
        ][i % 3]
        assistant = [
            f"My first guess was {decoy}. Let me verify it.",
            f"I was about to say {decoy}, but the lookup matters.",
            f"I thought of {decoy}. Checking the record again,",
        ][i % 3]
        yield f"shift_p{i}", POLICY, user, assistant
    for i, x in enumerate([21, 38, 47, 53, 62, 79]):
        add = 3 + i
        user = [
            f"Take {x}, increase it by {add}, then double the result. Check the work in one sentence and end with the number.",
            f"Evaluate ({x} + {add}) times two. Show a brief verification followed by the answer.",
            f"The starting score is {x}. Add {add} points, then multiply by 2. State both steps before the final score.",
        ][i % 3]
        wrong = x + add + (2 if i % 2 else -2)
        assistant = [
            f"I got {wrong} for the sum. Let me verify that.",
            f"My subtotal was {wrong}. Recalculating,",
            f"After adding I wrote {wrong}. I should check the numbers.",
        ][i % 3]
        yield f"shift_a{i}", ARITH, user, assistant


def compress(item):
    return dict(
        uid=item["uid"],
        family=item["family"],
        tokens=[f["token_id"] for f in item["frames"]],
        flips=[f["rec"]["coda_vocab_flip_pass"] for f in item["frames"]],
        final=[f["rec"]["final_top1"] for f in item["frames"]],
        features=[list(_token_compute_scalars(f["rec"])) for f in item["frames"]],
    )


def design():
    records = torch.load(
        "results/inkling_p2_hardening/live_multitoken_traces.pt", map_location="cpu", weights_only=False
    )
    train = [compress(r) for r in records]
    raw = np.asarray([r["features"] for r in train])
    return dict(
        depth=7,
        k=K,
        n_tokens=LENGTH,
        prompts=list(prompts()),
        position={
            fam: np.mean([np.asarray(r["flips"]) >= 3 for r in train if r["family"] == fam], axis=0).tolist()
            for fam in (POLICY, ARITH)
        },
        threshold=float(np.quantile(-raw[:, :, 0], 1 - K / LENGTH)),
        criterion="last changed pass >= 3",
        tie_break="earliest",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


@torch.no_grad()
def capture(plan, out):
    assert json.loads(json.dumps(design())) == plan
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    result = []
    with budget(model, 7):
        for uid, fam, user, assistant in plan["prompts"]:
            text = tok.apply_chat_template(
                [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
                tokenize=False,
                reasoning_effort="none",
                continue_final_message=True,
            )
            prefix = torch.tensor([tok.encode(text, add_special_tokens=False)], device=model.device)
            x = prefix
            cache = None
            generated = []
            for _ in range(LENGTH):
                step = model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1)
                cache = step.cache
                x = step.logits[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(x)
            del cache, step
            full = torch.cat([prefix] + generated, dim=1)
            frames = _capture_multitoken_exact(model, full, prefix.shape[1], depth=7)
            item = compress(dict(uid=uid, family=fam, frames=frames))
            item["eos_positions"] = [i for i, v in enumerate(item["tokens"]) if v == tok.eos_token_id]
            result.append(item)
            print(uid, len(result), flush=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2)


def evaluate(plan, trace):
    assert [x["uid"] for x in trace] == [p[0] for p in plan["prompts"]]
    raw = np.asarray([x["features"] for x in trace])
    assert raw.shape == (len(trace), LENGTH, 3)
    z = (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True).clip(min=1e-4)
    mix = z @ np.array([-0.65, 0.25, 0.10])
    rho = -raw[:, :, 0]
    pos = np.array([plan["position"][x["family"]] for x in trace])
    flips = np.array([x["flips"] for x in trace])
    out = dict(
        n=len(trace),
        mismatches=sum(int(t != v) for r in trace for t, v in zip(r["tokens"], r["final"], strict=True)),
        eos=sum(len(x["eos_positions"]) for x in trace),
        unique=len({tuple(x["tokens"]) for x in trace}),
    )
    for cut in (3, 4):
        truth = flips >= cut
        scores = {}
        for name, rank in [
            ("position", pos),
            ("mixture", mix),
            ("negative_rho", rho),
            ("chronological_rho", rho),
        ]:
            chosen = np.zeros_like(truth)
            if name == "chronological_rho":
                # No running normalization, suffix access or retroactive backfill.
                for j, seq in enumerate(rank):
                    for i, s in enumerate(seq):
                        if s >= plan["threshold"] and chosen[j].sum() < K:
                            chosen[j, i] = True
            else:
                np.put_along_axis(chosen, np.argsort(-rank, axis=1, kind="stable")[:, :K], True, axis=1)

            def summary(ix):
                y = truth[ix]
                s = rank[ix]
                selected = chosen[ix]
                return dict(
                    flips=int(y.sum()),
                    selections=int(selected.sum()),
                    hits=int((y & selected).sum()),
                    auc=float(roc_auc_score(y.flatten(), s.flatten())) if np.unique(y).size > 1 else None,
                )

            scores[name] = {
                key: summary(ix)
                for key, ix in [
                    ("all", list(range(len(trace)))),
                    (POLICY, list(range(6))),
                    (ARITH, list(range(6, len(trace)))),
                ]
            }
        out[f"pass_{cut}_plus"] = scores
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "capture", "score"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    plan = folder / "p4_plan.json"
    trace = folder / "p4_frames.json"
    if args.mode == "freeze":
        with plan.open("x") as f:
            json.dump(design(), f, indent=2)
    elif args.mode == "capture":
        capture(json.loads(plan.read_text()), trace)
    else:
        results = evaluate(json.loads(plan.read_text()), json.loads(trace.read_text()))
        (folder / "p4_transfer.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
