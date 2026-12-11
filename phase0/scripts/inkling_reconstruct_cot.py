"""Score Inkling's written posterior claims against the same exact Mess3 continuation labels."""

import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from inkling_cot import split_channels
from inkling_reconstruct import BRANCHES, truth
from inkling_transition import simplex
from phase0.analysis.inkling import budget, load_checkpoint

EPISODES = (("AABA", 0), ("BCCA", 1), ("CABB", 2), ("CCAB", 5))
TRIPLE = (
    r"[\s=:\[(]*(0?\.\d+|[01](?:\.\d+)?)\s*[,;]\s*(0?\.\d+|[01](?:\.\d+)?)\s*[,;]\s*(0?\.\d+|[01](?:\.\d+)?)"
)


def claims(text):
    result = {}
    for step in (5, 6):
        hit = re.search(rf"(?:STEP\s*|step\s*|(?<!\d))({step}){TRIPLE}", text or "", flags=re.IGNORECASE)
        if hit:
            v = [float(x) for x in hit.groups()[1:]]
            if abs(sum(v) - 1.0) <= 0.025:
                result[step] = [x / sum(v) for x in v]
    return result


def prompt(name, i):
    a, b = BRANCHES[i]
    from inkling_reconstruct_score import context
    from inkling_transition_cases import semantic_follow

    belief = context(name)[:3]
    last = "ABC".index(name[-1])
    _, one = semantic_follow("mess3", belief, {})
    start = one[last, 0]
    vector = ", ".join(f"{x:.6f}" for x in start.tolist())
    return (
        f"After the observations {' '.join(name)}, the posterior for states A,B,C is ({vector}). "
        "Before the next observation, predict each probability with 0.55 times the previous value plus 0.15. "
        "Multiply the predicted value for the observed letter by 3 and normalize the three values. "
        f"Two more observations arrive in order: {'ABC'[a]}, {'ABC'[b]}. "
        "Update once for each. Give a very short calculation and label the two normalized decimal triples "
        "'STEP 5: (A probability, B probability, C probability)' and 'STEP 6: (A probability, B probability, C probability)'."
    )


@torch.no_grad()
def generate(model, tok, tokens, cap):
    stop = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    active = [True] * len(tokens)
    emitted = [[] for _ in tokens]
    carry = None
    for i in range(cap):
        result = model(input_ids=tokens, cache=carry, use_cache=True, logits_to_keep=1)
        carry = result.cache
        tokens = result.logits[:, -1].argmax(-1)[:, None]
        for lane, nxt in enumerate(tokens[:, 0].tolist()):
            if active[lane]:
                emitted[lane].append(nxt)
                active[lane] = nxt != stop
        if (i + 1) % 48 == 0:
            print("Written calculations generated", i + 1, cap, flush=True)
        if not any(active):
            break
    return emitted, [not x for x in active]


def compare(path, generated):
    design, verify = [], []
    for row in generated:
        pathfiles = sorted(path.glob(f"anchors_{row['name']}_*.pt"))
        if len(pathfiles) != 1:
            raise ValueError("A unique matched direct-answer control is required")
        fork = torch.load(pathfiles[0], weights_only=True)
        base = next(r for r in fork["records"] if r["lane"] == 0 and not r["switch"])
        i = row["branch"]
        x, _ = BRANCHES[i]
        indices = (x, i)
        labels = [truth(row["name"], j + 1)[indices[j]] for j in range(2)]
        posterior = [base["stages"][j]["post"][indices[j]] for j in range(2)]
        independent = [base["stages"][j]["post_check"][indices[j]] for j in range(2)]
        row["comparisons"] = []
        for j, (q, a, b) in enumerate(zip(labels, posterior, independent, strict=True)):
            step = 5 + j
            claim = row["claims"].get(step)
            measure = lambda v: float((q - v).abs().sum() / 2)
            design.append(measure(a))
            verify.append(measure(b))
            row["comparisons"].append(
                dict(
                    step=step,
                    exact=q.tolist(),
                    readout=a.tolist(),
                    verify=b.tolist(),
                    written=claim,
                    written_tv=measure(simplex(torch.tensor(claim))) if claim else None,
                )
            )
    return dict(
        parsed=sum(len(r["claims"]) for r in generated),
        attempted=2 * len(generated),
        complete=sum(r["terminated"] for r in generated),
        design_mean_tv=sum(design) / len(design),
        verify_mean_tv=sum(verify) / len(verify),
        cases=generated,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cap", type=int, default=192)
    p.add_argument("--depths", type=int, nargs="+", default=[3])
    a = p.parse_args()
    info = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(info["packed_snapshot"])
    model = load_checkpoint(info["commit"], info["packed_snapshot"])
    prompts = [prompt(name, i) for name, i in EPISODES]
    seqs = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": s}],
                tokenize=False,
                reasoning_effort="minimal",
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )
        for s in prompts
    ]
    if len({len(s) for s in seqs}) == 1:
        batches = [seqs]
    else:
        batches = [[s] for s in seqs]
    for depth in a.depths:
        output = []
        with budget(model, depth):
            for batch in batches:
                ids, status = generate(model, tok, torch.tensor(batch, device=model.device), a.cap)
                output.extend(zip(ids, status, strict=True))
        records = []
        for (name, i), text, (ids, done) in zip(EPISODES, prompts, output, strict=True):
            raw, thinking, final = split_channels(tok, ids)
            predicted = claims(thinking if thinking is not None else raw) | claims(final)
            records.append(
                dict(
                    name=name,
                    branch=i,
                    terminated=done,
                    prompt=text,
                    raw=raw,
                    tokens=len(ids),
                    claims=predicted,
                )
            )
        path = a.out / f"depth{depth}"
        result = compare(path, records)
        (path / "written_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
