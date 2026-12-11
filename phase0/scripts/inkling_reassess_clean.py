"""Capture clean Mess3 prefix states and observation-conditioned native behavior at three passes."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_belief_transport import load_heads, prepare
from inkling_cue_mattr import fork_cache
from inkling_transition_cases import semantic_follow
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget, load_checkpoint


def load_inputs(manifest, prior):
    model_info = json.loads(manifest.read_text())
    meta = json.loads((prior / "transport.jsonl").open().readline())
    assert meta["checkpoint"] == model_info["commit"]
    model = load_checkpoint(model_info["commit"], model_info["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(model_info["packed_snapshot"])
    trained = sum(role in ("design", "verify") for role in meta["training"].values())
    rows = prepare(tok, model.device, meta["seed"], trained, include_screen=True)
    assert all(rows[h]["role"] == role for h, role in meta["training"].items())
    screen = [
        json.loads(line) for line in (prior / "screened" / "qualification.jsonl").read_text().splitlines()
    ]
    pairs = [tuple(r["pair"]) for r in screen if r["chosen"]]
    return model, rows, load_heads(prior / "heads.pt", model.device), pairs


def decode_heads(y, readers):
    return torch.stack(
        [
            torch.stack([readers[3, j + 1](value[j, -2:].float())[0].softmax(0) for j in range(3)])
            for value in y
        ]
    )


@torch.no_grad()
def clean(model, rows, heads):
    verify, readers = heads[1:3]
    names = sorted(rows)
    captures = []
    with budget(model, 3):
        for start in range(0, len(names), 8):
            chunk = [rows[h] for h in names[start : start + 8]]
            tokens = torch.stack([r["tokens"] for r in chunk])
            x, z, c = read_forward(model, tokens, use_cache=True)
            ix = torch.arange(len(chunk)).repeat_interleave(3)
            cache = fork_cache(c, ix, model.device)
            obs = torch.tensor([k for r in chunk for k in r["ids"]], device=model.device)[:, None]
            y, q, _ = read_forward(model, obs, cache=cache, use_cache=True)
            y = y.unflatten(0, (len(chunk), 3))
            q = q.unflatten(0, (len(chunk), 3))
            posterior = decode_heads(y, readers).cpu()
            for i, r in enumerate(chunk):
                v = x[i, 2:4].float()
                b = verify(v)[0].softmax(0).cpu()
                exact = r["truth"].cpu()
                captures.append(
                    dict(
                        name=str(r["history"]),
                        role=r["role"],
                        writer=v.cpu(),
                        belief=b,
                        exact=exact,
                        final=x[i, -2:].float().cpu(),
                        pre=z[i, r["ids"]].softmax(0).cpu(),
                        native=q[i, :, r["ids"]].softmax(-1).cpu(),
                        mass=q[i].softmax(-1)[:, r["ids"]].sum(-1).cpu(),
                        posterior=posterior[i],
                        exact_native=semantic_follow("mess3", exact[0], r)[0][:, 0],
                    )
                )
            print("Clean observation forks", start + len(chunk), len(names), flush=True)
    return captures


def tv(a, b):
    return float((a - b).abs().sum() / 2)


def plans(captures, anchors):
    by_name = {r["name"]: r for r in captures}
    known = {h for p in anchors for h in p}
    old_holdout = [r for r in captures if r["role"] in ("screen", "heldout")]
    # All evaluation pairs are outside the old verifier's fit. Selection uses only clean state.
    frame = [r for r in old_holdout if r["name"] not in known]
    matches = []
    for a, b in combinations(frame, 2):
        if a["name"][-1] != b["name"][-1]:
            continue
        matches.append((tv(a["belief"], b["belief"]), tv(a["exact"][0], b["exact"][0]), a["name"], b["name"]))
    chosen = []
    used = set()
    for kind, candidates in (
        ("both_close", [m for m in matches if m[0] <= 0.075 and m[1] <= 0.05]),
        ("decoder_collision", [m for m in matches if m[0] <= 0.075 and m[1] > 0.10]),
    ):
        for close, exact, a, b in sorted(candidates):
            if a in used or b in used:
                continue
            chosen.append(dict(pair=[a, b], decoded_tv=close, exact_tv=exact, kind=kind))
            used.update((a, b))
            if sum(item["kind"] == kind for item in chosen) == 2:
                break
    candidates = []
    for a, b in combinations([r for r in captures if r["role"] in ("design", "verify")], 2):
        if a["name"][-1] != b["name"][-1]:
            continue
        dist = tv(a["exact"][0], b["exact"][0])
        if dist < 0.15 or max(tv(a["belief"], a["exact"][0]), tv(b["belief"], b["exact"][0])) > 0.10:
            continue
        d = a["exact"][0] - b["exact"][0]
        align = float((a["belief"] - b["belief"]) @ d / d.square().sum())
        if align < 0.80:
            continue
        candidates.append((-(dist + 0.10 * align), a["name"], b["name"], dist, align))
    effect_pairs = []
    used = set()
    for _, a, b, separation, alignment in sorted(candidates):
        if a in used or b in used:
            continue
        effect_pairs.append(dict(pair=[a, b], separation=separation, alignment=alignment))
        used.update((a, b))
        if len(effect_pairs) == 4:
            break
    return dict(
        anchors=[
            dict(
                pair=[a, b],
                decoded_tv=tv(by_name[a]["belief"], by_name[b]["belief"]),
                exact_tv=tv(by_name[a]["exact"][0], by_name[b]["exact"][0]),
            )
            for a, b in anchors
        ],
        close=chosen,
        effects=effect_pairs,
        fit=[r["name"] for r in captures if r["role"] in ("design", "verify")],
        heldout=[r["name"] for r in old_holdout],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    model, rows, heads, anchors = load_inputs(a.manifest, a.prior)
    captured = clean(model, rows, heads)
    torch.save(captured, a.out / "clean.pt")
    (a.out / "plan.json").write_text(json.dumps(plans(captured, anchors), indent=2) + "\n")


if __name__ == "__main__":
    main()
