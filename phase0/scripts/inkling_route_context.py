"""Hold literal operands fixed while exchanging information stored at later, identical tokens."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cue_mattr import extract, fork_cache
from inkling_mode_bit import write
from inkling_route_forks import DEPTHS, batches, eligible, layer_passes, measure, native_traces, prepare
from inkling_route_forks_report import activation, categorical, heads, key, margin
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget, load_checkpoint

ARMS = (
    ("open", False, None),
    ("blocked", True, None),
    ("span_open", False, "all"),
    ("span_blocked", True, "all"),
    ("early_blocked", True, "first"),
    ("late_blocked", True, "last"),
    ("donor_blocked", True, "donor"),
)


def replay(model, chunk, orig, depth, blocked, swap):
    dev = model.device
    recipient = torch.arange(len(chunk))
    source = recipient ^ 1 if swap == "donor" else recipient
    cache = fork_cache(orig, source.repeat_interleave(3), dev)
    input_ids = torch.cat([r["suffix"] for r in chunk]).to(dev)
    mask = torch.ones(
        (len(input_ids), len(chunk[0]["prefix"]) + input_ids.shape[-1]), device=dev, dtype=torch.long
    )
    for i, row in enumerate(chunk):
        if blocked:
            mask[i * 3 : i * 3 + 3, row["edge"]] = 0
    if swap in ("all", "first", "last"):
        cfg = model.model.language_model.config
        for old, new, step in zip(orig.layers, cache.layers, layer_passes(cfg, depth), strict=True):
            if (swap == "first" and step != 1) or (swap == "last" and step != depth):
                continue
            for i, row in enumerate(chunk):
                start = extract(old, row["edge"] + 1, len(row["prefix"]))
                new.values[i * 3 : i * 3 + 3, :, start:] = old.values[i ^ 1, :, start:]
    states, logits, _ = read_forward(model, input_ids, cache=cache, use_cache=True, attention_mask=mask)
    return states.unflatten(0, (len(chunk), 3))[:, 2].cpu(), logits.unflatten(0, (len(chunk), 3))


@torch.no_grad()
def run(model, rows, clean_path, out, train, cap):
    prior = torch.load(clean_path / "features.pt", weights_only=True)
    idx = {key(r): r for r in prior}
    classes = len(prior[0]["steps"][0]["p"])
    with (out / "replays.jsonl").open("x", buffering=1) as sink:
        for depth in DEPTHS:
            groups = sorted(
                {r["group"] for r in rows if r["group"] >= train and eligible(idx, r["group"], depth)}
            )
            selected = [r for r in rows if r["group"] in groups[:cap]]
            training = [r for r in prior if r["group"] < train and r["depth"] == depth]
            probe = heads(training, classes, lambda r: activation(r, "direct", depth))
            for chunk in batches(selected, cap):
                with budget(model, depth):
                    tokens = torch.stack([r["prefix"] for r in chunk]).to(model.device)
                    orig = model(input_ids=tokens, use_cache=True, logits_to_keep=1).cache
                    baseline = {}
                    for arm, blocked, swap in ARMS:
                        states, logits = replay(model, chunk, orig, depth, blocked, swap)
                        if swap is None:
                            _, duplicate = replay(model, chunk, orig, depth, blocked, swap)
                            torch.testing.assert_close(logits, duplicate, atol=0, rtol=0)
                        for i, row in enumerate(chunk):
                            stages = measure(row, logits[i])
                            observed = dict(direct=states[i], steps=stages)
                            if swap is None:
                                baseline[blocked, i] = observed
                            own, donor = [torch.tensor([r["route"][:2]] * 2) for r in (row, chunk[i ^ 1])]
                            paired = [baseline[blocked, i], observed]
                            native = torch.tensor([[s["p"] for s in r["steps"][:2]] for r in paired])
                            observation = categorical(probe, activation(paired, "direct", depth), classes)
                            score = margin(native, own, donor).diff(dim=0)[0].tolist()
                            decoded = margin(observation, own, donor).diff(dim=0)[0].tolist()
                            write(
                                sink,
                                dict(
                                    depth=depth,
                                    arm=arm,
                                    group=row["group"],
                                    member=row["member"],
                                    ids=row["ids"],
                                    recipient_route=row["route"],
                                    donor_route=chunk[i ^ 1]["route"],
                                    stages=stages,
                                    signed_change=score,
                                    decoded_change=decoded,
                                ),
                            )
                print("Same-token context edits", depth, [r["group"] for r in chunk[::2]], flush=True)


def summarize(out):
    rows = [json.loads(line) for line in (out / "replays.jsonl").read_text().splitlines()]
    lookup = {(r["depth"], r["arm"], r["group"], r["member"]): r for r in rows}
    summary = {}
    for depth in DEPTHS:
        arms = {}
        for arm, blocked, _ in ARMS:
            baseline = "blocked" if blocked else "open"
            items = [r for r in rows if r["depth"] == depth and r["arm"] == arm]
            if not items:
                continue
            qualified = []
            for r in items:
                pair = [lookup[depth, baseline, r["group"], i] for i in (0, 1)]
                if all(s["exact_top"] and s["qualified"] for a in pair for s in a["stages"]):
                    qualified.append(r)
            metrics = {}
            for name, subset in (("all", items), ("qualified", qualified)):
                if not subset:
                    continue
                actual = torch.tensor([r["signed_change"] for r in subset])
                inferred = torch.tensor([r["decoded_change"] for r in subset])
                active = actual.abs() >= 0.05
                transfers = [
                    [
                        s["greedy"] == r["ids"][goal] and s["mass"] >= 0.35
                        for s, goal in zip(r["stages"], r["donor_route"], strict=True)
                    ]
                    for r in subset
                ]
                metrics[name] = dict(
                    rows=len(subset),
                    mean_effect=actual.mean(0).tolist(),
                    response_count=active.sum(0).tolist(),
                    direction_agreement=((actual * inferred > 0) & active).sum(0).tolist(),
                    donor_choices=[sum(a[i] for a in transfers) for i in range(3)],
                    complete=sum(all(a) for a in transfers),
                )
            arms[arm] = metrics
        summary[depth] = arms
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("clean", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    meta = json.loads(opts.manifest.read_text())
    settings = json.loads((opts.clean / "settings.json").read_text())
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    rows = prepare(tok, json.loads((opts.clean / "corpus.json").read_text()))
    opts.out.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    run(
        model,
        rows,
        opts.clean,
        opts.out,
        settings["train"],
        settings["edit_cap"],
    )
    summarize(opts.out)
    native_traces(
        model, tok, rows, opts.out, settings["train"], settings["edit_cap"], max_tokens=36, clean=opts.clean
    )


if __name__ == "__main__":
    main()
