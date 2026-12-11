"""Verify a writer edit independently before testing cross-pass and cross-token belief transport."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from inkling_edges import message_hook
from inkling_parity import batches, corpus, save
from inkling_parity_belief import PREFIX
from inkling_two_pass import candidate_ids, fit_oracle, read_forward
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.processes.filter import run_filter
from phase0.processes.mess3 import Process

SYMBOLS = "ABC"
PAIRS = (("BBBA", "CCCA"), ("CCCA", "BBBA"), ("AAAB", "CCCB"), ("CCCB", "AAAB"))
DEPTHS = (3, 5, 7, 10)
WRITER_PASS = 2
READER_PASS = 3


def prepare(tok, device, seed, n_train, include_screen=False):
    held = {h for pair in PAIRS for h in pair}
    names = ["".join(x) for x in product(SYMBOLS, repeat=4)]
    train = list(np.random.default_rng(seed).permutation([h for h in names if h not in held])[:n_train])
    target = Process("single", [(0.15, 0.6)], [1], 6)
    rows = {}
    rest = sorted(set(names) - set(train) - held) if include_screen else []
    for i, h in enumerate(train + sorted(held) + rest):
        ids, candidates = candidate_ids(tok, PREFIX + " " + " ".join(h), SYMBOLS)
        x = np.array([[SYMBOLS.index(t) for t in h + a] for a in SYMBOLS])
        history = run_filter(target, x)["b"]
        rows[h] = dict(
            history=h,
            tokens=ids.to(device),
            ids=candidates,
            role=("design" if i % 2 == 0 else "verify")
            if i < n_train
            else "heldout"
            if h in held
            else "screen",
            truth=torch.tensor(
                np.concatenate((history[0, -2:-1], history[:, -1])), dtype=torch.float32, device=device
            ),
        )
    return rows


@contextmanager
def replace_writes(model, values):
    """Replace both last-position writes at the end of pass 2, before pass 3 reads them."""
    core = model.model.language_model
    end = core.config.loop_layer_index_end
    blocks = (end - core.config.n_layers_per_attn_res_block - 1, end - 1)
    seen = [0, 0]
    with ExitStack() as stack:
        for block, layer in enumerate(blocks):

            def replace(module, args, out, block=block):
                seen[block] += 1
                if seen[block] != WRITER_PASS:
                    return None
                revised = out.clone()
                revised[:, -1] = values[block].to(out)
                return revised

            stack.callback(core.layers[layer].register_forward_hook(replace).remove)
        yield
        assert seen == [core.config.loop_num_passes] * 2


@torch.no_grad()
def collect_training(model, rows, batch_size):
    saved = {}
    with budget(model, 10):
        for i, group in enumerate(batches(rows, batch_size), 1):
            tokens = torch.stack([r["tokens"] for r in group])
            s, _, cache = read_forward(model, tokens, use_cache=True)
            branch = [s]
            for k in range(3):
                choice = torch.tensor([[r["ids"][k]] for r in group], device=model.device)
                v, _, _ = read_forward(model, choice, cache=deepcopy(cache), use_cache=True)
                branch.append(v)
            for row, states in zip(group, torch.stack(branch, 1).cpu(), strict=True):
                saved[row["history"]] = states
            if i % 4 == 0:
                print("training batches", i, flush=True)
    return saved


def fit_heads(rows, states, device):
    def fit(site, evidence, role):
        names = [h for h in states if rows[h]["role"] == role]
        hi = 2 * site
        x = torch.stack([states[h][evidence, hi - 2 : hi].flatten() for h in names])
        y = torch.stack([rows[h]["truth"][evidence : evidence + 1] for h in names]).cpu()
        return fit_oracle(x, y, device)

    design = fit(2, 0, "design")
    verification = fit(2, 0, "verify")
    heads = {(d, k): fit(d, k, "verify") for d in {3, 5, 7, 10} for k in range(4)}
    prefills = torch.stack(
        [states[h][0, 2:4].flatten().float() for h in states if rows[h]["role"] == "design"]
    )
    scale = prefills.std(0).to(device)
    scale = scale.clamp_min(scale.median() * 0.1)
    return design, verification, heads, scale


def clr(p):
    logs = p.log()
    return logs - logs.mean(-1, keepdim=True)


def edit_vector(design, clean, target, scale):
    """Find a minimum standardized displacement in the design head's two log-odds."""
    weight = design[1].weight
    centered = weight - weight.mean(0, keepdim=True)
    inverse = torch.linalg.pinv(centered * scale, rtol=1e-4)
    delta = inverse @ (clr(target) - design(clean.float())[0].sub(design(clean.float())[0].mean()))
    return (clean.float().flatten() + scale * delta).view_as(clean)


@torch.no_grad()
def replay(model, row, writer=None, restore=None):
    # Duplicate the same prefill across the three branches, so clean and patched batching agree.
    initial = row["tokens"][None].expand(3, -1).contiguous()
    bank = []

    def reader(index, y):
        bank.append(y[:, -1].detach().clone())
        if restore is None:
            return None
        clean, keep = restore
        z = y.clone()
        z[:, -1] = torch.where(keep[index, :, None], clean[index].to(y), y[:, -1])
        return z

    with (
        replace_writes(model, writer) if writer is not None else nullcontext(),
        message_hook(model, READER_PASS, reader),
    ):
        s, z, cache = read_forward(model, initial, use_cache=True)
    next_ids = torch.tensor(row["ids"], device=model.device)[:, None]
    t, u, _ = read_forward(model, next_ids, cache=cache, use_cache=True)
    torch.testing.assert_close(s[0], s[1], rtol=0, atol=0)
    return (s[0], t, z[0], u), bank


def metrics(state, logits, row, design, verify, readers, depth):
    s, t, z, u = (state[0], state[1], logits[0], logits[1])
    pre = s[2:4].float()
    estimates = [readers[depth, 0](s[-2:].float())[0].softmax(0)]
    estimates.extend(readers[depth, k + 1](t[k, -2:].float())[0].softmax(0) for k in range(3))
    p = torch.stack([z[row["ids"]].softmax(0), *u[:, row["ids"]].softmax(1)])
    mass = torch.stack([z.softmax(0)[row["ids"]].sum(), *u.softmax(1)[:, row["ids"]].sum(1)])
    return dict(
        design=design(pre)[0].softmax(0).tolist(),
        verify=verify(pre)[0].softmax(0).tolist(),
        posterior=torch.stack(estimates).tolist(),
        native=p.tolist(),
        candidate_mass=mass.tolist(),
        argmax=[int(z.argmax()), *u.argmax(1).tolist()],
    )


@torch.no_grad()
def evaluate(model, rows, design, verify, heads, scale, order, path, depths, pairs):
    g = torch.Generator().manual_seed(1649)
    for d in depths:
        with budget(model, d):
            baselines = {h: replay(model, rows[h]) for h in {h for pair in pairs for h in pair}}
            for a, b in pairs:
                baseline, bank = baselines[a]
                donor, _ = baselines[b]
                row = rows[a]
                untouched = baseline[0][2:4]
                natural = donor[0][2:4]
                guided = edit_vector(design, untouched, rows[b]["truth"][0], scale)
                rnd = torch.randperm(48, generator=g).to(model.device)

                def kept(idx):
                    m = torch.zeros(48, dtype=torch.bool, device=model.device)
                    m[idx] = True
                    return m.view(12, 4)

                def run(value, idx=None):
                    return replay(model, row, value, (bank, kept(idx)) if idx is not None else None)[0]

                conditions = [
                    ("clean", baseline),
                    ("natural", None),
                    ("designed", None),
                    ("identity", None),
                    ("restore_all", None),
                    ("restore_learned12", None),
                    ("restore_random12", None),
                ]
                for name, original in conditions:
                    if name == "identity":
                        trial = run(untouched)
                        for x, y in zip(trial, baseline, strict=True):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                    elif name == "natural":
                        trial = run(natural)
                        torch.testing.assert_close(trial[0][2:4], natural, rtol=0, atol=0)
                    elif name == "designed":
                        trial = run(guided)
                    elif name == "restore_all":
                        trial = run(natural, order)
                    elif name == "restore_learned12":
                        trial = run(natural, order[:12])
                    elif name == "restore_random12":
                        trial = run(natural, rnd[:12])
                    else:
                        trial = original
                    data = metrics(trial[:2], trial[2:], row, design, verify, heads, d)
                    save(
                        path,
                        dict(
                            depth=d,
                            recipient=a,
                            donor=b,
                            condition=name,
                            exact_recipient=row["truth"].tolist(),
                            exact_donor=rows[b]["truth"].tolist(),
                            source_verify=verify(natural.float())[0].softmax(0).tolist(),
                            **data,
                        ),
                    )
            print("verified writer replay depth", d, flush=True)


def load_heads(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)

    def head(spec):
        weight = spec["1.weight"]
        layer = torch.nn.Linear(weight.shape[1], 3, device=device)
        readout = torch.nn.Sequential(torch.nn.Flatten(start_dim=0), layer, torch.nn.Unflatten(0, (1, 3)))
        readout.load_state_dict(spec)
        return readout.requires_grad_(False)

    return (
        head(saved["design"]),
        head(saved["verify"]),
        {k: head(v) for k, v in saved["readers"].items()},
        saved["scale"],
    )


@torch.no_grad()
def screen_pairs(model, rows, verify, path, exclude, pairs_max=2):
    trials = {h: r for h, r in rows.items() if r["role"] == "screen" and h not in exclude}
    estimates = {}
    with budget(model, 3):
        for name, row in trials.items():
            inputs = row["tokens"][None].expand(3, -1).contiguous()
            x, _, _ = read_forward(model, inputs, use_cache=True)
            estimates[name] = verify(x[0, 2:4].float())[0].softmax(0)
    paired = []
    for i, (a, r) in enumerate(trials.items()):
        for b in list(trials)[i + 1 :]:
            if a[-1] != b[-1]:
                continue
            ba, bb = r["truth"][0], trials[b]["truth"][0]
            if ba.argmax() != bb.argmax():
                continue
            x, y = estimates[a], estimates[b]
            delta = bb - ba
            separation = float(delta.abs().sum() / 2)
            if separation < 0.15:
                continue
            progress = float(torch.dot(y - x, delta) / torch.dot(delta, delta))
            errors = [float(v.abs().sum() / 2) for v in (x - ba, y - bb)]
            accepted = max(errors) <= 0.10 and progress >= 0.80
            paired.append((a, b, separation, progress, errors, accepted))
    chosen = []
    for a, b, _, _, _, accepted in sorted(paired, key=lambda x: x[2], reverse=True):
        if accepted and all(a not in held and b not in held for held in chosen):
            chosen.append((a, b))
            if len(chosen) == pairs_max:
                break
    for a, b, separation, progress, error, accepted in paired:
        save(
            path,
            dict(
                pair=[a, b],
                separation=separation,
                writer_progress=progress,
                writer_errors=error,
                eligible=accepted,
                chosen=(a, b) in chosen,
            ),
        )
    print("Writer-qualified pairs before any continuation", chosen, flush=True)
    return [p for a, b in chosen for p in ((a, b), (b, a))]


def mask_training_histories(seed):
    examples = [r for r in corpus(seed) if r["family"] == "mess3" and r["train"]]
    used = set()
    for last in SYMBOLS:
        subset = [r for r in examples if r["id"].endswith(last)]

        def contrast(row):
            p = row["posterior"][-1]
            return p[1] - p[2]

        targets = [contrast(choose(subset, key=contrast)) for choose in (min, max)]
        used.update(
            row["id"][2:] for row in subset if min(abs(contrast(row) - target) for target in targets) < 1e-7
        )
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("fit", type=Path, help="Existing pass-3 Mess3 MAttr ranking")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=2917)
    parser.add_argument("--train", type=int, default=56)
    parser.add_argument("--batch", type=int, default=7)
    parser.add_argument("--depths", nargs="+", type=int, choices=DEPTHS, default=list(DEPTHS))
    parser.add_argument(
        "--screen-from", type=Path, help="Screen further untouched histories using saved independent heads"
    )
    args = parser.parse_args()
    if not 16 <= args.train <= 77 or args.batch < 1:
        parser.error("Use 16 to 77 training histories and a positive batch size")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "transport.jsonl"
    if path.exists():
        parser.error("Use a fresh results directory")
    meta = json.loads(args.manifest.read_text())
    with args.fit.open() as f:
        mask = json.loads(f.readline())
    if mask["condition"] != "fit" or sorted(mask["edges"]) != list(range(48)):
        parser.error("Expected a valid pass-3 reader ranking")
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    rows = prepare(tok, model.device, args.seed, args.train, include_screen=args.screen_from is not None)
    if args.screen_from is None:
        training = collect_training(
            model, [r for r in rows.values() if r["role"] in ("design", "verify")], args.batch
        )
        design, verify, heads, scale = fit_heads(rows, training, model.device)
        torch.save(
            dict(
                design=design.state_dict(),
                verify=verify.state_dict(),
                readers={k: v.state_dict() for k, v in heads.items()},
                scale=scale,
            ),
            args.out / "heads.pt",
        )
        pairs = list(PAIRS)
    else:
        with (args.screen_from.parent / "transport.jsonl").open() as f:
            previous = json.loads(f.readline())
        for h, role in previous["training"].items():
            if rows[h]["role"] != role:
                parser.error("Screening histories must remain outside both decoder fits")
        if previous["checkpoint"] != meta["commit"]:
            parser.error("Screening must use the checkpoint used for fitting")
        design, verify, heads, scale = load_heads(args.screen_from, model.device)
        pairs = screen_pairs(
            model, rows, verify, args.out / "qualification.jsonl", mask_training_histories(mask["seed"])
        )
    save(
        path,
        dict(
            condition="settings",
            checkpoint=meta["commit"],
            seed=args.seed,
            writer_pass=2,
            reader_pass=3,
            depths=args.depths,
            observations=list(SYMBOLS),
            pairs=pairs,
            selection="writer only" if args.screen_from else "fixed prior pairs",
            training={h: r["role"] for h, r in rows.items()},
            learned=mask["edges"][:12],
            verification_gate=dict(tv=0.10, minimum_direction=0.80),
        ),
    )
    evaluate(
        model,
        rows,
        design,
        verify,
        heads,
        scale,
        torch.tensor(mask["edges"], device=model.device),
        path,
        args.depths,
        pairs,
    )


if __name__ == "__main__":
    main()
