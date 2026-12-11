"""Fit a pass-three reader mask on independent prompted training clauses and replay natural held-out clauses."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_edges import messages_at, mixed
from phase0.analysis.inkling import budget, head, load_checkpoint, trace
from phase0.analysis.mattr import sigmoid_topk


def as_row(tokens):
    return {"token_ids": tokens}


def letter_ids(tok):
    # A probability for each letter pools its bare and space-prefixed token forms.
    ids = []
    for letter in "ABCDEFGHIJKLMNOP":
        encodings = [tok.encode(s, add_special_tokens=False) for s in (letter, " " + letter)]
        if any(len(e) != 1 for e in encodings):
            raise ValueError("Letter must have single-token forms")
        ids.append(sorted(set(e[0] for e in encodings)))
    return ids


def letter_scores(logits, ids):
    return torch.stack([logits[idx].logsumexp(0) for idx in ids])


@torch.no_grad()
def event_lenses(model, tok, run, out, events, ids):
    with (out / "event_lenses.jsonl").open("x", buffering=1) as f:
        for key, event in events.items():
            prefix = torch.load(run / f"{key}_prefix.pt")["token_ids"]
            emitted = torch.load(run / f"{key}_rollout.pt")["emitted"]
            for hop, t in enumerate(event["positions"], 1):
                history = torch.tensor(emitted[:t], dtype=torch.long)
                tokens = torch.cat((prefix, history))[None].to(model.device)
                replay = trace(model, tokens, 3, coda_depths=(1, 2, 3))
                for depth in (1, 2, 3):
                    for lens, z in [
                        ("coda", replay["coda_logits"][depth]),
                        ("raw_b2", head(model, replay["states"][depth - 1, 0][None])[0].cpu()),
                        ("raw_b3", head(model, replay["states"][depth - 1, 1][None])[0].cpu()),
                    ]:
                        scores = letter_scores(z, ids)
                        ztop = int(z.argmax())
                        f.write(
                            json.dumps(
                                dict(
                                    key=key,
                                    hop=hop,
                                    t=t,
                                    depth=depth,
                                    lens=lens,
                                    candidate=chr(65 + int(scores.argmax())),
                                    actual=tok.decode([emitted[t]]).strip(),
                                    top_token=tok.decode([ztop]),
                                    top_matches_cached=ztop == emitted[t],
                                    letter_mass=float((scores - z.logsumexp(0)).exp().sum()),
                                )
                            )
                            + "\n"
                        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=24)
    args = p.parse_args()
    meta = json.loads((args.run / "settings.json").read_text())
    events = json.loads((args.out / "events.json").read_text())
    torch.manual_seed(2731)
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    ids = letter_ids(tok)
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    cfg = model.model.language_model.config
    shape = (cfg.loop_layer_index_end - cfg.loop_layer_index_start, 4)
    scores = torch.nn.Parameter(torch.zeros(shape, device=model.device))
    opt = torch.optim.Adam([scores], lr=0.05)

    def pair(g, side):
        other = "same" if side == "base" else "base"
        a, b = [torch.load(args.run / f"{g}_{s}_prefix.pt") for s in (side, other)]

        def label(row):
            return ord(row["case"]["route"][1]) - 65

        return a, b, [label(a), label(b)]

    event_lenses(model, tok, args.run, args.out, events, ids)
    with budget(model, 3):
        train = []
        for g in range(meta["groups"]):
            if g % 4 == 0:
                continue
            for side in ("base", "same"):
                a, b, labels = pair(g, side)
                start = a["case"]["route"][0]
                suffix = tok.encode(
                    f"<|message_model|><|content_thinking|>Starting at {start}, the first link goes to",
                    add_special_tokens=False,
                )
                tokens = [as_row(torch.cat([x["token_ids"], torch.tensor(suffix)])) for x in (a, b)]
                donor, _ = messages_at(model, tokens[1], 3)
                _, clean = messages_at(model, tokens[0], 3)
                target = letter_scores(clean, ids)[labels].softmax(0).detach()
                train.append((tokens[0], donor, labels, target))
        grads = []
        for i in range(args.steps):
            base, donor, labels, target = train[i % len(train)]
            k = int(torch.randint(1, scores.numel(), ()).item())
            result = letter_scores(mixed(model, base, donor, sigmoid_topk(scores, k), 3), ids)[labels]
            loss = torch.nn.functional.kl_div(result.log_softmax(0), target, reduction="sum")
            opt.zero_grad()
            loss.backward()
            grads.append(float(scores.grad.norm()))
            opt.step()
        if not all(torch.isfinite(torch.tensor(grads))) or max(grads) == 0:
            raise RuntimeError("Uninformative mask gradient")
        ranking = scores.detach().flatten().argsort(descending=True)
        random = torch.randperm(scores.numel(), device=model.device)
        with (args.out / "patches.jsonl").open("x", buffering=1) as f, torch.no_grad():

            def save(**r):
                f.write(json.dumps(r) + "\n")

            save(
                condition="train",
                ranking=ranking.tolist(),
                random_order=random.tolist(),
                grad_norms=grads,
                train_pairs=len(train),
                steps=args.steps,
            )
            for key, ev in events.items():
                t = ev["positions"][0]
                if t is None:
                    continue
                g, side = key.split("_")
                a, b, labels = pair(int(g), side)
                emitted = torch.load(args.run / f"{key}_rollout.pt")["emitted"]
                history = torch.tensor(emitted[:t], dtype=torch.long)
                recipient, other = [as_row(torch.cat([r["token_ids"], history])) for r in (a, b)]
                ts = recipient["token_ids"][None].to(model.device)
                clean = trace(model, ts, 3)
                donor = trace(model, other["token_ids"][None].to(model.device), 3)
                donor_messages, donor_forward = messages_at(model, other, 3)
                torch.testing.assert_close(donor_forward.cpu(), donor["logits"], rtol=0, atol=0)

                def record(name, z, **kw):
                    vals = letter_scores(z, ids)
                    save(
                        key=key,
                        t=t,
                        condition=name,
                        margin=float(vals[labels[0]] - vals[labels[1]]),
                        top_letter=chr(65 + int(vals.argmax())),
                        top_token=tok.decode([int(z.argmax())]),
                        token_id=int(z.argmax()),
                        **kw,
                    )

                record(
                    "clean", clean["logits"], cached_emission=tok.decode([emitted[t]]), cached_id=emitted[t]
                )
                record("counterfactual_graph", donor["logits"])
                writer = clean["states"][1, 1].float()
                alternate = donor["states"][1, 1].float()
                noise = torch.randn_like(writer)
                noise *= (alternate - writer).norm() / noise.norm()
                for condition, value in [
                    ("identity", writer),
                    ("writer_donor", alternate),
                    ("writer_random", writer + noise),
                ]:
                    edited = trace(model, ts, 3, patch=(2, 3, value))
                    if condition == "identity":
                        torch.testing.assert_close(edited["logits"], clean["logits"], rtol=0, atol=0)
                    record(condition, edited["logits"])
                for n in (0, 1, 12, 24, 48):
                    for name, order in [
                        ("selected", ranking),
                        ("reverse", ranking.flip(0)),
                        ("random", random),
                    ]:
                        mask = torch.zeros_like(scores).flatten()
                        mask[order[:n]] = 1.0
                        z = mixed(model, recipient, donor_messages, mask.view_as(scores), 3)
                        if n == 48:
                            torch.testing.assert_close(z.cpu(), clean["logits"], rtol=0, atol=0)
                        record(name, z, k=n)


if __name__ == "__main__":
    main()
