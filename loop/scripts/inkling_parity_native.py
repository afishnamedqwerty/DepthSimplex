"""Record longer unrestricted traces and the state before each emitted token."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_parity import batches, corpus, prepared, save
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget, load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=11741)
    p.add_argument("--max-tokens", type=int, default=24)
    args = p.parse_args()
    if args.max_tokens < 4:
        p.error("At least four emitted tokens are required")
    dest = args.out / "long_native.jsonl"
    if dest.exists():
        p.error("Use a fresh destination")
    meta = json.loads(args.manifest.read_text())
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    rows = [r for r in corpus(args.seed) if not r["train"]]
    records = list(prepared(rows, tok, model.device))
    state_dir = args.out / "long_native"
    state_dir.mkdir(parents=True, exist_ok=False)
    stops = set(
        model.generation_config.eos_token_id
        if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id]
    )
    stops.update(tok.convert_tokens_to_ids(s) for s in ("<|end_message|>", "<|content_model_end_sampling|>"))
    for depth in (3, 5, 7, 10):
        with budget(model, depth), torch.no_grad():
            for chunk in batches(records, 4):
                tokens = torch.stack([r["tokens"] for r in chunk])
                cache = None
                emitted = [[] for _ in chunk]
                stopped = [False] * len(chunk)
                activations = []
                for _ in range(args.max_tokens):
                    states, logits, cache = read_forward(model, tokens, cache=cache, use_cache=True)
                    activations.append(states[:, -2:].cpu())
                    ids = logits.argmax(-1)
                    tokens = ids[:, None]
                    for i, token in enumerate(ids.tolist()):
                        if not stopped[i]:
                            emitted[i].append(token)
                            stopped[i] = token in stops
                    if all(stopped):
                        break
                for i, row in enumerate(chunk):
                    name = f"{row['id']}_{depth}.pt"
                    state = torch.stack(activations)[: len(emitted[i]), i]
                    torch.save(state, state_dir / name)
                    save(
                        dest,
                        dict(
                            id=row["id"],
                            family=row["family"],
                            truth=row["truth"],
                            depth=depth,
                            ids=emitted[i],
                            pieces=[tok.decode([t]) for t in emitted[i]],
                            text=tok.decode(emitted[i]),
                            eos=stopped[i],
                            file=f"long_native/{name}",
                        ),
                    )
            print("unrestricted long depth", depth, flush=True)


if __name__ == "__main__":
    main()
