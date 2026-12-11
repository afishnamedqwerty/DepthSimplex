"""Capture three-pass native Inkling reasoning and the last-position state at each decoding step."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

from phase0.analysis.inkling import budget, cases, load_checkpoint, trace

DEPTH = 3


@torch.no_grad()
def rollout(model, tokenizer, prefix, max_tokens, capture=True):
    """State t observes the prefix and the first t emitted IDs, before emission t."""
    core = model.model.language_model
    cfg = core.config
    input_ids = prefix
    cache = None
    generated, steps, active = [], [], []
    order = list(range(cfg.loop_layer_index_start))
    order += list(range(cfg.loop_layer_index_start, cfg.loop_layer_index_end)) * DEPTH
    order += list(range(cfg.loop_layer_index_end, cfg.num_hidden_layers))
    with budget(model, DEPTH), ExitStack() as hooks:
        for index, layer in enumerate(core.layers if capture else []):

            def record(module, args, output, index=index):
                active.append((index, output[0, -1].detach().clone()))

            hooks.callback(layer.register_forward_hook(record).remove)
        for _ in range(max_tokens):
            active.clear()
            result = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
            if capture and [i for i, _ in active] != order:
                raise RuntimeError("Unexpected pass or layer execution order")
            if capture:
                steps.append(torch.stack([state for _, state in active]).cpu())
            token = int(result.logits[0, -1].argmax())
            generated.append(token)
            if token == tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"):
                break
            input_ids = torch.tensor([[token]], device=model.device)
    return torch.stack(steps) if capture else None, generated, order


def split_channels(tokenizer, ids):
    raw = tokenizer.decode(ids, skip_special_tokens=False)

    def channel(marker):
        if marker not in raw:
            return None
        return raw.split(marker, 1)[1].split("<|end_message|>", 1)[0]

    return raw, channel("<|content_thinking|>"), channel("<|content_text|>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=7162)
    args = parser.parse_args()
    if args.groups < 4 or args.max_tokens <= 0:
        parser.error("Need training and held-out groups and a positive generation limit")
    origin = json.loads(args.manifest.read_text())
    meta = dict(
        seed=args.seed,
        groups=args.groups,
        max_tokens=args.max_tokens,
        depth=DEPTH,
        effort="low",
        commit=origin["commit"],
        packed_snapshot=origin["packed_snapshot"],
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps(meta, indent=2))
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    for case in cases(args.groups, args.seed, hops=4):
        if case["variant"] not in ("base", "same"):
            continue
        key = f"{case['group']}_{case['variant']}"
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=meta["effort"],
        )
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        captured = trace(model, ids, DEPTH)
        head_token = int(captured.pop("logits").argmax())
        torch.save(dict(case=case, token_ids=ids[0].cpu(), **captured), args.out / f"{key}_prefix.pt")
        heldout = case["group"] % 4 == 0
        if heldout:
            states, emitted, order = rollout(model, tok, ids, args.max_tokens)
            if emitted[0] != head_token:
                raise RuntimeError("Cached and independent full-prefix first-token decisions disagree")
            # Check that the stored core exit sites used for reconstruction agree on the untouched prefix.
            cfg = model.model.language_model.config
            ends = (
                cfg.loop_layer_index_end - cfg.n_layers_per_attn_res_block - 1,
                cfg.loop_layer_index_end - 1,
            )
            offsets = [i for i, l in enumerate(order) if l in ends]
            torch.testing.assert_close(
                states[0, offsets].reshape_as(captured["states"]), captured["states"], atol=0, rtol=0
            )
            raw, thought, final = split_channels(tok, emitted)
            torch.save(
                dict(states=states, layer_order=order, emitted=emitted, core_exit_offsets=offsets),
                args.out / f"{key}_rollout.pt",
            )
            row = dict(
                key=key,
                route=case["route"],
                raw=raw,
                reasoning=thought,
                answer=final,
                tokens=len(emitted),
                eos=emitted[-1] == model.generation_config.eos_token_id,
            )
            with (args.out / "outputs.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(key, len(emitted), "eos", row["eos"], flush=True)
        else:
            print(key, "training prefix", flush=True)


if __name__ == "__main__":
    main()
