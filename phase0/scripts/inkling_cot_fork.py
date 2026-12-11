"""Compare direct answers and let a single pre-CoT writer swap propagate through actual decoding."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cot import rollout, split_channels
from inkling_hops import encode_hops
from phase0.analysis.inkling import budget, load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    meta = json.loads((args.run / "settings.json").read_text())
    model = load_checkpoint(meta["commit"], meta["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(meta["packed_snapshot"])
    core = model.model.language_model
    layer = core.layers[core.config.loop_layer_index_end - 1]
    with args.out.open("x", buffering=1) as f, budget(model, 3):
        for file in sorted(args.run.glob("*_rollout.pt")):
            key = file.name.removesuffix("_rollout.pt")
            row = torch.load(args.run / f"{key}_prefix.pt")
            case = row["case"]
            direct, ids = encode_hops(tok, case, 4)
            z = (
                model(input_ids=direct.to(model.device), use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
                .cpu()
            )
            f.write(
                json.dumps(
                    dict(
                        key=key,
                        condition="direct",
                        answer=tok.decode([int(z.argmax())]),
                        top_candidate=case["candidates"][int(z[ids].argmax())].strip(),
                        target=case["target"],
                    )
                )
                + "\n"
            )
            if not key.endswith("_base"):
                continue
            partner = torch.load(args.run / f"{case['group']}_same_prefix.pt")
            original = torch.load(file)["emitted"]
            for condition, write in [("identity", row["states"][1, 1]), ("donor", partner["states"][1, 1])]:
                count = 0

                def swap(module, args, out):
                    nonlocal count
                    count += 1
                    if count == 2:
                        out = out.clone()
                        out[0, -1] = write.to(out)
                        return out

                hook = layer.register_forward_hook(swap)
                try:
                    _, edited, _ = rollout(
                        model, tok, row["token_ids"][None].to(model.device), meta["max_tokens"], capture=False
                    )
                finally:
                    hook.remove()
                if count != 3 * len(edited) or (condition == "identity" and edited != original):
                    raise RuntimeError("Untouched replay or layer invocation check failed")
                raw, thought, answer = split_channels(tok, edited)
                first = next((i for i, (a, b) in enumerate(zip(edited, original)) if a != b), None)
                if first is None and len(original) != len(edited):
                    first = min(len(original), len(edited))
                f.write(
                    json.dumps(
                        dict(
                            key=key,
                            condition=condition,
                            first_difference=first,
                            tokens=len(edited),
                            eos=edited[-1] == model.generation_config.eos_token_id,
                            answer=answer,
                            reasoning=thought,
                            raw=raw,
                        )
                    )
                    + "\n"
                )
                print(key, condition, first, answer, flush=True)


if __name__ == "__main__":
    main()
