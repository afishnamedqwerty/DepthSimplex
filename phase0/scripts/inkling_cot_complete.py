"""Continue censored Mess3 transcripts at their recorded text, preserving the specified prefill intervention."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_cot import split_channels
from inkling_cot_belief import data, encoder
from inkling_cot_readout import dual_fit
from inkling_edges import messages_at
from phase0.analysis.inkling import budget, load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extra-tokens", type=int, default=3072)
    args = p.parse_args()
    m = json.loads((args.run / "settings.json").read_text())
    names, prompts, _, _ = data()
    model = load_checkpoint(m["commit"], m["packed_snapshot"])
    tok = AutoTokenizer.from_pretrained(m["packed_snapshot"])

    def prefix(history):
        s = tok.apply_chat_template(
            [{"role": "user", "content": prompts[names.index(history)]}],
            tokenize=False,
            reasoning_effort="minimal",
            add_generation_prompt=True,
        )
        return tok.encode(s, add_special_tokens=False)

    # Re-score the 16 unseen histories with the same singleton forward used for generation and masks.
    _, _, truth, training = data()
    batched = torch.load(args.run / "belief_features.pt")["states"]
    edited = torch.load(args.run / "belief_masked_states.pt")
    fit_target = truth.log()
    fit_target -= fit_target.mean(1, keepdim=True)
    readout = encoder(model)
    with budget(model, 3), (args.out / "belief_singleton.jsonl").open("x") as f:
        decoders = [dual_fit(batched[training, i], fit_target[training]) for i in range(6)]
        dual = dual_fit(batched[training, -2:].flatten(1), fit_target[training])
        for i in torch.where(~training)[0].tolist():
            state = readout(torch.tensor([prefix(names[i])], device=model.device))[0].cpu().float()
            if (names[i], 48) in edited:
                torch.testing.assert_close(state[-2:].flatten(), edited[names[i], 48], rtol=0, atol=0)
            for site, decoder, feature in [(s, fn, state[s]) for s, fn in enumerate(decoders)] + [
                ("both", dual, state[-2:].flatten())
            ]:
                pred = decoder(feature).softmax(-1)
                f.write(
                    json.dumps(
                        dict(
                            history=names[i],
                            site=site,
                            p=pred.tolist(),
                            truth=truth[i].tolist(),
                            tv=float((pred - truth[i]).abs().sum() / 2),
                            relative_state_shift=float((state - batched[i].float()).norm() / state.norm()),
                        )
                    )
                    + "\n"
                )
    rows = [
        dict(r, condition="clean")
        for r in map(json.loads, (args.out / "belief_cot.jsonl").read_text().splitlines())
    ]
    rows.extend(
        r
        for r in map(json.loads, (args.out / "belief_fork.jsonl").read_text().splitlines())
        if r["condition"] == "all_donor"
    )
    groups = {}
    for r in rows:
        if r["eos"]:
            continue
        ids = tok.encode(r["raw"], add_special_tokens=False)
        if tok.decode(ids) != r["raw"]:
            raise ValueError("Tokenization failed to round-trip the recorded model text")
        groups.setdefault((len(prefix(r["history"])), len(ids)), []).append((r, ids))
    with (args.out / "belief_completions.jsonl").open("x", buffering=1) as f, budget(model, 3):
        for entries in groups.values():
            starts = torch.tensor([prefix(row["history"]) for row, _ in entries], device=model.device)
            observed = torch.tensor([ids for _, ids in entries], device=model.device)
            donor, _ = messages_at(model, {"token_ids": torch.tensor(prefix("CCCA"))}, 3)
            rc = model.model.language_model
            calls = 0

            def replace(module, args, out):
                nonlocal calls
                i = calls
                calls += 1
                if i < len(donor):
                    return
                v = out.clone()
                for batch, (row, _) in enumerate(entries):
                    if row["condition"] == "all_donor":
                        v[batch, -1] = donor[i - len(donor)].to(out)
                return v

            h = rc.message_input.register_forward_hook(replace)
            try:
                result = model(input_ids=starts, use_cache=True, logits_to_keep=1)
            finally:
                h.remove()
            assert calls == 2 * len(donor)
            expect = [result.logits[:, -1:].argmax(-1).cpu()]
            cache = result.cache
            # Teacher forcing in chunks is faster and can differ from a token-by-token BF16 replay.
            # Measure the discrepancy on observed tokens before using the reconstructed cache.
            for chunk in observed.split(32, dim=1):
                result = model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=0)
                cache = result.cache
                expect.append(result.logits.argmax(-1).cpu())
            predicted = torch.cat(expect, dim=1)
            agreement = predicted[:, :-1] == observed.cpu()
            next_id = predicted[:, -1].to(model.device)
            extra = [[] for _ in entries]
            stopped = set()
            for _ in range(args.extra_tokens):
                for b, t in enumerate(next_id.tolist()):
                    if b in stopped:
                        continue
                    extra[b].append(t)
                    if t == model.generation_config.eos_token_id:
                        stopped.add(b)
                if len(stopped) == len(entries):
                    break
                result = model(input_ids=next_id[:, None], cache=cache, use_cache=True, logits_to_keep=1)
                cache = result.cache
                next_id = result.logits[:, -1].argmax(-1)
            for b, (row, ids) in enumerate(entries):
                raw, thought, answer = split_channels(tok, ids + extra[b])
                f.write(
                    json.dumps(
                        dict(
                            history=row["history"],
                            condition=row["condition"],
                            eos=b in stopped,
                            original_generated_tokens=row["tokens"],
                            reencoded_tokens=len(ids),
                            extra=len(extra[b]),
                            prefix_top1_agreement=float(agreement[b].float().mean()),
                            last32_top1_agreement=float(agreement[b, -32:].float().mean()),
                            raw=raw,
                            reasoning=thought,
                            answer=answer,
                        )
                    )
                    + "\n"
                )
                print(row["history"], row["condition"], len(extra[b]), answer, flush=True)


if __name__ == "__main__":
    main()
