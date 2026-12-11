"""Vary the requested hop count on identical lookup tables and score the next letter at every loop budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from phase0.analysis.inkling import DEPTHS, MODEL, budget, cases as make_cases, load_checkpoint, trace
from inkling_audit import encode_case


def encode_hops(tok, case, hops):
    full_count = len(case["route"]) - 1
    instruction = f"Follow {full_count} links"
    if case["prompt"].count(instruction) != 1:
        raise ValueError("Expected exactly one hop-count instruction")
    unit = "link" if hops == 1 else "links"
    wording = case["prompt"].replace(instruction, f"Follow {hops} {unit}")
    messages = [
        {"role": "user", "content": wording},
        {"role": "assistant", "content": "The final letter is"},
    ]
    prompt = tok.apply_chat_template(
        messages, tokenize=False, continue_final_message=True, reasoning_effort="none"
    )
    return encode_case(tok, dict(case, model_prompt=prompt))


@torch.no_grad()
def measure(model, tok, cases, batch_size):
    by_length = defaultdict(list)
    for case in cases:
        for hops, label in enumerate(case["route"][1:], 1):
            tokens, ids = encode_hops(tok, case, hops)
            by_length[tokens.size(1)].append((tokens, ids, case, hops, label))
    for examples in by_length.values():
        for offset in range(0, len(examples), batch_size):
            batch = examples[offset : offset + batch_size]
            tokens = torch.cat([b[0] for b in batch]).to(model.device)
            for d in DEPTHS:
                with budget(model, d):
                    logits = (
                        model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                    )
                for z, (_, ids, case, hops, label) in zip(logits, batch, strict=True):
                    target_id = ids[ord(label) - ord("A")]
                    choice = case["candidates"][int(z[ids].argmax())].strip()
                    yield dict(
                        group=case["group"],
                        hops=hops,
                        pass_count=d,
                        correct=int(z.argmax()) == target_id,
                        choice=choice,
                        target=label,
                        candidate_correct=choice == label,
                        first_link=case["route"][1],
                        candidate_mass=float(z.softmax(0)[ids].sum()),
                        log_p_target=float(z.log_softmax(0)[target_id]),
                    )


@torch.no_grad()
def transfer(model, tok, seed, groups):
    """Transfer the within-pair first-link difference from a one-hop question to the four-hop question."""
    generator = torch.Generator().manual_seed(seed)
    dataset = list(make_cases(groups, seed, 4))
    writer_pass = 8
    for group in range(groups):
        _, base, same, _ = dataset[4 * group : 4 * group + 4]
        tokens, ids = encode_hops(tok, base, 1)
        donor_tokens, donor_ids = encode_hops(tok, same, 1)
        four_tokens, four_ids = encode_hops(tok, base, 4)
        assert ids == donor_ids == four_ids
        endpoint = base["route"][-1]
        base_link, donor_link = base["route"][1], same["route"][1]
        assert base_link != donor_link and endpoint == same["route"][-1]
        base_id, donor_id = [ids[ord(letter) - ord("A")] for letter in (base_link, donor_link)]
        source = trace(model, tokens.to(model.device), 10)
        donor = trace(model, donor_tokens.to(model.device), 10)
        four = trace(model, four_tokens.to(model.device), 10)
        source_write = source["states"][writer_pass - 1, 1].float()
        delta = donor["states"][writer_pass - 1, 1].float() - source_write
        random_delta = torch.randn(delta.shape, generator=generator)
        random_delta *= delta.norm() / random_delta.norm()
        for hops, recipient_tokens, clean in [(1, tokens, source), (4, four_tokens, four)]:
            recipient = clean["states"][writer_pass - 1, 1].float()
            for condition, offset in [("identity", 0), ("first_link_delta", delta), ("random", random_delta)]:
                edited = trace(
                    model, recipient_tokens.to(model.device), 10, patch=(writer_pass, 3, recipient + offset)
                )
                if condition == "identity":
                    torch.testing.assert_close(edited["logits"], clean["logits"], rtol=0, atol=0)
                    torch.testing.assert_close(edited["states"], clean["states"], rtol=0, atol=0)
                logits = edited["logits"]
                margin = logits[donor_id] - logits[base_id]
                clean_margin = clean["logits"][donor_id] - clean["logits"][base_id]
                yield dict(
                    group=group,
                    seed=seed,
                    hops=hops,
                    writer_pass=writer_pass,
                    exit_pass=10,
                    condition=condition,
                    base_link=base_link,
                    donor_link=donor_link,
                    endpoint=endpoint,
                    source_both_correct=bool(
                        source["logits"].argmax() == base_id and donor["logits"].argmax() == donor_id
                    ),
                    top_letter=base["candidates"][int(logits[ids].argmax())].strip(),
                    margin=float(margin),
                    margin_shift=float(margin - clean_margin),
                    next_state_change=float(
                        (clean["states"][writer_pass].float() - edited["states"][writer_pass].float()).norm()
                    ),
                    original_delta_norm=float(delta.norm()),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--transfer-groups", type=int, default=0, help="Run the pass-8 transfer on fresh paired graphs"
    )
    p.add_argument("--transfer-seed", type=int, default=981)
    args = p.parse_args()
    if args.transfer_groups < 0:
        p.error("Transfer group count must be nonnegative")
    if args.batch < 1:
        p.error("Batch must be positive")
    manifest = json.loads((args.capture / "manifest.json").read_text())
    cases = [
        r
        for r in map(json.loads, (args.capture / "cases.jsonl").read_text().splitlines())
        if r["variant"] == "base"
    ]
    model = load_checkpoint(manifest["commit"], manifest.get("packed_snapshot"))
    tok = AutoTokenizer.from_pretrained(manifest.get("packed_snapshot") or MODEL, revision=manifest["commit"])
    with args.out.open("x", buffering=1) as f:
        records = (
            transfer(model, tok, args.transfer_seed, args.transfer_groups)
            if args.transfer_groups
            else measure(model, tok, cases, args.batch)
        )
        for record in records:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
