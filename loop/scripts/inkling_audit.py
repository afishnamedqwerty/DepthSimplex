"""Run from phase0. See README for the local and checkpoint-backed entry points."""
import argparse
import json
from pathlib import Path

import torch
import transformers

from phase0.analysis.inkling import DEPTHS, MODEL, agreement, budget, candidate_scores, cases, head, load_checkpoint, route_readouts, trace


def encode_case(tok, case):
    # Bare completion measures the immediate symbol decision without a chat-template reasoning preamble.
    prompt = case.get("model_prompt", case["prompt"])
    prefix = tok.encode(prompt, add_special_tokens=False)
    ids = []
    for word in case["candidates"]:
        extended = tok.encode(prompt + word, add_special_tokens=False)
        if extended[:-1] != prefix:
            raise ValueError(f"Candidate {word!r} must add one token without retokenizing the prefix")
        ids.append(extended[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate token IDs collide")
    return torch.tensor([prefix]), ids


def row(case, depth, lens, logits, reference, ids):
    result = dict(group=case["group"], task=case["task"], variant=case["variant"],
                  depth=depth, lens=lens, **agreement(logits, reference), **candidate_scores(logits, ids))
    idx = int(logits[ids].argmax())
    if case["task"] == "lookup":
        word = case["candidates"][idx].strip()
        result.update(choice=word, correct=word == case["target"], matching_hops=[
                          hop for hop, node in enumerate(case["route"]) if node == word],
                      unrestricted_correct=int(logits.argmax()) == ids[ord(case["target"]) - ord("A")])
        result["target_nll_nats"] = float(-logits.log_softmax(-1)[ids[ord(case["target"])-ord("A")]])
    else:
        target = torch.tensor(case["target"])
        result["target_nll_nats"] = float(-target @ logits.log_softmax(-1)[ids])
        result["conditional_excess_nll"] = float(target @ (target.log() - logits[ids].log_softmax(-1)))
    return result


@torch.no_grad()
def collect(model, tok, batch, out, rollout_tokens, patch_pass):
    model.requires_grad_(False)
    traces = []
    for case in batch:
        tokens, ids = encode_case(tok, case)
        tokens = tokens.to(model.device)
        contextual_coda = hasattr(model.model.language_model, "final_input")
        teacher = trace(model, tokens, max(DEPTHS), coda_depths=DEPTHS if contextual_coda else ())
        coda_logits = teacher.pop("coda_logits", {})
        records = []
        swapped = {}
        for depth in DEPTHS:
            if depth == max(DEPTHS):
                logits = teacher["logits"]
            elif depth == min(DEPTHS) or not coda_logits:
                current = trace(model, tokens, depth)
                torch.testing.assert_close(current["states"], teacher["states"][:depth], atol=0, rtol=0)
                logits = current["logits"]
                if coda_logits:
                    torch.testing.assert_close(logits, coda_logits[depth], atol=0, rtol=0)
            else:
                logits = coda_logits[depth]
            records.append(row(case, depth, "coda", logits, teacher["logits"], ids))
            for i, state in enumerate(teacher["states"][depth-1]):
                raw = head(model, state[None])[0].cpu()
                records.append(row(case, depth, f"raw_block{i+2}", raw, teacher["logits"], ids))
            if rollout_tokens:
                with budget(model, depth):
                    # The first greedy token was already computed from this prefix at this budget.
                    first = logits.argmax().reshape(1, 1).to(tokens.device)
                    start = torch.cat((tokens, first), 1)
                    eos = model.generation_config.eos_token_id
                    stops = eos if isinstance(eos, list) else [eos]
                    if rollout_tokens == 1 or int(first.item()) in stops:
                        output = start
                    else:
                        output = model.generate(start, do_sample=False, use_cache=False,
                                                max_new_tokens=rollout_tokens-1)
                generated = output[0, tokens.shape[1]:].tolist()
                records.append(dict(depth=depth, lens="greedy_rollout", token_ids=generated,
                                    text=tok.decode(generated), task=case["task"], variant=case["variant"],
                                    group=case["group"]))
        # Compare an actual inserted tensor with an untouched replay before testing donors.
        if case["task"] == "lookup" and case["variant"] == "base":
            base_tokens, base_trace = tokens, teacher
            null = trace(model, tokens, 10, (patch_pass, 3, teacher["states"][patch_pass-1, 1]))
            for key in teacher:
                torch.testing.assert_close(null[key], teacher[key], rtol=0, atol=0)
        elif case["task"] == "lookup":
            edited = trace(model, base_tokens, 10, (patch_pass, 3, teacher["states"][patch_pass-1, 1]))
            swapped = dict(swapped_states=edited["states"], writer_pass=patch_pass)
            records.append(dict(lens="block3_swap_into_base", donor=case["variant"], group=case["group"],
                                writer_pass=patch_pass, **candidate_scores(edited["logits"], ids),
                                delta_state_l2=(edited["states"].float() - base_trace["states"].float()
                                                ).norm(dim=-1).tolist(),
                                delta_candidate_logits=(edited["logits"][ids] - base_trace["logits"][ids]).tolist()))
        traces.append(dict(case=case, token_ids=tokens[0].cpu(), candidate_ids=ids,
                           **{key: value for key, value in teacher.items() if key != "logits"}, **swapped))
        with (out / "scores.jsonl").open("a") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
    return traces


def evaluate(traces, model, out):
    """Fit a low-rank affine tuned lens per block on pass 3, then test transfer to each budget."""
    from torch import nn
    from sklearn.linear_model import Ridge
    import numpy as np
    from scipy.special import softmax

    device = model.lm_head.weight.device

    def teacher_logit(state):
        return model.logit_softcap(model.lm_head(state.to(model.lm_head.weight)).float())

    train = [r for r in traces if r["case"]["group"] % 4 != 0]
    test = [r for r in traces if r["case"]["group"] % 4 == 0]
    with (out / "route_readout.jsonl").open("w") as f:
        for record in route_readouts(traces):
            f.write(json.dumps(record) + "\n")
    model.requires_grad_(False)
    for b in range(2):
        dim = train[0]["states"].shape[-1]
        rank = min(16, dim)
        affine = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim)).to(device)
        nn.init.zeros_(affine[-1].weight)
        nn.init.zeros_(affine[-1].bias)
        opt = torch.optim.AdamW(affine.parameters(), lr=0.001)
        for _ in range(3):
            for r in train:
                x = r["states"][2, b].to(device).float()
                pred = head(model, x + affine(x))
                target = teacher_logit(r["final"]).softmax(-1)
                loss = torch.nn.functional.kl_div(pred.log_softmax(-1), target, reduction="sum")
                opt.zero_grad()
                loss.backward()
                opt.step()
        mess = [r for r in train if r["case"]["task"] == "mess3"]
        y = np.log([r["case"]["belief"] for r in mess])
        y -= y.mean(axis=1, keepdims=True)
        for depth in DEPTHS:
            with (out / "heldout.jsonl").open("a") as f, torch.no_grad():
                for r in test:
                    x = r["states"][depth-1, b].to(device).float()
                    scores = row(r["case"], depth, f"tuned_b{b+2}_fit3", head(model, x + affine(x)).cpu(),
                                 teacher_logit(r["final"]).cpu(), r["candidate_ids"])
                    f.write(json.dumps(scores) + "\n")
            for fit_depth in sorted({3, depth}):
                X = np.stack([r["states"][fit_depth-1, b].float().numpy() for r in mess])
                probe = Ridge(alpha=1.0).fit(X, y)
                with (out / "beliefs.jsonl").open("a") as f:
                    for r in test:
                        if r["case"]["task"] != "mess3":
                            continue
                        x = r["states"][depth-1, b].float().numpy()
                        estimate = softmax(probe.predict(x[None])[0])
                        true = np.array(r["case"]["belief"])
                        f.write(json.dumps(dict(group=r["case"]["group"], block=b+2, fit_depth=fit_depth,
                                                depth=depth, belief=true.tolist(), estimate=estimate.tolist(),
                                                kl=float(true @ (np.log(true)-np.log(estimate.clip(1e-30)))))) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--lookup-format", choices=("bare", "chat"), default="bare")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hops", type=int, default=4, choices=range(2, 14))
    p.add_argument("--revision", default="main")
    p.add_argument("--packed-snapshot", type=Path, help="Path to the official HF snapshot for on-demand BF16 expert decoding")
    p.add_argument("--rollout-tokens", type=int, default=8)
    p.add_argument("--rollout-groups", type=int, help="Generate continuations for the first N groups (default all)")
    p.add_argument("--patch-pass", type=int, default=5, choices=range(1, 10))
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.groups < 4 or args.rollout_tokens < 0 or (args.rollout_groups is not None and not 0 <= args.rollout_groups <= args.groups):
        p.error("Need >=4 independent groups and nonnegative rollout length")
    torch.manual_seed(args.seed)
    batch = list(cases(args.groups, args.seed, args.hops))
    if not args.prepare_only or args.lookup_format == "chat":
        from transformers import AutoTokenizer
        from huggingface_hub import snapshot_download
        snapshot = args.packed_snapshot or Path(snapshot_download(MODEL, revision=args.revision, allow_patterns=["config.json"]))
        revision = snapshot.name if snapshot.parent.name == "snapshots" else args.revision
        tok = AutoTokenizer.from_pretrained(args.packed_snapshot or MODEL, revision=revision)
        if args.lookup_format == "chat":
            for case in batch:
                if case["task"] == "lookup":
                    messages = [{"role": "user", "content": case["prompt"]},
                                {"role": "assistant", "content": "The final letter is"}]
                    case["model_prompt"] = tok.apply_chat_template(messages, tokenize=False,
                        continue_final_message=True, reasoning_effort="none")
        if not args.prepare_only:
            model = load_checkpoint(revision, args.packed_snapshot)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(model=MODEL, revision=args.revision, seed=args.seed, hops=args.hops, groups=args.groups,
                    training_depth={d: ("post_training" if d == 3 else "midtraining_only" if d <= 5
                                        else "extrapolation") for d in DEPTHS},
                    budgets=DEPTHS, torch=torch.__version__, transformers=transformers.__version__,
                    lookup_format=args.lookup_format, rollout_tokens=args.rollout_tokens, rollout_groups=args.rollout_groups,
                    patch_pass=args.patch_pass, status="cases_only")
    manifest = args.out / "manifest.json"
    (args.out / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in batch))
    manifest.write_text(json.dumps(metadata, indent=2))
    if args.prepare_only:
        return
    metadata.update(commit=revision, status="capturing",
                    packed_snapshot=str(args.packed_snapshot.resolve()) if args.packed_snapshot else None)
    manifest.write_text(json.dumps(metadata, indent=2))
    for group in range(args.groups):
        do_rollout = args.rollout_groups is None or group < args.rollout_groups
        traces = collect(model, tok, batch[4*group:4*group+4], args.out,
                         args.rollout_tokens if do_rollout else 0, args.patch_pass)
        torch.save(traces, args.out / f"group_{group}.pt")
    all_traces = [r for g in range(args.groups) for r in torch.load(args.out / f"group_{g}.pt")]
    evaluate(all_traces, model, args.out)
    manifest.write_text(json.dumps(dict(metadata, status="complete"), indent=2))


if __name__ == "__main__":
    main()
