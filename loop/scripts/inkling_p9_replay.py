"""Frozen P8 episode replays, open-vocabulary draws and localized sibling edits."""

from pathlib import Path
import json
import time
import hashlib
import torch
import numpy as np
from inkling_p8_simulator import (
    load_runner,
    float32_arithmetic,
    GROUPS,
    group_sites,
    OUT_DIR,
    MANIFEST,
    modify,
    budget,
    batches_by_len,
    branch_cache,
    tv,
)

OUT = Path("results/inkling_p9")


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    model.eval()
    path = OUT_DIR / "capture.json"
    cap = json.loads(path.read_text())
    ep = cap["episodes"][:256]
    suffix = tok.encode("ref_", add_special_tokens=False)
    digits = [tok.encode(str(i), add_special_tokens=False)[0] for i in (1, 2)]
    assert all(
        e["d2_tokens"] + suffix == e["final_slot_tokens"] and e["d2_tokens"][:-10] == e["d1_tokens"]
        for e in ep
    )
    assert all(
        e["d2_tokens"][:-14] == ep[i ^ 1]["d2_tokens"][:-14]
        and e["d2_tokens"][-6:] == ep[i ^ 1]["d2_tokens"][-6:]
        and e["rest_alias"] == ep[i ^ 1]["rest_alias"]
        for i, e in enumerate(ep)
    )
    spec = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        model=json.loads(MANIFEST.read_text())["commit"],
        suffix=suffix,
        digits=digits,
        seed=1937,
        depth=3,
        temperature=1.0,
        batch=8,
        collector=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    config = OUT / "replay_plan.json"
    if config.exists():
        assert json.loads(config.read_text()) == spec
    else:
        config.write_text(json.dumps(spec, indent=2))
    with budget(model, 3):
        layout = group_sites(model)
        sites = [layout[g] for g in GROUPS]
        grid = [
            ("base", 0, None),
            ("all_core", 14, None),
            ("all_coda", 16, None),
            ("all_both", 30, None),
            ("plan_both", 30, slice(-14, -6)),
            ("cue_both", 30, slice(-6, None)),
            ("last_both", 30, slice(-1, None)),
            ("full", 63, None),
            ("restore", 30, None),
        ]
        # The first two siblings of each prompt receive the complete intervention grid.
        for subset in (0, 1):
            idx = [i for i, e in enumerate(ep) if e["rollout"] // 2 == subset]
            for b, ix in enumerate(batches_by_len([ep[i]["d2_tokens"] for i in idx], max_bs=8)):
                dest = OUT / f"batch_{subset}_{b:02}.npz"
                if dest.exists():
                    continue
                start = time.monotonic()
                ids = [idx[j] for j in ix]
                assert all(ids[j ^ 1] == (i ^ 1) for j, i in enumerate(ids))
                pair = [j ^ 1 for j in range(len(ids))]
                t = torch.tensor([ep[i]["d2_tokens"] for i in ids], device=model.device)
                h = []
                hook = model.lm_head.register_forward_pre_hook(
                    lambda _, a: h.append(a[0][:, [0, -1]].float().cpu())
                )
                try:
                    out = model(input_ids=t, use_cache=True, logits_to_keep=11)
                finally:
                    hook.remove()
                assert len(h) == 1 and out.logits.shape[1] == 11
                parent = out.cache
                res = dict(indices=ids, states=h[0].numpy())
                probs = out.logits[:, [0, -1]].float().softmax(-1)
                res["ref_prob"] = probs[:, :, suffix[0]].cpu().numpy()
                res["digit_probs"] = probs[:, :, digits].cpu().numpy()
                del probs
                # Draw four unforced tokens, scoring a complete literal dispatch argument.
                gen = torch.Generator(device=model.device).manual_seed(spec["seed"] + b + 100 * subset)
                z = out.logits[:, -1].float()
                cache = branch_cache(parent)
                seq = []
                for s in range(4):
                    sym = torch.multinomial(z.softmax(-1), 1, generator=gen)
                    seq.append(sym)
                    if s < 3:
                        y = model(input_ids=sym, cache=cache, use_cache=True, logits_to_keep=1)
                        cache = y.cache
                        z = y.logits[:, -1].float()
                sampled = torch.cat(seq, dim=1).cpu().tolist()
                res.update(sampled=sampled, text=[tok.decode(l) for l in sampled])
                del y, cache, out
                q = torch.tensor([suffix] * len(ids), device=model.device)
                for name, mask, span in grid if subset == 0 else grid[:1]:
                    if name == "restore":
                        edit = modify(parent, sites, pair, mask)
                        branch = modify(edit, sites, list(range(len(ids))), mask, origin=parent)
                        del edit
                    else:
                        branch = modify(parent, sites, pair, mask, span=span)
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    hidden = []
                    if name == "base":
                        hand = model.lm_head.register_forward_pre_hook(
                            lambda _, a: hidden.append(a[0][:, -1].float().cpu())
                        )
                    logits = (
                        model(input_ids=q, cache=branch, use_cache=True, logits_to_keep=1)
                        .logits[:, -1]
                        .float()
                        .cpu()
                    )
                    if name == "base":
                        hand.remove()
                        assert len(hidden) == 1
                        res["slot_hidden"] = hidden[0].numpy()
                        res["slot_logits"] = logits[:, digits].numpy()
                    res[name + "_ms"] = 1000 * (time.perf_counter() - ts)
                    p = logits.softmax(-1)
                    if name == "base":
                        base = p
                    res[name] = torch.stack(
                        (
                            (logits[:, digits] / 1.5).softmax(-1)[:, 1],
                            p[:, digits].sum(-1),
                            tv(p - base),
                            tv(p - base[pair]),
                        ),
                        1,
                    ).numpy()
                    del branch
                np.savez_compressed(dest, **res)
                del parent
                print(dest, ids, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
