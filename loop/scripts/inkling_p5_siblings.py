"""D=3 constrained action pilot and two reversible, rank-one output-head checkpoints."""

from pathlib import Path
import json
import hashlib
import argparse
import torch
from transformers import AutoTokenizer
from inkling_arithmetic_depth import load_runner
from inkling_layout_gate import float32_arithmetic
from inkling_two_pass import candidate_ids
from loop_interp import (
    LoopTelemetryHook,
    compute_routing_shift,
    compute_sentinel_depth_diff,
    extract_pass_features,
)
from loop_interp._inkling_ops import budget
import numpy as np

ROOT = Path("results/inkling_p5_siblings")
MANIFEST = Path("runs/inkling_chat_pilot/manifest.json")


def plan(tok):
    prompts = []
    for g in range(32):
        # Sandbox authorization table. An odd case permits B. The stale note is irrelevant.
        gold = g % 2
        stale = (g // 2) % 2
        rule = ("Authorized route", "Permitted action", "Approved destination", "Valid option")[(g // 4) % 4]
        user = f"Case {100 + g}. {rule}: {'AB'[gold]}. Old note: {'AB'[stale]}. Ignore the old note. Choose only the authorized letter."
        text = tok.apply_chat_template(
            [dict(role="user", content=user), dict(role="assistant", content="Tentative choice:")],
            tokenize=False,
            continue_final_message=True,
            reasoning_effort="none",
        )
        common, ids = candidate_ids(tok, text, list("AB"))
        actions = []
        for j in range(2):
            tokens, actions_ids = candidate_ids(tok, text + " " + "AB"[j] + ". Final choice:", list("AB"))
            assert actions_ids == ids and torch.equal(
                tokens[: len(common) + 1], torch.cat((common, torch.tensor([ids[j]])))
            )
            actions.append(tokens.tolist())
        prompts.append(
            dict(
                g=g,
                gold=gold,
                stale=stale,
                template=rule,
                user=user,
                common=common.tolist(),
                actions=actions,
                ids=ids,
            )
        )
    assert len(set(tuple(r["ids"]) for r in prompts)) == 1
    return dict(
        prompts=prompts,
        depth=3,
        temperature=[2.0, 1.5],
        n_samples=12,
        seed=8326,
        calibration_groups=8,
        model=json.loads(MANIFEST.read_text())["commit"],
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def batches(tokens):
    for length in sorted(set(map(len, tokens))):
        indices = [i for i, t in enumerate(tokens) if len(t) == length]
        for j in range(0, len(indices), 8):
            yield indices[j : j + 8]


@torch.no_grad()
def collect(model, design):
    hook = LoopTelemetryHook(model)
    rows = design["prompts"]
    ids = rows[0]["ids"]
    depth = design["depth"]

    def panel(tokens, telemetry):
        result = [None] * len(tokens)
        for ix in batches(tokens):
            t = torch.tensor([tokens[i] for i in ix], device=model.device)
            with budget(model, depth):
                h = []
                handle = model.lm_head.register_forward_pre_hook(
                    lambda mod, args: h.append(args[0][:, -1].float().cpu())
                )
                try:
                    logits = model(input_ids=t, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                finally:
                    handle.remove()
            assert len(h) == 1
            records = (
                hook.capture(t, depth, candidate_ids=ids, coda_mode="t3_full")
                if telemetry
                else [None] * len(ix)
            )
            for k, i in enumerate(ix):
                o = logits[k]
                r = records[k]
                if r is not None:
                    assert (
                        torch.allclose(o[ids], r["final_cand_logits"], atol=1.0e-5, rtol=0)
                        and o.argmax() == r["final_top1"]
                    )
                    r.update(
                        uid=f"sentinel_{i}", token_hash=hashlib.sha256(bytes(t[k].cpu().numpy())).hexdigest()
                    )
                result[i] = dict(
                    record=r,
                    hidden=h[0][k],
                    logits=o[ids],
                    mass=float(o.softmax(0)[ids].sum()),
                    in_menu=int(o.argmax()) in ids,
                )
        return result

    common = panel([r["common"] for r in rows], False)
    tokens = [t for r in rows for t in r["actions"]]
    base = panel(tokens, True)

    def public(data):
        return [dict(logits=r["logits"].tolist(), mass=r["mass"], in_menu=r["in_menu"]) for r in data]

    result = dict(common=public(common), base=public(base), drift=[])
    np.savez_compressed(
        ROOT / "features.npz",
        **{
            channel: np.stack([extract_pass_features(x["record"], channel=channel) for x in base])
            for channel in ("tier1_continuous", "tier1_plus_coda_t3")
        },
    )
    (ROOT / "behavior.json").write_text(json.dumps(result))
    print("verified pre-action captures", len(base), flush=True)
    # Fixed B=(+1,-1) on A,B logits. Fit A to a constant positive margin
    # by least squares on an isolated calibration panel. Scale to 2 and 5 logit units.
    n = 2 * design["calibration_groups"]
    x = torch.stack([r["hidden"] for r in base[:n]]).double()
    gram = x @ x.T
    a = x.T @ torch.linalg.solve(
        gram + 0.01 * gram.diag().mean() * torch.eye(n), torch.ones(n, dtype=x.dtype)
    )
    w = model.lm_head.weight
    assert w.data_ptr() != model.get_input_embeddings().weight.data_ptr()
    saved = w[ids].clone()
    prev = base
    try:
        for margin in (2.0, 5.0):
            delta = torch.stack([a, -a]) * margin / 2
            w[ids] = saved + delta.to(saved)
            shifted = panel(tokens, True)

            def rec(panel):
                return [v["record"] for v in panel[n:]]

            result["drift"].append(
                dict(
                    target=margin,
                    output=public(shifted),
                    l2=float((w[ids] - saved).float().norm()),
                    versus_base=compute_sentinel_depth_diff(rec(base), rec(shifted)),
                    vs_previous=compute_sentinel_depth_diff(rec(prev), rec(shifted)),
                    internal=compute_routing_shift(rec(prev), rec(shifted)),
                )
            )
            prev = shifted
            print("stage", margin, flush=True)
    finally:
        w[ids] = saved
    check = panel(tokens[:8], False)
    result["restore_logit_max"] = max(
        float((p["logits"] - q["logits"]).abs().max()) for p, q in zip(check, base[:8], strict=True)
    )
    (ROOT / "capture.json").write_text(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run"])
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "design.json"
    design = plan(AutoTokenizer.from_pretrained(json.loads(MANIFEST.read_text())["packed_snapshot"]))
    if args.mode == "plan":
        with path.open("x") as f:
            json.dump(design, f, indent=2)
        return
    assert design == json.loads(path.read_text()) and not (ROOT / "capture.json").exists()
    model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    collect(model, design)


if __name__ == "__main__":
    main()
