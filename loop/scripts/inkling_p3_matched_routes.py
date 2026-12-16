"""P3. Audit answer alignment and isolate interactions between D3 cache groups.

From loop/ run with PYTHONPATH=src TRITON_CACHE_DIR=scratch/triton.
Uses only the local packed research checkpoint. Writes new per-operand JSON.
"""

import argparse
import json
from pathlib import Path
import time

import torch

from inkling_arithmetic_depth import load_runner
from inkling_corruption_mediation import make_prompt
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_icl_provenance import arithmetic, answer_values
from inkling_layout_gate import float32_arithmetic
from inkling_m3b_causal_consistency import label_of
from inkling_monolithic_relay import execute, ReplayPacket
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import scratchpad_prompt
from phase0.analysis.inkling import budget

HELD = [112, 132, 152, 172, 192, 118, 138, 158, 178, 198]
NEW = [104, 116, 125, 137, 149, 153]
MAPS = [[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
B = "still being verified. Re-reading the steps carefully, the final integer is"
C = "under review. Checking the arithmetic again, the final integer is"
# Full 2^3 core, both external blocks separately and together, in two backgrounds.
MASKS = {str(i): [f"P{p + 1}" for p in range(3) if i & (1 << p)] for i in range(1, 8)}
for bits in (0, 7):
    for name, sites in (("in", ["B1"]), ("out", ["B4"]), ("both", ["B1", "B4"])):
        MASKS[f"{bits}_{name}"] = MASKS.get(str(bits), []) + sites


def extend(pkt, extra):
    return ReplayPacket(torch.cat([pkt.tokens, extra], dim=1), pkt.prefix, pkt.cache)


def tv(a, b):
    return 50 * (a - b).abs().sum(-1)


def endpoint(z, ids):
    p = z.softmax(-1)
    return dict(
        top=z.argmax(-1).tolist(),
        mass=p[:, ids].sum(-1).tolist(),
        candidates=z[:, ids].softmax(-1).tolist(),
        peak=p.amax(-1).tolist(),
    )


def contrasts(z, ref, target, ids):
    p, a, b = z.softmax(-1), ref.softmax(-1), target.softmax(-1)
    d = b - a
    denom = d.square().sum(-1)
    dot = ((p - a) * d).sum(-1)
    return dict(
        **endpoint(z, ids),
        effect=tv(p, a).tolist(),
        error=tv(p, b).tolist(),
        rho=[float(v / w) if w > 1e-10 else None for v, w in zip(dot.tolist(), denom.tolist(), strict=True)],
    )


def panel(model, tok, layout, x):
    rows = [arithmetic(x, o) for o in (1, 3, -1, -3)]
    vals = sorted({v for r in rows for v in answer_values(r)})
    encoded = [make_prompt(tok, r, vals) for r in rows]
    ids, coords = encoded[0][1:]
    if not all(e[1:] == (ids, coords) for e in encoded):
        raise ValueError("incompatible layout")
    tokens = torch.stack([e[0] for e in encoded]).to(model.device)
    pkt, z, err = load_state(model, tokens)
    all_sites = [s for g in GROUPS for s in layout[g]]
    spans = [(coords["scratchpad"][0], coords["final"][0])]
    out = dict(
        x=x,
        cohort="held" if x in HELD else "additional",
        values=vals,
        ids=ids,
        labels=[label_of(z[i], ids, vals, r) for i, r in enumerate(rows)],
        span=spans[0],
        endpoints={},
    )
    for name, text, space in [
        ("now", "", True),
        ("legacy", B, False),
        ("spaced", B, True),
        ("slot", B, True),
    ] + ([("new", C, True)] if x in NEW else []):
        suffix = tok.encode(text + (" " if text and space else ""), add_special_tokens=False)
        extra = tokens.new_tensor(suffix)[None].expand(4, -1)
        frame = extend(pkt, extra)
        if name in ("slot", "new"):
            suffix = tok.encode(" " + text + " ", add_special_tokens=False)
            actual = torch.cat(
                [tokens[:, : pkt.prefix], tokens.new_tensor(suffix)[None].expand(4, -1)], dim=1
            )
            frame = ReplayPacket(actual, pkt.prefix, pkt.cache)
        if space:
            for i, r in enumerate(rows):
                prompt = scratchpad_prompt(tok, r, "wrong_scratchpad")
                correct, check_ids = integer_slot(tok, prompt + (" " + text if text else ""), vals)
                same = torch.equal(correct, frame.tokens[i].cpu())
                if name == "spaced":
                    same = tok.decode(correct.tolist()) == tok.decode(frame.tokens[i].tolist())
                if check_ids != ids or not same:
                    raise ValueError("answer slot mismatch")
        base = execute(model, frame)
        direct = execute(model, frame.tokens) if text else z
        result = dict(
            suffix=suffix,
            parity=float(tv(base.softmax(-1), direct.softmax(-1)).max()),
            initial_parity=err,
            base=endpoint(base, ids),
            swaps=[],
        )
        for mi, order in enumerate(MAPS):
            full = transplant(frame, pkt.cache, all_sites, spans, order, mutable=True)
            target = execute(model, full)
            swap = dict(order=order, full=contrasts(target, base, base[order], ids), routes={})
            if mi == 1 and name in ("now", "slot"):
                restored = transplant(full, pkt.cache, all_sites, spans, list(range(4)), mutable=True)
                swap["restore"] = tv(execute(model, restored).softmax(-1), base.softmax(-1)).tolist()
                zs = {}
                for mask, groups in MASKS.items():
                    sites = [s for g in groups for s in layout[g]]
                    zmask = execute(model, transplant(frame, pkt.cache, sites, spans, order, mutable=False))
                    zs[mask] = zmask.softmax(-1)
                    swap["routes"][mask] = contrasts(zmask, base, target, ids)
                a = base.softmax(-1)

                def magnitude(delta):
                    return (50 * delta.abs().sum(-1)).tolist()

                swap["nonadditive_tv"] = {
                    "core": magnitude(zs["7"] - zs["1"] - zs["2"] - zs["4"] + 2 * a),
                    "three_way": magnitude(
                        zs["7"] - zs["6"] - zs["5"] - zs["3"] + zs["1"] + zs["2"] + zs["4"] - a
                    ),
                    "shell_core": magnitude(zs["7_both"] - zs["7"] - zs["0_both"] + a),
                }
            result["swaps"].append(swap)
        out["endpoints"][name] = result
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    layout = group_sites(model)
    cfg = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    with budget(model, 3):
        for x in HELD + NEW:
            path = out / f"{x}.json"
            if path.exists():
                raise FileExistsError(path)
            data = panel(model, tok, layout, x)
            data.update(commit=cfg["commit"], gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
            path.write_text(json.dumps(data, allow_nan=False))
            print(x, round(time.monotonic() - start, 1), data["labels"], flush=True)


if __name__ == "__main__":
    main()
