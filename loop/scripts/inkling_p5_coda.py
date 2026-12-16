"""D=3 paired development panel. Enumerate K/V and mutable states at two integer slots."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_arithmetic_depth import load_runner
from inkling_depth3_peeling import load_state
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_layout_gate import float32_arithmetic
from inkling_monolithic_relay import ReplayPacket, branch_snapshot, execute
from inkling_operator_milestones import integer_slot
from phase0.analysis.inkling import budget

READERS = (
    "The final integer is",
    "Instead, add 7 to the number stated after the first operation. The resulting integer is",
)
MANIFEST = Path("runs/inkling_chat_pilot/manifest.json")


def cases():
    rows = []
    for n, x in enumerate((113, 127, 143, 159, 171, 187, 203, 219)):
        for side in (0, 1):
            kind = ("same_final", "same_intermediate", "irrelevant", "conflict")[n % 4]
            first, second = "+", "*"
            a, b, tag, v = x, 2, 101, 2
            if side:
                if kind == "same_final":
                    first, second, v = "*", "+", 4
                if kind == "same_intermediate":
                    a, b = x - 2, 4
                if kind == "irrelevant":
                    tag = 103
            mid = a + b if first == "+" else a * b
            written = mid + ((3 if side else -1) if kind == "conflict" else 0)
            final = mid * v if second == "*" else mid + v
            rows.append(
                dict(
                    pair=n,
                    side=side,
                    kind=kind,
                    initial=a,
                    mid=mid,
                    written=written,
                    final=final,
                    application=written * v if second == "*" else written + v,
                    alternate=written + 7,
                    question=f"Ignore reference {tag}. Compute ({a} {first} {b}) {second} {v}. Give the final integer only.",
                )
            )
    return rows


def design(tok):
    rows = cases()
    numbers = sorted({r[k] for r in rows for k in ("mid", "written", "final", "application", "alternate")})
    prefixes = []
    queries = [[], []]
    positions = []
    for r in rows:
        reasoning = f"After the first operation, the number is {r['written']}."
        for k, reader in enumerate(READERS):
            prompt = tok.apply_chat_template(
                [
                    dict(role="user", content=r["question"]),
                    dict(role="assistant", reasoning_content=reasoning, content=reader),
                ],
                tokenize=False,
                continue_final_message=True,
                reasoning_effort="none",
            )
            assert reasoning in prompt
            tokens, ids = integer_slot(tok, prompt, numbers)
            queries[k].append(tokens.tolist())
        a, b = [q[-1] for q in queries]
        cut = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)
        prefixes.append(a[:cut])
        positions.append(max(i for i, t in enumerate(a[:cut]) if t == ids[numbers.index(r["written"])]))
    for q in queries:
        assert len(set(map(len, q))) == 1, list(map(len, q))
    assert len(set(map(len, prefixes))) == 1 and len(set(positions)) == 1
    return dict(
        rows=rows,
        values=numbers,
        ids=ids,
        tokens=queries,
        cut=len(prefixes[0]),
        source=positions[0],
        groups=list(GROUPS) + ["mutable"],
        readers=READERS,
        model=json.loads(MANIFEST.read_text())["commit"],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def tv(d):
    return 50 * d.abs().sum(-1)


def state_bytes(cache, sites):
    def size(v):
        return v.numel() * v.element_size()

    return [
        sum(size(getattr(cache.layers[i], name)) for i in group for name in ("keys", "values"))
        // len(cases())
        for group in sites
    ] + [
        sum(
            size(v)
            for l in cache.layers
            for name in ("conv_states", "recurrent_states")
            for v in getattr(l, name).values()
            if v is not None
        )
        // len(cases())
    ]


def modify(parent, sites, order, mask, *, fields=("keys", "values"), span=None, origin=None):
    c = branch_snapshot(parent)
    origin = parent if origin is None else origin
    for g, group in enumerate(sites):
        for i in group:
            l = c.layers[i]
            src = origin.layers[i]
            if mask & (1 << g):
                for name in fields:
                    x = getattr(src, name)
                    if span is None:
                        setattr(l, name, x[order])
                    else:
                        y = getattr(l, name).clone()
                        y[..., span, :] = x[order, ..., span, :]
                        setattr(l, name, y)
            if mask & 32:
                for name in ("conv_states", "recurrent_states"):
                    setattr(
                        l, name, {k: None if v is None else v[order] for k, v in getattr(src, name).items()}
                    )
    return c


@torch.no_grad()
def capture(model, plan, out):
    token_sets = [torch.tensor(q, device=model.device) for q in plan["tokens"]]
    cut = plan["cut"]
    idx = plan["source"]
    ids = plan["ids"]
    order = [i ^ 1 for i in range(len(plan["rows"]))]
    layout = group_sites(model)
    sites = [layout[g] for g in GROUPS]
    core = model.model.language_model
    # Save only the shared prefix. The sentinel token is outside this snapshot.
    prefix = token_sets[0][:, : cut + 1]
    for t in token_sets:
        assert torch.equal(t[:, cut:], t[:1, cut:].expand_as(t[:, cut:]))
        assert torch.equal(t[:, :cut], prefix[:, :cut])
    act = {}

    def save(_, args):
        if args[0].shape[1] < cut:
            return
        act["resid"] = torch.cat([args[0][:, idx], args[0][:, cut - 1]], 1).float().cpu()

    h = core.layers[18].register_forward_pre_hook(save)
    try:
        packet, _, parity = load_state(model, prefix)
    finally:
        h.remove()
    parent = packet.cache
    if packet.prefix != cut or parity > 0.001:
        raise RuntimeError(f"Prefix parity {parity}")
    coda = sites[-1]
    act["b4"] = (
        torch.cat(
            [getattr(parent.layers[i], k)[:, :, idx].flatten(1) for i in coda for k in ("keys", "values")], 1
        )
        .float()
        .cpu()
    )

    def query(cache):
        return torch.stack([execute(model, ReplayPacket(t, cut, cache)).softmax(-1) for t in token_sets])

    base = query(parent)
    direct = torch.stack([execute(model, t).softmax(-1) for t in token_sets])
    max_parity = float(tv(base - direct).max())
    print("parity", tv(base - direct).tolist(), flush=True)
    donor = base[:, order]
    d = donor - base
    summary = dict(
        prefix_parity=parity,
        query_parity=max_parity,
        parity_by_lane=tv(base - direct).tolist(),
        primary_limit=0.002,
        sensitivity_limit=0.05,
        state_bytes=state_bytes(parent, sites),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        runs={},
    )

    def measure(label, cache):
        torch.cuda.synchronize()
        start = time.monotonic()
        p = query(cache)
        torch.cuda.synchronize()
        delta = p - base
        summary["runs"][label] = dict(
            seconds=time.monotonic() - start,
            top=p.argmax(-1).tolist(),
            candidate_p=p[:, :, ids].tolist(),
            effect=tv(delta).tolist(),
            omitted=tv(p - donor).tolist(),
            dot=(delta * d).sum(-1).tolist(),
            norm_sq=d.square().sum(-1).tolist(),
        )
        if label in ("mask_0", "mask_63", "mask_16", "mask_14", "mask_30", "produced", "restored"):
            act[label] = p.cpu()
        return p

    for m in range(64):
        p = measure(f"mask_{m}", modify(parent, sites, order, m))
        if m == 0 and tv(p - base).max() > 0.001 or m == 63 and tv(p - donor).max() > 0.001:
            raise ValueError("Closure failed")
        if m % 8 == 7:
            (out / "partial.json").write_text(json.dumps(summary, allow_nan=False))
            print("masks", m + 1, flush=True)

    # Swap the last core layer output before B4 processes any prefix position.
    # Earlier inputs, B1/B2 block history, core K/V and the query remain factual.
    def swap_last(_, args, result):
        y = result.clone()
        y[:, :cut] = result[order, :cut]
        return y

    calls = []

    def gate(mod, args, result):
        calls.append(1)
        if len(calls) == 3:
            return swap_last(mod, args, result)

    h = core.layers[17].register_forward_hook(gate)
    try:
        # load_state performs another pass for parity. Patch only the prefix run.
        changed, _, _ = load_state(model, prefix)
    finally:
        h.remove()
    assert len(calls) == 6
    altered = changed.cache
    ident = list(range(len(order)))
    measure("produced", altered)
    measure("restored", modify(altered, sites, ident, 16, origin=parent))
    measure("reinstalled", modify(parent, sites, ident, 16, origin=altered))
    measure("both_restored", modify(altered, sites, ident, 48, origin=parent))
    for group in (0, 14, 46):
        init = modify(parent, sites, order, group)
        for label, fields, span, selected in [
            ("key", ("keys",), None, coda),
            ("value", ("values",), None, coda),
            ("literal", ("keys", "values"), slice(idx, idx + 1), coda),
            ("tail", ("keys", "values"), slice(idx + 1, cut), coda),
            ("before", ("keys", "values"), slice(0, idx), coda),
            *[(str(i), ("keys", "values"), None, [i]) for i in coda],
        ]:
            measure(
                f"core{group}_{label}",
                modify(init, sites[:-1] + [selected], order, 16, fields=fields, span=span),
            )
    # A simple linear readout of written value, fit on other operand pairs only.
    # Compute orthogonal donor displacement in the unnormalized value coordinates.
    vals = [parent.layers[i].values[:, :, idx] for i in coda]
    V = torch.cat([v.flatten(1) for v in vals], dim=1).double()
    target = torch.tensor([r["written"] for r in plan["rows"]], device=V.device, dtype=V.dtype)
    residual = []
    probe = []
    for i in range(len(order)):
        keep = [j for j in range(len(order)) if j // 2 != i // 2]
        X = V[keep] - V[keep].mean(0)
        y = target[keep] - target[keep].mean()
        gram = X @ X.T
        w = X.T @ torch.linalg.solve(gram + torch.eye(len(y), device=V.device) * gram.diag().mean() * 0.01, y)
        diff = V[order[i]] - V[i]
        null = diff - w * ((diff @ w) / (w @ w))
        residual.append(null)
        probe.append(w)
    null = torch.stack(residual)
    weights = torch.stack(probe)
    rand = torch.randn(
        V.shape, device=V.device, dtype=V.dtype, generator=torch.Generator(device=V.device).manual_seed(721)
    )
    rand *= null.norm(dim=1, keepdim=True) / rand.norm(dim=1, keepdim=True)
    for label, direction in [("value_null", null), ("value_random", rand)]:
        c = branch_snapshot(parent)
        for j, chunk in zip(coda, (V + direction).split([v[0].numel() for v in vals], dim=1), strict=True):
            c.layers[j].values = parent.layers[j].values.clone()
            c.layers[j].values[:, :, idx] = chunk.reshape_as(parent.layers[j].values[:, :, idx]).to(vals[0])
        actual = torch.cat([c.layers[j].values[:, :, idx].flatten(1) for j in coda], dim=1).double() - V
        measure(label, c)
        summary["runs"][label]["readback_delta"] = (actual * weights).sum(1).tolist()
    act["literal_values"] = V.float().cpu()
    act["probe"] = weights.float().cpu()
    summary["parent_drift"] = float(tv(query(parent) - base).max())
    print("completed", summary["parent_drift"], flush=True)
    torch.save(act, out / "activations.pt")
    (out / "capture.json").write_text(json.dumps(summary, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["plan", "run"])
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plan_file = args.out / "design.json"
    tok = AutoTokenizer.from_pretrained(json.loads(MANIFEST.read_text())["packed_snapshot"])
    plan = design(tok)
    if args.mode == "plan":
        print(plan["cut"], plan["source"], list(map(lambda x: len(x[0]), plan["tokens"])))
        with plan_file.open("x") as f:
            json.dump(plan, f, indent=2)
        return
    assert json.loads(plan_file.read_text()) == json.loads(json.dumps(plan))
    assert not (args.out / "capture.json").exists()
    model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    with budget(model, 3):
        capture(model, plan, args.out)


if __name__ == "__main__":
    main()
