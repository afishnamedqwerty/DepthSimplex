"""Cross a writer-belief edit with independently controlled earlier-observation cache reads."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_cue_mattr import extract, fork_cache
from inkling_mode_bit import write
from inkling_reassess_clean import load_inputs
from inkling_belief_transport import replace_writes
from inkling_transition import probe, simplex
from inkling_transition_cases import MESS3, semantic_follow
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget
from phase0.processes.filter import run_filter

PACK = 6
NATURAL = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (1, 1))


def cache_layers(cfg, pass_index):
    width = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    start = cfg.num_hidden_layers + (pass_index - 2) * width
    return tuple(range(start, start + width))


def positions(row):
    size = len(row["tokens"])
    expected = [row["ids"]["ABC".index(h)] for h in row["history"]]
    assert row["tokens"][-4:].tolist() == expected
    return range(size - 4, size - 1)


def columns(cache, row, layers):
    size = len(row["tokens"])
    cols = list(positions(row))
    return {
        (i, field): getattr(cache.layers[i], field)[:, :, [extract(cache.layers[i], p, size) for p in cols]]
        for i in layers
        for field in ("keys", "values")
    }


def flatten(bank):
    return torch.cat([v.float().flatten(1) for v in bank.values()], 1)


def overwrite(cache, row, layers, donor, field=None):
    """Restore earlier columns only. Positions are relative to the cache's current end."""
    prefix_length = len(row["tokens"])
    for i in layers:
        layer = cache.layers[i]
        for name in ("keys", "values"):
            if field is not None and name != field:
                continue
            values = getattr(layer, name)
            # The cache includes the new observation after the first continuation.
            total = layer.get_seq_length()
            index = torch.tensor([extract(layer, p, total) for p in positions(row)], device=values.device)
            source = donor[i, name].to(values)
            setattr(layer, name, values.index_copy(2, index, source))
            assert source.shape[-2] == 3 and total >= prefix_length
            torch.testing.assert_close(getattr(layer, name).index_select(2, index), source, rtol=0, atol=0)


def exact_context(row):
    x = np.array([["ABC".index(h) for h in row["history"][:3]]])
    symbols = F.one_hot(torch.from_numpy(x[0]), 3).float().flatten()
    q = torch.tensor(run_filter(MESS3, x)["b"][0, -1]).float()
    return torch.cat((q, symbols))


def scored(z, ids):
    return dict(
        native=z[..., ids].softmax(-1).cpu(),
        mass=z.softmax(-1)[..., ids].sum(-1).cpu(),
        greedy=z.argmax(-1).cpu(),
    )


def observations(rows, counts, device):
    first = torch.tensor([j for row in rows for j in row["ids"]], device=device)[:, None]
    second = torch.tensor([row["ids"][1] for row in rows], device=device).repeat_interleave(3)[:, None]
    return first.repeat(counts, 1), second.repeat(counts, 1)


@torch.no_grad()
def clean_sweep(model, rows, layers, verify):
    records = []
    names = sorted(rows)
    for offset in range(0, len(names), 8):
        batch = [rows[h] for h in names[offset : offset + 8]]
        n = len(batch)
        tokens = torch.stack([r["tokens"] for r in batch])
        start, initial, cache = read_forward(model, tokens, use_cache=True)
        bank = flatten(columns(cache, batch[0], layers)).cpu()
        branched = fork_cache(cache, torch.arange(n).repeat_interleave(3), model.device)
        first, second = observations(batch, 1, model.device)
        a, p, carry = read_forward(model, first, cache=branched, use_cache=True)
        b, q, _ = read_forward(model, second, cache=carry, use_cache=True)
        h = torch.stack((a[:, -2:].flatten(1), b[:, -2:].flatten(1)), 1).unflatten(0, (n, 3)).float().cpu()
        p, q = (z.unflatten(0, (n, 3)) for z in (p, q))
        for j, row in enumerate(batch):
            y, post = semantic_follow("mess3", row["truth"][0].cpu(), row)
            records.append(
                dict(
                    name=str(row["history"]),
                    role=row["role"],
                    bank=bank[j],
                    context=exact_context(row),
                    states=h[j],
                    exact_belief=row["truth"][0].cpu(),
                    exact_p=y,
                    exact_post=post,
                    measured_belief=verify(start[j, 2:4].float())[0].softmax(0).cpu(),
                    pre=initial[j, row["ids"]].softmax(0).cpu(),
                    native=torch.stack([z[j, :, row["ids"]].softmax(-1).cpu() for z in (p, q)], 1),
                    mass=torch.stack([z[j].softmax(-1)[:, row["ids"]].sum(-1).cpu() for z in (p, q)], 1),
                )
            )
        print("Context calibration", offset + n, len(names), flush=True)
    return records


def fit_readouts(records):
    fits = {}
    for role in ("design", "verify"):
        selected = [r for r in records if r["role"] == role]
        fits[role] = probe(
            torch.stack([r["bank"] for r in selected]), torch.stack([r["context"] for r in selected]), 0.20
        )
    verify = [r for r in records if r["role"] == "verify"]
    x = torch.stack([r["states"] for r in verify])
    y = torch.stack([r["exact_post"] for r in verify])
    updates = [probe(x[:, :, t].flatten(0, 1), y[:, :, t].flatten(0, 1), 0.20) for t in (0, 1)]
    return fits, updates


def decoded_context(tensor, fits):
    result = {}
    for role, (w, b) in fits.items():
        z = tensor @ w + b
        result[role] = torch.cat(
            (simplex(z[..., :3]), simplex(z[..., 3:].unflatten(-1, (3, 3))).flatten(-2)), -1
        )
    return result


def decoded_post(h, readout):
    return simplex(h[:, -2:].flatten(1).float().cpu() @ readout[0] + readout[1])


def pack_bank(banks, refs, repeats=3):
    return {
        name: torch.cat([banks[r][name].repeat_interleave(repeats, 0) for r in refs], 0) for name in banks[0]
    }


def checked(p, lanes):
    for i, j in lanes:
        torch.testing.assert_close(p[i], p[j], rtol=0, atol=1e-6)


@torch.no_grad()
def replay(model, row, donor, alt, layers, heads, readouts, sink, split):
    verify = heads[1]
    row_a = row["tokens"][None].expand(PACK, -1).contiguous()

    def collect(r):
        ids = r["tokens"][None].expand(PACK, -1).contiguous()
        s, _, c = read_forward(model, ids, use_cache=True)
        return s[0, 2:4].clone(), {k: v[:1].clone() for k, v in columns(c, r, layers).items()}

    start_a, cache_a = collect(row)
    start_b, cache_b = collect(donor)
    _, cache_c = collect(alt)
    banks = (cache_a, cache_b, cache_c)
    first, second = observations([row], PACK, model.device)
    for block, plan, second_switched in (
        ("factorial", NATURAL, True),
        ("alternate", ((0, 0), (0, 2), (1, 0), (1, 2), (0, 0), (1, 2)), False),
    ):
        states = torch.stack([start_b if w else start_a for w, e in plan], 1)
        with replace_writes(model, states):
            prefix, z, pre_cache = read_forward(model, row_a, use_cache=True)
        assert len(pre_cache.layers) > max(layers)
        b1 = torch.stack([verify(x[2:4].float())[0].softmax(0) for x in prefix]).cpu()
        baseline = scored(z, row["ids"])
        evidence_goal = [e for w, e in plan]
        start_cache = fork_cache(pre_cache, torch.arange(PACK).repeat_interleave(3), model.device)
        # The writer changes only the final prompt token; earlier columns are sourced separately.
        initial_context = pack_bank(banks, evidence_goal)
        overwrite(start_cache, row, layers, initial_context)
        actual = flatten(initial_context)[::3].cpu()
        c1 = decoded_context(actual, readouts[0])
        first_state, first_logits, next_cache = read_forward(model, first, cache=start_cache, use_cache=True)
        p1 = scored(first_logits, row["ids"])
        q1 = decoded_post(first_state, readouts[1][0]).unflatten(0, (PACK, 3))
        mid_writer = (
            torch.stack([verify(x[2:4].float())[0].softmax(0) for x in first_state])
            .unflatten(0, (PACK, 3))
            .cpu()
        )
        checked(p1["native"].unflatten(0, (PACK, 3)), ((0, 4), (3, 5)))
        schedules = [evidence_goal]
        if second_switched:
            schedules.append([1 - e for e in evidence_goal])
        for stage2, sources in enumerate(schedules):
            switched = fork_cache(next_cache, torch.arange(PACK * 3), model.device)
            after_context = pack_bank(banks, sources)
            overwrite(switched, row, layers, after_context)
            c2 = decoded_context(flatten(after_context)[::3].cpu(), readouts[0])
            h, y, _ = read_forward(model, second, cache=switched, use_cache=True)
            p2 = scored(y, row["ids"])
            q2 = decoded_post(h, readouts[1][1]).unflatten(0, (PACK, 3))
            checked(p2["native"].unflatten(0, (PACK, 3)), ((0, 4), (3, 5)))
            for lane, (w, e) in enumerate(plan):
                where = slice(3 * lane, 3 * lane + 3)
                write(
                    sink,
                    dict(
                        split=split,
                        recipient=str(row["history"]),
                        donor=str(donor["history"]),
                        alternate=str(alt["history"]),
                        block=block,
                        stage2=stage2,
                        lane=lane,
                        writer=w,
                        e1=e,
                        e2=sources[lane],
                        expected_b=(donor if w else row)["truth"][0].cpu().tolist(),
                        actual_b=b1[lane].tolist(),
                        pre=baseline["native"][lane].tolist(),
                        pre_mass=float(baseline["mass"][lane]),
                        context1={k: v[lane].tolist() for k, v in c1.items()},
                        context2={k: v[lane].tolist() for k, v in c2.items()},
                        expected_c1=exact_context((row, donor, alt)[e]).tolist(),
                        expected_c2=exact_context((row, donor, alt)[sources[lane]]).tolist(),
                        mid_writer=mid_writer[lane].tolist(),
                        decoded1=q1[lane].tolist(),
                        decoded2=q2[lane].tolist(),
                        p1=p1["native"][where].tolist(),
                        p2=p2["native"][where].tolist(),
                        mass1=p1["mass"][where].tolist(),
                        mass2=p2["mass"][where].tolist(),
                        top1=p1["greedy"][where].tolist(),
                        top2=p2["greedy"][where].tolist(),
                    ),
                )
    print("Crossed continuation replay", split, row["history"], donor["history"], alt["history"], flush=True)


def choose_alt(rows, a, b):
    record = rows[a]
    eligible = [
        r
        for h, r in rows.items()
        if h not in (a, b)
        and h[-1] == a[-1]
        and ((r["role"] in ("design", "verify")) == (record["role"] in ("design", "verify")))
    ]
    score = lambda r: min(
        float((exact_context(r)[:3] - exact_context(rows[x])[:3]).abs().sum()) for x in (a, b)
    )
    return max(eligible, key=score)


def directions(items):
    return [p for row in items for p in (tuple(row["pair"]), tuple(reversed(row["pair"])))]


def attention_again(model, row, tokens, cache):
    """Measure the attention weight assigned to patched positions during pass three."""
    core = model.model.language_model
    lo, hi = core.config.loop_layer_index_start, core.config.loop_layer_index_end
    seen = {}
    weights = {}

    def hook_at(i):
        def hook(module, args, out):
            seen[i] = seen.get(i, 0) + 1
            if seen[i] != 3:
                return
            w = out[1][:, :, -1].float()
            offset = len(row["tokens"]) + 2 - w.shape[-1]
            js = [p - offset for p in positions(row)]
            if not all(0 <= p < w.shape[-1] for p in js):
                raise RuntimeError("Original evidence escaped the cached attention window")
            weights[i] = w[:, :, js].sum(-1).mean(-1).cpu()

        return hook

    with ExitStack() as stack:
        for i in range(lo, hi):
            link = core.layers[i].self_attn.register_forward_hook(hook_at(i))
            stack.callback(link.remove)
        h, z, _ = read_forward(model, tokens, cache=cache, use_cache=True)
    assert len(weights) == hi - lo
    return h, z, torch.stack([weights[i] for i in range(lo, hi)], 1)


@torch.no_grad()
def key_value_control(model, rows, plan, layers, fits, out):
    experiments = (
        ("identity", 0, 0),
        ("keys", 1, 0),
        ("values", 0, 1),
        ("both", 1, 1),
        ("identity_repeat", 0, 0),
        ("both_repeat", 1, 1),
    )
    names = {n for pair in plan["anchors"] for n in pair["pair"]}
    natural = {}
    for name in names:
        row = rows[name]
        tokens = row["tokens"][None].expand(PACK, -1).contiguous()
        h, _, cache = read_forward(model, tokens, use_cache=True)
        natural[name] = (
            h[0, 2:4].clone(),
            {k: v[:1].clone() for k, v in columns(cache, row, layers).items()},
        )
    with (out / "key_values.jsonl").open("x", buffering=1) as sink:
        for a, b in directions(plan["anchors"]):
            row = rows[a]
            bank = [natural[a][1], natural[b][1]]
            tokens = row["tokens"][None].expand(PACK, -1).contiguous()
            first, second = observations([row], PACK, model.device)
            for writer in (0, 1):
                with replace_writes(model, natural[b if writer else a][0]):
                    _, _, fresh = read_forward(model, tokens, use_cache=True)
                cache = fork_cache(fresh, torch.arange(PACK).repeat_interleave(3), model.device)
                observed, p, shared = read_forward(model, first, cache=cache, use_cache=True)
                start = scored(p, row["ids"])
                shared_q = decoded_post(observed, fits[1][0]).unflatten(0, (PACK, 3))
                for tensor in (start["native"].unflatten(0, (PACK, 3)), shared_q):
                    for lane in range(1, PACK):
                        torch.testing.assert_close(tensor[0], tensor[lane], rtol=0, atol=1e-6)
                overwrite(shared, row, layers, pack_bank(bank, [k for _, k, _ in experiments]), field="keys")
                overwrite(
                    shared, row, layers, pack_bank(bank, [v for _, _, v in experiments]), field="values"
                )
                h, z, attention = attention_again(model, row, second, shared)
                measured = scored(z, row["ids"])
                checked(measured["native"].unflatten(0, (PACK, 3)), ((0, 4), (3, 5)))
                after = decoded_post(h, fits[1][1])
                for i, (arm, k, v) in enumerate(experiments):
                    s = slice(3 * i, 3 * i + 3)
                    write(
                        sink,
                        dict(
                            recipient=a,
                            donor=b,
                            writer=writer,
                            arm=arm,
                            keys=k,
                            values=v,
                            native=measured["native"][s].tolist(),
                            decoded=after[s].tolist(),
                            mass=measured["mass"][s].tolist(),
                            attention=attention[s].tolist(),
                        ),
                    )
            print("Separated keys and values after the first observation", a, b, flush=True)


@torch.no_grad()
def pass_control(model, rows, plan, fits, out, depth):
    """Swap the same evidence columns at different passes after a common first step."""
    cfg = model.model.language_model.config
    interventions = {
        "identity": (),
        "pass3": (3,),
        "final_pass": (depth,),
        "later_passes": tuple(range(4, depth + 1)),
        "all_after_writer": tuple(range(3, depth + 1)),
        "identity_repeat": (),
    }
    all_layers = {p: cache_layers(cfg, p) for p in range(3, depth + 1)}
    read_layers = tuple(layer for group in all_layers.values() for layer in group)
    natural = {}
    for name in {n for pair in plan["anchors"] for n in pair["pair"]}:
        row = rows[name]
        tokens = row["tokens"][None].expand(PACK, -1).contiguous()
        _, _, cache = read_forward(model, tokens, use_cache=True)
        natural[name] = {k: v[:1].clone() for k, v in columns(cache, row, read_layers).items()}
    with (out / "passes.jsonl").open("x", buffering=1) as sink:
        for a, b in directions(plan["anchors"]):
            row = rows[a]
            tokens = row["tokens"][None].expand(PACK, -1).contiguous()
            first, second = observations([row], PACK, model.device)
            _, _, cache = read_forward(model, tokens, use_cache=True)
            expanded = fork_cache(cache, torch.arange(PACK).repeat_interleave(3), model.device)
            h1, z1, shared = read_forward(model, first, cache=expanded, use_cache=True)
            start = scored(z1, row["ids"])
            first_p = start["native"].unflatten(0, (PACK, 3))
            first_b = decoded_post(h1, fits[1][0]).unflatten(0, (PACK, 3))
            for tensor in (first_p, first_b):
                checked(tensor, tuple((0, j) for j in range(1, PACK)))
            for current, layers in all_layers.items():
                bank = [{k: v for k, v in natural[n].items() if k[0] in layers} for n in (a, b)]
                overwrite(
                    shared, row, layers, pack_bank(bank, [current in p for p in interventions.values()])
                )
            h2, z2, _ = read_forward(model, second, cache=shared, use_cache=True)
            p = scored(z2, row["ids"])
            q = decoded_post(h2, fits[1][1])
            checked(p["native"].unflatten(0, (PACK, 3)), ((0, PACK - 1),))
            checked(q.unflatten(0, (PACK, 3)), ((0, PACK - 1),))
            for i, (arm, replaced) in enumerate(interventions.items()):
                take = slice(3 * i, 3 * i + 3)
                write(
                    sink,
                    dict(
                        recipient=a,
                        donor=b,
                        arm=arm,
                        replaced=replaced,
                        native=p["native"][take].tolist(),
                        decoded=q[take].tolist(),
                        mass=p["mass"][take].tolist(),
                    ),
                )
            print("Separated late evidence by pass", a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("cohort", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--anchors-only", action="store_true")
    p.add_argument("--readouts-from", type=Path, help="Use frozen readouts from an existing clean capture")
    controls = p.add_mutually_exclusive_group()
    controls.add_argument("--key-values-only", action="store_true")
    controls.add_argument("--passes-only", action="store_true")
    a = p.parse_args()
    if a.depth < 3:
        p.error("Require the pass-three cache")
    if a.passes_only and a.depth < 5:
        p.error("The pass coverage control requires at least five passes")
    plan = json.loads((a.cohort / "plan.json").read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    model, rows, heads, _ = load_inputs(a.manifest, a.prior)
    layers = cache_layers(model.model.language_model.config, 3)
    with budget(model, a.depth):
        if len(layers) != 12:
            raise ValueError("Unexpected width of the pass-three cache")
        if a.readouts_from is None:
            clean = clean_sweep(model, rows, layers, heads[1])
            torch.save(clean, a.out / "clean.pt")
        else:
            clean = torch.load(a.readouts_from / "clean.pt", map_location="cpu", weights_only=True)
        fits = fit_readouts(clean)
        (a.out / "settings.json").write_text(
            json.dumps(
                dict(
                    depth=a.depth,
                    layers=layers,
                    plan=plan,
                    readout_source=str(a.readouts_from) if a.readouts_from else None,
                ),
                indent=2,
            )
            + "\n"
        )
        if a.key_values_only:
            key_value_control(model, rows, plan, layers, fits, a.out)
            return
        if a.passes_only:
            pass_control(model, rows, plan, fits, a.out, a.depth)
            return
        with (a.out / "forks.jsonl").open("x", buffering=1) as sink:
            for split in ("anchors",) if a.anchors_only else ("anchors", "close", "effects"):
                for x, y in directions(plan[split]):
                    replay(model, rows[x], rows[y], choose_alt(rows, x, y), layers, heads, fits, sink, split)


if __name__ == "__main__":
    main()
