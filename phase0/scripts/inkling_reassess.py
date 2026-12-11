"""Intervene on verified Mess3 writer-to-reader paths and replay common evidence."""

import argparse
from contextlib import ExitStack, nullcontext
from itertools import product
import json
from pathlib import Path

import torch

from inkling_belief_transport import replace_writes
from inkling_cue_mattr import fork_cache
from inkling_mode_bit import write
from inkling_reader_trace import NAMES
from inkling_reassess_clean import decode_heads, load_inputs
from inkling_transition import make_basis
from inkling_two_pass import read_forward
from phase0.analysis.inkling import budget
from phase0.analysis.mattr import sigmoid_topk

PACK = 6
SITE = (0, "v")
PREFILL_NAMES = ("identity", "writer")


def indices(cfg):
    return range(cfg.loop_layer_index_start, cfg.loop_layer_index_end)


class Replay:
    def __init__(self, model, heads, site_heads):
        self.model = model
        self.heads = heads
        self.core = model.model.language_model
        self.layers = list(indices(self.core.config))
        self.units = list(product(range(len(self.layers)), NAMES))
        self.unit_id = {name: i for i, name in enumerate(self.units)}
        self.site_id = {tuple(name): i for i, name in enumerate(site_heads["order"])}
        self.site_fits = site_heads["fits"]

    def prefill(self, row, lanes, payload=None, *, capture=True):
        """Each lane starts with the same prompt; only declared forward hooks vary."""
        dev = self.model.device
        tokens = row["tokens"][None].expand(len(lanes), -1).contiguous()
        writer = None
        if lanes[0]["writer"] is not None:
            writer = torch.stack([lane["writer"] for lane in lanes], dim=1).to(dev)
        alpha = torch.stack([lane["mask"] for lane in lanes]).to(dev)
        delta = torch.stack([lane["input_delta"] for lane in lanes]).to(dev)
        edit_site = [lane["site"] for lane in lanes]
        replace_input = any(site is not None for site in edit_site)
        width = len(self.layers)
        sites, bank, gate_cache, restoration = {}, {}, {}, []
        if payload is not None:
            # Move only the reference messages used for this replay.
            restoration = [value.to(dev) for value in payload]
        active, count = False, 0

        def progress(module, args, output):
            nonlocal active, count
            assert args[2] == count % width
            active = count // width == 1
            count += 1
            if capture and active:
                for j, reader in enumerate(NAMES):
                    sites[args[2], f"{reader}.routed"] = output[:, -1, j].detach().float().cpu()

        def projection(unit, name):
            def hook(module, args, output):
                if active:
                    gate_cache[unit, name] = output[:, -1].float().tanh()

            return hook

        def gate(unit, layer, reader):
            def hook(module, args, output):
                if not active:
                    return None
                carry = args[1][:, -1].float() * gate_cache[unit, "gain"]
                retained = args[0][:, -1].float() * (1 - gate_cache[unit, "forget"])
                if capture:
                    bank[unit] = carry.detach().cpu()
                value = (
                    torch.lerp(carry, restoration[unit], alpha[:, unit, None])
                    if payload is not None
                    else carry
                )
                if capture:
                    sites[layer, f"{reader}.gain_payload"] = value.detach().cpu()
                    sites[layer, f"{reader}.mixed"] = (retained + value).detach().cpu()
                    # Check the unchanged computation independently of replay.
                    torch.testing.assert_close(output[:, -1], retained + carry, rtol=0, atol=0)
                if payload is None:
                    return None
                return torch.cat((output[:, :-1], (retained + value).to(output)[:, None]), 1)

            return hook

        def add_input(x, site):
            if replace_input and site in edit_site:
                apply = torch.tensor([d == site for d in edit_site], device=dev)[:, None]
                x = torch.cat((x[:, :-1], (x[:, -1].float() + apply * delta).to(x)[:, None]), 1)
            if capture:
                sites[site[0], f"{site[1]}.input"] = x[:, -1].detach().float().cpu()
            return x

        def attn(layer):
            def hook(module, args, kwargs):
                if not active:
                    return None
                new = dict(kwargs)
                for reader, key in zip(
                    NAMES[:3], ("hidden_states", "key_hidden_states", "value_hidden_states"), strict=True
                ):
                    new[key] = add_input(new[key], (layer, reader))
                return args, new

            return hook

        def mlp(layer):
            def hook(module, args):
                if not active:
                    return None
                return (add_input(args[0], (layer, "mlp")), *args[1:])

            return hook

        def record(layer, name, attention=False):
            def hook(module, args, output):
                if active:
                    data = output[0] if attention else output
                    sites[layer, name] = data[:, -1].detach().float().cpu()

            return hook

        def add(handle):
            stack.callback(handle.remove)

        with (
            replace_writes(self.model, writer) if writer is not None else nullcontext(),
            ExitStack() as stack,
        ):
            add(self.core.message_input.register_forward_hook(progress))
            for i, index in enumerate(self.layers):
                target = self.core.layers[index]
                for name in NAMES:
                    unit = self.unit_id[i, name]
                    reader = getattr(target, f"{name}_message_gate")
                    add(reader.message_gate_proj.register_forward_hook(projection(unit, "gain")))
                    add(reader.forget_gate_proj.register_forward_hook(projection(unit, "forget")))
                    add(reader.register_forward_hook(gate(unit, i, name)))
                if capture or replace_input:
                    add(target.self_attn.register_forward_pre_hook(attn(i), with_kwargs=True))
                    add(target.mlp.register_forward_pre_hook(mlp(i)))
                if capture:
                    add(target.self_attn.register_forward_hook(record(i, "attention.write", True)))
                    add(target.post_mlp_convolution.register_forward_hook(record(i, "mlp.write")))
                    add(target.register_forward_hook(record(i, "layer.write")))
            states, logits, cache = read_forward(self.model, tokens, use_cache=True)
        assert count == 2 * width
        return dict(
            states=states,
            cache=cache,
            sites=sites,
            bank=[bank[i] for i in sorted(bank)],
            pre=logits[:, row["ids"]].softmax(-1),
        )

    def follow(self, row, pref, lanes, evidence=(0, 1, 2), suppress=None):
        width = len(evidence)
        source = torch.tensor(lanes).repeat_interleave(width)
        cache = fork_cache(pref["cache"], source, self.model.device)
        obs = torch.tensor([row["ids"][j] for j in evidence], device=self.model.device).repeat(len(lanes), 1)
        ids = obs.reshape(-1, 1)
        options = {}
        if suppress is not None:
            t = len(row["tokens"])
            cols = list(range(t - 4, t - 1)) if suppress == "evidence" else list(range(t - 7, t - 4))
            mask = torch.ones(len(ids), t + 1, dtype=torch.long, device=self.model.device)
            mask[:, cols] = 0
            options["attention_mask"] = mask
        y, z, _ = read_forward(self.model, ids, cache=cache, use_cache=True, **options)
        return y.unflatten(0, (len(lanes), width)), z.unflatten(0, (len(lanes), width))

    def lane(self, name, writer=None, mask=None, site=None, delta=None):
        return dict(
            name=name,
            writer=writer,
            mask=torch.zeros(len(self.units)) if mask is None else mask,
            site=site,
            input_delta=torch.zeros(self.core.config.hidden_size) if delta is None else delta,
        )

    def repeats(self, options):
        assert len(options) <= PACK
        return options + [options[0]] * (PACK - len(options))

    def vector(self, *units):
        mask = torch.zeros(len(self.units))
        for u in units:
            mask[self.unit_id[u]] = 1
        return mask

    def project(self, site, value, role="verify"):
        i = self.site_id[site]
        w, b = self.site_fits[role]
        return value.float() @ w[i] + b[i]

    def split_delta(self, site, difference):
        i = self.site_id[site]
        w = self.site_fits["design"][0][i]
        base = make_basis(w - w.mean(-1, keepdims=True))
        axis = base @ (base.T @ difference.float())
        residual = difference - axis
        null = residual * (axis.norm() / residual.norm().clamp_min(1e-8))
        return axis, null

    def reports(self, row, pref, options, base, *, evidence_masks=False):
        active = list(range(len(options)))
        h, z = self.follow(row, pref, list(range(PACK)))
        readouts = self.heads[2]
        post = decode_heads(h, readouts).cpu()
        candidate = z[..., row["ids"]].softmax(-1).cpu()
        mass = z.softmax(-1)[..., row["ids"]].sum(-1).cpu()
        writer = pref["states"][:, 2:4].float()
        verified = torch.stack([self.heads[1](x)[0].softmax(0) for x in writer]).cpu()
        concentration = [f"{layer}.{site}" for layer, site in sorted(pref["sites"])]
        pairs = []
        for i in active:
            vector, baseline = [], []
            for unit in self.units:
                site = unit[0], f"{unit[1]}.input"
                vector.append(self.project(site, pref["sites"][site][i]))
                baseline.append(self.project(site, base["sites"][site][0]))
            sites = {name: {} for name in self.site_fits}
            for role in sites:
                for unit in sorted(pref["sites"]):
                    sites[role][f"{unit[0]}.{unit[1]}"] = (
                        self.project(unit, pref["sites"][unit][i], role).softmax(0).tolist()
                    )
            pairs.append(
                dict(
                    arm=options[i]["name"],
                    native=candidate[i].tolist(),
                    posterior=post[i].tolist(),
                    clean=candidate[0].tolist(),
                    clean_posterior=post[0].tolist(),
                    pre=pref["pre"][0].cpu().tolist(),
                    mass=mass[i].tolist(),
                    verified=verified[i].tolist(),
                    verified_clean=verified[0].tolist(),
                    clean_writer=writer[0].cpu().tolist(),
                    writer=writer[i].cpu().tolist(),
                    unit_delta=(torch.stack(vector) - torch.stack(baseline)).tolist(),
                    sites=sites,
                    concentration=concentration,
                    actual_site=options[i]["site"],
                )
            )
        if evidence_masks:
            for label in ("evidence", "sham"):
                h, z = self.follow(row, pref, list(range(PACK)), suppress=label)
                post = decode_heads(h, readouts).cpu()
                p = z[..., row["ids"]].softmax(-1).cpu()
                m = z.softmax(-1)[..., row["ids"]].sum(-1).cpu()
                pairs.append(
                    dict(
                        pairs[1],
                        arm=f"writer_{label}",
                        native=p[1].tolist(),
                        clean=p[0].tolist(),
                        posterior=post[1].tolist(),
                        clean_posterior=post[0].tolist(),
                        mass=m[1].tolist(),
                        occluded_clean_mass=m[0].tolist(),
                    )
                )
        return pairs


def fit_mask(sim, training, steps, path):
    """Fit a nested restoration mask to native and independently decoded next-state changes."""
    scores = torch.nn.Parameter(torch.zeros(len(sim.units), device=sim.model.device))
    opt = torch.optim.Adam([scores], lr=0.12)
    clean = {}
    with torch.no_grad():
        for row, _, _, _ in training:
            pref = sim.prefill(row, [sim.lane("identity")], capture=False)
            h, z = sim.follow(row, pref, [0])
            clean[row["history"]] = (z[0, :, row["ids"]].softmax(-1), decode_heads(h, sim.heads[2])[0])
    with path.open("x", buffering=1) as sink:
        for i in range(steps):
            row, donor, base, source = training[i % len(training)]
            obs = (i // len(training) + i) % 3
            k = (4, 8, 16)[i % 3]
            mask = sigmoid_topk(scores, k)
            pref = sim.prefill(
                row,
                [sim.lane("soft", source, mask)],
                payload=base,
                capture=False,
            )
            h, z = sim.follow(row, pref, [0], evidence=(obs,))
            p = z[0, 0, row["ids"]].softmax(-1)
            belief = sim.heads[2][3, obs + 1](h[0, 0, -2:].float())[0].softmax(0)
            target, target_b = clean[row["history"]]
            native_loss = (p - target[obs]).square().mean() / 0.03**2
            state_loss = (belief - target_b[obs]).square().mean() / 0.10**2
            opt.zero_grad(set_to_none=True)
            (native_loss + state_loss).backward()
            if scores.grad is None or not torch.isfinite(scores.grad).all():
                raise RuntimeError("Invalid MAttr gradient")
            opt.step()
            write(
                sink,
                dict(
                    step=i,
                    recipient=row["history"],
                    donor=donor["history"],
                    observation=obs,
                    k=k,
                    native=float(native_loss.detach()),
                    state=float(state_loss.detach()),
                    grad=float(scores.grad.norm()),
                ),
            )
            if (i + 1) % 4 == 0:
                print("Reader MAttr", i + 1, steps, flush=True)
    return scores.detach().cpu().argsort(descending=True)


def orthogonal_writer(sim, base, change):
    w = torch.cat([a[1].weight.detach().float().cpu().T for a in sim.heads[:2]], dim=1)
    basis = make_basis(w)
    v = change.flatten()
    d = v - basis @ (basis.T @ v)
    return base + (d * v.norm() / d.norm().clamp_min(1e-8)).reshape_as(base)


@torch.no_grad()
def baselines(sim, rows, names):
    result = {}
    for h in sorted(names):
        row = rows[h]
        base = sim.prefill(row, sim.repeats([sim.lane("clean")]))
        writer = base["states"][0, 2:4].float().cpu()
        result[h] = dict(sites=base["sites"], writer=writer, payload=[v[0] for v in base["bank"]])
        # Only the training examples need a one-row cache reference during gradient fitting.
        print("Captured clean post-gain bank", h, flush=True)
    return result


@torch.no_grad()
def replay_pair(sim, row, donor, role, baselines, sink, order=None):
    a, b = row["history"], donor["history"]
    base, src = baselines[a], baselines[b]
    writer, w0 = src["writer"], base["writer"]
    clean, changed = sim.lane("identity", w0), sim.lane("writer", writer)
    first = sim.prefill(
        row,
        sim.repeats([clean, changed, sim.lane("writer_complement", orthogonal_writer(sim, w0, writer - w0))]),
    )
    key = (SITE[0], f"{SITE[1]}.input")
    axis, null = sim.split_delta(key, first["sites"][key][1] - first["sites"][key][0])
    scenarios = [
        (
            [clean, changed, sim.lane("writer_complement", orthogonal_writer(sim, w0, writer - w0))],
            first,
            True,
        ),
        (
            [
                clean,
                changed,
                sim.lane("v_remove_axis", writer, site=SITE, delta=-axis),
                sim.lane("v_remove_null", writer, site=SITE, delta=-null),
                sim.lane("v_insert_axis", w0, site=SITE, delta=axis),
                sim.lane("v_insert_null", w0, site=SITE, delta=null),
            ],
            None,
            False,
        ),
        (
            [
                clean,
                changed,
                sim.lane("restore_v", writer, sim.vector(SITE)),
                sim.lane("restore_first", writer, sim.vector(*[u for u in sim.units if u[0] < 6])),
                sim.lane("restore_last", writer, sim.vector(*[u for u in sim.units if u[0] >= 6])),
                sim.lane("restore_all", writer, torch.ones(len(sim.units))),
            ],
            None,
            False,
        ),
    ]
    if order is not None:
        learned = torch.zeros(len(sim.units))
        learned[order[:8]] = 1
        control = []
        for seed in (3479, 7191):
            random = torch.zeros_like(learned)
            random[torch.randperm(len(random), generator=torch.Generator().manual_seed(seed))[:8]] = 1
            control.append(random)
        scenarios += [
            (
                [
                    clean,
                    changed,
                    sim.lane("learned8", writer, learned),
                    sim.lane("complement8", writer, 1 - learned),
                    *[sim.lane(f"random8_{i}", writer, m) for i, m in enumerate(control)],
                ],
                None,
                False,
            )
        ]
    identity = None
    for batch, (arms, pref, masked) in enumerate(scenarios):
        if role == "close" and batch > 0:
            break
        if pref is None:
            pref = sim.prefill(row, sim.repeats(arms), payload=base["payload"] if batch >= 2 else None)
        measured = sim.reports(row, pref, arms, base, evidence_masks=masked and role != "close")
        if identity is None:
            identity = torch.tensor(measured[0]["native"])
        drift = float((torch.tensor(measured[0]["native"]) - identity).abs().max())
        for r in measured:
            if batch > 0 and r["arm"] in PREFILL_NAMES:
                continue
            r.update(
                recipient=a,
                donor=b,
                role=role,
                goal=row["truth"].cpu().tolist(),
                target=donor["truth"].cpu().tolist(),
                layout_drift=drift,
                axis_norm=float(axis.norm()),
                null_norm=float(null.norm()),
                input_edit_layer=SITE[0],
                input_edit_channel=SITE[1],
            )
            write(sink, r)
    print("Held intervention" if role != "effects" else "Effects calibration", role, a, b, flush=True)


def directions(items):
    return [p for r in items for p in (tuple(r["pair"]), tuple(reversed(r["pair"])))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("site_heads", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=12)
    a = p.parse_args()
    plan = json.loads((a.out / "plan.json").read_text())
    model, rows, heads, _ = load_inputs(a.manifest, a.prior)
    sim = Replay(model, heads, torch.load(a.site_heads, map_location="cpu", weights_only=True))
    effects = directions(plan["effects"])
    anchors = directions(plan["anchors"])
    matched = directions(plan["close"])
    if not effects:
        raise RuntimeError("No qualified mask-fitting pairs")
    with budget(model, 3):
        observed = baselines(sim, rows, {h for pair in effects + anchors + matched for h in pair})
        training = [(rows[c], rows[b], observed[c]["payload"], observed[b]["writer"]) for c, b in effects]
        order = fit_mask(sim, training, a.steps, a.out / "mask_fit.jsonl")
        (a.out / "mask.json").write_text(
            json.dumps(dict(indices=order.tolist(), ordered=[sim.units[i] for i in order]), indent=2) + "\n"
        )
        with (a.out / "replays.jsonl").open("x", buffering=1) as sink:
            for role, group in (("anchor", anchors), ("close", matched), ("effects", effects)):
                for c, b in group:
                    replay_pair(sim, rows[c], rows[b], role, observed, sink, order)


if __name__ == "__main__":
    main()
