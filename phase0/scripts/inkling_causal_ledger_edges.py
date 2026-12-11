"""Verify message-path edges through writer swaps, receiver clamps, and matched controls."""

import numpy as np
import torch
from torch.nn import functional as F

from inkling_causal_ledger import nominate, trajectories
from inkling_native_ledger import (
    BASE,
    EVENTS,
    batch_capture,
    local_source_fit,
    p_read,
    record_ledger,
    references,
    ridge,
    write,
)

LANES = (
    "clean",
    "duplicate",
    "writer_swap",
    "restore_edge",
    "edge_only",
    "norm_matched_null",
    "matched_belief_donor",
    "sham_restore",
)


def simplex_tv(a, b):
    return (a - b).abs().sum(-1) * 50


def writer_heads(circuit, histories):
    out = []
    for role in ("fit", "verify"):
        words = histories[role][:20]
        states = batch_capture(circuit, words)["writers"]
        beliefs = torch.tensor(np.stack([references(w) for w in words]), dtype=torch.float32)
        out.append(
            [
                ridge(states[:, :, p * 2 + 1].flatten(0, 1), beliefs.flatten(0, 1).log(), 0.05)
                for p in range(2)
            ]
        )
    return out


def donors(words, index, t):
    word = words[index]
    candidates = [
        j
        for j, w in enumerate(words)
        if w[:3] != word[:3] and w[t + BASE - 1 : t + BASE + 1] == word[t + BASE - 1 : t + BASE + 1]
    ]
    if len(candidates) < 2:
        return None
    return candidates


def closest_and_farthest(candidates, states, heads, sender, t, recipient):
    local = torch.stack([p_read(states[:, t, sender * 2 + 1], h[sender]) for h in heads], dim=1)
    shifts = simplex_tv(local, local[recipient]).max(dim=1).values
    far = max(candidates, key=lambda i: float(shifts[i]))
    near = min((i for i in candidates if i != far), key=lambda i: float(shifts[i]))
    return far, near


def effect(x, a, b):
    return x[LANES.index(a)] - x[LANES.index(b)]


def collinearity(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def audit_edge(
    circuit, heads, word, t, source, sender, unit, original, donor, near, null, upstream=None, matched=False
):
    # The direct edge inserts the receiver's upstream bank content. For a chain
    # the globally perturbed writer is one pass earlier than that content.
    physical_layer = circuit.sites[unit][1]
    reader_pass = circuit.sites[unit][0]
    end = circuit.layers[-1]
    measured = {}

    def decorate(hooks, update):
        if t != update:
            return
        writer_calls, receiver_calls = 0, 0

        def writer_hook(module, args, output):
            nonlocal writer_calls
            writer_calls += 1
            if writer_calls != sender + 1:
                return None
            output = output.clone()
            output[2:4, -1] = (upstream if upstream is not None else donor).to(output)
            return output

        def receiver_hook(module, args):
            nonlocal receiver_calls
            receiver_calls += 1
            pass_number = 2 + (receiver_calls - 1) // len(circuit.layers)
            bank, last, layer = args
            if (pass_number, layer) != (reader_pass, physical_layer - circuit.layers[0]):
                return None
            last = last.clone()
            restore = last[0, -1].float() if matched else original.to(last.device)
            adapted_null = restore + (null - original).to(restore) if matched else null.to(last.device)
            last[[3, 4, 5, 6, 7], -1] = torch.stack(
                (restore, donor.to(last.device), adapted_null, near.to(last.device), restore)
            ).to(last)
            return bank, last, layer

        def output_hook(module, args, result):
            pass_number = 2 + (receiver_calls - 1) // len(circuit.layers)
            if (pass_number, args[2]) == (reader_pass, physical_layer - circuit.layers[0]):
                measured["messages"] = result[:, -1].float().cpu()

        hooks.callback(circuit.core.layers[end].register_forward_hook(writer_hook).remove)
        hooks.callback(circuit.core.message_input.register_forward_pre_hook(receiver_hook).remove)
        hooks.callback(circuit.core.message_input.register_forward_hook(output_hook).remove)

    result = circuit.traverse([word] * len(LANES), capture=True, decorate=decorate)
    forecast = trajectories(result, heads)
    messages = measured["messages"]
    packets = result["writes"][:, t, unit, source]
    effect_pairs = dict(
        wire=("edge_only", "clean"),
        restore=("writer_swap", "restore_edge"),
        writer=("writer_swap", "clean"),
        null=("norm_matched_null", "clean"),
        fiber=("matched_belief_donor", "clean"),
        duplicate=("duplicate", "clean"),
        sham=("sham_restore", "clean"),
    )
    changes = {
        name: dict(
            message=effect(messages, a, b).norm(dim=-1).tolist(),
            packet=effect(packets, a, b).tolist(),
            signed_forecast=effect(forecast, a, b).tolist(),
        )
        for name, (a, b) in effect_pairs.items()
    }
    direct, restored = [effect(packets, *effect_pairs[k]) for k in ("wire", "restore")]
    control = max(float(effect(packets, *effect_pairs[k]).norm()) for k in ("duplicate", "sham"))
    local_floor = max(0.02, 5 * control)
    reaches_reader = min(changes[k]["message"][2] for k in ("wire", "restore")) > 0.02
    cosine = collinearity(direct, restored)
    verified = bool(reaches_reader and min(direct.norm(), restored.norm()) > local_floor and cosine >= 0.7)
    audit = dict(
        changes=changes,
        vocabulary_mass=result["mass"].tolist(),
        reader_verified=verified,
        path_cosine=cosine,
        local_floor=local_floor,
        pre_edit_tv=float(simplex_tv(forecast[:, :t], forecast[:1, :t]).max()) if t else 0.0,
    )
    return audit, result["writers"][:, t, 3]


def matched_null(original, donor, probes, sender, rng):
    x = torch.randn(original.shape, generator=rng)
    subspace = torch.cat([h[sender][0] for h in probes], 1)
    basis = torch.linalg.qr(subspace, mode="reduced").Q
    x = x - basis @ (basis.T @ x)
    return original + x / x.norm() * (donor - original).norm()


def writer_audit(root, circuit, histories, order, heads, matched=False):
    probes = writer_heads(circuit, histories)
    words = histories["test"]
    clean = batch_capture(circuit, words)
    states = clean["writers"]
    fit_writes = torch.load(root / "semantic_fit.pt", weights_only=True)["oracle"]
    mask = order[:8]
    oracle = local_source_fit({"writes": fit_writes}, histories["fit"], mask)
    rng = torch.Generator().manual_seed(94471)
    destination = root / "matched_edges" if matched else root
    destination.mkdir(exist_ok=True)
    with (
        (destination / "edge_nominations.jsonl").open("x", buffering=1) as pre,
        (destination / "edge_audits.jsonl").open("x", buffering=1) as out,
        (destination / "chain_audits.jsonl").open("x", buffering=1) as chain,
    ):
        for i, w in enumerate(words[:12]):
            nomination = nominate(clean, i)
            source_rows = record_ledger(clean, {"mask": mask}, i, oracle)
            first_t, first_source = EVENTS[nomination["pair"][0]]
            options = [first_t] + [t for t in range(3) if t != first_t]
            for sender in (0, 1):
                available = [(t, donors(words, i, t)) for t in options]
                choice = next(((t, pool) for t, pool in available if pool), None)
                if choice is None:
                    write(pre, dict(history=w, sender=sender + 1, attempted=False))
                    continue
                t, pool = choice
                far, near = closest_and_farthest(pool, states, probes, sender, t, i)
                unit = next(k for k in order.tolist() if circuit.sites[k][0] == sender + 2)
                source = (
                    first_source if t == first_t else int(clean["attention"][i, t, unit, : BASE + t].argmax())
                )
                original, donor, fiber = states[[i, far, near], t, sender * 2 + 1]
                null = matched_null(original, donor, probes, sender, rng)
                charts = {
                    k: [p_read(v, h[sender]).tolist() for h in probes]
                    for k, v in (("recipient", original), ("donor", donor), ("fiber", fiber), ("null", null))
                }
                cfg = dict(
                    history=w,
                    sender=sender + 1,
                    attempted=True,
                    receiver=list(circuit.sites[unit]),
                    unit=unit,
                    update=BASE + t + 1,
                    source_position=source + 1,
                    donor=words[far],
                    matched_donor=words[near],
                    states=charts,
                    actual_source=w[source],
                    source_hypothesis=source_rows[EVENTS.index((t, source))]["source_symbol"],
                    source_prefix_hypothesis=source_rows[EVENTS.index((t, source))][
                        "source_reference_estimate"
                    ],
                    reference={
                        k: references(words[j])[t].tolist()
                        for k, j in (("recipient", i), ("donor", far), ("fiber", near))
                    },
                    writer_edit_norm=float((donor - original).norm()),
                    fiber_norm=float((fiber - original).norm()),
                )
                write(pre, cfg)
                result, intermediate = audit_edge(
                    circuit, heads, w, t, source, sender, unit, original, donor, fiber, null, matched=matched
                )
                write(out, dict(**cfg, **result))
                print("Writer/reader path audit", w, "pass", sender + 1, flush=True)
                if sender == 0:
                    # Independently replay the measured pass-2 writer under the
                    # pass-1 perturbation at the nominated pass-3 reader.
                    p3 = next(k for k in order.tolist() if circuit.sites[k][0] == 3)
                    normal, duplicate, updated = intermediate[:3]
                    null2 = matched_null(normal, updated, probes, 1, rng)
                    chained, confirmation = audit_edge(
                        circuit,
                        heads,
                        w,
                        t,
                        source,
                        0,
                        p3,
                        normal,
                        updated,
                        normal,
                        null2,
                        upstream=donor,
                        matched=matched,
                    )
                    drift = max(float((normal - duplicate).norm()), float((updated - confirmation[2]).norm()))
                    change = float((normal - updated).norm())
                    verified = chained["reader_verified"] and change > max(0.02, 5 * drift)
                    write(
                        chain,
                        dict(
                            history=w,
                            sender=1,
                            intermediate_writer=2,
                            reader=list(circuit.sites[p3]),
                            source_position=source + 1,
                            update=BASE + t + 1,
                            writer_shift=change,
                            source_hypothesis=cfg["source_hypothesis"],
                            intermediate_belief={
                                label: [p_read(state, h[1]).tolist() for h in probes]
                                for label, state in (("clean", normal), ("changed", updated))
                            },
                            matched_writer_drift=drift,
                            chain_verified=verified,
                            **chained,
                        ),
                    )
                    print("Writer chain audit", w, flush=True)
