"""Replay the frozen reader rankings and write candidate semantic records."""

import json

import numpy as np
import torch

from inkling_causal_ledger import BUDGETS, SEED, load_circuit, nominate, replay
from inkling_native_ledger import (
    Circuit,
    batch_capture,
    decoder,
    fit_decoder,
    local_source_fit,
    p_read,
    record_ledger,
    references,
    ridge,
    write,
)
from phase0.analysis.inkling import budget


def target(words):
    return torch.tensor(np.stack([references(w) for w in words]), dtype=torch.float32)


def masked_fit(order, oracle, words):
    # Semantic heads are trained independently of the effect loss and supply names only.
    clean = {"writes": oracle}
    sparse = fit_decoder(clean, target(words))
    label_models = {}
    for name, sites in [(f"causal{k}", order[:k]) for k in BUDGETS] + [("first_pass", torch.arange(12))]:
        source = local_source_fit(clean, words, sites)
        x = oracle[:, :, sites].sum(-2).flatten(-2)
        state = ridge(x.flatten(0, 1), target(words).flatten(0, 1).log(), 0.06)
        label_models[name] = (sites, source, state)
    return sparse, label_models


def naming(clean, names, i, pair):
    result = {}
    for name, (sites, oracle, state) in names.items():
        rows = record_ledger(clean, {"mask": sites}, i, oracle)
        payload = clean["writes"][i, :, sites].sum(-2).flatten(-2)
        result[name] = dict(events=[rows[e] for e in pair], states=p_read(payload, state).tolist())
    return result


def depth_one(circuit, words, noms, fit_words, verify_words, root):
    single = Circuit(circuit.model, circuit.header, circuit.ids, depth=1)
    with budget(circuit.model, 1):
        clean = {k: batch_capture(single, w)["h"] for k, w in (("fit", fit_words), ("verify", verify_words))}
        heads = [
            ridge(clean[k].flatten(0, 1), target(w).flatten(0, 1).log(), 0.04)
            for k, w in (("fit", fit_words), ("verify", verify_words))
        ]
        with (root / "depth_one.jsonl").open("x", buffering=1) as sink:
            for w in words:
                row = replay(single, w, noms[w], [torch.arange(12)], heads)
                write(sink, dict(history=w, **{k: v.tolist() for k, v in row.items()}))
                print("Actual one-pass replay", w, flush=True)


def evaluate(root, edges_only=False):
    cfg = json.loads((root / "frozen.json").read_text())
    histories = cfg["histories"]
    assets = torch.load(root / "semantic_fit.pt", weights_only=True)
    weights = torch.load(root / "effect_mask.pt", weights_only=True)
    heads = assets["heads"]
    order = weights["order"]
    circuit, revision = load_circuit()
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed after physical supervision")
    if edges_only:
        from inkling_causal_ledger_edges import writer_audit

        with budget(circuit.model, 3):
            writer_audit(root, circuit, histories, order, heads)
        return
    sparse, names = masked_fit(order, assets["oracle"], histories["fit"])
    full = torch.arange(len(circuit.sites))
    learned = [full] + [order[:k] for k in BUDGETS[:-1]]
    rng = torch.Generator().manual_seed(SEED + 1)
    base = [full, sparse["mask"]]
    label = ["full", "clean8", "random8", "pass1", "pass2", "pass3", "passes23"]
    noms = {}
    with budget(circuit.model, 3):
        for role in ("calibrate", "test"):
            words = histories[role]
            clean = batch_capture(circuit, words)
            with (
                (root / f"{role}.jsonl").open("x", buffering=1) as sink,
                (root / f"{role}_nominations.jsonl").open("x", buffering=1) as pre,
            ):
                for i, w in enumerate(words):
                    n = nominate(clean, i)
                    pair = noms[w] = n["pair"]
                    info = dict(
                        history=w,
                        pair=pair,
                        rank=n["rank"],
                        labels=naming(clean, names, i, pair),
                        exact=references(w).tolist(),
                        clean_masked=decoder(clean["writes"][i].sum(-2), sparse, sparse["mask"]).tolist(),
                    )
                    write(pre, info)
                    a = replay(circuit, w, pair, learned, heads)
                    row = dict(
                        history=w,
                        learned={
                            str(k): a["delta"][idx + 1 if k < 36 else 0].tolist()
                            for idx, k in enumerate(BUDGETS)
                        },
                        fit_clean=a["clean"].tolist(),
                        learned_mass=a["mass"].tolist(),
                        identity_tv=float(a["identity_tv"].max()),
                    )
                    if role == "test":
                        controls = base + [
                            torch.randperm(len(full), generator=rng)[:8],
                            full[:12],
                            full[12:24],
                            full[24:],
                            full[12:],
                        ]
                        b = replay(circuit, w, pair, controls, heads)
                        row.update(
                            controls={k: v.tolist() for k, v in zip(label, b["delta"], strict=True)},
                            control_mass=b["mass"].tolist(),
                            control_clean=b["clean"].tolist(),
                            controls_identity_tv=float(b["identity_tv"].max()),
                        )
                    write(sink, row)
                    print("Frozen", role, "replay", w, flush=True)
    depth_one(circuit, histories["test"][:12], noms, histories["fit"], histories["verify"], root)
    from inkling_causal_ledger_edges import writer_audit

    with budget(circuit.model, 3):
        writer_audit(root, circuit, histories, order, heads)
