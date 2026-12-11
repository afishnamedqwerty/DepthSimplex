"""Freeze clean-only writer predictions and test them at the native message interface."""

import json

import torch

from inkling_native_ledger import batch_capture, write
from inkling_open_loop import assignments, attach_clean, load_circuit, packet, prior
from inkling_open_loop_fit import KINDS, direct_forecasts, predict, predictors
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget


METHODS = ("target", "exact", "known", "simplex", "enriched", "ridge", "rank_oracle")
FAMILIES = ("both", "crossed")


def evaluate(root):
    cfg = json.loads((root / "frozen.json").read_text())
    fitted = torch.load(root / "model.pt", weights_only=True)
    models = predictors(fitted)
    _, _, heads = prior()
    circuit, revision = load_circuit()
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed after training")
    terms = cfg["plans"]["test"]
    words = list(dict.fromkeys(w for n in terms for w in (n["history"], *n["donors"])))
    with budget(circuit.model, 3):
        taps = batch_capture(circuit, words)
        cases = [attach_clean(n, taps, words) for n in terms]
        committed = []
        for case in cases:
            for family in FAMILIES:
                guesses, effects = {}, []
                for mode in range(4):
                    partial = predict(case, family, mode, fitted, models)
                    guesses.update({(method, mode): state for method, state in partial.items()})
                    effects.append(direct_forecasts(case, family, mode, fitted))
                committed.append(
                    dict(
                        history=case["info"]["history"],
                        family=family,
                        predicted=guesses,
                        direct={k: torch.stack([e[k] for e in effects]) for k in KINDS},
                    )
                )
        prediction_path = root / "committed.pt"
        with prediction_path.open("xb") as sink:
            torch.save(committed, sink)
        # Drop the on-the-fly forecasts. The replay consumes just the committed
        # predictions and the clean/donor snapshots, with no edited context.
        del committed
        frozen_predictions = torch.load(prediction_path, weights_only=True)
        case_by_name = {c["info"]["history"]: c for c in cases}
        with (root / "test.jsonl").open("x", buffering=1) as sink:
            for replay in frozen_predictions:
                word, family = replay["history"], replay["family"]
                case = case_by_name[word]
                programs = [
                    ((method, i), assignments(family, i) if method == "target" else None)
                    for method in METHODS
                    for i in range(4)
                ]
                observed = packet(
                    circuit,
                    case,
                    heads["post"],
                    programs,
                    replay["predicted"],
                    fitted["coordinates"]["directions"],
                )
                trimmed = {k: v for k, v in observed.items() if k not in ("states", "messages")}
                message = observed["messages"]
                # Keep separate per-port and per-channel L2 errors for late versus
                # early payload fidelity, in units of each true message movement.
                trimmed["messages"] = message.norm(dim=(-3, -1))
                trimmed["message_elements"] = message.square().sum(-1)
                write(sink, jsonable(dict(history=word, family=family, direct=replay["direct"], **trimmed)))
                print("Clean-only payload replay", family, word, flush=True)
