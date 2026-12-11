"""Audit pass involvement and omitted-reader effects on precommitted natural event pairs."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from inkling_native_ledger import (
    Circuit,
    LENGTH,
    STEPS,
    WIDTH,
    cot_rows,
    event_mask,
    measurements,
    schedule,
    write,
)
from inkling_native_ledger_score import row_files
from inkling_parity_belief import PREFIX
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget, load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--written-cap", type=int, default=192)
    args = p.parse_args()
    root = args.root
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    frozen = json.loads((root / "frozen.json").read_text())
    nominations = row_files(root, "nominations")
    weights = torch.load(root / "decoders.pt", weights_only=True)
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    prefix, ids = candidate_ids(tok, PREFIX, "ABC")
    model = load_checkpoint(frozen["checkpoint"], settings["packed_snapshot"])
    circuit = Circuit(model, prefix[None].to(model.device), ids)
    sites = torch.arange(len(circuit.sites))
    passes = torch.tensor([p for p, _ in circuit.sites])
    end = {
        "all": slice(None),
        "pass1": sites[passes == 1],
        "pass2": sites[passes == 2],
        "pass3": sites[passes == 3],
        "passes12": sites[passes <= 2],
        "passes23": sites[passes >= 2],
    }
    starts = {name: 1 + 4 * i for i, name in enumerate(end)}
    with (
        budget(model, 3),
        (root / "pass_audit.jsonl").open("x", buffering=1) as out,
        (root / "site_audit.jsonl").open("x", buffering=1) as site_out,
    ):
        for w in frozen["cot_histories"]:
            pair = nominations[w]["pairs"]["masked"]
            masks = torch.zeros((WIDTH, STEPS, len(sites), LENGTH), dtype=torch.bool)
            for name, group in end.items():
                schedule(masks, starts[name], pair, group)
            measured = measurements(circuit, w, masks, weights["heads"])
            write(out, dict(history=w, starts=starts, measured=measured))
            masks = torch.zeros_like(masks, dtype=torch.float32)
            lane_map = {}
            dose_first = 1 + 2 * (len(frozen["masked"]) + 1)
            for slot, i in enumerate(pair):
                event = frozen["events"][i]
                start = 1 + slot * (len(frozen["masked"]) + 1)
                union = dose_first + 4 + slot
                event_mask(masks[start], event, slice(None))
                event_mask(masks[union], event, weights["masked"]["mask"])
                lane_map[str(i)] = dict(full=start, union=union, individual={}, doses={})
                for lane, site in enumerate(frozen["masked"], start + 1):
                    event_mask(masks[lane], event, site)
                    lane_map[str(i)]["individual"][site] = lane
                for k, fraction in enumerate((0.25, 0.5)):
                    lane = dose_first + 2 * slot + k
                    event_mask(masks[lane], event, slice(None))
                    masks[lane] *= fraction
                    lane_map[str(i)]["doses"][fraction] = lane
            measured = measurements(circuit, w, masks, weights["heads"])
            write(site_out, dict(history=w, lanes=lane_map, measured=measured))
            print("Pass groups replayed", w, flush=True)
    with budget(model, 3), (root / "rank_audit.jsonl").open("x", buffering=1) as out:
        ranks = ("attention", "write", "recency")
        starts = {name: (1 + 8 * i, 5 + 8 * i) for i, name in enumerate(ranks)}
        for w in frozen["histories"]["test"]:
            masks = torch.zeros((WIDTH, STEPS, len(sites), LENGTH), dtype=torch.bool)
            for name, (target, forecast) in starts.items():
                pair = nominations[w]["pairs"][name]
                schedule(masks, target, pair, slice(None))
                schedule(masks, forecast, pair, weights["masked"]["mask"])
            measured = measurements(circuit, w, masks, weights["heads"])
            write(out, dict(history=w, starts=starts, measured=measured))
            print("Precommitted baseline ranks replayed", w, flush=True)
    with budget(model, 3):
        cot_rows(
            model,
            tok,
            frozen["cot_histories"],
            root / "written_direct.jsonl",
            args.written_cap,
            effort="none",
            batch_size=len(frozen["cot_histories"]),
            compact=True,
        )


if __name__ == "__main__":
    main()
