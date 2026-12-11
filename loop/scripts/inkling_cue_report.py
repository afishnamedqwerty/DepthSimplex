"""Summarize native cue-cache masks and the independent activation oracle."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def paired_replays(path):
    rows = read(path / "hard_replays.jsonl")
    clean = {(r["group"], r["family"], r["alias"], r["bit"]): r for r in read(path / "qualification.jsonl")}
    key = lambda r: (r["group"], r["family"], r["recipient_mode"])
    full = {key(r): r for r in rows if r["condition"] == "full"}
    assert len({(*key(r), r["condition"]) for r in rows}) == len(rows)
    results = []
    for r in rows:
        group, family, mode = key(r)
        f = full[group, family, mode]
        delta = [a - b for a, b in zip(r["edited"], r["clean"], strict=True)]
        ref = [a - b for a, b in zip(f["edited"], f["clean"], strict=True)]
        gain = [delta[b] * (1 - 2 * (1 ^ (b ^ mode))) for b in (0, 1)]
        flips = [r["greedy"][b] == r["ids"][1 ^ (mode ^ b)] for b in (0, 1)]
        clean_top = all(clean[group, family, mode * 2, b]["exact_top"] for b in (0, 1))
        complete = clean_top and all(flips) and min(r["mass"]) >= 0.35 and r["source_mode"] != mode
        results.append(
            dict(
                group=group,
                family=family,
                mode=mode,
                condition=r["condition"],
                split=r["split"],
                gain=mean(gain),
                error=mean(abs(x - y) for x, y in zip(delta, ref, strict=True)),
                full=mean(abs(v) for v in ref),
                interaction=abs((delta[0] - delta[1]) - (ref[0] - ref[1])),
                positive_branches=sum(x > 0 for x in gain),
                flips=sum(flips),
                complete=complete,
                ref_drift=r["reference_drift"],
            )
        )
    return results, clean


def summarize(out):
    effects, clean = paired_replays(out)
    groups = defaultdict(set)
    for r in clean.values():
        if r["eligible"]:
            groups[r["split"], r["family"]].add(r["group"])
    tested = defaultdict(list)
    for r in effects:
        if r["split"] != "test":
            continue
        condition = r["condition"].split("_")[0] if r["condition"].startswith("random") else r["condition"]
        for scope in ("all", r["family"], f"{r['family']}.{r['mode']}"):
            tested[scope, condition].append(r)
    stats = {}
    for (scope, arm), rows in tested.items():
        error = mean(r["error"] for r in rows)
        target = mean(r["full"] for r in rows)
        stats.setdefault(scope, {})[arm] = dict(
            n=len(rows),
            groups=len({r["group"] for r in rows}),
            gain=mean(r["gain"] for r in rows),
            mean_delta_error=error,
            interaction_error=mean(r["interaction"] for r in rows),
            recovery=1 - error / max(target, 1e-12),
            flips=sum(r["flips"] for r in rows),
            factorial=sum(r["complete"] for r in rows),
        )
    return dict(
        qualification={".".join(k): sorted(v) for k, v in groups.items()},
        rank=json.loads((out / "mask.json").read_text()),
        replay_rows=len(effects),
        screen_drift=max(r["screen_drift"] or 0 for r in clean.values()),
        reference_drift=max(r["ref_drift"] for r in effects),
        heldout=stats,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    (out / "summary.json").write_text(json.dumps(summarize(out), indent=2) + "\n")


if __name__ == "__main__":
    main()
