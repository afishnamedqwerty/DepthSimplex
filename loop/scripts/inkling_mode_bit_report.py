"""Score held-out XOR-style interchanges and their claim-specific controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

DONOR = {
    "raw_swap",
    "payload_swap",
    "mode_axis",
    "raw_mask",
    "cue_swap",
    "cue_core3",
    "cue_except3",
    "raw_cue_swap",
    "bit_boundary",
    "bit_boundary_cross",
    "answer_boundary",
    "answer_boundary_cross",
}
INDEPENDENT = {"raw_mask": "cue_mask", "raw_cue_swap": "cue_swap"}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def contextual_scores(out, settings):
    rows = read(out / "contextual_cue.jsonl")
    native = {(r["group"], r["alias"]): r["ids"] for r in settings["rows"]}
    table = {(r["group"], r["alias"], r["bit"], r["condition"]): r for r in rows}
    groups = sorted({r["group"] for r in rows})
    assert len(table) == len(rows) == 12 * len(groups)
    qualified = [
        g for g in groups if all(table[g, a, b, "clean"]["qualified"] for a in range(4) for b in (0, 1))
    ]
    trials = defaultdict(list)
    for g in qualified:
        for a in (0, 2):
            ids = native[g, a]
            for bit in (0, 1):
                orig = table[g, a, bit, "clean"]
                donor = table[g, a ^ 2, bit, "clean"]
                other = table[g, a, bit ^ 1, "clean"]
                edit = table[g, a, bit, "cue_swap"]
                double = table[g, a, bit ^ 1, "cue_swap"]
                assert orig["cue_id"] == donor["cue_id"] and orig["target"] != donor["target"]
                p = orig["target"]
                gain = edit["p"][1 - p] - orig["p"][1 - p]
                strict = all(
                    r["mass"] >= settings["min_candidate_mass"] and r["greedy"] == ids[t]
                    for r, t in ((orig, p), (other, 1 - p), (edit, 1 - p), (double, p))
                )
                trials[a // 2].append(
                    dict(group=g, bit=bit, gain=gain, flipped=edit["candidate"] == 1 - p, factorial=strict)
                )
    return dict(
        groups=groups,
        qualified=qualified,
        effects={
            m: dict(
                n=len(rr),
                gain=mean(r["gain"] for r in rr),
                flips=sum(r["flipped"] for r in rr),
                factorial=sum(r["factorial"] for r in rr),
            )
            for m, rr in trials.items()
        },
        trials=trials,
    )


def summarize(out, cue_controls=False):
    initial = json.loads((out / "settings.json").read_text())
    settings_name, data_name = (
        ("cue_controls_settings.json", "cue_controls.jsonl")
        if cue_controls
        else ("replay_settings.json", "replays.jsonl")
    )
    settings = json.loads((out / settings_name).read_text())
    choices = {(r["group"], r["alias"]): r["ids"] for r in initial["rows"]}
    clean = read(out / "clean.jsonl")
    records = read(out / data_name)
    table = {}
    for r in records:
        key = (r["group"], r["depth"], r["phase"], r["alias"], r["bit"], r["condition"])
        assert key not in table, key
        table[key] = r
    qualification = defaultdict(list)
    for r in clean:
        qualification[r["split"], r["depth"]].append(r)
    initial_summary = {
        f"{split}.{d}": {
            "qualified": sum(r["qualified"] for r in rows),
            "unrestricted_top": sum(r["exact_top"] for r in rows),
            "n": len(rows),
            "candidate_mass": mean(r["mass"] for r in rows),
        }
        for (split, d), rows in qualification.items()
    }
    expected = sum(
        (8 + 4 * len(phase)) * len(depths)
        for depths in settings["eligible"].values()
        for phase in settings["arms"]
    )
    assert len(table) == expected, (len(table), expected)
    paired = defaultdict(list)
    identity = []
    clean_witness, bit_witness = defaultdict(list), defaultdict(list)
    for g, depths in settings["eligible"].items():
        g = int(g)
        for d in depths:
            for phase, names in enumerate(settings["arms"]):
                for alias in (0, 2):
                    for b in (0, 1):
                        c = table[g, d, phase, alias, b, "clean"]
                        donor = table[g, d, phase, alias ^ 2, b, "clean"]
                        bit = table[g, d, phase, alias, b ^ 1, "clean"]
                        p = c["target"]
                        native_ids = choices[g, alias]
                        if phase == 0:
                            for k, v in c["mode_scores"]["verify"].items():
                                clean_witness[d, k].append(
                                    (donor["mode_scores"]["verify"][k] - v) * (1 - 2 * c["mode"]) > 0
                                )
                            for k, v in c["bit_scores"]["verify"].items():
                                bit_witness[d, k].append(
                                    (bit["bit_scores"]["verify"][k] - v) * (1 - 2 * b) > 0
                                )
                        for n in names:
                            x = table[g, d, phase, alias, b, n]
                            dbl = table[g, d, phase, alias, b ^ 1, n]
                            if n == "identity":
                                identity.append(abs(x["p"][0] - c["p"][0]))
                            target = 1 - p if n in DONOR else p
                            assert x["measured_target"] == target
                            gain = x["p"][1 - p] - c["p"][1 - p]
                            natural = donor["p"][1 - p] - c["p"][1 - p]
                            base = (
                                table.get((g, d, phase, alias, b, INDEPENDENT.get(n, n)), c)
                                if n in INDEPENDENT
                                else c
                            )
                            row = dict(
                                group=g,
                                depth=d,
                                condition=n,
                                alias=alias,
                                bit=b,
                                clean_qualified=c["qualified"] and donor["qualified"] and bit["qualified"],
                                native=x["greedy"] == native_ids[target],
                                candidate=x["candidate"] == target,
                                gain=gain,
                                natural=natural,
                                projection=gain / natural if natural > 0.05 else None,
                                incremental=x["p"][1 - p] - base["p"][1 - p],
                                mode_only=x["candidate"] == 1 - p,
                                double=dbl["candidate"] == p,
                                factorial=all(
                                    q["mass"] >= initial["min_candidate_mass"]
                                    and q["greedy"] == native_ids[t]
                                    for q, t in ((c, p), (bit, 1 - p), (x, 1 - p), (dbl, p))
                                ),
                                double_tv=abs(dbl["p"][p] - c["p"][p]),
                                raw_norm=x["edit_norm"]["raw"],
                                payload_norm=x["edit_norm"]["payload"],
                                mode_trace={
                                    k: (x["mode_scores"]["verify"][k] - v) * (1 - 2 * c["mode"])
                                    for k, v in c["mode_scores"]["verify"].items()
                                },
                                bit_change={
                                    k: abs(x["bit_scores"]["verify"][k] - v)
                                    for k, v in c["bit_scores"]["verify"].items()
                                },
                            )
                            paired[n, d].append(row)
    effects = {}
    for (n, d), rr in paired.items():
        vv = [r for r in rr if r["clean_qualified"]]
        if not vv:
            continue
        effects.setdefault(n, {})[d] = dict(
            n=len(vv),
            excluded=len(rr) - len(vv),
            groups=len({r["group"] for r in vv}),
            unrestricted_target=sum(r["native"] for r in vv),
            conditional_target=sum(r["candidate"] for r in vv),
            toward=sum(r["gain"] > 0 for r in vv),
            gain=mean(r["gain"] for r in vv),
            natural=mean(r["natural"] for r in vv),
            projection=mean(r["projection"] for r in vv if r["projection"] is not None),
            incremental=mean(r["incremental"] for r in vv),
            mode_only=sum(r["mode_only"] for r in vv),
            double=sum(r["double"] for r in vv),
            factorial=sum(r["factorial"] for r in vv),
            double_tv=mean(r["double_tv"] for r in vv),
            raw_norm=mean(r["raw_norm"] for r in vv),
            payload_norm=mean(r["payload_norm"] for r in vv),
            mode_trace={k: mean(r["mode_trace"][k] for r in vv) for k in vv[0]["mode_trace"]},
            bit_change={k: mean(r["bit_change"][k] for r in vv) for k in vv[0]["bit_change"]},
        )
    summary = dict(
        clean=initial_summary,
        eligible=settings["eligible"],
        records=len(table),
        identity_max_candidate_change=max(identity, default=0),
        mode_witness={f"{d}.{k}": [sum(v), len(v)] for (d, k), v in clean_witness.items()},
        bit_witness={f"{d}.{k}": [sum(v), len(v)] for (d, k), v in bit_witness.items()},
        effects=effects,
        trials=[r for rows in paired.values() for r in rows],
    )
    if cue_controls and (out / "contextual_cue.jsonl").exists():
        summary["same_token_context"] = contextual_scores(out, initial)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cue-controls", action="store_true")
    a = p.parse_args()
    report = summarize(a.out, a.cue_controls)
    path = "cue_controls_summary.json" if a.cue_controls else "summary.json"
    (a.out / path).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
