"""Check two single-reader candidates selected without using held-out continuation effects."""

import argparse
import json
from pathlib import Path

import torch

from inkling_mode_bit import write
from inkling_reassess import Replay, SITE, baselines, directions, orthogonal_writer
from inkling_reassess_clean import load_inputs
from phase0.analysis.inkling import budget


def select(replays, ranking):
    rows = [r for r in replays if r["role"] == "effects" and r["arm"] == "writer"]
    scores = {}
    for i, name in ranking["ordered"]:
        key = f"{i}.{name}.input"
        distances = []
        for r in rows:
            reference = torch.tensor(r["target"][0])
            measured = torch.tensor(r["sites"]["verify"][key])
            distances.append(float((reference - measured).abs().sum() / 2))
        scores[i, name] = sum(distances) / len(distances)
    attribution = next(tuple(site) for site in ranking["ordered"] if tuple(site) != SITE)
    geometry = min((s for s in scores if s not in (SITE, attribution)), key=scores.get)
    return [
        dict(label="first_value", site=SITE, training_target_tv=scores[SITE]),
        dict(label="mask_rank", site=attribution, training_target_tv=scores[attribution]),
        dict(label="geometry", site=geometry, training_target_tv=scores[geometry]),
    ]


@torch.no_grad()
def evaluate(sim, rows, anchors, chosen, out, ranking):
    base = baselines(sim, rows, {h for pair in anchors for h in pair})
    with (out / "extra_sites.jsonl").open("x", buffering=1) as sink:
        for a, b in anchors:
            clean = sim.lane("identity", base[a]["writer"])
            altered = sim.lane("writer", base[b]["writer"])
            start = sim.prefill(rows[a], sim.repeats([clean, altered]))
            for spec in chosen:
                site = tuple(spec["site"])
                key = site[0], f"{site[1]}.input"
                axis, null = sim.split_delta(key, start["sites"][key][1] - start["sites"][key][0])
                configurations = [
                    (
                        [
                            clean,
                            altered,
                            sim.lane("v_remove_axis", altered["writer"], site=site, delta=-axis),
                            sim.lane("v_remove_null", altered["writer"], site=site, delta=-null),
                            sim.lane("v_insert_axis", clean["writer"], site=site, delta=axis),
                            sim.lane("v_insert_null", clean["writer"], site=site, delta=null),
                        ],
                        False,
                    ),
                    ([clean, altered, sim.lane("restore_v", altered["writer"], sim.vector(site))], True),
                ]
                primary = None
                for options, restore in configurations:
                    pref = sim.prefill(
                        rows[a], sim.repeats(options), payload=base[a]["payload"] if restore else None
                    )
                    branches = sim.reports(rows[a], pref, options, base[a])
                    current = torch.tensor(branches[0]["native"])
                    if primary is None:
                        primary = current
                    for j, r in enumerate(branches):
                        if restore and j < 2:
                            continue
                        r.update(
                            recipient=a,
                            donor=b,
                            role="anchor",
                            goal=rows[a]["truth"].cpu().tolist(),
                            target=rows[b]["truth"].cpu().tolist(),
                            candidate=spec["label"],
                            input_edit_layer=site[0],
                            input_edit_channel=site[1],
                            axis_norm=float(axis.norm()),
                            null_norm=float(null.norm()),
                            layout_drift=float((current - primary).abs().max()),
                            batch_writer_native=branches[1]["native"],
                            batch_writer_posterior=branches[1]["posterior"],
                            batch_writer_site=branches[1]["sites"]["verify"][f"{site[0]}.{site[1]}.input"],
                            batch_clean_site=branches[0]["sites"]["verify"][f"{site[0]}.{site[1]}.input"],
                        )
                        write(sink, r)
                print("Selected reader replay", a, b, spec["label"], site, flush=True)
            selected = torch.zeros(len(sim.units))
            selected[ranking["indices"][:8]] = 1
            random = []
            for seed in (3479, 7191):
                mask = torch.zeros_like(selected)
                mask[torch.randperm(len(mask), generator=torch.Generator().manual_seed(seed))[:8]] = 1
                random.append(mask)
            masks = [
                [
                    ("learned8", selected),
                    ("complement8", 1 - selected),
                    *[(f"random8_{i}", m) for i, m in enumerate(random)],
                ],
                [("restore_all", torch.ones_like(selected))],
            ]
            for pack in masks:
                options = [
                    clean,
                    altered,
                    *[sim.lane(label, altered["writer"], mask) for label, mask in pack],
                ]
                pref = sim.prefill(rows[a], sim.repeats(options), payload=base[a]["payload"])
                branches = sim.reports(rows[a], pref, options, base[a])
                for r in branches[2:]:
                    r.update(
                        recipient=a,
                        donor=b,
                        role="anchor",
                        candidate="mask_same_batch",
                        goal=rows[a]["truth"].cpu().tolist(),
                        target=rows[b]["truth"].cpu().tolist(),
                        batch_writer_native=branches[1]["native"],
                        batch_writer_posterior=branches[1]["posterior"],
                    )
                    write(sink, r)
            print("Matched-batch masks", a, b, flush=True)


@torch.no_grad()
def duplicate_test(sim, rows, replays, out):
    held = [r for r in replays if r["role"] in ("anchor", "close") and r["arm"] == "writer"]
    with (out / "duplicate_controls.jsonl").open("x", buffering=1) as sink:
        for r in held:
            row = rows[r["recipient"]]
            a, b = torch.tensor(r["clean_writer"]), torch.tensor(r["writer"])
            null = orthogonal_writer(sim, a, b - a)
            choices = [sim.lane(k, w) for k, w in (("identity", a), ("writer", b), ("complement", null))]
            pref = sim.prefill(row, choices + choices, capture=False)
            _, z = sim.follow(row, pref, list(range(len(choices) * 2)))
            p = z[..., row["ids"]].softmax(-1).cpu()
            mass = z.softmax(-1)[..., row["ids"]].sum(-1).cpu()
            writer = pref["states"][:3, 2:4].float()
            belief = torch.stack(
                [torch.stack([head(x)[0].softmax(0) for x in writer]).cpu() for head in sim.heads[:2]]
            )
            write(
                sink,
                dict(
                    role=r["role"],
                    recipient=r["recipient"],
                    donor=r["donor"],
                    arm=("identity", "writer", "orthogonal"),
                    native=p[:3].tolist(),
                    candidate_mass=mass[:3].tolist(),
                    head_beliefs=belief.tolist(),
                    tv_duplicate=((p[:3] - p[3:]).abs().sum(-1) / 2).tolist(),
                    norm_ratio=float((writer[2] - writer[0]).norm() / (writer[1] - writer[0]).norm()),
                ),
            )
    print("Finished paired duplicate controls", len(held), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("site_heads", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--duplicates-only", action="store_true")
    a = p.parse_args()
    replay = [json.loads(x) for x in (a.out / "replays.jsonl").read_text().splitlines()]
    mask = json.loads((a.out / "mask.json").read_text())
    model, rows, heads, anchors = load_inputs(a.manifest, a.prior)
    fitted = torch.load(a.site_heads, map_location="cpu", weights_only=True)
    sim = Replay(model, heads, fitted)
    with budget(model, 3):
        if a.duplicates_only:
            duplicate_test(sim, rows, replay, a.out)
        else:
            chosen = select(replay, mask)
            (a.out / "extra_plan.json").write_text(json.dumps(chosen, indent=2) + "\n")
            evaluate(sim, rows, directions([dict(pair=p) for p in anchors]), chosen, a.out, mask)


if __name__ == "__main__":
    main()
