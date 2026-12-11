"""Run frozen route scopes, a matched decoder test, and writer geometry interventions."""

import json

import torch
from torch.nn import functional as F

from inkling_native_ledger import EVENTS, local_source_fit, p_read, record_ledger, references, write
from inkling_writer_groups import (
    NREADERS,
    RECIPES,
    STEPS,
    add_group,
    execute,
    jsonable,
    load_circuit,
    nominees,
    partition_projections,
    passive_features,
    plan_info,
    program,
    taps_for,
)
from inkling_writer_groups_fit import predict, route_scores, scope
from phase0.analysis.inkling import budget


def verified_local(packet, scopes):
    labels = packet["labels"]
    used, messages, duplicate = packet["used"], packet["changed_messages"], packet["used_identity"]
    result = {}
    for name, active in scopes.items():
        store = {}
        for recipe in RECIPES:
            a, b, c = [
                labels.index((key, recipe)) for key in ("writer", name + "_restore", name + "_install")
            ]
            direct = used[c] - used[0]
            cut = used[a] - used[b]
            length = torch.minimum(direct.norm(dim=-1), cut.norm(dim=-1))
            local_floor = (5 * duplicate).clamp_min(0.02)
            cosine = F.cosine_similarity(direct, cut, dim=-1)
            message = (messages[c] > 0.02) & (messages[b] < 0.002)
            ok = active & message & (length > local_floor) & (cosine >= 0.7)
            store[recipe] = [
                dict(
                    update=4 + t,
                    reader_site=12 + r,
                    cosine=float(cosine[t, r]),
                    projected_install=direct[t, r].tolist(),
                    projected_cut=cut[t, r].tolist(),
                )
                for t, r in ok.nonzero().tolist()
            ]
        result[name] = store
    return result


def acquire(circuit, heads, case, scopes, capture):
    lanes = program()
    for name, selected in scopes.items():
        add_group(lanes, name, selected)
    packet = execute(circuit, heads, case, lanes, capture=capture)
    record = {k: packet[k] for k in ("groups", "mass", "clean", "identity")}
    if capture:
        record["local_edges"] = verified_local(packet, scopes)
    return record


def diagnostic(circuit, heads, case, projections, writer, matched_writer=False, control_plane=False):
    lanes = program()
    for method in ("geometry", "fiber", "left_block", "right_block"):
        lanes.extend((method, r, None) for r in RECIPES)
    pulses = torch.ones((STEPS, NREADERS), dtype=torch.bool)
    pulses[2:] = False
    if not control_plane:
        add_group(lanes, "pulses", pulses, both=False)
    packet = execute(
        circuit, heads, case, lanes, projections=projections, capture=True, matched_writer=matched_writer,
        control_plane=control_plane,
    )
    out = {k: packet[k] for k in ("groups", "mass", "clean", "identity")}
    # Verify the actual, quantized writer state after intervention, rather than
    # assuming the construction preserves the chart numerically.
    chart = torch.stack(
        [
            torch.stack([p_read(packet["actual_writers"][:, :, j], h[j]) for j in range(2)], dim=2)
            for h in writer
        ],
        dim=1,
    )
    measured = {}
    for method in ("writer", "geometry", "fiber"):
        idx = [packet["labels"].index((method, r)) for r in RECIPES]
        measured[method] = chart[idx] - chart[0]
    out["writer_chart_moves"] = measured
    if control_plane:
        out["control_plane"] = packet["control_plane"]
    return out


def semantic_records(tap, lab, words, case):
    idx = case["tap_index"]
    sites = torch.arange(12, 24)
    reads = record_ledger(tap, {"mask": sites}, idx, lab)
    observed = []
    for t, donor in enumerate(case["donors"]):
        j = case["sources"][t]
        event = EVENTS.index((t, j))
        donor_reads = record_ledger(tap, {"mask": sites}, words.index(donor), lab)
        observed.append(
            dict(
                update=t + 4,
                source_position=j + 1,
                recipient_symbol=case["history"][j],
                recipient_decoded=reads[event]["source_symbol"],
                recipient_prefix_estimate=reads[event]["source_reference_estimate"],
                donor_symbol=donor[j],
                donor_decoded=donor_reads[event]["source_symbol"],
                donor_prefix_estimate=donor_reads[event]["source_reference_estimate"],
            )
        )
    return observed


def previously_captured(path):
    if not path.exists():
        return {}
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    rows = {row["history"]: row for row in lines}
    if len(lines) != len(rows):
        raise ValueError(f"Duplicate committed histories in {path}")
    return rows


def evaluate(root):
    cfg = json.loads((root / "frozen.json").read_text())
    weights = torch.load(root / "fit.pt", weights_only=True)
    labels = torch.load(root / "heads.pt", weights_only=True)
    circuit, revision = load_circuit()
    if revision != cfg["checkpoint"]:
        raise ValueError("Checkpoint changed after training")
    projections = partition_projections(labels["writer"])
    groups = cfg["pools"]
    oracle = local_source_fit({"writes": labels["oracle"]}, groups["fit"], torch.arange(12, 24))
    with budget(circuit.model, 3):
        for role, amount in (("calibrate", 16), ("test", 24)):
            clean = taps_for(circuit, groups, (role,))[role]
            cases = nominees(clean, groups[role], labels["writer"], amount)
            pre_path, out_path = root / f"{role}_nominations.jsonl", root / f"{role}.jsonl"
            existing, finished = previously_captured(pre_path), previously_captured(out_path)
            if set(finished) - set(existing) or set(existing) - {c["history"] for c in cases}:
                raise ValueError(f"Existing {role} records do not match the current cohort")
            with (
                pre_path.open("a", buffering=1) as pre,
                out_path.open("a", buffering=1) as output,
            ):
                tests = []
                for case in cases:
                    scores = route_scores(passive_features(case), weights["rank"])
                    a = dict(
                        dynamic4=scope(scores["dynamic"], 4),
                        dynamic8=scope(scores["dynamic"], 8),
                        fixed8=scope(scores["fixed"], 8),
                    )
                    b = dict(
                        all12=torch.ones((STEPS, NREADERS), dtype=torch.bool),
                        dynamic8=scope(scores["dynamic"], 8),
                        attention8=scope(scores["attention"], 8),
                    )
                    info = plan_info(case)
                    idx = case["tap_index"]
                    nomination = dict(
                        **info,
                        a=a,
                        b=b,
                        passive=predict({**case, "info": info}, weights["signed"]),
                        source_labels=semantic_records(clean, oracle, groups[role], case),
                        exact=references(case["history"]).tolist(),
                        belief=[p_read(clean["h"][idx], h) for h in labels["post"]],
                        native=clean["native"][idx],
                    )
                    committed = jsonable(nomination)
                    if case["history"] in existing:
                        cached = existing[case["history"]]
                        if any(cached[k] != committed[k] for k in ("donors", "sources", "a", "b")):
                            raise ValueError("The frozen donor or route changed on resume")
                    else:
                        write(pre, committed)
                    if case["history"] not in finished:
                        tests.append((case, a, b))
                for case, a, b in tests:
                    ea = acquire(circuit, labels["post"], case, a, capture=role == "test")
                    eb = acquire(circuit, labels["post"], case, b, capture=role == "test")
                    row = dict(history=case["history"], a=ea, b=eb)
                    if role == "test":
                        row["geometry"] = diagnostic(
                            circuit, labels["post"], case, projections, labels["writer"]
                        )
                    write(output, jsonable(row))
                    print("Frozen writer-group", role, "replay", case["history"], flush=True)


def matched_geometry(root, control_plane=False):
    config = json.loads((root / "frozen.json").read_text())
    labels = torch.load(root / "heads.pt", weights_only=True)
    circuit, revision = load_circuit()
    nominations = list(previously_captured(root / "test_nominations.jsonl").values())[:12]
    if len(nominations) != 12 or revision != config["checkpoint"]:
        raise ValueError(
            "The matched geometry repeat requires twelve frozen test histories and the pinned model"
        )
    names = list(dict.fromkeys(w for n in nominations for w in (n["history"], *n["donors"])))
    projections = partition_projections(labels["writer"])
    with budget(circuit.model, 3):
        captures = taps_for(circuit, {"repeat": names}, ("repeat",))["repeat"]["writers"][:, :2, :2]
        name = "matched_geometry_readers.jsonl" if control_plane else "matched_geometry.jsonl"
        with (root / name).open("x", buffering=1) as sink:
            for n in nominations:
                ids = [names.index(w) for w in (n["history"], *n["donors"])]
                case = dict(history=n["history"], sources=n["sources"], writers=captures[ids])
                row = diagnostic(
                    circuit, labels["post"], case, projections, labels["writer"], matched_writer=True,
                    control_plane=control_plane,
                )
                write(sink, jsonable(dict(history=n["history"], geometry=row)))
                print("Same-packet writer geometry", n["history"], flush=True)
