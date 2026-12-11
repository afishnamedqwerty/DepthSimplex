"""Recover Mess3 evidence from summed writes and precommit fresh-suffix causal traces."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_heldout_sources import BELIEFS, FOLDS, SYMBOLS, choose_pairs
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_three_pass_audit import ALPHABET, PREFIXES, packed, qualifies
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit, weighted_reads
from phase0.analysis.inkling import budget

PATHS = ("AB", "AC", "CA", "CB")
CALIBRATION_SYMBOL = "B"
SCAN = ("home", "first", "second", "mosaic", "complement", "repeat")
SCHEDULES = {
    "identity": (0, 0), "ordered": (1, 2), "reverse": (2, 1), "drop_first": (0, 2),
    "drop_second": (1, 0), "persistent": (1, 1), "mosaic": (3, 3), "complement": (4, 4), "repeat": (0, 0),
}
METHODS = ("home", "direct", "head", "rounded_head", "rank4", "rank12", "rounded_rank12", "random12")
CONTRASTS = {"whole": "identity", "removal_first": "drop_first", "removal_second": "drop_second", "order": "reverse"}
MINIMUM = (0.005, 0.015)
SEED = 26048
POSTERIORS = BELIEFS[:, 1:]


def encode_roots(bank, seed):
    """Learn a separate value subspace for each position on other source prefixes."""
    rng = torch.Generator().manual_seed(seed)
    pca, random = [], []
    for v in bank.float().permute(2, 0, 1, 3):
        x = v.flatten(1)
        x = x - x.mean(0)
        _, s, vh = torch.linalg.svd(x.cpu(), full_matrices=False)
        keep = min(12, int((s > s[0] * 1e-5).sum()))
        pca.append(vh[:keep].T.contiguous().to(bank.device))
        q, _ = torch.linalg.qr(torch.randn(x.shape[1], keep, generator=rng))
        random.append(q.to(bank.device))
    return {"rank4": [q[:, :4] for q in pca], "rank12": pca, "random12": random}


def fit_chart(banks, slots, keep):
    """Use a new held-prefix split for all evidence-coordinate heads."""
    y = torch.cat((POSTERIORS, torch.nn.functional.one_hot(SYMBOLS, 3).float()), -1)
    heads = []
    for i in range(3):
        x = torch.cat([banks[s][keep, :, i].float().flatten(1) for s in slots], dim=1)
        mark = y[keep.cpu(), i].to(x)
        center, target = x.mean(0), mark.mean(0)
        z = x - center
        strength = z.square().sum() / len(z) * .001
        w = z.T @ torch.linalg.solve(z @ z.T + strength.clamp_min(1e-6) * torch.eye(len(z), device=z.device),
                                     mark - target)
        heads.append((center, w, target))
    return heads


def semantic_chart(values, slots, chart, truths):
    """Decode position-specific beliefs and symbol evidence without the edited label."""
    result = []
    for i, (center, w, target) in enumerate(chart):
        x = torch.cat([values[s][:, :, i].float().flatten(1) for s in slots], dim=1)
        prediction = (x - center) @ w + target
        p = prediction[:, :3].clamp_min(0)
        p /= p.sum(1, keepdim=True).clamp_min(1e-8)
        label_map = list(dict.fromkeys(name[:i + 1] for name in PREFIXES))
        ix = [next(j for j, x in enumerate(PREFIXES) if x.startswith(k)) for k in label_map]
        ref = POSTERIORS[ix, i].to(x)
        distance = (p[:, None] - ref).abs().sum(-1) / 2
        _, best = distance.topk(2, largest=False, dim=1)
        mark = [None if row[i] is None else PREFIXES[row[i]][:i + 1] for row in truths]
        result.append(dict(
            estimated_belief=p.tolist(), nearest_prefix=[label_map[k] for k in best[:, 0].tolist()],
            nearest_distance=distance.gather(1, best[:, :1]).flatten().tolist(),
            symbol=[ALPHABET[k] for k in prediction[:, 3:].argmax(1).tolist()],
            true_prefix=mark, true_belief=[None if x is None else ref[label_map.index(x)].tolist() for x in mark],
        ))
    return result


class ScanEdit:
    def __init__(self, mosaic):
        self.mosaic = mosaic

    def values(self, slot, weights, gate, projection, output_weight, clean, donor):
        found = donor.clone()
        found[3, :, 2] = self.mosaic[slot][0, :, 2]
        loc = slice(4, 5)
        found[loc] = matched_value_edit(weights[loc], gate[loc], projection, output_weight.float(),
                                        clean[loc], donor[loc], torch.full((1,), 2, device=weights.device))
        return found

    def write(self, slot, value):
        return value


def head_inverse(weights, values, kv, width):
    """Invert the three equation rows supplied by each group of three query heads."""
    batch, heads, npos = weights.shape
    n = heads // kv
    matrices = weights.float().reshape(batch, kv, n, npos)
    outputs = values.float().reshape(batch, kv, n, width)
    if n != npos:
        raise ValueError("This head-space inversion uses three positions and three heads per group")
    singular = torch.linalg.svdvals(matrices)
    inv = torch.linalg.pinv(matrices, rtol=1e-7)
    payload = inv @ outputs
    return payload, (singular[..., 0] / singular[..., -1].clamp_min(1e-16)).max(1).values


def projected_decoder(weights, gate, matrix, anchor, basis):
    """Forward operator for a position-specific low-rank prior and one summed sensor."""
    b, h, n = weights.shape
    kv, _, width = anchor.shape
    repeat = h // kv
    operator = []
    for pos in range(n):
        q = basis[pos]
        lifted = q.reshape(kv, width, q.shape[-1]).repeat_interleave(repeat, 0)
        scale = weights[:, :, pos, None].float() * gate.float().reshape(b, h, width)
        operator.append((scale[..., None] * lifted[None]).flatten(1, 2))
    a = matrix.float() @ torch.cat(operator, -1)
    return a, [q.shape[-1] for q in basis]


def summed_solve(operator, observed, baseline, root, sizes, anchor):
    delta = observed - baseline
    if operator.shape[-1] == 0:
        return anchor.expand(len(observed), -1, -1, -1), torch.zeros(len(observed), device=observed.device)
    scale = operator.norm(dim=1).clamp_min(1e-12)
    a = operator / scale[:, None]
    # Solve in the measured space with column equilibration and a small fixed ridge.
    ata = a.transpose(-1, -2) @ a
    eye = torch.eye(ata.shape[-1], device=ata.device)
    coef = torch.linalg.solve(ata + 1e-5 * eye, a.transpose(-1, -2) @ delta[..., None])[..., 0] / scale
    reconstruct = torch.stack([c @ q.T for c, q in zip(coef.split(sizes, dim=1), root, strict=True)], 2)
    _, kv, n, width = anchor.shape
    recovered = anchor + reconstruct.reshape(len(observed), kv, width, n).transpose(-1, -2)
    relfit = ((operator @ coef[..., None])[..., 0] - delta).norm(dim=1) / delta.norm(dim=1).clamp_min(1e-8)
    return recovered, relfit


class SummedObserver:
    def __init__(self, anchors, roots):
        self.anchors, self.roots = anchors, roots
        self.values, self.metrics, self.sums = {}, {}, {}

    def at(self, slot):
        def observe(weights, gate, matrix, used):
            # The amnesic sensors receive only the sum of the designated group's contribution.
            total = weighted_reads(weights, used).sum(1)
            self.sums[slot] = (weights, total)
            observed = (total * gate) @ matrix.float().T
            anchor = self.anchors[slot]
            home = anchor.expand_as(used)
            baseline_heads = weighted_reads(weights, home).sum(1)
            baseline = (baseline_heads * gate) @ matrix.float().T
            kv, width = used.shape[1], used.shape[3]
            full, cond = head_inverse(weights, total, kv, width)
            rounded, _ = head_inverse(weights, total.bfloat16().float(), kv, width)
            recovered = dict(home=home, direct=used, head=full.to(used), rounded_head=rounded.to(used))
            diagnostics = dict(condition=cond.tolist(), residual={})
            for mode, root in self.roots[slot].items():
                operator, sizes = projected_decoder(weights, gate, matrix, anchor[0], root)
                payload, fit = summed_solve(operator, observed, baseline, root, sizes, anchor)
                recovered[mode] = payload.to(used)
                diagnostics["residual"][mode] = fit.tolist()
                if mode == "rank12":
                    payload, fit = summed_solve(operator, observed.bfloat16().float(), baseline, root, sizes, anchor)
                    recovered["rounded_rank12"] = payload.to(used)
                    diagnostics["residual"]["rounded_rank12"] = fit.tolist()
            relative = (used.float() - home.float()).flatten(1).norm(dim=1).clamp_min(1e-8)
            diagnostics["relative_payload_error"] = {
                name: ((val.float() - used.float()).flatten(1).norm(dim=1) / relative).tolist()
                for name, val in recovered.items()
            }
            self.values[slot] = recovered
            self.metrics[slot] = diagnostics
        return observe


def projected_endpoint(node):
    return torch.cat((node["native"], node["post_check"]), dim=1)


@torch.no_grad()
def replay(model, reader, row, heads, start, slots, payload, *, physical):
    device = model.device
    n = len(PATHS)
    idx = torch.zeros(len(SCHEDULES) * n, dtype=torch.long)
    cache = fork_cache(start, idx, device)
    alpha = torch.zeros(len(reader.layers), device=device)
    result = []
    for t in range(2):
        schedule = torch.tensor([st[t] for st in SCHEDULES.values()], device=device).repeat_interleave(n)
        values = packed(payload, schedule)
        tokens = torch.tensor([row["ids"][ALPHABET.index(p[t])] for p in PATHS], device=device)
        tokens = tokens.repeat(len(SCHEDULES))[:, None]
        if physical:
            overwrite(cache, row, slots, values, field="values")
            hidden, logits, cache = read_forward(model, tokens, cache=cache, use_cache=True)
        else:
            hidden, logits, cache, _ = reader.forward(tokens, cache, positions(row), source=values, alpha=alpha,
                                                      capture=False)
        node = endpoint(logits, hidden, row, heads, t + 1)
        for name in ("native", "post", "post_check", "mass"):
            torch.testing.assert_close(node[name][:n], node[name][-n:], atol=1e-6, rtol=0)
        result.append(node)
    return result


@torch.no_grad()
def capture_case(model, reader, rows, banks, slots, case):
    rank, fold, home, first, second, mosaic, last = case
    device = model.device
    receiver = PREFIXES[home] + last
    row = rows[receiver]
    _, _, start = read_forward(model, row["tokens"][None], use_cache=True)
    base = columns(start, row, slots)
    known = [home, first, second, first, first, home]
    target = {s: torch.cat([banks[PREFIXES[i] + last][s] for i in known]).to(device) for s in slots}
    anchor = {s: base[s, "values"] for s in slots}
    for s in slots:
        target[s][[0, 5]] = anchor[s]
    pool = {s: torch.cat([banks[p + last][s] for p in PREFIXES]).to(device) for s in slots}
    keep = (FOLDS != fold).to(device)
    roots = {s: encode_roots(pool[s][keep], SEED + s) for s in slots}
    sent = {s: banks[PREFIXES[mosaic] + last][s].to(device) for s in slots}
    observer = SummedObserver(anchor, roots)
    token = torch.full((len(SCAN), 1), row["ids"][ALPHABET.index(CALIBRATION_SYMBOL)], device=device)
    cache = fork_cache(start, torch.zeros(len(SCAN), dtype=torch.long), device)
    _, _, scan_cache, _ = reader.forward(
        token, cache, positions(row), source={(s, "values"): target[s] for s in slots},
        alpha=torch.zeros(len(reader.layers), device=device), tap=ScanEdit(sent), capture=False,
        observers={s: observer.at(s) for s in slots},
    )
    truth = torch.tensor([[home]*3, [first]*3, [second]*3, [first, first, mosaic], [-1]*3, [home]*3])
    truth_rows = [[None if x < 0 else x for x in r] for r in truth.tolist()]
    names = dict(id=f"{receiver}/{rank}/{fold}", receiver=receiver, fold=fold)
    return names, row, start, observer, pool, keep, truth_rows, token, scan_cache


@torch.no_grad()
def run_case(model, reader, rows, heads, banks, slots, case, commitments, measurements):
    names, row, start, observer, pool, keep, truth_rows, _, _ = capture_case(model, reader, rows, banks, slots, case)
    chart = fit_chart(pool, slots, keep)
    stages = {}
    charts = {}
    for method in METHODS:
        code = {s: observer.values[s][method] for s in slots}
        charts[method] = semantic_chart(code, slots, chart, truth_rows)
        nodes = replay(model, reader, row, heads, start, slots, code, physical=True)
        stages[method] = [projected_endpoint(x).reshape(len(SCHEDULES), len(PATHS), 6).tolist() for x in nodes]
    record = dict(**names, forecasts=stages, charts=charts, sensors=observer.metrics,
                  basis_ranks={str(s): {k: [q.shape[1] for q in v] for k,v in observer.roots[s].items()} for s in slots})
    commitments.write(json.dumps(record, allow_nan=False) + "\n")
    # Use an independent intervention hook and different suffixes from the single observed query.
    direct = {s: observer.values[s]["direct"] for s in slots}
    actual = replay(model, reader, row, heads, start, slots, direct, physical=False)
    n = len(PATHS)
    measured = []
    for node in actual:
        clean = {k: v[:n].repeat(len(SCHEDULES), *([1] * (v.ndim - 1))) for k, v in node.items()}
        qual = torch.stack([qualifies(node, clean, x) for x in MINIMUM], 1)
        measured.append(dict(
            endpoints=projected_endpoint(node).reshape(len(SCHEDULES), n, 6).tolist(),
            eligible=qual.reshape(len(SCHEDULES), n, len(MINIMUM)).tolist(),
            primary_posterior=node["post"].reshape(len(SCHEDULES), n, 3).tolist(),
            raw_candidate_mass=node["mass"].reshape(len(SCHEDULES), n).tolist(),
        ))
    measurements.write(json.dumps(dict(**names, targets=measured), allow_nan=False) + "\n")
    print("Committed and verified", names["receiver"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 10), default=4)
    parser.add_argument("--semantic-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    local = Path("runs/inkling_chat_pilot/manifest.json")
    path = Path("results/inkling_reconstruct/depth3/posterior_heads.pt")
    model, rows, _, _ = load_inputs(local, Path("results/inkling_belief_transport"))
    heads = torch.load(path, weights_only=True)
    torch.set_float32_matmul_precision("highest")
    plan = [p for p in choose_pairs() if p[0] < args.rounds]
    with budget(model, 3):
        slots = cache_layers(model.model.language_model.config, 3)[:6]
        reader = EvidenceReader(model)
        (args.out / "settings.json").write_text(json.dumps(dict(
            rounds=args.rounds, plan=plan, calibration=CALIBRATION_SYMBOL, paths=PATHS, schedules=SCHEDULES,
            scan=SCAN, seed=SEED, methods=METHODS, slots=slots, minimum=MINIMUM,
            semantic_only=args.semantic_only,
            checkpoint=json.loads(local.read_text())["commit"], posterior_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ), indent=2) + "\n")
        banks = gather_banks(model, rows, [p + last for p in PREFIXES for last in ALPHABET], slots)
        if args.semantic_only:
            from inkling_summed_semantics import audit_case
            with (args.out / "semantics.jsonl").open("x", buffering=1) as sink:
                for case in plan:
                    data = capture_case(model, reader, rows, banks, slots, case)
                    record = audit_case(model, reader, heads, slots, data)
                    sink.write(json.dumps(record, allow_nan=False) + "\n")
                    print("Recovered evidence semantics", record["receiver"], flush=True)
            return
        with ((args.out / "commitments.jsonl").open("x", buffering=1) as pre,
              (args.out / "measurements.jsonl").open("x", buffering=1) as post):
            for case in plan:
                run_case(model, reader, rows, heads, banks, slots, case, pre, post)


if __name__ == "__main__":
    main()
