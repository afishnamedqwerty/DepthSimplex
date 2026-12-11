"""Audit source generalization at three passes with blinded reads and native cache replays."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_reconstruct_score import diff_tv, fit_regression, symbol_labels
from inkling_three_pass_audit import ALPHABET, BRANCHES, PREFIXES, check_control, packed, qualifies
from inkling_transition_cases import MESS3
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit, weighted_reads
from phase0.analysis.inkling import budget
from phase0.processes.filter import run_filter

SYMBOLS = torch.tensor([[ALPHABET.index(c) for c in p] for p in PREFIXES])
BELIEFS = torch.from_numpy(run_filter(MESS3, SYMBOLS.numpy())["b"]).float()
FOLDS = SYMBOLS.sum(1) % 3
MODES = ("identity", "persistent", "carry", "switch", "complement", "mosaic", "identity_repeat")
METHODS = ("exact", "restricted", "belief", "symbols", "joint", "ao_all", "ao_mattr", "ao_other")
SIZE = len(BRANCHES) * len(MODES)


def design(kind, pos):
    hot = F.one_hot(SYMBOLS[:, : pos + 1], 3).float()
    if kind == "symbols":
        return hot.flatten(1)
    if kind == "belief":
        return BELIEFS[:, pos]
    # Current observation, previous exact belief, and their interaction.
    previous = BELIEFS[:, pos - 1]
    current = hot[:, -1]
    return torch.cat((current, previous, (current[:, :, None] * previous[:, None, :]).flatten(1)), 1)


def synthesize(bank, fit, kind):
    """Fit each value column from causal-prefix variables using training rows only."""
    output = []
    train = bank[fit].float()
    for pos in range(bank.shape[2]):
        x = design(kind, pos).to(bank.device)
        y = train[:, :, pos]
        # Positions 1 and 2 are determined by a shorter causal prefix. Sharing
        # these exact partial observations tests compositional generalization at position 3.
        if kind != "belief" and pos < 2:
            same = (SYMBOLS[:, None, : pos + 1] == SYMBOLS[fit][None, :, : pos + 1]).all(2)
            weight = same.to(x)
            if (weight.sum(1) == 0).any():
                raise ValueError("Fold lacks a shorter causal prefix")
            pred = (weight / weight.sum(1, keepdim=True)) @ y.flatten(1)
        else:
            xf = x[fit]
            xc = xf - xf.mean(0)
            yc = y.flatten(1) - y.flatten(1).mean(0)
            weights = torch.linalg.solve(xc.T @ xc + 0.03 * torch.eye(xc.shape[1], device=x.device), xc.T @ yc)
            pred = (x - xf.mean(0)) @ weights + y.flatten(1).mean(0)
        output.append(pred.unflatten(1, (bank.shape[1], bank.shape[3])))
    return torch.stack(output, 2).to(bank.dtype)


def fit_oracles(root, fold, site_sets):
    """Fit structured activation oracles with held-out recipient AND source prefixes."""
    train = {p for p, f in zip(PREFIXES, FOLDS.tolist(), strict=True) if f != fold}
    items = [[], []]
    for row in torch.load(root / "calibration.pt", weights_only=True):
        if row["name"][:3] in train and row["role"] == "design":
            for t in range(2):
                items[t].append((row[f"a{t + 1}"], row["name"]))
    for path in sorted(root.glob("fit_*.pt")):
        pair = torch.load(path, weights_only=True)
        if pair["recipient"][:3] not in train:
            continue
        for row in pair["records"]:
            if row["lane"] == 5:
                continue
            for t, key in enumerate(("first_source", "second_source")):
                if row[key][:3] in train:
                    items[t].append((row["stages"][t]["used"], row[key]))
    out = []
    for group in items:
        predictors = {}
        for label, sites in site_sets.items():
            x = [a[:, sites].float().flatten(1) for a, _ in group]
            y = [symbol_labels(name).expand(len(a), -1) for a, name in group]
            predictors[label] = fit_regression(x, y, penalty=0.5)
        out.append(predictors)
    return out, [[len(a) for a, _ in group] for group in items]


class Control:
    def __init__(self, modes, mosaic):
        self.modes = modes
        self.mosaic = mosaic

    def values(self, slot, weights, gate, projection, output_weight, baseline, donor):
        selected = donor.clone()
        comp = self.modes == MODES.index("complement")
        if comp.any():
            selected[comp] = matched_value_edit(
                weights[comp], gate[comp], projection, output_weight.float(), baseline[comp],
                donor[comp], torch.full_like(self.modes[comp], 2),
            )
        mix = self.modes == MODES.index("mosaic")
        selected[mix, :, 2] = self.mosaic[slot][:, 2]
        return selected

    def write(self, slot, value):
        return value


class Observer:
    def __init__(self, templates, projections):
        self.templates = templates
        self.projections = projections
        self.projected = {}
        self.errors = {}
        self.scales = {}

    def at(self, slot):
        def observe(weights, gate, output_weight, used):
            actual = weighted_reads(weights, used) * gate[:, None]
            self.projected[slot] = (actual @ self.projections[slot]).cpu()
            full = output_weight.float().T
            observed = actual @ full
            self.scales[slot] = observed.flatten(1).square().sum(1).cpu()
            n = len(actual)
            m = len(PREFIXES)
            gain = weights.repeat_interleave(m, 0)
            gates = gate.repeat_interleave(m, 0)
            self.errors[slot] = {}
            for name, slots in self.templates.items():
                values = slots[slot].repeat(n, 1, 1, 1)
                writes = weighted_reads(gain, values) * gates[:, None]
                projected = (writes @ full).unflatten(0, (n, m))
                self.errors[slot][name] = (observed[:, None] - projected).flatten(2).square().sum(2).cpu()
        return observe

    def distances(self, slots, label):
        scale = sum(self.scales[s] for s in slots).clamp_min(1e-12)
        return (sum(self.errors[s][label] for s in slots) / scale[:, None]).sqrt()


def top_match(distance, candidates=None):
    if candidates is not None:
        distance = distance.masked_fill(~candidates, torch.inf)
    value, index = distance.topk(2, largest=False)
    runner_up = value[:, 1]
    ratio = value[:, 0] / runner_up.clamp_min(1e-8)
    ratio = ratio.masked_fill(runner_up <= 1e-8, 1.0)
    return index[:, 0], value[:, 0], ratio


def evaluate_reads(observed, slots, home, fit, ao, site_sets):
    allowed = FOLDS != FOLDS[home]
    allowed[home] = True
    distances = {k: observed.distances(slots, k) for k in ("exact", "belief", "symbols", "joint")}
    scores = {}
    for name, d in {**distances, "restricted": distances["exact"]}.items():
        code, residual, ratio = top_match(d, allowed if name == "restricted" else None)
        scores[name] = dict(code=code, residual=residual, ratio=ratio)
    activation = torch.stack([observed.projected[s] for s in slots], 1)
    for name, f in ao.items():
        pred = f(activation[:, site_sets[name]].flatten(1)).unflatten(1, (3, 3))
        loss = (pred[:, None] - F.one_hot(SYMBOLS, 3)).square().sum((2, 3))
        code, residual, ratio = top_match(loss)
        geometric_residual = distances["joint"].gather(1, code[:, None])[:, 0]
        scores[name] = dict(code=code, residual=residual, ratio=ratio, geometric_residual=geometric_residual)
    return scores


def schedules(home, donor, second, device):
    table = ((home, home), (donor, donor), (donor, home), (donor, second),
             (donor, donor), (donor, donor), (home, home))
    return torch.tensor(table, device=device).repeat_interleave(len(BRANCHES), 0).T


def choose_pairs():
    """Choose from analytic Mess3 beliefs before viewing any Inkling effects."""
    pairs = []
    for fold in range(3):
        holdout = torch.where(FOLDS == fold)[0].tolist()
        for rank, home in enumerate(holdout):
            other = [i for i in holdout if i != home]
            other.sort(key=lambda i: float((BELIEFS[home, -1] - BELIEFS[i, -1]).abs().sum()), reverse=True)
            donor = other[0]
            second = next(i for i in other if i != donor and PREFIXES[i][-1] != PREFIXES[donor][-1])
            mosaic = next(i for i, p in enumerate(PREFIXES) if p[-1] == PREFIXES[donor][-1]
                          and p[0] != PREFIXES[donor][0] and FOLDS[i] != fold)
            pairs.append((rank, fold, home, donor, second, mosaic, ALPHABET[(rank + fold) % 3]))
    return sorted(pairs)


def templates_at(banks, base, slots, home, fit, device, last):
    true = {s: torch.cat([banks[p + last][s] for p in PREFIXES]).to(device) for s in slots}
    for s, value in true.items():
        value[home] = base[s, "values"][0]
    result = {"exact": true}
    for kind in ("belief", "symbols", "joint"):
        result[kind] = {s: synthesize(value, fit, kind) for s, value in true.items()}
        for s, generated in result[kind].items():
            generated[fit] = true[s][fit]
            generated[home] = true[s][home]
    return result


def indices(scores, name, home, device):
    s = scores[name]
    code = s["code"]
    if name in ("exact", "restricted"):
        code = code.masked_fill((s["residual"] > 0.02) | (s["ratio"] > 0.4), home)
    return code.to(device)


@torch.no_grad()
def run_case(model, rows, heads, banks, reader, slots, case, ao, site_sets):
    _, fold, home, donor, second, mosaic, last = case
    device = model.device
    receiver = PREFIXES[home] + last
    row = rows[receiver]
    _, _, start = read_forward(model, row["tokens"][None], use_cache=True)
    fit = torch.where(FOLDS != fold)[0]
    base = columns(start, row, slots)
    templates = templates_at(banks, base, slots, home, fit, device, last)
    true = templates["exact"]
    projections = {s: reader.projections[i] for s, i in zip(slots, reader.layers)}
    origin = torch.zeros(SIZE, dtype=torch.long)
    tokens = [
        torch.tensor([row["ids"][ALPHABET.index(path[t])] for path in BRANCHES], device=device).repeat(len(MODES))[:, None]
        for t in range(2)
    ]
    source = schedules(home, donor, second, device)
    lanes = torch.arange(len(MODES), device=device).repeat_interleave(len(BRANCHES))
    control = Control(lanes, {s: true[s][mosaic] for s in slots})
    checkpoint = fork_cache(start, origin, device)
    alpha = torch.zeros(len(reader.layers), device=device)
    target, reads, diagnostics = [], [], []
    for t in range(2):
        observer = Observer(templates, projections)
        h, z, checkpoint, _ = reader.forward(
            tokens[t], checkpoint, positions(row), source=packed(true, source[t]),
            alpha=alpha, tap=control, observers={s: observer.at(s) for s in slots}, capture=False,
        )
        target.append(endpoint(z, h, row, heads, t + 1))
        check_control(target[-1])
        reads.append(evaluate_reads(observer, slots, home, fit, ao[t], site_sets))
        diagnostics.append({
            "first_exact": top_match(observer.distances(slots[:1], "exact"))[1],
            "by_site": {str(s): top_match(observer.distances((s,), "joint"))[1] for s in slots},
        })
    del checkpoint

    def predictions(bank, used):
        state = fork_cache(start, origin, device)
        points = []
        for t in range(2):
            overwrite(state, row, slots, packed(bank, used[t]), field="values")
            h, z, state = read_forward(model, tokens[t], cache=state, use_cache=True)
            points.append(endpoint(z, h, row, heads, t + 1))
            check_control(points[-1])
        return points

    known_home = ((lanes == MODES.index("carry")) | (lanes == 0) | (lanes == len(MODES) - 1))
    forecasts = {}
    cache = {}
    for name in METHODS:
        bank_name = name if name in templates else ("exact" if name == "restricted" else "joint")
        used = [indices(r, name, home, device) for r in reads]
        # Same read and continuation can occur with different selectors. Keep
        # the physical replay identical when their inputs are identical.
        open_second = used[0].masked_fill(known_home, home)
        for label, codes in (("refresh", used), ("open", [used[0], open_second])):
            key = (bank_name, *[tuple(u.tolist()) for u in codes])
            if key not in cache:
                cache[key] = predictions(templates[bank_name], codes)
            forecasts[name, label] = cache[key]
    # Ground-truth identity isolates payload reconstruction from label decoding.
    forecasts["joint_true_label", "refresh"] = predictions(templates["joint"], source)
    forecasts["exact_true_label", "refresh"] = predictions(true, source)

    for t in range(2):
        outcome = target[t]
        base = {k: v[: len(BRANCHES)].repeat(len(MODES), *([1] * (v.ndim - 1))) for k, v in outcome.items()}
        y = torch.cat([outcome["native"], outcome["post_check"]], 1)
        eligibility = [qualifies(outcome, base, f) for f in (0.005, 0.015)]
        effects = diff_tv(y - torch.cat([base["native"], base["post_check"]], 1))
        errors = {
            name: diff_tv(torch.cat([nodes[t]["native"], nodes[t]["post_check"]], 1) - y)
            for name, nodes in forecasts.items()
        }
        for i, mode in enumerate(lanes.tolist()):
            yield dict(
                receiver=receiver, fold=fold, donor=PREFIXES[donor], switch=PREFIXES[second], mosaic=PREFIXES[mosaic],
                path=BRANCHES[i % len(BRANCHES)], mode=MODES[mode], stage=t + 1,
                source=PREFIXES[int(source[t, i])],
                in_family=MODES[mode] not in ("complement", "mosaic"),
                native=outcome["native"][i].tolist(), posterior=outcome["post_check"][i].tolist(),
                native_same=bool(outcome["greedy"][i] == base["greedy"][i]),
                eligible=[bool(q[i]) for q in eligibility], effect_tv=effects[i].tolist(),
                read={
                    k: {j: (PREFIXES[int(v[i])] if j == "code" else float(v[i])) for j, v in r.items()}
                    for k, r in reads[t].items()
                },
                diagnostic=dict(first_exact=float(diagnostics[t]["first_exact"][i]),
                                by_site={k: float(v[i]) for k, v in diagnostics[t]["by_site"].items()}),
                error={f"{k}.{m}": v[i].tolist() for (k, m), v in errors.items()},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 10), default=4,
                        help="Recipients per fold, ordered before any experiments")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prior = Path("results/inkling_reconstruct/depth3")
    old = json.loads((prior / "mask_fit.json").read_text())["order"]["evidence"]
    selected = sorted([s for s in old if s < 6][:3])
    site_sets = {"ao_all": list(range(6)), "ao_mattr": selected, "ao_other": sorted(set(range(6)) - set(selected))}
    folds = {k: fit_oracles(prior, k, site_sets) for k in range(3)}
    plan = [p for p in choose_pairs() if p[0] < args.rounds]
    (args.out / "settings.json").write_text(json.dumps({
        "depth": 3, "prefixes": PREFIXES, "folds": FOLDS.tolist(), "plan": plan, "modes": MODES,
        "paths": BRANCHES, "site_sets": site_sets, "fit_observations": {
            k: [sum(group) for group in counts] for k, (_, counts) in folds.items()
        },
    }, indent=2) + "\n")
    model, rows, _, _ = load_inputs(Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport"))
    heads = torch.load(prior / "posterior_heads.pt", weights_only=True)
    with budget(model, 3):
        slots = cache_layers(model.model.language_model.config, 3)[:6]
        reader = EvidenceReader(model)
        banks = gather_banks(model, rows, sorted(rows), slots)
        with (args.out / "replays.jsonl").open("x", buffering=1) as file:
            for case in plan:
                for rec in run_case(model, rows, heads, banks, reader, slots, case, folds[case[1]][0], site_sets):
                    file.write(json.dumps(rec, allow_nan=False) + "\n")
                print("Held-out source", PREFIXES[case[2]], PREFIXES[case[3]], case[-1], flush=True)


if __name__ == "__main__":
    main()
