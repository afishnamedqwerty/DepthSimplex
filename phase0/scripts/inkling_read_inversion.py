"""Recover a cache payload from its full per-position writes and replay it without a source library."""

import argparse
import json
from pathlib import Path

import torch

from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_heldout_sources import MODES, SIZE, Control, choose_pairs, schedules
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_reconstruct_score import diff_tv
from inkling_three_pass_audit import ALPHABET, BRANCHES, PREFIXES, check_control, packed, qualifies
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, weighted_reads
from phase0.analysis.inkling import budget


def invert(weights, gate, output_weight, observed, kv, width, chunk=4):
    """Solve the recipient's gated linear read for each earlier position independently."""
    count, heads, npos = weights.shape
    group = heads // kv
    gains = (weights.transpose(1, 2)[..., None].float() * gate.reshape(count, 1, heads, width))
    gains = gains.reshape(count * npos, kv, group, width)
    out = output_weight.float().reshape(len(output_weight), kv, group, width)
    rhs = observed.flatten(0, 1)
    # Also test rounding the observations once. Both solves use identical weights.
    rhs = torch.stack((rhs, rhs.to(torch.bfloat16).float()), dim=-1)
    payloads, fit = [], []
    for g, target in zip(gains.split(chunk), rhs.split(chunk), strict=True):
        operator = torch.einsum("bkhd,okhd->bokd", g, out).flatten(-2)
        # Column equilibration keeps small attention weights from dominating the
        # condition number. Undo it after solving the scaled least-squares problem.
        scale = torch.linalg.vector_norm(operator, dim=1).clamp_min(1e-12)
        scaled = operator / scale[:, None]
        result = torch.linalg.lstsq(scaled, target, driver="gels").solution / scale[..., None]
        delta = torch.linalg.vector_norm(operator @ result - target, dim=1)
        fit.append(delta / torch.linalg.vector_norm(target, dim=1).clamp_min(1e-12))
        payloads.append(result)
    recovered = torch.cat(payloads).reshape(count, npos, kv, width, 2).transpose(1, 2).contiguous()
    return recovered, torch.cat(fit).reshape(count, npos, 2)


class InverseObserver:
    def __init__(self):
        self.recovered = {}

    def at(self, slot):
        def observe(weights, gate, output_weight, used):
            observed = (weighted_reads(weights, used) * gate[:, None]) @ output_weight.float().T
            values, fit = invert(weights, gate, output_weight, observed, used.shape[1], used.shape[-1])
            restored = values.to(used.dtype)
            error = (restored.float() - used[..., None].float()).flatten(1, -2).norm(dim=1)
            relative = error / used.float().flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
            self.recovered[slot] = dict(exact=used, restore=restored, fit=fit.cpu(), relative=relative.cpu())
        return observe


@torch.no_grad()
def run_case(model, rows, heads, banks, reader, slots, case):
    _, fold, home, donor, second, mosaic, last = case
    receiver = PREFIXES[home] + last
    row = rows[receiver]
    device = model.device
    _, _, initial = read_forward(model, row["tokens"][None], use_cache=True)
    base = columns(initial, row, slots)
    known = sorted({home, donor, second, mosaic})
    local = {i: j for j, i in enumerate(known)}
    truth = {s: torch.cat([banks[PREFIXES[i] + last][s] for i in known]).to(device) for s in slots}
    for s in slots:
        truth[s][local[home]] = base[s, "values"][0]
    sources = schedules(home, donor, second, device)
    source_rows = torch.tensor([[local[i] for i in stage.tolist()] for stage in sources], device=device)
    lanes = torch.arange(len(MODES), device=device).repeat_interleave(len(BRANCHES))
    control = Control(lanes, {s: truth[s][local[mosaic]] for s in slots})
    origins = torch.zeros(SIZE, dtype=torch.long)
    alpha = torch.zeros(len(reader.layers), device=device)
    tokens = [
        torch.tensor([row["ids"][ALPHABET.index(path[t])] for path in BRANCHES], device=device).repeat(len(MODES))[:, None]
        for t in range(2)
    ]
    states = {m: fork_cache(initial, origins, device) for m in ("target", "direct", "inverse", "rounded")}
    for t in range(2):
        observer = InverseObserver()
        h, z, states["target"], _ = reader.forward(
            tokens[t], states["target"], positions(row), source=packed(truth, source_rows[t]),
            alpha=alpha, tap=control, capture=False, observers={s: observer.at(s) for s in slots},
        )
        target = endpoint(z, h, row, heads, t + 1)
        check_control(target)
        n = len(BRANCHES)
        baseline = {k: v[:n].repeat(len(MODES), *([1] * (v.ndim - 1))) for k, v in target.items()}
        actual = torch.cat((target["native"], target["post_check"]), 1)
        clean = torch.cat((baseline["native"], baseline["post_check"]), 1)
        effects = diff_tv(actual - clean)
        eligible = torch.stack([qualifies(target, baseline, x) for x in (0.005, 0.015)], dim=1)
        errors = {}
        for method in ("direct", "inverse", "rounded"):
            chosen = {
                (s, "values"): r["exact"] if method == "direct" else r["restore"][..., int(method == "rounded")]
                for s, r in observer.recovered.items()
            }
            overwrite(states[method], row, slots, chosen, field="values")
            x, y, states[method] = read_forward(model, tokens[t], cache=states[method], use_cache=True)
            predicted = endpoint(y, x, row, heads, t + 1)
            check_control(predicted)
            errors[method] = diff_tv(torch.cat((predicted["native"], predicted["post_check"]), 1) - actual)
        for i, mode in enumerate(lanes.tolist()):
            yield dict(
                receiver=receiver, fold=fold, path=BRANCHES[i % n], mode=MODES[mode], stage=t + 1,
                source=PREFIXES[int(sources[t, i])], effect_tv=effects[i].tolist(), eligible=eligible[i].tolist(),
                errors={m: v[i].tolist() for m, v in errors.items()},
                inverse_value_error={str(s): r["relative"][i].tolist() for s, r in observer.recovered.items()},
                inverse_write_error={str(s): r["fit"][i].tolist() for s, r in observer.recovered.items()},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 10), default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = [p for p in choose_pairs() if p[0] < args.rounds]
    model, rows, _, _ = load_inputs(Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport"))
    heads = torch.load("results/inkling_reconstruct/depth3/posterior_heads.pt", weights_only=True)
    torch.set_float32_matmul_precision("highest")
    with budget(model, 3):
        slots = cache_layers(model.model.language_model.config, 3)[:6]
        reader = EvidenceReader(model)
        names = {PREFIXES[i] + last for _, _, home, donor, other, mosaic, last in plan for i in (home, donor, other, mosaic)}
        banks = gather_banks(model, rows, sorted(names), slots)
        # Full candidate templates are not needed. Only the target uses the logged source.
        with (args.out / "read_inversion.jsonl").open("x", buffering=1) as file:
            for case in plan:
                _, _, home, _, _, _, last = case
                for item in run_case(model, rows, heads, banks, reader, slots, case):
                    file.write(json.dumps(item, allow_nan=False) + "\n")
                print("Inverted full attended values", PREFIXES[home] + last, flush=True)


if __name__ == "__main__":
    main()
