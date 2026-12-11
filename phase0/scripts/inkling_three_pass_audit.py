"""Identify a closed-set evidence substitution from its gated read and predict two updates."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_context_forks import cache_layers, columns, overwrite, positions
from inkling_cue_mattr import fork_cache
from inkling_reassess_clean import load_inputs
from inkling_reconstruct import endpoint
from inkling_reconstruct_score import diff_tv
from inkling_transition_state import gather_banks
from inkling_two_pass import read_forward
from inkling_used_evidence import EvidenceReader, matched_value_edit, weighted_reads
from phase0.analysis.inkling import budget

ALPHABET = "ABC"
PREFIXES = tuple("".join(s) for s in product(ALPHABET, repeat=3))
BRANCHES = ("AB", "BC", "CA", "CB")
MODES = ("identity", "persistent", "carry", "delayed", "switch", "complement", "identity_repeat")


def recognize(actual, templates, max_residual=0.02, max_ratio=0.4):
    """Return -1 for reads outside the candidate family or with an ambiguous nearest match."""
    distances = (actual[:, None] - templates).flatten(2).norm(dim=-1)
    top = distances.topk(2, dim=1, largest=False)
    residual = top.values[:, 0] / actual.flatten(1).norm(dim=1).clamp_min(1e-8)
    ratio = top.values[:, 0] / top.values[:, 1].clamp_min(1e-8)
    accepted = (residual <= max_residual) & (ratio <= max_ratio) & (top.values[:, 1] > 1e-7)
    code = top.indices[:, 0].masked_fill(~accepted, -1)
    return code, residual, ratio


class ReadObserver:
    def __init__(self, candidates, projection):
        self.library = candidates
        self.projection = projection
        self.results = None

    def __call__(self, weights, gate, output_weight, used_values):
        # Render each candidate at the *recipient query*. The true donor ID, text,
        # and all forecasts are absent from this interface.
        n = weights.shape[0]
        m = len(self.library)
        repeated = self.library.repeat(n, 1, 1, 1)
        gain_weight = weights.repeat_interleave(m, 0)
        gates = gate.repeat_interleave(m, 0)
        predictions = weighted_reads(gain_weight, repeated) * gates[:, None]
        observed = weighted_reads(weights, used_values) * gate[:, None]
        full_weight = output_weight.float().T
        self.results = {}
        for label, projection in (("joint_write", full_weight), ("old48", self.projection)):
            basis = (predictions @ projection).unflatten(0, (n, m))
            actual = observed @ projection
            code, residual, ratio = recognize(actual, basis)
            self.results[label] = dict(code=code.tolist(), residual=residual.tolist(), ratio=ratio.tolist())


class ComplementControl:
    def __init__(self, lane):
        self.mode = lane

    def values(self, slot, weights, gate, projection, output_weight, baseline, donor):
        return matched_value_edit(
            weights, gate, projection, output_weight.float(), baseline, donor, self.mode
        )

    def write(self, slot, value):
        return value


def packed(library, source_indices):
    return {(slot, "values"): value[source_indices] for slot, value in library.items()}


def output(node):
    return torch.cat((node["native"], node["post_check"]), 1)


def effects(node, baseline):
    return output(node) - output(baseline)


def source_text(code):
    return "out_of_family" if code < 0 else PREFIXES[code]


def check_control(observed):
    n = len(BRANCHES)
    for key in ("native", "post", "post_check"):
        torch.testing.assert_close(observed[key][:n], observed[key][-n:], atol=1e-6, rtol=0)


def qualifies(actual, baseline, minimum):
    y = effects(actual, baseline)
    q = actual["post"] - baseline["post"]
    return (
        (diff_tv(y) >= minimum).all(-1)
        & (q.abs().sum(-1) / 2 >= minimum)
        & ((q - y[:, 3:]).abs().sum(-1) / 2 <= 0.04)
        & (F.cosine_similarity(q, y[:, 3:]) >= 0.7)
        & (torch.minimum(actual["mass"], baseline["mass"]) >= 0.35)
    )


@torch.no_grad()
def experiment(model, rows, heads, banks, pairs, sink, slots, kernel_control):
    device = model.device
    reader = EvidenceReader(model)
    n = len(BRANCHES)
    modes = tuple(m for m in MODES if not (kernel_control and m == "complement"))
    size = len(modes) * n
    alpha = torch.zeros(len(reader.layers), device=device)
    lanes = torch.tensor([2 if x == "complement" else 0 for x in modes], device=device).repeat_interleave(n)
    first_slot = slots[0]
    projection = reader.projections[reader.layers[0]]
    for a, b in pairs:
        row = rows[a]
        _, _, start = read_forward(model, row["tokens"][None], use_cache=True)
        base = columns(start, row, slots)
        home, donor = PREFIXES.index(a[:3]), PREFIXES.index(b[:3])
        third = (
            next(i for i, p in enumerate(PREFIXES) if p == a[0] + b[1] + b[2] and i not in (home, donor))
            if a[0] != b[0] and a[1:] != b[1:]
            else (donor + 1) % len(PREFIXES)
        )
        if third in (home, donor):
            third = (third + 1) % len(PREFIXES)
        library = {
            s: torch.cat(
                [
                    base[s, "values"].cpu() if i == home else banks[p + a[-1]][s]
                    for i, p in enumerate(PREFIXES)
                ]
            ).to(device)
            for s in slots
        }
        tokens = [
            torch.tensor([row["ids"][ALPHABET.index(path[t])] for path in BRANCHES], device=device).repeat(
                len(modes)
            )[:, None]
            for t in range(2)
        ]
        schedule = dict(
            identity=(home, home),
            persistent=(donor, donor),
            carry=(donor, home),
            delayed=(home, donor),
            switch=(donor, third),
            complement=(donor, donor),
            identity_repeat=(home, home),
        )
        sources = [
            torch.tensor([schedule[m][t] for m in modes], device=device).repeat_interleave(n)
            for t in range(2)
        ]
        origin = torch.zeros(size, dtype=torch.long)
        checkpoint = fork_cache(start, origin, device)
        truth, recognized = [], []
        for t in range(2):
            observer = ReadObserver(library[first_slot], projection)
            h, z, checkpoint, _ = reader.forward(
                tokens[t],
                checkpoint,
                positions(row),
                source=packed(library, sources[t]),
                alpha=alpha,
                tap=ComplementControl(lanes),
                observers={first_slot: observer},
                capture=False,
            )
            y = endpoint(z, h, row, heads, t + 1)
            check_control(y)
            truth.append(y)
            recognized.append(observer.results)
        del checkpoint

        # Predictions rerun native attention with physically replaced KV columns. Input
        # to the replay selector is the decoded activation, never a gold outcome or donor ID.
        codes = [torch.tensor(v["joint_write"]["code"], device=device) for v in recognized]
        predict = fork_cache(start, origin, device)
        predicted = []
        for t in range(2):
            if t == 1:
                open_predict = fork_cache(predict, torch.arange(size), device)
            overwrite(
                predict, row, slots, packed(library, codes[t].masked_fill(codes[t] < 0, home)), field="values"
            )
            h, z, predict = read_forward(model, tokens[t], cache=predict, use_cache=True)
            y = endpoint(z, h, row, heads, t + 1)
            check_control(y)
            predicted.append(y)
        known_second = codes[0].clone()
        for mode in ("identity", "carry", "identity_repeat"):
            j = modes.index(mode)
            known_second[j * n : (j + 1) * n] = home
        overwrite(
            open_predict,
            row,
            slots,
            packed(library, known_second.masked_fill(known_second < 0, home)),
            field="values",
        )
        h, z, _ = read_forward(model, tokens[1], cache=open_predict, use_cache=True)
        open_forecast = endpoint(z, h, row, heads, 2)
        prompt_forecast = [
            {k: v[:n].repeat(len(modes), *([1] * (v.ndim - 1))) for k, v in y.items()} for y in truth
        ]
        same_kernel = []
        if kernel_control:
            matched = fork_cache(start, origin, device)
            for t, code in enumerate(codes):
                h, z, matched, _ = reader.forward(
                    tokens[t],
                    matched,
                    positions(row),
                    source=packed(library, code.masked_fill(code < 0, home)),
                    alpha=alpha,
                    tap=ComplementControl(lanes),
                    capture=False,
                )
                same_kernel.append(endpoint(z, h, row, heads, t + 1))

        for t in range(2):
            y = truth[t]
            baseline = prompt_forecast[t]
            expected = sources[t].tolist()
            records = []
            eligibility = [qualifies(y, baseline, floor).tolist() for floor in (0.005, 0.015)]
            effect_all = effects(y, baseline)
            error_all = diff_tv(effects(predicted[t], baseline) - effect_all)
            open_y = predicted[0] if t == 0 else open_forecast
            open_error_all = diff_tv(effects(open_y, baseline) - effect_all)
            same_kernel_error = (
                diff_tv(output(same_kernel[t]) - output(y)).tolist() if kernel_control else None
            )
            for i, actual_source in enumerate(expected):
                mode = modes[i // n]
                stages = {k: {name: value[i] for name, value in d.items()} for k, d in recognized[t].items()}
                for decision in stages.values():
                    decision["evidence"] = source_text(decision["code"])
                records.append(
                    dict(
                        mode=mode,
                        path=BRANCHES[i % n],
                        stage=t + 1,
                        expected="out_of_family" if mode == "complement" else source_text(actual_source),
                        prompt_evidence=a[:3],
                        reads=stages,
                        measured_posterior=y["post_check"][i].tolist(),
                        measured_native=y["native"][i].tolist(),
                        clean_posterior=baseline["post_check"][i].tolist(),
                        clean_native=baseline["native"][i].tolist(),
                        posterior_head_tv=float((y["post_check"][i] - y["post"][i]).abs().sum() / 2),
                        predicted_posterior=predicted[t]["post_check"][i].tolist(),
                        predicted_native=predicted[t]["native"][i].tolist(),
                        effect_tv=diff_tv(effect_all[i]).tolist(),
                        error_tv=error_all[i].tolist(),
                        open_error_tv=open_error_all[i].tolist(),
                        same_kernel_error_tv=same_kernel_error[i] if kernel_control else None,
                        eligible=[x[i] for x in eligibility],
                    )
                )
            sink.write(
                json.dumps(dict(receiver=a, donor=b, stage=t + 1, traces=records), allow_nan=False) + "\n"
            )
        print("Three-pass blinded read and replay", a, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--kernel-control", action="store_true")
    a = p.parse_args()
    model, rows, _, _ = load_inputs(
        Path("runs/inkling_chat_pilot/manifest.json"), Path("results/inkling_belief_transport")
    )
    heads = torch.load("results/inkling_reconstruct/depth3/posterior_heads.pt", weights_only=True)
    plan = json.loads(Path("results/inkling_transition_state/depth3/settings.json").read_text())
    pairs = [(x, y) for g, x, y in plan["pairs"] if g != "fit"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "settings.json").write_text(
        json.dumps(dict(depth=3, pairs=pairs, branches=BRANCHES, kernel_control=a.kernel_control), indent=2)
        + "\n"
    )
    with budget(model, 3):
        slots = cache_layers(model.model.language_model.config, 3)[:6]
        banks = gather_banks(model, rows, sorted(rows), slots)
        with (a.out / "blinded_replays.jsonl").open("w", buffering=1) as sink:
            experiment(model, rows, heads, banks, pairs, sink, slots, a.kernel_control)


if __name__ == "__main__":
    main()
