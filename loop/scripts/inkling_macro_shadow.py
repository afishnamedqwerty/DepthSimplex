"""Verify matched-prefix regime-cache interventions with an exact Block 3 shadow."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_cache_state import CPU_EXPERT_LAYERS
from inkling_cue_mattr import fork_cache
from inkling_layout_gate import float32_arithmetic
from inkling_native_matching import HEADER, save
from inkling_native_ledger import write
from inkling_two_pass import candidate_ids, read_forward
from inkling_writer_groups import jsonable
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.inkling_control_plane import (
    gate_tangent, message_tangent, router_margin_leverage, routing_inputs,
)

SPANS = tuple((i, i + 2) for i in range(7))
MODES = tuple(("span", *span) for span in SPANS) + (("whole_values", 0, 8), ("whole_state", 0, 8))
WIDTH = len(MODES) + 2


def tv(delta):
    return 50 * delta.abs().sum(-1)


def prefill(model, prefix, width):
    tokens = prefix.expand(width, -1).contiguous().to(model.device)
    return read_forward(model, tokens, use_cache=True)[-1]


def patch(cache, donor, layers, origin, assignments):
    for i in layers:
        base, foreign = cache.layers[i], donor.layers[i]
        for lane, (kind, start, end) in assignments.items():
            if kind == "whole_state":
                base.keys[lane] = foreign.keys[0]
                base.values[lane] = foreign.values[0]
                for attr in ("conv_states", "recurrent_states"):
                    own, other = getattr(base, attr), getattr(foreign, attr)
                    for state in own:
                        if own[state] is not None:
                            own[state][lane] = other[state][0]
            else:
                cols = slice(origin + start, origin + end)
                base.values[lane, ..., cols, :] = foreign.values[0, ..., cols, :]


def prefix_tokens(tokenizer, history, suffix):
    head, ids = candidate_ids(tokenizer, HEADER, "ABC")
    prefix, actual_ids = candidate_ids(tokenizer, HEADER + " " + " ".join(history), "ABC")
    ending, final_ids = candidate_ids(tokenizer, HEADER + " " + " ".join(history + suffix), "ABC")
    if ids != actual_ids or ids != final_ids or not torch.equal(ending[:len(prefix)], prefix):
        raise ValueError("Inference tokenization moved the matched prefix boundary")
    if not torch.equal(head, prefix[:len(head)]) or len(prefix) - len(head) != 8:
        raise ValueError("The historical observation span is not eight stable tokens")
    return prefix[None], ending[None, len(prefix):], ids, len(head)


class Replay:
    def __init__(self, model, tokenizer, pair, width, assignments):
        a, b = pair["histories"]
        self.model = model
        self.core = model.model.language_model
        self.width, self.assignments = width, assignments
        self.ids = torch.arange(width, device=model.device)
        self.suffix = pair["common_suffix"]
        prefix, tokens, self.abcs, self.origin = prefix_tokens(tokenizer, a, self.suffix)
        prefix_b, self.tokens_b, _, _ = prefix_tokens(tokenizer, b, self.suffix)
        self.tokens = tokens.expand(width, -1).contiguous().to(model.device)
        self.tokens_b = self.tokens_b.to(model.device)
        self.initial = prefill(model, prefix, width)
        self.donor = prefill(model, prefix_b, 1)
        cfg = self.core.config
        self.start, self.end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
        self.layers = tuple(range(self.end - cfg.n_layers_per_attn_res_block, self.end))

    def cache(self, edit):
        c = fork_cache(self.initial, self.ids, self.model.device)
        if edit:
            patch(c, self.donor, self.layers, self.origin, self.assignments)
        return c

    def run(self, *, edit=False, writers=None, substitute=None, observe=False, controls=False, cache=None,
            capture_layers=(), instrument=None):
        cache = self.cache(edit) if cache is None else cache
        samples, full, tape, mess, routing, projected, evidence = [], [], [], {}, {}, {}, {}
        factual_gates = {}
        for t, token in enumerate(self.tokens.unbind(1)):
            inputs, calls, pre_attention = {}, {}, {}
            with ExitStack() as hooks:
                if instrument is not None:
                    instrument(hooks, t, cache)
                def collect(index):
                    def hook(module, args, kwargs):
                        inputs.setdefault(index, (args, {k: v for k, v in kwargs.items() if k != "cache"}))
                    return hook

                for i in (self.layers if observe else capture_layers):
                    hooks.callback(self.core.layers[i].register_forward_pre_hook(collect(i), with_kwargs=True).remove)

                if observe:
                    def gate(index):
                        def hook(module, args, out):
                            pre_attention.setdefault(index, out[0, -1].float().sigmoid())
                        return hook

                    def attn(index):
                        def hook(module, args, kwargs, out):
                            key = (t, index)
                            if key in projected:
                                return
                            cols = slice(self.origin, self.origin + 8)
                            live = kwargs["cache"].layers[index].values[:1, :, cols]
                            donor = self.donor.layers[index].values[:1, :, cols]
                            dv = repeat_kv(donor.float() - live.float(), module.num_key_value_groups)
                            weights = out[1][0, :, -1, cols].float()
                            direction = (weights[..., None] * dv[0]).transpose(0, 1).reshape(8, -1)
                            direction = direction * pre_attention[index]
                            projected[key] = (direction @ module.o_proj.linear.weight.float().T, weights.mean(0))
                        return hook

                    for i in self.layers:
                        layer = self.core.layers[i]
                        hooks.callback(layer.self_attn.o_proj.gate_proj.register_forward_hook(gate(i)).remove)
                        hooks.callback(layer.self_attn.register_forward_hook(attn(i), with_kwargs=True).remove)
                    for index in range(self.start, self.end):
                        layer = self.core.layers[index]
                        for channel, name in enumerate(("q", "k", "v", "mlp")):
                            def gate_inputs(module, args, key=(t, index, channel)):
                                factual_gates.setdefault(key, (module, args[0][0, -1].float(), args[1][0, -1].float()))
                            hooks.callback(getattr(layer, f"{name}_message_gate").register_forward_pre_hook(gate_inputs).remove)

                if writers is not None:
                    def set_writer(module, args, out):
                        if not calls.get("writer"):
                            calls["writer"] = True
                            return writers[t]
                    hooks.callback(self.core.layers[self.layers[-1]].register_forward_hook(set_writer).remove)

                def message(module, args, out):
                    site = args[2]
                    key = (t, site)
                    if key in mess:
                        return
                    if observe:
                        source_args = (*[x[:1] for x in args[:2]], site)
                        values, scores = routing_inputs(module, source_args)
                        routing[key] = (values[0, -1], scores[0, -1], args[1][0, -1].float())
                    mess[key] = out
                    if substitute is not None:
                        return substitute[key]
                hooks.callback(self.core.message_input.register_forward_hook(message).remove)
                if controls:
                    from phase0.analysis.inkling_control_plane import capture_controls
                    evidence[t] = {}
                    capture_controls(self.core, hooks, evidence[t], self.width, vectors=True)
                _, z, cache = read_forward(self.model, token[:, None], cache=cache, use_cache=True)
            samples.append(z[:, self.abcs].softmax(-1).cpu())
            full.append(z.softmax(-1).cpu())
            tape.append(inputs)
        return dict(p=torch.stack(samples, 1), full=torch.stack(full, 1), messages=mess,
                    tape=tape, routing=routing, projected=projected, gates=factual_gates, controls=evidence)

    def predict(self, tape):
        cache = self.cache(True)
        writers = []
        for inputs in tape:
            h, bank = inputs[self.layers[0]][0]
            for i in self.layers:
                layer = self.core.layers[i]
                next_h = layer(h, bank, **inputs[i][1], cache=cache)
                if layer.is_block_boundary:
                    bank = torch.cat((bank.to(h.device), h.unsqueeze(-2)), dim=-2)
                h = next_h
            writers.append(h)
        return writers

    def scores(self, factual):
        out = {}
        module = self.core.message_input
        for t in range(len(self.suffix)):
            projected = [factual["projected"][t, i] for i in self.layers]
            source = torch.stack([v for v, _ in projected]).sum(0)
            attention = torch.stack([a for _, a in projected]).mean(0)
            directions = torch.stack([source[a:b].sum(0) for a, b in SPANS])
            gate, router, beta = [], [], []
            for site, reader in enumerate(module.query.float()):
                values, scores, raw = factual["routing"][t, site]
                dm = message_tangent(raw, directions, values, scores, reader, module.norm.eps)
                content = scores.softmax(-1)[:, 1, None] * (
                    (directions - (directions * module.norm(raw)).mean(-1, keepdim=True) * module.norm(raw))
                    / (raw.square().mean() + module.norm.eps).sqrt()
                ).unsqueeze(-2)
                beta.append((dm - content).square().mean((-1, -2)).sqrt())
                for channel in range(4):
                    g, x, m = factual["gates"][t, self.start + site, channel]
                    mixed, dx, strength = gate_tangent(g, x, m, dm[:, channel])
                    gate.append(strength)
                    if channel == 3:
                        router.append(router_margin_leverage(self.core.layers[self.start + site], mixed, dx))
            fields = dict(
                writes=directions.norm(dim=-1), beta=torch.stack(beta).mean(0),
                gates=torch.stack(gate).square().mean(0).sqrt(), router=torch.stack(router).amax(0),
                attention=torch.stack([attention[a:b].sum() for a, b in SPANS]),
                recency=torch.arange(len(SPANS), dtype=torch.float32),
            )
            for key, value in fields.items():
                out.setdefault(key, []).append(value.detach().cpu())
        aggregated = {k: torch.stack(v).amax(0).tolist() for k, v in out.items()}
        fused = np.zeros(len(SPANS))
        for k in ("writes", "beta", "gates", "router"):
            order = sorted(range(len(SPANS)), key=lambda i: (-aggregated[k][i], i))
            for rank, i in enumerate(order, 1):
                fused[i] += 1 / (10 + rank)
        aggregated["fusion"] = fused.tolist()
        return aggregated

    def scope_layers(self):
        size = self.end - self.start
        last = self.core.config.num_hidden_layers
        return dict(
            prelude=tuple(range(self.start)),
            pass1_block2=tuple(range(self.start, self.layers[0])),
            pass1_block3=self.layers,
            pass1_core=tuple(range(self.start, self.end)),
            pass2=tuple(range(last, last + size)),
            pass3=tuple(range(last + size, last + 2 * size)),
            coda=tuple(range(self.end, last)),
            core_all=tuple(range(self.start, self.end)) + tuple(range(last, last + 2 * size)),
            all_cache=tuple(range(last + 2 * size)),
        )

    def predict_coda(self, tape, layers, edited_cache, *, instrument=None):
        native, full = [], []
        for t, inputs in enumerate(tape):
            with ExitStack() as hooks:
                if instrument is not None:
                    instrument(hooks, t, edited_cache)
                h, bank = inputs[layers[0]][0]
                for i in layers:
                    layer = self.core.layers[i]
                    next_h = layer(h, bank, **inputs[i][1], cache=edited_cache)
                    if layer.is_block_boundary:
                        bank = torch.cat((bank.to(h.device), h.unsqueeze(-2)), dim=-2)
                    h = next_h
            states = self.core.final_input(bank, h)[0]
            states = self.core.norm(states).to(self.model.lm_head.weight.dtype)
            z = self.model.logit_softcap(self.model.lm_head(states[:, -1:]).float())[:, -1]
            native.append(z[:, self.abcs].softmax(-1).cpu())
            full.append(z.softmax(-1).cpu())
        return dict(p=torch.stack(native, 1), full=torch.stack(full, 1))


def signed(branch, factual):
    return branch["p"] - factual["p"][:1]


def mix_error(predicted, actual):
    return max(float((msg - actual[key]).abs().max()) for key, msg in predicted.items())


def witnesses(base, edited, lane):
    gates, routers = [], []
    for t, before in base["controls"].items():
        for site, a in before.items():
            b = edited["controls"][t][site]
            if "selected" in a:
                x, y = set(a["selected"][0].tolist()), set(b["selected"][lane].tolist())
                routers.append(dict(query_step=t + 1, site=site, jaccard=len(x & y) / len(x | y),
                                    expert_changes=len(x - y), before=sorted(x), after=sorted(y)))
            if "vector" in a:
                delta = b["vector"][lane] - a["vector"][0]
                gates.append(dict(query_step=t + 1, site=site, delta_l2=float(delta.norm())))
    return dict(router_sites=routers, gate_sites=gates)


@torch.no_grad()
def survival(model, tokenizer, cohort, audit, path):
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    pair_by_words = {tuple(x["histories"]): x for x in cohort["cases"]}
    with path.open("x", buffering=1) as out:
        for row in rows:
            if not row["qualified"]:
                continue
            choices = sorted(row["qualified"], key=lambda i: -float(tv(torch.tensor(row["target"][i][-1]))))
            # One prequalified intervention per pair keeps a standalone replay budget.
            i = choices[0]
            pair = pair_by_words[tuple(row["histories"])]
            run = Replay(model, tokenizer, pair, 1, {0: MODES[i]})
            clean = run.run(observe=True, controls=True)
            forecast = run.run(writers=run.predict(clean["tape"]))
            actual = run.run(edit=True, controls=True)
            installed = run.run(substitute=forecast["messages"])
            restored = run.run(edit=True, substitute=clean["messages"])
            observed = signed(actual, clean)[0]
            reference = torch.tensor(row["target"][i])
            cosine = float(torch.nn.functional.cosine_similarity(observed[-1], reference[-1], dim=0))
            strength = float(tv(observed[-1]))
            errors = dict(shadow=float(tv(signed(forecast, clean)[0] - observed).max()),
                          install=float(tv(signed(installed, clean)[0] - observed).max()),
                          restore=float(tv(signed(restored, clean)[0]).max()))
            result = dict(histories=row["histories"], mode=MODES[i], signed=observed,
                          bf16_delayed_tv=strength, fp32_delayed_tv=float(tv(reference[-1])),
                          cosine=cosine, errors_tv=errors,
                          survived=strength >= 10 and cosine >= 0.7 and max(errors.values()) <= 0.25 * strength,
                          **witnesses(clean, actual, 0))
            write(out, jsonable(result))
            print("Batch-one BF16", *row["histories"], strength, cosine, flush=True)


@torch.no_grad()
def scope_audit(model, tokenizer, cohort, path):
    with path.open("x", buffering=1) as out:
        for pair in cohort["cases"]:
            run = Replay(model, tokenizer, pair, WIDTH, {})
            scopes = run.scope_layers()
            clean = run.run()
            cache = run.cache(False)
            for i, ls in enumerate(scopes.values(), 1):
                patch(cache, run.donor, ls, run.origin, {i: ("whole_state", 0, 8)})
            actual = run.run(cache=cache)
            identity = float(tv(actual["full"][[0, -1]] - clean["full"][[0, -1]]).max())
            donor = run.donor
            native_donor = []
            for token in run.tokens_b.unbind(1):
                _, logits, donor = read_forward(run.model, token[:, None], cache=donor, use_cache=True)
                native_donor.append(logits[0, run.abcs].softmax(-1).cpu())
            full_reference = torch.stack(native_donor)
            last = len(scopes)
            donor_error = float(tv(actual["p"][last] - full_reference).max())
            if max(identity, donor_error) >= 0.05:
                raise RuntimeError(f"Scope audit failed matched packet or donor reference control on {pair['histories']}")
            target = signed(actual, clean)
            direction = full_reference[-1] - clean["p"][0, -1]
            observations = {}
            for i, name in enumerate(scopes, 1):
                vector = target[i, -1]
                observations[name] = dict(delayed_tv=float(tv(vector)), signed=target[i],
                                          cosine=float(torch.nn.functional.cosine_similarity(vector, direction, dim=0)))
            write(out, jsonable(dict(histories=pair["histories"], families=pair["families"],
                                     no_op_tv=identity, full_donor_error=donor_error, scopes=observations)))
            print("Cache scope", *pair["histories"], observations["core_all"]["delayed_tv"], flush=True)


@torch.no_grad()
def scope_survival(model, tokenizer, cohort, audited, out):
    by_key = {tuple(r["histories"]): r for r in cohort["cases"]}
    with out.open("x", buffering=1) as sink:
        for line in audited.read_text().splitlines():
            audit = json.loads(line)
            pair = by_key[tuple(audit["histories"])]
            run = Replay(model, tokenizer, pair, 1, {})
            clean = run.run()
            scopes = run.scope_layers()
            scored = audit["scopes"]
            names = [k for k in scopes if scored[k]["delayed_tv"] >= 10 and scored[k]["cosine"] >= 0.7]
            if not names:
                continue
            # Prefer the smallest high-effect reference in the FP32 audit.
            name = min(names, key=lambda k: (len(scopes[k]), k))
            cache = run.cache(False)
            patch(cache, run.donor, scopes[name], run.origin, {0: ("whole_state", 0, 8)})
            edited = run.run(cache=cache)
            actual = signed(edited, clean)[0, -1]
            reference = torch.tensor(scored[name]["signed"][-1])
            cosine = float(torch.nn.functional.cosine_similarity(reference, actual, dim=0))
            strength = float(tv(actual))
            write(sink, jsonable(dict(histories=pair["histories"], scope=name, fp32_tv=scored[name]["delayed_tv"],
                                      bf16_batch_one_tv=strength, cosine=cosine,
                                      survived=strength >= 10 and cosine >= 0.7)))
            print("Batch-one scope", *pair["histories"], name, strength, flush=True)


@torch.no_grad()
def coda_audit(model, tokenizer, cohort, audited, out, bf16):
    by_key = {tuple(r["histories"]): r for r in cohort["cases"]}
    selected = []
    for line in audited.read_text().splitlines():
        reference = json.loads(line)
        coda = reference["scopes"]["coda"]
        if coda["delayed_tv"] >= 10 and coda["cosine"] >= 0.7:
            selected.append((by_key[tuple(reference["histories"])], coda))
    with out.open("x", buffering=1) as sink, out.with_name(out.stem + "_commits.jsonl").open("x", buffering=1) as commits:
        for pair, reference in selected:
            width, lane = (1, 0) if bf16 else (4, 1)
            run = Replay(model, tokenizer, pair, width, {})
            coda = run.scope_layers()["coda"]
            clean = run.run(capture_layers=coda, controls=True)

            def installed():
                cache = run.cache(False)
                patch(cache, run.donor, coda, run.origin, {lane: ("whole_state", 0, 8)})
                return cache

            forecast = run.predict_coda(clean["tape"], coda, installed())
            write(commits, jsonable(dict(histories=pair["histories"], prefix_scope="coda",
                                         signed=signed(forecast, clean)[lane])))
            edited = run.run(cache=installed(), controls=True)
            restored = installed()
            patch(restored, run.initial, coda, run.origin, {lane: ("whole_state", 0, 8)})
            control = run.run(cache=restored)
            delta = signed(edited, clean)[lane]
            target = torch.tensor(reference["signed"][-1])
            strength = float(tv(delta[-1]))
            cosine = float(torch.nn.functional.cosine_similarity(target, delta[-1], dim=0))
            errors = dict(prediction=float(tv(edited["p"] - forecast["p"]).max()),
                          full_vocab=float(tv(edited["full"] - forecast["full"]).max()),
                          restoration=float(tv(control["full"] - clean["full"]).max()))
            passed = strength >= 10 and cosine >= 0.7 and max(errors.values()) < 0.05
            write(sink, jsonable(dict(histories=pair["histories"], families=pair["families"],
                                      delayed_tv=strength, scope_reference_tv=reference["delayed_tv"],
                                      signed=delta, cosine=cosine, errors_tv=errors, passed=passed,
                                      **witnesses(clean, edited, lane))))
            print("Coda shadow", *pair["histories"], strength, max(errors.values()), flush=True)


@torch.no_grad()
def qualify(model, tokenizer, cases, root):
    root.mkdir(parents=True, exist_ok=True)
    assignments = {i: mode for i, mode in enumerate(MODES, start=1)}
    with (root / "commits.jsonl").open("x", buffering=1) as commits, (root / "physical.jsonl").open("x", buffering=1) as audit:
        for pair in cases:
            run = Replay(model, tokenizer, pair, WIDTH, assignments)
            clean = run.run(observe=True)
            scores = run.scores(clean)
            proposed = run.run(writers=run.predict(clean["tape"]))
            want = signed(proposed, clean)
            selected = {k: sorted(range(len(SPANS)), key=lambda i: (-value[i], i))[:2]
                        for k, value in scores.items()}
            write(commits, jsonable(dict(histories=pair["histories"], suffix=pair["common_suffix"],
                                         scores=scores, proposed=want[1:-1], selected=selected)))
            actual = run.run(edit=True)
            observed = signed(actual, clean)
            error = float(tv(observed - want).max())
            identity = max(float(tv(clean["full"][0] - clean["full"][-1]).max()),
                           float(tv(actual["full"][0] - actual["full"][-1]).max()))
            if identity >= 0.05 or error >= 0.05:
                raise RuntimeError(f"Macro shadow failed numerical closure on {pair['histories']}: {identity}, {error}")
            large = [i for i in range(1, WIDTH - 1) if float(tv(observed[i, -1])) >= 10]
            if large:
                installed = run.run(substitute=proposed["messages"])
                restored = run.run(edit=True, substitute=clean["messages"])
                install_error = tv(signed(installed, clean) - observed)
                restore_residual = tv(signed(restored, clean))
            else:
                install_error = restore_residual = None
            direction = torch.tensor(pair["direction"], dtype=torch.float32)
            cosine = torch.nn.functional.cosine_similarity(observed[:, -1], direction[None], dim=-1)
            justified = [i for i in large if cosine[i] >= 0.7 and install_error[i].max() <= 0.25 * tv(observed[i, -1])
                         and restore_residual[i].max() <= 0.25 * tv(observed[i, -1])]
            write(audit, jsonable(dict(
                histories=pair["histories"], suffix=pair["common_suffix"],
                families=pair["families"], modes=MODES, target=observed[1:-1],
                error_tv=error, full_vocabulary_error_tv=float(tv(proposed["full"] - actual["full"]).max()),
                identity_tv=identity, message_error=mix_error(proposed["messages"], actual["messages"]),
                install_error=install_error[1:-1] if install_error is not None else None,
                restore_residual=restore_residual[1:-1] if restore_residual is not None else None,
                cosine=cosine[1:-1], qualified=[i - 1 for i in justified],
                large=[i - 1 for i in large],
            )))
            print("Verified macro cache", *pair["histories"], len(justified), flush=True)


def load_pairs(root, count):
    data = json.loads((root / "evaluation.json").read_text())["pairs"]
    delayed = json.loads((root / "delayed_forecasts.json").read_text())
    picked = [r for r in data if r["split"] == "test" and r["qualified"]][:count]
    for row in picked:
        a, b = (delayed[w + row["common_suffix"]]["probabilities"] for w in row["histories"])
        row["direction"] = (np.asarray(b) - a).tolist()
    return picked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--matching", type=Path, default=Path("results/inkling_nonergodic_native_matching"))
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--survival", action="store_true")
    p.add_argument("--scope-audit", action="store_true")
    p.add_argument("--scope-survival", action="store_true")
    p.add_argument("--coda-shadow", choices=("fp32", "bf16"))
    a = p.parse_args()
    if a.survival or a.scope_audit or a.scope_survival or a.coda_shadow:
        cohort = json.loads((a.out / "cohort.json").read_text())
    else:
        pairs = load_pairs(a.matching, a.pairs)
        if len(pairs) != a.pairs:
            p.error(f"Only {len(pairs)} native-qualified pairs")
        a.out.mkdir(parents=True, exist_ok=True)
        save(a.out / "cohort.json", dict(cases=pairs, interventions=MODES, width=WIDTH, floor_tv=10,
                                        ordering="First native-qualified held-out pairs in frozen matching order"))
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"], cpu_expert_layers=CPU_EXPERT_LAYERS)
    with budget(model, 3):
        if a.survival:
            survival(model, tokenizer, cohort, a.out / "physical.jsonl", a.out / "bf16_survival.jsonl")
        elif a.scope_survival:
            scope_survival(model, tokenizer, cohort, a.out / "cache_scopes.jsonl", a.out / "bf16_scope_survival.jsonl")
        elif a.coda_shadow:
            if a.coda_shadow == "fp32":
                float32_arithmetic(model)
            coda_audit(model, tokenizer, cohort, a.out / "cache_scopes.jsonl",
                       a.out / f"coda_shadow_{a.coda_shadow}.jsonl", a.coda_shadow == "bf16")
        elif a.scope_audit:
            float32_arithmetic(model)
            scope_audit(model, tokenizer, cohort, a.out / "cache_scopes.jsonl")
        else:
            float32_arithmetic(model)
            qualify(model, tokenizer, pairs, a.out)


if __name__ == "__main__":
    main()
