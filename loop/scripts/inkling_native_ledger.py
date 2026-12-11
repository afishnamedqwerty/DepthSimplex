"""Discover Mess3 reader events on untouched trajectories, then independently replay their masks."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

from inkling_cot import split_channels
from inkling_parity_belief import PREFIX
from inkling_reconstruct_cot import generate
from inkling_transition_cases import MESS3
from inkling_two_pass import candidate_ids, read_forward
from inkling_used_evidence import weighted_reads
from phase0.analysis.inkling import budget, load_checkpoint
from phase0.analysis.mattr import sigmoid_topk
from phase0.processes.filter import run_filter

BASE = 3
LENGTH = 7
STEPS = LENGTH - BASE
PROJ = 16
RANK = 8
SEED = 63923
EVENTS = [(t, j) for t in range(STEPS) for j in range(BASE + t)]
WIDTH = 28
FLOORS = (1.5, 3.0, 5.0)


def write(sink, row):
    sink.write(json.dumps(row, allow_nan=False) + "\n")


def references(word):
    return run_filter(MESS3, np.asarray([["ABC".index(c) for c in word]]))["b"][0, BASE + 1 :]


def cases():
    rng = np.random.default_rng(SEED)
    sizes = {"fit": 48, "verify": 36, "test": 24}
    out = {s: [] for s in sizes}
    seen = set()
    while any(len(out[s]) < n for s, n in sizes.items()):
        hidden = int(rng.integers(3))
        word = ""
        for _ in range(LENGTH):
            hidden = int(rng.choice(3, p=[0.7 if k == hidden else 0.15 for k in range(3)]))
            word += "ABC"[rng.choice(3, p=[0.6 if k == hidden else 0.2 for k in range(3)])]
        role = ("fit", "verify", "test")[sum("ABC".index(c) for c in word[:BASE]) % 3]
        if word not in seen and len(out[role]) < sizes[role]:
            # Preserve natural emission histories while enriching the test
            # cohort for larger analytic belief revisions.
            update = references(word)
            large = (np.abs(np.diff(update, axis=0)).sum(1) / 2 > 0.35).sum()
            if role == "test" and len(out["test"]) % 2 == 0 and not large:
                continue
            out[role].append(word)
            seen.add(word)
    return out


class Circuit:
    def __init__(self, model, header, ids, depth=3):
        self.model, self.header, self.ids = model, header, ids
        cfg = model.model.language_model.config
        self.core = model.model.language_model
        self.layers = tuple(range(cfg.loop_layer_index_start, cfg.loop_layer_index_end))
        self.sites = tuple((p + 1, i) for p in range(depth) for i in self.layers)
        rng = torch.Generator().manual_seed(SEED)
        basis = torch.randn(cfg.hidden_size, PROJ, generator=rng).to(model.device) / PROJ**0.5
        self.proj = {
            i: self.core.layers[i].self_attn.o_proj.linear.weight.detach().float().T @ basis
            for i in self.layers
        }

    @torch.no_grad()
    def traverse(self, words, edits=None, capture=False, decorate=None, prefix_cache=None, capture_logits=False):
        device = self.model.device
        values = torch.tensor([[self.ids["ABC".index(c)] for c in w] for w in words], device=device)
        cache = prefix_cache
        if cache is None:
            prefix = torch.cat((self.header.expand(len(words), -1), values[:, :BASE]), 1)
            _, _, cache = read_forward(self.model, prefix, use_cache=True)
        states, native, mass, observed, attention, writers = [], [], [], [], [], []
        logits = []
        for t in range(STEPS):
            gathered, magnitudes, seen, gates = {}, {}, {}, {}
            n = BASE + t + 1

            def gate_hook(i):
                def save(module, args, out):
                    gates[i] = out[:, -1].float().sigmoid()

                return save

            def attention_hook(i):
                def inspect(module, args, kwargs, out):
                    p = seen[i] = seen.get(i, 0) + 1
                    unit = (p - 1) * len(self.layers) + self.layers.index(i)
                    if not capture and not bool(edits[:, t, unit].any()):
                        return
                    v = cache.layers[i + kwargs.get("cache_offset", 0)].values
                    weights = out[1]
                    if v.shape[-2] != weights.shape[-1]:
                        raise RuntimeError("Expected a full eager attention window")
                    ix = torch.arange(v.shape[-2] - n, v.shape[-2], device=device)
                    g = gates[i]
                    if capture:
                        w = weights[:, :, -1, ix]
                        packet = (weighted_reads(w, v[:, :, ix]) * g[:, None]) @ self.proj[i]
                        gathered[unit] = F.pad(packet, (0, 0, 0, LENGTH - n)).cpu()
                        magnitudes[unit] = F.pad(w.float().mean(1), (0, LENGTH - n)).cpu()
                        return
                    active = edits[:, t, unit, :n]
                    scale = torch.ones((len(words), v.shape[-2]), device=device, dtype=v.dtype)
                    scale[:, ix] -= active.to(v)
                    edited = repeat_kv(v * scale[:, None, :, None], module.num_key_value_groups)
                    heads = (weights @ edited).transpose(1, 2).contiguous().flatten(2)
                    patched = module.o_proj.linear((heads.float() * g[:, None]).to(heads))
                    return torch.where(active.any(-1)[:, None, None], patched, out[0]), weights

                return inspect

            with ExitStack() as hooks:
                if decorate is not None:
                    decorate(hooks, t)
                if capture or edits is not None:
                    for i in self.layers:
                        attn = self.core.layers[i].self_attn
                        hooks.callback(attn.o_proj.gate_proj.register_forward_hook(gate_hook(i)).remove)
                        hooks.callback(attn.register_forward_hook(attention_hook(i), with_kwargs=True).remove)
                h, z, cache = read_forward(self.model, values[:, n - 1 : n], cache=cache, use_cache=True)
            states.append(h[:, -2:].flatten(1).float().cpu())
            native.append(z[:, self.ids].softmax(-1).cpu())
            mass.append(z.softmax(-1)[:, self.ids].sum(-1).cpu())
            if capture_logits:
                logits.append(z.cpu())
            if capture:
                observed.append(torch.stack([gathered[k] for k in range(len(self.sites))], 1))
                attention.append(torch.stack([magnitudes[k] for k in range(len(self.sites))], 1))
                writers.append(h.float().cpu())
        result = {k: torch.stack(a, 1) for k, a in (("h", states), ("native", native), ("mass", mass))}
        if capture_logits:
            result["logits"] = torch.stack(logits, 1)
        if capture:
            result.update(writes=torch.stack(observed, 1), attention=torch.stack(attention, 1),
                          writers=torch.stack(writers, 1))
        return result


def batch_capture(circuit, words):
    parts = [circuit.traverse(words[i : i + 8], capture=True) for i in range(0, len(words), 8)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def ridge(values, labels, strength):
    x = values.float()
    m, y = x.mean(0), labels.mean(0)
    a = x - m
    gram = a @ a.T
    l = gram.diag().mean().clamp_min(1e-7) * strength
    coef = a.T @ torch.linalg.solve(gram + l * torch.eye(len(a)), labels - y)
    return coef, y - m @ coef


def fit_decoder(fit, posterior):
    # A small MAttr-style shared gate is learned on the observation
    # decoder. The independent physical test uses the frozen hard mask.
    torch.manual_seed(SEED)
    x = fit["writes"].sum(-2).flatten(0, 1)
    ref = posterior.flatten(0, 1)
    center, scale = x.mean(0), x.std(0).clamp_min(0.005)
    z = (x - center) / scale
    logits = torch.nn.Parameter(torch.zeros(x.shape[1]))
    head = torch.nn.Parameter(torch.randn(x.shape[1], PROJ, 3) * 0.01)
    bias = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([logits, head, bias], lr=0.025, weight_decay=0.002)
    for i in range(300):
        width = (RANK, 12, 20)[i % 3]
        g = sigmoid_topk(logits, width, iters=24)
        estimate = torch.einsum("nrd,rdc,r->nc", z, head, g) + bias
        loss = F.kl_div(estimate.log_softmax(-1), ref, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mask = logits.detach().argsort(descending=True)[:RANK]
    return dict(
        center=center, scale=scale, head=head.detach(), bias=bias.detach(), mask=mask, scores=logits.detach()
    )


def decoder(x, fit, sites):
    keep = torch.zeros(len(fit["scores"]))
    keep[sites] = 1
    z = (x - fit["center"]) / fit["scale"]
    return (torch.einsum("...rd,rdc,r->...c", z, fit["head"], keep) + fit["bias"]).softmax(-1)


def local_source_fit(fit, words, mask):
    x, y, z = [], [], []
    for t, j in EVENTS:
        x.append(fit["writes"][:, t, mask, j])
        y.append(F.one_hot(torch.tensor(["ABC".index(w[j]) for w in words]), 3).float())
        z.append(
            torch.tensor(
                np.asarray(
                    [
                        run_filter(MESS3, np.array([["ABC".index(c) for c in w[: j + 1]]]))["b"][0, -1]
                        for w in words
                    ]
                ),
                dtype=torch.float32,
            )
        )
    packets, labels = torch.cat(x), torch.cat((torch.cat(y), torch.cat(z)), 1)
    return {
        "joint": ridge(packets.flatten(1), labels, 0.02),
        "sites": [ridge(packets[:, i], labels, 0.02) for i in range(len(mask))],
    }


def p_read(h, head):
    w, b = head
    return (h @ w + b).softmax(-1)


def ranking(trace, fit, ind):
    x = trace["writes"][ind]
    y = x.sum(-2)
    base = decoder(y, fit, fit["mask"])
    scores = dict(masked=[], write=[], attention=[], recency=[], random=[])
    rng = np.random.default_rng(SEED + ind)
    for t, j in EVENTS:
        pred = decoder(y[t] - x[t, :, j], fit, fit["mask"])
        scores["masked"].append(float((pred - base[t]).abs().sum() / 2))
        scores["write"].append(float(x[t, :, j].norm()))
        scores["attention"].append(float(trace["attention"][ind, t, :, j].sum()))
        scores["recency"].append(float(j - BASE - t))
        scores["random"].append(float(rng.random()))
    return scores, base


def pair_for(values):
    rank = sorted(range(len(values)), key=lambda i: (-values[i], i))
    for a in rank:
        t, j = EVENTS[a]
        for b in rank:
            u, k = EVENTS[b]
            if t != u and j != k and max(j, k) < BASE + min(t, u):
                return sorted((a, b), key=lambda i: EVENTS[i][0])
    raise RuntimeError("No pair of events has two distinct times and a supported reversal")


def event_mask(dest, event, sites):
    t, j = event
    dest[t, sites, j] = True


def schedule(mask, offset, pair, sites):
    a, b = [EVENTS[i] for i in pair]
    event_mask(mask[offset], a, sites)
    event_mask(mask[offset + 1], b, sites)
    event_mask(mask[offset + 2], a, sites)
    event_mask(mask[offset + 2], b, sites)
    event_mask(mask[offset + 3], (a[0], b[1]), sites)
    event_mask(mask[offset + 3], (b[0], a[1]), sites)


def measurements(circuit, word, masks, heads):
    out = circuit.traverse([word] * WIDTH, edits=masks.to(circuit.model.device))
    return dict(
        native=out["native"].tolist(),
        mass=out["mass"].tolist(),
        post=[p_read(out["h"], h).tolist() for h in heads],
    )


def forecast(circuit, word, fit, heads, pair, rand):
    mask = torch.zeros((WIDTH, STEPS, len(circuit.sites), LENGTH), dtype=torch.bool)
    learned = fit["mask"]
    # Distinct packets. Both use the same width and identity lanes.
    schedule(mask, 1, pair, learned)
    schedule(mask, 5, pair, rand)
    schedule(
        mask, 9, pair, torch.tensor([s for s in range(len(circuit.sites)) if s not in set(learned.tolist())])
    )
    return measurements(circuit, word, mask, heads)


def audit_target(circuit, word, heads, pair):
    mask = torch.zeros((WIDTH, STEPS, len(circuit.sites), LENGTH), dtype=torch.bool)
    schedule(mask, 1, pair, slice(None))
    for i, event in enumerate(EVENTS):
        event_mask(mask[5 + i], event, slice(None))
    return measurements(circuit, word, mask, heads)


def record_ledger(trace, fit, i, probe):
    ledger = []
    mask = fit["mask"]
    x = trace["writes"][i]
    weight, bias = probe["joint"]
    for t in range(STEPS):
        for j in range(BASE + t):
            z = x[t, mask, j].flatten() @ weight + bias
            estimate = z[3:].clamp_min(1e-5)
            estimate /= estimate.sum()
            readers = []
            for k, (w, b) in zip(mask.tolist(), probe["sites"], strict=True):
                y = x[t, k, j] @ w + b
                q = y[3:].clamp_min(1e-5)
                readers.append(
                    dict(
                        site=k,
                        source_symbol="ABC"[y[:3].argmax().item()],
                        belief=(q / q.sum()).tolist(),
                        write_norm=float(x[t, k, j].norm()),
                    )
                )
            ledger.append(
                dict(
                    update=BASE + t + 1,
                    source_position=j + 1,
                    sites=mask.tolist(),
                    source_symbol="ABC"[z[:3].argmax().item()],
                    source_reference_estimate=estimate.tolist(),
                    readers=readers,
                    reader_write_norm=x[t, :, j].norm(dim=-1).tolist(),
                )
            )
    return ledger


def cot_prompt(word, compact=False):
    if compact:
        return (
            "The observations in order are " + " ".join(word) + ". Start with b=(1/3,1/3,1/3). "
            "For each observation form u=0.55*b+0.15 in every coordinate, multiply the coordinate named "
            "by the observation by 3, and normalize to get the next b. Give STEP 6: (A, B, C) and "
            "STEP 7: (A, B, C) as decimal triples. Then give READ 6 and READ 7. For each step t, choose "
            "the position in 1 through t-1 whose skipped emission produces the largest total-variation difference. "
            "A skipped emission still applies u=0.55*b+0.15. Put the requested numbers before any brief explanation."
        )
    return (
        PREFIX + " " + " ".join(word) + ". Show a short Bayesian calculation. "
        "Use the uniform initial state. Report normalized posteriors for A,B,C after observations 6 and 7. "
        "At each of those steps, also identify the most influential earlier observation by its position, "
        "using the posterior change if its emission were unobserved. Write "
        "STEP 6: (A prob, B prob, C prob), STEP 7: (A prob, B prob, C prob), READ 6: position, READ 7: position."
    )


def cot_rows(model, tok, words, out, cap, effort="minimal", batch_size=8, compact=False):
    with out.open("x", buffering=1) as sink:
        queues = {}
        for w in words:
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": cot_prompt(w, compact)}],
                tokenize=False,
                reasoning_effort=effort,
                add_generation_prompt=True,
            )
            ids = tok.encode(prompt, add_special_tokens=False)
            queues.setdefault(len(ids), []).append((w, ids))
        for rows in queues.values():
            for start in range(0, len(rows), batch_size):
                cohort = rows[start : start + batch_size]
                tokens, done = generate(
                    model, tok, torch.tensor([x for _, x in cohort], device=model.device), cap
                )
                for (w, _), seq, status in zip(cohort, tokens, done, strict=True):
                    raw, thought, answer = split_channels(tok, seq)
                    write(
                        sink,
                        dict(
                            history=w,
                            terminated=status,
                            token_count=len(seq),
                            raw=raw,
                            thought=thought,
                            answer=answer,
                        ),
                    )
                print("Written comparator recorded", len(cohort), "histories", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cap", type=int, default=192)
    p.add_argument("--cot", type=int, default=12)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    settings = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(settings["packed_snapshot"])
    prefix, ids = candidate_ids(tok, PREFIX, "ABC")
    model = load_checkpoint(settings["commit"], settings["packed_snapshot"])
    grouped = cases()
    for w in sum(grouped.values(), []):
        assert tok.encode(PREFIX + " " + " ".join(w), add_special_tokens=False) == prefix.tolist() + [
            ids["ABC".index(c)] for c in w
        ]
    circuit = Circuit(model, prefix[None].to(model.device), ids)
    with budget(model, 3):
        fit = batch_capture(circuit, grouped["fit"])
        verify = batch_capture(circuit, grouped["verify"])
        clean = batch_capture(circuit, grouped["test"])
        actual = {
            k: torch.tensor(np.stack([references(w) for w in rows]), dtype=torch.float32)
            for k, rows in grouped.items()
        }
        masked = fit_decoder(fit, actual["fit"])
        source = local_source_fit(fit, grouped["fit"], masked["mask"])
        # The verifier heads have nonoverlapping source-prefix folds.
        heads = [
            ridge(x["h"].flatten(0, 1), y.flatten(0, 1).log(), 0.04)
            for x, y in ((fit, actual["fit"]), (verify, actual["verify"]))
        ]
        passage = len(circuit.layers)

        def stage_packets(x, p):
            return x["writes"][:, :, p * passage : (p + 1) * passage].sum(-2).flatten(-2)

        pass_heads = [
            ridge(stage_packets(fit, p).flatten(0, 1), actual["fit"].flatten(0, 1).log(), 0.04)
            for p in range(3)
        ]
        frozen = dict(
            checkpoint=settings["commit"],
            seed=SEED,
            events=EVENTS,
            sites=circuit.sites,
            masked=masked["mask"].tolist(),
            histories=grouped,
            cap=a.cap,
            cot_histories=grouped["test"][: a.cot],
            floors=FLOORS,
        )
        (a.out / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        torch.save(
            dict(masked=masked, source=source, heads=heads, pass_heads=pass_heads), a.out / "decoders.pt"
        )
        generator = torch.Generator().manual_seed(SEED + 7)
        with (
            (a.out / "nominations.jsonl").open("x", buffering=1) as pre,
            (a.out / "forecasts.jsonl").open("x", buffering=1) as forecasts,
            (a.out / "audits.jsonl").open("x", buffering=1) as audit,
        ):
            for i, w in enumerate(grouped["test"]):
                scores, b = ranking(clean, masked, i)
                pairs = {k: pair_for(v) for k, v in scores.items()}
                random = torch.randperm(len(circuit.sites), generator=generator)[:RANK]
                write(
                    pre,
                    dict(
                        history=w,
                        scores=scores,
                        pairs=pairs,
                        random_sites=random.tolist(),
                        ledger=record_ledger(clean, masked, i, source),
                        belief_masked=b.tolist(),
                        exact=actual["test"][i].tolist(),
                        clean=clean["native"][i].tolist(),
                        belief_by_pass=[
                            p_read(stage_packets(clean, k)[i], h).tolist() for k, h in enumerate(pass_heads)
                        ],
                        verifier=[p_read(clean["h"][i], h).tolist() for h in heads],
                    ),
                )
                pred = forecast(circuit, w, masked, heads, pairs["masked"], random)
                write(forecasts, dict(history=w, forecast=pred))
                true = audit_target(circuit, w, heads, pairs["masked"])
                write(audit, dict(history=w, target=true))
                print("Precommitted and replayed", w, flush=True)
        cot_rows(model, tok, grouped["test"][: a.cot], a.out / "written.jsonl", a.cap)


if __name__ == "__main__":
    main()
