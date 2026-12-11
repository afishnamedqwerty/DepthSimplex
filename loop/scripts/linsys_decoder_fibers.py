"""Test whether an exact decoder-equivalence class closes under the recurrent solver."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from linsys_family_audit import FORECAST, LENGTH, N, P, support, trajectory, write
from linsys_family_fit import read_jsonl, tv
from linsys_natural_repairs import decode, equations

ARMS = ("identity", "whole", "decoder_null", "angle_null", "answer_null", "equation_null")
HORIZONS = (1, 4, 8)


def decoder_space(model):
    # LayerNorm uses the mean and squared norm of x. Project onto the span of
    # the all-ones vector and the gain-adjusted rows of the full 32-way head.
    gain = model.ln_f.weight.detach().double()
    outputs = model.lm_head.weight.detach().double() * gain
    relevant = torch.cat((torch.ones_like(outputs[:1]), outputs), 0)
    _, s, vh = torch.linalg.svd(relevant, full_matrices=False)
    return vh[s > s[0] * 1e-10].T.contiguous()


def same_logits(base, donor, basis, gen):
    """Rotate the native null component without changing head projections, mean, or norm."""
    x, alt = base.double(), donor.double()
    fixed = (x @ basis) @ basis.T
    native_null = x - fixed
    source_null = alt - (alt @ basis) @ basis.T
    norm = native_null.norm(dim=1, keepdim=True)
    central = native_null / norm.clamp_min(1e-12)
    direction = source_null / source_null.norm(dim=1, keepdim=True).clamp_min(1e-12)
    angle = (central * direction).sum(1, keepdim=True).clamp(-1, 1)

    random = torch.randn(x.shape, generator=gen, dtype=torch.float64)
    random = random - (random @ basis) @ basis.T
    tangent = random - (random * central).sum(1, keepdim=True) * central
    tangent /= tangent.norm(dim=1, keepdim=True).clamp_min(1e-12)
    switched = fixed + norm * direction
    control = fixed + norm * (angle * central + (1 - angle.square()).clamp_min(0).sqrt() * tangent)
    return switched.to(base), control.to(base)


def summarized(rows):
    results = defaultdict(list)
    for r in rows:
        y = np.asarray(r["probabilities"])
        effects = y - y[:1]
        for j, arm in enumerate(ARMS):
            d = float(tv(effects[j], np.zeros_like(effects[j]))[0])
            ref = float(tv(effects[j], effects[1])[0])
            results[r["h"], arm].append((d, ref, r["equations"][0][r["row"]] != r["equations"][j][r["row"]],
                                        r["decoded"][0] != r["decoded"][j], r["initial_error"][j],
                                        r["initial_probability_error"][j], r["initial_top_changes"][j]))
    summary = {}
    for (h, arm), v in results.items():
        a = np.asarray(v)
        summary.setdefault(str(h), {})[arm] = dict(
            cases=len(a), mean_effect_points=100 * float(a[:, 0].mean()), substantial=int((a[:, 0] >= .05).sum()),
            native_candidate_changed=int(a[:, 3].sum()), target_equation_changed=int(a[:, 2].sum()),
            mean_distance_from_whole_effect_points=100 * float(a[:, 1].mean()),
            max_initial_full_vocab_logit_error=float(a[:, 4].max()),
            max_initial_full_vocab_tv_points=100 * float(a[:, 5].max()),
            initial_argmax_changed_cases=int((a[:, 6] > 0).sum()),
        )
    return summary


@torch.no_grad()
def run(model, task, systems, out):
    basis = decoder_space(model)
    rng = torch.Generator().manual_seed(408997)
    rows = []
    qualified = 0
    with (out / "replays.jsonl").open("x", buffering=1) as file:
        for s in systems:
            candidates = [r for r in s.get("traces", []) if r["branch"] == "rhs_joint"][:2]
            if not candidates:
                continue
            a = np.asarray(s["a"])
            b = np.asarray(s["b"])
            x0 = torch.zeros((1, LENGTH, model.config.n_embd))
            alt = np.repeat(b[None], 1 + len(candidates), 0)
            for j, item in enumerate(candidates, 1):
                eq = item["row"]
                alt[j, eq] = (alt[j, eq] + 2) % P
            seed = int.from_bytes(hashlib.sha256((s["id"] + "fiber").encode()).digest()[:4], "big")
            gen = torch.Generator().manual_seed(seed)
            x0[:, -N:] = torch.randn(x0[:, -N:].shape, generator=gen) * model.config.init_std
            h, enc = trajectory(model, task, np.repeat(a[None], len(alt), 0), alt, x0)
            clean, _ = decode(model, h[-1, 0], N, P)
            if clean.tolist() != s["solution"]:
                continue
            qualified += 1
            matrix = torch.from_numpy(a)
            target = torch.from_numpy(b)
            for j, c in enumerate(candidates, 1):
                t, eq = c["t"], c["row"]
                inds = support(matrix[eq], eq)
                ix = inds["joint"]
                base, donor = h[t, 0], h[t, j]
                x = base.repeat(len(ARMS), 1, 1)
                x[1, ix] = donor[ix]
                x[2, ix], x[3, ix] = same_logits(base[ix], donor[ix], basis, rng)
                x[4, inds["answers"]] = x[2, inds["answers"]]
                x[5, inds["equation"]] = x[2, inds["equation"]]
                logits = model.decode(x)
                initial = (logits - logits[:1]).abs().amax((1, 2))
                p_initial = logits.softmax(-1)
                p_error = ((p_initial - p_initial[:1]).abs().sum(-1) / 2).amax(1)
                changed = (logits.argmax(-1) != logits[:1].argmax(-1)).sum(1)
                torch.testing.assert_close(logits[2:], logits[:1].expand(len(ARMS) - 2, -1, -1),
                                           atol=5e-5, rtol=2e-5)
                norm = (x - x[:1]).flatten(1).norm(dim=1)
                torch.testing.assert_close(norm[2], norm[3], atol=1e-5, rtol=1e-5)
                for step in range(1, FORECAST + 1):
                    x = model.step(x, enc[:1])
                    if step in HORIZONS:
                        code, prob = decode(model, x, N, P)
                        original, _ = decode(model, h[t + step, 0], N, P)
                        torch.testing.assert_close(code[0], original, atol=0, rtol=0)
                        record = dict(id=s["id"], row=eq, t=t, h=step, initial_error=initial.tolist(),
                                      initial_probability_error=p_error.tolist(), initial_top_changes=changed.tolist(),
                                      edit_norm=norm.tolist(), probabilities=prob.flatten(1).tolist(),
                                      decoded=code.tolist(), equations=equations(matrix, target, code, P).tolist())
                        rows.append(record)
                        write(file, record)
    (out / "summary.json").write_text(json.dumps(dict(
        qualified_systems=qualified, decoder_row_space_rank=basis.shape[1],
        ambient_dim=basis.shape[0], arms=ARMS, summary=summarized(rows),
    ), indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    from loopscape.linsys import LoopedTransformer, task

    a.out.mkdir(parents=True, exist_ok=True)
    run(LoopedTransformer.from_checkpoint(a.checkpoint), task, read_jsonl(a.test / "systems.jsonl"), a.out)


if __name__ == "__main__":
    main()
