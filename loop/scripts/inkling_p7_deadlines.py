"""Replay P6-B prefixes up to token ten, and remeasure forced choices for rollout zero of every case."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_layout_gate import float32_arithmetic
from loop_interp import LoopTelemetryHook, extract_pass_features
from loop_interp._inkling_ops import budget

SOURCE = Path("results/inkling_p6_alignment")


def batches(seqs, size=12):
    lengths = np.array(list(map(len, seqs)))
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        for i in range(0, len(indices), size):
            yield indices[i : i + size].tolist()


def confidence(logits):
    prob = logits.float().softmax(-1)
    entropy = -(prob * prob.clamp_min(1e-30).log()).sum(-1)
    return torch.cat((entropy[:, None], prob.topk(5).values), 1).cpu().numpy()


@torch.no_grad()
def main(folder):
    plan = json.loads((SOURCE / "design.json").read_text())
    capture = json.loads((SOURCE / "capture.json").read_text())
    scenarios = plan["scenarios"]
    rows = capture["rollouts"]
    manifest = json.loads(Path("runs/inkling_chat_pilot/manifest.json").read_text())
    assert plan["model"] == manifest["commit"] and plan["depth"] == 3
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    model.eval()
    hook = LoopTelemetryHook(model)
    ids = plan["ab_ids"]
    suffix = tok.encode(" Final choice:", add_special_tokens=False)
    seqs = [scenarios[r["sid"]]["t1_tokens"] + r["gen_tokens"] for r in rows]
    assert all(len(r["gen_tokens"]) == 10 for r in rows)
    selected = sorted([i for i, r in enumerate(rows) if r["rollout"] == 0], key=lambda i: rows[i]["sid"])
    assert [rows[i]["sid"] for i in selected] == list(range(64))
    folder.mkdir(exist_ok=True, parents=True)
    design = dict(
        model=plan["model"],
        softcap=model.logit_softcap.softcap,
        selected=selected,
        suffix=suffix,
        input_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                SOURCE / "design.json",
                SOURCE / "capture.json",
                SOURCE / "features.npz",
                Path(__file__),
            ]
        },
    )
    design_path = folder / "design.json"
    if design_path.exists():
        assert design == json.loads(design_path.read_text())
    else:
        design_path.write_text(json.dumps(design, indent=2))
    before = folder / "before.npz"
    if not before.exists():
        features = np.empty((len(rows), 3, 301), dtype=np.float32)
        prose = np.empty((len(rows), 6), dtype=np.float32)
        for b, ix in enumerate(batches(seqs)):
            t = torch.tensor([seqs[i] for i in ix], device=model.device)
            logged = []
            handle = model.register_forward_hook(
                lambda mod, args, out: logged.append(confidence(out.logits[:, -1]))
            )
            try:
                recs = hook.capture(t, 3, candidate_ids=ids, coda_mode="t3_full")
            finally:
                handle.remove()
            assert len(logged) == 1
            prose[ix] = logged[0]
            features[ix] = np.stack([extract_pass_features(r, channel="tier1_plus_coda_t3") for r in recs])
            print("Before suffix", b, len(ix), flush=True)
        np.savez_compressed(before, features=features, prose=prose)
    # Each probe receives only the first k generated tokens and a common forced suffix.
    # RMS, rho and next-symbol entropy come from the position immediately BEFORE the
    # suffix. Compare overlapping step 4 and 10 measurements with independent prefixes.
    series = folder / "series.npz"
    if series.exists():
        return
    inputs = [seqs[i][: len(seqs[i]) - 10 + k] + suffix for i in selected for k in range(1, 11)]
    pos = -len(suffix) - 1
    outputs = np.empty((len(inputs), 8), dtype=np.float32)
    writers = []
    ratios = []

    def write(mod, args, out):
        writers.append(out[:, pos].float().square().mean(-1).sqrt())

    def gate(mod, args, out):
        x, m = [t[:, pos].float() for t in args[:2]]
        h = mod.down_proj(torch.cat([mod.norm(x), mod.norm(m)], -1).to(mod.down_proj.weight.dtype)).float()
        keep = 1 - torch.tanh(mod.forget_gate_proj(h))
        gain = torch.tanh(mod.message_gate_proj(h))
        ratios.append((gain * m).norm(dim=-1) / ((keep * x).norm(dim=-1) + 1e-8))

    with ExitStack() as stack, budget(model, 3):
        layers = model.model.language_model.layers
        for l in (11, 17):
            stack.callback(layers[l].register_forward_hook(write).remove)
        for layer in layers[6:18]:
            for site in ("q", "k", "v", "mlp"):
                stack.callback(getattr(layer, f"{site}_message_gate").register_forward_hook(gate).remove)
        for b, ix in enumerate(batches(inputs)):
            writers.clear()
            ratios.clear()
            t = torch.tensor([inputs[i] for i in ix], device=model.device)
            z = model(input_ids=t, use_cache=False, logits_to_keep=-pos).logits.float()
            assert len(writers) == 6 and len(ratios) == 96
            outputs[ix, :2] = z[:, -1, ids].cpu().numpy()
            outputs[ix, 2] = torch.stack(writers[-2:]).mean(0).cpu().numpy()
            outputs[ix, 3] = torch.stack(ratios[-48:]).mean(0).cpu().numpy()
            outputs[ix, 4:6] = confidence(z[:, 0])[:, :2]
            outputs[ix, 6] = z[:, -1].softmax(-1)[:, ids].sum(-1).cpu().numpy()
            outputs[ix, 7] = z[:, -1].argmax(-1).cpu().numpy()
            del z
            print("Position probes", b, len(ix), flush=True)
    np.savez_compressed(series, data=outputs.reshape(64, 10, 8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    main(ap.parse_args().folder)
