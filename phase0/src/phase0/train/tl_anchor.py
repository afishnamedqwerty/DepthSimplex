"""TransformerLens HookedTransformer twin of the anchor (published Simplex configuration, default biases).

Trained with the same recipe and the same counter-based data stream as the custom model; evaluated with the
same Evaluator. Checkpoints are TL state dicts (safetensors).
"""
from __future__ import annotations

import json
import time

import torch

from phase0.processes.mess3 import load_process, sample_batch
from phase0.registry import git_commit, register, run_id_for
from phase0.train.checkpoints import ckpt_path, run_dir, save_state, write_manifest
from phase0.train.loop import Evaluator, data_seed_for, make_loader
from phase0.train.schedule import checkpoint_steps


def tl_config(mcfg: dict):
    from transformer_lens import HookedTransformerConfig

    return HookedTransformerConfig(
        n_layers=mcfg["n_layers"], d_model=mcfg["d_model"], n_ctx=mcfg["context"], d_head=mcfg["d_head"],
        n_heads=mcfg["n_heads"], d_mlp=mcfg["d_mlp"], d_vocab=mcfg["vocab"], act_fn="gelu", gated_mlp=True,
        normalization_type="RMS", positional_embedding_type="rotary", rotary_dim=mcfg["d_head"],
        initializer_range=mcfg["init_std"], init_mode="gpt2", seed=None, device="cuda", default_prepend_bos=False,
        dtype=torch.float32)


def build_tl(mcfg: dict, seed: int):
    from transformer_lens import HookedTransformer

    from phase0.determinism import seed_all

    seed_all(seed)
    return HookedTransformer(tl_config(mcfg)).cuda()


def load_tl(rdir, seed: int, step: int):
    from safetensors.torch import load_file

    cfg = json.loads((rdir / "config.json").read_text())
    m = build_tl(cfg["model"], seed)
    m.load_state_dict(load_file(str(ckpt_path(rdir, seed, step))), strict=False)
    return m.eval()


def train_tl_anchor(group: str, name: str, mcfg: dict, tcfg: dict, seed: int = 0, log=print) -> dict:
    process = load_process("p2")
    rdir = run_dir(group, name)
    rdir.mkdir(parents=True, exist_ok=True)
    full = {"process": process.to_dict(), "process_hash": process.hash, "model": mcfg, "train": tcfg,
            "seeds": [seed], "impl": "transformer_lens"}
    (rdir / "config.json").write_text(json.dumps(full, indent=1))
    model = build_tl(mcfg, seed).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                            weight_decay=tcfg.get("weight_decay", 0.0), eps=1e-8)
    steps = int(tcfg["steps"])
    ckpts = set(checkpoint_steps(steps, tcfg.get("checkpoints", 40)))
    ev = Evaluator(process, tcfg["eval_sequences"], tcfg["probe_sequences"])
    hashes = {"0": save_state(model.state_dict(), ckpt_path(rdir, seed, 0))}
    last = f"blocks.{mcfg['n_layers'] - 1}.hook_resid_post"

    def logits_fn(tk):
        return model(tk.long())

    def resid_fn(tk):
        logits, cache = model.run_with_cache(tk.long(), names_filter=lambda n: n == last)
        return logits, cache[last]

    metrics = open(rdir / "metrics.jsonl", "a")
    history = []
    t0 = time.time()
    step = 0
    for batch in make_loader(process, [data_seed_for(seed)], tcfg["batch_size"], 1, steps, tcfg.get("workers", 6)):
        step += 1
        tk = batch[0].cuda(non_blocking=True).long()
        logits = model(tk)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tk[:, 1:].reshape(-1).long())
        loss.backward()
        if tcfg.get("clip_grad"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["clip_grad"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step in ckpts:
            hashes[str(step)] = save_state(model.state_dict(), ckpt_path(rdir, seed, step))
        if step % tcfg["eval_every"] == 0 or step == steps:
            model.eval()
            m = ev.run(logits_fn, resid_fn)
            model.train()
            m.update(step=step, seed=seed)
            history.append(m)
            metrics.write(json.dumps(m) + "\n")
            metrics.flush()
            log(f"[{name}] step {step} excess={m['excess']:.2e} r2={m['belief_r2']:.4f} "
                f"{step * tk.numel() / (time.time() - t0):.3g} tok/s")
    metrics.close()
    el = time.time() - t0
    man = {"run_id": run_id_for(full), "group": group, "name": name, "impl": "transformer_lens", "model": mcfg,
           "train": tcfg, "seeds": [seed], "final_step": steps, "checkpoints": {str(seed): hashes},
           "final": {str(seed): history[-1]}, "elapsed_s": el, "tokens_per_s": steps * tk.numel() / el,
           "commit": git_commit(), "seed_status": {str(seed): "completed"}}
    write_manifest(rdir, man)
    register("train", f"{group}/{name}", full, process=f"p2:{process.hash}", model_cfg=mcfg,
             seeds={"init": [seed], "data": [data_seed_for(seed)]},
             checkpoint_paths={str(seed): {k: str(ckpt_path(rdir, seed, int(k))) + "#" + h[:16] for k, h in hashes.items()}},
             bayes_gap={str(seed): history[-1]["excess"]}, extra={"impl": "transformer_lens", "elapsed_s": el},
             run_id=man["run_id"])
    return man


__all__ = ["train_tl_anchor", "load_tl", "build_tl", "sample_batch"]
