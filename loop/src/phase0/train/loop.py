"""Seed-batched training loop with held-out Bayes-gap evaluation, log-spaced checkpoints, plateau extension,
divergence restarts, exact resume, tensorboard logging and registry rows.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from phase0.analysis.readouts import fit_ridge, r2
from phase0.model.batched import SeedStack, clip_per_seed, init_models
from phase0.model.transformer import ModelConfig, next_token_loss
from phase0.processes.datasets import eval_set, probe_set
from phase0.processes.filter import unigram_loss
from phase0.processes.mess3 import Process, load_process, sample_batch
from phase0.registry import git_commit, register, run_id_for
from phase0.train.checkpoints import ckpt_path, run_dir, save_state, write_manifest
from phase0.train.schedule import checkpoint_steps, extension_steps

BANDS = {"1-16": (1, 16), "17-64": (17, 64), "65+": (65, 10**9)}


def data_seed_for(seed: int) -> int:
    return 1000 + int(seed)


class StepBatches(Dataset):
    """Item i = batch for training step ``start + i`` for every seed: uint8 [n_seeds, B, T]."""

    def __init__(self, process: Process, data_seeds: list[int], batch: int, start: int, stop: int):
        self.process, self.data_seeds, self.batch, self.start, self.stop = process, data_seeds, batch, start, stop

    def __len__(self):
        return self.stop - self.start + 1

    def __getitem__(self, i):
        step = self.start + i
        return torch.from_numpy(np.stack([sample_batch(self.process, self.batch, ds, step) for ds in self.data_seeds]))


def make_loader(process, data_seeds, batch, start, stop, workers=6):
    ds = StepBatches(process, data_seeds, batch, start, stop)
    return DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=4 if workers else None,
                      persistent_workers=False, pin_memory=True)


# --------------------------------------------------------------------------------------------- evaluation
class Evaluator:
    def __init__(self, process: Process, n_eval: int, n_probe: int, device="cuda"):
        ev = eval_set(process, n_eval)
        pr = probe_set(process, n_probe)
        self.tokens = torch.from_numpy(ev["tokens"]).to(device)
        self.bayes = torch.from_numpy(ev["bayes_loss"]).double().to(device)  # [N, L]
        self.probe_tokens = torch.from_numpy(pr["tokens"]).to(device)
        self.probe_b = torch.from_numpy(pr["belief"]).to(device)
        self.unigram = unigram_loss(process)
        self.device = device

    @torch.no_grad()
    def run(self, logits_fn, resid_fn, chunk=512) -> dict:
        """logits_fn(tokens[B,T]) -> logits; resid_fn(tokens) -> (logits, final pre-norm residual)."""
        N, T = self.tokens.shape
        tot = torch.zeros(T - 1, dtype=torch.float64, device=self.device)
        for i in range(0, N, chunk):
            tk = self.tokens[i:i + chunk]
            lg = logits_fn(tk)
            ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                                                   tk[:, 1:].reshape(-1).long(), reduction="none")
            tot += ce.view(tk.shape[0], T - 1).double().sum(0)
        model_pos = tot / N
        bayes_pos = self.bayes.mean(0)
        excess_pos = (model_pos - bayes_pos).cpu().numpy()  # index t-1 for target token t
        out = {"loss": float(model_pos.mean()), "bayes": float(bayes_pos.mean()),
               "excess": float(excess_pos.mean())}
        for band, (lo, hi) in BANDS.items():
            sl = excess_pos[lo - 1:min(hi, T - 1)]
            out[f"excess_{band}"] = float(sl.mean()) if len(sl) else float("nan")
        # Emergence R² at the last residual site (positions >= 1), sequence-level 50/50 split.
        Np = self.probe_tokens.shape[0]
        Xs = []
        for i in range(0, Np, chunk):
            Xs.append(resid_fn(self.probe_tokens[i:i + chunk])[1][:, 1:].float())
        X = torch.cat(Xs)  # [Np, T-1, d]
        Y = self.probe_b[:, 1:]
        h = Np // 2
        d = X.shape[-1]
        rid = fit_ridge(X[:h].reshape(-1, d), Y[:h].reshape(-1, Y.shape[-1]),
                        groups=torch.arange(h, device=X.device).repeat_interleave(T - 1), device=self.device)
        out["belief_r2"] = r2(rid(X[h:].reshape(-1, d)), Y[h:].reshape(-1, Y.shape[-1]))
        return out


# --------------------------------------------------------------------------------------------- training
def _resume_path(rdir: Path) -> Path:
    return rdir / "resume.pt"


def _plateau_decision(history: list[dict], seeds: list[int], step: int, train_cfg: dict) -> dict[int, bool]:
    """Plateau rule (Q1): a seed plateaued if its eval excess moved < tolerance over the last window steps."""
    window = int(train_cfg.get("plateau_window", 5000))
    tol = float(train_cfg.get("plateau_tolerance", 1e-5))
    out = {}
    for s in seeds:
        hs = {h["step"]: h["excess"] for h in history if h["seed"] == s}
        prev = hs.get(step - window)
        out[s] = prev is not None and abs(hs[step] - prev) < tol
    return out


def _warm_start(src: Path, rdir: Path, stack: SeedStack, opt, process, seeds: list[int], train_cfg: dict,
                steps: int, k: int, device: str, log, name: str) -> tuple[list[dict], dict]:
    """Continue a finished planned-length run past ``steps`` without recomputing steps 1..steps.

    Weights: the source run's step-``steps`` checkpoints. Adam moments: re-estimated at those weights by ``k`` lr = 0
    steps over the source run's own data steps ``steps-k+1..steps`` (Adam's bias correction makes the k-step estimate
    unbiased; parameters are asserted unchanged). Checkpoint files, hashes and eval history up to ``steps`` are copied,
    so the plateau rule sees exactly the source run's history. Returns (history, checkpoint hashes)."""
    man = json.loads((src / "manifest.json").read_text())
    if man["final_step"] != steps or man["seeds"] != list(seeds) or \
            any(v != "completed" for v in man["seed_status"].values()):
        raise ValueError(f"warm start source {src} is not a completed {steps}-step run of seeds {seeds}")
    for i, s in enumerate(seeds):
        stack.load_seed(i, {k_: v.to(device) for k_, v in load_file(str(ckpt_path(src, s, steps))).items()})
        (rdir / f"seed{s}").mkdir(parents=True, exist_ok=True)
        for f in (src / f"seed{s}").glob("step*.safetensors"):
            shutil.copy2(f, rdir / f"seed{s}" / f.name)
    history = [json.loads(line) for line in (src / "metrics.jsonl").read_text().splitlines() if line.strip()]
    history = [h for h in history if h["step"] <= steps]
    (rdir / "metrics.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    before = {k_: v.detach().clone() for k_, v in stack.params.items()}
    lrs = [g["lr"] for g in opt.param_groups]
    for g in opt.param_groups:
        g["lr"] = 0.0
    t0 = time.time()
    for batch in make_loader(process, [data_seed_for(s) for s in seeds], train_cfg["batch_size"], steps - k + 1, steps,
                             train_cfg.get("workers", 6)):
        stack.losses(batch.to(device, non_blocking=True)).sum().backward()
        if train_cfg.get("clip_grad"):
            clip_per_seed(stack.params, float(train_cfg["clip_grad"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
    for g, lr in zip(opt.param_groups, lrs):
        g["lr"] = lr
    if not all(torch.equal(before[k_], v) for k_, v in stack.params.items()):
        raise RuntimeError("lr = 0 moment pass changed the parameters")
    log(f"[{name}] warm start from {src} step {steps}: Adam moments re-estimated over data steps "
        f"{steps - k + 1}..{steps} in {time.time() - t0:.0f}s")
    return history, man["checkpoints"]


def train_cell(group: str, name: str, process_name: str, model_cfg: dict, train_cfg: dict, seeds: list[int],
               device: str = "cuda", lr_override: float | None = None, register_run: bool = True,
               log=print) -> dict:
    """Train ``len(seeds)`` seeds of one config as a single stacked module. Returns the manifest."""
    process = load_process(process_name)
    mcfg = ModelConfig(**model_cfg)
    lr = lr_override or train_cfg["lr"]
    steps = int(train_cfg["steps"])
    max_steps = int(train_cfg.get("max_steps") or steps)
    full_cfg = {"process": process.to_dict(), "process_hash": process.hash, "model": mcfg.to_dict(),
                "train": {**train_cfg, "lr": lr}, "seeds": list(seeds),
                "data_seeds": [data_seed_for(s) for s in seeds]}
    rdir = run_dir(group, name)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "config.json").write_text(json.dumps(full_cfg, indent=1))
    rid = run_id_for(full_cfg)

    models = init_models(mcfg, seeds, device)
    stack = SeedStack(models)
    del models
    opt = torch.optim.AdamW(list(stack.params.values()), lr=lr, betas=tuple(train_cfg["betas"]),
                            weight_decay=train_cfg.get("weight_decay", 0.0), eps=1e-8)
    n = len(seeds)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    fail_reason: dict[int, str] = {}
    ckpts = set(checkpoint_steps(steps, train_cfg.get("checkpoints", 40)))
    ck_hashes: dict = {}
    start = 1
    warm_info = None
    extended = False
    plateau_status: dict = {}
    evaluator = Evaluator(process, train_cfg["eval_sequences"], train_cfg["probe_sequences"], device)
    unigram = evaluator.unigram
    history: list[dict] = []

    rp = _resume_path(rdir)
    if rp.exists():
        st = torch.load(rp, map_location=device, weights_only=False)
        with torch.no_grad():
            for k, v in st["params"].items():
                stack.params[k].copy_(v)
        opt.load_state_dict(st["opt"])
        alive = st["alive"].to(device)
        fail_reason, ck_hashes, history = st["fail_reason"], st["ck_hashes"], st["history"]
        start, extended, max_steps = st["step"] + 1, st["extended"], st["max_steps"]
        if not extended:  # a re-planned (smaller) max_steps in the config applies to resumed runs
            max_steps = min(max_steps, int(train_cfg.get("max_steps") or steps))
        plateau_status = st.get("plateau_status", {})
        warm_info = st.get("warm_start")
        if extended:
            ckpts |= set(extension_steps(steps, max_steps))
        log(f"[{name}] resumed at step {start}")
    elif train_cfg.get("warm_start_group"):
        src = run_dir(train_cfg["warm_start_group"], name)
        k = int(train_cfg.get("warm_start_moment_steps", 1000))
        history, ck_hashes = _warm_start(src, rdir, stack, opt, process, seeds, train_cfg, steps, k, device, log, name)
        warm_info = {"source": str(src), "source_step": steps, "moment_steps": k}
        plateaued = _plateau_decision(history, seeds, steps, train_cfg)
        plateau_status = {str(s): bool(v) for s, v in plateaued.items()}
        if max_steps > steps and not all(plateaued.values()):
            extended = True
            ckpts |= set(extension_steps(steps, max_steps))
            ckpts.discard(steps)
            log(f"[{name}] not plateaued at {steps} ({plateaued}); extending to {max_steps}")
        else:
            max_steps = steps
        start = steps + 1
    elif 0 in ckpts:
        for i, s in enumerate(seeds):
            ck_hashes.setdefault(str(s), {})["0"] = save_state(stack.state_dict(i), ckpt_path(rdir, s, 0))

    tb = SummaryWriter(str(rdir / "tb"))
    metrics_f = open(rdir / "metrics.jsonl", "a")

    def seed_model_fns(i):
        def logits_fn(tk):
            return stack.logits(tk)[i]

        def resid_fn(tk):
            p = {k: v[i] for k, v in stack.params.items()}
            b = {k: v[i] for k, v in stack.buffers.items()}
            return torch.func.functional_call(stack.base, (p, b), (tk,), {"return_resid": True})

        return logits_fn, resid_fn

    def evaluate(step):
        stack.train(False)
        rows = []
        for i, s in enumerate(seeds):
            lf, rf = seed_model_fns(i)
            m = evaluator.run(lf, rf)
            m.update(step=step, seed=s, alive=bool(alive[i]))
            rows.append(m)
            for k, v in m.items():
                if isinstance(v, float) and math.isfinite(v):
                    tb.add_scalar(f"seed{s}/{k}", v, step)
            metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        stack.train(True)
        history.extend(rows)
        return rows

    stack.train(True)
    eval_every = int(train_cfg["eval_every"])
    t0 = time.time()
    step = start - 1
    tokens_seen = 0
    while step < max_steps:
        loader = make_loader(process, [data_seed_for(s) for s in seeds], train_cfg["batch_size"], step + 1, max_steps,
                             train_cfg.get("workers", 6))
        for batch in loader:
            step += 1
            tokens = batch.to(device, non_blocking=True)
            losses = stack.losses(tokens)
            total = torch.where(alive, losses, torch.zeros_like(losses)).sum()
            total.backward()
            if train_cfg.get("clip_grad"):
                clip_per_seed(stack.params, float(train_cfg["clip_grad"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
            tokens_seen += tokens.numel()
            if step % 50 == 0 or step in ckpts:
                lv = losses.detach()
                bad = ~torch.isfinite(lv) | ((lv > unigram) & (step > 1000))
                newly = bad & alive
                if bool(newly.any()):
                    for i in torch.nonzero(newly).flatten().tolist():
                        fail_reason[i] = f"step {step}: loss {float(lv[i]):.4f} (unigram {unigram:.4f})"
                        log(f"[{name}] seed {seeds[i]} diverged: {fail_reason[i]}")
                    alive &= ~newly
            if step in ckpts:
                for i, s in enumerate(seeds):
                    ck_hashes.setdefault(str(s), {})[str(step)] = save_state(stack.state_dict(i), ckpt_path(rdir, s, step))
            if step % eval_every == 0 or step == max_steps:
                rows = evaluate(step)
                el = time.time() - t0
                log(f"[{name}] step {step}/{max_steps} " + " ".join(
                    f"s{r['seed']}:ex={r['excess']:.2e},r2={r['belief_r2']:.3f}" for r in rows)
                    + f" | {tokens_seen / max(el, 1e-9):.3g} tok/s")
                # Plateau rule (Q1): decide extension at the planned end of training.
                if step == steps and "plateau_window" in train_cfg and not extended:
                    plateaued = _plateau_decision(history, seeds, step, train_cfg)
                    plateau_status.update({str(s): bool(v) for s, v in plateaued.items()})
                    if max_steps > steps and not all(plateaued[s] for i, s in enumerate(seeds) if alive[i]):
                        extended = True
                        ckpts |= set(extension_steps(steps, max_steps))
                        ckpts.discard(steps)  # the planned end is no longer final; keep its file anyway
                        log(f"[{name}] not plateaued at {steps} ({plateaued}); extending to {max_steps}")
                    else:
                        max_steps = steps
            if step % 2500 == 0 and step < max_steps:
                torch.save({"params": {k: v.detach() for k, v in stack.params.items()}, "opt": opt.state_dict(),
                            "alive": alive, "fail_reason": fail_reason, "ck_hashes": ck_hashes, "history": history,
                            "step": step, "extended": extended, "max_steps": max_steps, "plateau_status": plateau_status,
                            "warm_start": warm_info}, rp)
            if step >= max_steps:
                break
    final_step = step
    if final_step not in ckpts:
        for i, s in enumerate(seeds):
            ck_hashes.setdefault(str(s), {})[str(final_step)] = save_state(stack.state_dict(i), ckpt_path(rdir, s, final_step))
    elapsed = time.time() - t0
    tb.close()
    metrics_f.close()
    final_rows = {r["seed"]: r for r in history if r["step"] == final_step}
    seed_status = {}
    for i, s in enumerate(seeds):
        seed_status[str(s)] = "completed" if bool(alive[i]) else "diverged"
    man = {"run_id": rid, "group": group, "name": name, "process": process.name, "process_hash": process.hash,
           "model": mcfg.to_dict(), "n_params": mcfg.n_params(), "train": {**train_cfg, "lr": lr},
           "seeds": list(seeds), "data_seeds": [data_seed_for(s) for s in seeds], "final_step": final_step,
           "extended": extended, "plateau_status_at_planned_end": plateau_status, "warm_start": warm_info,
           "checkpoints": ck_hashes, "seed_status": seed_status,
           "fail_reason": {str(seeds[i]): r for i, r in fail_reason.items()},
           "final": {str(s): final_rows.get(s) for s in seeds}, "elapsed_s": elapsed,
           "tokens_per_s": tokens_seen / max(elapsed, 1e-9), "commit": git_commit(), "unigram_loss": unigram}
    write_manifest(rdir, man)
    if rp.exists():
        rp.unlink()
    if register_run:
        register("train", f"{group}/{name}", full_cfg, process=f"{process.name}:{process.hash}",
                 model_cfg=mcfg.to_dict(), seeds={"init": list(seeds), "data": man["data_seeds"]},
                 checkpoint_paths={s: {k: str(ckpt_path(rdir, int(s), int(k))) + "#" + h[:16] for k, h in v.items()}
                                   for s, v in ck_hashes.items()},
                 bayes_gap={str(s): (final_rows[s]["excess"] if s in final_rows else None) for s in seeds},
                 status="completed" if all(seed_status[str(s)] == "completed" for s in seeds) else "partial",
                 extra={"extended": extended, "elapsed_s": elapsed, "tokens_per_s": man["tokens_per_s"],
                        "fail_reason": man["fail_reason"]}, run_id=rid)
    return man


def train_with_restarts(group: str, name: str, process_name: str, model_cfg: dict, train_cfg: dict,
                        seeds: list[int], device="cuda", log=print) -> dict:
    """Divergence rule: a diverged seed restarts once alone at the retry LR; a second failure is recorded."""
    man = train_cell(group, name, process_name, model_cfg, train_cfg, seeds, device, log=log)
    failed = [int(s) for s, st in man["seed_status"].items() if st != "completed"]
    for s in failed:
        retry = train_cell(group, f"{name}__retry_seed{s}", process_name, model_cfg, train_cfg, [s], device,
                           lr_override=train_cfg.get("retry_lr", 3e-4), log=log)
        ok = retry["seed_status"][str(s)] == "completed"
        man["seed_status"][str(s)] = "restarted_ok" if ok else "failed"
        man.setdefault("retries", {})[str(s)] = f"{group}/{name}__retry_seed{s}"
    if failed:
        write_manifest(run_dir(group, name), man)
    return man


# --------------------------------------------------------------------------------------------- unbatched
def train_unbatched_reference(group: str, name: str, process_name: str, model_cfg: dict, train_cfg: dict,
                              seed: int, steps: int, device="cuda") -> dict[str, torch.Tensor]:
    """Train one seed without stacking for ``steps`` steps (stacked-vs-unstacked equivalence check)."""
    from phase0.determinism import seed_all
    from phase0.model.transformer import Transformer

    process = load_process(process_name)
    seed_all(seed)
    model = Transformer(ModelConfig(**model_cfg)).to(device).train().set_fast(True)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], betas=tuple(train_cfg["betas"]),
                            weight_decay=train_cfg.get("weight_decay", 0.0), eps=1e-8)
    for step in range(1, steps + 1):
        tk = torch.from_numpy(sample_batch(process, train_cfg["batch_size"], data_seed_for(seed), step)).to(device)
        loss = next_token_loss(model(tk), tk)
        loss.backward()
        if train_cfg.get("clip_grad"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["clip_grad"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}
