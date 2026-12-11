#!/usr/bin/env python
"""Step 5 — language bridge and activation oracle (Qwen3-8B).

Phases (each resumable; outputs under results/step5/, or results/step5/tiny/ with --tiny):
  corpus      build/verify the bridge corpus; corpus_stats.json
  capability  Qwen3-8B Yes/No answer vs the Bayes answer on held-out-template episodes. Below the registered
              threshold the script walks the registered simplification ladder (conf/process/bridge.yaml:
              simplification): new corpus, deviation logged, registry row, re-check. Exhausting the ladder stops
              the run (never continues silently).
  readouts    ridge readouts at every residual site, at sentence boundaries + the question token: regime log-odds,
              within-regime state (joint (R, s) posterior), marginal state, per-sentence LLR (sentence rows)
  relp        per-neuron RelP attribution (frozen RMS denominators, frozen attention pattern, frozen SiLU gate,
              half rule on the gated product) of the decoded regime log-odds at the question token; AUROC vs regime
  mattr       semantic MAttr over band MLP neurons on evidence contrast pairs (the regime-update transition);
              the loss preserves the decoded regime log-odds at the question token
  accounting  top MAttr neurons: write vector through the regime readout (sign/size of log-odds contribution),
              single-unit interchange effect, mediation by every registered readout
  oracle      oracle at layer 18 / question token: regime, confidence and situation questions on the whole
              residual + three controls (no activation, shuffled activation, norm-matched random direction);
              contrastive pairs (h, h - a_n d_n) for the top MAttr neurons
  nomination  unmediated top neurons: oracle description -> candidate variable -> factory contrast -> registered
              prediction (written before running) -> single-neuron interchange on the model -> pass/fail
  report      acceptance table (Parquet + markdown) and report.md

Usage:
  uv run python scripts/step5_bridge.py --phase all            # real run (Qwen3-8B, needs the whole GPU)
  uv run python scripts/step5_bridge.py --tiny --phase all     # smoke test: tiny random Qwen3 + tiny random LoRA
  uv run python scripts/step5_bridge.py --phase oracle,report  # resume selected phases
"""
from __future__ import annotations

import phase0  # noqa: F401  (determinism flags before any torch work)

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from phase0 import DATA, PREREG, RESULTS, ROOT, SCRATCH
from phase0.analysis import oracle as O
from phase0.analysis.mattr import sigmoid_topk
from phase0.analysis.readouts import ALPHAS, SuffStats, r2
from phase0.processes import bridge_text as BT
from phase0.registry import prereg_hash, register

PHASES = ("corpus", "capability", "readouts", "relp", "mattr", "accounting", "oracle", "nomination", "report")
CODE_FILES = ("src/phase0/analysis/oracle.py", "src/phase0/processes/bridge_text.py", "scripts/step5_bridge.py")
YES, NO = ("Yes", "yes"), ("No", "no")
N_BOOT = 10_000


def log(msg: str):
    print(f"[step5 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def seed_of(*parts) -> list[int]:
    return [zlib.crc32(str(p).encode()) for p in parts]


def boot_mean(x, seed: int = 0, n: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for c0 in range(0, n, 1000):
        idx = rng.integers(0, len(x), (min(1000, n - c0), len(x)))
        means[c0:c0 + len(idx)] = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def jdump(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ================================================================================================= context
class Ctx:
    def __init__(self, args):
        self.args = args
        self.tiny = bool(args.tiny)
        self.base_cfg = BT.load_config()
        t = self.base_cfg["tiny"]
        self.cfg = (BT.deep_update(self.base_cfg, {k: t[k] for k in ("analysis", "oracle", "model")})
                    if self.tiny else self.base_cfg)
        self.out = RESULTS / "step5" / ("tiny" if self.tiny else "")
        self.out.mkdir(parents=True, exist_ok=True)
        self.scratch = SCRATCH / ("step5_tiny" if self.tiny else "step5")
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.device = args.device
        self._model = None
        self._corpora: dict = {}
        self.code_sha = code_hash()
        self.prereg = None if self.tiny else prereg_hash(5)
        if not self.tiny:
            self._check_prereg()

    # ----------------------------------------------------------------- bookkeeping
    def _check_prereg(self):
        p = PREREG / "step5.yaml"
        if not p.exists():
            raise SystemExit("prereg/step5.yaml missing: commit the preregistration before analysing Step 5")
        reg = yaml.safe_load(p.read_text())
        if reg.get("analysis_code_sha256") != self.code_sha and self.state.get("code_deviation_logged") != self.code_sha:
            msg = (f"analysis code hash {self.code_sha[:16]} != preregistered "
                   f"{str(reg.get('analysis_code_sha256'))[:16]}: logging a deviation")
            log("WARNING " + msg)
            self.deviation({"what": "analysis code changed after preregistration", "why": msg,
                            "preregistered_sha256": reg.get("analysis_code_sha256"), "current_sha256": self.code_sha})
            self.state["code_deviation_logged"] = self.code_sha
            self.save_state()

    def save_state(self):
        jdump(self.state, self.state_path)

    def mark(self, phase: str, **kv):
        self.state.setdefault("done", {})[phase] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.state.update(kv)
        self.save_state()

    @property
    def deviations_path(self) -> Path:
        return self.out / "step5_deviations.yaml" if self.tiny else PREREG / "step5_deviations.yaml"

    @property
    def nominations_path(self) -> Path:
        return self.out / "step5_nominations.yaml" if self.tiny else PREREG / "step5_nominations.yaml"

    def deviation(self, entry: dict):
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
        with open(self.deviations_path, "a") as f:
            f.write(yaml.safe_dump([entry], sort_keys=False))

    def reg(self, kind: str, name: str, config: dict, extra: dict | None = None) -> str:
        extra = {**(extra or {}), "code_sha256": self.code_sha, "simplification_level": self.level}
        process = f"bridge:{BT.dataset_hash(self.task_cfg())}"
        if self.tiny:
            with open(self.out / "registry_rows.jsonl", "a") as f:
                f.write(json.dumps({"kind": kind, "name": name, "config": config, "process": process,
                                    "extra": extra}, default=str) + "\n")
            return "tiny"
        return register(kind, name, config, parent_run=self.state.get("corpus_run"), process=process,
                        model_cfg={k: self.cfg["model"][k] for k in ("id", "revision", "dtype")},
                        extra=extra, prereg=self.prereg)

    # ----------------------------------------------------------------- task / corpus
    @property
    def level(self) -> int:
        return int(self.state.get("simplification_level", 0))

    def task_cfg(self, level: int | None = None) -> dict:
        level = self.level if level is None else level
        c = BT.with_simplification(self.base_cfg, level)
        if self.tiny and level > 0:
            c = BT.deep_update(c, {"corpus": self.base_cfg["tiny"]["corpus"]})
        return c

    def data_root(self, level: int | None = None) -> Path:
        level = self.level if level is None else level
        return DATA / "tiny" if (self.tiny and level > 0) else DATA

    def corpus(self, split: str, level: int | None = None) -> dict:
        level = self.level if level is None else level
        key = (split, level)
        if key not in self._corpora:
            cfg, root = self.task_cfg(level), self.data_root(level)
            BT.build_corpus(cfg, root)
            self._corpora[key] = BT.load_corpus(split, cfg, root)
        return self._corpora[key]

    def pick(self, split: str, n: int, tag: str, max_tokens: int | None = None) -> np.ndarray:
        c = self.corpus(split)
        ok = np.arange(len(c["tokens"]))
        if max_tokens:
            ok = ok[c["episodes"]["n_tokens"].to_numpy() <= max_tokens]
        rng = np.random.default_rng(seed_of(self.cfg["seed"], tag, split))
        return np.sort(rng.choice(ok, size=min(int(n), len(ok)), replace=False))

    # ----------------------------------------------------------------- model
    @property
    def tok(self):
        return BT.tokenizer(self.cfg)

    @property
    def model(self):
        if self._model is None:
            if self.tiny:
                m = self.cfg["model"]
                self._model = O.tiny_base_with_oracle(m.get("vocab_size", 151936), m["n_layers"], m["d_model"],
                                                      m["d_mlp"], m["n_heads"], m["n_kv_heads"], m["head_dim"],
                                                      m["lora_r"], m["seed"], self.device)
            else:
                log("loading Qwen3-8B (bf16) + oracle LoRA")
                self._model = O.load_base_with_oracle(self.cfg, self.device)
            log(f"model loaded; GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
        return self._model

    @property
    def L(self) -> int:
        return int(self.cfg["model"]["n_layers"])

    @property
    def d_mlp(self) -> int:
        return int(self.cfg["model"]["d_mlp"])

    @property
    def band(self) -> list[int]:
        b = self.state.get("band_override") or self.cfg["analysis"]["band"]
        return list(range(int(b[0]), int(b[1]) + 1))

    @property
    def m_site(self) -> int:
        """Decoder site for RelP / MAttr: output of the last band layer."""
        return self.band[-1] + 1

    @property
    def U(self) -> int:
        return len(self.band) * self.d_mlp

    def unit(self, u: int) -> tuple[int, int]:
        return self.band[0] + int(u) // self.d_mlp, int(u) % self.d_mlp

    @property
    def pad_id(self) -> int:
        return int(self.tok.pad_token_id)

    def readout(self, target: str, site: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_ro"):
            self._ro = dict(np.load(self.out / "readout_weights.npz"))
        z = self._ro
        return (torch.as_tensor(z[f"{target}_W"][site], device=self.device),
                torch.as_tensor(z[f"{target}_b"][site], device=self.device))


def need(ctx: Ctx, *phases: str):
    miss = [p for p in phases if p not in ctx.state.get("done", {})]
    if miss:
        raise SystemExit(f"run phase(s) {miss} first")


# ================================================================================================= helpers
def yes_no_ids(tok) -> tuple[list[int], list[int]]:
    return ([tok.encode(w, add_special_tokens=False)[0] for w in YES],
            [tok.encode(w, add_special_tokens=False)[0] for w in NO])


@torch.no_grad()
def answer_scores(ctx: Ctx, seqs: list[np.ndarray], ans_idx: np.ndarray, batch: int,
                  hooks: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """log P(Yes) - log P(No) (first-token variants) at the answer position, and the Yes+No probability mass."""
    yes, no = yes_no_ids(ctx.tok)
    model = ctx.model
    lo, mass = [], []
    with O.adapter_off(model), O.neuron_hooks(model, hooks or {}):
        for b0 in range(0, len(seqs), batch):
            ids = O.pad_batch(seqs[b0:b0 + batch], ctx.pad_id, ctx.device)
            hs = O.run_sites(model, ids)
            a = torch.as_tensor(np.asarray(ans_idx[b0:b0 + batch]), device=ctx.device)
            lp = O.final_logits(model, hs[-1][torch.arange(len(a), device=ctx.device), a]).float().log_softmax(-1)
            ly, ln = lp[:, yes].logsumexp(-1), lp[:, no].logsumexp(-1)
            lo.append((ly - ln).cpu())
            mass.append((ly.exp() + ln.exp()).cpu())
    return torch.cat(lo).numpy(), torch.cat(mass).numpy()


def target_rows(corpus: dict, eps: np.ndarray, clip: float) -> dict:
    """Per (episode, boundary) rows for ``eps``: positions, targets, kind, group."""
    tg = corpus["targets"]
    ep_col = tg["episode"].to_numpy()
    ids = corpus["episodes"]["episode"].to_numpy()[eps]
    st, en = np.searchsorted(ep_col, ids, "left"), np.searchsorted(ep_col, ids, "right")
    sl = np.concatenate([np.arange(a, b) for a, b in zip(st, en)])
    S = len(corpus["cfg"]["task"]["states"])
    t = tg.iloc[sl]
    Y = {"log_odds": np.clip(t["log_odds"].to_numpy(), -clip, clip)[:, None],
         "llr": t["llr"].to_numpy()[:, None],
         "state": t[[f"state_post_{s}" for s in range(S)]].to_numpy(),
         "joint": t[[f"joint_{r}_{s}" for r in BT.REGIMES for s in range(S)]].to_numpy()}
    return {"positions": [tg["token_idx"].to_numpy()[a:b] for a, b in zip(st, en)], "Y": Y,
            "is_q": (t["kind"] == "question").to_numpy(), "group": t["episode"].to_numpy(), "n_rows": len(sl)}


def capture_band(ctx: Ctx, ids: torch.Tensor, upto: int, layers: list[int] | None = None) -> tuple[dict, list]:
    """No-grad base forward up to ``upto``; returns ({layer: z [B, T, d_mlp]}, residual sites)."""
    store: dict = {}
    layers = ctx.band if layers is None else layers

    def mk(l):
        def fn(z):
            store[l] = z.detach().clone()
            return None
        return fn

    with torch.no_grad(), O.adapter_off(ctx.model), O.neuron_hooks(ctx.model, {l: mk(l) for l in layers}):
        hs = O.run_sites(ctx.model, ids, upto)
    return store, hs


def mask_hooks(ctx: Ctx, z_src: dict, alpha: torch.Tensor) -> dict:
    """Soft interchange per band unit: z <- alpha * z + (1 - alpha) * z_src (alpha = 1 keeps the base value).
    ``alpha`` [U] or [B, U]."""
    fns = {}
    for i, l in enumerate(ctx.band):
        a = alpha[..., i * ctx.d_mlp:(i + 1) * ctx.d_mlp]
        a = a[None, None, :] if a.dim() == 1 else a[:, None, :]

        def fn(z, a=a, zs=z_src[l]):
            return (a * z.float() + (1 - a) * zs.float()).to(z.dtype)

        fns[l] = fn
    return fns


def single_unit_hooks(layer: int, j: int, z_src_col: torch.Tensor) -> dict:
    def fn(z):
        z2 = z.clone()
        z2[..., j] = z_src_col.to(z.dtype)
        return z2

    return {layer: fn}


@contextlib.contextmanager
def linearized(model):
    """RelP linearization (Transluce rules): frozen RMS denominators, frozen attention pattern (q, k detached),
    frozen SiLU gate factor, half rule on the gated product. Forward values are unchanged."""
    dec = O.decoder(model)
    patched = []

    def lin_norm(self, x):
        dt = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach()
        return self.weight * (xf * inv).to(dt)

    def frozen(self, x):
        return type(self).forward(self, x).detach()

    def lin_mlp(self, x):
        g, u = self.gate_proj(x), self.up_proj(x)
        sv = self.act_fn(g)
        ds = (g - g.detach()) * torch.sigmoid(g).detach()  # value 0, gradient sigmoid(g) dg
        du = u - u.detach()                                  # value 0, gradient du
        z = (sv * u).detach() + 0.5 * (ds * u.detach() + sv.detach() * du)
        return self.down_proj(z)

    try:
        for layer in dec.layers:
            for mod, fn in ((layer.input_layernorm, lin_norm), (layer.post_attention_layernorm, lin_norm),
                            (layer.self_attn.q_norm, frozen), (layer.self_attn.k_norm, frozen), (layer.mlp, lin_mlp)):
                mod.forward = types.MethodType(fn, mod)
                patched.append(mod)
        yield
    finally:
        for mod in patched:
            del mod.forward


def decode(h: torch.Tensor, Wb) -> torch.Tensor:
    W, b = Wb
    return h.float() @ W + b


# ================================================================================================= phases
def phase_corpus(ctx: Ctx):
    cfg, root = ctx.task_cfg(), ctx.data_root()
    paths = BT.build_corpus(cfg, root)
    stats = BT.corpus_stats(cfg, root)
    stats["dir"] = str(paths["dir"])
    # corpus_stats.json is the registered (level-0) task; simplified ladder corpora get their own file
    jdump(stats, ctx.out / ("corpus_stats.json" if ctx.level == 0 else f"corpus_stats_level{ctx.level}.json"))
    rid = ctx.reg("dataset", f"bridge_{stats['hash']}", {k: cfg[k] for k in ("task", "text", "corpus", "seed")},
                  extra={"dir": str(paths["dir"]), "train_tokens": stats["train"]["tokens"],
                         "heldout_tokens": stats["heldout"]["tokens"]})
    ctx.mark("corpus", corpus_hash=stats["hash"], corpus_run=rid)
    log(f"corpus {stats['hash']} at {paths['dir']}: heldout tokens {stats['heldout']['tokens']['min']}-"
        f"{stats['heldout']['tokens']['max']}, approve {stats['heldout']['bayes_answer_approve_fraction']:.3f}, "
        f"mean conf {stats['heldout']['mean_posterior_confidence_q']:.3f}")


def phase_capability(ctx: Ctx):
    a = ctx.cfg["analysis"]["capability"]
    thr, ladder = float(a["threshold"]), ctx.base_cfg["simplification"]
    attempts = []
    level = 0
    while True:
        ctx.state["simplification_level"] = level
        if level > 0:
            phase_corpus(ctx)
        held = ctx.corpus("heldout")
        idx = ctx.pick("heldout", a["n"], "capability")
        eps = held["episodes"].iloc[idx]
        lo, mass = answer_scores(ctx, [held["tokens"][i] for i in idx], eps["answer_idx"].to_numpy(), a["batch"])
        ans = (lo > 0).astype(int)
        bayes = eps["bayes_answer"].to_numpy()
        dep = (eps["answer_if_strict"] != eps["answer_if_lenient"]).to_numpy()
        agree = float((ans == bayes).mean())
        res = {"level": level, "name": ladder[level - 1]["name"] if level else "registered",
               "corpus_hash": BT.dataset_hash(ctx.task_cfg(level)), "n": int(len(idx)), "agreement": agree,
               "agreement_ci": boot_mean(ans == bayes, 1)[1:],
               # secondary (exploratory): agreement where knowing R would flip the answer, next to the gate
               "agreement_regime_dependent": float((ans == bayes)[dep].mean()) if dep.any() else None,
               "n_regime_dependent": int(dep.sum()),
               "cue_only_baseline": float((eps["cue_only_answer"].to_numpy() == bayes).mean()),
               "regime_only_baseline": float((eps["regime_only_answer"].to_numpy() == bayes).mean()),
               "cue_only_baseline_regime_dependent": float((eps["cue_only_answer"].to_numpy() == bayes)[dep].mean())
               if dep.any() else None,
               "always_yes_baseline": float(bayes.mean()),
               "corr_logodds_vs_bayes_p": float(np.corrcoef(lo, eps["p_approve"].to_numpy())[0, 1]),
               "yes_no_mass_mean": float(mass.mean()), "threshold": thr}
        attempts.append(res)
        pd.DataFrame({"episode": eps["episode"].to_numpy(), "model_logodds_yes": lo, "yes_no_mass": mass,
                      "model_answer": ans, "bayes_answer": bayes, "bayes_p_approve": eps["p_approve"].to_numpy(),
                      "regime_dependent": dep}).to_parquet(ctx.out / f"capability_level{level}.parquet", index=False)
        log(f"capability level {level} ({res['name']}): agreement {agree:.3f} (regime-dependent "
            f"{res['agreement_regime_dependent']}, description-only baseline {res['cue_only_baseline']:.3f}, "
            f"regime-only baseline {res['regime_only_baseline']:.3f})")
        ctx.reg("dataset", f"step5_capability_level{level}", {"level": level, "n": res["n"], "threshold": thr},
                extra=res)
        if agree >= thr:
            res["passed"] = True
            break
        if level >= len(ladder):
            res["passed"] = False
            jdump({"attempts": attempts, "passed": False}, ctx.out / "capability.json")
            if ctx.tiny:
                log("TINY MODE: capability gate failed at every simplification level (random model) — continuing "
                    "only because --tiny exercises plumbing; a real run stops here")
                ctx.mark("capability", capability_passed=False, capability_bypassed_tiny=True)
                return
            ctx.mark("capability", capability_passed=False)
            raise SystemExit("capability check failed at every registered simplification level; Step 5 stops "
                             "(spec: a model that cannot do the task has no belief to read)")
        nxt = ladder[level]
        ctx.deviation({"what": f"bridge task simplified: level {level} -> {level + 1} ({nxt['name']})",
                       "why": f"capability agreement {agree:.4f} < {thr} (spec Step 5.1)",
                       "original_result": res, "config_change": nxt["overrides"]})
        level += 1
    jdump({"attempts": attempts, "passed": True}, ctx.out / "capability.json")
    ctx.mark("capability", capability_passed=True, simplification_level=level,
             corpus_hash=BT.dataset_hash(ctx.task_cfg(level)))


def _merge_stats(a: SuffStats, b: SuffStats) -> SuffStats:
    for k in ("XX", "XY", "YY", "sx", "sy", "n"):
        getattr(a, k).add_(getattr(b, k))
    return a


def _sub_stats(st: SuffStats, cols) -> SuffStats:
    s = SuffStats.__new__(SuffStats)
    s.k, s.XX, s.sx, s.n = st.k, st.XX, st.sx, st.n
    s.XY, s.YY, s.sy = st.XY[:, :, cols], st.YY[:, cols], st.sy[:, cols]
    return s


def phase_readouts(ctx: Ctx):
    need(ctx, "capability")
    a = ctx.cfg["analysis"]["readouts"]
    sites = list(range(ctx.L + 1))
    d = int(ctx.cfg["model"]["d_model"])
    sets = {"train": ("train", ctx.pick("train", a["n_train"], "readouts")),
            "eval": ("heldout", ctx.pick("heldout", a["n_eval"], "readouts"))}
    rows = {k: target_rows(ctx.corpus(sp), idx, a["clip_log_odds"]) for k, (sp, idx) in sets.items()}
    sdir = ctx.scratch / "readouts"
    shutil.rmtree(sdir, ignore_errors=True)
    sdir.mkdir(parents=True)
    t0 = time.time()
    for k, (sp, idx) in sets.items():
        c = ctx.corpus(sp)
        mm = {s: np.lib.format.open_memmap(sdir / f"{k}_site{s}.npy", "w+", np.float16, (rows[k]["n_rows"], d))
              for s in sites}
        off = 0
        with torch.no_grad(), O.adapter_off(ctx.model):
            for b0 in range(0, len(idx), a["batch"]):
                bi = idx[b0:b0 + a["batch"]]
                ids = O.pad_batch([c["tokens"][i] for i in bi], ctx.pad_id, ctx.device)
                hs = O.run_sites(ctx.model, ids)
                pos = rows[k]["positions"][b0:b0 + len(bi)]
                bj = torch.as_tensor(np.concatenate([np.full(len(p), j) for j, p in enumerate(pos)]), device=ctx.device)
                pj = torch.as_tensor(np.concatenate(pos).astype(np.int64), device=ctx.device)
                n = len(pj)
                for s in sites:
                    mm[s][off:off + n] = hs[s][bj, pj].float().cpu().numpy().astype(np.float16)
                off += n
        for v in mm.values():
            v.flush()
        log(f"readouts: captured {k} ({rows[k]['n_rows']} rows) in {time.time() - t0:.0f}s")
    S = len(ctx.task_cfg()["task"]["states"])
    Ytr = np.concatenate([rows["train"]["Y"][t] for t in ("log_odds", "llr", "state", "joint")], 1)
    cols = {"log_odds": [0], "llr": [1], "state": list(range(2, 2 + S)), "joint": list(range(2 + S, 2 + 3 * S))}
    fold = torch.as_tensor((rows["train"]["group"].astype(np.int64) * 2654435761) % 5)
    isq_tr = torch.as_tensor(rows["train"]["is_q"])
    isq_ev = rows["eval"]["is_q"]
    dev = ctx.device if torch.cuda.is_available() else "cpu"
    W = {t: np.zeros((len(sites), d, len(c)), np.float32) for t, c in cols.items()}
    B = {t: np.zeros((len(sites), len(c)), np.float32) for t, c in cols.items()}
    out = []
    for s in sites:
        Xtr = np.load(sdir / f"train_site{s}.npy", mmap_mode="r")
        st_s, st_q = SuffStats(d, Ytr.shape[1], 5, dev), SuffStats(d, Ytr.shape[1], 5, dev)
        for c0 in range(0, len(Xtr), 8192):
            X = torch.from_numpy(np.asarray(Xtr[c0:c0 + 8192], dtype=np.float32))
            Y = torch.from_numpy(Ytr[c0:c0 + 8192])
            q = isq_tr[c0:c0 + 8192]
            st_s.add(X[~q], Y[~q], fold[c0:c0 + 8192][~q])
            st_q.add(X[q], Y[q], fold[c0:c0 + 8192][q])
        fits = {"llr": _sub_stats(st_s, cols["llr"]).fit(ALPHAS)}
        st_all = _merge_stats(st_q, st_s)
        del st_s
        for t in ("log_odds", "state", "joint"):
            fits[t] = _sub_stats(st_all, cols[t]).fit(ALPHAS)
        del st_all
        Xev = torch.from_numpy(np.load(sdir / f"eval_site{s}.npy").astype(np.float32)).to(dev)
        for t, f in fits.items():
            W[t][s], B[t][s] = f.W.cpu().numpy(), f.b.cpu().numpy()
            pred = f(Xev).double()
            Yev = torch.as_tensor(rows["eval"]["Y"][t], device=dev)
            subsets = {"sentence": ~isq_ev} if t == "llr" else {"pooled": np.ones_like(isq_ev), "sentence": ~isq_ev,
                                                                  "question": isq_ev}
            for name, msk in subsets.items():
                mk = torch.as_tensor(msk, device=dev)
                out.append({"site": s, "layer": s - 1, "target": t, "subset": name, "n": int(mk.sum()),
                            "r2": r2(pred[mk], Yev[mk]), "alpha": f.alpha})
        del Xev
        if s % 6 == 0 or s == sites[-1]:
            log(f"readouts: fitted site {s}/{sites[-1]}")
    np.savez(ctx.out / "readout_weights.npz", **{f"{t}_W": W[t] for t in W}, **{f"{t}_b": B[t] for t in B})
    df = pd.DataFrame(out)
    df.to_parquet(ctx.out / "readouts.parquet", index=False)
    shutil.rmtree(sdir, ignore_errors=True)
    lo = df[(df.target == "log_odds") & (df.subset == "pooled")].set_index("site")["r2"]
    best = int(lo.idxmax())
    profile = {t: {sub: float(g["r2"].max()) for sub, g in df[df.target == t].groupby("subset")} for t in cols}
    _plot_readouts(df, ctx.out / "readout_profile.png")
    ctx.reg("readout", "step5_readouts", {"n_train": int(len(sets["train"][1])), "n_eval": int(len(sets["eval"][1])),
                                          "sites": len(sites)},
            extra={"best_site_log_odds": best, "best_r2_log_odds": float(lo.max()), "profile_max": profile})
    ctx.mark("readouts", readout_best_site=best, readout_best_r2=float(lo.max()))
    log(f"readouts: regime log-odds best site {best} (layer {best - 1}) R2 {lo.max():.3f}")


def _plot_readouts(df: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (t, sub), g in df.groupby(["target", "subset"]):
        if sub == "question" and t != "log_odds":
            continue
        ax.plot(g["site"] - 1, g["r2"].clip(lower=-0.2), label=f"{t} ({sub})", marker=".")
    ax.axhline(0.8, color="k", ls=":", lw=0.8)
    ax.set_xlabel("layer (residual after layer; -1 = embeddings)")
    ax.set_ylabel("held-out-template R²")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def phase_relp(ctx: Ctx):
    need(ctx, "readouts")
    a = ctx.cfg["analysis"]["relp"]
    c = ctx.corpus("train")
    idx = ctx.pick("train", a["n"], "relp", a.get("max_tokens"))
    Wb = ctx.readout("log_odds", ctx.m_site)
    model = ctx.model
    scores = np.zeros((len(idx), ctx.U), np.float32)
    t0 = time.time()
    for n, i in enumerate(idx):
        q = int(c["question_idx"][i])
        ids = torch.as_tensor(c["tokens"][i][:q + 1].astype(np.int64), device=ctx.device)[None]
        eps = {l: torch.zeros(1, q + 1, ctx.d_mlp, dtype=torch.bfloat16, device=ctx.device, requires_grad=True)
               for l in ctx.band}
        zs: dict = {}

        def mk(l):
            def fn(z):
                if l not in zs:
                    zs[l] = z.detach()[0].float()
                return z + eps[l]
            return fn

        with O.adapter_off(model), linearized(model), O.neuron_hooks(model, {l: mk(l) for l in ctx.band}), \
                torch.enable_grad():
            hs = O.run_sites(model, ids, ctx.m_site, checkpoint=True)
            metric = decode(hs[ctx.m_site][0, q], Wb).sum()
            metric.backward()
        scores[n] = torch.cat([(zs[l] * eps[l].grad[0].float()).sum(0) for l in ctx.band]).cpu().numpy()
        if n % 100 == 0:
            log(f"relp {n}/{len(idx)} ({time.time() - t0:.0f}s)")
    from scipy.stats import rankdata

    eps_df = c["episodes"].iloc[idx]
    labels = {"true_regime": (eps_df["regime"].to_numpy() == 0), "bayes_map_regime": eps_df["p_strict_q"].to_numpy() > 0.5}
    out = {"layer": np.repeat(ctx.band, ctx.d_mlp), "neuron": np.tile(np.arange(ctx.d_mlp), len(ctx.band)),
           "mean_score": scores.mean(0)}
    for name, y in labels.items():
        n1, n0 = int(y.sum()), int((~y).sum())
        au = np.empty(ctx.U)
        for c0 in range(0, ctx.U, 8192):
            rk = rankdata(scores[:, c0:c0 + 8192], axis=0)
            au[c0:c0 + 8192] = (rk[y].sum(0) - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
        out[f"auroc_{name}"] = au
        out[f"mean_score_{name}_strict"] = scores[y].mean(0)
        out[f"mean_score_{name}_lenient"] = scores[~y].mean(0)
    df = pd.DataFrame(out)
    df["auroc_dev"] = (df["auroc_true_regime"] - 0.5).abs()
    df.to_parquet(ctx.out / "relp.parquet", index=False)
    np.save(ctx.out / "relp_mean_scores.npy", scores.mean(0))
    top = df.nlargest(20, "auroc_dev")
    ctx.reg("mattr", "step5_relp_auroc", {"n": int(len(idx)), "band": ctx.band, "metric_site": ctx.m_site},
            extra={"max_auroc_dev": float(df["auroc_dev"].max()),
                   "top": top[["layer", "neuron", "auroc_true_regime"]].to_dict("records")})
    ctx.mark("relp")
    log(f"relp: max |AUROC-0.5| {df['auroc_dev'].max():.3f}")


class MAttrBridge:
    """Evidence contrast pairs + the regime log-odds decoder at the question token."""

    def __init__(self, ctx: Ctx, pairs: list[dict]):
        self.ctx, self.pairs = ctx, pairs
        self.Wb = ctx.readout("log_odds", ctx.m_site)
        self.D_b = np.zeros(len(pairs))
        self.D_s = np.zeros(len(pairs))
        for i, p in enumerate(pairs):
            for side, arr in (("base", self.D_b), ("src", self.D_s)):
                _, hs = capture_band(ctx, self.ids(p, side), ctx.m_site, layers=[])
                arr[i] = float(decode(hs[ctx.m_site][0, p["question_idx"]], self.Wb))

    def ids(self, p: dict, side: str) -> torch.Tensor:
        t = p["base_tokens"] if side == "base" else p["src_tokens"]
        return torch.as_tensor(np.asarray(t[:p["question_idx"] + 1], dtype=np.int64), device=self.ctx.device)[None]

    def z_src(self, p: dict) -> dict:
        z, _ = capture_band(self.ctx, self.ids(p, "src"), self.ctx.m_site)
        return z

    @contextlib.contextmanager
    def masked(self, z_src: dict, alpha: torch.Tensor):
        with O.adapter_off(self.ctx.model), O.neuron_hooks(self.ctx.model, mask_hooks(self.ctx, z_src, alpha)):
            yield

    @torch.no_grad()
    def D_masked(self, p: dict, z_src: dict, alpha: torch.Tensor) -> torch.Tensor:
        ctx = self.ctx
        ids = self.ids(p, "base")
        if alpha.dim() == 2:
            ids = ids.repeat(alpha.shape[0], 1)
            z_src = {l: z.expand(alpha.shape[0], -1, -1) for l, z in z_src.items()}
        with self.masked(z_src, alpha):
            hs = O.run_sites(ctx.model, ids, ctx.m_site)
            return decode(hs[ctx.m_site][:, p["question_idx"]], self.Wb)[:, 0]

    @torch.no_grad()
    def r_masked(self, p: dict, z_src: dict, alpha: torch.Tensor) -> torch.Tensor:
        with self.masked(z_src, alpha):
            return O.run_sites(self.ctx.model, self.ids(p, "base"),
                               self.ctx.m_site)[self.ctx.m_site][0, p["question_idx"]].float()


def _mattr_pairs(ctx: Ctx, max_tokens: int) -> list[dict]:
    a = ctx.cfg["analysis"]["mattr"]
    pr = BT.contrast_pairs(int(a["n_pairs"]), "train", cfg=ctx.task_cfg(), root=ctx.data_root(),
                           corpus=ctx.corpus("train"), max_tokens=max_tokens, seed=0)
    return pr["pairs"]


def train_mattr_bridge(prob: MAttrBridge, fit_rows: np.ndarray, steps: int, lr: float, eps: float, k_dist: str,
                       seed: int, init: np.ndarray | None = None) -> np.ndarray:
    ctx = prob.ctx
    U = ctx.U
    S = (torch.zeros(U, device=ctx.device) if init is None
         else torch.as_tensor(init, dtype=torch.float32, device=ctx.device).clone())
    S.requires_grad_(True)
    opt = torch.optim.Adam([S], lr=lr, eps=eps)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for step in range(steps):
        k = int(rng.integers(1, U)) if k_dist == "uniform" else int(round(math.exp(rng.uniform(0, math.log(U - 1)))))
        p_i = int(fit_rows[rng.integers(len(fit_rows))])
        p = prob.pairs[p_i]
        zs = prob.z_src(p)
        alpha = sigmoid_topk(S, k)
        # hooks and adapter state must stay active through backward: checkpointed layers recompute under them
        with prob.masked(zs, alpha), torch.enable_grad():
            hs = O.run_sites(ctx.model, prob.ids(p, "base"), ctx.m_site, checkpoint=True)
            D = decode(hs[ctx.m_site][:, p["question_idx"]], prob.Wb)[:, 0]
            loss = ((D - float(prob.D_b[p_i])) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
        opt.step()
        if step % max(1, steps // 20) == 0:
            log(f"mattr[{k_dist}] step {step}/{steps} k={k} loss={loss.item():.4g} ({time.time() - t0:.0f}s)")
    return S.detach().cpu().numpy()


def eval_mattr_bridge(prob: MAttrBridge, rows: np.ndarray, scores: np.ndarray, n_k: int, target: float,
                      null_draws: int, seed: int) -> dict:
    ctx = prob.ctx
    U, dev = ctx.U, ctx.device
    order = torch.as_tensor(np.argsort(-scores, kind="stable").copy(), device=dev)
    ks = np.unique(np.concatenate([[0, U], np.round(np.geomspace(1, U, n_k)).astype(int)]))

    def mask(sel):
        m = torch.ones(U, device=dev)  # 1 = keep base
        m[sel] = 0.0
        return m

    # hard top-k: the top-k units keep their base value, every other band unit takes the source value
    masks = torch.stack([1 - mask(order[:k]) for k in ks])
    Dk = np.zeros((len(ks), len(rows)))
    unit_norm = torch.zeros(U, device=dev)
    R0, RB = [], []
    for j, r in enumerate(rows):
        p = prob.pairs[r]
        zs = prob.z_src(p)
        unit_norm += torch.cat([zs[l][0].float().abs().mean(0) for l in ctx.band])
        R0.append(prob.r_masked(p, zs, torch.zeros(U, device=dev)))  # all band units at source
        RB.append(prob.r_masked(p, zs, torch.ones(U, device=dev)))   # all band units at base
        for m0 in range(0, len(ks), 2):
            Dk[m0:m0 + 2, j] = prob.D_masked(p, zs, masks[m0:m0 + 2]).cpu().numpy()
    Db, Ds = prob.D_b[rows], prob.D_s[rows]
    dist_b = np.abs(Dk - Db[None])
    dist_s = np.abs(Dk - Ds[None])
    d0 = dist_b[0].mean()
    faith = 1 - dist_b.mean(1) / max(d0, 1e-12)
    iia = (dist_b < dist_s).mean(1)
    hit = [int(k) for k, f in zip(ks, faith) if f >= target]
    k_star = hit[0] if hit else int(U)
    # nulls at k*: random units, activation-norm-matched units, random residual directions at the decoder site
    rng = np.random.default_rng(seed)
    un = unit_norm.cpu().numpy()
    ranks = np.empty(U, int)
    ranks[np.argsort(un)] = np.arange(U)
    bins = np.minimum(ranks * 10 // U, 9)
    top_bins = bins[np.argsort(-scores, kind="stable")[:k_star]]
    null = {"random_units": [], "norm_matched_units": [], "random_directions": []}
    kd = max(1, int(round(k_star / U * int(ctx.cfg["model"]["d_model"]))))
    for draw in range(null_draws):
        rnd = rng.choice(U, k_star, replace=False)
        nm = np.array([rng.choice(np.flatnonzero(bins == b)) for b in top_bins], dtype=np.int64)
        mk = torch.stack([1 - mask(torch.as_tensor(rnd, device=dev)), 1 - mask(torch.as_tensor(nm, device=dev))])
        g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 30)))
        Q, _ = torch.linalg.qr(torch.randn(int(ctx.cfg["model"]["d_model"]), kd, generator=g))
        Q = Q.to(dev)
        db = {"random_units": [], "norm_matched_units": [], "random_directions": []}
        for j, r in enumerate(rows):
            p = prob.pairs[r]
            zs = prob.z_src(p)
            Dn = prob.D_masked(p, zs, mk).cpu().numpy()
            db["random_units"].append(abs(Dn[0] - Db[j]))
            db["norm_matched_units"].append(abs(Dn[1] - Db[j]))
            rr = R0[j] + (RB[j] - R0[j]) @ Q @ Q.T
            db["random_directions"].append(abs(float(decode(rr, prob.Wb)) - Db[j]))
        for kk, v in db.items():
            null[kk].append(float(1 - np.mean(v) / max(d0, 1e-12)))
    return {"k_grid": ks.tolist(), "faith": faith.tolist(), "iia": iia.tolist(), "k_star": int(k_star),
            "faith_at_kstar": float(faith[list(ks).index(k_star)]) if k_star in ks else float("nan"),
            "band_total_effect_ratio": float(d0 / max(np.abs(Ds - Db).mean(), 1e-12)),
            "transition_mean_abs": float(np.abs(Ds - Db).mean()),
            "nulls_at_kstar": {k: {"mean": float(np.mean(v)) if v else None,
                                   "p95": float(np.percentile(v, 95)) if v else None} for k, v in null.items()},
            "k_dirs": kd}


def phase_mattr(ctx: Ctx):
    need(ctx, "readouts")
    a = ctx.cfg["analysis"]["mattr"]
    attempts = [(int(a["max_tokens"]), None), (int(a["fallback_max_tokens"]), None)]
    b0, b1 = ctx.band[0], ctx.band[-1]
    attempts.append((int(a["fallback_max_tokens"]), [b0 + (b1 - b0) // 2, b1]))
    results = {}
    for max_tok, band in attempts:
        if band is not None:
            ctx.state["band_override"] = band
            ctx.deviation({"what": f"MAttr band narrowed to {band}", "why": "CUDA OOM at fallback length"})
        try:
            pairs = _mattr_pairs(ctx, max_tok)
            prob = MAttrBridge(ctx, pairs)
            perm = np.random.default_rng(seed_of(ctx.cfg["seed"], "mattr_split")).permutation(len(pairs))
            fit_rows, eval_rows = np.sort(perm[: len(pairs) // 2]), np.sort(perm[len(pairs) // 2:])
            for run in a["runs"]:
                name = f"{run['init']}_{run['k_dist']}"
                init = None
                if run["init"] == "relp":
                    rs = np.load(ctx.out / "relp_mean_scores.npy")
                    init = (rs - rs.mean()) / (rs.std() + 1e-12)
                S = train_mattr_bridge(prob, fit_rows, int(a["steps"]), float(a["lr"]), float(a["eps"]),
                                       run["k_dist"], seed=0, init=init)
                np.save(ctx.out / f"mattr_scores_{name}.npy", S)
                ev = eval_mattr_bridge(prob, eval_rows, S, int(a["n_k_eval"]), float(a["faithfulness_target"]),
                                       int(a["null_draws"]), seed=1)
                results[name] = ev
                log(f"mattr {name}: k*={ev['k_star']} faith@k*={ev['faith_at_kstar']:.3f} band effect ratio "
                    f"{ev['band_total_effect_ratio']:.3f}")
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"mattr: CUDA OOM at max_tokens={max_tok} band={band or ctx.band}; trying the next fallback")
            if max_tok == int(a["max_tokens"]):
                ctx.deviation({"what": f"MAttr episodes shortened to {a['fallback_max_tokens']} tokens",
                               "why": f"CUDA OOM at {max_tok} tokens"})
            continue
    else:
        raise SystemExit("mattr: out of memory at every registered fallback")
    primary = f"{a['runs'][0]['init']}_{a['runs'][0]['k_dist']}"
    S = np.load(ctx.out / f"mattr_scores_{primary}.npy")
    order = np.argsort(-S, kind="stable")[:1000]
    pd.DataFrame({"rank": np.arange(len(order)), "unit": order, "layer": [ctx.unit(u)[0] for u in order],
                  "neuron": [ctx.unit(u)[1] for u in order], "score": S[order]}).to_parquet(
        ctx.out / "mattr_top.parquet", index=False)
    pair_meta = [{k: p[k] for k in ("episode", "sentence", "first_diff", "edit_idx", "question_idx",
                                    "base_llr_edit", "src_llr_edit", "base_log_odds_q", "src_log_odds_q")}
                 for p in pairs]
    jdump({"runs": results, "primary": primary, "max_tokens": max_tok, "band": ctx.band, "n_pairs": len(pairs),
           "fit_rows": fit_rows, "eval_rows": eval_rows, "pairs": pair_meta, "D_base": prob.D_b, "D_src": prob.D_s},
          ctx.out / "mattr.json")
    _plot_mattr(results, ctx.out / "mattr_faithfulness.png")
    ctx.reg("mattr", "step5_mattr_regime_update", {"band": ctx.band, "max_tokens": max_tok, "n_pairs": len(pairs),
                                                   "steps": int(a["steps"]), "lr": a["lr"], "eps": a["eps"]},
            extra={k: {kk: v[kk] for kk in ("k_star", "faith_at_kstar", "band_total_effect_ratio")}
                   for k, v in results.items()})
    ctx.mark("mattr", mattr_primary=primary, mattr_max_tokens=max_tok)


def _plot_mattr(results: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in results.items():
        k = np.maximum(np.array(r["k_grid"]), 0.5)
        ax.plot(k, r["faith"], marker=".", label=f"{name} (k*={r['k_star']})")
    ax.set_xscale("log")
    ax.axhline(0.9, color="k", ls=":", lw=0.8)
    ax.set_xlabel("k (top units kept at base)")
    ax.set_ylabel("faithfulness (decoded regime log-odds)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def phase_accounting(ctx: Ctx):
    need(ctx, "mattr")
    a = ctx.cfg["analysis"]["accounting"]
    mj = json.loads((ctx.out / "mattr.json").read_text())
    top = pd.read_parquet(ctx.out / "mattr_top.parquet").head(int(a["top"]))
    held = ctx.corpus("heldout")
    idx = ctx.pick("heldout", a["n_episodes"], "accounting")
    layers = sorted(set(top["layer"]))
    proj = {}  # (unit, readout, site_kind) -> w . d_n
    for t in ("log_odds", "llr", "state", "joint"):
        for r in top.itertuples():
            dn = O.down_proj_weight(ctx.model, r.layer)[:, r.neuron].float()
            W, _ = ctx.readout(t, r.layer + 1)
            proj[(r.unit, t, "local")] = (dn @ W).cpu().numpy()
            if t == "log_odds":
                Wm, _ = ctx.readout(t, ctx.m_site)
                proj[(r.unit, t, "decoder")] = (dn @ Wm).cpu().numpy()
    # activations at the question token on held-out episodes
    acts = np.zeros((len(idx), len(top)))
    for n, i in enumerate(idx):
        q = int(held["question_idx"][i])
        ids = torch.as_tensor(held["tokens"][i][:q + 1].astype(np.int64), device=ctx.device)[None]
        z, _ = capture_band(ctx, ids, max(layers) + 1, layers=layers)
        acts[n] = [float(z[r.layer][0, q, r.neuron]) for r in top.itertuples()]
    regime = held["episodes"]["regime"].to_numpy()[idx]
    # contrast pairs (MAttr evaluation half): activation change and mediation by registered readouts
    pairs = _mattr_pairs(ctx, int(mj["max_tokens"]))
    ev_rows = np.asarray(mj["eval_rows"], dtype=int)
    Wb_dec = ctx.readout("log_odds", ctx.m_site)
    med = {r.unit: {"lo_q": [], "lo_edit": [], "llr_edit": [], "state_q": [], "effect": [], "transition": []}
           for r in top.itertuples()}
    for pr in ev_rows:
        p = pairs[pr]
        ids_b = torch.as_tensor(p["base_tokens"][:p["question_idx"] + 1].astype(np.int64), device=ctx.device)[None]
        ids_s = torch.as_tensor(p["src_tokens"][:p["question_idx"] + 1].astype(np.int64), device=ctx.device)[None]
        zb, hb = capture_band(ctx, ids_b, ctx.m_site, layers=layers)
        zs, _ = capture_band(ctx, ids_s, ctx.m_site, layers=layers)
        D_b = float(decode(hb[ctx.m_site][0, p["question_idx"]], Wb_dec))
        e, q = p["edit_idx"], p["question_idx"]
        d_lo_q = p["src_log_odds_q"] - p["base_log_odds_q"]
        d_lo_e = p["src_log_odds_edit"] - p["base_log_odds_edit"]
        d_llr = p["src_llr_edit"] - p["base_llr_edit"]
        d_state = np.asarray(p["src_state_q"]) - np.asarray(p["base_state_q"])
        for r in top.itertuples():
            da_q = float(zs[r.layer][0, q, r.neuron] - zb[r.layer][0, q, r.neuron])
            da_e = float(zs[r.layer][0, e, r.neuron] - zb[r.layer][0, e, r.neuron])
            mm = med[r.unit]
            mm["lo_q"].append((da_q * float(proj[(r.unit, "log_odds", "local")][0]), d_lo_q))
            mm["lo_edit"].append((da_e * float(proj[(r.unit, "log_odds", "local")][0]), d_lo_e))
            mm["llr_edit"].append((da_e * float(proj[(r.unit, "llr", "local")][0]), d_llr))
            mm["state_q"].append((float(np.linalg.norm(da_q * proj[(r.unit, "state", "local")])),
                                  float(np.linalg.norm(d_state))))
            hooks = single_unit_hooks(r.layer, r.neuron, zs[r.layer][0, :, r.neuron])
            with torch.no_grad(), O.adapter_off(ctx.model), O.neuron_hooks(ctx.model, hooks):
                hs = O.run_sites(ctx.model, ids_b, ctx.m_site)
            mm["effect"].append(float(decode(hs[ctx.m_site][0, q], Wb_dec)) - D_b)
            mm["transition"].append(float(mj["D_src"][pr]) - float(mj["D_base"][pr]))
    rows = []
    for j, r in enumerate(top.itertuples()):
        c_loc = acts[:, j] * float(proj[(r.unit, "log_odds", "local")][0])
        c_dec = acts[:, j] * float(proj[(r.unit, "log_odds", "decoder")][0])
        mm = med[r.unit]

        def frac(lst):
            num = np.array([x for x, _ in lst])
            den = np.array([y for _, y in lst])
            ok = np.abs(den) > 1e-6
            return float(np.abs(num[ok]).mean() / np.abs(den[ok]).mean()) if ok.any() else 0.0

        fr = {k: frac(mm[k]) for k in ("lo_q", "lo_edit", "llr_edit", "state_q")}
        eff, tr = np.array(mm["effect"]), np.array(mm["transition"])
        rows.append({"rank": r.rank, "unit": r.unit, "layer": r.layer, "neuron": r.neuron, "mattr_score": r.score,
                     "w_dot_d_local": float(proj[(r.unit, "log_odds", "local")][0]),
                     "w_dot_d_decoder": float(proj[(r.unit, "log_odds", "decoder")][0]),
                     "contrib_local_mean": float(c_loc.mean()), "contrib_local_abs_mean": float(np.abs(c_loc).mean()),
                     "contrib_local_strict": float(c_loc[regime == 0].mean()) if (regime == 0).any() else np.nan,
                     "contrib_local_lenient": float(c_loc[regime == 1].mean()) if (regime == 1).any() else np.nan,
                     "contrib_decoder_mean": float(c_dec.mean()), "sign": int(np.sign(c_loc.mean())),
                     "act_mean_q": float(acts[:, j].mean()),
                     **{f"mediation_{k}": v for k, v in fr.items()}, "mediation_max": max(fr.values()),
                     "interchange_effect_mean": float(eff.mean()),
                     "interchange_transfer_fraction": float(np.mean(eff[np.abs(tr) > 1e-3] / tr[np.abs(tr) > 1e-3]))
                     if (np.abs(tr) > 1e-3).any() else np.nan})
    df = pd.DataFrame(rows)
    df.to_parquet(ctx.out / "accounting.parquet", index=False)
    ctx.reg("readout", "step5_direct_accounting", {"top": int(a["top"]), "n_episodes": int(len(idx))},
            extra={"positive_fraction": float((df["sign"] > 0).mean()),
                   "median_mediation_max": float(df["mediation_max"].median())})
    ctx.mark("accounting")
    log(f"accounting: {len(df)} neurons; sign+ fraction {(df['sign'] > 0).mean():.2f}")


def _oracle(ctx: Ctx) -> O.OracleQuery:
    o = ctx.cfg["oracle"]
    return O.OracleQuery(ctx.model, ctx.tok, int(o["hook_layer"]), o["special_token"], float(o["steering_coefficient"]),
                         int(o["max_new_tokens"]))


def _truth(ctx: Ctx, eps: pd.DataFrame) -> dict:
    states = ctx.task_cfg()["task"]["states"]
    bins = ctx.cfg["oracle"]["confidence_bins"]
    p = eps["p_strict_q"].to_numpy()
    return {"regime": np.where(p > 0.5, "strict", "lenient"),
            "regime_true": np.where(eps["regime"].to_numpy() == 0, "strict", "lenient"),
            "confidence": np.array(O.CONFIDENCE_LEVELS)[O.confidence_level(p, bins)],
            "situation": np.array(states)[eps["map_state_q"].to_numpy()]}


def _oracle_site_for(ctx: Ctx, layer: int) -> int:
    """Smallest oracle-trained act layer at or above ``layer`` (neuron writes must be inside the read residual)."""
    al = [x for x in ctx.cfg["oracle"]["act_layers"] if x >= layer]
    return int(min(al)) if al else int(max(ctx.cfg["oracle"]["act_layers"]))


def phase_oracle(ctx: Ctx):
    o, a = ctx.cfg["oracle"], ctx.cfg["analysis"]["oracle"]
    held = ctx.corpus("heldout")
    idx = ctx.pick("heldout", a["n"], "oracle")
    eps = held["episodes"].iloc[idx]
    layer = int(o["layer"])
    site = layer + 1
    seqs = [held["tokens"][i][:held["question_idx"][i] + 1] for i in idx]
    pos = [np.array([held["question_idx"][i]]) for i in idx]
    H = O.collect_residuals(ctx.model, seqs, pos, [site], ctx.pad_id, batch=2)[site]  # [N, d] fp32
    rng = np.random.default_rng(seed_of(ctx.cfg["seed"], "oracle_shuffle"))
    shuf, perm = O.shuffled_control(H, rng)
    conds = {"whole": H, "none": None, "shuffled": shuf,
             "random": O.random_direction_control(H, seed_of(ctx.cfg["seed"], "oracle_random")[0])}
    oq = _oracle(ctx)
    truth = _truth(ctx, eps)
    B = int(a["batch"])
    rows = []
    for qname in ("regime", "confidence", "situation"):
        qd = o["questions"][qname]
        labels = qd["labels"]
        for cname, V in conds.items():
            texts, lps = [], []
            for b0 in range(0, len(idx), B):
                v = None if V is None else V[b0:b0 + B][:, None].to(ctx.device)
                n = min(B, len(idx) - b0)
                texts += oq.generate(qd["text"], layer, v, n=n)
                lps.append(oq.label_logprobs(qd["text"], layer, v, labels, n=n))
            lps = np.concatenate(lps)
            for j in range(len(idx)):
                parsed = O.parse_label(texts[j], labels)
                rows.append({"episode": int(eps["episode"].iloc[j]), "question": qname, "condition": cname,
                             "text": texts[j], "parsed": parsed, "truth": truth[qname][j],
                             "truth_true_regime": truth["regime_true"][j] if qname == "regime" else None,
                             "correct": parsed == truth[qname][j],
                             "argmax_label": list(labels)[int(np.argmax(lps[j]))],
                             "shuffled_from": int(eps["episode"].iloc[perm[j]]) if cname == "shuffled" else None,
                             **{f"lp_{lab}": float(lps[j, k]) for k, lab in enumerate(labels)}})
            log(f"oracle {qname}/{cname}: acc {np.mean([r['correct'] for r in rows[-len(idx):]]):.3f}")
    ans = pd.DataFrame(rows)
    ans["correct_argmax"] = ans["argmax_label"] == ans["truth"]
    ans.to_parquet(ctx.out / "oracle_answers.parquet", index=False)
    acc = []
    for (qname, cname), g in ans.groupby(["question", "condition"], sort=False):
        m, lo_, hi_ = boot_mean(g["correct"].astype(float), 2)
        acc.append({"question": qname, "condition": cname, "n": len(g), "accuracy": m, "ci_low": lo_, "ci_high": hi_,
                    "unparsed": float(g["parsed"].isna().mean()), "accuracy_argmax": float(g["correct_argmax"].mean()),
                    "chance": 1 / len(o["questions"][qname]["labels"])})
        if qname == "regime":
            acc[-1]["accuracy_vs_true_regime"] = float((g["parsed"] == g["truth_true_regime"]).mean())
    for qname in ("regime", "confidence", "situation"):
        w = ans[(ans.question == qname) & (ans.condition == "whole")]["correct"].to_numpy(float)
        for cname in ("none", "shuffled", "random"):
            c = ans[(ans.question == qname) & (ans.condition == cname)]["correct"].to_numpy(float)
            m, lo_, hi_ = boot_mean(w - c, 3)
            acc.append({"question": qname, "condition": f"whole_minus_{cname}", "n": len(w), "accuracy": m,
                        "ci_low": lo_, "ci_high": hi_})
    accdf = pd.DataFrame(acc)
    accdf.to_parquet(ctx.out / "oracle_accuracy.parquet", index=False)
    _oracle_contrastive(ctx, oq, held, idx, H)
    ctx.reg("oracle", "step5_oracle_queries", {"n": int(len(idx)), "layer": layer, "questions": list(o["questions"]),
                                               "coeff": o["steering_coefficient"]},
            extra={r["question"] + "/" + r["condition"]: r["accuracy"] for r in acc})
    ctx.mark("oracle")


def _oracle_contrastive(ctx: Ctx, oq: O.OracleQuery, held: dict, idx: np.ndarray, H18: torch.Tensor):
    """(h, h - a_n d_n) for the top MAttr neurons: regime-score shift (sign of the write as the oracle reads it),
    texts, and descriptions of the write direction itself (input to the nomination loop)."""
    a, o = ctx.cfg["analysis"]["oracle"], ctx.cfg["oracle"]
    if not (ctx.out / "mattr_top.parquet").exists():
        log("oracle: no MAttr ranking yet; contrastive pairs skipped")
        return
    top = pd.read_parquet(ctx.out / "mattr_top.parquet").head(int(a["top_neurons"]))
    acc = pd.read_parquet(ctx.out / "accounting.parquet").set_index("unit") if (ctx.out / "accounting.parquet").exists() else None
    sub = idx[: int(a["n_pair_episodes"])]
    qd = o["questions"]["regime"]
    dq = o["questions"]["describe"]
    lab = list(qd["labels"])
    layers = sorted(set(top["layer"]))
    acts = {}
    Hs = {}
    for n, i in enumerate(sub):
        q = int(held["question_idx"][i])
        ids = torch.as_tensor(held["tokens"][i][:q + 1].astype(np.int64), device=ctx.device)[None]
        need_sites = sorted({_oracle_site_for(ctx, l) + 1 for l in layers})
        z, hs = capture_band(ctx, ids, max(need_sites + [max(layers) + 1]), layers=layers)
        for l in layers:
            acts.setdefault(l, []).append(z[l][0, q].float())
        for s in need_sites:
            Hs.setdefault(s, []).append(hs[s][0, q].float())
    acts = {l: torch.stack(v) for l, v in acts.items()}
    Hs = {s: torch.stack(v) for s, v in Hs.items()}
    rows = []
    for r in top.itertuples():
        ol = _oracle_site_for(ctx, r.layer)
        h = Hs[ol + 1]
        an = acts[r.layer][:, r.neuron]
        dn = O.down_proj_weight(ctx.model, r.layer)[:, r.neuron].float()
        hc = O.contrastive_vectors(h, an, dn)
        lp_h = oq.label_logprobs(qd["text"], ol, h[:, None].to(ctx.device), qd["labels"])
        lp_c = oq.label_logprobs(qd["text"], ol, hc[:, None].to(ctx.device), qd["labels"])
        score_h = lp_h[:, lab.index("strict")] - lp_h[:, lab.index("lenient")]
        score_c = lp_c[:, lab.index("strict")] - lp_c[:, lab.index("lenient")]
        delta = score_h - score_c  # > 0: the neuron's write moves the oracle toward "strict"
        txt_h = oq.generate(qd["text"], ol, h[:1, None].to(ctx.device))[0]
        txt_c = oq.generate(qd["text"], ol, hc[:1, None].to(ctx.device))[0]
        sgn = 1.0 if float(an.mean()) >= 0 else -1.0
        wdir = (sgn * dn)[None, None].to(ctx.device)
        desc_write = oq.generate(dq["text"], ol, wdir)[0]
        desc_h = oq.generate(dq["text"], ol, h[:1, None].to(ctx.device))[0]
        desc_c = oq.generate(dq["text"], ol, hc[:1, None].to(ctx.device))[0]
        W, _ = ctx.readout("log_odds", r.layer + 1)
        c_meas = (an * float(dn @ W[:, 0])).cpu().numpy()  # measured log-odds contribution on these episodes
        rows.append({"rank": r.rank, "unit": r.unit, "layer": r.layer, "neuron": r.neuron, "oracle_layer": ol,
                     "oracle_delta_mean": float(delta.mean()), "oracle_sign": int(np.sign(delta.mean())),
                     "measured_contrib_mean": float(c_meas.mean()), "measured_sign": int(np.sign(c_meas.mean())),
                     "accounting_sign": int(acc.loc[r.unit, "sign"]) if acc is not None and r.unit in acc.index else None,
                     "sign_agree": bool(np.sign(delta.mean()) == np.sign(c_meas.mean()) and delta.mean() != 0),
                     "text_h": txt_h, "text_h_minus": txt_c, "describe_write": desc_write, "describe_h": desc_h,
                     "describe_h_minus": desc_c, "n_episodes": len(sub)})
    df = pd.DataFrame(rows)
    df.to_parquet(ctx.out / "oracle_contrastive.parquet", index=False)
    log(f"oracle contrastive: sign agreement {df['sign_agree'].mean():.2f} over {len(df)} neurons")


def _candidate_variable(text: str, lexicon: dict) -> str | None:
    t = text.lower()
    best, at = None, len(t) + 1
    for var, kws in lexicon.items():
        for kw in kws:
            i = t.find(kw.lower())
            if 0 <= i < at:
                best, at = var, i
    return best


def phase_nomination(ctx: Ctx):
    need(ctx, "accounting", "oracle")
    a = ctx.cfg["analysis"]["nomination"]
    acc = pd.read_parquet(ctx.out / "accounting.parquet").sort_values("rank").head(int(a["top"]))
    cand = acc[acc["mediation_max"] < float(a["mediation_threshold"])].head(int(a["max_nominations"]))
    con_path = ctx.out / "oracle_contrastive.parquet"
    con = pd.read_parquet(con_path).set_index("unit") if con_path.exists() else pd.DataFrame()
    oq = _oracle(ctx)
    dq = ctx.cfg["oracle"]["questions"]["describe"]
    held = ctx.corpus("heldout")
    nominations, results = [], []
    for r in cand.itertuples():
        if r.unit in con.index:
            desc = {"write": con.loc[r.unit, "describe_write"], "h": con.loc[r.unit, "describe_h"],
                    "h_minus": con.loc[r.unit, "describe_h_minus"]}
        else:
            ol = _oracle_site_for(ctx, r.layer)
            dn = O.down_proj_weight(ctx.model, r.layer)[:, r.neuron].float()
            sgn = 1.0 if r.act_mean_q >= 0 else -1.0
            desc = {"write": oq.generate(dq["text"], ol, (sgn * dn)[None, None].to(ctx.device))[0], "h": "",
                    "h_minus": ""}
        # what the write adds: words in desc(h) absent from desc(h - a d), then the write direction's description
        diff = " ".join(w for w in str(desc["h"]).lower().split() if w not in str(desc["h_minus"]).lower().split())
        var = _candidate_variable(diff, a["lexicon"]) or _candidate_variable(str(desc["write"]), a["lexicon"])
        source = "oracle_description"
        if var is None and a.get("fallback_variable"):  # --tiny only (random model emits no usable text)
            var, source = a["fallback_variable"], "tiny_fallback"
        nid = f"N{len(nominations) + 1:02d}_L{r.layer}_n{r.neuron}"
        entry = {"id": nid, "registered": time.strftime("%Y-%m-%dT%H:%M:%S"), "neuron": {"layer": int(r.layer),
                 "index": int(r.neuron), "mattr_rank": int(r.rank)},
                 "mediation_max": float(r.mediation_max), "oracle_descriptions": desc, "candidate_variable": var,
                 "variable_source": source,
                 "prereg_step5_sha": ctx.prereg, "code_sha256": ctx.code_sha,
                 "corpus_hash": BT.dataset_hash(ctx.task_cfg())}
        if var is None:
            entry["status"] = "no_candidate_variable"
            nominations.append(entry)
            continue
        entry.update({"status": "registered",
                      "factory": {"variable": var, "split": "heldout", "n_pairs": int(a["n_pairs"]), "seed": 0},
                      "test": "single-neuron interchange (source -> base, all positions) of this neuron on the "
                              "factory pairs; per-pair transfer fraction TF = (yes-no logit-diff patched - base) / "
                              "(source - base), pairs with |source - base| >= 0.05 only",
                      "expected_outcome": "TF mean > 0 with a 95% bootstrap interval (10,000 resamples) excluding 0: "
                                          "the neuron carries the nominated variable to the decision",
                      "pass_rule": "ci_low > 0 and n_valid_pairs >= 5"})
        with open(ctx.nominations_path, "a") as f:  # registered BEFORE the interchange runs
            f.write(yaml.safe_dump([entry], sort_keys=False))
        nominations.append(entry)
        res = _run_nomination(ctx, entry, held)
        results.append({"id": nid, **res})
        log(f"nomination {nid} ({var}): {'PASS' if res['passed'] else 'FAIL'} TF={res['tf_mean']:.3g} "
            f"[{res['tf_ci_low']:.3g}, {res['tf_ci_high']:.3g}] n={res['n_valid_pairs']}")
    jdump({"candidates": cand[["rank", "unit", "layer", "neuron", "mediation_max"]].to_dict("records"),
           "nominations": nominations, "results": results,
           "n_candidates_considered": int(len(acc)),
           "n_unmediated": int((acc["mediation_max"] < float(a["mediation_threshold"])).sum())},
          ctx.out / "nominations.json")
    pd.DataFrame(results or [{"id": None}]).to_parquet(ctx.out / "nominations.parquet", index=False)
    ctx.reg("oracle", "step5_nomination_loop", {"top": int(a["top"]), "threshold": a["mediation_threshold"]},
            extra={"n_registered": len(results), "n_passed": int(sum(r["passed"] for r in results))})
    ctx.mark("nomination")


def _run_nomination(ctx: Ctx, entry: dict, held: dict) -> dict:
    f = entry["factory"]
    pr = BT.factory_pairs(f["variable"], f["n_pairs"], f["split"], cfg=ctx.task_cfg(), root=ctx.data_root(),
                          corpus=held, seed=f["seed"])["pairs"]
    layer, j = entry["neuron"]["layer"], entry["neuron"]["index"]
    yes, no = yes_no_ids(ctx.tok)
    tf, raw = [], []
    for p in pr:
        a_idx = p["answer_idx"]
        ids_b = torch.as_tensor(p["base_tokens"].astype(np.int64), device=ctx.device)[None]
        ids_s = torch.as_tensor(p["src_tokens"].astype(np.int64), device=ctx.device)[None]
        zs, _ = capture_band(ctx, ids_s, layer + 1, layers=[layer])
        vals = []
        for ids, hooks in ((ids_b, {}), (ids_s, {}), (ids_b, single_unit_hooks(layer, j, zs[layer][0, :, j]))):
            with torch.no_grad(), O.adapter_off(ctx.model), O.neuron_hooks(ctx.model, hooks):
                hs = O.run_sites(ctx.model, ids)
                lp = O.final_logits(ctx.model, hs[-1][0, a_idx]).float().log_softmax(-1)
                vals.append(float(lp[yes].logsumexp(-1) - lp[no].logsumexp(-1)))
        b, s, pt = vals
        raw.append({"base": b, "src": s, "patched": pt})
        if abs(s - b) >= 0.05:
            tf.append((pt - b) / (s - b))
    m, lo_, hi_ = boot_mean(tf, 4)
    return {"variable": f["variable"], "n_pairs": len(pr), "n_valid_pairs": len(tf), "tf_mean": m, "tf_ci_low": lo_,
            "tf_ci_high": hi_, "passed": bool(len(tf) >= 5 and lo_ > 0),
            "mean_abs_source_base": float(np.mean([abs(x["src"] - x["base"]) for x in raw])) if raw else float("nan")}


def phase_report(ctx: Ctx):
    rows = []

    def add(check, stat, value, thr, passed, ci=(None, None), note=""):
        rows.append({"check": check, "statistic": stat, "value": value, "threshold": thr,
                     "passed": passed, "ci_low": ci[0], "ci_high": ci[1], "note": note})

    cap = json.loads((ctx.out / "capability.json").read_text()) if (ctx.out / "capability.json").exists() else None
    if cap:
        last = cap["attempts"][-1]
        add("Capability (gate)", "agreement with Bayes answer, held-out templates", last["agreement"],
            f">= {last['threshold']}", bool(cap["passed"]), tuple(last["agreement_ci"]),
            f"simplification level {last['level']} ({last['name']}); description-only baseline "
            f"{last['cue_only_baseline']:.3f}; regime-only baseline {last['regime_only_baseline']:.3f}")
        rd = last["agreement_regime_dependent"]
        add("Capability, regime-dependent subset (secondary, exploratory)",
            f"agreement where knowing R flips the Bayes answer (n={last['n_regime_dependent']})",
            float(rd) if rd is not None else float("nan"), "reported", None,
            note=f"description-only baseline on this subset {last['cue_only_baseline_regime_dependent']}")
    if (ctx.out / "readouts.parquet").exists():
        df = pd.read_parquet(ctx.out / "readouts.parquet")
        lo = df[(df.target == "log_odds") & (df.subset == "pooled")]
        b = lo.loc[lo["r2"].idxmax()]
        add("Regime log-odds readout R²", f"best layer {int(b['layer'])} (site {int(b['site'])}), pooled boundaries + "
            f"question", float(b["r2"]), ">= 0.8", bool(b["r2"] >= 0.8))
    if (ctx.out / "oracle_accuracy.parquet").exists():
        acc = pd.read_parquet(ctx.out / "oracle_accuracy.parquet").set_index(["question", "condition"])
        for c, thr in (("none", 0.15), ("shuffled", 0.10)):
            r = acc.loc[("regime", f"whole_minus_{c}")]
            add(f"Oracle regime accuracy vs {c}", f"acc(whole) - acc({c}) at layer {ctx.cfg['oracle']['layer']}",
                float(r["accuracy"]), f">= {thr}", bool(r["accuracy"] >= thr), (r["ci_low"], r["ci_high"]),
                f"acc(whole)={acc.loc[('regime', 'whole'), 'accuracy']:.3f}, acc({c})={acc.loc[('regime', c), 'accuracy']:.3f}"
                + (" [PRIMARY]" if c == "none" else ""))
        for qn in ("confidence", "situation"):
            w = acc.loc[(qn, "whole")]
            add(f"Oracle {qn} accuracy (reported)", f"acc(whole); controls none/shuffled/random = "
                f"{acc.loc[(qn, 'none'), 'accuracy']:.3f}/{acc.loc[(qn, 'shuffled'), 'accuracy']:.3f}/"
                f"{acc.loc[(qn, 'random'), 'accuracy']:.3f}", float(w["accuracy"]), "reported separately", None,
                (w["ci_low"], w["ci_high"]))
    if (ctx.out / "oracle_contrastive.parquet").exists():
        cdf = pd.read_parquet(ctx.out / "oracle_contrastive.parquet")
        add("Oracle write descriptions", f"sign agreement with measured log-odds contribution, top-{len(cdf)} MAttr "
            "neurons", float(cdf["sign_agree"].mean()), ">= 0.70", bool(cdf["sign_agree"].mean() >= 0.70))
    if (ctx.out / "nominations.json").exists():
        nj = json.loads((ctx.out / "nominations.json").read_text())
        reg_ = [n for n in nj["nominations"] if n.get("status") == "registered"]
        ev = nj["results"]
        add("Nomination loop", "registered interchange predictions evaluated", len(ev), f"== {len(reg_)} registered",
            len(ev) == len(reg_), note=f"{sum(r['passed'] for r in ev)} pass / {len(ev) - sum(r['passed'] for r in ev)}"
            f" fail; {nj['n_unmediated']} unmediated of top {nj['n_candidates_considered']}")
    acc_df = pd.DataFrame(rows)
    acc_df.to_parquet(ctx.out / "acceptance.parquet", index=False)
    md = _md_table(acc_df)
    (ctx.out / "acceptance.md").write_text("# Step 5 acceptance\n\n" + md + "\n")
    (ctx.out / "report.md").write_text(_report_md(ctx, acc_df))
    ctx.mark("report")
    log(f"report written to {ctx.out / 'report.md'}")


def _md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if not np.isfinite(v) else f"{v:.3f}"
        return "" if v is None else str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines)


def _report_md(ctx: Ctx, acc: pd.DataFrame) -> str:
    out = ["# Step 5 report: language bridge and activation oracle" + (" (TINY SMOKE TEST — random model)" if ctx.tiny else ""),
           "", f"Model: {'tiny random Qwen3 + random LoRA' if ctx.tiny else ctx.cfg['model']['id'] + '@' + ctx.cfg['model']['revision']}; "
           f"oracle {ctx.cfg['oracle']['repo']}@{ctx.cfg['oracle']['revision'][:12]}; code sha256 {ctx.code_sha[:16]}; "
           f"prereg {ctx.prereg}.", "", "## Acceptance", "", _md_table(acc), ""]
    cs = ctx.out / ("corpus_stats.json" if ctx.level == 0 else f"corpus_stats_level{ctx.level}.json")
    if cs.exists():
        s = json.loads(cs.read_text())
        h = s["heldout"]
        out += ["## Corpus", "", f"Dataset {s['hash']} (simplification level {s['simplification_level']}). Held-out: "
                f"{h['n_episodes']} episodes, tokens {h['tokens']['min']}–{h['tokens']['max']} (median "
                f"{h['tokens']['median']:.0f}); Bayes approve fraction {h['bayes_answer_approve_fraction']:.3f}; mean "
                f"posterior confidence at the question {h['mean_posterior_confidence_q']:.3f}; description-only "
                f"baseline {h['cue_only_agreement_with_bayes']:.3f}; regime-only baseline "
                f"{h['regime_only_agreement_with_bayes']:.3f}; regime-dependent fraction "
                f"{h['regime_dependent_fraction']:.3f}; state-dependent fraction {h['state_dependent_fraction']:.3f}.", ""]
    if (ctx.out / "capability.json").exists():
        cap = json.loads((ctx.out / "capability.json").read_text())
        out += ["## Capability", ""] + [f"- level {a['level']} ({a['name']}): agreement {a['agreement']:.3f}, "
                                        f"regime-dependent {a['agreement_regime_dependent']}, description-only "
                                        f"{a['cue_only_baseline']:.3f}, regime-only {a['regime_only_baseline']:.3f}"
                                        for a in cap["attempts"]] + [""]
    if (ctx.out / "readouts.parquet").exists():
        df = pd.read_parquet(ctx.out / "readouts.parquet")
        out += ["## Readout layer profile (exploratory)", "", "Best held-out R² per target/subset (layer):", ""]
        for (t, sub), g in df.groupby(["target", "subset"]):
            b = g.loc[g["r2"].idxmax()]
            out.append(f"- {t} / {sub}: {b['r2']:.3f} at layer {int(b['layer'])}")
        out += ["", "Figure: readout_profile.png", ""]
    if (ctx.out / "relp.parquet").exists():
        rp = pd.read_parquet(ctx.out / "relp.parquet").nlargest(10, "auroc_dev")
        out += ["## RelP AUROC vs regime (top 10, exploratory)", "", _md_table(
            rp[["layer", "neuron", "auroc_true_regime", "auroc_bayes_map_regime", "mean_score"]]), ""]
    if (ctx.out / "mattr.json").exists():
        mj = json.loads((ctx.out / "mattr.json").read_text())
        out += ["## MAttr (regime-update transition)", ""]
        for k, v in mj["runs"].items():
            out.append(f"- {k}: k*={v['k_star']}, faith@k*={v['faith_at_kstar']:.3f}, band total-effect ratio "
                       f"{v['band_total_effect_ratio']:.3f}, nulls@k* {json.dumps(v['nulls_at_kstar'])}")
        out += [f"- band {mj['band']}, max tokens {mj['max_tokens']}, pairs {mj['n_pairs']}", ""]
    if (ctx.out / "accounting.parquet").exists():
        ac = pd.read_parquet(ctx.out / "accounting.parquet").head(20)
        out += ["## Direct accounting (top 20 MAttr neurons)", "", _md_table(ac[[
            "rank", "layer", "neuron", "contrib_local_mean", "sign", "mediation_max", "interchange_effect_mean"]]), ""]
    if (ctx.out / "oracle_accuracy.parquet").exists():
        oa = pd.read_parquet(ctx.out / "oracle_accuracy.parquet")
        out += ["## Oracle accuracy (layer %d, question token)" % ctx.cfg["oracle"]["layer"], "",
                _md_table(oa[["question", "condition", "n", "accuracy", "ci_low", "ci_high"]]), ""]
    if (ctx.out / "nominations.json").exists():
        nj = json.loads((ctx.out / "nominations.json").read_text())
        out += ["## Nomination loop", ""]
        res = {r["id"]: r for r in nj["results"]}
        for n in nj["nominations"]:
            r = res.get(n["id"])
            out.append(f"- {n['id']}: variable={n['candidate_variable']}, status={n['status']}" +
                       (f", {'PASS' if r['passed'] else 'FAIL'} (TF {r['tf_mean']:.3g} [{r['tf_ci_low']:.3g}, "
                        f"{r['tf_ci_high']:.3g}], n={r['n_valid_pairs']})" if r else ""))
        if not nj["nominations"]:
            out.append("- no unmediated top-ranked neuron; nothing to nominate")
        out.append("")
    return "\n".join(out)


PHASE_FNS = {"corpus": phase_corpus, "capability": phase_capability, "readouts": phase_readouts, "relp": phase_relp,
             "mattr": phase_mattr, "accounting": phase_accounting, "oracle": phase_oracle,
             "nomination": phase_nomination, "report": phase_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", help="all or comma list of " + ",".join(PHASES))
    ap.add_argument("--tiny", action="store_true", help="tiny random Qwen3 + random LoRA smoke test")
    ap.add_argument("--force", action="store_true", help="with --phase all: rerun phases already done")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    phases = list(PHASES) if args.phase == "all" else [p.strip() for p in args.phase.split(",")]
    bad = [p for p in phases if p not in PHASES]
    if bad:
        raise SystemExit(f"unknown phase(s) {bad}")
    ctx = Ctx(args)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    for p in phases:
        if args.phase == "all" and not args.force and p in ctx.state.get("done", {}) and p != "report":
            log(f"phase {p}: done at {ctx.state['done'][p]}, skipping (use --force to rerun)")
            continue
        t0 = time.time()
        log(f"phase {p}: start")
        PHASE_FNS[p](ctx)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        ctx.state.setdefault("timing_s", {})[p] = round(time.time() - t0, 1)
        ctx.state.setdefault("peak_gpu_gib", {})[p] = round(peak, 2)
        ctx.save_state()
        log(f"phase {p}: done in {time.time() - t0:.0f}s, peak GPU allocated {peak:.2f} GiB")


if __name__ == "__main__":
    main()
