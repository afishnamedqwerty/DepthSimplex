"""Mess3 operators, nonergodic compositions and counter-based sampling.

Conventions
-----------
* Raw tokens are 0, 1, 2 (= a, b, c). Model token ids are raw + 1; id 0 is BOS.
* ``T[x, i, j] = P(emit x, next state j | state i)``; beliefs are row vectors, ``b' ∝ b T[x]``.
* A composition is the block-diagonal direct sum of components; the component is fixed per sequence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

BOS = 0
N_TOKENS = 3
VOCAB = N_TOKENS + 1


def mess3_ops(x: float, alpha: float) -> np.ndarray:
    """Return T with shape (3 tokens, 3, 3) for Mess3(x, α)."""
    beta = (1.0 - alpha) / 2.0
    y = 1.0 - 2.0 * x
    T = np.empty((3, 3, 3), dtype=np.float64)
    for tok in range(3):
        for i in range(3):
            for j in range(3):
                col = alpha if j == tok else beta
                T[tok, i, j] = col * (y if i == j else x)
    return T


def stationary(T: np.ndarray) -> np.ndarray:
    """Stationary distribution of the state chain sum_x T[x]."""
    M = T.sum(0)
    vals, vecs = np.linalg.eig(M.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    v = np.abs(v)
    return v / v.sum()


@dataclass
class Process:
    name: str
    components: list[tuple[float, float]]  # (x, alpha)
    prior: list[float]
    context: int  # model context = BOS + (context - 1) tokens
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.components = [tuple(map(float, c)) for c in self.components]
        self.prior = np.asarray(self.prior, dtype=np.float64)
        assert abs(self.prior.sum() - 1) < 1e-12 and len(self.prior) == len(self.components)
        self.comp_ops = np.stack([mess3_ops(x, a) for x, a in self.components])  # (C, 3, 3, 3)
        self.comp_pi = np.stack([stationary(T) for T in self.comp_ops])  # (C, 3)
        C = self.n_comp
        S = 3 * C
        T = np.zeros((3, S, S))
        for c in range(C):
            T[:, 3 * c:3 * c + 3, 3 * c:3 * c + 3] = self.comp_ops[c]
        self.T = T
        self.b0 = (self.prior[:, None] * self.comp_pi).reshape(-1)
        # Sampling table over (token, next-state) for every joint state.
        flat = T.transpose(1, 0, 2).reshape(S, 3 * S)  # [state, tok*S + next]
        self._cum = np.cumsum(flat, axis=1)
        self._cum[:, -1] = 1.0 + 1e-9

    # ------------------------------------------------------------------ basic properties
    @property
    def n_comp(self) -> int:
        return len(self.components)

    @property
    def n_states(self) -> int:
        return 3 * self.n_comp

    @property
    def n_tokens_per_seq(self) -> int:
        return self.context - 1

    def to_dict(self) -> dict:
        return {"name": self.name, "components": [list(c) for c in self.components],
                "prior": self.prior.tolist(), "context": self.context}

    @property
    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    # ------------------------------------------------------------------ sampling
    def sample(self, n: int, length: int, rng: np.random.Generator, components=None,
               return_states: bool = False):
        """Sample ``n`` raw token sequences of ``length`` tokens.

        Returns (tokens uint8 [n, length], component int [n]) and optionally hidden states.
        """
        if components is None:
            components = rng.choice(self.n_comp, size=n, p=self.prior)
        components = np.asarray(components)
        u0 = rng.random(n)
        cum_pi = np.cumsum(self.comp_pi[components], axis=1)
        local = (u0[:, None] > cum_pi).sum(1).clip(0, 2)
        state = 3 * components + local
        toks = np.empty((n, length), dtype=np.uint8)
        states = np.empty((n, length + 1), dtype=np.int16) if return_states else None
        if return_states:
            states[:, 0] = state
        U = rng.random((length, n))
        S = self.n_states
        for t in range(length):
            idx = (U[t][:, None] > self._cum[state]).sum(1)
            toks[:, t] = idx // S
            state = idx % S
            if return_states:
                states[:, t + 1] = state
        if return_states:
            return toks, components, states
        return toks, components


def counter_rng(data_seed: int, step: int, stream: int = 0) -> np.random.Generator:
    """Counter-based generator keyed by (data seed, step, stream): any batch is reproducible."""
    return np.random.Generator(np.random.Philox(key=[int(data_seed) * 1_000_003 + int(stream), int(step)]))


def to_model_tokens(raw: np.ndarray) -> np.ndarray:
    """Prepend BOS and shift raw tokens to model ids."""
    out = np.empty((raw.shape[0], raw.shape[1] + 1), dtype=np.uint8)
    out[:, 0] = BOS
    out[:, 1:] = raw + 1
    return out


def sample_batch(process: Process, n: int, data_seed: int, step: int, stream: int = 0) -> np.ndarray:
    """Model-ready batch [n, context] uint8 from the counter-based stream."""
    raw, _ = process.sample(n, process.context - 1, counter_rng(data_seed, step, stream))
    return to_model_tokens(raw)


# ---------------------------------------------------------------------- process registry
def load_process(name: str) -> Process:
    """Load a frozen process from conf/process/<name>.yaml."""
    from omegaconf import OmegaConf

    from phase0 import CONF

    cfg = OmegaConf.to_container(OmegaConf.load(CONF / "process" / f"{name}.yaml"), resolve=True)
    if cfg.get("status") not in (None, "frozen"):
        raise RuntimeError(f"process {name} is not frozen (status={cfg.get('status')})")
    comps = cfg["components"]
    prior = cfg.get("prior") or [1.0 / len(comps)] * len(comps)
    meta = {k: v for k, v in cfg.items() if k not in ("name", "components", "prior", "context")}
    return Process(cfg["name"], comps, prior, cfg["context"], meta)
