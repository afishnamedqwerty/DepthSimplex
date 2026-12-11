"""Step 5: activation-oracle (Karvonen et al.) queries and controls on Qwen3-8B, plus the HF-Qwen3 plumbing the
Step 5 analyses share (one base model, one LoRA copy toggled with ``disable_adapter``).

Conventions
- Residual *site* r: 0 = token embeddings, r = l + 1 = output of decoder layer ``model.model.layers[l]``.
  The oracle's "layer 18" is site 19 (output of layers[18]).
- Every base-model analysis runs with the adapter DISABLED (``adapter_off``); oracle queries run with it enabled.
- Injection (authors' demo notebook): forward hook on the output of decoder layer ``hook_layer`` (= 1); at each of
  the K special-token positions p, ``resid[b, p] += normalize(v[b, p]) * ||resid[b, p]|| * coeff``, only when the
  hooked sequence length is > 1 (prefill, never cached decode steps). Normalization runs in fp32 and the steering
  term is cast to the residual dtype before the addition.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- model handles
def snapshot_path(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, local_files_only=True)


def load_base_with_oracle(cfg: dict, device: str = "cuda"):
    """Qwen3-8B (bf16, no quantization) with the oracle LoRA attached once as adapter ``oracle``."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    m = cfg["model"]
    base = AutoModelForCausalLM.from_pretrained(
        snapshot_path(m["id"], m["revision"]), dtype=getattr(torch, m["dtype"]), low_cpu_mem_usage=True,
        device_map=device, attn_implementation=m["attn_implementation"], local_files_only=True)
    model = PeftModel.from_pretrained(base, snapshot_path(cfg["oracle"]["repo"], cfg["oracle"]["revision"]),
                                      adapter_name="oracle", is_trainable=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_qwen3(vocab_size: int, n_layers: int = 4, d_model: int = 256, d_mlp: int = 768, n_heads: int = 4,
               n_kv_heads: int = 2, head_dim: int = 64, seed: int = 0, device: str = "cuda"):
    """Randomly initialized bf16 Qwen3ForCausalLM (SDPA attention) for plumbing tests."""
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(seed)
    conf = Qwen3Config(vocab_size=vocab_size, hidden_size=d_model, intermediate_size=d_mlp,
                       num_hidden_layers=n_layers, num_attention_heads=n_heads, num_key_value_heads=n_kv_heads,
                       head_dim=head_dim, max_position_embeddings=4096, rope_theta=1e6, tie_word_embeddings=False)
    base = AutoModelForCausalLM.from_config(conf, attn_implementation="sdpa", dtype=torch.bfloat16)
    base = base.to(device=device, dtype=torch.bfloat16).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    return base


def attach_tiny_lora(base, r: int = 4, seed: int = 0):
    """Randomly initialized LoRA (nonzero B, so the adapter changes outputs) attached in place as ``oracle``."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed + 1)
    lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, init_lora_weights=False,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lcfg, adapter_name="oracle")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_base_with_oracle(vocab_size: int, n_layers: int = 4, d_model: int = 256, d_mlp: int = 768, n_heads: int = 4,
                          n_kv_heads: int = 2, head_dim: int = 64, lora_r: int = 4, seed: int = 0,
                          device: str = "cuda"):
    return attach_tiny_lora(tiny_qwen3(vocab_size, n_layers, d_model, d_mlp, n_heads, n_kv_heads, head_dim, seed,
                                       device), lora_r, seed)


def causal_lm(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    """The Qwen3Model (embeddings, decoder layers, final norm, rotary)."""
    return causal_lm(model).model


def n_layers(model) -> int:
    return len(decoder(model).layers)


@contextlib.contextmanager
def adapter_off(model):
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        yield


# --------------------------------------------------------------------------------------------- forward loop
def _layer_out(out):
    return out[0] if isinstance(out, tuple) else out


def run_sites(model, ids: torch.Tensor, upto_site: int | None = None, checkpoint: bool = False) -> list[torch.Tensor]:
    """Residual stream at sites 0..upto_site for right-padded ``ids`` [B, T] (no attention mask: causal SDPA, so
    real tokens never see right padding). Caller manages the adapter state and grad mode.

    Matches ``model(ids)`` exactly (same modules, same order); stops after site ``upto_site``.
    """
    dec = decoder(model)
    L = len(dec.layers)
    upto = L if upto_site is None else int(upto_site)
    B, T = ids.shape
    h = dec.embed_tokens(ids)
    pos = torch.arange(T, device=ids.device)[None].expand(B, T)
    pe = dec.rotary_emb(h, pos)
    hs = [h]
    for layer in dec.layers[:upto]:
        if checkpoint and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(
                lambda x, layer=layer: _layer_out(layer(x, attention_mask=None, position_ids=pos,
                                                        position_embeddings=pe)), h, use_reentrant=False)
        else:
            h = _layer_out(layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe))
        hs.append(h)
    return hs


def final_logits(model, h_last: torch.Tensor) -> torch.Tensor:
    lm = causal_lm(model)
    return lm.lm_head(decoder(model).norm(h_last))


def pad_batch(seqs: list[np.ndarray], pad_id: int, device) -> torch.Tensor:
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), int(pad_id), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.as_tensor(np.asarray(s, dtype=np.int64))
    return out.to(device)


@torch.no_grad()
def collect_residuals(model, seqs: list[np.ndarray], positions: list[np.ndarray], sites: list[int], pad_id: int,
                      batch: int = 2, dtype=torch.float32, out_device="cpu") -> dict[int, torch.Tensor]:
    """Base-model (adapter disabled) residuals at ``sites`` and per-sequence ``positions``; rows concatenated in
    sequence order. Returns {site: [sum_i len(positions[i]), d]}."""
    dev = next(model.parameters()).device
    out = {s: [] for s in sites}
    upto = max(sites)
    with adapter_off(model):
        for b0 in range(0, len(seqs), batch):
            ids = pad_batch(seqs[b0:b0 + batch], pad_id, dev)
            hs = run_sites(model, ids, upto)
            for j, p in enumerate(positions[b0:b0 + batch]):
                pp = torch.as_tensor(np.asarray(p, dtype=np.int64), device=dev)
                for s in sites:
                    out[s].append(hs[s][j, pp].to(out_device, dtype))
    return {s: torch.cat(v) for s, v in out.items()}


# ----------------------------------------------------------------------------------------- MLP-neuron hooks
@contextlib.contextmanager
def neuron_hooks(model, fns: dict[int, callable]):
    """Forward-pre hooks on ``layers[l].mlp.down_proj``: ``fn(z) -> z'`` (or None) where z [B, T, d_mlp] is the
    neuron activation act(gate) * up. Hooks re-run under activation checkpointing recomputation."""
    dec = decoder(model)
    hs = []
    try:
        for l, fn in fns.items():
            def pre(mod, args, fn=fn):
                z2 = fn(args[0])
                return None if z2 is None else (z2,) + tuple(args[1:])

            hs.append(dec.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
        yield
    finally:
        for h in hs:
            h.remove()


def down_proj_weight(model, layer: int) -> torch.Tensor:
    """[d_model, d_mlp] base write matrix of layer ``layer`` (LoRA excluded)."""
    dp = decoder(model).layers[layer].mlp.down_proj
    dp = getattr(dp, "base_layer", dp)
    return dp.weight


# ------------------------------------------------------------------------------------------------ injection
def steer(resid: torch.Tensor, positions: torch.Tensor, vectors: torch.Tensor, coeff: float) -> torch.Tensor:
    """Norm-matched addition at ``positions`` [K]: resid[b,p] + normalize(v[b,k]) * ||resid[b,p]|| * coeff."""
    out = resid.clone()
    orig = resid[:, positions, :]
    norms = orig.float().norm(dim=-1, keepdim=True)
    steered = (F.normalize(vectors.float(), dim=-1) * norms * coeff).to(resid.dtype).detach()
    out[:, positions, :] = steered + orig
    return out


def steering_hook(positions: torch.Tensor, vectors: torch.Tensor, coeff: float):
    def hook(module, args, output):
        h = _layer_out(output)
        if h.shape[1] <= 1:  # cached decode step: the special tokens were consumed in prefill
            return None
        new = steer(h, positions.to(h.device), vectors.to(h.device), coeff)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook


@contextlib.contextmanager
def injected(model, hook_layer: int, positions: torch.Tensor, vectors: torch.Tensor | None, coeff: float):
    """Inject ``vectors`` [B, K, d] at ``positions`` [K] after decoder layer ``hook_layer``; ``None`` = no-op."""
    if vectors is None:
        yield
        return
    h = decoder(model).layers[hook_layer].register_forward_hook(steering_hook(positions, vectors, coeff))
    try:
        yield
    finally:
        h.remove()


# ---------------------------------------------------------------------------------------------- oracle queries
@dataclass
class OracleQuery:
    model: object
    tok: object
    hook_layer: int = 1
    special_token: str = " ?"
    coeff: float = 1.0
    max_new_tokens: int = 20

    def __post_init__(self):
        ids = self.tok.encode(self.special_token, add_special_tokens=False)
        assert len(ids) == 1, f"special token {self.special_token!r} is not a single token"
        self.special_id = ids[0]

    def prompt(self, question: str, layer: int, k: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = f"Layer: {layer}\n" + self.special_token * k + " \n"
        text = self.tok.apply_chat_template([{"role": "user", "content": prefix + question}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(text, add_special_tokens=False).input_ids
        pos = [i for i, t in enumerate(ids) if t == self.special_id][:k]
        assert len(pos) == k, "special-token positions not found"
        return torch.tensor(ids, dtype=torch.long), torch.tensor(pos, dtype=torch.long)

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def generate(self, question: str, layer: int, vectors: torch.Tensor | None, n: int | None = None) -> list[str]:
        """Greedy answers (adapter enabled). ``vectors`` [B, K, d] or None (no-activation control; then ``n``)."""
        B = vectors.shape[0] if vectors is not None else int(n)
        k = vectors.shape[1] if vectors is not None else 1
        ids, pos = self.prompt(question, layer, k)
        ids = ids[None].repeat(B, 1).to(self.device)
        with injected(self.model, self.hook_layer, pos, vectors, self.coeff):
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                      top_p=None, top_k=None, temperature=None)
        return self.tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)

    def label_token_ids(self, labels: dict[str, list[str]]) -> dict[str, list[int]]:
        out = {}
        for lab, kws in labels.items():
            firsts = set()
            for kw in [lab] + list(kws):
                for v in {kw, kw.capitalize(), " " + kw, " " + kw.capitalize()}:
                    firsts.add(self.tok.encode(v, add_special_tokens=False)[0])
            out[lab] = sorted(firsts)
        # a first token shared by two labels carries no information about either
        seen: dict[int, int] = {}
        for ids in out.values():
            for t in ids:
                seen[t] = seen.get(t, 0) + 1
        return {lab: [t for t in ids if seen[t] == 1] or ids for lab, ids in out.items()}

    @torch.no_grad()
    def label_logprobs(self, question: str, layer: int, vectors: torch.Tensor | None, labels: dict[str, list[str]],
                       n: int | None = None) -> np.ndarray:
        """[B, n_labels] log-probability mass of each label's first-token variants at the answer position."""
        B = vectors.shape[0] if vectors is not None else int(n)
        k = vectors.shape[1] if vectors is not None else 1
        ids, pos = self.prompt(question, layer, k)
        ids = ids[None].repeat(B, 1).to(self.device)
        with injected(self.model, self.hook_layer, pos, vectors, self.coeff):
            logits = self.model(input_ids=ids).logits[:, -1].float()
        lp = logits.log_softmax(-1)
        tids = self.label_token_ids(labels)
        return torch.stack([lp[:, tids[lab]].logsumexp(-1) for lab in labels], -1).cpu().numpy()


def parse_label(text: str, labels: dict[str, list[str]]) -> str | None:
    """Label whose keyword (or the label itself) occurs earliest in ``text`` (case-insensitive); None if none."""
    t = text.lower()
    best, at = None, len(t) + 1
    for lab, kws in labels.items():
        for kw in [lab] + list(kws):
            i = t.find(kw.lower())
            if 0 <= i < at:
                best, at = lab, i
    return best


def confidence_level(p_strict: np.ndarray, bins: list[float]) -> np.ndarray:
    """Ground-truth confidence level from the exact posterior: 0 low, 1 medium, 2 high on max(p, 1 - p)."""
    c = np.maximum(p_strict, 1 - p_strict)
    return np.digitize(c, bins)


CONFIDENCE_LEVELS = ("low", "medium", "high")


# ------------------------------------------------------------------------------------------------- controls
def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random permutation with no fixed points (n >= 2)."""
    assert n >= 2
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def shuffled_control(vectors: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, np.ndarray]:
    """Each episode receives the activation of a different random episode (same site and position type)."""
    p = derangement(vectors.shape[0], rng)
    return vectors[torch.as_tensor(p)], p


def random_direction_control(vectors: torch.Tensor, seed: int) -> torch.Tensor:
    """Gaussian directions with the same per-vector norm (the oracle normalizes anyway; recorded for parity)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    r = torch.randn(vectors.shape, generator=g, dtype=torch.float32)
    return (F.normalize(r, dim=-1) * vectors.float().norm(dim=-1, keepdim=True).cpu()).to(vectors.device)


def contrastive_vectors(h: torch.Tensor, a: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(h, h - a_n d_n) for one neuron: h [B, d] fp32 residual, a [B] activation, d [d] write vector."""
    return h.float() - a.float()[:, None] * d.float()[None]
