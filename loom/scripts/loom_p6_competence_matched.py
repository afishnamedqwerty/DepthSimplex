"""P6-D: Competence-matched cross-architecture replication (LoomPythia-2.8B vs mHC-Pythia-2.8B).

Fixes every limitation identified in P5:
  1. Uses a register-binding + transformation task (Alpha/Beta/Gamma with 3 readers:
     R_copy_beta, R_plus1_beta, and off-target invariance control R_copy_alpha) where
     BOTH 2.8B base models pass the competence check.
  2. Tests ALL 4 individual mHC streams (stream0..3), 2-stream pairs, and equal-dimensional
     random orthogonal subspace controls so Loom Vector vs Matrix is compared fairly against
     dimensionality/energy partitions.
  3. Measures clean donor-target argmax recovery, omission TV, and off-target Alpha leakage
     across Layers 8, 15, and 23 plus all 5 K/V depth bands.
"""

import argparse
import copy
import importlib
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig
from transformers.cache_utils import DynamicCache

CONFIG = {
    "loom": (
        "LoomPythia-2.8B",
        "modeling_loompythia",
        "LoomPythiaForCausalLM",
        "be28d5dc2f8754bca698e0685fb560b4b07bd53d",
    ),
    "mhc": (
        "mHC-Pythia-2.8B",
        "modeling_pythia_mhc",
        "PythiaMHCForCausalLM",
        "bdb878125bc78db18a493fa2552c8e5575511d4d",
    ),
}
EDGES = (0, 8, 14, 20, 26, 32)


def build_cases():
    # 16 pairs (32 directions): same Alpha & Gamma within each pair, distinct Beta (2-digit integers).
    rows = []
    alphas = [14, 23, 31, 42, 53, 61, 72, 84, 17, 26, 35, 44, 57, 63, 74, 82]
    gammas = [81, 73, 64, 52, 46, 38, 29, 19, 85, 76, 68, 54, 41, 33, 25, 16]
    beta_pairs = [
        (21, 58), (34, 67), (18, 49), (27, 71),
        (15, 62), (28, 75), (36, 83), (12, 55),
        (24, 69), (32, 78), (19, 47), (22, 65),
        (37, 86), (13, 51), (25, 77), (39, 88),
    ]
    for p_idx, (a, g, (b0, b1)) in enumerate(zip(alphas, gammas, beta_pairs, strict=True)):
        for side, b in enumerate((b0, b1)):
            rows.append(
                dict(
                    pair=p_idx,
                    side=side,
                    alpha=a,
                    beta=b,
                    gamma=g,
                    copy_beta=b,
                    plus1_beta=b + 1,
                    copy_alpha=a,
                    prefix_text=f"Register values: Alpha = {a}, Beta = {b}, Gamma = {g}.",
                )
            )
    return rows


READERS = (
    ("copy_beta", " Question: What is Beta? Answer: Beta ="),
    ("plus1_beta", " Question: What is Beta plus 1? Answer: Beta + 1 ="),
    ("copy_alpha", " Question: What is Alpha? Answer: Alpha ="),
)


def encode_design(tok, rows):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    values = sorted({r[k] for r in rows for k in ("alpha", "beta", "gamma", "plus1_beta")})
    prefixes = []
    suffixes = [[] for _ in READERS]
    cand_ids = None
    for r in rows:
        p_ids = enc(r["prefix_text"])
        prefixes.append(p_ids)
        for rk, (_, rtext) in enumerate(READERS):
            full = enc(r["prefix_text"] + rtext)
            assert full[: len(p_ids)] == p_ids
            suffixes[rk].append(full[len(p_ids) :])
            cids = []
            for v in values:
                seq = enc(r["prefix_text"] + rtext + f" {v}")
                assert seq[:-1] == full, f"Multi-token integer {v}"
                cids.append(seq[-1])
            if cand_ids is None:
                cand_ids = cids
            else:
                assert cids == cand_ids
    assert len(set(map(len, prefixes))) == 1, set(map(len, prefixes))
    for rk in range(len(READERS)):
        assert all(s == suffixes[rk][0] for s in suffixes[rk])
    return prefixes, [s[0] for s in suffixes], values, cand_ids


def fork_cache(parent, order, mask):
    c = DynamicCache()
    for g, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
        for i in range(lo, hi):
            layer = parent.layers[i]
            k, v = layer.keys, layer.values
            c.update(k[order] if mask & (1 << g) else k, v[order] if mask & (1 << g) else v, i)
    if hasattr(parent, "loom_m"):
        c.loom_m = [m[order] if mask & 32 else m for m in parent.loom_m]
        c.loom_pos = parent.loom_pos
    return c


@torch.inference_mode()
def run(name):
    t0 = time.monotonic()
    folder, module, cls, revision = CONFIG[name]
    repo = Path("scratch") / folder
    weights = (
        Path("scratch/loom_xet")
        if name == "loom" and Path("scratch/loom_xet/model.safetensors").exists()
        else repo
    )
    sys.path.insert(0, str(repo.resolve()))
    model_cls = getattr(importlib.import_module(module), cls)
    config = model_cls.config_class.from_pretrained(repo, local_files_only=True)
    model = model_cls.from_pretrained(
        weights,
        config=config,
        generation_config=GenerationConfig.from_model_config(config),
        local_files_only=True,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
    ).eval()

    rows = build_cases()
    tok = Tokenizer.from_file(str(repo / "tokenizer.json"))
    prefixes, suffixes, values, ids = encode_design(tok, rows)
    val_to_tok = {v: tid for v, tid in zip(values, ids)}
    batch = len(prefixes)
    order = [i ^ 1 for i in range(batch)]
    tokens = torch.tensor(prefixes, device="cuda")
    questions = [torch.tensor(s, device="cuda")[None, :].expand(batch, -1) for s in suffixes]

    def prefill():
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values

    def query(p, mask):
        return torch.stack(
            [
                model(input_ids=q, use_cache=True, past_key_values=fork_cache(p, order, mask), logits_to_keep=1)
                .logits[:, -1]
                .float()
                .softmax(-1)
                for q in questions
            ]
        )  # [3, B, V]

    def tv(x):
        return x.abs().sum(-1) * 50.0

    parent = prefill()
    base = query(parent, 0)
    direct = torch.stack(
        [
            model(input_ids=torch.cat([tokens, q], 1), use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .softmax(-1)
            for q in questions
        ]
    )
    max_parity = float(tv(base - direct).max())
    donor = base[:, order]
    assert max_parity < 0.01, f"Parity too high: {max_parity}"

    # Check baseline competence across all 3 readers!
    base_top = base.argmax(-1).tolist()
    base_acc = {}
    base_mass = {}
    for rk, (rname, _) in enumerate(READERS):
        acc = sum(base_top[rk][i] == val_to_tok[rows[i][rname]] for i in range(batch))
        base_acc[rname] = acc
        base_mass[rname] = float(base[rk, :, ids].sum(-1).mean())
    print(f"[{name}] parity={max_parity:.6f} | baseline acc (/{batch}): {base_acc} | mass: {base_mass}", flush=True)

    runs = {}

    def record(label, p):
        eff = tv(p - base)  # [3, B]
        omi = tv(p - donor)
        top = p.argmax(-1).tolist()
        # Measure exact donor-target recovery on copy_beta & plus1_beta, and factual preservation on copy_alpha
        rec_copy = sum(top[0][i] == val_to_tok[rows[order[i]]["copy_beta"]] for i in range(batch))
        rec_plus1 = sum(top[1][i] == val_to_tok[rows[order[i]]["plus1_beta"]] for i in range(batch))
        keep_alpha = sum(top[2][i] == val_to_tok[rows[i]["copy_alpha"]] for i in range(batch))
        runs[label] = dict(
            mean_effect=eff.mean(-1).tolist(),
            mean_omitted=omi.mean(-1).tolist(),
            donor_recovery_copy_beta=rec_copy,
            donor_recovery_plus1_beta=rec_plus1,
            factual_kept_copy_alpha=keep_alpha,
            n_dirs=batch,
        )
        print(
            f"  [{label:26s}] eff={' / '.join(f'{v:5.2f}' for v in runs[label]['mean_effect'])} | "
            f"omi={' / '.join(f'{v:5.2f}' for v in runs[label]['mean_omitted'])} | "
            f"rec_copy={rec_copy:2d}/{batch} rec_+1={rec_plus1:2d}/{batch} keep_A={keep_alpha:2d}/{batch}",
            flush=True,
        )

    # 1. K/V depth bands + full transfer + shifted matrix cache
    record("base", base)
    for g, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
        record(f"kv_{lo}_{hi}", query(parent, 1 << g))
    record("kv_all", query(parent, 31))
    if name == "loom":
        record("shifted_matrix_only", query(parent, 32))
        record("full_state", query(parent, 63))
    else:
        record("full_state", query(parent, 31))

    # 2. Inspect exact Layer-15 state shapes to construct equal-dimensional / equal-energy controls
    probe_shapes = {}

    def shape_hook(_, args, out):
        if name == "loom":
            x, m = out
            probe_shapes["x"] = list(x.shape)
            probe_shapes["m"] = list(m.shape)
        else:
            probe_shapes["out"] = list(out.shape)

    hd = model.model.layers[15].register_forward_hook(shape_hook)
    try:
        _ = prefill()
    finally:
        hd.remove()
    print(f"  Layer-15 output shapes: {probe_shapes}", flush=True)

    # Generate deterministic random orthogonal basis for equal-dimension subspace control
    gen = torch.Generator(device="cuda").manual_seed(2026)

    def run_vertical(layer_idx, part):
        # Pre-generate random subspace projection if needed
        rand_q = None
        if name == "loom" and part in ("matrix_eq_dim_rand", "matrix_eq_energy_rand"):
            m_flat_dim = 1
            for s in probe_shapes["m"][2:]:
                m_flat_dim *= s
            x_dim = probe_shapes["x"][-1]
            # Project onto an orthonormal basis of dimension min(x_dim, m_flat_dim)
            k_dim = min(x_dim, m_flat_dim)
            # Use random coordinate subset of exact size k_dim for fast exact orthogonal projection
            perm = torch.randperm(m_flat_dim, generator=gen, device="cuda")[:k_dim]
            rand_q = perm
        elif name == "mhc" and part in ("rand_quarter", "rand_three_quarters"):
            # Flatten streams*dim = 4*D and select random 1/4 or 3/4 coordinates (exact orthogonal subspace!)
            flat_d = probe_shapes["out"][2] * probe_shapes["out"][3]
            k_dim = flat_d // 4 if part == "rand_quarter" else (3 * flat_d) // 4
            rand_q = torch.randperm(flat_d, generator=gen, device="cuda")[:k_dim]

        def change(_, args, out):
            if name == "loom":
                x, m = out
                if part == "vector":
                    return (x[order], m)
                if part == "matrix":
                    return (x, m[order])
                if part == "both":
                    return (x[order], m[order])
                if part == "matrix_eq_dim_rand":
                    mf = m.reshape(m.shape[0], m.shape[1], -1).clone()
                    mf_ord = m[order].reshape(m.shape[0], m.shape[1], -1)
                    mf[:, :, rand_q] = mf_ord[:, :, rand_q]
                    return (x, mf.reshape_as(m))
                if part == "matrix_eq_energy_rand":
                    # Scale the matrix swap displacement to match vector swap L2 norm!
                    dx_norm = (x[order] - x).flatten(1).norm(dim=1, keepdim=True)
                    dm = (m[order] - m).flatten(1)
                    dm_norm = dm.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    scale = (dx_norm / dm_norm).clamp(max=1.0)
                    m_new = m + (dm * scale).reshape_as(m)
                    return (x, m_new)
                raise ValueError(part)
            else:
                changed = out.clone()
                if part in ("stream0", "stream1", "stream2", "stream3"):
                    s_idx = int(part[-1])
                    changed[:, :, s_idx] = out[order, :, s_idx]
                elif part == "streams_01":
                    changed[:, :, 0:2] = out[order, :, 0:2]
                elif part == "streams_23":
                    changed[:, :, 2:4] = out[order, :, 2:4]
                elif part == "rest_123":
                    changed[:, :, 1:4] = out[order, :, 1:4]
                elif part == "all":
                    changed = out[order].clone()
                elif part in ("rand_quarter", "rand_three_quarters"):
                    f = out.reshape(out.shape[0], out.shape[1], -1).clone()
                    f_ord = out[order].reshape(out.shape[0], out.shape[1], -1)
                    f[:, :, rand_q] = f_ord[:, :, rand_q]
                    changed = f.reshape_as(out)
                else:
                    raise ValueError(part)
                return changed

        h = model.model.layers[layer_idx].register_forward_hook(change)
        try:
            produced = prefill()
        finally:
            h.remove()
        record(f"L{layer_idx}_{part}", query(produced, 0))
        # Restoration check
        restored = copy.copy(produced)
        restored.layers = produced.layers[: layer_idx + 1] + parent.layers[layer_idx + 1 :]
        if name == "loom":
            restored.loom_m = parent.loom_m
        rest_tv = float(tv(query(restored, 0) - base).max())
        runs[f"L{layer_idx}_{part}"]["restore_max_tv"] = rest_tv
        assert rest_tv < 0.01, f"Restore failed for L{layer_idx}_{part}: {rest_tv}"

    if name == "loom":
        for li in (8, 15, 23):
            for part in ("vector", "matrix", "both"):
                run_vertical(li, part)
        run_vertical(15, "matrix_eq_dim_rand")
        run_vertical(15, "matrix_eq_energy_rand")
    else:
        for li in (8, 15, 23):
            for part in ("stream0", "stream1", "stream2", "stream3", "all"):
                run_vertical(li, part)
        for part in ("streams_01", "streams_23", "rest_123", "rand_quarter", "rand_three_quarters"):
            run_vertical(15, part)

    out = dict(
        name=name,
        revision=revision,
        elapsed_seconds=time.monotonic() - t0,
        n_pairs=batch // 2,
        n_dirs=batch,
        readers=[r[0] for r in READERS],
        max_parity=max_parity,
        layer15_shapes=probe_shapes,
        baseline_accuracy=base_acc,
        baseline_mass=base_mass,
        runs=runs,
    )
    out_path = Path(f"../docs/p6_{name}_competence.json")
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"[{name}] P6-D complete in {out['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=CONFIG)
    run(ap.parse_args().model)
