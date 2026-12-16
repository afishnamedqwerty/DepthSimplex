"""Paired native cache interchange for two 32-layer base models. Run from loop/."""

import argparse
import copy
import importlib
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer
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


def design(tok, plan):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    prefix = []
    queries = []
    for r in plan["rows"]:
        s = r["question"] + f" After the first operation, the number is {r['written']}."
        prefix.append(enc(s))
        suffix = []
        for reader in plan["readers"]:
            text = s + " " + reader
            t = enc(text)
            assert t[: len(prefix[-1])] == prefix[-1]
            candidates = []
            for value in plan["values"]:
                seq = enc(text + " " + str(value))
                assert seq[:-1] == t
                candidates.append(seq[-1])
            suffix.append((t[len(prefix[-1]) :], candidates))
        queries.append(suffix)
    assert all(q == queries[0] for q in queries)
    assert queries[0][0][1] == queries[0][1][1] and len(set(candidates)) == len(candidates)
    return prefix, [q[0] for q in queries[0]], candidates


def fork(parent, order, mask):
    # A fresh dynamic cache for each read avoids mutation and layer aliasing.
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
    folder, module, cls, revision = CONFIG[name]
    repo = Path("scratch") / folder
    weights = (
        Path("scratch/loom_xet")
        if name == "loom" and Path("scratch/loom_xet/model.safetensors").exists()
        else repo
    )
    for path, file in [(repo, "config.json"), (repo, module + ".py"), (weights, "model.safetensors")]:
        assert (path / ".cache/huggingface/download" / (file + ".metadata")).read_text().splitlines()[
            0
        ] == revision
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
    assert len(model.model.layers) == 32
    plan = json.loads(Path("results/inkling_p5_coda/design.json").read_text())
    prefix, suffix, ids = design(Tokenizer.from_file(str(repo / "tokenizer.json")), plan)
    batch = len(prefix)
    order = [i ^ 1 for i in range(batch)]
    tokens = torch.tensor(prefix, device="cuda")
    questions = [torch.tensor(t, device="cuda")[None, :].expand(batch, -1) for t in suffix]

    def prefill():
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values

    parent = prefill()
    assert hasattr(parent, "loom_m") == (name == "loom")

    def query(p, mask):
        return torch.stack(
            [
                model(input_ids=q, use_cache=True, past_key_values=fork(p, order, mask), logits_to_keep=1)
                .logits[:, -1]
                .float()
                .softmax(-1)
                for q in questions
            ]
        )

    base = query(parent, 0)

    def tv(x):
        return x.abs().sum(-1) * 50

    direct = torch.stack(
        [
            model(input_ids=torch.cat([tokens, q], 1), use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .softmax(-1)
            for q in questions
        ]
    )
    parity = tv(base - direct)
    donor = base[:, order]
    result = dict(
        name=name,
        revision=revision,
        edges=EDGES,
        prefix=prefix,
        suffix=suffix,
        ids=ids,
        parity=parity.tolist(),
        runs={},
    )

    def measure(label, p):
        result["runs"][label] = dict(
            top=p.argmax(-1).tolist(),
            mass=p[:, :, ids].sum(-1).tolist(),
            effect=tv(p - base).tolist(),
            omitted=tv(p - donor).tolist(),
            dot=((p - base) * (donor - base)).sum(-1).tolist(),
            energy=(donor - base).square().sum(-1).tolist(),
        )

    full = 63 if name == "loom" else 31
    for mask in range(full + 1):
        measure(str(mask), query(parent, mask))
    # The layer-16 intervention regenerates all downstream caches. Loom has a
    # vector and a matrix. mHC has four streams and no independent matrix.
    for part in ["vector", "matrix", "both"] if name == "loom" else ["stream0", "rest", "all"]:

        def change(_, args, out):
            if name == "loom":
                x, m = out
                return (x if part == "matrix" else x[order], m if part == "vector" else m[order])
            changed = out.clone()
            span = {"stream0": slice(0, 1), "rest": slice(1, None), "all": slice(None)}[part]
            changed[:, :, span] = out[order, :, span]
            return changed

        handle = model.model.layers[15].register_forward_hook(change)
        try:
            produced = prefill()
        finally:
            handle.remove()
        measure(part, query(produced, 0))
        # Restore every descendant K/V layer and any shifted matrix history.
        restored = copy.copy(produced)
        restored.layers = produced.layers[:16] + parent.layers[16:]
        if name == "loom":
            restored.loom_m = parent.loom_m
        measure(part + "_restored", query(restored, 0))
    result["parent_drift"] = float(tv(query(parent, 0) - base).max())
    r = result["runs"]

    def mean(x):
        return torch.tensor(x).mean(-1).tolist()

    result["summary"] = dict(
        max_parity=float(parity.max()),
        full_closure=float(torch.tensor(r[str(full)]["omitted"]).max()),
        mass=mean(r["0"]["mass"]),
        effects={
            m: mean(r[m]["effect"]) for m in r if not m.isdigit() or int(m) in (1, 2, 4, 8, 16, 31, 32, 63)
        },
        correct=[
            sum(
                t == ids[plan["values"].index(row[key])]
                for t, row in zip(r["0"]["top"][j], plan["rows"], strict=True)
            )
            for j, key in enumerate(["application", "alternate"])
        ],
    )
    Path(f"../docs/p5_{name}.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    print(name, result["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=CONFIG)
    run(ap.parse_args().model)
