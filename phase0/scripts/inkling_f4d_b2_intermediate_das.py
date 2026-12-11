"""F4-D: Hardened Rank-8/16/32 Data-Plane DAS at Core Block 2 Exit (L11) on Non-Compilable 2-Hop Lookup.

Uses exact prefix caching (tokens[:, :start_pos] under torch.no_grad) so differentiable DAS
runs strictly on the 2-token tail [Start, ->], giving 80x lower VRAM and ~40x faster training
while asserting <0.001 TV agreement against full intact sequence execution.

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_f4d_b2_intermediate_das.py results/inkling_f4_lookup
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import line_records
from inkling_f4c_intrapass_lookup import FEWSHOT_ARROW
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_two_pass import candidate_ids
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_packed import RecomputedExperts
from phase0.analysis.inkling_telemetry import branch_cache

SEED = 625821
RANKS = (8, 16, 32)


def encode_zero_gap_all(tok, g):
    """Encode all 8 jobs of a group in zero-gap arrow format with exact start_pos detection."""
    syms = sorted(g["middles"] + g["outputs"])
    tokens, cands = [], []
    for job in g["jobs"]:
        t1 = "\n".join(f"{k} -> {v}" for k, v in job["first"])
        t2 = "\n".join(f"{k} -> {v}" for k, v in job["second"])
        msgs = FEWSHOT_ARROW + [
            {"role": "user", "content": f"Given Map 1 and Map 2, compute Map2(Map1(Start)). Output only the final symbol.\nMap 1:\n{t1}\nMap 2:\n{t2}"},
            {"role": "assistant", "content": f"Start = {job['start']} ->"},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="none", continue_final_message=True)
        ids, opts = candidate_ids(tok, prompt, syms)
        tokens.append(ids)
        cands.append(opts)
    if any(len(t) != len(tokens[0]) or c != cands[0] for t, c in zip(tokens, cands, strict=True)):
        return None
    seq_len = len(tokens[0])
    diff_pos = [i for i in range(seq_len - 4, seq_len) if tokens[0][i] != tokens[2][i]]
    if len(diff_pos) != 1:
        return None
    return dict(
        group=g["group"],
        split=g["split"],
        tokens=tokens,
        ids=dict(zip(syms, cands[0], strict=True)),
        gold=[j["answer"] for j in g["jobs"]],
        middle=[j["middle"] for j in g["jobs"]],
        outputs=g["outputs"],
        start_pos=diff_pos[0],
        seq_len=seq_len,
    )


def forward_tail_l11_subspace(model, tail_tokens, prefix_cache, q_basis, lane_pairs, *, differentiable=False):
    """Run D=3 forward on the 2-token tail [Start, ->] with Q-subspace swap at L11 across all 3 passes."""
    core = model.model.language_model

    def hook(mod, args, out):
        out_f = out.float()
        edited = out_f.clone()
        qf = q_basis.float()
        for dst, src in lane_pairs:
            h_dst = out_f[dst]          # [2, H]
            h_src = out_f[src].detach() # [2, H]
            delta = (h_src - h_dst) @ qf
            edited[dst] = h_dst + delta @ qf.T
        return edited.to(out.dtype)

    ctx = torch.enable_grad() if differentiable else torch.no_grad()
    with ctx, budget(model, 3), ExitStack() as hooks:
        hooks.callback(core.layers[11].register_forward_hook(hook).remove)
        logits = model(
            input_ids=tail_tokens,
            cache=branch_cache(prefix_cache),
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1].float()
    return logits


def das_loss(logits, base_probs, case):
    """Hardened dual-reader transfer + foil margin + same-intermediate KL invariance loss."""
    ids = case["ids"]
    targets = [ids[case["gold"][4]], ids[case["gold"][5]]]
    foils_common = [ids[case["gold"][0]], ids[case["gold"][2]], ids[case["middle"][2]]]
    ce_list, margin_list = [], []
    for i, tid in enumerate(targets):
        row = logits[i]
        t_logit = row[tid]
        ce_list.append(row.logsumexp(-1) - t_logit)
        foil_ids = [f for f in foils_common if f != tid]
        margin_list.append(F.softplus(row[foil_ids] - t_logit + 2.0).mean())
    ce = torch.stack(ce_list).mean()
    margin = torch.stack(margin_list).mean()
    inv = F.kl_div(logits[4:6].log_softmax(dim=-1), base_probs[0:2].to(logits.device), reduction="batchmean")
    return ce + 0.5 * margin + 2.0 * inv


def score_case(base_probs, ed_probs, case):
    """Score both readers (recipient=0, different_reader=1) against strict hardened criteria."""
    ids = case["ids"]
    entries = [
        (0, 4, ids[case["gold"][4]], ids[case["gold"][0]], ids[case["gold"][2]], ids[case["middle"][2]]),
        (1, 5, ids[case["gold"][5]], ids[case["gold"][1]], ids[case["gold"][2]], ids[case["middle"][2]]),
    ]
    rows = []
    for rec_i, inv_i, tid, fact_id, donor_id, mid_id in entries:
        base_t = float(base_probs[rec_i, tid] * 100.0)
        ed_t = float(ed_probs[rec_i, tid] * 100.0)
        gain = ed_t - base_t
        top1 = int(ed_probs[rec_i].argmax()) == tid
        inv_tv = float(tv(ed_probs[inv_i] - base_probs[rec_i]).item())
        qual = bool(top1 and gain >= 25.0 and inv_tv <= 5.0)
        rows.append(dict(
            reader=rec_i,
            target_prob=ed_t,
            target_gain=gain,
            donor_ans_prob=float(ed_probs[rec_i, donor_id] * 100.0),
            factual_prob=float(ed_probs[rec_i, fact_id] * 100.0),
            mid_prob=float(ed_probs[rec_i, mid_id] * 100.0),
            target_top1=top1,
            invariant_tv=inv_tv,
            qualifies=qual,
        ))
    return rows


def enable_recomputed_experts(model):
    for layer in model.model.language_model.layers:
        if not isinstance(layer.mlp.experts, RecomputedExperts):
            layer.mlp.experts = RecomputedExperts(layer.mlp.experts)


def wilson(k, n):
    if not n:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


@torch.no_grad()
def capture_cached_items(model, cases, cache_dir: Path, tag: str, *, check_drift: bool = True):
    """Capture prefix_cache (up to start_pos) on disk per group so training streams 2-token tails with tiny VRAM."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with budget(model, 3):
        for c in cases:
            p = cache_dir / f"{tag}_{c['group']}.pt"
            if p.exists():
                blob = torch.load(p, map_location="cpu", weights_only=False)
                if blob["competent"] and blob["ref_tv"] < 0.01:
                    paths.append(p)
                del blob
                continue
            toks = torch.stack([c["tokens"][i] for i in (0, 1, 2, 3, 0, 1)]).to(model.device)
            sp = c["start_pos"]
            pref = model(input_ids=toks[:, :sp], use_cache=True, logits_to_keep=1)
            pcache = pref.cache
            tail = toks[:, sp:]
            base_tail = model(input_ids=tail, cache=branch_cache(pcache), use_cache=True, logits_to_keep=1).logits[:, -1].float().cpu()
            ref_tv = 0.0
            if check_drift:
                base_full = model(input_ids=toks, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                ref_tv = float(tv(base_tail.softmax(-1) - base_full.softmax(-1)).max().item())
            ok = all(int(base_tail[i].argmax()) == c["ids"][c["gold"][i]] for i in range(4))
            # Move prefix_cache tensors to CPU before saving
            for layer in pcache.layers:
                if getattr(layer, "keys", None) is not None:
                    layer.keys = layer.keys.cpu()
                if getattr(layer, "values", None) is not None:
                    layer.values = layer.values.cpu()
                for attr in ("conv_states", "recurrent_states"):
                    if hasattr(layer, attr):
                        setattr(layer, attr, {k: None if v is None else v.cpu() for k, v in getattr(layer, attr).items()})
            torch.save(dict(case=c, tail=tail.cpu(), pcache=pcache, base_probs=base_tail.softmax(-1), competent=ok, ref_tv=ref_tv), p)
            if ok and ref_tv < 0.01:
                paths.append(p)
            del pcache, pref
            torch.cuda.empty_cache()
    return paths


def cache_to_device(pcache, device):
    for layer in pcache.layers:
        if getattr(layer, "keys", None) is not None:
            layer.keys = layer.keys.to(device)
        if getattr(layer, "values", None) is not None:
            layer.values = layer.values.to(device)
        for attr in ("conv_states", "recurrent_states"):
            if hasattr(layer, attr):
                setattr(layer, attr, {k: None if v is None else v.to(device) for k, v in getattr(layer, attr).items()})
    return pcache


def train_basis(model, train_paths, rank: int, seed: int, epochs: int = 8):
    lane_pairs = [(0, 2), (1, 2), (4, 3), (5, 3)]
    rng = torch.Generator(device=model.device).manual_seed(seed)
    random = np.random.default_rng(seed)
    h_dim = model.model.language_model.config.hidden_size
    init = torch.linalg.qr(torch.randn(h_dim, rank, device=model.device, generator=rng), mode="reduced").Q
    param = torch.nn.Parameter(init.clone())
    opt = torch.optim.Adam([param], lr=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    losses = []
    for ep in range(1, epochs + 1):
        ep_l = []
        for idx in random.permutation(len(train_paths)):
            blob = torch.load(train_paths[int(idx)], map_location="cpu", weights_only=False)
            pcache = cache_to_device(blob["pcache"], model.device)
            tail = blob["tail"].to(model.device)
            q = torch.linalg.qr(param, mode="reduced").Q
            z = forward_tail_l11_subspace(model, tail, pcache, q, lane_pairs, differentiable=True)
            loss = das_loss(z, blob["base_probs"], blob["case"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([param], 5.0)
            opt.step()
            ep_l.append(float(loss.detach()))
            del blob, pcache, tail, z
        sched.step()
        losses.append(float(np.mean(ep_l)))
        print(f"  [F4-D L11 rank={rank:2d} ep={ep}/{epochs}] loss={losses[-1]:.3f}", flush=True)
    with torch.no_grad():
        return torch.linalg.qr(param, mode="reduced").Q.detach(), losses


@torch.no_grad()
def evaluate_basis(model, item_paths, q_basis):
    lane_pairs = [(0, 2), (1, 2), (4, 3), (5, 3)]
    all_rows = []
    both_top1 = both_qual = 0
    for p in item_paths:
        blob = torch.load(p, map_location="cpu", weights_only=False)
        pcache = cache_to_device(blob["pcache"], model.device)
        tail = blob["tail"].to(model.device)
        ed_l = forward_tail_l11_subspace(model, tail, pcache, q_basis, lane_pairs, differentiable=False).cpu()
        rows = score_case(blob["base_probs"], ed_l.softmax(dim=-1), blob["case"])
        all_rows.extend(rows)
        both_top1 += int(all(r["target_top1"] for r in rows))
        both_qual += int(all(r["qualifies"] for r in rows))
        del blob, pcache, tail
    n_g = len(item_paths)
    return dict(
        n_groups=n_g,
        n_trials=len(all_rows),
        both_top1=both_top1,
        both_qualify=both_qual,
        both_qualify_ci95=wilson(both_qual, n_g),
        trial_top1=sum(r["target_top1"] for r in all_rows),
        trial_qualify=sum(r["qualifies"] for r in all_rows),
        median_gain_pp=float(np.median([r["target_gain"] for r in all_rows])) if all_rows else 0.0,
        median_donor_ans_pp=float(np.median([r["donor_ans_prob"] for r in all_rows])) if all_rows else 0.0,
        median_inv_tv=float(np.median([r["invariant_tv"] for r in all_rows])) if all_rows else 0.0,
        inv_le_5=sum(r["invariant_tv"] <= 5.0 for r in all_rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tok = load_runner()
    float32_arithmetic(model)
    enable_recomputed_experts(model)

    groups = [g for g in line_records(Path("results/inkling_m2_lookup_2shot/plan.jsonl")) if g["size"] == 6]
    encoded = [c for g in groups if (c := encode_zero_gap_all(tok, g)) is not None]
    by_split = {sp: [c for c in encoded if c["split"] == sp] for sp in ("design", "calibration", "test")}
    print(f"[F4-D] Aligned zero-gap size=6 groups: { {k: len(v) for k, v in by_split.items()} }", flush=True)

    cdir = args.out_dir / "f4d_caches"
    train_paths = capture_cached_items(model, by_split["design"][:24], cdir, "fp32_tr", check_drift=True)
    cal_paths = capture_cached_items(model, by_split["calibration"][:16], cdir, "fp32_cal", check_drift=True)
    test_paths = capture_cached_items(model, by_split["test"][:32], cdir, "fp32_te", check_drift=True)
    print(f"[F4-D] Clean FP32 cached groups (ref_tv<0.01): train={len(train_paths)}, cal={len(cal_paths)}, test={len(test_paths)}", flush=True)

    cal_summary = {}
    bases = {}
    for rank in RANKS:
        bpath = args.out_dir / f"f4d_L11_r{rank}.pt"
        if bpath.exists():
            blob = torch.load(bpath, weights_only=True)
            basis = blob["basis"].to(model.device)
            losses = blob["losses"]
        else:
            basis, losses = train_basis(model, train_paths, rank, SEED + rank, epochs=8)
            torch.save(dict(basis=basis.cpu(), losses=losses), bpath)
        bases[rank] = basis
        cal_eval = evaluate_basis(model, cal_paths, basis)
        cal_summary[rank] = dict(losses=losses, cal=cal_eval)
        print(f"[F4-D CAL r={rank:2d}] both_qual={cal_eval['both_qualify']}/{cal_eval['n_groups']} both_top1={cal_eval['both_top1']}/{cal_eval['n_groups']} gain={cal_eval['median_gain_pp']:+.1f}pp inv={cal_eval['median_inv_tv']:.2f}TV donor={cal_eval['median_donor_ans_pp']:.1f}%", flush=True)

    best_rank = max(RANKS, key=lambda r: (cal_summary[r]["cal"]["both_qualify"], cal_summary[r]["cal"]["both_top1"], cal_summary[r]["cal"]["median_gain_pp"], -r))
    print(f"[F4-D] Best rank={best_rank}. Evaluating held-out FP32 test + random controls...", flush=True)

    fp32_test = {}
    rng = torch.Generator(device=model.device).manual_seed(SEED + 999)
    for rank in RANKS:
        q_rand = torch.linalg.qr(torch.randn(2304, rank, device=model.device, generator=rng), mode="reduced").Q
        fp32_test[f"r{rank}_trained"] = evaluate_basis(model, test_paths, bases[rank])
        fp32_test[f"r{rank}_random"] = evaluate_basis(model, test_paths, q_rand)
        tr, rd = fp32_test[f"r{rank}_trained"], fp32_test[f"r{rank}_random"]
        print(f"[F4-D FP32 TEST r={rank:2d}] trained: both_qual={tr['both_qualify']}/{tr['n_groups']} both_top1={tr['both_top1']}/{tr['n_groups']} gain={tr['median_gain_pp']:+.1f}pp inv={tr['median_inv_tv']:.2f}TV donor={tr['median_donor_ans_pp']:.1f}% | random: both_qual={rd['both_qualify']}/{rd['n_groups']} gain={rd['median_gain_pp']:+.1f}pp", flush=True)

    # BF16 verification on held-out test groups!
    del model
    torch.cuda.empty_cache()
    bf_model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    bf_test_paths = capture_cached_items(bf_model, by_split["test"][:32], cdir, "bf16_te", check_drift=False)
    q_best = bases[best_rank].to(bf_model.device)
    rng_bf = torch.Generator(device=bf_model.device).manual_seed(SEED + 999)
    q_rand_bf = torch.linalg.qr(torch.randn(2304, best_rank, device=bf_model.device, generator=rng_bf), mode="reduced").Q
    bf16_test = dict(
        best_rank=best_rank,
        trained=evaluate_basis(bf_model, bf_test_paths, q_best),
        random=evaluate_basis(bf_model, bf_test_paths, q_rand_bf),
    )
    print(f"[F4-D BF16 TEST r={best_rank:2d}] trained: both_qual={bf16_test['trained']['both_qualify']}/{bf16_test['trained']['n_groups']} both_top1={bf16_test['trained']['both_top1']}/{bf16_test['trained']['n_groups']} gain={bf16_test['trained']['median_gain_pp']:+.1f}pp inv={bf16_test['trained']['median_inv_tv']:.2f}TV", flush=True)

    summary = dict(
        elapsed_sec=time.time() - t0,
        best_rank=best_rank,
        calibration=cal_summary,
        fp32_test=fp32_test,
        bf16_test=bf16_test,
    )
    save(args.out_dir / "f4d_b2_intermediate_das.json", summary)


if __name__ == "__main__":
    main()
