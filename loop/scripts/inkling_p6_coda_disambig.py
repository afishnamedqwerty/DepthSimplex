"""P6-A: Coda Embedding x B1 production x late-Core consumption semantic disambiguation.

Scales the P5 Coda cohort from 8 to 24 operand pairs (48 directions) across 4 diagnostic
regimes and 4 mutually discriminating integer-aligned readers (R_orig, R_copy, R_plus7,
R_minus5), directly testing:
  1. Whether Emb x B1 production concentrates at the single written-number token vs complement.
  2. How Emb x B1 regenerated B4 crosses with late Core (P3 / Core) K/V at consumption.
  3. Whether B4 encodes a literal copy, reusable intermediate, precomputed answer, or mixture.
  4. Whether a 3-head joint linear decoder (written, application, op2) closes P5's 19.04 TV
     probe-null gap.
"""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from inkling_p5_coda import (
    GROUPS,
    MANIFEST,
    ReplayPacket,
    branch_snapshot,
    budget,
    execute,
    float32_arithmetic,
    group_sites,
    integer_slot,
    load_runner,
    load_state,
    modify,
    tv,
)

OUT_DIR = Path("results/inkling_p6_coda")
DOC_OUT = Path("../docs/p6_coda_disambig.json")

READERS = (
    ("orig", "The final integer is"),
    ("copy", "Repeat the number stated after the first operation. The repeated integer is"),
    ("plus7", "Instead, add 7 to the number stated after the first operation. The resulting integer is"),
    ("minus5", "Instead, subtract 5 from the number stated after the first operation. The resulting integer is"),
)


def build_cases():
    # 24 operand pairs (48 directions): 6 pairs per diagnostic cell.
    # All values chosen so written, application, plus7, minus5 stay in single-token 3-digit range [100..650].
    xs = [
        107, 113, 119, 123, 127, 131,
        137, 143, 149, 153, 159, 163,
        167, 171, 177, 183, 187, 193,
        197, 203, 209, 213, 219, 223,
    ]
    kinds = ("same_final", "same_intermediate", "conflict_written", "op2_swap_same_written")
    rows = []
    for n, x in enumerate(xs):
        kind = kinds[n % 4]
        for side in (0, 1):
            a, b, first, second, v = x, 2, "+", "*", 2
            if side == 1:
                if kind == "same_final":
                    # (x + 2) * 2 == (x * 2) + 4: same true final, different written & op2
                    first, second, v = "*", "+", 4
                elif kind == "same_intermediate":
                    # ((x - 2) + 4) * 2: same written & op2 & final, different prompt operands
                    a, b = x - 2, 4
                elif kind == "op2_swap_same_written":
                    # (x + 2) + 9 vs (x + 2) * 2: IDENTICAL written intermediate, different op2 & final
                    second, v = "+", 9
            mid = a + b if first == "+" else a * b
            if kind == "conflict_written":
                # Identical prompt, conflicting written step (-1 vs +3)
                written = mid + (3 if side == 1 else -1)
            else:
                written = mid
            final = mid * v if second == "*" else mid + v
            app = written * v if second == "*" else written + v
            rows.append(
                dict(
                    pair=n,
                    side=side,
                    kind=kind,
                    initial=a,
                    b=b,
                    first=first,
                    second=second,
                    v=v,
                    mid=mid,
                    written=written,
                    final=final,
                    orig=app,
                    copy=written,
                    plus7=written + 7,
                    minus5=written - 5,
                    question=f"Compute ({a} {first} {b}) {second} {v}. Give the final integer only.",
                )
            )
    return rows


def build_design(tok):
    rows = build_cases()
    numbers = sorted({r[k] for r in rows for k in ("mid", "written", "final", "orig", "copy", "plus7", "minus5")})
    prefixes = []
    queries = [[] for _ in READERS]
    positions = []
    for r in rows:
        reasoning = f"After the first operation, the number is {r['written']}."
        for k, (_, reader_text) in enumerate(READERS):
            prompt = tok.apply_chat_template(
                [
                    dict(role="user", content=r["question"]),
                    dict(role="assistant", reasoning_content=reasoning, content=reader_text),
                ],
                tokenize=False,
                continue_final_message=True,
                reasoning_effort="none",
            )
            assert reasoning in prompt
            tokens, ids = integer_slot(tok, prompt, numbers)
            queries[k].append(tokens.tolist())
        q0, q1 = queries[0][-1], queries[1][-1]
        cut = next(i for i, (u, v) in enumerate(zip(q0, q1)) if u != v)
        for k in range(len(READERS)):
            assert queries[k][-1][:cut] == q0[:cut]
        prefixes.append(q0[:cut])
        pos = max(i for i, t in enumerate(q0[:cut]) if t == ids[numbers.index(r["written"])])
        positions.append(pos)
    for k, q in enumerate(queries):
        assert len(set(map(len, q))) == 1, (k, set(map(len, q)))
    assert len(set(map(len, prefixes))) == 1, set(map(len, prefixes))
    assert len(set(positions)) == 1, set(positions)
    return dict(
        rows=rows,
        values=numbers,
        ids=ids,
        tokens=queries,
        cut=len(prefixes[0]),
        source=positions[0],
        readers=[name for name, _ in READERS],
        reader_texts=[text for _, text in READERS],
        model=json.loads(MANIFEST.read_text())["commit"],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def classify_argmax(top_ids, rows, ids, values, reader_name, order):
    """Classify each direction's top-1 prediction into competing semantic ontologies."""
    val_to_tok = {v: tid for v, tid in zip(values, ids)}
    counts = dict(
        donor_target=0,
        donor_literal=0,
        donor_orig=0,
        factual_target=0,
        other=0,
        n_changed_target=0,
        donor_target_on_changed=0,
        donor_literal_on_changed=0,
        donor_orig_on_changed=0,
        factual_on_changed=0,
        other_on_changed=0,
    )
    per_dir = []
    for i, top in enumerate(top_ids):
        r_fac = rows[i]
        r_don = rows[order[i]]
        t_don = val_to_tok[r_don[reader_name]]
        t_fac = val_to_tok[r_fac[reader_name]]
        t_lit = val_to_tok[r_don["written"]]
        t_ori = val_to_tok[r_don["orig"]]
        if top == t_don:
            cls = "donor_target"
        elif top == t_fac:
            cls = "factual_target"
        elif top == t_lit:
            cls = "donor_literal"
        elif top == t_ori:
            cls = "donor_orig"
        else:
            cls = "other"
        counts[cls] += 1
        per_dir.append(cls)
        if t_don != t_fac:
            counts["n_changed_target"] += 1
            key = "factual_on_changed" if cls == "factual_target" else f"{cls}_on_changed"
            counts[key] += 1
    return counts, per_dir


@torch.no_grad()
def run_experiment(model, plan):
    t0 = time.monotonic()
    n_rows = len(plan["rows"])
    order = [i ^ 1 for i in range(n_rows)]
    cut = plan["cut"]
    idx = plan["source"]
    ids = plan["ids"]
    values = plan["values"]
    readers = plan["readers"]
    token_sets = [torch.tensor(q, device=model.device) for q in plan["tokens"]]
    core = model.model.language_model
    layers = core.layers
    layout = group_sites(model)
    sites = [layout[g] for g in GROUPS]
    coda = sites[-1]  # layers 18..23 (0-indexed; layer 19 in 1-indexed = index 18 or 19 — let's check both)

    # Chunk execution in batches of 16 to comfortably fit RTX 3090 VRAM with exact determinism.
    chunk = 16
    assert n_rows % chunk == 0

    def run_chunked_load_state(prefix_all, hook_factory=None):
        """Run load_state across chunks of 16 while preserving pairwise swap indices (pairs stay inside chunks)."""
        caches = []
        max_par = 0.0
        for s in range(0, n_rows, chunk):
            e = s + chunk
            sub_prefix = prefix_all[s:e]
            sub_order = [i ^ 1 for i in range(chunk)]
            with ExitStack() as stack:
                if hook_factory is not None:
                    hook_factory(stack, sub_order)
                pkt, _, par = load_state(model, sub_prefix)
            max_par = max(max_par, float(par))
            caches.append(pkt.cache)
        return caches, max_par

    def query_chunked(caches):
        outs = [[] for _ in readers]
        for c_idx, c in enumerate(caches):
            s = c_idx * chunk
            e = s + chunk
            for k, t_all in enumerate(token_sets):
                p = execute(model, ReplayPacket(t_all[s:e], cut, c)).softmax(-1).cpu()
                outs[k].append(p)
        return torch.stack([torch.cat(chunks, dim=0) for chunks in outs], dim=0)  # [R, N, V]

    def direct_chunked():
        outs = [[] for _ in readers]
        for s in range(0, n_rows, chunk):
            e = s + chunk
            for k, t_all in enumerate(token_sets):
                p = execute(model, t_all[s:e]).softmax(-1).cpu()
                outs[k].append(p)
        return torch.stack([torch.cat(chunks, dim=0) for chunks in outs], dim=0)

    prefix_all = token_sets[0][:, : cut + 1]
    parent_caches, prefix_parity = run_chunked_load_state(prefix_all)
    assert prefix_parity < 0.002, f"Prefix parity too high: {prefix_parity}"

    base = query_chunked(parent_caches)
    direct = direct_chunked()
    lane_parity = tv(base - direct)  # [R, N]
    donor = base[:, order]
    d_vec = donor - base

    print(
        f"Loaded {n_rows} directions (cut={cut}, written_pos={idx}). "
        f"Prefix parity={prefix_parity:.6f}, max query parity={float(lane_parity.max()):.6f}",
        flush=True,
    )

    # Identify qualifying pairs (parity < 0.002 across all 4 readers) and competent pairs
    pair_parity_ok = []
    pair_competent = []
    val_to_tok = {v: tid for v, tid in zip(values, ids)}
    base_top = base.argmax(-1)  # [R, N]
    for p_idx in range(n_rows // 2):
        i0, i1 = 2 * p_idx, 2 * p_idx + 1
        p_ok = float(lane_parity[:, [i0, i1]].max()) < 0.002
        pair_parity_ok.append(p_ok)
        comp = True
        for i in (i0, i1):
            r = plan["rows"][i]
            for rk, rname in enumerate(readers):
                if int(base_top[rk, i]) != val_to_tok[r[rname]]:
                    comp = False
        pair_competent.append(p_ok and comp)

    qual_dirs = [i for i in range(n_rows) if pair_parity_ok[i // 2]]
    comp_dirs = [i for i in range(n_rows) if pair_competent[i // 2]]
    print(
        f"Qualifying parity pairs: {sum(pair_parity_ok)}/{n_rows // 2} ({len(qual_dirs)} dirs); "
        f"4-reader competent pairs: {sum(pair_competent)}/{n_rows // 2} ({len(comp_dirs)} dirs)",
        flush=True,
    )
    for rk, rname in enumerate(readers):
        acc = sum(int(base_top[rk, i]) == val_to_tok[plan["rows"][i][rname]] for i in qual_dirs)
        mass = float(base[rk, qual_dirs][:, ids].sum(-1).mean())
        print(f"  Baseline {rname:6s}: acc={acc}/{len(qual_dirs)}, mean_cand_mass={mass:.4f}", flush=True)

    runs = {}

    def record_run(label, p):
        eff = tv(p - base)  # [R, N]
        omi = tv(p - donor)
        dot = ((p - base) * d_vec).sum(-1)
        nrm = d_vec.square().sum(-1)
        slope = (dot.sum(-1) / nrm.sum(-1).clamp_min(1e-12)).tolist()
        top = p.argmax(-1).tolist()
        onto_all = {}
        onto_qual = {}
        onto_comp = {}
        for rk, rname in enumerate(readers):
            onto_all[rname], _ = classify_argmax(top[rk], plan["rows"], ids, values, rname, order)
            # Filter counts to qual_dirs and comp_dirs
            for tag, subset, dst in [("qual", qual_dirs, onto_qual), ("comp", comp_dirs, onto_comp)]:
                if not subset:
                    dst[rname] = {}
                    continue
                sub_rows = [plan["rows"][i] for i in subset]
                # Map subset indices to local paired order
                sub_map = {orig_i: loc_i for loc_i, orig_i in enumerate(subset)}
                sub_ord = [sub_map[order[orig_i]] for orig_i in subset]
                sub_top = [top[rk][i] for i in subset]
                dst[rname], _ = classify_argmax(sub_top, sub_rows, ids, values, rname, sub_ord)
        runs[label] = dict(
            effect=eff.tolist(),
            omitted=omi.tolist(),
            mean_effect_qual=eff[:, qual_dirs].mean(-1).tolist(),
            mean_omitted_qual=omi[:, qual_dirs].mean(-1).tolist(),
            mean_effect_comp=eff[:, comp_dirs].mean(-1).tolist() if comp_dirs else [],
            mean_omitted_comp=omi[:, comp_dirs].mean(-1).tolist() if comp_dirs else [],
            slope_all=slope,
            ontology_qual=onto_qual,
            ontology_comp=onto_comp,
        )
        e_str = " / ".join(f"{x:.2f}" for x in runs[label]["mean_effect_qual"])
        o_str = " / ".join(f"{x:.2f}" for x in runs[label]["mean_omitted_qual"])
        print(f"  [{label:34s}] eff={e_str} | omi={o_str}", flush=True)
        return p

    def mod_chunked(caches, mask, *, fields=("keys", "values"), span=None, origins=None, selected_coda=None, use_ident=False):
        use_sites = sites if selected_coda is None else sites[:-1] + [selected_coda]
        out = []
        for c_idx, c in enumerate(caches):
            ord_c = list(range(chunk)) if use_ident else [i ^ 1 for i in range(chunk)]
            orig = None if origins is None else origins[c_idx]
            out.append(modify(c, use_sites, ord_c, mask, fields=fields, span=span, origin=orig))
        return out

    # --- 1. Consumption-time baselines & B4 localization ---
    print("\n--- Stage 1: Consumption-Time Interventions ---", flush=True)
    record_run("base", base)
    record_run("full_state", query_chunked(mod_chunked(parent_caches, 63)))
    record_run("all_kv", query_chunked(mod_chunked(parent_caches, 31)))
    record_run("core_only", query_chunked(mod_chunked(parent_caches, 14)))
    record_run("p3_only", query_chunked(mod_chunked(parent_caches, 8)))
    p_b4 = record_run("b4_only", query_chunked(mod_chunked(parent_caches, 16)))
    record_run("p3_plus_b4", query_chunked(mod_chunked(parent_caches, 24)))
    record_run("core_plus_b4", query_chunked(mod_chunked(parent_caches, 30)))
    record_run("b4_values_only", query_chunked(mod_chunked(parent_caches, 16, fields=("values",))))
    record_run("b4_keys_only", query_chunked(mod_chunked(parent_caches, 16, fields=("keys",))))
    record_run("b4_pos_written", query_chunked(mod_chunked(parent_caches, 16, span=slice(idx, idx + 1))))
    record_run("b4_pos_before", query_chunked(mod_chunked(parent_caches, 16, span=slice(0, idx))))
    record_run("b4_pos_tail", query_chunked(mod_chunked(parent_caches, 16, span=slice(idx + 1, cut))))
    for layer_idx in coda:
        record_run(f"b4_layer{layer_idx}_kv", query_chunked(mod_chunked(parent_caches, 16, selected_coda=[layer_idx])))
    record_run("b4_layer19_v", query_chunked(mod_chunked(parent_caches, 16, fields=("values",), selected_coda=[19])))
    record_run("b4_layer18_v", query_chunked(mod_chunked(parent_caches, 16, fields=("values",), selected_coda=[18])))

    # --- 2. Production-time Emb x B1 x Span x Late-Core Consumption ---
    print("\n--- Stage 2: Production-Time Emb x B1 x Span x Consumption ---", flush=True)

    def run_production(label, mask, pos_mode="all", also_donor_core=False, l19_v_only=None):
        def factory(stack, sub_order):
            def change(layer, args):
                x, bank = args[:2]
                if x.shape[1] != cut + 1:
                    return
                bank = bank.clone()
                if pos_mode == "all":
                    sl = slice(0, cut)
                    for j in (0, 1, 2):
                        if mask & (1 << j):
                            bank[:, sl, j] = bank[sub_order, sl, j]
                    if mask & 8:
                        if layer is layers[18]:
                            x = x.clone()
                            x[:, sl] = x[sub_order, sl]
                        else:
                            bank[:, sl, 3] = bank[sub_order, sl, 3]
                elif pos_mode == "written":
                    for j in (0, 1, 2):
                        if mask & (1 << j):
                            bank[:, idx, j] = bank[sub_order, idx, j]
                    if mask & 8:
                        if layer is layers[18]:
                            x = x.clone()
                            x[:, idx] = x[sub_order, idx]
                        else:
                            bank[:, idx, 3] = bank[sub_order, idx, 3]
                elif pos_mode == "complement":
                    # Swap all prefix positions EXCEPT idx
                    keep = [p for p in range(cut) if p != idx]
                    for j in (0, 1, 2):
                        if mask & (1 << j):
                            bank[:, keep, j] = bank[sub_order][:, keep, j]
                    if mask & 8:
                        if layer is layers[18]:
                            x = x.clone()
                            x[:, keep] = x[sub_order][:, keep]
                        else:
                            bank[:, keep, 3] = bank[sub_order][:, keep, 3]
                return (x, bank, *args[2:])

            for layer in layers[18:24]:
                stack.callback(layer.register_forward_pre_hook(change).remove)

        produced_caches, _ = run_chunked_load_state(prefix_all, hook_factory=factory)
        # Verify exact restoration of produced caches back to parent
        restored = query_chunked(mod_chunked(produced_caches, 48, origins=parent_caches, use_ident=True))
        restore_max = float(tv(restored - base).max())
        assert restore_max < 0.002, f"Restoration failed for {label}: {restore_max}"

        # Install ONLY regenerated B4 K/V into parent (or Layer 19 V / Layer 23 KV only)
        if l19_v_only == "l19_v":
            installed = mod_chunked(
                parent_caches, 16, fields=("values",), origins=produced_caches, selected_coda=[19], use_ident=True
            )
        elif l19_v_only == "l23_kv":
            installed = mod_chunked(
                parent_caches, 16, fields=("keys", "values"), origins=produced_caches, selected_coda=[23], use_ident=True
            )
        else:
            installed = mod_chunked(parent_caches, 16, origins=produced_caches, use_ident=True)
        del produced_caches
        torch.cuda.empty_cache()
        p = record_run(label, query_chunked(installed))
        runs[label]["vs_direct_b4_qual"] = tv(p - p_b4)[:, qual_dirs].mean(-1).tolist()
        runs[label]["restore_max"] = restore_max

        if also_donor_core:
            # Cross regenerated B4 with donor Core K/V (mask 14) at consumption
            with_core = mod_chunked(installed, 14)
            p_wc = record_run(label + "__plus_donor_core", query_chunked(with_core))
            runs[label + "__plus_donor_core"]["restore_max"] = restore_max
            del with_core, p_wc
            torch.cuda.empty_cache()
            # Also cross with donor P3 only (mask 8)
            with_p3 = mod_chunked(installed, 8)
            p_wp3 = record_run(label + "__plus_donor_p3", query_chunked(with_p3))
            del with_p3, p_wp3
        del installed
        torch.cuda.empty_cache()

    # Bit layout in bank: 0=Embedding, 1=B1, 2=B2, 3=B3
    run_production("prod_emb", mask=1)
    run_production("prod_emb_l23_kv", mask=1, l19_v_only="l23_kv")
    run_production("prod_b1", mask=2)
    run_production("prod_b2_b3", mask=12)
    run_production("prod_emb_b1", mask=3, also_donor_core=True)
    run_production("prod_emb_b1_written_pos", mask=3, pos_mode="written", also_donor_core=True)
    run_production("prod_emb_b1_complement", mask=3, pos_mode="complement", also_donor_core=True)
    run_production("prod_emb_b1_b3", mask=11, also_donor_core=True)
    run_production("prod_emb_b1_l19_v", mask=3, l19_v_only="l19_v")
    run_production("prod_all_writers", mask=15)

    # --- 3. Multi-Head Joint Linear Probe-Null Perturbation on B4 Values at idx ---
    print("\n--- Stage 3: 3-Head Joint Linear Probe-Null Perturbation ---", flush=True)
    # Gather B4 values at idx across all chunks
    val_chunks = []
    for c in parent_caches:
        vals = [c.layers[i].values[:, :, idx] for i in coda]
        val_chunks.append(torch.cat([v.flatten(1) for v in vals], dim=1).double().cpu())
    V_all = torch.cat(val_chunks, dim=0)  # [N, D_v]
    y_mat = torch.tensor(
        [
            [
                float(r["written"]),
                float(r["orig"]),
                1.0 if r["second"] == "*" else 0.0,
            ]
            for r in plan["rows"]
        ],
        dtype=torch.float64,
    )  # [N, 3]

    # Fit leave-pair-out ridge probes for (1) written-only and (2) 3-head joint (written, orig, op2)
    null_1head = []
    null_3head = []
    r2_folds = {0: [], 1: [], 2: []}
    W1_list, W3_list = [], []
    for i in range(n_rows):
        keep = [j for j in range(n_rows) if j // 2 != i // 2]
        X = V_all[keep] - V_all[keep].mean(0, keepdim=True)
        Y = y_mat[keep] - y_mat[keep].mean(0, keepdim=True)
        gram = X @ X.T
        reg = gram.diag().mean() * 0.01 * torch.eye(len(keep), dtype=torch.float64)
        W = X.T @ torch.linalg.solve(gram + reg, Y)  # [D_v, 3]
        # Track OOF predictions for sanity
        x_te = V_all[i] - V_all[keep].mean(0)
        pred_i = x_te @ W + y_mat[keep].mean(0)
        for h_idx in range(3):
            r2_folds[h_idx].append((float(y_mat[i, h_idx]), float(pred_i[h_idx])))

        diff = V_all[order[i]] - V_all[i]
        # 1-head null (written only)
        w1 = W[:, 0]
        n1 = diff - w1 * ((diff @ w1) / (w1 @ w1))
        null_1head.append(n1)
        W1_list.append(w1)

        # 3-head joint null (orthonormalize columns of W via QR)
        Q, _ = torch.linalg.qr(W, mode="reduced")  # [D_v, 3]
        n3 = diff - Q @ (Q.T @ diff)
        null_3head.append(n3)
        W3_list.append(W)

    null_1 = torch.stack(null_1head, dim=0)
    null_3 = torch.stack(null_3head, dim=0)
    gen = torch.Generator().manual_seed(2026)
    rand_3 = torch.randn(V_all.shape, dtype=torch.float64, generator=gen)
    rand_3 *= null_3.norm(dim=1, keepdim=True) / rand_3.norm(dim=1, keepdim=True)

    def apply_v_delta(delta_all):
        mod_caches = []
        max_readback = 0.0
        for c_idx, c in enumerate(parent_caches):
            s, e = c_idx * chunk, (c_idx + 1) * chunk
            c_new = branch_snapshot(c)
            vals0 = [c.layers[i].values[:, :, idx] for i in coda]
            splits = [v[0].numel() for v in vals0]
            target_v = (V_all[s:e] + delta_all[s:e]).to(vals0[0].device)
            for j, ch_v in zip(coda, target_v.split(splits, dim=1), strict=True):
                c_new.layers[j].values = c.layers[j].values.clone()
                c_new.layers[j].values[:, :, idx] = ch_v.reshape_as(c.layers[j].values[:, :, idx]).to(vals0[0].dtype)
            mod_caches.append(c_new)
            actual = torch.cat([c_new.layers[j].values[:, :, idx].flatten(1) for j in coda], dim=1).double().cpu() - V_all[s:e]
            for loc_i in range(chunk):
                glob_i = s + loc_i
                rb = (actual[loc_i] @ W3_list[glob_i]).abs().max().item()
                max_readback = max(max_readback, rb)
        return mod_caches, max_readback

    c_n1, _ = apply_v_delta(null_1)
    record_run("probe_null_1head_written", query_chunked(c_n1))
    del c_n1
    torch.cuda.empty_cache()
    c_n3, rb_n3 = apply_v_delta(null_3)
    record_run("probe_null_3head_joint", query_chunked(c_n3))
    del c_n3
    torch.cuda.empty_cache()
    c_r3, _ = apply_v_delta(rand_3)
    record_run("probe_random_3head_matched", query_chunked(c_r3))
    del c_r3
    torch.cuda.empty_cache()

    # Compute OOF R^2 of the 3 linear probes on B4 values
    probe_r2 = {}
    for h_idx, h_name in enumerate(("written", "orig", "op2")):
        ys = torch.tensor([a for a, _ in r2_folds[h_idx]])
        ps = torch.tensor([b for _, b in r2_folds[h_idx]])
        r2 = float(1.0 - ((ys - ps).square().sum() / (ys - ys.mean()).square().sum()))
        probe_r2[h_name] = r2

    # Per-kind breakdown for the key interventions (especially op2_swap_same_written & same_final!)
    by_kind = {}
    for kind in ("same_final", "same_intermediate", "conflict_written", "op2_swap_same_written"):
        k_dirs = [i for i in qual_dirs if plan["rows"][i]["kind"] == kind]
        by_kind[kind] = dict(
            n_dirs=len(k_dirs),
            runs={
                lbl: dict(
                    effect=[float(torch.tensor(runs[lbl]["effect"][rk])[k_dirs].mean()) for rk in range(len(readers))],
                    omitted=[float(torch.tensor(runs[lbl]["omitted"][rk])[k_dirs].mean()) for rk in range(len(readers))],
                )
                for lbl in (
                    "b4_only",
                    "core_only",
                    "core_plus_b4",
                    "prod_emb_b1",
                    "prod_emb_b1_written_pos",
                    "prod_emb_b1_complement",
                    "prod_b2_b3",
                    "prod_emb_b1__plus_donor_core",
                    "prod_emb_b1_written_pos__plus_donor_core",
                    "probe_null_3head_joint",
                )
            },
        )

    out = dict(
        n_pairs=n_rows // 2,
        n_dirs=n_rows,
        qualifying_pairs=sum(pair_parity_ok),
        qualifying_dirs=len(qual_dirs),
        competent_pairs=sum(pair_competent),
        competent_dirs=len(comp_dirs),
        readers=readers,
        cut=cut,
        written_pos=idx,
        prefix_parity=prefix_parity,
        max_query_parity=float(lane_parity.max()),
        baseline_accuracy_qual={
            rname: sum(int(base_top[rk, i]) == val_to_tok[plan["rows"][i][rname]] for i in qual_dirs)
            for rk, rname in enumerate(readers)
        },
        baseline_mass_qual={
            rname: float(base[rk, qual_dirs][:, ids].sum(-1).mean()) for rk, rname in enumerate(readers)
        },
        probe_oof_r2=probe_r2,
        probe_null_3head_max_readback=rb_n3,
        elapsed_seconds=time.monotonic() - t0,
        by_kind=by_kind,
        runs=runs,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    DOC_OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"\nP6-A complete in {out['elapsed_seconds']:.1f}s -> {DOC_OUT}", flush=True)
    print(f"Probe OOF R2: {probe_r2}, 3-head null max readback: {rb_n3:.2e}", flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(json.loads(MANIFEST.read_text())["packed_snapshot"])
    plan = build_design(tok)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "design.json").write_text(json.dumps(plan, indent=2))
    model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    with budget(model, 3):
        run_experiment(model, plan)


if __name__ == "__main__":
    main()
