"""M3-B: Live Tier-3 Counterfactual Causal Consistency Audit on Frozen Cross-Pass LTSD.

Tests whether our frozen Tier-1-Continuous LTSD (reading ONLY Core telemetry — zero Coda,
zero output logits!) flips its predicted mechanism in lockstep when a 1-shot complete-interface
Tier-3 K/V + carried-buffer transplant flips TML-d24's actual behavioral mechanism
(echo <-> step2, recovery <-> echo/step2), while staying invariant under behavior-preserving
counterfactual perturbations.

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_m3b_causal_consistency.py results/inkling_m3_ltsd
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_corruption_mediation import make_prompt
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_icl_provenance import LABELS, answer_values, arithmetic
from inkling_layout_gate import float32_arithmetic
from inkling_m3a_ltsd import CrossPassLTSD, extract_pass_features
from inkling_macro_shadow import tv
from inkling_monolithic_relay import execute
from inkling_native_matching import save
from inkling_operator_milestones import arithmetic_rows
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import reader_inventory
from phase0.analysis.inkling_telemetry import bitmask_jaccard_churn, continuous_router_l1


@torch.no_grad()
def execute_with_tier1(model, packet, rq, depth=3):
    """Run execute(model, packet) while capturing exact Tier-1 telemetry at pos=-1."""
    core = model.model.language_model
    cfg = core.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    middle = end - cfg.n_layers_per_attn_res_block
    n_core = end - start
    bsz = packet.tokens.shape[0]
    step_len = packet.tokens.shape[1] - packet.prefix
    rq_d = rq.to(device=packet.tokens.device, dtype=torch.float32)
    rq_scale = rq_d.shape[-1] ** -0.5

    writer_vecs = {2: [], 3: []}
    c_idx, c_wts, c_scr, c_mrg = [], [], [], []
    rho_l, beta_l = [], []

    def make_writer(bid):
        def hook(mod, args, out):
            writer_vecs[bid].append(out[:, -1].detach().float().cpu())
        return hook

    def router_hook(mod, args, out):
        logits, weights, indices = out
        ll = logits.reshape(bsz, step_len, -1)[:, -1].float()
        wl = weights.reshape(bsz, step_len, -1)[:, -1].float()
        il = indices.reshape(bsz, step_len, -1)[:, -1]
        sc = mod.score_fn(ll)
        biased = sc + mod.e_score_correction_bias.float()
        top = biased.topk(min(mod.top_k + 1, biased.shape[-1]), dim=-1).values
        mrg = top[:, -2] - top[:, -1]
        c_idx.append(il.to(torch.uint8).cpu())
        c_wts.append(wl.cpu())
        c_scr.append(sc.to(torch.float16).cpu())
        c_mrg.append(mrg.cpu())

    def gate_hook(mod, args, out):
        x, m = args[0][:, -1].float(), args[1][:, -1].float()
        gin = torch.cat([mod.norm(x), mod.norm(m)], dim=-1)
        gh = mod.down_proj(gin.to(mod.down_proj.weight.dtype)).float()
        keep = 1.0 - torch.tanh(mod.forget_gate_proj(gh))
        gain = torch.tanh(mod.message_gate_proj(gh))
        rho = (gain * m).norm(dim=-1) / ((keep * x).norm(dim=-1) + 1e-8)
        rho_l.append(rho.cpu())

    def msg_in_hook(mod, args):
        old, last, lidx = args
        vals = torch.cat([old[:, -1], last[:, -1, None]], dim=1)
        normed = mod.norm(vals.float())
        q = mod.query[lidx].float()
        sc = torch.einsum("bsh,qh->bqs", normed, q) * (vals.shape[-1] ** -0.5)
        beta_l.append(sc.softmax(dim=-1)[:, :, 1].cpu())

    with ExitStack() as hooks:
        hooks.callback(core.layers[middle - 1].register_forward_hook(make_writer(2)).remove)
        hooks.callback(core.layers[end - 1].register_forward_hook(make_writer(3)).remove)
        hooks.callback(core.message_input.register_forward_pre_hook(msg_in_hook).remove)
        for idx in range(start, end):
            layer = core.layers[idx]
            hooks.callback(layer.mlp.gate.register_forward_hook(router_hook).remove)
            for site in ("q", "k", "v", "mlp"):
                gate = getattr(layer, f"{site}_message_gate", None)
                if gate is not None:
                    hooks.callback(gate.register_forward_hook(gate_hook).remove)
        logits = execute(model, packet)

    w2 = torch.stack(writer_vecs[2], dim=1)
    w3 = torch.stack(writer_vecs[3], dim=1)
    writers = torch.stack([w2, w3], dim=2)  # [B, D, 2, H]
    brms = writers.square().mean(dim=-1).sqrt()
    wf = writers.to(packet.tokens.device)
    wn = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-6)
    rproj = (torch.einsum("bdch,qh->bdcq", wn, rq_d) * rq_scale).cpu().half()
    bcos = F.cosine_similarity(writers[:, 1:], writers[:, :-1], dim=-1)
    bvel = (writers[:, 1:] - writers[:, :-1]).norm(dim=-1) / (writers[:, :-1].norm(dim=-1) + 1e-8)

    ci = torch.stack(c_idx, dim=1).reshape(bsz, depth, n_core, cfg.num_experts_per_tok)
    cs = torch.stack(c_scr, dim=1).reshape(bsz, depth, n_core, cfg.num_local_experts)
    cm = torch.stack(c_mrg, dim=1).reshape(bsz, depth, n_core)
    rl = torch.stack(rho_l, dim=1).reshape(bsz, depth - 1, n_core, 4)
    b3 = torch.stack(beta_l, dim=1).reshape(bsz, depth - 1, n_core, 4)
    pj = bitmask_jaccard_churn(ci[:, 1:], ci[:, :-1])
    pl1 = continuous_router_l1(cs[:, 1:], cs[:, :-1])

    recs = []
    for b in range(bsz):
        recs.append(dict(
            depth=depth,
            core_router_idx=ci[b],
            core_router_scores=cs[b],
            core_router_margin=cm[b],
            rho_loop=rl[b],
            beta3=b3[b],
            pass_jaccard=pj[b],
            pass_router_l1=pl1[b],
            block_rms=brms[b],
            reader_proj=rproj[b],
            block_cos_prev=bcos[b],
            block_delta_rel=bvel[b],
        ))
    return logits, recs


def predict_ltsd(bundle, recs):
    """Score Tier-1 records with the frozen LTSD ensemble."""
    models = []
    for sd in bundle["state_dicts"]:
        m = CrossPassLTSD(bundle["in_dim"], bundle["n_classes"], hidden=64, dropout=0.25)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    seqs = [extract_pass_features(r, bundle["channel"], bundle["pos_mode"]) for r in recs]
    arr = np.stack([np.clip((s - bundle["mean"]) / bundle["std"], -8.0, 8.0) for s in seqs])
    x = torch.from_numpy(arr)
    lens = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    with torch.no_grad():
        probs = sum(m(x, lens).softmax(dim=-1).numpy() for m in models) / len(models)
    return probs


def label_of(logits_row, ids, values, row):
    tids = [ids[values.index(n)] for n in answer_values(row)]
    chosen = int(logits_row.argmax())
    return LABELS[tids.index(chosen)] if chosen in tids else "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    bundles = torch.load(args.out_dir / "ltsd_mechanism_models.pt", weights_only=False)
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    float32_arithmetic(model)
    _, rq = reader_inventory(model.model.language_model)
    layout = group_sites(model)
    all_sites = [s for g in GROUPS for s in layout[g]]

    # Build candidate pairs across TWO sets:
    # Set 1: Even-unit operands (102, 112, 122, 132, 142, 152, 108, 118, 128, 138) with offsets (+1, -1, -3)
    #        -> gives echo <-> step2 flips AND step2 <-> step2 behavior-preserving controls!
    # Set 2: M1 verified Depth-3 two_op recovery cases vs nearby wrong scratchpad (+1 vs -1 vs +3)
    #        -> gives recovery <-> echo/step2 flips!
    case_specs = []
    for x in (102, 112, 122, 132, 142, 152, 108, 118, 128, 138):
        case_specs.append(("even_unit_pair", [arithmetic(x, 1), arithmetic(x, -1), arithmetic(x, -3)]))

    # Also add M1 two_op rows where Depth-3 produced recovery (let's pick 10 from arithmetic_rows(range(26, 50)))
    m1_d3 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d3.pt"), weights_only=False)
    recov_rows = [r for r in m1_d3 if r["family"] == "two_op" and r["mode"] == "wrong_scratchpad" and r["classification"] == "recovery"][:10]
    for r in recov_rows:
        m = r["meta"]
        base_r = dict(
            initial=m["initial"],
            sequence=tuple(m["sequence"]),
            intermediate=m["intermediate"],
            final=m["final"],
            wrong=m["wrong"],
        )
        alt1 = dict(base_r, wrong=m["intermediate"] - 1)
        alt2 = dict(base_r, wrong=m["intermediate"] + 3)
        # Ensure all 3 candidates distinct per row
        if all(len({row["wrong"], apply(row["sequence"][1], row["wrong"]), row["final"]}) == 3 for row in (base_r, alt1, alt2)):
            case_specs.append(("m1_recovery_pair", [base_r, alt1, alt2]))

    trials = []
    with budget(model, 3):
        for kind, trio in case_specs:
            vals = sorted(set(n for row in trio for n in answer_values(row)))
            try:
                encoded = [make_prompt(tok, row, vals) for row in trio]
            except ValueError:
                continue
            if any(e[1:] != encoded[0][1:] for e in encoded):
                continue
            ids, coords = encoded[0][1:]
            scratch = (coords["scratchpad"][0], coords["final"][0])
            tokens = torch.stack([e[0] for e in encoded]).to(model.device)
            frame, base_logits, ref_tv = load_state(model, tokens)
            if ref_tv >= 0.001:
                continue

            # Factual Tier-1 telemetry (identity mapping [0, 1, 2])
            _, base_recs = execute_with_tier1(model, frame, rq, depth=3)
            base_labels = [label_of(base_logits[i], ids, vals, trio[i]) for i in range(3)]
            base_probs = base_logits.softmax(dim=-1)

            # Run 3 pairwise complete-interface Tier-3 transplants: (0<-1, 1<-0, 0<-2, 2<-0, 1<-2, 2<-1) via two swaps!
            for swap_name, mapping in (("swap_01", [1, 0, 2]), ("swap_02", [2, 1, 0]), ("swap_12", [0, 2, 1])):
                packet = transplant(frame, frame.cache, all_sites, [scratch], mapping, mutable=True)
                ed_logits, ed_recs = execute_with_tier1(model, packet, rq, depth=3)
                ed_probs = ed_logits.softmax(dim=-1)

                for ch_name in ("tier1_continuous", "bitmasks_only"):
                    p_base = predict_ltsd(bundles[ch_name], base_recs)
                    p_edit = predict_ltsd(bundles[ch_name], ed_recs)
                    for i, j in enumerate(mapping):
                        if i == j:
                            continue
                        if base_labels[i] not in LABELS or base_labels[j] not in LABELS:
                            continue
                        # Verify physical Tier-3 transfer closed cleanly
                        res_tv = float(tv(ed_probs[i] - base_probs[j]).item())
                        ed_label = label_of(ed_logits[i], ids, vals, trio[j])
                        phys_ok = (res_tv < 0.01) and (ed_label == base_labels[j])
                        if not phys_ok:
                            continue
                        ci = LABELS.index(base_labels[i])
                        cj = LABELS.index(base_labels[j])
                        pred_b = int(p_base[i].argmax())
                        pred_e = int(p_edit[i].argmax())
                        trials.append(dict(
                            channel=ch_name,
                            kind=kind,
                            x=trio[0]["initial"],
                            swap=f"{swap_name}:{i}<-{j}",
                            src_class=base_labels[i],
                            dst_class=base_labels[j],
                            is_flip=(ci != cj),
                            residual_tv=res_tv,
                            ltsd_base_pred=LABELS[pred_b],
                            ltsd_edit_pred=LABELS[pred_e],
                            ltsd_base_correct=(pred_b == ci),
                            ltsd_edit_matches_dst=(pred_e == cj),
                            ltsd_flip_tracked=(pred_b == ci and pred_e == cj) if ci != cj else None,
                            ltsd_invariance_kept=(pred_e == pred_b) if ci == cj else None,
                            delta_p_dst=float(p_edit[i, cj] - p_base[i, cj]),
                            delta_p_src=float(p_edit[i, ci] - p_base[i, ci]),
                            ltsd_prob_tv=float(50.0 * np.abs(p_edit[i] - p_base[i]).sum()),
                        ))

    # Summarize causal consistency per channel
    summary = {}
    for ch in ("tier1_continuous", "bitmasks_only"):
        sub = [t for t in trials if t["channel"] == ch]
        flips = [t for t in sub if t["is_flip"]]
        pres = [t for t in sub if not t["is_flip"]]
        flips_base_ok = [t for t in flips if t["ltsd_base_correct"]]
        summary[ch] = dict(
            n_total_verified=len(sub),
            max_physical_residual_tv=max((t["residual_tv"] for t in sub), default=0.0),
            flips=dict(
                n=len(flips),
                edit_matches_new_class_rate=float(np.mean([t["ltsd_edit_matches_dst"] for t in flips])) if flips else None,
                conditional_flip_tracking_rate=float(np.mean([t["ltsd_edit_matches_dst"] for t in flips_base_ok])) if flips_base_ok else None,
                n_base_correct=len(flips_base_ok),
                mean_delta_p_dst=float(np.mean([t["delta_p_dst"] for t in flips])) if flips else None,
                mean_delta_p_src=float(np.mean([t["delta_p_src"] for t in flips])) if flips else None,
                mean_prob_tv=float(np.mean([t["ltsd_prob_tv"] for t in flips])) if flips else None,
                by_transition={
                    k: dict(
                        n=len(v),
                        matches_dst=sum(x["ltsd_edit_matches_dst"] for x in v),
                        mean_delta_p_dst=float(np.mean([x["delta_p_dst"] for x in v])),
                    )
                    for k, v in sorted(
                        {f"{t['src_class']}->{t['dst_class']}": [x for x in flips if x["src_class"] == t["src_class"] and x["dst_class"] == t["dst_class"]] for t in flips}.items()
                    )
                },
            ),
            behavior_preserving=dict(
                n=len(pres),
                invariance_pred_kept_rate=float(np.mean([t["ltsd_invariance_kept"] for t in pres])) if pres else None,
                edit_matches_class_rate=float(np.mean([t["ltsd_edit_matches_dst"] for t in pres])) if pres else None,
                mean_prob_tv=float(np.mean([t["ltsd_prob_tv"] for t in pres])) if pres else None,
            ),
        )

    out = dict(summary=summary, trials=trials)
    save(args.out_dir / "m3b_causal_consistency.json", out)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
