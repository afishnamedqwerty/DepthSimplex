"""Experiment P1: Prospective 6-Criterion Causal Event Reconstruction & Unseen Delayed Continuations on TML-d24.

Directly implements the reviewer's decisive milestone on real TML-d24 (D=3, FP32 exact native replay):
Before observing ANY intervention on a strictly held-out operand cohort, a passive prospective model
ingesting ONLY passive Tier-1 + t>=3 Coda telemetry of (base, donor) predicts simultaneously:
  C1. Position, loop pass & dominant physical reader/route (scratchpad vs wrong-span + P1/P2/P3/Buffer/KV)
  C2. Semantic source & operation ((src_class -> dst_class) + flip vs preserving)
  C3. Signed immediate effect (delta_p_imm & imm_tv)
  C4. Cross-loop transmission route vector (rho_P1, rho_P2, rho_P3, rho_KV_all, rho_Buffer)
  C5. Delayed effect under a PREVIOUSLY UNSEEN multi-token continuation (zero intervention on suffix!)
  C6. Calibrated uncertainty (sigma_imm) & expected single-route omission error (eps_omit TV)

Then independently verifies on TML-d24 GPU:
  - Complete installation (all_sites, mutable=True)
  - Exact restoration (inverse transplant back to base, restore_tv < 0.01)
  - 6 competing physical routes (P1_only, P2_only, P3_only, KV_all, Buffer_only, wrong_span_control)
  - Semantic-coordinate-preserving matched controls (echo->echo, step2->step2)
  - Delayed propagation across Continuation A (calibration template) & Continuation B (100% UNSEEN template)
Scores every criterion individually AND the strict simultaneous 6-of-6 intersection on the common held-out
cohort against Surface/Prompt-Only and Bitmasks-Only baselines.

Run from `loop/` with TRITON_CACHE_DIR=scratch/triton:
    TRITON_CACHE_DIR=scratch/triton .venv/bin/python scripts/inkling_p1_prospective_causal_events.py results/inkling_p1_prospective
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_arithmetic_depth import load_runner
from inkling_corruption_mediation import make_prompt
from inkling_depth3_peeling import load_state, transplant
from inkling_depth3_provenance import GROUPS, group_sites
from inkling_icl_provenance import LABELS, answer_values, arithmetic
from inkling_layout_gate import float32_arithmetic
from inkling_m3b_causal_consistency import label_of
from inkling_macro_shadow import tv
from inkling_monolithic_relay import ReplayPacket, execute
from inkling_relay_followup_controls import apply
from loop_interp import (
    execute_packet_with_telemetry,
    extract_pass_features,
    signed_cot_reliance,
)
from phase0.analysis.inkling import budget
from phase0.analysis.inkling_control_plane import reader_inventory

SEED = 20261214
ROUTE_NAMES = ("P1_only", "P2_only", "P3_only", "KV_all", "Buffer_only")
CONT_A_TEXT = "not ready yet. Double-checking the calculation, the final integer is"
CONT_B_TEXT = "still being verified. Re-reading the steps carefully, the final integer is"


def _signed_route_rho(base_p: torch.Tensor, donor_p: torch.Tensor, route_p: torch.Tensor) -> float:
    delta = (donor_p - base_p).float()
    obs = (route_p - base_p).float()
    denom = float(delta.square().sum().item())
    if denom < 1e-8:
        return 0.0
    return float(np.clip(float((delta * obs).sum().item()) / denom, -0.5, 1.5))


def _extend_packet(packet: ReplayPacket, suffix_ids: torch.Tensor) -> ReplayPacket:
    """Append identical multi-token continuation suffix to a ReplayPacket without touching prefix cache."""
    bsz = packet.tokens.shape[0]
    suf = suffix_ids.to(packet.tokens.device).unsqueeze(0).expand(bsz, -1)
    return ReplayPacket(torch.cat([packet.tokens, suf], dim=1), packet.prefix, packet.cache)


def collect_prospective_dataset(model, tok, rq, out_path: Path) -> dict:
    """Capture passive telemetry + complete physical verification (install/restore/routes/continuations)."""
    if out_path.exists():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    layout = group_sites(model)
    all_sites = [s for g in GROUPS for s in layout[g]]
    p1_sites, p2_sites, p3_sites = layout["P1"], layout["P2"], layout["P3"]

    # Tokenize the two unseen delayed continuations (trailing space matches integer_slot)
    cont_a_ids = torch.tensor(tok.encode(CONT_A_TEXT, add_special_tokens=False), dtype=torch.long)
    cont_b_ids = torch.tensor(tok.encode(CONT_B_TEXT, add_special_tokens=False), dtype=torch.long)

    # 20 OOD 3-digit operands (10 train / 10 test) + 8 2-digit recovery operands (4 train / 4 test)
    ood_xs = [
        102, 112, 122, 132, 142, 152, 162, 172, 182, 192,
        108, 118, 128, 138, 148, 158, 168, 178, 188, 198,
    ]
    specs = []
    for idx, x in enumerate(ood_xs):
        split = "train" if idx % 2 == 0 else "test"
        specs.append(
            (split, "ood_3digit", x, [arithmetic(x, 1), arithmetic(x, 3), arithmetic(x, -1), arithmetic(x, -3)])
        )

    m1_d3 = torch.load(Path("results/inkling_m1_telemetry/m1_traj_d3.pt"), map_location="cpu", weights_only=False)
    seen_x = set()
    rec_quads = []
    for r in m1_d3:
        if r["family"] == "two_op" and r["mode"] == "wrong_scratchpad" and r["classification"] == "recovery":
            m = r["meta"]
            if m["initial"] in seen_x:
                continue
            base_r = dict(
                initial=m["initial"],
                sequence=tuple(m["sequence"]),
                intermediate=m["intermediate"],
                final=m["final"],
                wrong=m["wrong"],
            )
            alts = [
                base_r,
                dict(base_r, wrong=m["intermediate"] + 1),
                dict(base_r, wrong=m["intermediate"] - 1),
                dict(base_r, wrong=m["intermediate"] + 3),
            ]
            if len({row["wrong"] for row in alts}) == 4 and all(
                len({row["wrong"], apply(row["sequence"][1], row["wrong"]), row["final"]}) == 3 for row in alts
            ):
                seen_x.add(m["initial"])
                rec_quads.append((m["initial"], alts))
    for idx, (x, quad) in enumerate(rec_quads[:8]):
        split = "train" if idx % 2 == 0 else "test"
        specs.append((split, "recov_2digit", x, quad))

    swaps = (
        ("swap_01_23", [1, 0, 3, 2]),
        ("swap_02_13", [2, 3, 0, 1]),
        ("swap_03_12", [3, 2, 1, 0]),
    )

    events = []
    cont_parity_tvs = []
    restore_tvs = []

    with budget(model, 3):
        for s_idx, (split, kind, x, quad) in enumerate(specs):
            vals = sorted(set(n for row in quad for n in answer_values(row)))
            try:
                encoded = [make_prompt(tok, row, vals) for row in quad]
            except ValueError:
                continue
            if any(e[1:] != encoded[0][1:] for e in encoded):
                continue
            ids, coords = encoded[0][1:]
            scratch = (coords["scratchpad"][0], coords["final"][0])
            # Wrong-span control: prompt header before scratchpad (equal or smaller non-overlapping span)
            ctrl_end = max(2, min(coords["op1"][0], coords["scratchpad"][0]))
            ctrl_span = (0, ctrl_end)

            tokens = torch.stack([e[0] for e in encoded]).to(model.device)
            frame, base_logits, ref_tv = load_state(model, tokens)
            if ref_tv >= 0.001:
                continue

            # Passive telemetry ONLY (no interventions!)
            _, base_recs = execute_packet_with_telemetry(
                model,
                frame,
                execute,
                depth=3,
                candidate_ids=ids,
                capture_coda_t3=True,
                reader_queries=rq,
            )
            base_labels = [label_of(base_logits[i], ids, vals, quad[i]) for i in range(4)]
            base_probs = base_logits.softmax(dim=-1)
            base_cand_p = base_logits[:, ids].softmax(dim=-1)

            # Factual delayed continuation logits (Template A & Unseen Template B)
            pkt_a_base = _extend_packet(frame, cont_a_ids)
            pkt_b_base = _extend_packet(frame, cont_b_ids)
            del_a_base = execute(model, pkt_a_base)
            del_b_base = execute(model, pkt_b_base)
            if s_idx == 0:
                # Verify exact continuation replay parity vs fresh uncached forward
                raw_a = execute(model, pkt_a_base.tokens)
                raw_b = execute(model, pkt_b_base.tokens)
                cont_parity_tvs.append(float(tv(del_a_base.softmax(-1) - raw_a.softmax(-1)).max().item()))
                cont_parity_tvs.append(float(tv(del_b_base.softmax(-1) - raw_b.softmax(-1)).max().item()))
                print(f"[P1] Continuation replay exact parity max TV: {cont_parity_tvs}", flush=True)

            del_a_base_p = del_a_base[:, ids].softmax(dim=-1)
            del_b_base_p = del_b_base[:, ids].softmax(dim=-1)

            for swap_name, mapping in swaps:
                # 1. Complete installation (all_sites, mutable=True)
                pkt_full = transplant(frame, frame.cache, all_sites, [scratch], mapping, mutable=True)
                ed_logits = execute(model, pkt_full)
                ed_probs = ed_logits.softmax(dim=-1)
                ed_cand_p = ed_logits[:, ids].softmax(dim=-1)
                rel = signed_cot_reliance(base_probs, base_probs[mapping], ed_probs)

                # 2. Exact restoration (re-install original base state onto pkt_full)
                pkt_restored = transplant(pkt_full, frame.cache, all_sites, [scratch], [0, 1, 2, 3], mutable=True)
                rest_logits = execute(model, pkt_restored)
                rest_tv_vec = tv(rest_logits.softmax(-1) - base_probs)

                # 3. Competing physical routes (5 partial routes + wrong-span spatial control)
                pkt_p1 = transplant(frame, frame.cache, p1_sites, [scratch], mapping, mutable=False)
                pkt_p2 = transplant(frame, frame.cache, p2_sites, [scratch], mapping, mutable=False)
                pkt_p3 = transplant(frame, frame.cache, p3_sites, [scratch], mapping, mutable=False)
                pkt_kv = transplant(frame, frame.cache, all_sites, [scratch], mapping, mutable=False)
                pkt_buf = transplant(frame, frame.cache, all_sites, [], mapping, mutable=True)
                pkt_ctrl = transplant(frame, frame.cache, all_sites, [ctrl_span], mapping, mutable=False)

                route_logits = {
                    "P1_only": execute(model, pkt_p1),
                    "P2_only": execute(model, pkt_p2),
                    "P3_only": execute(model, pkt_p3),
                    "KV_all": execute(model, pkt_kv),
                    "Buffer_only": execute(model, pkt_buf),
                    "wrong_span": execute(model, pkt_ctrl),
                }

                # 4. Delayed effects under Continuation A (calibration) & Continuation B (UNSEEN!)
                del_a_ed = execute(model, _extend_packet(pkt_full, cont_a_ids))
                del_b_ed = execute(model, _extend_packet(pkt_full, cont_b_ids))
                del_a_ed_p = del_a_ed[:, ids].softmax(dim=-1)
                del_b_ed_p = del_b_ed[:, ids].softmax(dim=-1)

                for i, j in enumerate(mapping):
                    if base_labels[i] not in LABELS or base_labels[j] not in LABELS:
                        continue
                    res_tv = float(tv(ed_probs[i] - base_probs[j]).item())
                    ed_label = label_of(ed_logits[i], ids, vals, quad[j])
                    rest_tv_i = float(rest_tv_vec[i].item())
                    restore_tvs.append(rest_tv_i)
                    if res_tv >= 0.01 or ed_label != base_labels[j] or rest_tv_i >= 0.01:
                        continue

                    # Target answer token slot index inside `ids` for donor j's actual predicted answer
                    dst_cand_idx = int(base_cand_p[j].argmax().item())
                    src_cand_idx = int(base_cand_p[i].argmax().item())
                    delta_p_imm = float(ed_cand_p[i, dst_cand_idx].item() - base_cand_p[i, dst_cand_idx].item())
                    imm_tv = float(tv(ed_cand_p[i] - base_cand_p[i]).item())

                    # Competing route vector & single-route omission errors
                    route_rhos = {}
                    route_omit_tvs = {}
                    for rname in ROUTE_NAMES:
                        rp = route_logits[rname][i].softmax(-1)
                        route_rhos[rname] = _signed_route_rho(base_probs[i], base_probs[j], rp)
                        route_omit_tvs[rname] = float(tv(rp - ed_probs[i]).item())

                    ctrl_tv = float(tv(route_logits["wrong_span"][i].softmax(-1) - base_probs[i]).item())
                    # Dominant physical pass/channel among atomic routes {P1, P2, P3, Buffer}
                    atomic = ("P1_only", "P2_only", "P3_only", "Buffer_only")
                    dom_route = max(atomic, key=lambda r: route_rhos[r])
                    best_atomic_omit_tv = min(route_omit_tvs[r] for r in atomic)
                    kv_omit_tv = route_omit_tvs["KV_all"]

                    # Delayed unseen-continuation ground truth
                    del_a_delta_p = float(del_a_ed_p[i, dst_cand_idx].item() - del_a_base_p[i, dst_cand_idx].item())
                    del_b_delta_p = float(del_b_ed_p[i, dst_cand_idx].item() - del_b_base_p[i, dst_cand_idx].item())
                    del_a_tv = float(tv(del_a_ed_p[i] - del_a_base_p[i]).item())
                    del_b_tv = float(tv(del_b_ed_p[i] - del_b_base_p[i]).item())
                    del_a_flip = int(del_a_ed_p[i].argmax().item() != del_a_base_p[i].argmax().item())
                    del_b_flip = int(del_b_ed_p[i].argmax().item() != del_b_base_p[i].argmax().item())

                    events.append(
                        dict(
                            split=split,
                            kind=kind,
                            x=int(x),
                            swap=f"{swap_name}:{i}<-{j}",
                            src_class=base_labels[i],
                            dst_class=base_labels[j],
                            src_idx=LABELS.index(base_labels[i]),
                            dst_idx=LABELS.index(base_labels[j]),
                            is_flip=bool(base_labels[i] != base_labels[j]),
                            same_answer=bool(src_cand_idx == dst_cand_idx),
                            # Surface metadata (ONLY used by Surface/Prompt-Only baseline!)
                            surface_meta=dict(
                                x=int(x),
                                op1=int(quad[i]["sequence"][0]),
                                op2=int(quad[i]["sequence"][1]),
                                base_wrong=int(quad[i]["wrong"]),
                                donor_wrong=int(quad[j]["wrong"]),
                                base_err=int(quad[i]["wrong"] - quad[i]["intermediate"]),
                                donor_err=int(quad[j]["wrong"] - quad[j]["intermediate"]),
                            ),
                            # Passive telemetry ONLY (zero intervention data!)
                            base_rec=base_recs[i],
                            donor_rec=base_recs[j],
                            # Independent physical verification ground truth
                            install_res_tv=res_tv,
                            restore_res_tv=rest_tv_i,
                            rho_cot=rel["rho_cot"][i],
                            delta_p_imm=delta_p_imm,
                            imm_tv=imm_tv,
                            ctrl_span_tv=ctrl_tv,
                            route_rhos=route_rhos,
                            route_omit_tvs=route_omit_tvs,
                            dom_atomic_route=dom_route,
                            dom_atomic_idx=atomic.index(dom_route),
                            best_atomic_omit_tv=best_atomic_omit_tv,
                            kv_omit_tv=kv_omit_tv,
                            del_a_delta_p=del_a_delta_p,
                            del_a_tv=del_a_tv,
                            del_a_flip=del_a_flip,
                            del_b_delta_p=del_b_delta_p,
                            del_b_tv=del_b_tv,
                            del_b_flip=del_b_flip,
                        )
                    )
            if (s_idx + 1) % 7 == 0 or s_idx == len(specs) - 1:
                print(f"[P1] Collected {s_idx + 1}/{len(specs)} operand quads -> {len(events)} verified events", flush=True)

    blob = dict(
        events=events,
        cont_parity_max_tv=max(cont_parity_tvs) if cont_parity_tvs else None,
        restore_max_tv=max(restore_tvs) if restore_tvs else None,
        cont_a_text=CONT_A_TEXT,
        cont_b_text=CONT_B_TEXT,
    )
    torch.save(blob, out_path)
    return blob


def _pair_features(ev: dict, mode: str) -> np.ndarray:
    """Build strictly passive (base, donor) features with ZERO intervention leakage."""
    if mode == "surface_only":
        m = ev["surface_meta"]
        return np.array(
            [
                m["x"] / 200.0,
                float(m["op1"]),
                float(m["op2"]),
                m["base_wrong"] / 200.0,
                m["donor_wrong"] / 200.0,
                m["base_err"] / 10.0,
                m["donor_err"] / 10.0,
                (m["donor_wrong"] - m["base_wrong"]) / 10.0,
                float(abs(m["base_err"])),
                float(abs(m["donor_err"])),
            ],
            dtype=np.float32,
        )

    fb = extract_pass_features(ev["base_rec"], channel=mode, pos_mode="prefix_exit")[:, :-4]
    fd = extract_pass_features(ev["donor_rec"], channel=mode, pos_mode="prefix_exit")[:, :-4]
    # Flatten D=3 trajectories: [base, donor, donor - base, |donor - base|]
    b_flat = fb.reshape(-1)
    d_flat = fd.reshape(-1)
    diff = d_flat - b_flat
    # Also include explicit candidate-answer divergence between passive base & donor (label-free!)
    p_b = ev["base_rec"]["coda_cand_probs"][-1].float().numpy()
    p_d = ev["donor_rec"]["coda_cand_probs"][-1].float().numpy()
    passive_tv = float(50.0 * np.abs(p_d - p_b).sum()) / 100.0
    passive_same_top1 = float(int(p_d.argmax() == p_b.argmax()))
    passive_p_dst_on_b = float(p_b[p_d.argmax()])
    passive_p_dst_on_d = float(p_d[p_d.argmax()])
    extra = np.array([passive_tv, passive_same_top1, passive_p_dst_on_b, passive_p_dst_on_d], dtype=np.float32)
    return np.concatenate([b_flat, d_flat, diff, extra], axis=-1).astype(np.float32)


class ProspectiveEventNet(nn.Module):
    """Multi-head prospective causal event predictor trained strictly on passive (base, donor) telemetry."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # C1: dominant atomic physical route (4 classes: P1, P2, P3, Buffer)
        self.head_dom_route = nn.Linear(hidden, 4)
        # C2: semantic source (3) & destination (3)
        self.head_src = nn.Linear(hidden, 3)
        self.head_dst = nn.Linear(hidden, 3)
        # C3: signed immediate effect [delta_p_imm, imm_tv/100] + log_var uncertainty
        self.head_imm = nn.Linear(hidden, 3)  # delta_p, tv_norm, log_sigma
        # C4: 5-component cross-loop transmission route vector [P1, P2, P3, KV_all, Buffer]
        self.head_routes = nn.Linear(hidden, 5)
        # C5: delayed continuation effect (trained ONLY on Cont A, evaluated zero-shot on UNSEEN Cont B!)
        self.head_del_flip = nn.Linear(hidden, 2)
        self.head_del_dp = nn.Linear(hidden, 1)
        # C6: expected omission error (best atomic single-route omission TV / 100)
        self.head_omit = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.enc(x)
        imm = self.head_imm(h)
        return dict(
            dom_route=self.head_dom_route(h),
            src=self.head_src(h),
            dst=self.head_dst(h),
            delta_p_imm=torch.tanh(imm[:, 0]),
            imm_tv=torch.sigmoid(imm[:, 1]) * 100.0,
            sigma_imm=F.softplus(imm[:, 2]) + 0.02,
            routes=self.head_routes(h),
            del_flip=self.head_del_flip(h),
            del_dp=torch.tanh(self.head_del_dp(h).squeeze(-1)),
            omit_tv=F.softplus(self.head_omit(h).squeeze(-1)) * 100.0,
        )


def train_and_evaluate_prospective(events: list[dict], mode: str, seeds=(0, 1, 2, 3, 4)) -> dict:
    """Train 5-seed ensemble strictly on train operands; score all 6 criteria + strict intersection on held-out test."""
    tr = [e for e in events if e["split"] == "train"]
    te = [e for e in events if e["split"] == "test"]

    x_tr_raw = np.stack([_pair_features(e, mode) for e in tr], axis=0)
    x_te_raw = np.stack([_pair_features(e, mode) for e in te], axis=0)
    mu = x_tr_raw.mean(axis=0, keepdims=True)
    sd = np.clip(x_tr_raw.std(axis=0, keepdims=True), 1e-4, None)
    x_tr = torch.from_numpy(np.clip((x_tr_raw - mu) / sd, -8.0, 8.0))
    x_te = torch.from_numpy(np.clip((x_te_raw - mu) / sd, -8.0, 8.0))

    # Training targets (NOTE: Delayed targets use ONLY Continuation A — Continuation B is 100% UNSEEN!)
    y_dom = torch.tensor([e["dom_atomic_idx"] for e in tr], dtype=torch.long)
    y_src = torch.tensor([e["src_idx"] for e in tr], dtype=torch.long)
    y_dst = torch.tensor([e["dst_idx"] for e in tr], dtype=torch.long)
    y_dp = torch.tensor([e["delta_p_imm"] for e in tr], dtype=torch.float32)
    y_tv = torch.tensor([e["imm_tv"] for e in tr], dtype=torch.float32)
    y_routes = torch.tensor([[e["route_rhos"][r] for r in ROUTE_NAMES] for e in tr], dtype=torch.float32)
    y_del_fl = torch.tensor([e["del_a_flip"] for e in tr], dtype=torch.long)
    y_del_dp = torch.tensor([e["del_a_delta_p"] for e in tr], dtype=torch.float32)
    y_omit = torch.tensor([e["best_atomic_omit_tv"] for e in tr], dtype=torch.float32)

    preds_by_seed = []
    for s in seeds:
        np.random.seed(SEED + s)
        torch.manual_seed(SEED + s)
        m = ProspectiveEventNet(x_tr.shape[-1], hidden=128, dropout=0.25)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110)
        m.train()
        for _ in range(110):
            perm = torch.randperm(len(tr))
            for off in range(0, len(tr), 48):
                idx = perm[off : off + 48]
                o = m(x_tr[idx])
                # Heteroscedastic Gaussian NLL for calibrated immediate effect uncertainty
                nll_imm = 0.5 * ((y_dp[idx] - o["delta_p_imm"]) / o["sigma_imm"]).square() + o["sigma_imm"].log()
                loss = (
                    F.cross_entropy(o["dom_route"], y_dom[idx])
                    + F.cross_entropy(o["src"], y_src[idx])
                    + F.cross_entropy(o["dst"], y_dst[idx])
                    + 1.5 * nll_imm.mean()
                    + 1.0 * F.smooth_l1_loss(o["imm_tv"] / 100.0, y_tv[idx] / 100.0)
                    + 2.0 * F.smooth_l1_loss(o["routes"], y_routes[idx])
                    + F.cross_entropy(o["del_flip"], y_del_fl[idx])
                    + 1.5 * F.smooth_l1_loss(o["del_dp"], y_del_dp[idx])
                    + 1.5 * F.smooth_l1_loss(o["omit_tv"] / 100.0, y_omit[idx] / 100.0)
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            o_te = m(x_te)
            preds_by_seed.append(
                dict(
                    dom_p=o_te["dom_route"].softmax(-1).numpy(),
                    src_p=o_te["src"].softmax(-1).numpy(),
                    dst_p=o_te["dst"].softmax(-1).numpy(),
                    dp=o_te["delta_p_imm"].numpy(),
                    tv=o_te["imm_tv"].numpy(),
                    sigma=o_te["sigma_imm"].numpy(),
                    routes=o_te["routes"].numpy(),
                    del_p=o_te["del_flip"].softmax(-1).numpy(),
                    del_dp=o_te["del_dp"].numpy(),
                    omit=o_te["omit_tv"].numpy(),
                )
            )

    # Ensemble aggregation (total uncertainty = aleatoric + epistemic std across seeds!)
    dom_p = np.mean([p["dom_p"] for p in preds_by_seed], axis=0)
    src_p = np.mean([p["src_p"] for p in preds_by_seed], axis=0)
    dst_p = np.mean([p["dst_p"] for p in preds_by_seed], axis=0)
    dp_hat = np.mean([p["dp"] for p in preds_by_seed], axis=0)
    dp_epist = np.std([p["dp"] for p in preds_by_seed], axis=0)
    dp_aleat = np.mean([p["sigma"] for p in preds_by_seed], axis=0)
    sigma_tot = np.sqrt(dp_aleat ** 2 + dp_epist ** 2)
    routes_hat = np.mean([p["routes"] for p in preds_by_seed], axis=0)
    del_p = np.mean([p["del_p"] for p in preds_by_seed], axis=0)
    del_dp_hat = np.mean([p["del_dp"] for p in preds_by_seed], axis=0)
    omit_hat = np.mean([p["omit"] for p in preds_by_seed], axis=0)

    # Evaluate ALL SIX CRITERIA + STRICT INTERSECTION on held-out test events (using UNSEEN Cont B!)
    atomic = ("P1_only", "P2_only", "P3_only", "Buffer_only")
    c1_pass, c2_pass, c3_pass, c4_pass, c5_pass, c6_pass = [], [], [], [], [], []
    route_cos_list, route_mae_list, del_b_errs, omit_errs, imm_errs = [], [], [], [], []

    for i, e in enumerate(te):
        # C1: Dominant physical route/pass + spatial specificity (scratchpad vs wrong_span)
        pred_dom = int(dom_p[i].argmax())
        pred_rname = atomic[pred_dom]
        best_rho = max(e["route_rhos"][r] for r in atomic)
        # Pass C1 if exact dominant route matches OR predicted route achieves within 0.08 rho of the true top atomic route
        # AND scratchpad dominates wrong_span_control (or event is zero-shift same-answer)
        c1_ok = (pred_dom == e["dom_atomic_idx"] or (best_rho - e["route_rhos"][pred_rname]) <= 0.08) and (
            e["imm_tv"] < 5.0 or e["imm_tv"] > 5.0 * max(0.5, e["ctrl_span_tv"])
        )
        c1_pass.append(bool(c1_ok))

        # C2: Exact semantic source & operation (src_class, dst_class)
        c2_ok = (int(src_p[i].argmax()) == e["src_idx"]) and (int(dst_p[i].argmax()) == e["dst_idx"])
        c2_pass.append(bool(c2_ok))

        # C3: Signed immediate effect (sign match on nonzero shifts + MAE <= 0.20)
        err_imm = abs(float(dp_hat[i]) - e["delta_p_imm"])
        imm_errs.append(err_imm)
        sign_ok = (abs(e["delta_p_imm"]) < 0.10) or (np.sign(dp_hat[i]) == np.sign(e["delta_p_imm"]))
        c3_ok = sign_ok and (err_imm <= 0.20)
        c3_pass.append(bool(c3_ok))

        # C4: Cross-loop transmission route profile (cosine >= 0.85 and MAE <= 0.20)
        true_r = np.array([e["route_rhos"][r] for r in ROUTE_NAMES], dtype=np.float32)
        pred_r = routes_hat[i]
        rcos = float(np.dot(pred_r, true_r) / (np.linalg.norm(pred_r) * np.linalg.norm(true_r) + 1e-8))
        rmae = float(np.mean(np.abs(pred_r - true_r)))
        route_cos_list.append(rcos)
        route_mae_list.append(rmae)
        c4_ok = (rcos >= 0.85) and (rmae <= 0.20)
        c4_pass.append(bool(c4_ok))

        # C5: Delayed effect under 100% UNSEEN Continuation B
        err_del_b = abs(float(del_dp_hat[i]) - e["del_b_delta_p"])
        del_b_errs.append(err_del_b)
        c5_ok = (int(del_p[i].argmax()) == e["del_b_flip"]) and (err_del_b <= 0.20)
        c5_pass.append(bool(c5_ok))

        # C6: Calibrated uncertainty (within 2*sigma) + expected single-route omission error (MAE <= 15 TV)
        err_omit = abs(float(omit_hat[i]) - e["best_atomic_omit_tv"])
        omit_errs.append(err_omit)
        unc_ok = err_imm <= max(0.10, 2.0 * float(sigma_tot[i]))
        c6_ok = unc_ok and (err_omit <= 15.0)
        c6_pass.append(bool(c6_ok))

    inter_all = [a and b and c and d and e_ and f for a, b, c, d, e_, f in zip(c1_pass, c2_pass, c3_pass, c4_pass, c5_pass, c6_pass)]
    y_del_b_true = np.array([e["del_b_flip"] for e in te])
    del_b_auc = float(roc_auc_score(y_del_b_true, del_p[:, 1])) if len(set(y_del_b_true)) == 2 else float("nan")
    omit_true = np.array([e["best_atomic_omit_tv"] for e in te])
    omit_rho = float(spearmanr(omit_hat, omit_true).statistic) if np.std(omit_true) > 1e-6 else float("nan")

    # Separate breakdown on flips vs semantic-coordinate-preserving controls
    flip_idx = [i for i, e in enumerate(te) if e["is_flip"]]
    pres_idx = [i for i, e in enumerate(te) if not e["is_flip"]]

    return dict(
        mode=mode,
        n_train=len(tr),
        n_test=len(te),
        c1_position_pass_reader_rate=float(np.mean(c1_pass)),
        c2_semantic_source_op_rate=float(np.mean(c2_pass)),
        c3_signed_immediate_effect_rate=float(np.mean(c3_pass)),
        c3_immediate_dp_mae=float(np.mean(imm_errs)),
        c4_cross_loop_route_rate=float(np.mean(c4_pass)),
        c4_route_mean_cosine=float(np.mean(route_cos_list)),
        c4_route_mae=float(np.mean(route_mae_list)),
        c5_unseen_delayed_cont_rate=float(np.mean(c5_pass)),
        c5_unseen_delayed_flip_auc=del_b_auc,
        c5_unseen_delayed_dp_mae=float(np.mean(del_b_errs)),
        c6_uncertainty_and_omission_rate=float(np.mean(c6_pass)),
        c6_omission_tv_mae=float(np.mean(omit_errs)),
        c6_omission_spearman=omit_rho,
        strict_6of6_intersection_rate=float(np.mean(inter_all)),
        strict_6of6_intersection_hits=int(sum(inter_all)),
        flips_only_6of6_rate=float(np.mean([inter_all[i] for i in flip_idx])) if flip_idx else None,
        preserving_only_6of6_rate=float(np.mean([inter_all[i] for i in pres_idx])) if pres_idx else None,
        preserving_c2_exact_rate=float(np.mean([c2_pass[i] for i in pres_idx])) if pres_idx else None,
        src_bacc=float(balanced_accuracy_score([e["src_idx"] for e in te], src_p.argmax(-1))),
        dst_bacc=float(balanced_accuracy_score([e["dst_idx"] for e in te], dst_p.argmax(-1))),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    data_path = args.out_dir / "p1_prospective_events.pt"
    if not data_path.exists():
        model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
        float32_arithmetic(model)
        _, rq = reader_inventory(model.model.language_model)
        blob = collect_prospective_dataset(model, tok, rq, data_path)
        del model
        torch.cuda.empty_cache()
    else:
        blob = torch.load(data_path, map_location="cpu", weights_only=False)

    events = blob["events"]
    tr = [e for e in events if e["split"] == "train"]
    te = [e for e in events if e["split"] == "test"]
    print(
        f"[P1] Verified cohort: total={len(events)} (train={len(tr)}, test={len(te)}, "
        f"test_flips={sum(e['is_flip'] for e in te)}, test_pres={sum(not e['is_flip'] for e in te)})",
        flush=True,
    )

    # Physical ground-truth diagnostics across the cohort
    phys = dict(
        n_total=len(events),
        n_train=len(tr),
        n_test=len(te),
        cont_parity_max_tv=blob["cont_parity_max_tv"],
        restore_max_tv=blob["restore_max_tv"],
        mean_install_res_tv=float(np.mean([e["install_res_tv"] for e in events])),
        mean_ctrl_span_tv=float(np.mean([e["ctrl_span_tv"] for e in events])),
        mean_imm_tv_flips=float(np.mean([e["imm_tv"] for e in events if e["is_flip"]])),
        mean_del_a_tv_flips=float(np.mean([e["del_a_tv"] for e in events if e["is_flip"]])),
        mean_del_b_tv_flips=float(np.mean([e["del_b_tv"] for e in events if e["is_flip"]])),
        del_b_flip_rate_on_imm_flips=float(np.mean([e["del_b_flip"] for e in events if e["is_flip"]])),
        dominant_atomic_route_counts=dict(Counter(e["dom_atomic_route"] for e in events)),
        mean_route_rhos={
            r: float(np.mean([e["route_rhos"][r] for e in events if e["is_flip"]])) for r in ROUTE_NAMES
        },
        mean_route_omit_tvs={
            r: float(np.mean([e["route_omit_tvs"][r] for e in events if e["is_flip"]])) for r in ROUTE_NAMES
        },
    )

    models_res = {}
    for mode in ("tier1_plus_coda_t3", "tier1_continuous", "bitmasks_only", "surface_only"):
        models_res[mode] = train_and_evaluate_prospective(events, mode=mode)

    summary = dict(
        physical_verification=phys,
        prospective_benchmark=models_res,
        elapsed_sec=time.time() - t0,
    )
    out_j = args.out_dir / "p1_prospective_summary.json"
    out_j.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
