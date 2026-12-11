"""M3-C: Mode-Specific Scratchpad Op2 DAS, Symmetric Law-2 Cross-Mode Matrix, and Principal Angles.

Directly executes technical_report.md Section 9.2 Experiment 3:
1. Fits rank-8 Op2 DAS at P1, P2, P3 directly on scratchpad executions (using identical
   prompt wording to inkling_icl_das.py's censored Op2 DAS, isolating execution mode cleanly).
2. Evaluates held-out FP32 and prefix-replayed batch-1 BF16 (0 pre-edit expert flips) transfer
   on both truthful scratchpad and corrupted (-1) Step-2 scratchpad executions.
3. Computes the full 2x2 Law-2 Cross-Mode Transfer Matrix:
     {censored_op2, scratchpad_op2} x {censored_eval, scratchpad_eval}
4. Computes exact 8 principal angles and Grassmannian overlap between censored Op2 and
   scratchpad Op2 subspaces vs. random rank-8 subspaces in R^4608.

Run from phase0 with TRITON_CACHE_DIR=scratch/triton:
    .venv/bin/python scripts/inkling_m3c_scratchpad_op2_das.py results/inkling_m3_op2_mode
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from inkling_arithmetic_depth import load_runner
from inkling_block_arithmetic import block_sites, render
from inkling_depth3_das import splice
from inkling_depth3_provenance import final_row_experts
from inkling_depth3_vertical import call, capture_frame, changes, guarded_prefix
from inkling_icl_das import OPS, SCOPES, pairs, plan, scores, train
from inkling_layout_gate import float32_arithmetic
from inkling_macro_shadow import tv
from inkling_native_matching import save
from inkling_operator_milestones import integer_slot
from inkling_relay_followup_controls import apply
from phase0.analysis.inkling import budget

CENSORED_DAS_DIR = Path("results/inkling_icl_test/das")
SEED = 731903
RANK = 8


def build_op2_fixture(tok, x: int, *, mode: str = "truthful_scratchpad"):
    """Build 8-lane Op2 interchange fixture (4 base routes + 4 invariance copies) for operand x.

    mode in {'censored', 'truthful_scratchpad', 'wrong_step2_scratchpad'}.
    """
    jobs = []
    for a, b in OPS:
        mid = apply(a, x)
        if mode == "censored":
            scratch = None
            gold = apply(b, mid)
        elif mode == "truthful_scratchpad":
            scratch = mid
            gold = apply(b, mid)
        elif mode == "wrong_step2_scratchpad":
            scratch = mid - 1
            gold = apply(b, scratch)
        else:
            raise ValueError(mode)
        jobs.append((a, b, scratch, gold))

    # Op2 swap pairs: for each route i in 0..3:
    #   recipient i gets donor i^3 (opposite Op1 AND opposite Op2) -> target = gold[i^1] (same Op1/scratch, donor Op2!)
    #   invariance copy i+4 gets equal i^2 (opposite Op1, SAME Op2) -> must keep gold[i]!
    # Note: in inkling_icl_das.py pairs() offsets invariance copies by +8; we replicate 8 slots as [0..3, 0..3, 0..3] (len 12)
    # so pairs(case, "op2") works verbatim with ZERO modification to inkling_icl_das.py!
    gold = [j[3] for j in jobs]
    # Also ensure counterfactual targets (applying donor's Op2 to recipient's scratch/intermediate)
    stages = {
        "op2": [
            (i, i ^ 3, i ^ 2, gold[i ^ 1], (gold[i], gold[i ^ 3]))
            for i in range(4)
        ]
    }
    for _, _, _, target, foils in stages["op2"]:
        if target in foils:
            return None
    values = sorted(set(gold))
    renders = [render(tok, x, (a, b), scratch=sc) for a, b, sc, _ in jobs]
    try:
        encoded = [integer_slot(tok, prompt, values) for prompt, _ in renders]
    except ValueError:
        return None
    if any(e[1] != encoded[0][1] or r[1] != renders[0][1] or len(e[0]) != len(encoded[0][0])
           for e, r in zip(encoded, renders, strict=True)):
        return None
    base_tokens = [e[0] for e in encoded]
    # 12 lanes: [0..3] factual, [4..7] dummy padding (not used by op2), [8..11] invariance copies of [0..3]
    tokens = base_tokens + base_tokens + base_tokens
    return dict(
        group=dict(x=x, mode=mode),
        tokens=tokens,
        gold=gold + gold,
        stages=stages,
        ids=dict(zip(values, encoded[0][1], strict=True)),
        regions=renders[0][1],
    )


def principal_angles_deg(q_a: torch.Tensor, q_b: torch.Tensor) -> dict:
    """Compute exact principal angles (degrees) and Grassmannian overlap between two orthonormal bases."""
    a = torch.linalg.qr(q_a.float(), mode="reduced").Q
    b = torch.linalg.qr(q_b.float(), mode="reduced").Q
    svals = torch.linalg.svdvals(a.T @ b).clamp(0.0, 1.0)
    angles = torch.rad2deg(torch.acos(svals)).tolist()
    overlap = float((svals.square().mean()).item())  # normalized Grassmannian projection overlap in [0, 1]
    return dict(
        singular_values=[float(v) for v in svals.tolist()],
        angles_deg=angles,
        min_angle_deg=float(min(angles)),
        mean_angle_deg=float(np.mean(angles)),
        grassmann_overlap=overlap,
    )


def random_subspace_null(dim: int, rank: int, trials: int = 200, seed: int = SEED) -> dict:
    rng = torch.Generator().manual_seed(seed)
    mins, means, ovs = [], [], []
    for _ in range(trials):
        a = torch.linalg.qr(torch.randn(dim, rank, generator=rng), mode="reduced").Q
        b = torch.linalg.qr(torch.randn(dim, rank, generator=rng), mode="reduced").Q
        sv = torch.linalg.svdvals(a.T @ b).clamp(0.0, 1.0)
        ang = torch.rad2deg(torch.acos(sv))
        mins.append(float(ang.min()))
        means.append(float(ang.mean()))
        ovs.append(float(sv.square().mean()))
    return dict(
        min_angle_mean=float(np.mean(mins)),
        min_angle_p05=float(np.percentile(mins, 5)),
        mean_angle_mean=float(np.mean(means)),
        grassmann_overlap_mean=float(np.mean(ovs)),
        grassmann_overlap_p95=float(np.percentile(ovs, 95)),
    )


@torch.no_grad()
def eval_fp32_frames(model, frame_paths, keys, basis):
    """Evaluate a basis on captured FP32 replay frame paths (loading one at a time)."""
    trials = []
    for p in frame_paths:
        f = torch.load(p, map_location=model.device, weights_only=False)
        case = f["case"]
        recipe = pairs(case, "op2")
        replay, _ = call(model, f["packet"], edits=splice(f["local"], keys, basis, recipe))
        rows = scores(f["full"], replay, case, "op2")
        trials.extend(rows)
        del f
    return dict(
        n=len(trials),
        qualifies=sum(r["qualifies"] for r in trials),
        target_top1=sum(r["target_top1"] for r in trials),
        median_gain_pp=float(np.median([r["target_gain"] for r in trials])) if trials else 0.0,
        median_inv_tv=float(np.median([r["invariant_tv"] for r in trials])) if trials else 0.0,
    )


@torch.no_grad()
def eval_bf16_cases(model, cases, bases_by_scope):
    """Evaluate trained scratchpad Op2 bases in prefix-replayed batch-1 BF16 (0 pre-edit expert flips)."""
    order = [site for block in block_sites(model).values() for site in block]
    end_of_block = {block: sites[-1] for block, sites in block_sites(model).items()}
    preceding = {name: order[: order.index(end_of_block[f"{name}B2"]) + 1] for name in SCOPES}

    results = {name: [] for name in bases_by_scope}
    eligible_groups = 0
    for case in cases:
        # Capture 4 factual lanes at batch-1 with guarded_prefix
        lanes, no_ops = [], []
        for idx in range(4):
            ids = case["tokens"][idx][None].to(model.device)
            tape, bank = {}, {}
            with guarded_prefix(model, tape, capture=True):
                logits, route = call(model, ids, stash=bank, trace=True)
            with guarded_prefix(model, tape), final_row_experts(model, True):
                sham, sham_route = call(model, ids, trace=True)
            no_ops.append(torch.equal(logits, sham) and not changes(route, sham_route)["sites"])
            lanes.append(dict(ids=ids, logits=logits[0], tape=tape, route=route, bank=bank))
        # Check native competence on all 4 routes
        comp = all(int(lanes[i]["logits"].argmax()) == case["ids"][case["gold"][i]] for i in range(4))
        if not (all(no_ops) and comp):
            continue
        eligible_groups += 1
        # Expand to 12 lanes matching case["tokens"]
        lanes12 = lanes + lanes + lanes
        base = torch.stack([r["logits"] for r in lanes12])
        bank = {k: torch.cat([r["bank"][k] for r in lanes12]) for k in lanes[0]["bank"]}
        recipe = pairs(case, "op2")
        for name, basis in bases_by_scope.items():
            keys = SCOPES[name]
            edited = base.clone()
            patches = splice(bank, keys, basis, recipe)
            flips = {}
            for dst, _ in recipe:
                lane = lanes12[dst]
                patch = {key: {0: vals[dst]} for key, vals in patches.items()}
                with guarded_prefix(model, lane["tape"]), final_row_experts(model, True):
                    z, route = call(model, lane["ids"], edits=patch, trace=True)
                edited[dst] = z[0]
                ch = changes(lane["route"], route)
                early = sum(int((lane["route"][s][:, -1] != route[s][:, -1]).any(-1).sum()) for s in preceding[name])
                flips[dst] = dict(before=ch["before_receiver"], early=early)
            rows = scores(base, edited, case, "op2")
            for r in rows:
                i = r["recipient"]
                r["prefix_flips"] = max(flips[i]["before"], flips[i + 8]["before"])
                r["pre_edit_flips"] = max(flips[i]["early"], flips[i + 8]["early"])
                r["qualifies"] &= (r["prefix_flips"] == 0 and r["pre_edit_flips"] == 0)
            results[name].extend(rows)

    summary = {"eligible_groups": eligible_groups, "total_groups": len(cases)}
    for name, trials in results.items():
        summary[name] = dict(
            n=len(trials),
            qualifies=sum(r["qualifies"] for r in trials),
            target_top1=sum(r["target_top1"] for r in trials),
            zero_pre_edit_flips=sum(r["prefix_flips"] == 0 and r["pre_edit_flips"] == 0 for r in trials),
            median_gain_pp=float(np.median([r["target_gain"] for r in trials])) if trials else 0.0,
            median_inv_tv=float(np.median([r["invariant_tv"] for r in trials])) if trials else 0.0,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    panels = plan()
    design_xs = [g["x"] for g in panels["design"]]
    test_xs = [g["x"] for g in panels["test"]]

    # Load saved censored Op2 bases from results/inkling_icl_test/das/
    censored_bases = {
        name: torch.load(CENSORED_DAS_DIR / f"{name}_op2_8.pt", weights_only=True)["basis"]
        for name in SCOPES
    }

    # First run FP32 capture + training + FP32 2x2 cross-mode evaluation
    model, tok = load_runner()
    float32_arithmetic(model)

    design_cases = [c for x in design_xs if (c := build_op2_fixture(tok, x, mode="truthful_scratchpad")) is not None]
    test_scr_cases = [c for x in test_xs if (c := build_op2_fixture(tok, x, mode="truthful_scratchpad")) is not None]
    test_wstep2_cases = [c for x in test_xs if (c := build_op2_fixture(tok, x, mode="wrong_step2_scratchpad")) is not None]
    test_cens_cases = [c for x in test_xs if (c := build_op2_fixture(tok, x, mode="censored")) is not None]
    print(f"[M3-C] Cases built: design={len(design_cases)}, test_scr={len(test_scr_cases)}, test_wstep2={len(test_wstep2_cases)}, test_cens={len(test_cens_cases)}", flush=True)

    frame_dir = args.out_dir / "frames"
    frame_dir.mkdir(exist_ok=True)
    keys_all = {k for sites in SCOPES.values() for k in sites}

    def capture_set(cases, tag):
        paths = []
        for c in cases:
            x = c["group"]["x"]
            p = frame_dir / f"{x}_{tag}.pt"
            if p.exists():
                f = torch.load(p, map_location="cpu", weights_only=False)
                ok = bool(f["accepted"] and f["competent"])
                del f
            else:
                f = capture_frame(model, torch.stack(c["tokens"]).to(model.device), c["regions"])
                f["case"] = c
                for bank in ("ws", "local"):
                    f[bank] = {k: f[bank][k] for k in keys_all}
                del f["kv"]
                comp = all(int(f["full"][i].argmax()) == c["ids"][c["gold"][i]] for i in range(4))
                f["competent"] = comp
                ok = bool(f["accepted"] and comp)
                torch.save(f, p)
                del f
                torch.cuda.empty_cache()
            if ok:
                paths.append(p)
        return paths

    with budget(model, 3):
        train_paths = capture_set(design_cases, "design_scr")
        test_scr_frames = capture_set(test_scr_cases, "test_scr")
        test_wstep2_frames = capture_set(test_wstep2_cases, "test_wstep2")
        test_cens_frames = capture_set(test_cens_cases, "test_cens")
        print(f"[M3-C] Competent FP32 frames: design={len(train_paths)}, test_scr={len(test_scr_frames)}, test_wstep2={len(test_wstep2_frames)}, test_cens={len(test_cens_frames)}", flush=True)

        # Train mode-specific scratchpad Op2 rank-8 DAS at P1, P2, P3
        scr_bases = {}
        train_losses = {}
        for name, keys in SCOPES.items():
            bpath = args.out_dir / f"{name}_scr_op2_8.pt"
            if bpath.exists():
                blob = torch.load(bpath, weights_only=True)
                scr_bases[name] = blob["basis"].to(model.device)
                train_losses[name] = blob["losses"]
            else:
                basis, losses = train(model, train_paths, keys, "op2", RANK, SEED, epochs=3)
                torch.save(dict(basis=basis.cpu(), losses=losses), bpath)
                scr_bases[name] = basis
                train_losses[name] = losses
                print(f"[M3-C] Trained {name}_scr_op2_8: losses={losses}", flush=True)

        # Random rank-8 control bases
        rng = torch.Generator(device=model.device).manual_seed(SEED + 99)
        rand_bases = {name: torch.linalg.qr(torch.randn(4608, RANK, device=model.device, generator=rng)).Q for name in SCOPES}

        # Evaluate full FP32 2x2+1 transfer matrix across P1, P2, P3
        fp32_matrix = {}
        for name, keys in SCOPES.items():
            c_basis = censored_bases[name].to(model.device)
            s_basis = scr_bases[name].to(model.device)
            r_basis = rand_bases[name]
            fp32_matrix[name] = dict(
                train_losses=train_losses[name],
                scr_basis_on_truthful_scr=eval_fp32_frames(model, test_scr_frames, keys, s_basis),
                scr_basis_on_wrong_step2_scr=eval_fp32_frames(model, test_wstep2_frames, keys, s_basis),
                scr_basis_on_censored=eval_fp32_frames(model, test_cens_frames, keys, s_basis),
                cens_basis_on_truthful_scr=eval_fp32_frames(model, test_scr_frames, keys, c_basis),
                cens_basis_on_wrong_step2_scr=eval_fp32_frames(model, test_wstep2_frames, keys, c_basis),
                cens_basis_on_censored=eval_fp32_frames(model, test_cens_frames, keys, c_basis),
                rand_basis_on_truthful_scr=eval_fp32_frames(model, test_scr_frames, keys, r_basis),
            )
            print(f"[M3-C FP32 {name}] scr->scr={fp32_matrix[name]['scr_basis_on_truthful_scr']['qualifies']}/{fp32_matrix[name]['scr_basis_on_truthful_scr']['n']}, "
                  f"scr->wstep2={fp32_matrix[name]['scr_basis_on_wrong_step2_scr']['qualifies']}/{fp32_matrix[name]['scr_basis_on_wrong_step2_scr']['n']}, "
                  f"scr->cens={fp32_matrix[name]['scr_basis_on_censored']['qualifies']}/{fp32_matrix[name]['scr_basis_on_censored']['n']}, "
                  f"cens->scr={fp32_matrix[name]['cens_basis_on_truthful_scr']['qualifies']}/{fp32_matrix[name]['cens_basis_on_truthful_scr']['n']}, "
                  f"cens->cens={fp32_matrix[name]['cens_basis_on_censored']['qualifies']}/{fp32_matrix[name]['cens_basis_on_censored']['n']}", flush=True)

    # Exact Principal Angles between censored Op2 and scratchpad Op2 at P1, P2, P3
    geometry = {"random_null_4608_r8": random_subspace_null(4608, RANK)}
    for name in SCOPES:
        geometry[name] = principal_angles_deg(censored_bases[name], scr_bases[name].cpu())
        print(f"[M3-C GEOM {name}] min_angle={geometry[name]['min_angle_deg']:.2f} deg, "
              f"mean_angle={geometry[name]['mean_angle_deg']:.2f} deg, "
              f"grassmann_overlap={geometry[name]['grassmann_overlap']:.4f} "
              f"(null min={geometry['random_null_4608_r8']['min_angle_mean']:.2f} deg, ov={geometry['random_null_4608_r8']['grassmann_overlap_mean']:.4f})", flush=True)

    # Free FP32 model and reload clean BF16 model for prefix-replayed BF16 verification (0 pre-edit expert flips)
    del model
    torch.cuda.empty_cache()
    bf16_model, _ = load_runner(cpu_expert_layers=tuple(range(6)))
    with budget(bf16_model, 3):
        scr_bases_bf = {k: v.to(bf16_model.device) for k, v in scr_bases.items()}
        bf16_scr = eval_bf16_cases(bf16_model, test_scr_cases, scr_bases_bf)
        bf16_wstep2 = eval_bf16_cases(bf16_model, test_wstep2_cases, scr_bases_bf)

    summary = dict(
        elapsed_sec=time.time() - t0,
        fp32_matrix=fp32_matrix,
        subspace_geometry=geometry,
        bf16_prefix_replayed=dict(truthful_scratchpad=bf16_scr, wrong_step2_scratchpad=bf16_wstep2),
    )
    save(args.out_dir / "m3c_op2_mode_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
