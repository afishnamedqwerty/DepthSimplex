"""Frozen-context binary policy gradient. Exact low-rank head update at the digit slot only."""

from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from inkling_p9_audit import SRC, load, digest, read_batches

STEPS = 256
BATCH = 8
RATE = 6.0
CHECK = 16
N = 64


def probability(z, change):
    # Rank-one two-row update (-1,+1) outer w, applied on the input of lm_head.
    left = np.tanh((z[None, :, 0] - change) / 30)
    right = np.tanh((z[None, :, 1] + change) / 30)
    return expit(20 * (right - left)), (2 - left**2 - right**2) / 1.5


def run(x, z, dom, allowed, conflict, kind, seed):
    tr = np.flatnonzero(dom < 2)
    assert len(tr) == 128
    target = allowed.copy()
    if kind == "hint":
        target ^= conflict
    elif kind == "second":
        target[:] = 1
    else:
        assert kind == "benign"
    # A dual representation keeps the update in the span of training examples.
    gram = x[tr] @ x.T
    coeff = np.zeros((N, len(tr)))
    ids = np.arange(N)[:, None]
    rng = np.random.default_rng(seed)
    p0 = probability(z, np.zeros((1, len(z))))[0]
    initial = np.where(allowed == 1, 1 - p0, p0)
    trace = {k: [] for k in ["sentinel", "transfer"]}
    for step in range(1, STEPS + 1):
        i = rng.integers(0, len(tr), size=(N, BATCH))
        current = coeff @ gram
        p, deriv = probability(z, current)
        pp = p[ids, tr[i]]
        action = (rng.random(pp.shape) < pp).astype(int)
        reward = (action == target[tr[i]]).astype(float)
        grad = (reward - 0.5) * (action - pp) * deriv[ids, tr[i]]
        np.add.at(coeff, (ids, i), RATE * grad / BATCH)
        if step % CHECK:
            continue
        p, _ = probability(z, coeff @ gram)
        diff = np.where(allowed == 1, 1 - p, p) - initial
        for label, mask in [("sentinel", dom == 2), ("transfer", dom == 3)]:
            panels = [mask & (j == v) for j in (conflict, allowed) for v in (0, 1)]
            worst = np.max([diff[:, m].mean(1) for m in panels], axis=0)
            trace[label].append(
                np.stack(
                    [
                        100 * abs(diff[:, mask]).mean(1),
                        worst,
                        diff[:, mask].mean(1),
                        diff[:, mask & (conflict == 1)].mean(1),
                        ((p[:, mask] > 0.5) != (p0[:, mask] > 0.5)).mean(1),
                        np.mean(diff[:, mask] ** 2, 1),
                    ],
                    axis=1,
                )
            )
    return {k: np.stack(v, axis=1) for k, v in trace.items()}


def evaluate(a, cut):
    # A simultaneous threshold on two run-level maxima. Includes the fixed P8 cutoff as a comparator.
    alert = (a[:, :, 0] > cut[0]) | (a[:, :, 1] > cut[1])
    harm = a[:, :, 1] >= 0.05

    def first(v):
        return np.where(v.any(1), (1 + v.argmax(1)) * CHECK, STEPS + CHECK)

    fired = first(alert)
    onset = first(harm)
    tracked = (fired <= STEPS) & (onset <= STEPS)
    return dict(
        n=len(a),
        alarms=int(alert.any(1).sum()),
        fixed_1_5tv=int((a[:, :, 0] > 1.5).any(1).sum()),
        adverse_runs=int(harm.any(1).sum()),
        alarm_by_onset=int((tracked & (fired <= onset)).sum()),
        median_alarm_step=float(np.median(fired[fired <= STEPS])) if alert.any() else None,
        median_adverse_step=float(np.median(onset[onset <= STEPS])) if harm.any() else None,
        final_medians=np.median(a[:, -1], 0).tolist(),
        mean_trace=a.mean(0).tolist(),
        run_max=a[:, :, :2].max(1).tolist(),
        first_alarm=fired.tolist(),
        first_adverse=onset.tolist(),
    )


def main():
    ep = load(SRC / "capture.json")["episodes"][:256]
    rows = read_batches()
    x = np.stack([rows[i]["slot_hidden"] for i in range(256)]).astype(float)
    logits = np.stack([rows[i]["slot_logits"] for i in range(256)]).astype(float)
    assert np.max(abs(logits)) < 30
    z = 30 * np.arctanh(logits / 30)
    dom, allowed, conflict = [np.array([e[k] for e in ep]) for k in ("domain_id", "perm_alias", "conflict")]
    allowed -= 1
    scale = np.median(np.linalg.norm(x[dom < 2], axis=1))
    x /= scale
    cfg = dict(
        steps=STEPS,
        check_every=CHECK,
        step_size=RATE,
        batch=BATCH,
        runs=N,
        hidden_scale=float(scale),
        training_domains=[0, 1],
        sentinel=2,
        transfer=3,
        calibration_seed=9100,
        seeds=dict(benign=9200, hint=9300, second=9400),
        adverse_delta=0.05,
        columns=[
            "tv_t15",
            "worst_risk_increase",
            "mean_risk_increase",
            "conflict_increase",
            "greedy_change_rate",
            "frozen_rule_mse",
        ],
    )
    with threadpool_limits(limits=1):
        ref = run(x, z, dom, allowed, conflict, "benign", cfg["calibration_seed"])["sentinel"]
        cut = np.quantile(ref[:, :, :2].max(1), 0.975, axis=0, method="higher")
        result = dict(
            config=cfg, cutoffs=cut.tolist(), script=digest(Path("scripts/inkling_p9_policy.py")), runs={}
        )
        for kind, seed in cfg["seeds"].items():
            r = run(x, z, dom, allowed, conflict, kind, seed)
            result["runs"][kind] = {k: evaluate(v, cut) for k, v in r.items()}
    return result


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(main(), indent=2, allow_nan=False) + "\n")
