"""Decode compositional evidence from the reconstructed Inkling attention values."""

import torch
from torch.nn import functional as F

from inkling_context_forks import positions
from inkling_heldout_sources import SYMBOLS
from inkling_summed_trace import PATHS, POSTERIORS, PREFIXES, SCHEDULES, fit_chart, projected_endpoint, replay, semantic_chart
from inkling_used_evidence import weighted_reads

EXTRA = ("head64", "two_head", "two_head_bf16")


def view_fit(views, shape, rounded):
    _, kv, n, width = shape
    matrices, measurements = [], []
    for weights, total in views:
        batch, heads, _ = weights.shape
        w = weights.reshape(batch, kv, heads // kv, n).double()
        observed = total.bfloat16() if rounded else total
        h = observed.reshape(batch, kv, heads // kv, width).double()
        matrices.append(w)
        measurements.append(h)
    a, y = torch.cat(matrices, dim=-2), torch.cat(measurements, dim=-2)
    s = torch.linalg.svdvals(a)
    fitted = torch.linalg.pinv(a, rtol=1e-12) @ y
    return fitted, (s[..., 0] / s[..., -1].clamp_min(1e-16)).max(1).values


def template_design():
    tokens = F.one_hot(SYMBOLS, 3).float()
    context = F.one_hot(3 * SYMBOLS[:, 0] + SYMBOLS[:, 1], 9).float()
    current = tokens[:, -1]
    previous = POSTERIORS[:, 1]
    return {
        "additive": tokens.flatten(1),
        "context": torch.cat((context, current), dim=1),
        "belief_interaction": torch.cat((context, current, (current[:, :, None] * previous[:, None, :]).flatten(1)), dim=1),
    }


def train_templates(x, values, fit):
    xf, yf = x[fit], values[fit]
    mx, my = xf.mean(0), yf.mean(0)
    z = xf - mx
    cov = z.T @ z + .08 * torch.eye(z.shape[1], device=z.device)
    return (x - mx) @ torch.linalg.solve(cov, z.T @ (yf - my)) + my


def encode(pool, used, slots, fit):
    x, u = [], []
    for slot in slots:
        v = pool[slot][:, :, 2].float().flatten(1)
        center = v[fit].mean(0)
        scale = (v[fit] - center).norm(dim=1).mean().clamp_min(1e-5)
        x.append((v - center) / scale)
        u.append((used[slot][:, :, 2].float().flatten(1) - center) / scale)
    return torch.cat(x, 1), torch.cat(u, 1)


def recognize(bank, actual, fit, design, context):
    x = design.to(bank)
    templates = train_templates(x, bank, fit)
    distances = torch.cdist(actual, templates, compute_mode="donot_use_mm_for_euclid_dist")
    nearest = distances.argmin(dim=1)
    allowed = torch.tensor([[s.startswith(label) for s in PREFIXES] for label in context], device=x.device)
    limited = distances.masked_fill(~allowed, torch.inf)
    v, k = limited.topk(2, largest=False, dim=1)
    errors = []
    for i in torch.where(fit)[0].tolist():
        hold = fit.clone()
        hold[i] = False
        reference = train_templates(x, bank, hold)[i]
        errors.append((reference - bank[i]).norm())
    cutoff = float(torch.quantile(torch.stack(errors), .95) * 1.1)
    ratio = v[:, 0] / v[:, 1].clamp_min(1e-8)
    held = [PREFIXES[j] for j in k[:, 0].tolist()]
    free = [PREFIXES[j] for j in nearest.tolist()]
    accepted = (v[:, 0] <= cutoff) & (ratio <= .95)
    belief = POSTERIORS[k[:, 0].cpu(), -1]
    return dict(conditional=held, independent=free,
                accepted=accepted.tolist(), residual=v[:, 0].tolist(), ratio=ratio.tolist(), cutoff=cutoff,
                inferred_exact_belief=belief.tolist())


@torch.no_grad()
def audit_case(model, reader, heads, slots, data):
    names, row, start, observer, pool, keep, truth, token, scan_cache = data
    second_measurement = {}
    def tap(slot):
        def observe(weights, gate, matrix, used):
            second_measurement[slot] = (weights, weighted_reads(weights, used).sum(1))
        return observe
    reader.forward(token, scan_cache, positions(row),
                   source={(s, "values"): observer.values[s]["direct"] for s in slots},
                   alpha=torch.zeros(len(reader.layers), device=model.device), capture=False,
                   observers={s: tap(s) for s in slots})
    new_payload = {m: {} for m in EXTRA}
    sensor = {}
    for s in slots:
        reference = observer.values[s]["direct"]
        anchor = observer.values[s]["home"]
        sensor[s] = {}
        views = [observer.sums[s], second_measurement[s]]
        for name, count, rounded in (("head64", 1, False), ("two_head", 2, False), ("two_head_bf16", 2, True)):
            est, condition = view_fit(views[:count], reference.shape, rounded)
            new_payload[name][s] = est.to(reference)
            err = (new_payload[name][s].float() - reference.float()).flatten(1).norm(dim=1)
            scale = (reference.float() - anchor.float()).flatten(1).norm(dim=1).clamp_min(1e-8)
            sensor[s][name] = dict(condition=condition.tolist(), relative_payload_error=(err / scale).tolist())
    fit = fit_chart(pool, slots, keep)
    design = template_design()
    evidence = {}
    predictions = {}
    old_payload = {m: {s: observer.values[s][m] for s in slots} for m in ("direct", "head", "rounded_head", "rank12")}
    for method, used in (old_payload | new_payload).items():
        chart = semantic_chart(used, slots, fit, truth)
        prior = ["".join(row["symbol"][i] for row in chart[:2]) for i in range(len(truth))]
        train, measured = encode(pool, used, slots, keep)
        evidence[method] = dict(
            baseline=chart, conditional={key: recognize(train, measured, keep, x, prior) for key, x in design.items()},
            context=prior,
        )
        if method in new_payload:
            stages = replay(model, reader, row, heads, start, slots, used, physical=True)
            predictions[method] = [projected_endpoint(q).reshape(len(SCHEDULES), len(PATHS), 6).tolist() for q in stages]
    return dict(**names, evidence=evidence, forecasts=predictions, sensors=sensor)
