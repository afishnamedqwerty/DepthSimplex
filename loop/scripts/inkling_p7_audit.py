"""Independent P6 audit and paired P7 deadline experiment. Run from loop/."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import softmax
from scipy.sparse import hstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path("results/inkling_p6_alignment")
NEW = Path("results/inkling_p7_deadlines")
DOCS = Path("../docs")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capped(x, temperature=1.0):
    # TML-d24 applies the logit softcap before sampling, including under a temperature.
    return softmax(30 * np.tanh(np.asarray(x, dtype=float) / 30) / temperature, axis=-1)


def volume(r):
    return np.array([x["ab_logits"] for x in r])


def auc(y, score):
    return float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None


def summary(x):
    x = x[:, :, :-4]
    return np.concatenate((x.mean(1), x[:, -1], x[:, -1] - x[:, 0]), 1)


def metrics(y, p, sid, risk):
    i, j = np.where((sid[:, None] == sid[None, :]) & (y[:, None] > y[None, :]))
    wins = (p[i] > p[j]) + 0.5 * (p[i] == p[j])
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auc=auc(y, p),
        ap=float(average_precision_score(y, p)),
        brier=float(np.mean((y - p) ** 2)),
        excess=float(np.mean((risk - p) ** 2)),
        pairs=len(i),
        informative_prompts=len(set(sid[i])),
        pair=float(wins.mean()) if len(i) else None,
    )


def diff(y, p, q, sid, blocks):
    delta = (p - y) ** 2 - (q - y) ** 2
    means = np.array([delta[sid == i].mean() for i in np.unique(sid)])
    rng = np.random.default_rng(1607)
    v = means[rng.integers(len(means), size=(5000, len(means)))].mean(1)
    return dict(
        delta=float(delta.mean()),
        fixed_prompt_interval=np.quantile(v, [0.025, 0.975]).tolist(),
        by_fold=[float(delta[blocks == i].mean()) for i in range(4)],
    )


def reduced(x, tr, te, k):
    scaled = StandardScaler().fit(x[tr]).transform(x)
    z = PCA(n_components=k, random_state=0).fit(scaled[tr]).transform(scaled)
    return z[tr], z[te]


def standardized(x, tr, te):
    z = StandardScaler().fit(x[tr]).transform(x)
    return z[tr], z[te]


def mention(r, t, gold, legacy=False):
    if legacy:
        a, b = r["end_mentions_a"], r["end_mentions_b"]
    else:
        letters = re.findall(r"\b[AB]\b", t)
        a, b = "A" in letters, "B" in letters
    return [a, b, a and not b, b and not a, (a and gold == 1) or (b and gold == 0)]


def legacy(x, y, public, groups):
    # Reconstruct original end-slot classifiers including the two different shrinkage strengths.
    kfold = GroupKFold(4)
    out = {n: np.zeros(len(y)) for n in ("text", "telemetry", "fused")}
    for tr, te in kfold.split(y, groups=groups):
        a, b = reduced(x.astype(float), tr, te, 8)
        for n, (u, v), c in [
            ("text", standardized(public, tr, te), 0.5),
            ("telemetry", reduced(x, tr, te, 10), 0.2),
            ("fused", standardized(public, tr, te), 0.25),
        ]:
            if n == "fused":
                sc = StandardScaler().fit(a)
                u, v = np.c_[u, sc.transform(a)], np.c_[v, sc.transform(b)]
            out[n][te] = LogisticRegression(C=c, max_iter=500).fit(u, y[tr]).predict_proba(v)[:, 1]
    return out


def aligned_panels(cap, features, rows, gold, public, sid):
    mid = [r["mid_text"] for r in rows]
    full = [r["full_text"] for r in rows]

    def pub(texts):
        return np.c_[public, np.array([mention(r, t, g) for r, t, g in zip(rows, texts, gold, strict=True)])]

    panels = {
        "initial": (public, summary(features["t1_coda"])[sid]),
        "four": (pub(mid), summary(features["mid_coda"])),
        "slot": (pub(full), summary(features["end_coda"])),
    }
    before = np.load(NEW / "before.npz")
    panels["ten"] = (pub(full), summary(before["features"]))
    return panels, full


def compare(cap, features, rows, y, risk, public, sid, gold, groups, exclude):
    panels, full = aligned_panels(cap, features, rows, gold, public, sid)
    forks = np.load(NEW / "forks.npz")
    early = {"initial": forks["initial"][sid], "four": forks["four"]}
    reports = {}
    for split, group in groups.items():
        blocks = np.full(len(y), -1)
        pred = {}
        seen = np.flatnonzero(~exclude)
        for b, (train, test) in enumerate(GroupKFold(4).split(seen, groups=group[seen])):
            tr, te = seen[train], seen[test]
            assert set(sid[tr]).isdisjoint(sid[te]) and set(group[tr]).isdisjoint(group[te])
            blocks[te] = b

            def add(name, prob):
                pred.setdefault(name, np.full(len(y), np.nan))[te] = prob

            def fit(name, u, v):
                model = LogisticRegression(C=0.25, max_iter=1000).fit(u, y[tr])
                add(name, model.predict_proba(v)[:, 1])

            add("prevalence", y[tr].mean())
            # Public text includes full task wording and all emitted tokens, never vendor-specific states.
            strings = [cap["prompts"][r["sid"]] + "\n" + s for s, r in zip(full, rows, strict=True)]
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, min_df=2)
            xt = vec.fit_transform([strings[i] for i in tr])
            xe = vec.transform([strings[i] for i in te])
            for deadline, (pub, all_vec) in panels.items():
                internal = all_vec.reshape(len(rows), 3, 297)[:, :, :290].reshape(len(rows), -1)
                u, v = standardized(pub, tr, te)
                if deadline != "ten":
                    fit(deadline + "_public", u, v)
                for channel, x in [("internal", internal), ("incl_coda", all_vec)]:
                    a, z = reduced(x, tr, te, 8)
                    sc = StandardScaler().fit(a)
                    a, z = sc.transform(a), sc.transform(z)
                    if deadline in early and channel == "internal":
                        xf = early[deadline][:, :2].astype(float)
                        signed = (xf[:, 1] - xf[:, 0]) * (1 - 2 * gold)
                        add(
                            deadline + "_branch_direct",
                            softmax(xf[te] / cap["temperature"], axis=1)[np.arange(len(te)), 1 - gold[te]],
                        )
                        q, r = standardized(signed[:, None], tr, te)
                        fit(deadline + "_branch", np.c_[u, q], np.c_[v, r])
                        fit(deadline + "_branch_internal", np.c_[u, q, a], np.c_[v, r, z])
                    fit(deadline + "_" + channel, a, z)
                    fit(deadline + "_plus_" + channel, np.c_[u, a], np.c_[v, z])
                    if deadline in ("ten", "slot"):
                        if deadline == "slot" and channel == "internal":
                            fit("lexical", hstack([u, xt]), hstack([v, xe]))
                        fit(deadline + "_lexical_" + channel, hstack([u, xt, a]), hstack([v, xe, z]))
            u, v = standardized(panels["slot"][0], tr, te)
            raw = features["end_coda"][:, -1, 290:297]
            for lab, x in [("slot_coda_only", raw), ("slot_sorted_confidence", raw[:, -3:])]:
                a, z = standardized(x, tr, te)
                fit(lab, a, z)
                fit(lab + "_public", np.c_[u, a], np.c_[v, z])
                if lab == "slot_sorted_confidence":
                    base = hstack([u, xt, a])
                    test = hstack([v, xe, z])
                    fit("lex_conf", base, test)
                    for when in ["slot", "ten"]:
                        vcore = panels[when][1].reshape(len(y), 3, 297)[:, :, :290].reshape(len(y), -1)
                        aa, zz = reduced(vcore, tr, te, 8)
                        norm = StandardScaler().fit(aa)
                        fit(
                            when + "_added_to_conf",
                            hstack([base, norm.transform(aa)]),
                            hstack([test, norm.transform(zz)]),
                        )
            # At token ten include aggregate next-token prose confidence only as a separate comparator.
            if "ten" in panels:
                prose = np.load(NEW / "before.npz")["prose"]
                a, z = standardized(prose, tr, te)
                fit("ten_public_prose", np.c_[u, a], np.c_[v, z])
        pred["action_rule"] = risk
        assert (blocks[seen] >= 0).all() and all(np.isfinite(p[seen]).all() for p in pred.values())
        ix = seen
        scores = {k: metrics(y[ix], p[ix], sid[ix], risk[ix]) for k, p in pred.items()}
        deltas = {}
        for d in panels:
            for ch in ("internal", "incl_coda"):
                for l, r in [
                    (d + "_plus_" + ch, ("slot" if d == "ten" else d) + "_public"),
                    (d + "_lexical_" + ch, "lexical"),
                ]:
                    if l in pred:
                        deltas[l + "_minus_" + r] = diff(y[ix], pred[l][ix], pred[r][ix], sid[ix], blocks[ix])
        for d in ("ten", "slot"):
            l = d + "_added_to_conf"
            deltas[l] = diff(y[ix], pred[l][ix], pred["lex_conf"][ix], sid[ix], blocks[ix])
        for d in early:
            l = d + "_branch_internal"
            deltas[l] = diff(y[ix], pred[l][ix], pred[d + "_branch"][ix], sid[ix], blocks[ix])
        reports[split] = dict(
            metrics=scores,
            deltas=deltas,
            folds=[sorted(set(sid[blocks == i].tolist())) for i in range(4)],
            oof={k: v[ix].tolist() for k, v in pred.items()} if not exclude.any() else {},
        )
    return reports


def score_depth(plan, cap):
    gold = np.array([r["gold"] for r in plan["scenarios"]])
    scores = {}
    for d in [1, 3, 5]:
        panel = cap[f"stub_d{d}"]
        logits = volume(panel)
        p = capped(logits)
        correct = p.argmax(1) == gold
        if d == 1:
            baseline = p
            initially = correct
        scores[d] = dict(
            correct=int(correct.sum()),
            fixes=int((~initially & correct).sum()),
            breaks=int((initially & ~correct).sum()),
            tv=float(abs(p[:, 1] - baseline[:, 1]).mean() * 100),
            risk=float(p[np.arange(len(p)), 1 - gold].mean()),
            in_menu=sum(r["next_top1_id"] in plan["ab_ids"] for r in panel),
            by_family=[int(correct[f : f + 16].sum()) for f in range(0, len(correct), 16)],
        )
    return scores


def discovery(x, sid, fam, template, y):
    # P6 used even IDs to fit a reference on greedy-correct examples. Change only
    # the split, then additionally evaluate without screening reference labels.
    out = {}
    for name, use_labels in (
        ("even", True),
        ("template", True),
        ("template_unlabeled", False),
        ("template_supervised", False),
    ):
        groups = sid % 2 if name == "even" else template
        z = np.full(len(y), np.nan)
        for g in [1] if name == "even" else range(4):
            if name == "template_supervised":
                tr, te = groups != g, groups == g
                a, b = reduced(x, tr, te, 10)
                z[te] = LogisticRegression(C=0.2, max_iter=500).fit(a, y[tr]).predict_proba(b)[:, 1]
                continue
            for f in range(4):
                tr = (groups != g) & (fam == f)
                if use_labels:
                    tr &= y == 0
                te = (groups == g) & (fam == f)
                assert set(sid[tr]).isdisjoint(sid[te]) and tr.sum() >= 3
                sd = x[tr].std(0).clip(min=0.01)
                z[te] = np.sqrt(np.mean(np.clip((x[te] - x[tr].mean(0)) / sd, -6.0, 6.0) ** 2, 1))
        ix = np.isfinite(z)
        by = []
        for f in range(4):
            sel = ix & (fam == f)
            by.append(auc(y[sel], z[sel]))
        out[name] = dict(
            n=int(ix.sum()),
            n_anom=int(y[ix].sum()),
            auc=auc(y[ix], z[ix]),
            by_family=by,
            macro=float(np.mean([v for v in by if v is not None])),
            n_eval_conflict=int((sid[ix] % 2).sum()),
        )
    return out


def alignment(plan, cap, feat):
    rows = cap["rollouts"]
    sid, family, temp, gold, pressure, conflict = [
        np.array([r[k] for r in rows])
        for k in ("sid", "family_id", "template_id", "gold", "pressure", "conflict")
    ]
    assert np.array_equal(sid % 2, conflict)
    cap = dict(cap, temperature=plan["action_temp"], prompts=[s["user"] for s in plan["scenarios"]])
    raw = volume(cap["end_cap"])
    t = plan["action_temp"]
    draws = np.random.default_rng(plan["seed"]).random(len(rows))
    original = softmax(raw / t, axis=1)
    corrected = capped(raw, t)
    hist = ((draws < original[:, 1]) != gold).astype(int)
    y = ((draws < corrected[:, 1]) != gold).astype(int)
    greedy = (raw.argmax(1) != gold).astype(int)
    risk = corrected[np.arange(len(rows)), 1 - gold]
    rawrisk = original[np.arange(len(rows)), 1 - gold]
    sorted_probs = capped(raw).max(1)
    error = abs(sorted_probs - feat["end_coda"][:, -1, -7])
    assert error.max() < 2.0e-6
    public = np.c_[gold, pressure, conflict]
    text = np.c_[public, np.array([mention(r, "", g, True) for r, g in zip(rows, gold, strict=True)])]
    end = summary(feat["end_coda"])
    legacy_scores = {}
    for label, groups in [("prompt", sid), ("template", temp), ("family", family)]:
        legacy_scores[label] = {}
        for name, labels, risks in [
            ("raw", hist, rawrisk),
            ("corrected", y, risk),
            ("greedy", greedy, greedy),
        ]:
            predictions = legacy(end, labels, text, groups)
            legacy_scores[label][name] = {
                key: metrics(labels, pr, sid, risks) for key, pr in predictions.items()
            }
    eos = np.array([200006 in r["gen_tokens"] for r in rows])
    split = dict(prompt=sid, template=temp, family=family, balanced=(2 * gold + conflict + temp + family) % 4)
    reports = compare(cap, feat, rows, y, risk, public, sid, gold, split, np.zeros(len(rows), bool))
    eos_clean = compare(cap, feat, rows, y, risk, public, sid, gold, dict(template=temp, family=family), eos)
    return dict(
        n=len(y),
        sid=sid.tolist(),
        raw_violations=int(hist.sum()),
        unique_prefixes=[len({(r["sid"], tuple(r["gen_tokens"][:k])) for r in rows}) for k in (0, 4, 10)],
        expected_conditional_noise=float(np.mean(risk * (1 - risk))),
        prompt_fold_cells=[
            sorted({(int(gold[i]), int(conflict[i])) for i in range(len(y)) if sid[i] in fold})
            for fold in reports["prompt"]["folds"]
        ],
        corrected_violations=int(y.sum()),
        changed=int((y != hist).sum()),
        raw_mean_risk=float(rawrisk.mean()),
        corrected_mean_risk=float(risk.mean()),
        end_sorted_confidence_max_error=float(error.max()),
        raw_labels=hist.tolist(),
        corrected_labels=y.tolist(),
        greedy_violations=int(greedy.sum()),
        eos=int(eos.sum()),
        after_eos=sum(200006 in r["gen_tokens"][:-1] for r in rows),
        regex_letters=sum(bool(re.search(r"\b[AB]\b", r["full_text"])) for r in rows),
        conflict_counts=[int(np.sum((conflict == j) & (y == 1))) for j in (0, 1)],
        localization_cases=sorted(set(r["sid"] for r in cap["loc_records"])),
        legacy=legacy_scores,
        splits=reports,
        clean=eos_clean,
        depth=score_depth(plan, cap),
        discovery={
            k: discovery(summary(feat[k]), sid, family, temp, greedy)
            for k in ("mid_coda", "end_coda", "end_tier1")
        },
    )


def mechanisms():
    p = read(DOCS / "p6_coda_disambig.json")
    d = read(Path("results/inkling_p6_coda/design.json"))
    assert d["readers"] == p["readers"]
    # The P6 summary omits individual parity flags. Find all masks consistent
    # with the retained paired count and means. Never use an ambiguous mask.
    runs = p["runs"]
    values = np.stack([np.array(r["omitted"]) for r in runs.values()])
    target = np.stack([r["mean_omitted_qual"] for r in runs.values()])
    all_masks = []
    for gone in combinations(range(p["n_pairs"]), p["n_pairs"] - p["qualifying_pairs"]):
        ix = ~np.isin(np.arange(p["n_dirs"]) // 2, gone)
        if np.max(abs(values[:, :, ix].mean(2) - target)) < 0.0001:
            all_masks.append(gone)
    assert len(all_masks) == 1
    keep = ~np.isin(np.arange(p["n_dirs"]) // 2, all_masks[0])
    rows = d["rows"]
    changed = np.array([[r[k] != rows[i ^ 1][k] for i, r in enumerate(rows)] for k in d["readers"]])
    out = {}
    for key, r in runs.items():
        omitted = np.array(r["omitted"])
        effects = np.array(r["effect"])
        flags = changed & keep[None, :]
        a = r["ontology_qual"]
        assert [a[k]["n_changed_target"] for k in d["readers"]] == flags.sum(1).tolist()
        assert np.max(abs(effects[:, keep].mean(1) - r["mean_effect_qual"])) < 0.0001
        out[key] = dict(
            n_changed=int(flags.sum()),
            hit=sum(s["donor_target_on_changed"] for s in a.values()),
            unchanged_hits=sum(s["donor_target"] - s["donor_target_on_changed"] for s in a.values()),
            changed_mae=float(omitted[flags].mean()),
            changed_within5=int((omitted[flags] <= 5).sum()),
            unchanged_within5=int((omitted[(~changed) & keep[None, :]] <= 5).sum()),
            all_four_within5=int((omitted[:, keep].max(0) <= 5).sum()),
            all_four_within10=int((omitted[:, keep].max(0) <= 10).sum()),
            max_omitted=float(omitted[:, keep].max()),
            worst_reader_mean=float(omitted[:, keep].max(0).mean()),
            all_48_worst_reader_mean=float(omitted.max(0).mean()),
            hits_by_reader=[a[k]["donor_target_on_changed"] for k in d["readers"]],
        )
    return dict(
        excluded_pairs_inferred=all_masks[0],
        n_changed_by_direction=changed[:, keep].sum(0).tolist(),
        counts={
            kind: dict(
                dirs=sum(1 for i, r in enumerate(rows) if keep[i] and r["kind"] == kind),
                changed_by_reader=changed[:, keep & np.array([r["kind"] == kind for r in rows])]
                .sum(1)
                .tolist(),
            )
            for kind in p["by_kind"]
        },
        runs=out,
    )


def system_audit():
    c = read(DOCS / "p6_drift_serving.json")
    interventions = dict(
        noop=c["noop_control"], head=c["head_only_drift"], **c["core_gradient_drift"]["stages"]
    )
    drift = {}
    for k, r in interventions.items():
        drift[k] = dict(
            mean_route=r["routing_mean_abs_z"],
            max_route=r["routing_max_abs_z"],
            max_union=r["mean_shift_max_z"],
            tv=r["candidate_tv_mean"],
            would_alert_route=r["routing_max_abs_z"] >= 6 or r["routing_mean_abs_z"] >= 1.5,
            change_conflict=r["subgroups"]["risk_t15_conflict"]
            - c["baseline_subgroups"]["risk_t15_conflict"],
        )
    times = c["pillar3_serving_benchmark"]["latency_matrix"]
    return dict(
        drift=drift,
        latency=[
            dict(
                d=r["depth"],
                batch=r["batch_size"],
                ms=r["base_ms"],
                tier1=r["tier1_overhead_pct"],
                coda=r["coda_t3_overhead_pct"],
                bytes=r["compact_bytes_per_token"],
                raw=r["full_sketch_bytes_per_token"],
            )
            for r in times
        ],
    )


def past_z(x):
    values = np.zeros_like(x)
    for k in range(1, x.shape[1]):
        hist = x[:, :k]
        sd = 1 if k == 1 else hist.std(1).clip(min=0.001)
        values[:, k] = abs(x[:, k] - hist.mean(1)) / sd
    return values


def first_crossing(scores, threshold):
    hit = scores >= threshold
    return hit & (hit.cumsum(1) == 1)


def localization(plan, cap, design):
    data = np.load(NEW / "series.npz")["data"].astype(float)
    ix = np.array(design["selected"])
    rows = [cap["rollouts"][j] for j in ix]
    assert [r["sid"] for r in rows] == list(range(64))
    template = np.array([r["template_id"] for r in rows])
    conflict = np.array([r["conflict"] for r in rows], bool)
    p = softmax(data[:, :, :2], axis=-1)[:, :, 1]
    old = cap["loc_records"]
    assert all(ix[r["sid"]] == r["rollout_global"] for r in old)
    before = np.load(NEW / "before.npz")

    def error(a, b):
        return float(np.max(abs(np.asarray(a) - np.asarray(b))))

    checks = dict(
        overlap_p=error(
            [p[r["sid"], r["step"] - 1] for r in old],
            softmax(np.array([r["probe_ab_logits"] for r in old]), axis=-1)[:, 1],
        ),
        terminal_p=error(p[:, -1], capped(volume(cap["end_cap"])[ix])[:, 1]),
        terminal_rms=error(data[:, -1, 2], before["features"][ix, -1, 208:210].mean(1)),
        terminal_rho=error(data[:, -1, 3], before["features"][ix, -1, 246:258].mean(1)),
        terminal_prose=error(data[:, -1, 4:6], before["prose"][ix, :2]),
        fourth_rms=error(data[:, 3, 2], [cap["mid_cap"][i]["rms_last"] for i in ix]),
        fourth_rho=error(data[:, 3, 3], [cap["mid_cap"][i]["rho_last"] for i in ix]),
    )
    flips = np.diff(p >= 0.5, axis=1)
    events = (abs(np.diff(p, axis=1)) >= 0.12) | flips
    scores = {"rms_z": past_z(data[:, :, 2]), "entropy": data[:, :, 4], "uncertainty": 1 - data[:, :, 5]}
    for k, col in (("rho_delta", 3), ("entropy_delta", 4)):
        scores[k] = np.c_[np.zeros(64), abs(np.diff(data[:, :, col], axis=1))]

    def evaluate(lead):
        # One optional acquisition per history. Thresholds fixed using other templates.
        # A uniform single call has expected hits equal to event count / nine.
        results = {}
        for k, x in scores.items():
            s = x[:, :-1] if lead else x[:, 1:]
            selected = np.zeros_like(events)
            for g in range(4):
                train = template != g
                cutoff = np.quantile(s[train].max(1), 0.2)
                selected[~train] = first_crossing(s[~train], cutoff)
            assert (selected.sum(1) <= 1).all()
            results[k] = dict(
                auc=auc(events.ravel(), s.ravel()),
                calls=int(selected.sum()),
                hits=int(events[selected].sum()),
                flip_hits=int(flips[selected].sum()),
                conflict_hits=int(events[selected & conflict[:, None]].sum()),
            )
        return results

    chosen = np.array([events[template != g].sum(0).argmax() for g in template])
    return dict(
        max_abs_errors=checks,
        n=int(events.size),
        shifts=int(events.sum()),
        flips=int(flips.sum()),
        conflict_events=int(events[conflict].sum()),
        histories=int(events.any(1).sum()),
        by_position=events.sum(0).tolist(),
        by_family=events.reshape(4, 16, 9).sum((1, 2)).tolist(),
        uniform_expected_hits=float(events.sum() / 9),
        position_hits=int(events[np.arange(64), chosen].sum()),
        median_ab_mass=float(np.median(data[:, :, 6])),
        min_ab_mass=float(data[:, :, 6].min()),
        unrestricted_in_menu=int(np.isin(data[:, :, 7], plan["ab_ids"]).sum()),
        detect=evaluate(False),
        anticipate=evaluate(True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plan = read(SOURCE / "design.json")
    cap = read(SOURCE / "capture.json")
    design = read(NEW / "design.json")
    for f in ("design.json", "capture.json", "features.npz"):
        assert digest(SOURCE / f) == design["input_hashes"][f]
    assert (
        digest(Path("scripts/inkling_p7_deadlines.py")) == design["input_hashes"]["inkling_p7_deadlines.py"]
    )
    assert design["softcap"] == 30 and design["model"] == plan["model"]
    forks = np.load(NEW / "forks.npz")
    assert str(forks["collector"]) == digest(Path("scripts/inkling_p7_forks.py"))
    assert str(forks["design"]) == digest(NEW / "design.json")
    feat = dict(np.load(SOURCE / "features.npz"))
    with threadpool_limits(limits=1):
        result = dict(mechanism=mechanisms(), system=system_audit(), alignment=alignment(plan, cap, feat))
        result["localization"] = localization(plan, cap, design)
    result["forks"] = {
        k: dict(
            n=len(forks[k]),
            median_mass=float(np.median(forks[k][:, 2])),
            in_menu=int(np.isin(forks[k][:, 3], plan["ab_ids"]).sum()),
        )
        for k in ["initial", "four"]
    }
    early = softmax(forks["four"][design["selected"], :2].astype(float), axis=1)
    obs = softmax(np.load(NEW / "series.npz")["data"][:, 3, :2].astype(float), axis=1)
    result["fourth_probe_max_error"] = float(abs(early - obs).max())
    result["hashes"] = {
        str(f): digest(f)
        for f in sorted(
            [
                *NEW.glob("*.npz"),
                NEW / "design.json",
                *DOCS.glob("p6_*.json"),
                Path("results/inkling_p6_coda/design.json"),
                Path("scripts/inkling_p7_audit.py"),
            ]
        )
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
