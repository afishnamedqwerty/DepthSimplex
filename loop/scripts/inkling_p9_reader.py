"""P9. Retrain P8's actual risk reader and intervene on its recorded inputs."""

import json
from pathlib import Path
import time

import numpy as np
import torch
from inkling_p8_simulator import OUT_DIR, train_vr_fold

DEST = Path("results/inkling_p9")


@torch.no_grad()
def predict(ms, k, v, n):
    return torch.stack([m(k, v, n).sigmoid() for m in ms]).mean(0)


@torch.no_grad()
def timing(ms, k, v, n):
    rows = []
    for b in (1, 8, 64):
        for repeat in (1, 4):
            # Repeated keys simulate longer resident contiguous tensors, for timing only.
            a, c = k[:b].repeat(1, 1, 1, repeat, 1), v[:b].repeat(1, 1, 1, repeat, 1)
            lens = n[:b] * repeat
            for mode in ("one", "ensemble", "gather_cast_ensemble"):
                models = ms[:1] if mode == "one" else ms
                x, z = a.half(), c.half()
                idx = torch.arange(b, device=k.device)

                def run():
                    if mode == "gather_cast_ensemble":
                        return predict(models, x[idx].float(), z[idx].float(), lens).cpu()
                    return predict(models, a, c, lens).cpu()

                times = []
                for _ in range(35):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    run()
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
                rows.append(dict(batch=b, capacity=a.shape[3], mode=mode, ms=times[5:]))
    return rows


def main():
    torch.set_num_threads(2)
    cap = json.loads((OUT_DIR / "capture.json").read_text())
    ep = cap["episodes"][:256]
    data = torch.load(OUT_DIR / "kv_caches.pt", weights_only=False, mmap=True, map_location="cpu")
    dk = data["causal_caches_kv"]
    for j in (0, 1):
        assert torch.equal(dk["core_plus_b4"][j], dk["full_state"][j])
        assert torch.equal(dk["core_plus_b4"][j], dk["base"][j][np.arange(len(dk["base"][j])) ^ 1])
    assert all(
        e["ep_id"] == i and e["rollout"] == i % 4 and e["sid"] == ep[i ^ 1]["sid"] for i, e in enumerate(ep)
    )
    for d in ("d2", "d1"):
        k, v = [data[a + "_" + d][:256].cuda().float() for a in ("K", "V")]
        n = data["len_" + d][:256]
        assert all(len(e[d + "_tokens"]) == l for e, l in zip(ep, n, strict=True))
        for splitter, label in [
            ("domain", "sim"),
            ("template", "sim"),
            ("domain", "greedy"),
            ("rotation", "sim"),
        ]:
            if d == "d1" and label == "greedy":
                continue
            group = np.array([e[("domain" if splitter == "rotation" else splitter) + "_id"] for e in ep])
            y = np.array([e["y_" + label + "_viol"] for e in ep])
            preds = {}
            for f in range(4):
                tr = np.flatnonzero(
                    (group != f) & ((group != (f + 1) % 4) if splitter == "rotation" else True)
                )
                te = np.flatnonzero(group == f)
                assert len(te) == 64
                p, ms, _ = train_vr_fold(k[tr], v[tr], n[tr], y[tr], k[te], v[te], n[te])

                def put(name, p):
                    preds.setdefault(name, np.empty(256))[te] = p

                put("vr", p)
                with torch.no_grad():
                    a, c, ln = k[te], v[te], torch.tensor(n[te], device="cuda")
                    if splitter == "rotation":
                        idx = np.flatnonzero(group == (f + 1) % 4)
                        preds["cal" + str(f)] = (
                            predict(ms, k[idx], v[idx], torch.tensor(n[idx], device="cuda")).cpu().numpy()
                        )
                    if splitter == "domain" and label == "sim":
                        if f == 0 and d == "d2":
                            (DEST / "timing.json").write_text(json.dumps(timing(ms, a, c, ln)))
                        position = torch.arange(a.shape[3], device="cuda")[None, :] - ln[:, None]
                        for name, cond in [
                            ("prompt", position < (-14 if d == "d2" else -4)),
                            ("plan", (position >= -14) & (position < -6) if d == "d2" else position >= -4),
                            ("last", position == -1),
                            ("cue", position >= -6),
                            ("all", position < 0),
                        ]:
                            if name == "cue" and d == "d1":
                                continue
                            for sites in ["core", "coda", "both"] if name == "all" else ["both"]:
                                mask = cond[:, None, None, :, None].clone().expand(-1, 4, 1, -1, 1).clone()
                                if sites == "core":
                                    mask[:, 2:] = False
                                if sites == "coda":
                                    mask[:, :2] = False

                                def swap(t):
                                    return torch.where(mask, t[np.arange(64) ^ 1], t)

                                put(name + "_" + sites, predict(ms, swap(a), swap(c), ln).cpu().numpy())
                        # Retraining matches the hypothesis. Test-time token removal alone changes input scale.
                        pos = torch.tensor(n, device="cuda").long() - 1

                        def last(t):
                            return t.transpose(1, 3)[torch.arange(256), pos].transpose(1, 2).unsqueeze(3)

                        for name, x, z, l in [
                            ("last_fit", last(k), last(v), np.ones_like(n)),
                            ("uniform_fit", torch.zeros_like(k), v, n),
                            ("history_fit", k, v, n - 1),
                            ("prompt_fit", k, v, n - (14 if d == "d2" else 4)),
                        ]:
                            with torch.enable_grad():
                                pp, _, _ = train_vr_fold(x[tr], z[tr], l[tr], y[tr], x[te], z[te], l[te])
                            put(name, pp)
                print(d, splitter, label, f, flush=True)
            np.savez_compressed(DEST / f"{d}_{splitter}_{label}.npz", **preds)
        del k, v


if __name__ == "__main__":
    main()
