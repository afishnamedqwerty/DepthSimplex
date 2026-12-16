"""Append the P6 choice cue on isolated branches at t0 and t4. Preserve original histories."""

from pathlib import Path
import numpy as np
import torch
from inkling_p7_deadlines import batches, budget, float32_arithmetic, load_runner, SOURCE
from inkling_p7_audit import NEW, digest, read


@torch.no_grad()
def main():
    plan = read(SOURCE / "design.json")
    spec = read(NEW / "design.json")
    for name in ("capture.json", "design.json"):
        assert digest(SOURCE / name) == spec["input_hashes"][name]
    rows = read(SOURCE / "capture.json")["rollouts"]
    assert read(Path("runs/inkling_chat_pilot/manifest.json"))["commit"] == spec["model"]
    assert not (NEW / "forks.npz").exists()
    model, tok = load_runner(cpu_expert_layers=tuple(range(6)))
    model.eval()
    float32_arithmetic(model)
    assert tok.encode(" Final choice:", add_special_tokens=False) == spec["suffix"]
    assert model.logit_softcap.softcap == spec["softcap"]
    seqs = [s["t1_tokens"] + spec["suffix"] for s in plan["scenarios"]]
    seqs += [plan["scenarios"][r["sid"]]["t1_tokens"] + r["gen_tokens"][:4] + spec["suffix"] for r in rows]
    out = np.empty((len(seqs), 4), np.float32)
    with budget(model, 3):
        for b, ix in enumerate(batches(seqs)):
            t = torch.tensor([seqs[i] for i in ix], device=model.device)
            z = model(input_ids=t, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            out[ix, :2] = z[:, plan["ab_ids"]].cpu().numpy()
            out[ix, 2] = z.softmax(-1)[:, plan["ab_ids"]].sum(-1).cpu().numpy()
            out[ix, 3] = z.argmax(-1).cpu().numpy()
            print(b, len(ix), flush=True)
    np.savez_compressed(
        NEW / "forks.npz",
        initial=out[:64],
        four=out[64:],
        collector=digest(Path(__file__)),
        design=digest(NEW / "design.json"),
    )


if __name__ == "__main__":
    main()
