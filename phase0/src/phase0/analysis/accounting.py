"""Direct belief accounting around each sublayer.

G_pre decodes the sublayer input r, G_post decodes its output r⁺ = r + write. Single-G accounting is used only
where cross-decoding agrees: mean ||D_pre(r⁺) - D_post(r⁺)||_1 <= ε_align. With the single decoder
D(r) = Π_simplex(G r + c) (G = G_post),
  D(r⁺) - D(r) = Σ_j a_j(r) G d_j + Σ_h G o_h(r) + ρ_acct ,
and ρ_acct (the part of the decoded change not carried by the linear unit writes) is reported for every row,
relative to the decoded change. The two-decoder mismatch D_post(r) - D_pre(r) is also reported (exploratory).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from phase0.model.hooks import capture_hook, hooked


def sublayers(model) -> list[tuple[str, str, str, int]]:
    """(name, input site, output site, layer) for each attention and MLP sublayer."""
    out = []
    for l in range(model.cfg.n_layers):
        mid = f"resid_mid.{l}" if model.cfg.has_mlp else f"resid_post.{l}"
        out.append((f"attn.{l}", "resid_pre.0" if l == 0 else f"resid_post.{l - 1}", mid, l))
        if model.cfg.has_mlp:
            out.append((f"mlp.{l}", f"resid_mid.{l}", f"resid_post.{l}", l))
    return out


@torch.no_grad()
def accounting(model, readouts: dict, tokens: torch.Tensor, eps_align: float, batch: int = 128,
               positions: slice = slice(1, None)) -> tuple[pd.DataFrame, dict]:
    """readouts: {site: Ridge decoding the joint belief}. Returns per-sublayer table and per-unit mean writes
    (G d_j a_j and G o_h averaged over positions), the latter keyed by sublayer name -> [U, S] arrays."""
    subs = sublayers(model)
    sites = sorted({s for _, a, b, _ in subs for s in (a, b)})
    unit_sites = []
    for name, _, _, l in subs:
        unit_sites.append(f"mlp.act.{l}" if name.startswith("mlp") else f"attn.head_out.{l}")
    acc = {name: {"rho": 0.0, "change": 0.0, "align": 0.0, "n": 0, "explained": 0.0, "two_dec": 0.0} for name, *_ in subs}
    unit_mean = {name: None for name, *_ in subs}
    for b0 in range(0, tokens.shape[0], batch):
        tk = tokens[b0:b0 + batch]
        store: dict = {}
        with hooked(model, [(s, capture_hook(store)) for s in sites + unit_sites]):
            model(tk)
        for (name, si, so, l), us in zip(subs, unit_sites):
            r, rp = store[si][:, positions].reshape(-1, model.cfg.d_model), store[so][:, positions].reshape(-1, model.cfg.d_model)
            Dpre, Dpost = readouts[si], readouts[so]
            change = project_simplex_t(Dpost(rp)) - project_simplex_t(Dpost(r))
            two_dec = (Dpost(r) - Dpre(r)).abs().sum(-1)
            G = Dpost.W  # [d, S]
            align = (Dpre(rp) - Dpost(rp)).abs().sum(-1)
            if name.startswith("mlp"):
                a = store[us][:, positions].reshape(-1, model.cfg.d_mlp)  # [n, U]
                Gd = model.blocks[l].mlp.W_down.T @ G  # [U, S]: G d_j
                contrib_total = a @ Gd
                um = (a.abs().mean(0)[:, None] * Gd.abs())  # mean |a_j| |G d_j|
                umean = (a.mean(0)[:, None] * Gd)
            else:
                o = store[us][:, positions].reshape(-1, model.cfg.n_heads, model.cfg.d_model)
                Go = o @ G  # [n, H, S]
                contrib_total = Go.sum(1)
                umean = Go.mean(0)
                um = Go.abs().mean(0)
            rho = change - contrib_total
            st = acc[name]
            st["rho"] += float(rho.abs().sum())
            st["change"] += float(change.abs().sum())
            st["explained"] += float(contrib_total.abs().sum())
            st["align"] += float(align.sum())
            st["two_dec"] += float(two_dec.sum())
            st["n"] += r.shape[0]
            v = torch.stack([umean, um], 0)
            unit_mean[name] = v if unit_mean[name] is None else unit_mean[name] + v
    rows = []
    nb = int(np.ceil(tokens.shape[0] / batch))
    for name, si, so, l in subs:
        st = acc[name]
        mean_align = st["align"] / st["n"]
        rows.append({"sublayer": name, "layer": l, "input_site": si, "output_site": so,
                     "align_l1": mean_align, "eps_align": eps_align, "aligned": bool(mean_align <= eps_align),
                     "rho_frac": st["rho"] / max(st["change"], 1e-12), "mean_change_l1": st["change"] / st["n"],
                     "mean_rho_l1": st["rho"] / st["n"], "two_decoder_mismatch_l1": st["two_dec"] / st["n"]})
        unit_mean[name] = (unit_mean[name] / nb).cpu().numpy()
    return pd.DataFrame(rows), unit_mean


@torch.no_grad()
def direct_path_accounting(model, rid_final, tokens: torch.Tensor, batch: int = 128,
                           positions: slice = slice(1, None)) -> tuple[dict, pd.DataFrame]:
    """Direct-path accounting onto the bound-site (final) decoder D(r) = proj_simplex(G r + c).

    The final residual is the embedding plus every sublayer write, so G r_final + c decomposes exactly into
    G r_embed + c plus one term G·write per sublayer. The only residual is the simplex projection:
    rho = D(r_final) - D(r_embed) - Σ_sublayers G·write; fraction = Σ|rho|_1 / Σ|ΔD|_1.
    Per sublayer: share = <G·write, ΔD> / |ΔD|² (averaged over positions) and mean |G·write|_1."""
    subs = sublayers(model)
    L = model.cfg.n_layers
    sites = sorted({s for _, a, b, _ in subs for s in (a, b)})
    G = rid_final.W
    acc = {name: {"share": 0.0, "l1": 0.0} for name, *_ in subs}
    rho_sum = chg_sum = 0.0
    n_tot = 0
    for b0 in range(0, tokens.shape[0], batch):
        tk = tokens[b0:b0 + batch]
        store: dict = {}
        with hooked(model, [(s, capture_hook(store)) for s in sites]):
            model(tk)
        get = lambda s: store[s][:, positions].reshape(-1, model.cfg.d_model)  # noqa: E731
        r0, rf = get("resid_pre.0"), get(f"resid_post.{L - 1}")
        change = project_simplex_t(rid_final(rf)) - project_simplex_t(rid_final(r0))
        nrm2 = (change ** 2).sum(-1).clamp_min(1e-12)
        total = torch.zeros_like(change)
        for name, si, so, _ in subs:
            c = (get(so) - get(si)) @ G
            total += c
            acc[name]["share"] += float(((c * change).sum(-1) / nrm2).sum())
            acc[name]["l1"] += float(c.abs().sum())
        rho = change - total
        rho_sum += float(rho.abs().sum())
        chg_sum += float(change.abs().sum())
        n_tot += change.shape[0]
    rows = [{"sublayer": n, "direct_share": v["share"] / n_tot, "mean_write_l1": v["l1"] / n_tot} for n, v in acc.items()]
    return ({"rho_fraction": rho_sum / max(chg_sum, 1e-12), "mean_change_l1": chg_sum / n_tot,
             "mean_rho_l1": rho_sum / n_tot}, pd.DataFrame(rows))


@torch.no_grad()
def head_mass_split(model, readouts: dict, tokens: torch.Tensor, n_comp: int, batch: int = 128) -> pd.DataFrame:
    """Per head: mean |block-mass| part (Σ_c |1ᵀ δb_c|) and zero-sum part (Σ_c ||P0 δb_c||_1) of its decoded write."""
    rows = []
    sums = {}
    n = 0
    for b0 in range(0, tokens.shape[0], batch):
        tk = tokens[b0:b0 + batch]
        store: dict = {}
        sites = [f"attn.head_out.{l}" for l in range(model.cfg.n_layers)]
        with hooked(model, [(s, capture_hook(store)) for s in sites]):
            model(tk)
        for l in range(model.cfg.n_layers):
            G = readouts[f"resid_post.{l}" if not model.cfg.has_mlp else f"resid_mid.{l}"].W
            o = store[f"attn.head_out.{l}"][:, 1:]  # [B,T,H,d]
            db = (o @ G).reshape(*o.shape[:3], n_comp, 3)
            mass = db.sum(-1)
            zs = db - mass[..., None] / 3
            m = mass.abs().sum(-1).sum((0, 1))
            z = zs.abs().sum((-1, -2)).sum((0, 1))
            prev = sums.get(l)
            sums[l] = (m, z) if prev is None else (prev[0] + m, prev[1] + z)
        n += tk.shape[0] * (tk.shape[1] - 1)
    for l, (m, z) in sums.items():
        for h in range(model.cfg.n_heads):
            mm, zz = float(m[h] / n), float(z[h] / n)
            rows.append({"layer": l, "head": h, "mass_l1": mm, "zero_sum_l1": zz,
                         "mass_fraction": mm / max(mm + zz, 1e-12)})
    return pd.DataFrame(rows)


def project_simplex_t(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of rows onto the probability simplex (torch, batched)."""
    n = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = u.cumsum(-1) - 1
    ind = torch.arange(1, n + 1, device=v.device, dtype=v.dtype)
    cond = (u - css / ind) > 0
    rho = n - 1 - torch.argmax(cond.flip(-1).to(torch.int8), dim=-1)
    theta = css.gather(-1, rho[..., None]) / (rho[..., None] + 1).to(v.dtype)
    return (v - theta).clamp(min=0)
