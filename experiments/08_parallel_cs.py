"""Experiment 08 - Parallel imaging (SENSE, GRAPPA) and compressed sensing.

An 8-channel fully-sampled GRE acquisition of the brain phantom is simulated
with the Bloch simulator (receive sensitivities applied per voxel), noise is
added, and k-space is retrospectively undersampled:
* uniform R = 2, 3, 4: zero-filled, CG-SENSE, analytic SENSE + g-factor, GRAPPA
* variable-density random R = 3, 4, 6: SENSE-CS (FISTA, Haar wavelets)
* radial undersampling (non-Cartesian CG-SENSE)
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.phantom import SpinObject, brain_phantom, coil_maps
from mrsim.plotting import save, save_json, show
from mrsim.recon import (NUFFT, cartesian_recon, cg_sense_noncart, cs_fista, fft2c, grappa, ifft2c, normalize_dcf,
                         pipe_dcf, rss, scaled_nrmse, sense_cartesian, sense_unfold, undersample_mask)
from mrsim.sequence import gre
from mrsim import trajectory as tj

LAM_CS = 0.003   # wavelet threshold relative to max |image| (chosen by a small sweep, see README)


def main():
    args = setup("08_parallel_cs")
    dev = args.device
    n = 32 if args.quick else 64
    C = 8
    ph = brain_phantom(n, b0_scale=0.0)
    obj = SpinObject.from_maps(ph).to(dev)
    S = coil_maps(n, C, width=0.6, device=dev)
    coils_v = S.reshape(C, -1)[:, obj.index]
    seq = gre(n, 15, 20e-3, 4e-3, 40e-6, n_dummy=200, device=dev)
    with torch.no_grad():
        sig = BlochEventSim().simulate(seq, obj, coils=coils_v)[0]          # [C, N]
    coil_imgs = cartesian_recon(sig, seq.kspace(), n)
    K = fft2c(coil_imgs)
    truth = (S.conj() * coil_imgs).sum(0)                                    # noise-free coil combination
    g = torch.Generator(device=dev).manual_seed(0)
    sigma = 0.01 * float(K.abs().max()) / math.sqrt(n)
    K = K + sigma * torch.complex(torch.randn(K.shape, generator=g, device=dev),
                                  torch.randn(K.shape, generator=g, device=dev))
    ref = (S.conj() * ifft2c(K)).sum(0)
    head = (ph["PD"] > 0).to(dev)
    err = lambda x: scaled_nrmse(x.abs()[head], truth.abs()[head])           # vs noise-free truth
    out, imgs = {}, {}

    # ---------------- uniform undersampling
    gmaps = {}
    for R in (2, 3, 4):
        m = undersample_mask(n, R, device=dev)
        Ku = K * m
        zf = (S.conj() * ifft2c(Ku)).sum(0) * R
        cgs = sense_cartesian(Ku, S, m, iters=30)
        m_acs = undersample_mask(n, R, acs=24 if n == 64 else 12, device=dev)
        rows = m_acs[:, 0].cpu()
        acs_rows = torch.nonzero(undersample_mask(n, 1000, acs=24 if n == 64 else 12)[:, 0] &
                                 ~((torch.arange(n) - n // 2) % 1000 == 0)).squeeze(1)
        acs_rows = torch.arange(n // 2 - (12 if n == 64 else 6), n // 2 + (12 if n == 64 else 6))
        Kg = grappa(K * m_acs, rows, R, acs_rows)
        gr = rss(ifft2c(Kg))
        out[f"R{R}"] = dict(zero_filled=err(zf), cg_sense=err(cgs), grappa_acs=err(gr))
        imgs[f"R={R} zero-filled"] = zf
        imgs[f"R={R} CG-SENSE"] = cgs
        imgs[f"R={R} GRAPPA"] = gr
        if n % R == 0:
            alias = ifft2c(Ku) * R
            us, gm = sense_unfold(alias, S, R)
            out[f"R{R}"]["sense_analytic"] = err(us)
            out[f"R{R}"]["g_factor_mean_in_head"] = float(gm[head].mean())
            out[f"R{R}"]["g_factor_max_in_head"] = float(gm[head].max())
            gmaps[R] = gm * head

    # ---------------- compressed sensing
    cs_imgs = {}
    for R in (3, 4, 6):
        m = undersample_mask(n, R, acs=8, kind="random", seed=R, device=dev)
        Ku = K * m
        zf = (S.conj() * ifft2c(Ku)).sum(0) * (n / float(m[:, 0].sum()))
        cgs = sense_cartesian(Ku, S, m, iters=30)
        cs = cs_fista(Ku, m, S, lam=LAM_CS * float(ref.abs().max()), iters=200)
        out[f"VD-random R{R} (actual {n / float(m[:, 0].sum()):.2f})"] = dict(zero_filled=err(zf), cg_sense=err(cgs),
                                                                              sense_cs=err(cs))
        cs_imgs[R] = (m, zf, cgs, cs)

    # ---------------- radial undersampled CG-SENSE (forward-model data)
    n_sp = 24 if n == 64 else 12
    k = torch.tensor(np.concatenate(tj.radial(n_sp, n, n / 2)), dtype=torch.float32, device=dev)
    nu = NUFFT(k, n)
    data = nu.forward(S * ref[None])
    w = normalize_dcf(pipe_dcf(nu), k)
    grid = (S.conj() * nu.adjoint(data * w)).sum(0) / n ** 2
    cgr = cg_sense_noncart(data, k, n, coils=S, iters=15, nufft=nu, dcf=w)
    out["fully_sampled_noisy_reference"] = dict(nrmse=err(ref))
    out[f"radial {n_sp} spokes"] = dict(gridding=err(grid), cg_sense=err(cgr),
                                        undersampling_vs_nyquist=float(math.pi / 2 * n / n_sp))

    # ---------------- figures
    fig, ax = plt.subplots(3, 4, figsize=(13, 10))
    show(ax[0, 0], ref, "fully sampled (8 ch)")
    for c, R in enumerate((2, 3, 4)):
        for r, kind in enumerate(("zero-filled", "CG-SENSE", "GRAPPA")):
            key = f"R={R} {kind}"
            e = out[f"R{R}"][{"zero-filled": "zero_filled", "CG-SENSE": "cg_sense", "GRAPPA": "grappa_acs"}[kind]]
            show(ax[r, c + 1], imgs[key], f"{key}  {100 * e:.1f}%")
    show(ax[1, 0], rss(S), "coil sensitivity RSS")
    show(ax[2, 0], S[0].abs(), "coil 1 sensitivity")
    save(fig, path(args, "parallel_imaging.png"))

    fig, ax = plt.subplots(1, len(gmaps) + 1, figsize=(4 * (len(gmaps) + 1), 3.6))
    for a, (R, gm) in zip(ax, gmaps.items()):
        show(a, gm, f"SENSE g-factor R={R}", vmin=1, vmax=max(2.0, float(gm.max())), cmap="inferno", colorbar=True)
    show(ax[-1], S[0].angle(), "coil 1 phase", cmap="twilight", vmin=-math.pi, vmax=math.pi)
    save(fig, path(args, "g_factor_maps.png"))

    fig, ax = plt.subplots(3, 4, figsize=(13, 10))
    for r, R in enumerate((3, 4, 6)):
        m, zf, cgs, cs = cs_imgs[R]
        key = [k for k in out if k.startswith(f"VD-random R{R} ")][0]
        show(ax[r, 0], m.float(), f"mask {key.split('(')[1][:-1]}")
        show(ax[r, 1], zf, f"zero-filled {100 * out[key]['zero_filled']:.1f}%")
        show(ax[r, 2], cgs, f"CG-SENSE {100 * out[key]['cg_sense']:.1f}%")
        show(ax[r, 3], cs, f"SENSE-CS (wavelet) {100 * out[key]['sense_cs']:.1f}%")
    save(fig, path(args, "compressed_sensing.png"))

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    show(ax[0], ref, "reference")
    show(ax[1], grid, f"radial {n_sp} spokes gridding {100 * out[f'radial {n_sp} spokes']['gridding']:.1f}%")
    show(ax[2], cgr, f"radial CG-SENSE {100 * out[f'radial {n_sp} spokes']['cg_sense']:.1f}%")
    save(fig, path(args, "radial_cg_sense.png"))
    save_json(dict(n=n, coils=C, noise_sigma=sigma, nrmse_in_head=out), path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
