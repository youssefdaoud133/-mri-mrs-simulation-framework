"""Experiment 09 - MR spectroscopy (single voxel PRESS) with the Bloch simulator.

* Brain metabolite spin system (NAA, Cr, Cho, mI, Glx, Lac, residual water) at 3 T
* PRESS with exact event timing at TE = 30 ms and TE = 144 ms (lactate J-inversion)
* Shim quality (T2') -> linewidth
* Linear-combination fitting of a noisy spectrum with simulated basis spectra
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.mrs import METABOLITES, fit_basis, j_modulation, press, spectrum, spin_system
from mrsim.plotting import save, save_json

DWELL = 0.5e-3
NS = 1024


def simulate(sim, mets, TE, t2dash, water=0.0, dev="cpu"):
    obj, names = spin_system(mets, t2dash=t2dash, water_residual=water, device=dev)
    obj.PD = obj.PD * j_modulation(names, TE, mets).to(dev)[None]
    seq = press(TE / 2, TE / 2, NS, DWELL, device=dev)
    with torch.no_grad():
        return sim.simulate(seq, obj)[0, 0]


def fwhm_hz(ppm, spec, center, width=0.15, B0=3.0):
    m = (ppm > center - width) & (ppm < center + width)
    y, x = spec[m], ppm[m]
    half = y.max() / 2
    above = x[y >= half]
    return float((above.max() - above.min()) * 42.577478 * B0)


def main():
    args = setup("09_mrs")
    dev = args.device
    sim = BlochEventSim(n_iso=32 if args.quick else 128)
    metrics = {}
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    # ---- TE series
    for c, TE in enumerate((30e-3, 144e-3)):
        fid = simulate(sim, METABOLITES, TE, 0.08, water=0.02, dev=dev)
        ppm, sp = spectrum(fid, DWELL, lb_hz=1.0)
        ph = torch.angle(sp[(ppm > 1.9) & (ppm < 2.1)].sum())
        spr = (sp * torch.exp(-1j * ph)).real.cpu().numpy()
        ax[0, 0].plot(ppm.cpu(), spr + c * 0.0, label=f"PRESS TE = {TE * 1e3:.0f} ms")
        lac = (ppm.cpu() > 1.2) & (ppm.cpu() < 1.45)
        metrics[f"TE{int(TE * 1e3)}"] = dict(lactate_peak=float(spr[lac.numpy()].min() if TE > 0.1 else spr[lac.numpy()].max()),
                                             naa_peak=float(spr[((ppm > 1.9) & (ppm < 2.1)).cpu().numpy()].max()))
    ax[0, 0].set_xlim(4.4, 0.8)
    ax[0, 0].set_xlabel("chemical shift [ppm]")
    ax[0, 0].set_title("PRESS spectra (lactate doublet inverts at TE = 144 ms)")
    ax[0, 0].legend(fontsize=8)
    for name, ppmv in (("NAA", 2.01), ("Cr", 3.03), ("Cho", 3.2), ("mI", 3.56), ("Lac", 1.33)):
        ax[0, 0].axvline(ppmv, color="gray", lw=0.4, ls=":")
        ax[0, 0].text(ppmv, ax[0, 0].get_ylim()[1] * 0.9, name, fontsize=7, ha="center")

    # ---- shim quality
    lw = {}
    for t2d in (0.2, 0.08, 0.03):
        fid = simulate(sim, METABOLITES, 30e-3, t2d, dev=dev)
        ppm, sp = spectrum(fid, DWELL, zero_fill=8)
        phs = torch.angle(sp[(ppm > 1.95) & (ppm < 2.07)].sum())
        mag = (sp * torch.exp(-1j * phs)).real.cpu().numpy()      # phased absorption spectrum
        w = fwhm_hz(ppm.cpu().numpy(), mag, 2.01)
        expected = (1 / METABOLITES["NAA"]["T2"] + 1 / t2d) / math.pi
        lw[f"T2'={t2d * 1e3:.0f} ms"] = dict(naa_fwhm_hz=w, lorentzian_expected_hz=expected)
        ax[0, 1].plot(ppm.cpu(), mag, label=f"T2' = {t2d * 1e3:.0f} ms, NAA FWHM {w:.1f} Hz")
    ax[0, 1].set_xlim(3.4, 1.7)
    ax[0, 1].set_xlabel("chemical shift [ppm]")
    ax[0, 1].set_title("shim quality (B0 inhomogeneity within voxel), absorption mode")
    ax[0, 1].legend(fontsize=8)
    metrics["linewidth"] = lw

    # ---- basis fit
    TE = 30e-3
    names = list(METABOLITES)
    basis = []
    for nm in names:
        fid = simulate(sim, {nm: METABOLITES[nm]}, TE, 0.08, dev=dev)
        basis.append(spectrum(fid, DWELL)[1])
    basis = torch.stack(basis)
    rng = np.random.default_rng(0)
    truth = {nm: float(rng.uniform(0.6, 1.4)) for nm in names}       # random concentration scaling
    mets = {nm: dict(METABOLITES[nm], conc=METABOLITES[nm]["conc"] * truth[nm]) for nm in names}
    fid = simulate(sim, mets, TE, 0.08, dev=dev)
    sigma = 0.02 * float(fid.abs().max())
    g = torch.Generator(device=dev).manual_seed(1)
    fid = fid + sigma * torch.complex(torch.randn(fid.shape, generator=g, device=dev),
                                      torch.randn(fid.shape, generator=g, device=dev))
    ppm, sp = spectrum(fid, DWELL)
    coef = fit_basis(sp, basis, ppm).cpu().numpy()
    fitted = (torch.tensor(coef, device=dev, dtype=torch.complex64)[:, None] * basis).sum(0)
    ax[1, 0].plot(ppm.cpu(), sp.real.cpu(), "k", lw=0.7, label="noisy PRESS TE 30 ms")
    ax[1, 0].plot(ppm.cpu(), fitted.real.cpu(), "r", lw=1.0, label="LCModel-style fit")
    ax[1, 0].plot(ppm.cpu(), (sp - fitted).real.cpu() - 0.3 * float(sp.real.max()), "gray", lw=0.6, label="residual")
    ax[1, 0].set_xlim(4.2, 1.0)
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_xlabel("chemical shift [ppm]")
    x = np.arange(len(names))
    ax[1, 1].bar(x - 0.2, [truth[nm] for nm in names], 0.4, label="true")
    ax[1, 1].bar(x + 0.2, coef, 0.4, label="estimated")
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels(names)
    ax[1, 1].set_ylabel("concentration (relative to basis)")
    ax[1, 1].legend(fontsize=8)
    metrics["fit"] = {nm: dict(true=truth[nm], estimated=float(c)) for nm, c in zip(names, coef)}
    save(fig, path(args, "mrs_press.png"))

    # ---- PRESS timing diagram
    seq = press(15e-3, 15e-3, 64, DWELL)
    fig, a = plt.subplots(1, 1, figsize=(8, 2.4))
    t = 0.0
    for e in range(seq.E):
        if seq.rf[0, e]:
            a.vlines(t * 1e3, 0, math.degrees(float(seq.alpha[0, e])), color="C3", lw=3)
            a.text(t * 1e3, math.degrees(float(seq.alpha[0, e])) + 5, f"{math.degrees(float(seq.alpha[0, e])):.0f}",
                   ha="center", fontsize=8)
        t += float(seq.dt[0, e])
        if seq.adc[0, e]:
            a.plot(t * 1e3, 5, "g|", ms=6)
    a.set_xlabel("time [ms]")
    a.set_ylabel("flip [deg]")
    a.set_title("PRESS (TE1 = TE2 = 15 ms) event timing; ADC starts at the echo (TE = 30 ms)")
    save(fig, path(args, "press_timing.png"))
    save_json(metrics, path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
