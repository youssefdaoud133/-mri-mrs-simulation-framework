"""Experiment 05 - RF pulse design and robustness to B0 / B1+ inhomogeneity.

* Slice profiles of hard, Gaussian and windowed-sinc excitation pulses
* Effect of B0 off-resonance (slice shift) and B1+ scaling (flip error) on the sinc profile
* Inversion robustness maps (B1+ scale x off-resonance) for hard, sinc and
  adiabatic hyperbolic-secant inversion pulses
* 2D spatially selective excitation (spiral-in, small-tip-angle design)
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np

from mrsim import GAMMA, GAMMA_BAR
from mrsim import rf as R
from mrsim import trajectory as tj
from mrsim.plotting import save, save_json
from mrsim.rf_bloch import bloch_rf, slice_profile


def main():
    args = setup("05_rf_pulse_design")
    dt = 4e-6 if args.quick else 2e-6
    thk = 5e-3
    z = np.linspace(-3 * thk, 3 * thk, 301)
    metrics = {}

    # ---------------- slice profiles of excitation pulses
    dur, tbw = 2e-3, 4.0
    pulses = {
        "hard (0.2 ms, non-selective)": (R.hard_pulse(0.2e-3, 90, dt), None),
        "Gaussian 2 ms": (R.gaussian_pulse(dur, 90, dt), 2.7),
        "sinc TBW 4 (Hamming) 2 ms": (R.sinc_pulse(dur, tbw, 90, dt), tbw),
        "sinc TBW 8 (Hamming) 2 ms": (R.sinc_pulse(dur, 8, 90, dt), 8.0),
    }
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for name, (b1, tb) in pulses.items():
        t = np.arange(len(b1)) * dt * 1e3
        ax[0, 0].plot(t, np.abs(b1) * 1e6, label=name)
        if tb is None:
            continue
        gz = R.slice_select_gradient(R.pulse_bandwidth(tb, dur), thk)
        m = slice_profile(b1, dt, gz, z)
        mxy = np.abs(m[:, 0] + 1j * m[:, 1])
        ax[0, 1].plot(z * 1e3, mxy, label=name)
        ax[0, 2].plot(z * 1e3, m[:, 2], label=name)
        inside = np.abs(z) < thk / 2 * 0.8
        outside = np.abs(z) > thk
        metrics[name] = dict(gz_mT_per_m=gz * 1e3, peak_b1_uT=float(np.abs(b1).max() * 1e6),
                             sar_proxy=R.sar_proxy(b1, dt), passband_ripple=float(mxy[inside].std()),
                             stopband_max=float(mxy[outside].max()),
                             fwhm_mm=float(np.ptp(z[mxy > mxy.max() / 2]) * 1e3))
    ax[0, 0].set_xlabel("time [ms]")
    ax[0, 0].set_ylabel("|B1| [uT]")
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].set_xlabel("z [mm]")
    ax[0, 1].set_ylabel("|Mxy|")
    ax[0, 1].set_title("slice profile (rephased)")
    ax[0, 2].set_xlabel("z [mm]")
    ax[0, 2].set_ylabel("Mz")
    ax[0, 2].legend(fontsize=7)

    # ---------------- B0 and B1+ effects on the sinc slice
    b1 = R.sinc_pulse(dur, tbw, 90, dt)
    gz = R.slice_select_gradient(R.pulse_bandwidth(tbw, dur), thk)
    for df in (0, 200, 500):
        m = slice_profile(b1, dt, gz, z, df=df)
        ax[1, 0].plot(z * 1e3, np.abs(m[:, 0] + 1j * m[:, 1]), label=f"B0 offset {df} Hz "
                      f"(expected shift {df / (GAMMA_BAR * gz) * 1e3:.2f} mm)")
    ax[1, 0].set_title("sinc 90: off-resonance shifts the slice")
    ax[1, 0].set_xlabel("z [mm]")
    ax[1, 0].legend(fontsize=7)
    for s in (0.6, 0.8, 1.0, 1.2):
        m = slice_profile(b1, dt, gz, z, b1_scale=s)
        ax[1, 1].plot(z * 1e3, np.abs(m[:, 0] + 1j * m[:, 1]), label=f"B1+ x {s}")
    ax[1, 1].set_title("sinc 90: B1+ scaling changes flip angle")
    ax[1, 1].set_xlabel("z [mm]")
    ax[1, 1].legend(fontsize=7)

    # ---------------- inversion robustness maps
    nb = 21 if args.quick else 41
    scales = np.linspace(0.4, 1.6, nb)
    offs = np.linspace(-1000, 1000, nb)
    S, F = np.meshgrid(scales, offs, indexing="ij")
    inv = {
        "hard 180 (1 ms)": R.hard_pulse(1e-3, 180, dt),
        "sinc 180 (TBW 4, 4 ms)": R.sinc_pulse(4e-3, 4, 180, dt),
        "adiabatic HS (10 ms)": R.hs_pulse(10e-3, dt),
    }
    fig2, ax2 = plt.subplots(1, 3, figsize=(14, 4.2))
    for a, (name, b) in zip(ax2, inv.items()):
        m = bloch_rf(b, dt, df=F.ravel(), b1_scale=S.ravel(), pos=np.zeros((S.size, 3)))
        mz = m[:, 2].reshape(S.shape)
        im = a.imshow(mz, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                      extent=[offs[0], offs[-1], scales[0], scales[-1]])
        a.set_title(name, fontsize=9)
        a.set_xlabel("off-resonance [Hz]")
        a.set_ylabel("B1+ scale")
        plt.colorbar(im, ax=a, label="Mz after pulse")
        good = mz < -0.9
        metrics[name] = dict(fraction_inverted_below_minus0p9=float(good.mean()),
                             peak_b1_uT=float(np.abs(b).max() * 1e6), sar_proxy=R.sar_proxy(b, dt))
    save(fig2, path(args, "inversion_robustness_maps.png"))

    # ---------------- 2D selective excitation (spiral-in)
    fov_ex, nex = 0.24, 24
    ks, Gs = tj.spiral(fov_ex, nex, 1, gmax=25e-3, smax=120.0, dt=8e-6)
    k_out, G_out = ks[0], Gs[0]
    G_in = -G_out[::-1]
    T = len(G_in)
    dt2 = 8e-6
    # excitation k-space: k(t) = -gamma_bar * int_t^T G ds
    k_ex = -GAMMA_BAR * np.cumsum(G_in[::-1], 0)[::-1] * dt2
    c = (np.arange(nex) - nex / 2) * fov_ex / nex
    Y, X = np.meshgrid(c, c, indexing="ij")
    target = (np.sqrt(X ** 2 + Y ** 2) < 0.05).astype(float) * math.radians(30)
    b1_2d = R.design_2d_small_tip(k_ex, target, fov_ex, dt2, lam=1e-3)
    nsim = 48
    c2 = (np.arange(nsim) - nsim / 2) * fov_ex / nsim
    Y2, X2 = np.meshgrid(c2, c2, indexing="ij")
    pos = np.stack([X2.ravel(), Y2.ravel(), np.zeros(X2.size)], 1)
    m2 = bloch_rf(b1_2d, dt2, pos, gx=G_in[:, 0], gy=G_in[:, 1])
    flip = np.degrees(np.arccos(np.clip(m2[:, 2], -1, 1))).reshape(nsim, nsim)
    a = ax[1, 2]
    im = a.imshow(flip, origin="lower", cmap="viridis",
                  extent=[c2[0] * 100, c2[-1] * 100, c2[0] * 100, c2[-1] * 100])
    a.set_title(f"2D spiral-in excitation (target 30 deg disc r=5 cm, {T * dt2 * 1e3:.1f} ms)", fontsize=9)
    a.set_xlabel("x [cm]")
    a.set_ylabel("y [cm]")
    plt.colorbar(im, ax=a, label="flip [deg]")
    inside = np.sqrt(X2 ** 2 + Y2 ** 2) < 0.035
    outside = np.sqrt(X2 ** 2 + Y2 ** 2) > 0.07
    metrics["2D spiral excitation"] = dict(duration_ms=T * dt2 * 1e3, mean_flip_inside=float(flip[inside].mean()),
                                           mean_flip_outside=float(flip[outside].mean()),
                                           peak_b1_uT=float(np.abs(b1_2d).max() * 1e6))
    save(fig, path(args, "slice_profiles_b0_b1_2d.png"))
    save_json(metrics, path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
