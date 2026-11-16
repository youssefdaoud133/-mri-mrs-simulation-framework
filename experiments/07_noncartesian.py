"""Experiment 07 - Non-Cartesian k-space: trajectory design, gradient
imperfections, density compensation and gridding.

* Time-optimal variable-density spiral (Gmax 40 mT/m, Smax 150 T/m/s) and
  physical radial readouts on a 10 us raster
* Bloch-simulated radial, spiral and PROPELLER acquisitions of the brain phantom
  (every sample is an ADC event of the event simulator)
* Reconstruction: adjoint without DCF, KB gridding with analytic / Pipe DCF,
  iterative CG, exact NUDFT - compared with a Cartesian GRE reference
* Gradient delay + eddy currents (radial) and concomitant fields (spiral)
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.phantom import SpinObject, brain_phantom
from mrsim.plotting import save, save_json, show
from mrsim.recon import (NUFFT, adjoint_recon, cartesian_recon, cg_sense_noncart, fft2c, ifft2c, normalize_dcf,
                         pipe_dcf, radial_dcf, scaled_nrmse)
from mrsim.sequence import from_trajectory, gre
from mrsim import trajectory as tj

FOV = 0.22
DWELL = 10e-6
N_DUMMY = 400          # preparation TRs so every view is acquired in steady state


def k_index(G, dt=DWELL):
    return tj.k_from_g(G, dt) * FOV


def main():
    args = setup("07_noncartesian")
    dev = args.device
    n = 32 if args.quick else 64
    ph = brain_phantom(n, b0_scale=0.0)
    obj = SpinObject.from_maps(ph).to(dev)
    sim = BlochEventSim(n_iso=1)
    fa, TR, TE = 10.0, 10e-3, 2e-3
    metrics = {}

    def acquire(trajs, te):
        seq = from_trajectory(trajs, n, fa, TR, te, DWELL, device=dev, n_dummy=N_DUMMY)
        with torch.no_grad():
            s = sim.simulate(seq, obj)[0, 0]
        return s, seq

    # ---------------- Cartesian reference
    ref_seq = gre(n, fa, TR, TE, DWELL, n_dummy=N_DUMMY, device=dev)
    with torch.no_grad():
        ref_c = cartesian_recon(sim.simulate(ref_seq, obj)[0, 0], ref_seq.kspace(), n)
    ref = ref_c.abs()
    # fair reference for non-Cartesian: same circular k-space support (|k| <= n/2)
    kk = torch.arange(n, device=dev) - n // 2
    KY, KX = torch.meshgrid(kk, kk, indexing="ij")
    ref_disc = ifft2c(fft2c(ref_c) * ((KX ** 2 + KY ** 2) <= (n / 2) ** 2)).abs()
    head = (ph["PD"] > 0).to(dev)

    def err(img):
        """NRMSE inside the head vs the disc-filtered Cartesian reference."""
        return scaled_nrmse(img.abs()[head], ref_disc[head])

    # ---------------- trajectories
    n_spokes = int(math.ceil(math.pi / 2 * n))
    rad_w = tj.radial_waveforms(FOV, n, n_spokes, DWELL)
    rad_trajs = [k_index(G)[adc] for G, adc in rad_w]
    n_il = 8 if n == 64 else 4
    sp_k, sp_G = tj.spiral(FOV, n, n_il, gmax=40e-3, smax=150.0, dt=DWELL, alpha=1.0)
    sp_trajs = [k * FOV for k in sp_k]
    vd_k, vd_G = tj.spiral(FOV, n, n_il, gmax=40e-3, smax=150.0, dt=DWELL, alpha=1.6)
    prop = tj.propeller(n, 8, 16 if n == 64 else 8)

    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5))
    for a, (name, tr) in zip(ax[0], (("radial", rad_trajs), ("spiral (Archimedean)", sp_trajs),
                                     ("variable-density spiral", [k * FOV for k in vd_k]), ("PROPELLER", prop))):
        for t in tr[::max(1, len(tr) // 24)]:
            a.plot(t[:, 0], t[:, 1], lw=0.6)
        a.set_aspect("equal")
        a.set_title(name)
        a.set_xlabel("kx [cycles/FOV]")
    G = sp_G[0]
    t = np.arange(len(G)) * DWELL * 1e3
    ax[1, 0].plot(t, G * 1e3)
    ax[1, 0].axhline(40, ls="--", c="k", lw=0.8)
    ax[1, 0].set_title("spiral gradients [mT/m]")
    ax[1, 0].set_xlabel("t [ms]")
    sl = tj.slew(G, DWELL)
    ax[1, 1].plot(t, np.linalg.norm(sl, axis=1))
    ax[1, 1].axhline(150, ls="--", c="k", lw=0.8)
    ax[1, 1].set_title("|slew rate| [T/m/s]")
    ax[1, 1].set_xlabel("t [ms]")
    Gr, adc = rad_w[0]
    ax[1, 2].plot(np.arange(len(Gr)) * DWELL * 1e3, Gr[:, 0] * 1e3)
    ax[1, 2].plot(adc * DWELL * 1e3, np.zeros_like(adc), "g|")
    ax[1, 2].set_title("radial spoke Gx [mT/m] (+ADC)")
    metrics["spiral_design"] = dict(readout_ms=len(G) * DWELL * 1e3, max_G_mT_per_m=float(np.abs(G).max() * 1e3),
                                    max_slew=float(np.linalg.norm(sl[1:], axis=1).max()), interleaves=n_il)

    # ---------------- acquisitions + recon
    results = {}
    s_rad, seq_rad = acquire(rad_trajs, TE - (n / 2) * DWELL)
    k_rad = seq_rad.kspace()
    nu = NUFFT(k_rad, n)
    w_pipe = normalize_dcf(pipe_dcf(nu), k_rad)
    w_ramp = normalize_dcf(radial_dcf(k_rad), k_rad)
    results["radial: adjoint, no DCF"] = adjoint_recon(s_rad, k_rad, n, norm=float(len(k_rad)) / 1.0)
    results["radial: gridding, ramp DCF"] = nu.adjoint(s_rad * w_ramp) / n ** 2
    results["radial: gridding, Pipe DCF"] = nu.adjoint(s_rad * w_pipe) / n ** 2
    results["radial: exact NUDFT + Pipe DCF"] = adjoint_recon(s_rad * w_pipe, k_rad, n)
    results["radial: CG (10 it)"] = cg_sense_noncart(s_rad, k_rad, n, iters=10, nufft=nu, dcf=w_pipe)

    s_sp, seq_sp = acquire(sp_trajs, TE)
    k_sp = seq_sp.kspace()
    nu_sp = NUFFT(k_sp, n)
    w_sp = normalize_dcf(pipe_dcf(nu_sp), k_sp)
    results["spiral: gridding, Pipe DCF"] = nu_sp.adjoint(s_sp * w_sp) / n ** 2
    results["spiral: CG (10 it)"] = cg_sense_noncart(s_sp, k_sp, n, iters=10, nufft=nu_sp, dcf=w_sp)

    s_pr, seq_pr = acquire(prop, TE - (n / 2) * DWELL)
    k_pr = seq_pr.kspace()
    nu_pr = NUFFT(k_pr, n)
    w_pr = normalize_dcf(pipe_dcf(nu_pr), k_pr)
    results["PROPELLER: gridding, Pipe DCF"] = nu_pr.adjoint(s_pr * w_pr) / n ** 2

    errs = {k: err(v) for k, v in results.items()}
    metrics["recon_nrmse_vs_cartesian"] = errs
    fig2, ax2 = plt.subplots(2, 5, figsize=(17, 7))
    show(ax2[0, 0], ref, "Cartesian GRE reference")
    show(ax2[1, 4], ref_disc, "reference, |k| <= n/2 (metric)")
    for a, (k, v) in zip(list(ax2.ravel()[1:9]), results.items()):
        show(a, v, f"{k}\nNRMSE {100 * errs[k]:.1f}%")
    save(fig2, path(args, "noncartesian_recons.png"))

    # DCF / PSF plot
    a = ax[1, 3]
    r = k_rad.norm(dim=1).cpu()
    a.plot(r[:n].numpy(), w_ramp[:n].cpu().numpy(), ".", label="analytic ramp")
    a.plot(r[:n].numpy(), w_pipe[:n].cpu().numpy(), ".", label="Pipe iterative")
    a.set_xlabel("|k| [cycles/FOV]")
    a.set_title("radial DCF (one spoke)")
    a.legend(fontsize=7)
    save(fig, path(args, "trajectories_gradients_dcf.png"))

    # ---------------- gradient imperfections (radial)
    imp = {}
    cases = {"gradient delay 3 us": dict(delay=3e-6, eddy=()),
             "eddy currents (2%, 0.4 ms)": dict(delay=0.0, eddy=((0.02, 0.4e-3),)),
             "delay + eddy": dict(delay=3e-6, eddy=((0.02, 0.4e-3),))}
    fig3, ax3 = plt.subplots(1, len(cases) + 1, figsize=(4 * (len(cases) + 1), 3.8))
    dev_plot = None
    for c, (name, p) in enumerate(cases.items()):
        trajs_act = []
        for G, adc in rad_w:
            Ga = tj.apply_delay(G, DWELL, p["delay"]) if p["delay"] else G
            Ga = tj.apply_eddy(Ga, DWELL, p["eddy"]) if p["eddy"] else Ga
            trajs_act.append(k_index(Ga)[adc])
        if dev_plot is None:
            dev_plot = (rad_trajs[n_spokes // 4], trajs_act[n_spokes // 4])
        s_act, _ = acquire(trajs_act, TE - (n / 2) * DWELL)
        img = nu.adjoint(s_act * w_pipe) / n ** 2
        dk = float(np.abs(np.concatenate(trajs_act) - np.concatenate(rad_trajs)).max())
        imp[name] = dict(nrmse=err(img), max_k_deviation_cycles_per_fov=dk)
        show(ax3[c + 1], img, f"{name}\nNRMSE {100 * imp[name]['nrmse']:.1f}%, max dk {dk:.2f}")
    nom, act = dev_plot
    ax3[0].plot(nom[:, 0], nom[:, 1], "k.-", ms=2, label="nominal")
    ax3[0].plot(act[:, 0], act[:, 1], "r.", ms=2, label="actual (delay)")
    ax3[0].set_title("k-space deviation (one spoke)")
    ax3[0].legend(fontsize=7)
    save(fig3, path(args, "gradient_imperfections_radial.png"))
    metrics["radial_imperfections"] = imp

    # ---------------- concomitant fields (spiral)
    conc = {}
    fig4, ax4 = plt.subplots(1, 4, figsize=(15, 3.8))
    for c, z0 in enumerate((0.0, 0.10, 0.20)):
        phis = [tj.concomitant_phase(Gi, DWELL, z0, B0=0.55) for Gi in sp_G]   # low-field 0.55 T system
        phi = torch.tensor(np.concatenate(phis), dtype=torch.float32, device=dev)
        s_c = s_sp * torch.exp(1j * phi)
        img = nu_sp.adjoint(s_c * w_sp) / n ** 2
        conc[f"z0={z0} m"] = dict(max_phase_rad=float(phi.max()), nrmse_uncorrected=err(img))
        show(ax4[c], img, f"spiral @0.55 T, slice offset {100 * z0:.0f} cm\nmax phase {float(phi.max()):.2f} rad, NRMSE {100 * err(img):.1f}%")
        if c == 0:
            continue
        ax4[3].plot(np.arange(len(phis[0])) * DWELL * 1e3, phis[0], label=f"z0 = {100 * z0:.0f} cm")
    img_corr = nu_sp.adjoint(s_c * torch.exp(-1j * phi) * w_sp) / n ** 2
    conc["z0=0.2 m corrected"] = dict(nrmse=err(img_corr))
    ax4[3].set_xlabel("t [ms]")
    ax4[3].set_ylabel("concomitant phase [rad]")
    ax4[3].legend(fontsize=7)
    save(fig4, path(args, "concomitant_fields_spiral.png"))
    metrics["spiral_concomitant"] = conc
    save_json(metrics, path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
