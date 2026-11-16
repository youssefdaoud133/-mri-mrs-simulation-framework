"""Experiment 06 - Foundational sequences: GRE, SE and EPI.

* PD-, T1-, T2*-weighted GRE and T1-, T2-weighted SE of the brain phantom
* ROI contrast compared with analytic signal equations
* Single-shot EPI: B0-induced geometric distortion and N/2 ghosting from a
  readout gradient delay
* Sequence diagrams and a hardware/raster report (Gmax, slew, 10 us raster)
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.phantom import LABELS, SpinObject, brain_phantom
from mrsim.plotting import save, save_json, show
from mrsim.recon import cartesian_recon
from mrsim.sequence import epi, gre, hardware_report, plot_sequence, se


def roi_means(img, lab):
    return {k: float(img[lab == v].mean()) for k, v in LABELS.items() if k != "bg" and (lab == v).any()}


def main():
    args = setup("06_classic_sequences")
    dev = args.device
    n = 32 if args.quick else 64
    ph = brain_phantom(n, b0_scale=0.0, b1_dev=0.0)
    obj = SpinObject.from_maps(ph).to(dev)
    lab = ph["labels"]
    sim = BlochEventSim(n_iso=32, intravoxel=False)
    dw = 80e-6 if n == 32 else 40e-6
    nd = 60
    seqs = {
        "GRE PDw (FA 5, TR 15, TE 4)": (gre(n, 5, 15e-3, 4e-3, dw, n_dummy=nd, device=dev),
                                        dict(kind="gre", fa=5, TR=15e-3, TE=4e-3)),
        "GRE T1w (FA 30, TR 15, TE 4)": (gre(n, 30, 15e-3, 4e-3, dw, n_dummy=nd, device=dev),
                                         dict(kind="gre", fa=30, TR=15e-3, TE=4e-3)),
        "GRE T2*w (FA 20, TR 60, TE 30)": (gre(n, 20, 60e-3, 30e-3, dw, n_dummy=nd, device=dev),
                                           dict(kind="gre", fa=20, TR=60e-3, TE=30e-3)),
        "SE T1w (TR 500, TE 15)": (se(n, 15e-3, 500e-3, dw, device=dev), dict(kind="se", TR=0.5, TE=15e-3)),
        "SE T2w (TR 4000, TE 100)": (se(n, 100e-3, 4.0, dw, device=dev), dict(kind="se", TR=4.0, TE=100e-3)),
    }
    imgs, table = {}, {}
    for name, (seq, p) in seqs.items():
        with torch.no_grad():
            s = sim.simulate(seq, obj)[0, 0]
        img = cartesian_recon(s, seq.kspace(), n).abs().cpu()
        imgs[name] = img
        meas = roi_means(img, lab)
        theo = {}
        for t in ("csf", "gm", "wm", "fat"):
            pr = TISSUES_PROPS[t]
            if p["kind"] == "gre":
                a, E1 = math.radians(p["fa"]), math.exp(-p["TR"] / pr["T1"])
                t2s = 1 / (1 / pr["T2"] + 1 / pr["T2dash"])
                theo[t] = pr["PD"] * math.sin(a) * (1 - E1) / (1 - math.cos(a) * E1) * math.exp(-p["TE"] / t2s)
            else:
                theo[t] = pr["PD"] * (1 - 2 * math.exp(-(p["TR"] - p["TE"] / 2) / pr["T1"])
                                      + math.exp(-p["TR"] / pr["T1"])) * math.exp(-p["TE"] / pr["T2"])
        table[name] = dict(measured_ratio_to_wm={k: meas[k] / meas["wm"] for k in theo},
                           theory_ratio_to_wm={k: theo[k] / theo["wm"] for k in theo})

    fig, ax = plt.subplots(1, len(imgs), figsize=(3.2 * len(imgs), 3.4))
    for a, (name, img) in zip(ax, imgs.items()):
        show(a, img, name)
    save(fig, path(args, "gre_se_contrasts.png"))

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    names = list(table)
    x = np.arange(len(names))
    for i, t in enumerate(("csf", "gm", "fat")):
        a = ax[i]
        a.bar(x - 0.2, [table[nm]["theory_ratio_to_wm"][t] for nm in names], 0.4, label="analytic")
        a.bar(x + 0.2, [table[nm]["measured_ratio_to_wm"][t] for nm in names], 0.4, label="simulated")
        a.set_xticks(x)
        a.set_xticklabels([nm.split(" (")[0] for nm in names], rotation=30, fontsize=7)
        a.set_title(f"{t.upper()} / WM signal ratio")
        a.legend(fontsize=7)
    show(ax[3], ph["T1"] * (ph["PD"] > 0), "phantom T1 map [s]", cmap="magma", colorbar=True)
    save(fig, path(args, "contrast_vs_theory.png"))

    # ---------------- EPI
    ne = 32 if args.quick else 64
    ph_e = brain_phantom(ne, b0_scale=3.0, b1_dev=0.0)
    ph_e0 = brain_phantom(ne, b0_scale=0.0, b1_dev=0.0)
    seq_e = epi(ne, TE=30e-3 if ne == 64 else 20e-3, dwell=10e-6, device=dev)
    k_nom = seq_e.kspace()
    sim1 = BlochEventSim(n_iso=4)
    res = {}
    for name, phx, delay in (("EPI, no B0", ph_e0, 0.0), ("EPI, B0 map x3 (distortion)", ph_e, 0.0),
                             ("EPI, readout delay 0.3 samples (N/2 ghost)", ph_e0, 0.3)):
        sq = seq_e.clone()
        if delay:
            gx = sq.gx.clone()
            e = 2
            for l in range(ne):
                d = 1.0 if l % 2 == 0 else -1.0
                gx[0, e] += d * delay
                gx[0, e + ne] -= d * delay       # remove the shift in the blip event
                e += ne + 1
            sq.gx = gx
        with torch.no_grad():
            s = sim1.simulate(sq, SpinObject.from_maps(phx).to(dev))[0, 0]
        res[name] = cartesian_recon(s, k_nom, ne).abs().cpu()
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for a, (name, img) in zip(ax, res.items()):
        show(a, img, name)
    show(ax[3], ph_e["B0"], "B0 map x3 [Hz]", cmap="RdBu_r", vmin=-150, vmax=150, colorbar=True)
    save(fig, path(args, "epi_distortion_ghosting.png"))
    m0 = res["EPI, no B0"]
    ghost = res["EPI, readout delay 0.3 samples (N/2 ghost)"]
    bg = ph_e0["PD"] == 0
    epi_metrics = dict(ghost_to_signal_ratio=float(ghost[bg].mean() / ghost[~bg].mean()),
                       background_ratio_without_delay=float(m0[bg].mean() / m0[~bg].mean()),
                       echo_train_ms=float(seq_e.duration()) * 1e3)

    # ---------------- sequence diagrams and hardware report
    hw = {}
    fig, ax = plt.subplots(4, 3, figsize=(15, 7), sharex="col")
    for c, (name, seq, reps) in enumerate((("GRE", seqs["GRE T1w (FA 30, TR 15, TE 4)"][0], (nd, nd + 1)),
                                           ("SE", seqs["SE T1w (TR 500, TE 15)"][0], (0,)),
                                           ("EPI", seq_e, (0,)))):
        plot_sequence(seq, ax[:, c], reps=reps)
        ax[0, c].set_title(name)
        hw[name] = dict(as_designed=hardware_report(seq), rasterized_10us=hardware_report(seq.rasterize(10e-6)))
    save(fig, path(args, "sequence_diagrams.png"))
    save_json(dict(contrast=table, epi=epi_metrics, hardware=hw), path(args, "metrics.json"))
    done(args)


from mrsim.phantom import TISSUES as TISSUES_PROPS  # noqa: E402

if __name__ == "__main__":
    main()
