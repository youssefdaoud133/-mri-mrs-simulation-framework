"""Experiment 10 - MR fingerprinting (parametric imaging).

* FISP-MRF schedule: inversion, sinusoidal flip-angle lobes, pseudo-random TR
* Dictionary over (T1, T2) simulated with the Extended Phase Graph formalism,
  cross-validated against the isochromat Bloch simulator
* Per-voxel fingerprints of the brain phantom (+ noise), template matching
  -> T1, T2 and PD maps; effect of an unmodelled B1+ map
"""
from _common import setup, path, done

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.epg import fisp
from mrsim.phantom import LABELS, SpinObject, brain_phantom
from mrsim.plotting import save, save_json, show
from mrsim.sequence import Sequence

TE = 2e-3


def schedule(N, seed=0):
    rng = np.random.default_rng(seed)
    i = np.arange(N)
    lobe = np.abs(np.sin(np.pi * i / 125.0))
    fa = np.radians(5 + 55 * lobe * (1 - 0.3 * (i // 250 % 2)))
    tr = 12e-3 + 3e-3 * rng.random(N)
    return torch.tensor(fa, dtype=torch.float32), torch.tensor(tr, dtype=torch.float32)


def match(sig, dic, t1s, t2s):
    dn = dic / dic.norm(dim=1, keepdim=True)
    ip = sig @ dn.conj().T                          # [V, D]
    best = ip.abs().argmax(1)
    pd = ip[torch.arange(len(sig)), best].abs() / dic.norm(dim=1)[best]
    return t1s[best], t2s[best], pd


def main():
    args = setup("10_mr_fingerprinting")
    dev = args.device
    N = 300 if args.quick else 600
    n = 32 if args.quick else 64
    fa, tr = schedule(N)

    # ---- dictionary
    t1g = torch.logspace(math.log10(0.1), math.log10(5.0), 50 if args.quick else 80)
    t2g = torch.logspace(math.log10(0.01), math.log10(2.0), 40 if args.quick else 70)
    T1, T2 = torch.meshgrid(t1g, t2g, indexing="ij")
    keep = T2 < T1
    t1s, t2s = T1[keep].to(dev), T2[keep].to(dev)
    with torch.no_grad():
        dic = fisp(t1s, t2s, fa.to(dev), tr, TE, inversion=True, TI=20e-3, n_states=64)
    print(f"  dictionary: {len(t1s)} atoms x {N} time points")

    # ---- EPG vs isochromat Bloch cross-check (WM-like tissue)
    Nc = 150
    s = Sequence(Nc + 1, 2, 1, dev)
    s.rf[0, 0], s.alpha[0, 0], s.dt[0, 0], s.spoil[0, 0] = True, math.pi, 20e-3, True
    for r in range(Nc):
        s.rf[r + 1, 0], s.alpha[r + 1, 0], s.dt[r + 1, 0], s.adc[r + 1, 0] = True, float(fa[r]), TE, True
        s.gx[r + 1, 1], s.dt[r + 1, 1] = 1.0, float(tr[r]) - TE
    t = lambda v: torch.tensor([[v]], dtype=torch.float32)
    obj1 = SpinObject(t(1.0), t(0.83), t(0.07), t(float("inf")), t(0.0), t(1.0), torch.zeros(1, 1, 2)).to(dev)
    with torch.no_grad():
        bl = BlochEventSim(n_iso=400, intravoxel=True).simulate(s, obj1)[0, 0].abs().cpu()
        ep = fisp(torch.tensor([0.83], device=dev), torch.tensor([0.07], device=dev), fa[:Nc].to(dev), tr[:Nc], TE,
                  TI=20e-3, n_states=64)[0].abs().cpu()
    xval = float((bl - ep).abs().max() / ep.max())

    # ---- phantom fingerprints
    results = {}
    for case, b1dev in (("B1+ = 1", 0.0), ("unmodelled B1+ map (+-10%)", 0.2)):
        ph = brain_phantom(n, b1_dev=b1dev)
        obj = SpinObject.from_maps(ph)
        with torch.no_grad():
            sig = fisp(obj.T1[0].to(dev), obj.T2[0].to(dev), fa.to(dev), tr, TE, TI=20e-3, n_states=64,
                       b1=obj.B1[0].to(dev)) * obj.PD[0].to(dev)[:, None]
        g = torch.Generator(device=dev).manual_seed(0)
        sigma = 0.002
        sig = sig + sigma * torch.complex(torch.randn(sig.shape, generator=g, device=dev),
                                          torch.randn(sig.shape, generator=g, device=dev))
        e1, e2, epd = match(sig, dic, t1s, t2s)
        maps = {k: obj.to_image(v.cpu()) for k, v in (("T1", e1), ("T2", e2), ("PD", epd))}
        roi = {}
        for nm in ("csf", "gm", "wm", "fat"):
            m = ph["labels"] == LABELS[nm]
            roi[nm] = dict(T1_true=float(ph["T1"][m].mean()), T1_est=float(maps["T1"][m].mean()),
                           T2_true=float(ph["T2"][m].mean()), T2_est=float(maps["T2"][m].mean()))
        results[case] = dict(maps=maps, roi=roi, ph=ph, sig=sig)

    # ---- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].plot(np.degrees(fa.numpy()), lw=0.8)
    ax[0].set_ylabel("flip angle [deg]")
    ax[0].set_xlabel("TR index")
    ax[0].set_title("MRF flip-angle schedule")
    ax[1].plot(tr.numpy() * 1e3, lw=0.6)
    ax[1].set_ylabel("TR [ms]")
    ax[1].set_title("pseudo-random TR")
    for nm, (a, b) in {"WM": (0.83, 0.07), "GM": (1.33, 0.083), "CSF": (4.0, 1.5), "fat": (0.37, 0.13)}.items():
        with torch.no_grad():
            f = fisp(torch.tensor([a], device=dev), torch.tensor([b], device=dev), fa.to(dev), tr, TE, n_states=64)
        ax[2].plot(f[0].abs().cpu(), lw=0.8, label=nm)
    ax[2].plot(bl.numpy(), "k--", lw=0.8, label=f"WM isochromat Bloch (max diff {100 * xval:.1f}%)")
    ax[2].set_title("fingerprints (EPG) and Bloch cross-check")
    ax[2].legend(fontsize=7)
    save(fig, path(args, "mrf_schedule_fingerprints.png"))

    fig, ax = plt.subplots(2, 6, figsize=(19, 6.5))
    for r, (case, res) in enumerate(results.items()):
        ph, maps = res["ph"], res["maps"]
        mask = ph["PD"] > 0
        show(ax[r, 0], ph["T1"] * mask, "true T1 [s]", vmax=4.5, cmap="magma", colorbar=True)
        show(ax[r, 1], maps["T1"], f"MRF T1 [s] ({case})", vmax=4.5, cmap="magma", colorbar=True)
        show(ax[r, 2], ph["T2"] * mask, "true T2 [s]", vmax=0.3, cmap="viridis", colorbar=True)
        show(ax[r, 3], maps["T2"], "MRF T2 [s]", vmax=0.3, cmap="viridis", colorbar=True)
        show(ax[r, 4], maps["PD"], "MRF PD", vmax=1.0, colorbar=True)
        rel = ((maps["T2"] - ph["T2"]).abs() / ph["T2"]) * mask
        show(ax[r, 5], rel, "|T2 error| / T2", vmax=0.5, cmap="inferno", colorbar=True)
    save(fig, path(args, "mrf_maps.png"))
    save_json(dict(N=N, n=n, dictionary_atoms=len(t1s), epg_vs_bloch_max_rel_diff=xval,
                   roi={k: v["roi"] for k, v in results.items()}), path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
