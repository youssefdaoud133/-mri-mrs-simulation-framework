"""Experiment 01 - MRzero 'Encoding and RF learning task' (paper Fig. 3).

Target: 2D transient spoiled GRE (FA 5 deg). The learnable sequence starts with
ALL flip angles and gradient moments at zero and learns RF + x/y gradient
events by back-propagating the image NRMSE (plus a SAR penalty) through the
Bloch simulation and the adjoint reconstruction.
"""
from _common import setup, path, done

import math
import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.mrzero import LearnableGRE, image_from_sequence, mag, nrmse_t, train
from mrsim.phantom import SpinObject, brain_phantom, disc_phantom
from mrsim.plotting import plot_kspace, save, save_json, show
from mrsim.sequence import gre


def blurred(target, sigma_k):
    """Low-pass version of the target (Gaussian k-space filter, sigma in k index units)."""
    if sigma_k is None:
        return target
    n = target.shape[-1]
    k = torch.arange(n, device=target.device) - n // 2
    KY, KX = torch.meshgrid(k, k, indexing="ij")
    w = torch.exp(-(KX ** 2 + KY ** 2) / (2 * sigma_k ** 2))
    F = torch.fft.fftshift(torch.fft.fft2(target))
    return torch.fft.ifft2(torch.fft.ifftshift(F * w)).abs()


def run(args, n, iters, lam_sar=1e-2, restart_every=None, init="zero", learn_grad=True, tag="",
        snap_iters=None, train_phantom="brain", noise=2.0, curriculum=0.5, seed=0):
    """curriculum: fraction of iterations during which the target is a
    progressively sharper low-pass version of the true target (coarse-to-fine)."""
    dev = args.device
    ph = brain_phantom(n) if train_phantom == "brain" else disc_phantom(n)
    obj = SpinObject.from_maps(ph).to(dev)
    sim = BlochEventSim(n_iso=4)
    target_seq = gre(n, fa_deg=5.0, TR=25e-3, TE=3.2e-3, dwell=80e-6, device=dev)
    with torch.no_grad():
        target = mag(image_from_sequence(sim, target_seq, obj, n)[0])
    sar_ref = float(target_seq.sar())
    model = LearnableGRE(target_seq, init=init, noise=noise if init == "zero" else 0.0,
                         learn_grad=learn_grad, seed=seed).to(dev)
    if init == "zero" and noise > 0:
        with torch.no_grad():                   # flip-angle noise much smaller than gradient noise
            model.alpha.mul_(math.radians(0.1) / noise)
    snaps = {}
    snap_iters = set(snap_iters or [])
    t_cur = int(curriculum * iters)

    def loss_fn(m, it):
        seq = m.sequence()
        img = mag(image_from_sequence(sim, seq, obj, n)[0])
        if it < t_cur:
            sig = 1.5 * (n / 2 / 1.5) ** (it / t_cur)            # n/8-ish -> n/2 (geometric)
            tgt = blurred(target, sig)
        else:
            tgt = target
        e = nrmse_t(img, tgt)
        sar = seq.sar() / sar_ref
        loss = e ** 2 + lam_sar * sar
        if it in snap_iters:
            snaps[it] = dict(img=img.detach().cpu(), k=seq.kspace().detach().cpu(),
                             fa=torch.rad2deg(m.alpha.detach().abs()).cpu())
        return loss, dict(nrmse=e, rSAR=sar)
    groups = [([model.alpha], 2e-3), ([model.rf_phase], 2e-2)]
    if learn_grad:
        groups += [([model.pre], 0.3), ([model.read], 0.02)]
    hist = train(model, loss_fn, iters, groups, restart_every=restart_every, tag=tag, log_every=100)
    with torch.no_grad():
        seq = model.sequence()
        final = mag(image_from_sequence(sim, seq, obj, n)[0])
        snaps[iters] = dict(img=final.cpu(), k=seq.kspace().cpu(), fa=torch.rad2deg(model.alpha.abs()).cpu())
    return dict(model=model, hist=hist, snaps=snaps, target=target.cpu(), target_seq=target_seq,
                sim=sim, obj=obj, final_seq=seq)


def main():
    args = setup("01_mrzero_encoding_rf")
    n = 24 if args.quick else 32
    iters = 300 if args.quick else 1500
    snap = [5, 50, iters // 6, iters // 2]
    res = run(args, n, iters, lam_sar=1e-2, snap_iters=snap, tag="enc+RF")
    hist, snaps, target = res["hist"], res["snaps"], res["target"]

    # generalisation: apply the learned sequence to the unseen disc phantom
    dev = args.device
    disc = SpinObject.from_maps(disc_phantom(n)).to(dev)
    with torch.no_grad():
        d_tgt = mag(image_from_sequence(res["sim"], res["target_seq"], disc, n)[0])
        d_opt = mag(image_from_sequence(res["sim"], res["final_seq"], disc, n)[0])
    d_err = float(nrmse_t(d_opt, d_tgt))

    keys = sorted(snaps)
    cols = len(keys) + 1
    fig, ax = plt.subplots(3, cols, figsize=(2.6 * cols, 8))
    kt = res["target_seq"].kspace().cpu()
    for c, it in enumerate(keys + ["target"]):
        if it == "target":
            k, fa, img, title = kt, torch.rad2deg(res["target_seq"].alpha[:, 0]).cpu(), target, "target"
        else:
            s = snaps[it]
            k, fa, img, title = s["k"], s["fa"], s["img"], f"iter {it}"
        plot_kspace(ax[0, c], k, n, title=title, lim=n * 0.75)
        ax[1, c].plot(np.arange(1, len(fa) + 1), fa.numpy(), "r-")
        ax[1, c].set_ylim(0, max(10, float(fa.max()) * 1.1))
        ax[1, c].set_xlabel("repetition")
        ax[1, c].set_ylabel("FA [deg]")
        show(ax[2, c], img, vmax=float(target.max()))
    save(fig, path(args, "fig3_kspace_fa_images.png"))

    fig, ax = plt.subplots(1, 1, figsize=(8, 3))
    it = [h["iter"] for h in hist]
    ax.plot(it, [100 * h["nrmse"] for h in hist], color="C0", label="NRMSE [%]")
    ax.set_ylim(0, 150)
    ax.set_xlabel("optimisation iteration")
    ax.set_ylabel("NRMSE [%]", color="C0")
    ax2 = ax.twinx()
    ax2.plot(it, [100 * h["rSAR"] for h in hist], color="C1")
    ax2.set_ylabel("SAR rel. to target [%]", color="C1")
    ax2.set_ylim(0, 300)
    save(fig, path(args, "fig3f_training_curve.png"))

    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    show(ax[0], target, "brain target")
    show(ax[1], snaps[iters]["img"], f"learned ({100 * hist[-1]['nrmse']:.1f}%)", vmax=float(target.max()))
    show(ax[2], d_tgt, "disc target (unseen)")
    show(ax[3], d_opt, f"learned on disc ({100 * d_err:.1f}%)", vmax=float(d_tgt.max()))
    save(fig, path(args, "generalisation.png"))

    torch.save({k: v.detach().cpu() for k, v in res["model"].state_dict().items()}, path(args, "learned_sequence.pt"))
    save_json(dict(n=n, iters=iters, final_nrmse=hist[-1]["nrmse"], best_nrmse=min(h["nrmse"] for h in hist),
                   final_rel_sar=hist[-1]["rSAR"], disc_generalisation_nrmse=d_err,
                   initial_nrmse=hist[0]["nrmse"]), path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
