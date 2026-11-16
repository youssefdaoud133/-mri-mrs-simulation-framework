"""Experiment 03 - RARE refocusing flip-angle optimisation under a SAR
penalty (paper Figs. 6 and 7).

Target: single-shot RARE, linear reordering (k-space centre at the middle
echo), excitation 90 deg, refocusing 180 deg (CPMG). Only the refocusing
flip angles are optimised; timing and gradients are fixed.

(1) training on the numerical brain phantom          (Fig. 6)
(2) training on the sparse synthetic single-voxel set (Fig. 7), evaluated on the brain
"""
from _common import setup, path, done

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.bloch import BlochEventSim
from mrsim.mrzero import LearnableRefocusing, image_from_sequence, mag, nrmse_t, train
from mrsim.phantom import SpinObject, brain_phantom, sparse_voxel_batch
from mrsim.plotting import save, save_json, show
from mrsim.sequence import rare


def main():
    args = setup("03_mrzero_rare_sar")
    dev = args.device
    n = 24 if args.quick else 32
    iters = 150 if args.quick else 500
    lam = 0.13          # SAR weight, brain-phantom training
    lam_sparse = 0.005  # SAR weight, sparse single-voxel training (per-sample loss has a different scale)
    sim = BlochEventSim(n_iso=8)
    brain = SpinObject.from_maps(brain_phantom(n)).to(dev)
    tseq = rare(n, ES=6e-3, dwell=80e-6, device=dev)
    sar_ref = float((tseq.alpha[1:, 0] ** 2).sum())
    with torch.no_grad():
        tgt_brain = mag(image_from_sequence(sim, tseq, brain, n)[0])

    def evaluate(model):
        with torch.no_grad():
            img = mag(image_from_sequence(sim, model.sequence(), brain, n)[0])
        return img, float(nrmse_t(img, tgt_brain))

    out = {}
    # ---------------- (1) brain phantom training
    m1 = LearnableRefocusing(tseq).to(dev)
    snaps1 = {}
    snap_at = sorted({iters // 40, iters // 8, iters // 4, iters // 2, iters - 1})

    def loss_brain(m, it):
        img = mag(image_from_sequence(sim, m.sequence(), brain, n)[0])
        e = nrmse_t(img, tgt_brain)
        sar = (m.fa ** 2).sum() / sar_ref
        if it in snap_at:
            snaps1[it] = dict(fa=torch.rad2deg(m.fa.detach()).cpu().numpy(), img=img.detach().cpu(),
                              sar=float(sar.detach()), err=float(e.detach()))
        return e ** 2 + lam * sar, dict(nrmse=e, rSAR=sar)
    h1 = train(m1, loss_brain, iters, [([m1.fa], 0.02)], tag="brain", log_every=100)
    out["brain"] = dict(hist=h1, snaps=snaps1)

    # ---------------- (2) sparse synthetic dataset training
    m2 = LearnableRefocusing(tseq).to(dev)
    gen = torch.Generator().manual_seed(1)
    snaps2 = {}
    bs = 32

    def loss_sparse(m, it):
        obj = sparse_voxel_batch(bs, n, gen, device=dev)
        with torch.no_grad():
            tgt = mag(image_from_sequence(sim, tseq, obj, n))
        img = mag(image_from_sequence(sim, m.sequence(), obj, n))
        e = (torch.linalg.norm((img - tgt).reshape(bs, -1), dim=1) /
             torch.linalg.norm(tgt.reshape(bs, -1), dim=1)).mean()
        sar = (m.fa ** 2).sum() / sar_ref
        info = dict(nrmse=e, rSAR=sar)
        if it % 10 == 0 or it in snap_at:
            b_img, b_err = evaluate(m)
            info["brain_nrmse"] = b_err
            if it in snap_at:
                snaps2[it] = dict(fa=torch.rad2deg(m.fa.detach()).cpu().numpy(), img=b_img.cpu(),
                                  sample=img[0].detach().cpu(), sar=float(sar.detach()), err=b_err)
        return e ** 2 + lam_sparse * sar, info
    h2 = train(m2, loss_sparse, iters, [([m2.fa], 0.02)], tag="sparse", log_every=100)
    out["sparse"] = dict(hist=h2, snaps=snaps2)

    # ---------------- figures
    for key, figname in (("brain", "fig6_rare_brain_training.png"), ("sparse", "fig7_rare_sparse_training.png")):
        snaps = out[key]["snaps"]
        ks = sorted(snaps)
        cols = len(ks) + 1
        rows = 3 if key == "brain" else 4
        fig, ax = plt.subplots(rows, cols, figsize=(2.7 * cols, 2.6 * rows))
        for c, it in enumerate(ks + ["target"]):
            if it == "target":
                fa, img, title = np.full(n, 180.0), tgt_brain.cpu(), "target, rSAR 100%"
            else:
                s = snaps[it]
                fa, img, title = s["fa"], s["img"], f"iter {it}, rSAR {100 * s['sar']:.0f}%"
            ax[0, c].plot(np.abs(fa), "r-")
            ax[0, c].plot(np.full(n, 180.0), "--", color="C0", lw=0.8)
            ax[0, c].set_ylim(0, 200)
            ax[0, c].set_title(title, fontsize=8)
            ax[0, c].set_xlabel("repetition")
            show(ax[1, c], img, vmax=float(tgt_brain.max()))
            if key == "sparse":
                show(ax[3, c], snaps[it]["sample"] if it != "target" else torch.zeros(n, n), "training sample")
        ax[0, 0].set_ylabel("refocusing FA [deg]")
        ax[1, 0].set_ylabel("brain (sim.)")
        for c in range(1, cols):
            ax[2, c].axis("off")
        h = out[key]["hist"]
        a = ax[2, 0]
        it = [x["iter"] for x in h]
        if key == "brain":
            a.plot(it, [100 * x["nrmse"] for x in h], "k-")
        else:
            pts = [(x["iter"], x["brain_nrmse"]) for x in h if "brain_nrmse" in x]
            a.plot(*zip(*[(p[0], 100 * p[1]) for p in pts]), "k-")
        a.set_ylabel("NRMSE [%] (brain)")
        a2 = a.twinx()
        a2.plot(it, [100 * x["rSAR"] for x in h], "C1--")
        a2.set_ylabel("rSAR [%]")
        a.set_xlabel("iteration")
        save(fig, path(args, figname))

    b_img, b_err = evaluate(m2)
    save_json(dict(n=n, iters=iters, lam_sar=lam, lam_sar_sparse=lam_sparse,
                   brain_training=dict(final_nrmse=h1[-1]["nrmse"], final_rel_sar=h1[-1]["rSAR"]),
                   sparse_training=dict(final_rel_sar=h2[-1]["rSAR"], brain_eval_nrmse=b_err)),
              path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
