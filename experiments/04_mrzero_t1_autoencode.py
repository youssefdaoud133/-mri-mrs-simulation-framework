"""Experiment 04 - Quantitative T1 auto-encoding (paper Fig. 9).

Six inversion-prepared centric GRE readouts. The inversion times TI_k and
recovery times Trec_k (initialised at ~0) are learned jointly with a
pixel-wise neural network that maps the 6 reconstructed magnitudes to T1,
using the sparse synthetic dataset approach. Evaluation on the brain phantom.
"""
from _common import setup, path, done

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from mrsim.bloch import BlochEventSim
from mrsim.mrzero import mag, train
from mrsim.phantom import LABELS, SpinObject, brain_phantom, sparse_voxel_batch
from mrsim.plotting import save, save_json, show
from mrsim.recon import adjoint_recon
from mrsim.sequence import ir_gre_blocks

N_BLOCKS = 6


class T1Net(nn.Module):
    def __init__(self, n_in=N_BLOCKS, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1), nn.Softplus())

    def forward(self, x):
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return self.net(x)[..., 0] * 2.0


class T1Encoder(nn.Module):
    def __init__(self, n, device):
        super().__init__()
        self.n = n
        self.ti = nn.Parameter(torch.full((N_BLOCKS,), 1e-3, device=device))
        self.trec = nn.Parameter(torch.full((N_BLOCKS,), 1e-3, device=device))
        self.nn = T1Net().to(device)

    def times(self):
        return self.ti.abs(), self.trec.abs()

    def sequence(self):
        TI, Trec = self.times()
        return ir_gre_blocks(self.n, TI, Trec, fa_deg=5.0, TR=10e-3, TE=4e-3, dwell=80e-6,
                             device=self.ti.device)

    def images(self, sim, obj):
        seq = self.sequence()
        s = sim.simulate(seq, obj)[:, 0]                     # [B, N]
        k = seq.kspace()
        per = s.shape[-1] // N_BLOCKS
        imgs = [adjoint_recon(s[:, b * per:(b + 1) * per], k[b * per:(b + 1) * per], self.n)
                for b in range(N_BLOCKS)]
        return mag(torch.stack(imgs, 1)), seq                 # [B, 6, n, n]


def main():
    args = setup("04_mrzero_t1_autoencode")
    dev = args.device
    n = 16 if args.quick else 24
    iters = 150 if args.quick else 600
    sim = BlochEventSim(n_iso=1)
    model = T1Encoder(n, dev)
    gen = torch.Generator().manual_seed(3)
    bs = 64
    lam_ta = 2e-4
    snaps = {}
    snap_at = {0, iters // 6, iters // 3, iters - 1}

    def loss_fn(m, it):
        block = [1, 3, 5][it % 3]                       # mix single voxels and small uniform blocks
        obj = sparse_voxel_batch(bs, n, gen, device=dev, t1_range=(0.25, 4.5), block=block)
        imgs, seq = m.images(sim, obj)
        ii = (obj.pos[:, 0, 1] + n / 2).long()
        jj = (obj.pos[:, 0, 0] + n / 2).long()
        sig = imgs[torch.arange(bs), :, ii, jj]                 # [B, 6]
        pred = m.nn(sig)
        t1 = obj.T1[:, 0]
        err = (((pred - t1) / t1) ** 2).mean()
        ta = seq.duration()
        if it in snap_at:
            TI, Trec = m.times()
            snaps[it] = dict(TI=TI.detach().cpu().numpy(), Trec=Trec.detach().cpu().numpy(), TA=float(ta.detach()))
        return err + lam_ta * ta, dict(rel_rmse=err.sqrt(), TA=ta)
    groups = [([model.ti, model.trec], 0.08), (list(model.nn.parameters()), 3e-3)]
    hist = train(model, loss_fn, iters, groups, tag="T1", log_every=50)

    # -------- evaluation on the brain phantom
    ph = brain_phantom(n, b0_scale=0.0, b1_dev=0.0)
    brain = SpinObject.from_maps(ph).to(dev)
    with torch.no_grad():
        imgs, seq = model.images(sim, brain)
        imgs = imgs[0]                                          # [6, n, n]
        flat = imgs.permute(1, 2, 0).reshape(-1, N_BLOCKS)
        pred = model.nn(flat).reshape(n, n).cpu() * (ph["PD"] > 0)
    true = ph["T1"] * (ph["PD"] > 0)
    lab = ph["labels"]
    roi = {}
    for name in ("csf", "gm", "wm", "fat", "lesion"):
        m = lab == LABELS[name]
        if m.sum() > 0:
            roi[name] = dict(true=float(true[m].mean()), pred_mean=float(pred[m].mean()),
                             pred_std=float(pred[m].std(correction=0)))

    TI, Trec = model.times()
    fig, ax = plt.subplots(2, 4, figsize=(15, 7))
    ks = sorted(snaps)
    for c, it in enumerate(ks[:4]):
        a = ax[0, c]
        a.plot(np.arange(1, 7), snaps[it]["TI"], "*", ms=10, label="TI")
        a.plot(np.arange(1, 7), snaps[it]["Trec"], "+", ms=10, label="Trec")
        a.set_title(f"iter {it}, TA = {snaps[it]['TA']:.1f} s", fontsize=9)
        a.set_xlabel("scan number")
        a.set_ylabel("time [s]")
        a.legend(fontsize=7)
    show(ax[1, 0], true, "true T1 [s]", vmax=4.5, cmap="magma", colorbar=True)
    show(ax[1, 1], pred, "predicted T1 [s]", vmax=4.5, cmap="magma", colorbar=True)
    show(ax[1, 2], (pred - true).abs(), "|error| [s]", vmax=1.0, cmap="viridis", colorbar=True)
    a = ax[1, 3]
    for name, r in roi.items():
        a.errorbar(r["true"], r["pred_mean"], yerr=r["pred_std"], fmt="o", capsize=3, label=name)
    a.plot([0, 4.5], [0, 4.5], "k-", lw=0.8)
    a.set_xlabel("T1 true / literature [s]")
    a.set_ylabel("T1 predicted [s]")
    a.legend(fontsize=7)
    save(fig, path(args, "fig9_t1_autoencoding.png"))

    fig, ax = plt.subplots(1, N_BLOCKS, figsize=(2.2 * N_BLOCKS, 2.4))
    for b in range(N_BLOCKS):
        show(ax[b], imgs[b], f"scan {b + 1}")
    save(fig, path(args, "learned_contrasts.png"))

    m = ph["PD"] > 0
    save_json(dict(n=n, iters=iters, TI_s=TI.detach().cpu().numpy(), Trec_s=Trec.detach().cpu().numpy(),
                   TA_s=float(seq.duration()), train_rel_rmse=hist[-1]["rel_rmse"],
                   brain_rel_error_median=float(((pred - true).abs() / true.clamp_min(1e-3))[m].median()),
                   roi=roi), path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
