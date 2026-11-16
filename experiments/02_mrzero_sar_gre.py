"""Experiment 02 - SAR regularisation of the GRE learning task (paper Fig. 5).

(a) encoding + RF learned from zero WITHOUT SAR penalty
(b) RF-only optimisation of the Cartesian target sequence WITH SAR penalty
(c) encoding + RF learned from zero WITH SAR penalty
"""
from _common import setup, path, done

import importlib.util
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from mrsim.plotting import plot_kspace, save, save_json, show

spec = importlib.util.spec_from_file_location("e01", os.path.join(os.path.dirname(__file__), "01_mrzero_encoding_rf.py"))
e01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e01)


def main():
    args = setup("02_mrzero_sar_gre")
    n = 16 if args.quick else 24
    iters = 200 if args.quick else 800
    runs = {
        "a_no_SAR_penalty": dict(lam_sar=0.0, init="zero", learn_grad=True),
        "b_RF_only_SAR_penalty": dict(lam_sar=0.05, init="target", learn_grad=False, curriculum=0.0),
        "c_full_SAR_penalty": dict(lam_sar=1e-2, init="zero", learn_grad=True),
    }
    results, metrics = {}, {}
    for name, kw in runs.items():
        it = iters // 2 if kw["init"] == "target" else iters
        r = e01.run(args, n, it, tag=name, **kw)
        results[name] = r
        h = r["hist"]
        metrics[name] = dict(final_nrmse=h[-1]["nrmse"], final_rel_sar=h[-1]["rSAR"],
                             max_fa_deg=float(torch.rad2deg(r["model"].alpha.detach().abs()).max()))

    fig, ax = plt.subplots(3, 5, figsize=(16, 9))
    for row, (name, r) in enumerate(results.items()):
        h = r["hist"]
        it = [x["iter"] for x in h]
        ax[row, 0].plot(it, [100 * x["nrmse"] for x in h], "k-", label="NRMSE")
        ax[row, 0].set_ylabel("NRMSE [%]")
        ax[row, 0].set_ylim(0, 150)
        a2 = ax[row, 0].twinx()
        a2.plot(it, [100 * x["rSAR"] for x in h], "C1--", label="SAR")
        a2.set_ylabel("SAR [%]")
        ax[row, 0].set_title(name, fontsize=9)
        fs = r["final_seq"]
        plot_kspace(ax[row, 1], fs.kspace().detach().cpu(), n, "k-space (last iter)", lim=n * 0.8)
        fa = np.degrees(np.abs(r["model"].alpha.detach().cpu().numpy()))
        ax[row, 2].plot(fa, "r-", label="learned")
        ax[row, 2].plot(np.full(n, 5.0), "--", color="gray", label="target")
        ax[row, 2].set_ylabel("FA [deg]")
        ax[row, 2].set_xlabel("repetition")
        ax[row, 2].legend(fontsize=7)
        show(ax[row, 3], r["snaps"][max(r["snaps"])]["img"], "optimised", vmax=float(r["target"].max()))
        show(ax[row, 4], r["target"], "target")
    save(fig, path(args, "fig5_sar_regularisation.png"))
    save_json(dict(n=n, iters=iters, runs=metrics), path(args, "metrics.json"))
    done(args)


if __name__ == "__main__":
    main()
