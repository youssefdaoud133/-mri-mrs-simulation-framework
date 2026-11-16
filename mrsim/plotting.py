"""Shared plotting / IO helpers."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def np_(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def show(ax, img, title=None, vmax=None, cmap="gray", vmin=0, colorbar=False):
    a = np_(img)
    if np.iscomplexobj(a):
        a = np.abs(a)
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax if vmax is not None else (a.max() or 1), origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def plot_kspace(ax, k, n_per_rep, title=None, lim=None):
    """Draw k-space sampling coloured by repetition index (paper Fig. 3a style)."""
    k = np_(k)
    R = len(k) // n_per_rep
    cm = plt.get_cmap("viridis")
    for r in range(R):
        seg = k[r * n_per_rep:(r + 1) * n_per_rep]
        ax.plot(seg[:, 0], seg[:, 1], ".-", ms=1.5, lw=0.6, color=cm(r / max(R - 1, 1)))
    if lim:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("  saved", path)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    print("  saved", path)
