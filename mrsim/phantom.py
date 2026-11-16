"""Numerical phantoms and spin-system descriptors.

All maps are 2D tensors [n, n] with row index = y and column index = x.
Pixel (i, j) sits at position (x, y) = (j - n/2, i - n/2) in pixel units,
which is the convention used by the Bloch simulator and the reconstructions.
"""
import math
import torch

# Literature-like 3 T tissue properties: PD [a.u.], T1 [s], T2 [s], T2' [s]
TISSUES = {
    "csf":    dict(PD=1.00, T1=4.00, T2=1.50, T2dash=0.20),
    "gm":     dict(PD=0.80, T1=1.33, T2=0.083, T2dash=0.10),
    "wm":     dict(PD=0.70, T1=0.83, T2=0.070, T2dash=0.10),
    "fat":    dict(PD=0.90, T1=0.37, T2=0.130, T2dash=0.05),
    "lesion": dict(PD=0.85, T1=1.20, T2=0.150, T2dash=0.10),
}
LABELS = {"bg": 0, "csf": 1, "gm": 2, "wm": 3, "fat": 4, "lesion": 5}


def _grid(n):
    c = (torch.arange(n, dtype=torch.float64) - n / 2) / (n / 2)
    Y, X = torch.meshgrid(c, c, indexing="ij")
    return X, Y


def _ellipse(X, Y, cx, cy, a, b, theta=0.0):
    c, s = math.cos(theta), math.sin(theta)
    xr = (X - cx) * c + (Y - cy) * s
    yr = -(X - cx) * s + (Y - cy) * c
    return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0


def _rect(X, Y, x0, x1, y0, y1):
    return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)


def _maps_from_labels(lab, props=TISSUES):
    n = lab.shape[0]
    out = {k: torch.zeros(n, n, dtype=torch.float64) for k in ("PD", "T1", "T2", "T2dash")}
    out["T1"][:] = 1.0
    out["T2"][:] = 0.1
    out["T2dash"][:] = 0.1
    for name, idx in LABELS.items():
        if name == "bg":
            continue
        m = lab == idx
        for k in ("PD", "T1", "T2", "T2dash"):
            out[k][m] = props[name][k]
    return out


def brain_phantom(n=64, b0_scale=1.0, b1_dev=0.2, device="cpu"):
    """Brain-like phantom: scalp fat, skull, cortical GM, WM, deep GM,
    ventricles, sulci and one lesion. Includes smooth B0 [Hz] and B1+ maps."""
    X, Y = _grid(n)
    lab = torch.zeros(n, n, dtype=torch.long)
    lab[_ellipse(X, Y, 0, 0, 0.92, 0.97)] = LABELS["fat"]
    lab[_ellipse(X, Y, 0, 0, 0.86, 0.91)] = 0                      # skull (no signal)
    lab[_ellipse(X, Y, 0, 0, 0.81, 0.86)] = LABELS["csf"]          # outer CSF rim
    lab[_ellipse(X, Y, 0, 0, 0.78, 0.84)] = LABELS["gm"]
    lab[_ellipse(X, Y, 0, 0.02, 0.62, 0.70)] = LABELS["wm"]
    lab[_ellipse(X, Y, -0.24, 0.08, 0.09, 0.17, 0.3)] = LABELS["gm"]   # deep GM
    lab[_ellipse(X, Y, 0.24, 0.08, 0.09, 0.17, -0.3)] = LABELS["gm"]
    lab[_ellipse(X, Y, -0.09, -0.05, 0.05, 0.25, 0.25)] = LABELS["csf"]  # ventricles
    lab[_ellipse(X, Y, 0.09, -0.05, 0.05, 0.25, -0.25)] = LABELS["csf"]
    lab[_ellipse(X, Y, 0.0, -0.74, 0.025, 0.12)] = LABELS["csf"]        # fissure
    lab[_ellipse(X, Y, 0.0, 0.76, 0.025, 0.10)] = LABELS["csf"]
    lab[_ellipse(X, Y, -0.55, -0.35, 0.10, 0.025, 0.6)] = LABELS["csf"]  # sulci
    lab[_ellipse(X, Y, 0.55, 0.35, 0.10, 0.025, 0.6)] = LABELS["csf"]
    lab[_ellipse(X, Y, 0.36, -0.36, 0.07, 0.07)] = LABELS["lesion"]
    maps = _maps_from_labels(lab)
    head = lab > 0
    maps["B0"] = b0_scale * (15.0 * X + 40.0 * torch.exp(-(X ** 2 + (Y + 0.75) ** 2) / 0.03)) * head
    maps["B1"] = 1.0 + b1_dev * (0.5 - (X ** 2 + Y ** 2))
    maps["labels"] = lab
    return {k: v.to(device=device, dtype=torch.float32 if k != "labels" else torch.long)
            for k, v in maps.items()}


def disc_phantom(n=64, device="cpu"):
    """Resolution / contrast disc phantom (similar in spirit to the Bruker
    phantom of the paper): a water disc with bars, squares and rings."""
    X, Y = _grid(n)
    PD = torch.zeros(n, n, dtype=torch.float64)
    T1 = torch.ones(n, n, dtype=torch.float64)
    T2 = torch.full((n, n), 0.1, dtype=torch.float64)
    disc = _ellipse(X, Y, 0, 0, 0.85, 0.85)
    PD[disc] = 1.0
    T1[disc] = 1.0
    T2[disc] = 0.12
    for x0 in (-0.35, 0.05):                                  # two bars
        PD[_rect(X, Y, x0, x0 + 0.12, -0.6, 0.6)] = 0.0
    for k, (cx, cy) in enumerate([(-0.6, -0.4), (-0.6, 0.0), (-0.6, 0.4), (0.5, -0.5), (0.5, 0.5)]):
        m = _rect(X, Y, cx - 0.08, cx + 0.08, cy - 0.08, cy + 0.08)
        PD[m] = 0.4 + 0.15 * k
        T1[m] = 0.3 + 0.4 * k
        T2[m] = 0.04 + 0.04 * k
    for (cx, cy) in [(0.45, 0.0), (-0.15, 0.68)]:             # rings
        ring = _ellipse(X, Y, cx, cy, 0.13, 0.13) & ~_ellipse(X, Y, cx, cy, 0.07, 0.07)
        PD[ring] = 0.0
    T2dash = torch.full((n, n), 0.1, dtype=torch.float64)
    B0 = 10.0 * X * disc
    B1 = torch.ones(n, n, dtype=torch.float64)
    lab = (PD > 0).long()
    out = dict(PD=PD, T1=T1, T2=T2, T2dash=T2dash, B0=B0, B1=B1)
    out = {k: v.to(device=device, dtype=torch.float32) for k, v in out.items()}
    out["labels"] = lab.to(device)
    return out


def coil_maps(n, n_coils=8, radius=1.4, width=0.9, device="cpu"):
    """Smooth complex receive sensitivities, normalised so sum_c |S_c|^2 = 1."""
    X, Y = _grid(n)
    maps = []
    for c in range(n_coils):
        ang = 2 * math.pi * c / n_coils
        cx, cy = radius * math.cos(ang), radius * math.sin(ang)
        mag = torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * width ** 2))
        ph = 0.6 * math.pi * (X * math.cos(ang) + Y * math.sin(ang)) + ang
        maps.append(mag * torch.exp(1j * ph))
    S = torch.stack(maps)
    S = S / torch.sqrt((S.abs() ** 2).sum(0, keepdim=True))
    return S.to(device=device, dtype=torch.complex64)


class SpinObject:
    """Spin-system descriptor in the shape the simulator expects.

    All tissue tensors are [B, V] (batch of independent objects, V voxels);
    pos is [B, V, 2] in pixel units. `index` holds flat image indices of the
    voxels when the object was built from maps (B = 1).
    """

    FIELDS = ("PD", "T1", "T2", "T2dash", "B0", "B1", "pos")

    def __init__(self, PD, T1, T2, T2dash, B0, B1, pos, index=None, n=None):
        self.PD, self.T1, self.T2, self.T2dash = PD, T1, T2, T2dash
        self.B0, self.B1, self.pos = B0, B1, pos
        self.index, self.n = index, n

    @property
    def shape(self):
        return tuple(self.PD.shape)

    def to(self, device):
        kw = {f: getattr(self, f).to(device) for f in self.FIELDS}
        idx = None if self.index is None else self.index.to(device)
        return SpinObject(**kw, index=idx, n=self.n)

    @staticmethod
    def from_maps(maps, threshold=1e-6):
        n = maps["PD"].shape[0]
        flat = maps["PD"].reshape(-1)
        index = torch.nonzero(flat > threshold).squeeze(1)
        ii, jj = index // n, index % n
        pos = torch.stack([jj - n / 2, ii - n / 2], -1).float()[None]
        get = lambda k: maps[k].reshape(-1)[index][None].float()
        return SpinObject(get("PD"), get("T1"), get("T2"), get("T2dash"), get("B0"), get("B1"),
                          pos.to(flat.device), index=index, n=n)

    def to_image(self, values, n=None):
        """Scatter per-voxel values [V] back into an [n, n] image."""
        n = n or self.n
        img = torch.zeros(n * n, dtype=values.dtype, device=values.device)
        img[self.index] = values
        return img.reshape(n, n)


def sparse_voxel_batch(batch, n, generator=None, device="cpu", t1_range=(0.25, 4.5),
                       t2_range=(0.02, 0.6), pd_range=(0.3, 1.0), b0_range=5.0, margin=2, block=1):
    """Sparse synthetic training set (paper section 3.1.1): every sample is a
    single non-zero voxel (or a small uniform block x block patch centred on
    `pos`) at a random position with random PD/T1/T2/B0. The first voxel of
    each sample is the centre voxel."""
    g = generator
    margin = max(margin, block // 2 + 1)
    u = lambda: torch.rand(batch, 1, generator=g)
    logu = lambda lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u())
    T1 = logu(*t1_range)
    T2 = torch.minimum(logu(*t2_range), 0.8 * T1)
    PD = pd_range[0] + (pd_range[1] - pd_range[0]) * u()
    T2dash = 0.05 + 0.15 * u()
    B0 = (2 * u() - 1) * b0_range
    B1 = torch.ones(batch, 1)
    ij = torch.randint(margin, n - margin, (batch, 1, 2), generator=g)
    pos = torch.stack([ij[..., 1] - n / 2, ij[..., 0] - n / 2], -1).float()
    if block > 1:
        h = block // 2
        o = torch.arange(-h, h + 1, dtype=torch.float32)
        oy, ox = torch.meshgrid(o, o, indexing="ij")
        off = torch.stack([ox.reshape(-1), oy.reshape(-1)], -1)
        off = torch.cat([off[(off == 0).all(1)], off[~(off == 0).all(1)]])   # centre first
        pos = pos + off[None]
        V = off.shape[0]
        PD, T1, T2, T2dash, B0, B1 = (t.expand(batch, V).contiguous() for t in (PD, T1, T2, T2dash, B0, B1))
    obj = SpinObject(PD, T1, T2, T2dash, B0, B1, pos, n=n)
    return obj.to(device)
