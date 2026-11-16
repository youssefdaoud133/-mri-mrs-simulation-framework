"""Reconstruction: FFT, MRzero adjoint, NUFFT/gridding, density compensation,
iterative (CG) least squares, SENSE, GRAPPA and compressed sensing.

Signal model used throughout (matches the Bloch simulator):
    s(k) = sum_x m(x) exp(+i 2 pi k.x / n),   k in index units (cycles/FOV),
    x in pixel units with x = j - n/2.
"""
import math
import torch


# ----------------------------------------------------------------------------- basics

def fft2c(img):
    """Orthonormal centred 2D DFT using the simulator sign convention (e^{+i})."""
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(img, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def ifft2c(ksp):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(ksp, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def pixel_grid(n, device="cpu"):
    c = torch.arange(n, device=device, dtype=torch.float32) - n / 2
    Y, X = torch.meshgrid(c, c, indexing="ij")
    return X.reshape(-1), Y.reshape(-1)


def adjoint_recon(s, k, n, norm=None):
    """MRzero reconstruction r = E(g)^H s / norm (differentiable w.r.t. s and k).
    s: [..., N] complex, k: [N, 2]. Returns [..., n, n]."""
    X, Y = pixel_grid(n, s.device)
    ph = -2 * math.pi / n * (k[:, 0:1] * X[None] + k[:, 1:2] * Y[None])     # [N, n*n]
    E_h = torch.exp(1j * ph)
    img = s @ E_h
    return img.reshape(*s.shape[:-1], n, n) / (norm or n * n)


def nudft_forward(img, k):
    """Exact non-uniform DFT: img [..., n, n] -> samples [..., N]."""
    n = img.shape[-1]
    X, Y = pixel_grid(n, img.device)
    ph = 2 * math.pi / n * (k[:, 0:1] * X[None] + k[:, 1:2] * Y[None])
    return img.reshape(*img.shape[:-2], n * n) @ torch.exp(1j * ph).T


def samples_to_grid(s, k, n):
    """Place Cartesian samples (integer k) onto an [n, n] k-space grid (k index -n/2..n/2-1, wrap)."""
    kk = torch.round(k).long()
    ix = torch.remainder(kk[:, 0] + n // 2, n)
    iy = torch.remainder(kk[:, 1] + n // 2, n)
    grid = torch.zeros(*s.shape[:-1], n * n, dtype=s.dtype, device=s.device)
    grid[..., iy * n + ix] = s
    return grid.reshape(*s.shape[:-1], n, n)


def cartesian_recon(s, k, n):
    """Grid integer-k samples and inverse FFT (same scaling as adjoint_recon)."""
    return ifft2c(samples_to_grid(s, k, n)) / n


def rss(imgs, dim=0):
    return torch.sqrt((imgs.abs() ** 2).sum(dim))


def nrmse(x, ref):
    return float(torch.linalg.norm((x - ref).reshape(-1)) / torch.linalg.norm(ref.reshape(-1)))


def scaled_nrmse(x, ref):
    """NRMSE of magnitudes after optimal real scaling of x onto ref."""
    a, b = x.abs().reshape(-1), ref.abs().reshape(-1)
    c = (a * b).sum() / (a * a).sum().clamp_min(1e-20)
    return float(torch.linalg.norm(c * a - b) / torch.linalg.norm(b))


# ----------------------------------------------------------------------------- NUFFT (Kaiser-Bessel gridding)

class NUFFT:
    """Gridding-based NUFFT with a Kaiser-Bessel kernel.
    forward(img) ~ nudft_forward(img, k);  adjoint(s) ~ E^H s (unnormalised)."""

    def __init__(self, k, n, osf=2.0, width=4):
        self.n, self.osf, self.W = n, osf, width
        self.G = int(round(osf * n))
        self.device = k.device
        W = width
        self.beta = math.pi * math.sqrt((W / osf) ** 2 * (osf - 0.5) ** 2 - 0.8)
        u = k * osf + self.G / 2                                     # oversampled grid coords
        j0 = torch.ceil(u - W / 2)
        offs = torch.arange(W, device=k.device, dtype=k.dtype)
        jx = j0[:, 0:1] + offs[None]                                 # [N, W]
        jy = j0[:, 1:2] + offs[None]
        wx = self._kb(jx - u[:, 0:1])
        wy = self._kb(jy - u[:, 1:2])
        jx = torch.remainder(jx.long(), self.G)
        jy = torch.remainder(jy.long(), self.G)
        self.idx = (jy[:, :, None] * self.G + jx[:, None, :]).reshape(-1)     # [N*W*W]
        self.w = (wy[:, :, None] * wx[:, None, :]).reshape(len(k), -1).to(torch.complex64)
        self.N = len(k)
        # de-apodisation: transform of the kernel itself
        delta = torch.zeros(1, dtype=torch.complex64, device=k.device)
        z = torch.zeros(1, 2, device=k.device, dtype=k.dtype)
        self.apod = None
        apod = NUFFT._grid_to_img(self, self._spread_with(delta + 1, z))
        self.apod = apod.real.clamp_min(1e-6)

    def _kb(self, d):
        W, b = self.W, self.beta
        arg = (1 - (2 * d / W) ** 2).clamp_min(0)
        return torch.special.i0(b * torch.sqrt(arg)) / torch.special.i0(torch.tensor(b)) * ((2 * d).abs() <= W)

    def _spread_with(self, s, k):
        tmp = NUFFT.__new__(NUFFT)
        tmp.n, tmp.osf, tmp.W, tmp.G, tmp.beta = self.n, self.osf, self.W, self.G, self.beta
        u = k * self.osf + self.G / 2
        j0 = torch.ceil(u - self.W / 2)
        offs = torch.arange(self.W, device=k.device, dtype=k.dtype)
        jx, jy = j0[:, 0:1] + offs[None], j0[:, 1:2] + offs[None]
        wx, wy = self._kb(jx - u[:, 0:1]), self._kb(jy - u[:, 1:2])
        jx, jy = torch.remainder(jx.long(), self.G), torch.remainder(jy.long(), self.G)
        idx = (jy[:, :, None] * self.G + jx[:, None, :]).reshape(-1)
        w = (wy[:, :, None] * wx[:, None, :]).reshape(len(k), -1).to(torch.complex64)
        grid = torch.zeros(self.G * self.G, dtype=torch.complex64, device=k.device)
        grid.index_add_(0, idx, (s[:, None] * w).reshape(-1))
        return grid.reshape(self.G, self.G)

    def spread(self, s):
        """Samples [..., N] -> oversampled k-space grid [..., G, G]."""
        lead = s.shape[:-1]
        s2 = s.reshape(-1, self.N)
        out = torch.zeros(s2.shape[0], self.G * self.G, dtype=torch.complex64, device=s.device)
        vals = (s2[:, :, None] * self.w[None]).reshape(s2.shape[0], -1)
        out.index_add_(1, self.idx, vals)
        return out.reshape(*lead, self.G, self.G)

    def interp(self, grid):
        """Oversampled grid [..., G, G] -> samples [..., N]."""
        lead = grid.shape[:-2]
        g2 = grid.reshape(-1, self.G * self.G)
        vals = g2[:, self.idx].reshape(g2.shape[0], self.N, -1)
        return (vals * self.w[None]).sum(-1).reshape(*lead, self.N)

    def _grid_to_img(self, grid):
        G, n = self.G, self.n
        img = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(grid, dim=(-2, -1))), dim=(-2, -1))
        c0 = G // 2 - n // 2
        img = img[..., c0:c0 + n, c0:c0 + n]
        return img if self.apod is None else img / self.apod

    def adjoint(self, s):
        return self._grid_to_img(self.spread(s))

    def forward(self, img):
        G, n = self.G, self.n
        img = img / self.apod
        pad = torch.zeros(*img.shape[:-2], G, G, dtype=torch.complex64, device=img.device)
        c0 = G // 2 - n // 2
        pad[..., c0:c0 + n, c0:c0 + n] = img
        grid = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(pad, dim=(-2, -1))), dim=(-2, -1)) * G * G
        return self.interp(grid)


def pipe_dcf(nufft, iters=20):
    """Iterative density compensation (Pipe & Menon 1999): w <- w / (C * w)."""
    w = torch.ones(nufft.N, dtype=torch.complex64, device=nufft.device)
    for _ in range(iters):
        conv = nufft.interp(nufft.spread(w)).real.clamp_min(1e-12)
        w = w / conv
    return w.real


def normalize_dcf(w, k, area=None):
    """Scale DCF so that sum(w) equals the covered k-space area (index units)."""
    if area is None:
        area = math.pi * float(k.norm(dim=1).max()) ** 2
    return w * area / w.sum()


def radial_dcf(k):
    """Analytic ramp (|k|) DCF for radial sampling, with a non-zero centre value."""
    r = k.norm(dim=1)
    dr = r[r > 0].min() if (r > 0).any() else torch.tensor(1.0)
    return torch.clamp(r, min=float(dr) / 4)


def gridding_recon(s, k, n, dcf=None, osf=2.0, width=4, nufft=None):
    nu = nufft or NUFFT(k, n, osf, width)
    if dcf is None:
        dcf = normalize_dcf(pipe_dcf(nu), k)
    return nu.adjoint(s * dcf) / (n * n)


# ----------------------------------------------------------------------------- iterative

def cg(normal_op, rhs, x0=None, iters=20, tol=1e-6):
    """Conjugate gradient for Hermitian positive (semi-)definite normal_op."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs - normal_op(x)
    p = r.clone()
    rs = torch.vdot(r.reshape(-1), r.reshape(-1)).real
    rs0 = rs
    for _ in range(iters):
        Ap = normal_op(p)
        a = rs / torch.vdot(p.reshape(-1), Ap.reshape(-1)).real.clamp_min(1e-30)
        x = x + a * p
        r = r - a * Ap
        rs_new = torch.vdot(r.reshape(-1), r.reshape(-1)).real
        if rs_new < tol * tol * rs0:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


def cg_sense_noncart(s, k, n, coils=None, iters=15, lam=0.0, nufft=None, dcf=None):
    """Iterative (CG-)SENSE for arbitrary trajectories. s: [C, N]; coils: [C, n, n]."""
    nu = nufft or NUFFT(k, n)
    if coils is None:
        coils = torch.ones(1, n, n, dtype=torch.complex64, device=s.device)
        s = s.reshape(1, -1)
    w = torch.ones(nu.N, device=s.device) if dcf is None else dcf
    A = lambda x: nu.forward(coils * x[None])
    AH = lambda y: (coils.conj() * nu.adjoint(y * w)).sum(0)
    rhs = AH(s)
    scale = float(rhs.abs().max()) or 1.0
    x = cg(lambda x: AH(A(x)) + lam * x, rhs / scale, iters=iters) * scale
    return x


def undersample_mask(n, R, acs=0, kind="uniform", seed=0, device="cpu"):
    """Row (ky) sampling mask [n, n]. kind: uniform (every R-th line through
    ky = 0) or 'random' variable-density (Poisson-like, denser at centre)."""
    m = torch.zeros(n, dtype=torch.bool)
    ky = torch.arange(n) - n // 2
    if kind == "uniform":
        m[(ky % R) == 0] = True
    else:
        g = torch.Generator().manual_seed(seed)
        p = (1 - ky.abs().float() / (n / 2)) ** 2 + 0.05
        lo, hi = n // 2 - acs // 2, n // 2 + (acs - acs // 2)
        if acs:
            m[lo:hi] = True
            p[lo:hi] = 0
        extra = max(int(round(n / R)) - int(m.sum()), 0)
        if extra:
            m[torch.multinomial(p, extra, replacement=False, generator=g)] = True
    if acs:
        m[n // 2 - acs // 2: n // 2 + (acs - acs // 2)] = True
    return m[:, None].expand(n, n).to(device)


def sense_cartesian(ksp, coils, mask, iters=30, lam=0.0):
    """CG-SENSE for Cartesian undersampling. ksp [C, n, n] (ortho FFT units)."""
    A = lambda x: mask * fft2c(coils * x[None])
    AH = lambda y: (coils.conj() * ifft2c(mask * y)).sum(0)
    return cg(lambda x: AH(A(x)) + lam * x, AH(ksp), iters=iters)


def sense_unfold(alias, coils, R):
    """Analytic SENSE unfolding + g-factor for uniform R-fold ky undersampling
    sampled at ky % R == 0 (n divisible by R). alias: [C, n, n] = R x zero-filled
    coil images. Returns (image, g-factor)."""
    C, n, _ = coils.shape
    m = n // R
    img = torch.zeros(n, n, dtype=torch.complex64, device=alias.device)
    g = torch.zeros(n, n, device=alias.device)
    for y0 in range(m):
        rows = [(y0 + j * m) for j in range(R)]
        S = coils[:, rows, :].permute(2, 0, 1)                         # [n(x), C, R]
        a = alias[:, y0, :].T[..., None]                                 # [n, C, 1]
        SH = S.conj().transpose(1, 2)
        SHS = SH @ S + 1e-6 * torch.eye(R, device=S.device)
        inv = torch.linalg.inv(SHS)
        u = inv @ SH @ a                                                 # [n, R, 1]
        for j, row in enumerate(rows):
            img[row] = u[:, j, 0]
            g[row] = torch.sqrt((torch.diagonal(inv, dim1=1, dim2=2)[:, j] *
                                 torch.diagonal(SHS, dim1=1, dim2=2)[:, j]).real.clamp_min(0))
    return img, g


def grappa(ksp, mask_rows, R, acs_rows, kx_half=1, lam=1e-3):
    """1D GRAPPA along ky. ksp: [C, n, n] zero-filled k-space; mask_rows: bool [n]
    rows acquired (incl. ACS); acs_rows: index tensor of fully sampled rows."""
    C, n, _ = ksp.shape
    out = ksp.clone()
    kxo = list(range(-kx_half, kx_half + 1))
    ky = torch.arange(n) - n // 2
    pattern = (ky % R) == 0
    acs = sorted(int(a) for a in acs_rows)
    acs_set = set(acs)

    def sources(K, rows_a, rows_b):
        feats = []
        for rr in (rows_a, rows_b):
            blk = K[:, rr, :]                                           # [C, Nr, n]
            for o in kxo:
                feats.append(torch.roll(blk, -o, dims=2))
        F = torch.stack(feats, 0)                                       # [S, C, Nr, n]
        return F.permute(2, 3, 0, 1).reshape(-1, len(feats) * C)
    for m in range(1, R):
        ys = [y for y in acs if (y - m) in acs_set and (y - m + R) in acs_set]
        if not ys:
            continue
        ys_t = torch.tensor(ys)
        A = sources(ksp, ys_t - m, ys_t - m + R)
        Bt = ksp[:, ys_t, :].permute(1, 2, 0).reshape(-1, C)
        AH = A.conj().T
        W = torch.linalg.solve(AH @ A + lam * torch.trace(AH @ A).real / A.shape[1] *
                               torch.eye(A.shape[1], dtype=A.dtype, device=A.device), AH @ Bt)
        targets = [y for y in range(n) if not bool(mask_rows[y]) and int(ky[y]) % R == m]
        if not targets:
            continue
        t = torch.tensor(targets)
        ra = torch.remainder(t - m, n)
        rb = torch.remainder(t - m + R, n)
        A2 = sources(ksp, ra, rb)
        est = (A2 @ W).reshape(len(targets), n, C).permute(2, 0, 1)
        out[:, t, :] = est
    return out


# ----------------------------------------------------------------------------- compressed sensing

def haar2(x, levels):
    c = x.clone()
    n = x.shape[-1]
    for _ in range(levels):
        b = c[..., :n, :n]
        a00, a10, a01, a11 = b[..., 0::2, 0::2], b[..., 1::2, 0::2], b[..., 0::2, 1::2], b[..., 1::2, 1::2]
        ll = (a00 + a10 + a01 + a11) / 2
        lh = (a00 - a10 + a01 - a11) / 2
        hl = (a00 + a10 - a01 - a11) / 2
        hh = (a00 - a10 - a01 + a11) / 2
        h = n // 2
        c[..., :h, :h], c[..., h:n, :h], c[..., :h, h:n], c[..., h:n, h:n] = ll, lh, hl, hh
        n = h
    return c


def ihaar2(c, levels):
    x = c.clone()
    n = c.shape[-1] >> (levels - 1)
    for _ in range(levels):
        h = n // 2
        ll, lh, hl, hh = x[..., :h, :h], x[..., h:n, :h], x[..., :h, h:n], x[..., h:n, h:n]
        b = torch.zeros_like(x[..., :n, :n])
        b[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
        b[..., 1::2, 0::2] = (ll - lh + hl - hh) / 2
        b[..., 0::2, 1::2] = (ll + lh - hl - hh) / 2
        b[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
        x[..., :n, :n] = b
        n *= 2
    return x


def soft(z, t):
    mag = z.abs()
    return z * (mag - t).clamp_min(0) / mag.clamp_min(1e-12)


def cs_fista(ksp, mask, coils=None, lam=1e-3, iters=100, levels=3):
    """SENSE-CS: min 0.5||M F S x - y||^2 + lam ||Haar(x)||_1 via FISTA
    (orthonormal FFT, sum|S|^2 = 1, so the Lipschitz constant is <= 1)."""
    if coils is None:
        coils = torch.ones(1, *ksp.shape[-2:], dtype=torch.complex64, device=ksp.device)
        ksp = ksp.reshape(1, *ksp.shape[-2:])
    A = lambda x: mask * fft2c(coils * x[None])
    AH = lambda y: (coils.conj() * ifft2c(mask * y)).sum(0)
    x = AH(ksp)
    z, t = x.clone(), 1.0
    n = x.shape[-1]
    keep = n >> levels
    for _ in range(iters):
        g = z - AH(A(z) - ksp)
        c = haar2(g, levels)
        lowpass = c[:keep, :keep].clone()
        c = soft(c, lam)
        c[:keep, :keep] = lowpass
        x_new = ihaar2(c, levels)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x
