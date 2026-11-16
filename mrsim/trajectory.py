"""k-space trajectories, gradient waveform design and gradient imperfections.

Physical units: G [T/m], k [1/m], t [s]. Index units (used by the simulator
and recon) are k_idx = k * FOV (cycles / FOV).
"""
import math
import numpy as np

from . import GAMMA_BAR


# ----------------------------------------------------------------------------- index-unit trajectories

def radial(n_spokes, n_samples, kmax, golden=False, half=False):
    """Radial spokes through the centre (or centre-out if half). Returns list of [Ns, 2]."""
    out = []
    for s in range(n_spokes):
        ang = s * math.pi * (math.sqrt(5) - 1) / 2 * 2 if golden else s * (2 * math.pi if half else math.pi) / n_spokes
        if half:
            r = np.arange(n_samples) * kmax / (n_samples - 1)
        else:
            r = (np.arange(n_samples) - n_samples / 2) * (2 * kmax / n_samples)
        out.append(np.stack([r * math.cos(ang), r * math.sin(ang)], 1))
    return out


def propeller(n, n_blades, lines_per_blade):
    """PROPELLER: rotated rectangular Cartesian blades (index units)."""
    out = []
    kx = np.arange(n) - n / 2
    ky = np.arange(lines_per_blade) - lines_per_blade / 2
    for b in range(n_blades):
        ang = b * math.pi / n_blades
        c, s = math.cos(ang), math.sin(ang)
        for y in ky:
            out.append(np.stack([kx * c - y * s, kx * s + y * c], 1))
    return out


# ----------------------------------------------------------------------------- gradient design

def time_optimal_curve(curve, gmax, smax, dt):
    """Time-optimal traversal of a k-space curve [M, 2] (1/m) under |G| <= gmax
    and |dG/dt| <= smax (Lustig et al. 2008, simplified forward/backward pass).
    Returns (k [T, 2], G [T, 2]) on the raster dt."""
    d = np.diff(curve, axis=0)
    ds = np.linalg.norm(d, axis=1)
    s = np.concatenate([[0], np.cumsum(ds)])
    tang = np.gradient(curve, s, axis=0)
    curv = np.linalg.norm(np.gradient(tang, s, axis=0), axis=1)
    vmax_g = GAMMA_BAR * gmax                                    # 1/m/s
    amax = GAMMA_BAR * smax                                      # 1/m/s^2
    vlim = np.minimum(vmax_g, np.sqrt(amax / np.maximum(curv, 1e-12)))
    v = np.zeros_like(s)
    v[0] = 0.0
    for i in range(len(s) - 1):
        at = math.sqrt(max(amax ** 2 - (curv[i] * v[i] ** 2) ** 2, 0.0))
        v[i + 1] = min(vlim[i + 1], math.sqrt(v[i] ** 2 + 2 * at * ds[i]))
    for i in range(len(s) - 2, -1, -1):                          # ramp down at the end
        at = math.sqrt(max(amax ** 2 - (curv[i + 1] * v[i + 1] ** 2) ** 2, 0.0))
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * at * ds[i]))
    v = np.maximum(v, 1e-3 * vmax_g)
    t = np.concatenate([[0], np.cumsum(ds / (0.5 * (v[1:] + v[:-1])))])
    tt = np.arange(0, t[-1], dt)
    k = np.stack([np.interp(tt, t, curve[:, 0]), np.interp(tt, t, curve[:, 1])], 1)
    G = np.diff(k, axis=0, prepend=k[:1]) / (GAMMA_BAR * dt)
    return k, G


def spiral(fov, n, n_interleaves, gmax=40e-3, smax=150.0, dt=10e-6, alpha=1.0):
    """Variable-density spiral-out (alpha = 1: Archimedean; > 1: denser centre).
    Returns lists of k [T, 2] (1/m) and G [T, 2] (T/m) per interleaf."""
    kmax = n / (2 * fov)
    turns = n / (2 * n_interleaves)
    theta_max = 2 * math.pi * turns
    th = np.linspace(0, theta_max, 20000)
    r = kmax * (th / theta_max) ** alpha
    base = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    k0, G0 = time_optimal_curve(base, gmax, smax, dt)
    ks, Gs = [], []
    for i in range(n_interleaves):
        a = 2 * math.pi * i / n_interleaves
        Rm = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        ks.append(k0 @ Rm.T)
        Gs.append(G0 @ Rm.T)
    return ks, Gs


def trapezoid(area, gmax, smax, dt):
    """Minimum-time trapezoid waveform [T] (T/m) with the requested area [T s/m]."""
    a = abs(area)
    if a == 0:
        return np.zeros(0)
    if a <= gmax ** 2 / smax:
        tr = math.sqrt(a / smax)
        nr = max(1, math.ceil(tr / dt))
        amp = a / (nr * dt)
        w = np.concatenate([np.linspace(0, amp, nr + 1)[1:], np.linspace(amp, 0, nr + 1)[1:]])
    else:
        nr = math.ceil(gmax / smax / dt)
        nf = math.ceil((a / gmax - nr * dt) / dt)
        w = np.concatenate([np.linspace(0, 1, nr + 1)[1:], np.ones(nf), np.linspace(1, 0, nr + 1)[1:]])
    w = w * a / (w.sum() * dt)
    return math.copysign(1, area) * w


def radial_waveforms(fov, n, n_spokes, dwell=10e-6, gmax=40e-3, smax=150.0, dt=10e-6):
    """Physical radial readout per spoke: prephaser trapezoid to -kmax then a
    readout trapezoid with ADC on the flat top. Returns list of (G [T,2], adc_idx)."""
    dk = 1.0 / fov
    g_ro = dk / (GAMMA_BAR * dwell)
    assert g_ro <= gmax
    nr = math.ceil(g_ro / smax / dt)
    ramp = np.linspace(0, g_ro, nr + 1)[1:]
    ramp_area = ramp.sum() * dt
    flat = np.full(n, g_ro)
    ro = np.concatenate([ramp, flat, ramp[::-1]])
    kmax_area = (n / 2) * dk / GAMMA_BAR
    pre = trapezoid(-(kmax_area + ramp_area), gmax, smax, dt)
    wave = np.concatenate([pre, ro])
    adc = len(pre) + nr + np.arange(n)
    out = []
    for s in range(n_spokes):
        ang = s * math.pi / n_spokes
        out.append((np.stack([wave * math.cos(ang), wave * math.sin(ang)], 1), adc))
    return out


# ----------------------------------------------------------------------------- imperfections

def apply_delay(G, dt, delay):
    """Shift waveform by `delay` seconds (linear interpolation)."""
    t = np.arange(len(G)) * dt
    return np.stack([np.interp(t - delay, t, G[:, i], left=0, right=0) for i in range(G.shape[1])], 1)


def apply_eddy(G, dt, terms=((0.01, 0.5e-3),)):
    """Eddy currents: G_e(t) = - sum_i a_i * (dG/dt * exp(-t/tau_i)) * dt."""
    dG = np.diff(G, axis=0, prepend=np.zeros((1, G.shape[1])))
    out = G.copy()
    for a, tau in terms:
        decay = math.exp(-dt / tau)
        state = np.zeros(G.shape[1])
        for i in range(len(G)):
            state = state * decay + dG[i]
            out[i] -= a * state
    return out


def k_from_g(G, dt):
    return GAMMA_BAR * np.cumsum(G, axis=0) * dt


def concomitant_phase(G, dt, z0, B0=3.0):
    """Leading-order concomitant field for transverse gradients at slice offset z0:
    Bc = (Gx^2 + Gy^2) z0^2 / (2 B0). Returns accumulated phase [rad] per time point."""
    Bc = (G[:, 0] ** 2 + G[:, 1] ** 2) * z0 ** 2 / (2 * B0)
    return 2 * math.pi * GAMMA_BAR * np.cumsum(Bc) * dt


def slew(G, dt):
    return np.diff(G, axis=0, prepend=np.zeros((1, G.shape[1]))) / dt
