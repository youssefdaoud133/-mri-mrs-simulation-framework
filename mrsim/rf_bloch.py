"""Time-stepped Bloch simulation for shaped RF pulses (hard-pulse
approximation with exact rotations per raster step).

dM/dt = gamma M x B  with B = (Re b1, Im b1, G.r + df/gamma_bar) * (b1_scale on b1)
"""
import numpy as np

from . import GAMMA, GAMMA_BAR


def bloch_rf(b1, dt, pos=None, gx=None, gy=None, gz=None, df=0.0, b1_scale=1.0, m0=None,
             T1=None, T2=None):
    """Simulate one RF waveform for P spins.
    b1 [T] complex; gx/gy/gz [T] gradient waveforms [T/m] (or None);
    pos [P, 3] positions [m]; df [P] off-resonance [Hz]; b1_scale [P].
    Returns M [P, 3]."""
    T = len(b1)
    if pos is None:
        pos = np.zeros((1, 3))
    P = pos.shape[0]
    df = np.broadcast_to(np.asarray(df, float), (P,))
    b1s = np.broadcast_to(np.asarray(b1_scale, float), (P,))
    m = np.tile(np.array([0.0, 0.0, 1.0]), (P, 1)) if m0 is None else np.array(m0, float).copy()
    zero = np.zeros(T)
    gx = zero if gx is None else gx
    gy = zero if gy is None else gy
    gz = zero if gz is None else gz
    E1 = None if T1 is None else np.exp(-dt / np.asarray(T1))
    E2 = None if T2 is None else np.exp(-dt / np.asarray(T2))
    for t in range(T):
        bx = b1[t].real * b1s
        by = b1[t].imag * b1s
        bz = gx[t] * pos[:, 0] + gy[t] * pos[:, 1] + gz[t] * pos[:, 2] + df / GAMMA_BAR
        w = GAMMA * np.stack([bx, by, bz], 1)
        ang = np.linalg.norm(w, axis=1) * dt
        nrm = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-30)
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        cross = np.cross(nrm, m)
        dot = np.sum(nrm * m, 1, keepdims=True)
        m = m * c - cross * s + nrm * dot * (1 - c)
        if E2 is not None:
            m[:, 0] *= E2
            m[:, 1] *= E2
        if E1 is not None:
            m[:, 2] = m[:, 2] * E1 + (1 - E1)
    return m


def free_precess(m, phase):
    """Rotate transverse magnetisation by -phase (gradient / off-resonance), phase [P] rad."""
    mxy = (m[:, 0] + 1j * m[:, 1]) * np.exp(-1j * phase)
    out = m.copy()
    out[:, 0], out[:, 1] = mxy.real, mxy.imag
    return out


def slice_profile(b1, dt, gz, z, rephase=True, df=0.0, b1_scale=1.0):
    """Excitation profile along z for a constant slice-select gradient gz [T/m]."""
    pos = np.zeros((len(z), 3))
    pos[:, 2] = z
    g = np.full(len(b1), gz)
    m = bloch_rf(b1, dt, pos, gz=g, df=df, b1_scale=b1_scale)
    if rephase:
        m = free_precess(m, -GAMMA * gz * z * len(b1) * dt / 2)
    return m
