"""RF pulse design: hard, sinc, Gaussian, adiabatic hyperbolic secant and
2D spatially selective (spiral) pulses. Waveforms are complex B1 [T] sampled
on an RF raster dt."""
import math
import numpy as np

from . import GAMMA, GAMMA_BAR


def _scale_to_flip(env, dt, flip_deg):
    area = np.sum(env) * dt
    return env * math.radians(flip_deg) / (GAMMA * area)


def hard_pulse(duration, flip_deg, dt=2e-6):
    N = int(round(duration / dt))
    return _scale_to_flip(np.ones(N), dt, flip_deg).astype(complex)


def sinc_pulse(duration, tbw, flip_deg, dt=2e-6, window="hamming", phase=0.0):
    N = int(round(duration / dt))
    t = (np.arange(N) + 0.5) * dt - duration / 2
    env = np.sinc(tbw * t / duration)
    if window == "hamming":
        env = env * (0.54 + 0.46 * np.cos(2 * np.pi * t / duration))
    return _scale_to_flip(env, dt, flip_deg) * np.exp(1j * phase)


def gaussian_pulse(duration, flip_deg, dt=2e-6, tbw=2.7):
    """Gaussian truncated at the pulse edges; tbw sets sigma."""
    N = int(round(duration / dt))
    t = (np.arange(N) + 0.5) * dt - duration / 2
    sigma = duration / (tbw * 1.2)
    env = np.exp(-t ** 2 / (2 * sigma ** 2))
    return _scale_to_flip(env, dt, flip_deg).astype(complex)


def hs_pulse(duration=10e-3, dt=2e-6, beta=800.0, mu=4.9, b1max=15e-6):
    """Adiabatic full-passage hyperbolic secant inversion (Silver et al.).
    Amplitude A0 sech(beta t), frequency sweep -mu*beta*tanh(beta t)."""
    N = int(round(duration / dt))
    t = (np.arange(N) + 0.5) * dt - duration / 2
    amp = b1max / np.cosh(beta * t)
    dw = -mu * beta * np.tanh(beta * t)                 # rad/s
    ph = np.cumsum(dw) * dt
    return amp * np.exp(1j * ph)


def pulse_bandwidth(tbw, duration):
    return tbw / duration


def slice_select_gradient(bandwidth_hz, thickness_m):
    return bandwidth_hz / (GAMMA_BAR * thickness_m)


def sar_proxy(b1, dt):
    """RF energy proxy: integral of |B1|^2 dt  [uT^2 ms] (proportional to SAR)."""
    return float(np.sum(np.abs(b1 * 1e6) ** 2) * dt * 1e3)


def design_2d_small_tip(k_traj, target, fov, dt, lam=1e-2):
    """2D selective excitation via small-tip-angle least squares (Pauly 1989):
    m(r) = i*gamma * sum_t b1(t) exp(i 2 pi k(t).r) dt.
    k_traj [T, 2] excitation k-space (1/m), target [n, n] desired flip [rad]."""
    n = target.shape[0]
    c = (np.arange(n) - n / 2) * fov / n
    Y, X = np.meshgrid(c, c, indexing="ij")
    r = np.stack([X.ravel(), Y.ravel()], 1)
    A = 1j * GAMMA * dt * np.exp(1j * 2 * np.pi * (r @ k_traj.T))
    AH = A.conj().T
    b = np.linalg.solve(AH @ A + lam * np.trace(AH @ A).real / A.shape[1] * np.eye(A.shape[1]),
                        AH @ target.ravel().astype(complex))
    return b
