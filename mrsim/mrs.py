"""MR spectroscopy on top of the event Bloch simulator.

Each metabolite resonance is one 'voxel' of a spin system whose off-resonance
equals its chemical shift; T2' (Lorentzian isochromats) models shim quality.
PRESS (90-180-180) timing is built exactly with events; the FID/echo is sampled
with ADC events at the spectral dwell time and Fourier transformed.
"""
import math
import torch

from .phantom import SpinObject
from .sequence import Sequence

WATER_PPM = 4.7

# name: list of (ppm, relative protons), T1 [s], T2 [s], concentration [mM]
METABOLITES = {
    "NAA":  dict(lines=[(2.01, 3.0)], T1=1.4, T2=0.25, conc=12.0),
    "Cr":   dict(lines=[(3.03, 3.0), (3.92, 2.0)], T1=1.5, T2=0.15, conc=8.0),
    "Cho":  dict(lines=[(3.20, 9.0)], T1=1.2, T2=0.20, conc=2.0),
    "mI":   dict(lines=[(3.56, 4.0), (4.06, 1.0)], T1=1.2, T2=0.18, conc=6.0),
    "Glx":  dict(lines=[(2.35, 2.0), (3.75, 1.0)], T1=1.2, T2=0.12, conc=10.0),
    "Lac":  dict(lines=[(1.33 - 0.0275, 1.5), (1.33 + 0.0275, 1.5)], T1=1.6, T2=0.24, conc=2.0, J=6.9),
}


def ppm_to_hz(ppm, B0=3.0):
    return (ppm - WATER_PPM) * 42.577478 * B0


def spin_system(metabolites=None, B0=3.0, t2dash=0.08, water_residual=0.0, device="cpu"):
    """Build a SpinObject with one voxel per resonance line. Returns (obj, names)."""
    metabolites = metabolites or METABOLITES
    PD, T1, T2, f, names = [], [], [], [], []
    for name, m in metabolites.items():
        for ppm, nh in m["lines"]:
            PD.append(m["conc"] * nh / 3.0 * 1e-2)
            T1.append(m["T1"])
            T2.append(m["T2"])
            f.append(ppm_to_hz(ppm, B0))
            names.append(name)
    if water_residual > 0:
        PD.append(water_residual)
        T1.append(1.5)
        T2.append(0.08)
        f.append(0.0)
        names.append("water")
    V = len(PD)
    t = lambda x: torch.tensor(x, dtype=torch.float32)[None]
    obj = SpinObject(t(PD), t(T1), t(T2), torch.full((1, V), t2dash), t(f), torch.ones(1, V),
                     torch.zeros(1, V, 2))
    return obj.to(device), names


def press(TE1=15e-3, TE2=15e-3, n_samples=1024, dwell=0.5e-3, device="cpu"):
    """PRESS: 90x - TE1/2 - 180y - (TE1+TE2)/2 - 180y - TE2/2 - echo, then ADC."""
    s = Sequence(1, 3 + n_samples, 1, device, "PRESS")
    s.rf[0, 0], s.alpha[0, 0], s.dt[0, 0] = True, math.pi / 2, TE1 / 2
    s.rf[0, 1], s.alpha[0, 1], s.phase[0, 1], s.dt[0, 1] = True, math.pi, math.pi / 2, (TE1 + TE2) / 2
    s.rf[0, 2], s.alpha[0, 2], s.phase[0, 2], s.dt[0, 2] = True, math.pi, math.pi / 2, TE2 / 2 - dwell
    s.adc[0, 3:] = True
    s.dt[0, 3:] = dwell
    return s


def fid_sequence(n_samples=1024, dwell=0.5e-3, fa_deg=90.0, device="cpu"):
    s = Sequence(1, 1 + n_samples, 1, device, "FID")
    s.rf[0, 0], s.alpha[0, 0] = True, math.radians(fa_deg)
    s.adc[0, 1:] = True
    s.dt[0, 1:] = dwell
    return s


def j_modulation(names, TE, metabolites=None):
    """Weakly coupled doublet (lactate) spin-echo modulation cos(pi J TE)."""
    metabolites = metabolites or METABOLITES
    return torch.tensor([math.cos(math.pi * metabolites[n].get("J", 0.0) * TE) if n in metabolites else 1.0
                         for n in names])


def spectrum(fid, dwell, B0=3.0, lb_hz=0.0, zero_fill=1):
    """Apodised (and optionally zero-filled) FFT spectrum and ppm axis (ascending ppm)."""
    N0 = fid.shape[-1]
    t = torch.arange(N0, device=fid.device) * dwell
    f = fid * torch.exp(-math.pi * lb_hz * t)
    N = N0 * zero_fill
    spec = torch.fft.fftshift(torch.fft.fft(f, n=N, dim=-1), dim=-1)
    freq = torch.fft.fftshift(torch.fft.fftfreq(N, d=dwell)).to(fid.device)
    ppm = WATER_PPM + freq / (42.577478 * B0)
    return ppm, spec


def fit_basis(spec, basis, ppm, lo=1.0, hi=4.2):
    """Linear least-squares fit of complex basis spectra [M, F] to spec [F]."""
    m = (ppm >= lo) & (ppm <= hi)
    A = torch.cat([basis[:, m].real, basis[:, m].imag], 1).T.double()
    b = torch.cat([spec[m].real, spec[m].imag]).double()
    coef = torch.linalg.lstsq(A, b[:, None]).solution[:, 0]
    return coef.float()
