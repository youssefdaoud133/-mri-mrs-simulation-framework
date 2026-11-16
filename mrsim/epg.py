"""Extended Phase Graph (EPG) simulation (Weigel 2015), vectorised over a
dictionary of tissues. Used for MR fingerprinting dictionaries and as an
independent cross-check of the isochromat Bloch simulator."""
import math
import torch


def rf_matrix(alpha, phi):
    """Weigel's T-matrix (3x3) for flip alpha about axis phi, broadcast over [D]."""
    a, p = torch.as_tensor(alpha), torch.as_tensor(phi)
    c2, s2 = torch.cos(a / 2) ** 2, torch.sin(a / 2) ** 2
    sa, ca = torch.sin(a), torch.cos(a)
    e = lambda x: torch.exp(1j * x)
    T = torch.stack([
        torch.stack([c2 + 0j, e(2 * p) * s2, -1j * e(p) * sa], -1),
        torch.stack([e(-2 * p) * s2, c2 + 0j, 1j * e(-p) * sa], -1),
        torch.stack([-0.5j * e(-p) * sa, 0.5j * e(p) * sa, ca + 0j], -1),
    ], -2)
    return T


def fisp(T1, T2, flips, TRs, TE, phases=None, inversion=True, TI=20e-3, n_states=None, b1=1.0):
    """Unbalanced SSFP (FISP) MRF signal, one dephasing gradient per TR.
    T1, T2: [D]; flips [N] rad; TRs [N] s. Returns complex signal [D, N] (echo at TE)."""
    D = T1.shape[0]
    N = len(flips)
    S = n_states or min(N + 1, 64)
    dev = T1.device
    F = torch.zeros(D, 3, S, dtype=torch.complex64, device=dev)   # rows: F+, F-, Z
    F[:, 2, 0] = 1.0
    b1 = torch.as_tensor(b1, device=dev).reshape(-1) if not isinstance(b1, float) else torch.full((D,), b1, device=dev)
    if inversion:
        F[:, 2, 0] = -1.0
        E1 = torch.exp(-TI / T1)
        F[:, 2, 0] = F[:, 2, 0] * E1 + (1 - E1)
    phases = torch.zeros(N) if phases is None else phases
    out = torch.zeros(D, N, dtype=torch.complex64, device=dev)
    for i in range(N):
        Tm = rf_matrix(flips[i] * b1, torch.full((D,), float(phases[i]), device=dev))  # [D,3,3]
        F = Tm @ F
        E1, E2 = torch.exp(-TE / T1), torch.exp(-TE / T2)
        F = _relax(F, E1, E2)
        out[:, i] = F[:, 0, 0]
        tr = float(TRs[i]) - TE
        E1, E2 = torch.exp(-tr / T1), torch.exp(-tr / T2)
        F = _relax(F, E1, E2)
        F = _shift(F)
    return out


def _relax(F, E1, E2):
    F = F.clone()
    F[:, 0:2] = F[:, 0:2] * E2[:, None, None]
    F[:, 2] = F[:, 2] * E1[:, None]
    F[:, 2, 0] = F[:, 2, 0] + (1 - E1)
    return F


def _shift(F):
    """Dephasing by one gradient period: F+ states move up, F- states move down."""
    G = torch.zeros_like(F)
    G[:, 0, 1:] = F[:, 0, :-1]
    G[:, 1, :-1] = F[:, 1, 1:]
    G[:, 0, 0] = torch.conj(G[:, 1, 0])
    G[:, 2] = F[:, 2]
    return G
