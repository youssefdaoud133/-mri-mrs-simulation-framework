"""Physics / numerics sanity checks. Run: python tests/run_tests.py"""
import math
import os
import sys
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mrsim import GAMMA  # noqa: E402
from mrsim.bloch import BlochEventSim  # noqa: E402
from mrsim.epg import fisp  # noqa: E402
from mrsim.phantom import SpinObject, brain_phantom, coil_maps  # noqa: E402
from mrsim.recon import (NUFFT, adjoint_recon, cartesian_recon, fft2c, ifft2c, nudft_forward,  # noqa: E402
                         normalize_dcf, pipe_dcf, sense_unfold)
from mrsim.rf import hard_pulse  # noqa: E402
from mrsim.rf_bloch import bloch_rf  # noqa: E402
from mrsim.sequence import Sequence, gre  # noqa: E402
from mrsim import trajectory as tj  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def single_voxel(PD=1.0, T1=1.0, T2=0.1, T2dash=float("inf"), B0=0.0):
    t = lambda v: torch.tensor([[v]], dtype=torch.float32)
    return SpinObject(t(PD), t(T1), t(T2), t(T2dash), t(B0), t(1.0), torch.zeros(1, 1, 2)).to(DEV)


def test_cartesian_adjoint_is_inverse():
    n = 16
    img = torch.randn(n, n, dtype=torch.complex64, device=DEV)
    ky, kx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
    k = torch.stack([kx.reshape(-1), ky.reshape(-1)], 1).float().to(DEV)
    s = nudft_forward(img, k)
    r1 = adjoint_recon(s, k, n)
    r2 = cartesian_recon(s, k, n)
    assert torch.allclose(r1, img, atol=1e-4), float((r1 - img).abs().max())
    assert torch.allclose(r2, img, atol=1e-4), float((r2 - img).abs().max())
    assert torch.allclose(ifft2c(fft2c(img)), img, atol=1e-5)


def test_gre_steady_state_matches_ernst():
    fa, TR, TE, T1, T2 = 30.0, 20e-3, 2e-3, 1.0, 0.1
    R = 300
    s = Sequence(R, 2, 1, DEV)
    for r in range(R):
        s.rf[r, 0], s.alpha[r, 0], s.dt[r, 0] = True, math.radians(fa), TE
        s.adc[r, 0] = True
        s.dt[r, 1], s.spoil[r, 1] = TR - TE, True
    sig = BlochEventSim().simulate(s, single_voxel(T1=T1, T2=T2))[0, 0]
    a, E1 = math.radians(fa), math.exp(-TR / T1)
    ernst = math.sin(a) * (1 - E1) / (1 - math.cos(a) * E1) * math.exp(-TE / T2)
    got = float(sig[-1].abs())
    assert abs(got - ernst) / ernst < 1e-3, (got, ernst)


def test_spin_echo_refocuses_t2dash():
    TE, T2, T2d = 40e-3, 0.1, 0.02
    obj = single_voxel(T1=1e6, T2=T2, T2dash=T2d)
    sim = BlochEventSim(n_iso=256)
    s = Sequence(1, 2, 1, DEV)
    s.rf[0, 0], s.alpha[0, 0], s.dt[0, 0] = True, math.pi / 2, TE / 2
    s.rf[0, 1], s.alpha[0, 1], s.phase[0, 1], s.dt[0, 1] = True, math.pi, math.pi / 2, TE / 2
    s.adc[0, 1] = True
    echo = float(sim.simulate(s, obj)[0, 0, 0].abs())
    f = Sequence(1, 1, 1, DEV)
    f.rf[0, 0], f.alpha[0, 0], f.dt[0, 0], f.adc[0, 0] = True, math.pi / 2, TE, True
    fid = float(sim.simulate(f, obj)[0, 0, 0].abs())
    assert abs(echo - math.exp(-TE / T2)) < 0.02, echo
    assert fid < 0.5 * echo, (fid, echo)


def test_gre_image_reproduces_pd_weighting():
    n = 32
    ph = brain_phantom(n, b0_scale=0.0, b1_dev=0.0)
    obj = SpinObject.from_maps(ph).to(DEV)
    seq = gre(n, fa_deg=5, TR=25e-3, TE=3.2e-3, device=DEV)
    sig = BlochEventSim().simulate(seq, obj)[0, 0]
    img = cartesian_recon(sig, seq.kspace(), n).abs().cpu()
    pd = ph["PD"]
    m = pd > 0
    corr = np.corrcoef(img[m].numpy(), pd[m].numpy())[0, 1]
    assert corr > 0.8, corr


def test_kb_gridding_matches_nudft():
    n = 32
    img = torch.zeros(n, n, dtype=torch.complex64, device=DEV)
    img[8:24, 10:20] = 1.0
    img[12:16, 4:8] = 0.5j
    trajs = tj.radial(48, 2 * n, n / 2)
    k = torch.tensor(np.concatenate(trajs), dtype=torch.float32, device=DEV)
    nu = NUFFT(k, n, osf=2.0, width=6)
    a, b = nu.forward(img), nudft_forward(img, k)
    err = float((a - b).norm() / b.norm())
    assert err < 1e-2, err
    s = torch.randn(len(k), dtype=torch.complex64, device=DEV)
    a2 = nu.adjoint(s)
    b2 = adjoint_recon(s, k, n) * n * n
    err2 = float((a2 - b2).norm() / b2.norm())
    assert err2 < 1e-2, err2
    # adjointness <Ax, y> == <x, A^H y>
    lhs = torch.vdot(a.reshape(-1), s)
    rhs = torch.vdot(img.reshape(-1), a2.reshape(-1))
    assert abs(complex(lhs - rhs)) / abs(complex(lhs)) < 1e-3


def test_pipe_dcf_gridding_recovers_image():
    n = 32
    ph = brain_phantom(n)
    img = ph["PD"].to(DEV).to(torch.complex64)
    trajs = tj.radial(int(math.pi / 2 * n) * 2, 2 * n, n / 2)
    k = torch.tensor(np.concatenate(trajs), dtype=torch.float32, device=DEV)
    nu = NUFFT(k, n)
    s = nudft_forward(img, k)
    w = normalize_dcf(pipe_dcf(nu), k)
    rec = nu.adjoint(s * w) / (n * n)
    m = img.abs() > 0
    err = float((rec.abs()[m] - img.abs()[m]).norm() / img.abs()[m].norm())
    assert err < 0.2, err


def test_sense_r2_noise_free():
    n, R = 32, 2
    img = brain_phantom(n)["PD"].to(DEV).to(torch.complex64)
    S = coil_maps(n, 8, device=DEV)
    k = fft2c(S * img[None])
    ky = torch.arange(n) - n // 2
    mask = ((ky % R) == 0).to(DEV)[:, None].float()
    alias = ifft2c(k * mask) * R
    rec, g = sense_unfold(alias, S, R)
    err = float((rec - img).norm() / img.norm())
    assert err < 1e-3, err
    assert float(g.min()) >= 0.99


def test_epg_matches_isochromat_bloch():
    N, fa, TR, TE, T1, T2 = 40, math.radians(40), 10e-3, 2e-3, 0.8, 0.08
    flips = torch.full((N,), fa)
    ref = fisp(torch.tensor([T1]), torch.tensor([T2]), flips, torch.full((N,), TR), TE,
               inversion=False)[0].abs()
    s = Sequence(N, 2, 1, DEV)
    for r in range(N):
        s.rf[r, 0], s.alpha[r, 0], s.dt[r, 0], s.adc[r, 0] = True, fa, TE, True
        s.gx[r, 1], s.dt[r, 1] = 1.0, TR - TE          # one cycle of intravoxel dephasing
    obj = single_voxel(T1=T1, T2=T2)
    sim = BlochEventSim(n_iso=400, intravoxel=True)
    sig = sim.simulate(s, obj)[0, 0].abs().cpu()
    err = float((sig - ref).abs().max() / ref.max())
    assert err < 0.03, err


def test_hard_pulse_flip():
    b1 = hard_pulse(1e-3, 90.0)
    m = bloch_rf(b1, 2e-6)
    assert abs(m[0, 1] - 1.0) < 1e-6 and abs(m[0, 2]) < 1e-6, m


def test_simulator_is_differentiable():
    n = 8
    obj = SpinObject.from_maps(brain_phantom(n)).to(DEV)
    seq = gre(n, 5, TR=10e-3, TE=2e-3, dwell=0.1e-3, device=DEV)
    a = seq.alpha.clone().requires_grad_(True)
    gy = seq.gy.clone().requires_grad_(True)
    seq.alpha, seq.gy = a, gy
    img = adjoint_recon(BlochEventSim(n_iso=2).simulate(seq, obj)[0, 0], seq.kspace(), n)
    img.abs().sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert torch.isfinite(gy.grad).all() and gy.grad.abs().sum() > 0


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
