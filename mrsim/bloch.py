"""Differentiable event-based Bloch simulator (MRzero Algorithm 1).

For each repetition r and event a:
    m = FLIP(alpha[r,a] * B1+, phase[r,a]) m          (only where seq.rf is True)
    m = RELAX(dt[r,a]) m + (1 - RELAX) m0
    m = FREEPRECESS(dt[r,a]) m                          (B0 + T2' isochromat spread)
    m = GRADPRECESS(gx[r,a], gy[r,a]) m
    s[r,a] = ADC(adc[r,a]) m_transverse                 (+ noise)
    m_transverse = 0                                    (ideal spoiler, if seq.spoil)

The transverse magnetisation is stored as a complex tensor and Mz as a real
tensor with shape [B, V, I] (batch, voxels, isochromats). Runs of events
without RF are evaluated in closed form (cumulative phase and decay), which
gives the same result as stepping event by event but is much faster. Every
operation is a torch op, so gradients w.r.t. sequence parameters (and tissue
parameters) are available through autograd.
"""
import math
import torch


class BlochEventSim:
    def __init__(self, n_iso=1, intravoxel=False, max_elems=2 ** 23, seed=1):
        """n_iso: isochromats per voxel. T2' is modelled with Lorentzian
        distributed off-resonances; with intravoxel=True isochromats are also
        spread over the voxel area so gradient moments dephase them."""
        self.n_iso = n_iso
        self.intravoxel = intravoxel
        self.max_elems = max_elems
        self.seed = seed

    def _iso(self, device):
        I = self.n_iso
        u = (torch.arange(I, dtype=torch.float64) + 0.5) / I
        lor = torch.tan(math.pi * (u - 0.5))
        if I > 1:  # decorrelate frequency order from spatial order
            g = torch.Generator().manual_seed(self.seed)
            lor = lor[torch.randperm(I, generator=g)]
        if self.intravoxel and I > 1:
            k = torch.arange(I, dtype=torch.float64)
            ox = torch.remainder(k * 0.6180339887 + 0.5 / I, 1.0) - 0.5
            oy = torch.remainder(k * 0.7548776662 + 0.25 / I, 1.0) - 0.5
        else:
            ox = torch.zeros(I, dtype=torch.float64)
            oy = torch.zeros(I, dtype=torch.float64)
        f = lambda t: t.to(device=device, dtype=torch.float32)
        return f(lor), f(ox), f(oy)

    @staticmethod
    def flip(mxy, mz, alpha, phase):
        """Rotate by alpha about the transverse axis at angle `phase`."""
        e = torch.exp(-1j * phase)
        mt = mxy * e
        x, y = mt.real, mt.imag
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        y2 = y * ca + mz * sa
        z2 = -y * sa + mz * ca
        return torch.complex(x, y2) * torch.conj(e), z2

    def simulate(self, seq, obj, coils=None, noise_std=0.0, return_state=False):
        """Returns signal [B, C, N_adc] (complex). `coils` is [C, V] complex
        (sensitivities at the object's voxels) or None for a single coil."""
        dev = seq.alpha.device
        B, V = obj.PD.shape
        I = self.n_iso
        lor, ox, oy = self._iso(dev)
        PD = obj.PD[..., None]
        T1 = obj.T1[..., None]
        T2 = obj.T2[..., None]
        R2d = torch.where(torch.isfinite(obj.T2dash), 1.0 / obj.T2dash, torch.zeros_like(obj.T2dash))
        dw = 2 * math.pi * obj.B0[..., None] + R2d[..., None] * lor          # [B,V,I] rad/s
        x = obj.pos[..., 0:1] + ox                                           # [B,V,I]
        y = obj.pos[..., 1:2] + oy
        B1 = obj.B1[..., None]
        kfac = 2 * math.pi / seq.n_fov

        mz = PD.expand(B, V, I).clone()
        mxy = torch.zeros(B, V, I, dtype=torch.complex64, device=dev)
        rf, adc, spoil = seq.rf, seq.adc, seq.spoil
        R, E = seq.R, seq.E
        signals = []
        for r in range(R):
            e = 0
            while e < E:
                if rf[r, e]:
                    mxy, mz = self.flip(mxy, mz, seq.alpha[r, e] * B1, seq.phase[r, e])
                start, end = e, e + 1
                while end < E and not rf[r, end] and not spoil[r, end - 1]:
                    end += 1
                dt = seq.dt[r, start:end]
                cdt = torch.cumsum(dt, 0)
                cgx = torch.cumsum(seq.gx[r, start:end], 0)
                cgy = torch.cumsum(seq.gy[r, start:end], 0)
                aidx = [i for i in range(end - start) if adc[r, start + i]]
                if aidx:
                    s = self._readout(mxy, dw, x, y, T2, cdt, cgx, cgy, aidx, kfac, coils)
                    s = s * torch.exp(-1j * seq.adc_phase[r])
                    signals.append(s)
                T = cdt[-1]
                ph = dw * T + kfac * (cgx[-1] * x + cgy[-1] * y)
                mxy = mxy * torch.exp(1j * ph) * torch.exp(-T / T2)
                E1 = torch.exp(-T / T1)
                mz = mz * E1 + PD * (1 - E1)
                if spoil[r, end - 1]:
                    mxy = torch.zeros_like(mxy)
                e = end
        if signals:
            sig = torch.cat(signals, -1)
        else:
            sig = torch.zeros(B, 1 if coils is None else coils.shape[0], 0, dtype=torch.complex64, device=dev)
        if noise_std > 0:
            sig = sig + noise_std * torch.complex(torch.randn_like(sig.real), torch.randn_like(sig.real))
        if return_state:
            return sig, (mxy, mz)
        return sig

    def _readout(self, mxy, dw, x, y, T2, cdt, cgx, cgy, aidx, kfac, coils):
        B, V, I = mxy.shape
        idx = torch.tensor(aidx, device=mxy.device)
        t, kx, ky = cdt[idx], cgx[idx], cgy[idx]
        L = len(aidx)
        chunk = max(1, self.max_elems // max(1, B * V * I))
        outs = []
        for c0 in range(0, L, chunk):
            tt = t[c0:c0 + chunk].view(1, -1, 1, 1)
            ph = dw[:, None] * tt + kfac * (kx[c0:c0 + chunk].view(1, -1, 1, 1) * x[:, None]
                                             + ky[c0:c0 + chunk].view(1, -1, 1, 1) * y[:, None])
            m = (mxy[:, None] * torch.exp(1j * ph)).mean(-1)                   # [B,L,V]
            m = m * torch.exp(-tt[..., 0] / T2[:, None, :, 0])
            if coils is None:
                outs.append(m.sum(-1)[:, None, :])
            else:
                outs.append(torch.einsum("blv,cv->bcl", m, coils))
        return torch.cat(outs, -1)
