"""Event-based pulse sequences and sequence builders.

A Sequence is a [R, E] grid (repetitions x events), as in MRzero:
    alpha  flip angle [rad]          phase  RF phase [rad]
    gx, gy gradient moment of the event in cycles / FOV  (k-space index units)
    dt     event duration [s]
    rf / adc / spoil   static boolean masks [R, E]
    adc_phase          receiver phase per repetition [rad]
RF is applied at the start of an event, the ADC samples at its end.
"""
import math
import numpy as np
import torch

from . import GAMMA_BAR


class Sequence:
    def __init__(self, R, E, n_fov, device="cpu", name=""):
        self.R, self.E, self.n_fov, self.name = R, E, n_fov, name
        z = lambda: torch.zeros(R, E, device=device)
        self.alpha, self.phase, self.gx, self.gy, self.dt = z(), z(), z(), z(), z()
        self.rf = np.zeros((R, E), bool)
        self.adc = np.zeros((R, E), bool)
        self.spoil = np.zeros((R, E), bool)
        self.adc_phase = torch.zeros(R, device=device)

    TENSORS = ("alpha", "phase", "gx", "gy", "dt", "adc_phase")

    @property
    def device(self):
        return self.alpha.device

    @property
    def n_adc(self):
        return int(self.adc.sum())

    def clone(self):
        s = Sequence.__new__(Sequence)
        s.R, s.E, s.n_fov, s.name = self.R, self.E, self.n_fov, self.name
        for t in self.TENSORS:
            setattr(s, t, getattr(self, t).clone())
        s.rf, s.adc, s.spoil = self.rf.copy(), self.adc.copy(), self.spoil.copy()
        return s

    def to(self, device):
        s = self.clone()
        for t in self.TENSORS:
            setattr(s, t, getattr(s, t).to(device))
        return s

    def kspace(self):
        """k-space position [N_adc, 2] (index units) of every ADC sample:
        cumulative gradient moment since the last RF event of the repetition."""
        g = torch.stack([self.gx, self.gy], -1)
        cum = g.cumsum(1)
        before = cum - g
        ar = torch.arange(self.E, device=self.device).expand(self.R, self.E)
        idx = torch.where(torch.as_tensor(self.rf, device=self.device), ar, torch.zeros_like(ar))
        last = idx.cummax(1).values
        base = before.gather(1, last[..., None].expand(self.R, self.E, 2))
        k = cum - base
        return k[torch.as_tensor(self.adc, device=self.device)]

    def event_end_times(self):
        return self.dt.reshape(-1).cumsum(0).reshape(self.R, self.E)

    def adc_times(self):
        return self.event_end_times()[torch.as_tensor(self.adc, device=self.device)]

    def duration(self):
        return self.dt.sum()

    def rasterize(self, raster=10e-6):
        """Round every event duration up to the gradient raster."""
        s = self.clone()
        s.dt = torch.ceil(s.dt.detach() / raster - 1e-6) * raster
        return s

    def sar(self):
        """Relative SAR proxy: sum of squared flip angles (hard pulses of equal duration)."""
        return (self.alpha ** 2).sum()


# ----------------------------------------------------------------------------- builders

def ky_order(n, order="linear"):
    ks = list(range(-n // 2, n // 2))
    if order == "linear":
        return ks
    if order == "centric":
        return sorted(ks, key=lambda k: (abs(k), k > 0))
    raise ValueError(order)


def gre(n, fa_deg=5.0, TR=25e-3, TE=3.2e-3, dwell=80e-6, order="linear", n_dummy=0,
        rf_spoil=False, device="cpu"):
    """2D gradient- and RF-spoiled gradient echo (FLASH). E = n + 4 events:
    [RF, prephaser, n x ADC, rewinder + spoiler, TR fill]."""
    E, R = n + 4, n + n_dummy
    pre = TE - (n / 2) * dwell
    rew = 0.5e-3
    fill = TR - pre - n * dwell - rew
    assert pre > 0 and fill >= 0, "TE/TR too short for this matrix size and dwell time"
    s = Sequence(R, E, n, device, "GRE")
    kys = [0] * n_dummy + ky_order(n, order)
    for r in range(R):
        ky = kys[r]
        s.rf[r, 0] = True
        s.alpha[r, 0] = math.radians(fa_deg)
        if rf_spoil:
            ph = math.radians(0.5 * 117.0 * (r * r + r + 2)) % (2 * math.pi)
            s.phase[r, 0] = ph
            s.adc_phase[r] = ph
        s.gx[r, 1], s.gy[r, 1], s.dt[r, 1] = -n / 2, ky, pre
        s.gx[r, 2:n + 2] = 1.0
        s.dt[r, 2:n + 2] = dwell
        s.adc[r, 2:n + 2] = r >= n_dummy
        s.gx[r, n + 2], s.gy[r, n + 2], s.dt[r, n + 2] = -n / 2, -ky, rew
        s.spoil[r, n + 2] = True
        s.dt[r, n + 3] = fill
    return s


def se(n, TE=15e-3, TR=500e-3, dwell=80e-6, device="cpu"):
    """2D spin echo: [RF90, RF180 + prephaser, n x ADC, rewinder + spoiler, fill]."""
    E = n + 4
    pre = TE / 2 - (n / 2) * dwell
    fill = TR - TE / 2 - pre - n * dwell - 1e-3
    assert pre > 0 and fill >= 0
    s = Sequence(n, E, n, device, "SE")
    for r, ky in enumerate(ky_order(n)):
        s.rf[r, 0], s.alpha[r, 0], s.dt[r, 0] = True, math.pi / 2, TE / 2
        s.rf[r, 1], s.alpha[r, 1], s.phase[r, 1] = True, math.pi, math.pi / 2
        s.gx[r, 1], s.gy[r, 1], s.dt[r, 1] = -n / 2, ky, pre
        s.gx[r, 2:n + 2], s.dt[r, 2:n + 2] = 1.0, dwell
        s.adc[r, 2:n + 2] = True
        s.gx[r, n + 2], s.gy[r, n + 2], s.dt[r, n + 2] = -n / 2, -ky, 1e-3
        s.spoil[r, n + 2] = True
        s.dt[r, n + 3] = fill
    return s


def rare(n, ES=6e-3, dwell=80e-6, refoc_deg=180.0, exc_deg=90.0, order="linear", device="cpu"):
    """Single-shot RARE / TSE (CPMG). Repetition 0 = excitation, repetitions
    1..n = [refocusing RF + prephaser, n x ADC, rewinder, (pad)]."""
    R, E = n + 1, n + 3
    pre = ES / 2 - (n / 2) * dwell
    assert pre > 0
    s = Sequence(R, E, n, device, "RARE")
    s.rf[0, 0], s.alpha[0, 0], s.dt[0, 0] = True, math.radians(exc_deg), ES / 2
    for i, ky in enumerate(ky_order(n, order)):
        r = i + 1
        s.rf[r, 0], s.alpha[r, 0], s.phase[r, 0] = True, math.radians(refoc_deg), math.pi / 2
        s.gx[r, 0], s.gy[r, 0], s.dt[r, 0] = -n / 2, ky, pre
        s.gx[r, 1:n + 1], s.dt[r, 1:n + 1] = 1.0, dwell
        s.adc[r, 1:n + 1] = True
        s.gx[r, n + 1], s.gy[r, n + 1], s.dt[r, n + 1] = -n / 2, -ky, pre
    return s


def epi(n, TE=30e-3, dwell=10e-6, blip_dt=100e-6, fa_deg=90.0, device="cpu"):
    """Single-shot blipped gradient-echo EPI in one repetition."""
    E = 2 + n * (n + 1)
    line_t = n * dwell + blip_dt
    pre = TE - (n // 2) * line_t - (n / 2) * dwell
    assert pre > 0, "TE too short for EPI echo train"
    s = Sequence(1, E, n, device, "EPI")
    s.rf[0, 0], s.alpha[0, 0] = True, math.radians(fa_deg)
    s.gx[0, 1], s.gy[0, 1], s.dt[0, 1] = -n / 2, -n / 2, pre
    e = 2
    for l in range(n):
        d = 1.0 if l % 2 == 0 else -1.0
        s.gx[0, e:e + n], s.dt[0, e:e + n] = d, dwell
        s.adc[0, e:e + n] = True
        e += n
        s.gy[0, e], s.dt[0, e] = 1.0, blip_dt
        e += 1
    s.spoil[0, E - 1] = True
    return s


def ir_gre_blocks(n, TI, Trec, fa_deg=5.0, TR=10e-3, TE=4e-3, dwell=80e-6, order="centric", device="cpu"):
    """Inversion-prepared GRE blocks (T1 auto-encoding task, paper Fig. 9).
    TI and Trec are tensors [n_blocks] and may require grad."""
    nb = TI.shape[0]
    base = gre(n, fa_deg, TR, TE, dwell, order=order, device=device)
    R, E = nb * (n + 1), n + 4
    s = Sequence(R, E, n, device, "IR-GRE")
    for b in range(nb):
        r0 = b * (n + 1)
        s.rf[r0, 0], s.alpha[r0, 0], s.spoil[r0, 0] = True, math.pi, True
        sl = slice(r0 + 1, r0 + 1 + n)
        for name in ("alpha", "phase", "gx", "gy", "dt"):
            getattr(s, name)[sl] = getattr(base, name)
        s.rf[sl], s.adc[sl], s.spoil[sl] = base.rf, base.adc, base.spoil
    dt = s.dt.clone()
    for b in range(nb):
        r0 = b * (n + 1)
        dt[r0, 0] = TI[b]
        dt[r0 + n, n + 3] = dt[r0 + n, n + 3] + Trec[b]
    s.dt = dt
    return s


def from_trajectory(trajs, n, fa_deg=10.0, TR=10e-3, TE=2e-3, dwell=10e-6, device="cpu", name="traj",
                    n_dummy=0):
    """Arbitrary 2D trajectory encoding: one repetition per interleaf/spoke.
    trajs: list of arrays [Ns, 2] of k positions in index units (cycles/FOV).
    n_dummy: preparation repetitions (same RF/TR, no ADC) to reach steady state."""
    Ns = max(len(t) for t in trajs)
    R, E = len(trajs) + n_dummy, Ns + 4
    s = Sequence(R, E, n, device, name)
    for d0 in range(n_dummy):
        s.rf[d0, 0], s.alpha[d0, 0], s.dt[d0, 1] = True, math.radians(fa_deg), TR
        s.spoil[d0, 1] = True
    for r, tr in enumerate(trajs, start=n_dummy):
        tr = torch.as_tensor(np.asarray(tr), dtype=torch.float32)
        m = tr.shape[0]
        d = torch.zeros_like(tr)
        d[1:] = tr[1:] - tr[:-1]
        s.rf[r, 0], s.alpha[r, 0] = True, math.radians(fa_deg)
        s.gx[r, 1], s.gy[r, 1], s.dt[r, 1] = tr[0, 0], tr[0, 1], max(TE - dwell, 1e-6)
        s.gx[r, 2:2 + m], s.gy[r, 2:2 + m] = d[:, 0], d[:, 1]
        s.dt[r, 2:2 + m] = dwell
        s.adc[r, 2:2 + m] = True
        s.gx[r, 2 + m], s.gy[r, 2 + m], s.dt[r, 2 + m] = -tr[-1, 0], -tr[-1, 1], 0.5e-3
        s.spoil[r, 2 + m] = True
        used = float(s.dt[r].sum())
        s.dt[r, 3 + m] = max(TR - used, 0.0)
    return s


# ----------------------------------------------------------------------------- hardware

def trapezoid_min_time(area, gmax, smax):
    """Shortest trapezoid/triangle [s] that realises |area| [T s/m]."""
    a = abs(area)
    if a <= gmax ** 2 / smax:
        return 2 * math.sqrt(a / smax)
    return a / gmax + gmax / smax


def hardware_report(seq, fov=0.22, gmax=40e-3, smax=150.0, grad_raster=10e-6, rf_raster=1e-6,
                    adc_raster=100e-9):
    """Check whether every event can be realised by a real gradient system:
    readout events need a flat-top amplitude <= gmax, other gradient events
    need a trapezoid that fits into dt. Also checks raster alignment."""
    gx, gy, dt = (t.detach().cpu().double().numpy() for t in (seq.gx, seq.gy, seq.dt))
    n_viol_amp = n_viol_time = 0
    max_g = 0.0
    worst_ratio = 0.0
    for r in range(seq.R):
        for e in range(seq.E):
            for G in (gx, gy):
                g = G[r, e]
                if g == 0:
                    continue
                area = g / (fov * GAMMA_BAR)              # T s / m
                # ADC events and runs of identical moments are one continuous flat-top
                cont = (e > 0 and G[r, e - 1] == g and dt[r, e - 1] == dt[r, e]) or \
                       (e + 1 < seq.E and G[r, e + 1] == g and dt[r, e + 1] == dt[r, e])
                if seq.adc[r, e] or cont:
                    amp = abs(area) / max(dt[r, e], 1e-12)
                    max_g = max(max_g, amp)
                    if amp > gmax * (1 + 1e-6):
                        n_viol_amp += 1
                else:
                    tmin = trapezoid_min_time(area, gmax, smax)
                    tmin = math.ceil(tmin / grad_raster - 1e-9) * grad_raster
                    worst_ratio = max(worst_ratio, tmin / max(dt[r, e], 1e-12))
                    if tmin > dt[r, e] * (1 + 1e-6):
                        n_viol_time += 1
    tol = 1e-7                                         # 0.1 us absolute (float32 durations)
    off_raster = int(np.sum(np.abs(dt - np.round(dt / grad_raster) * grad_raster) > tol))
    adc_dw = dt[seq.adc]
    adc_off = int(np.sum(np.abs(adc_dw - np.round(adc_dw / adc_raster) * adc_raster) > 1e-9))
    return dict(readout_amplitude_violations=n_viol_amp, trapezoid_time_violations=n_viol_time,
                max_readout_gradient_mT_per_m=1e3 * max_g, worst_trapezoid_time_ratio=worst_ratio,
                events_off_gradient_raster=off_raster, adc_samples_off_raster=adc_off,
                total_duration_s=float(dt.sum()), fov_m=fov, gmax_mT_per_m=gmax * 1e3, smax_T_per_m_per_s=smax)


def plot_sequence(seq, ax_list, reps=(0,), fov=0.22):
    """Pulse sequence diagram (RF, Gx, Gy, ADC) for selected repetitions."""
    tend = seq.event_end_times().detach().cpu().numpy()
    dt = seq.dt.detach().cpu().numpy()
    al = np.degrees(seq.alpha.detach().cpu().numpy())
    gx = seq.gx.detach().cpu().numpy() / (fov * GAMMA_BAR)
    gy = seq.gy.detach().cpu().numpy() / (fov * GAMMA_BAR)
    t_ref = tend[reps[0], 0] - dt[reps[0], 0]
    for r in reps:
        for e in range(seq.E):
            t0 = (tend[r, e] - dt[r, e] - t_ref) * 1e3
            t1 = (tend[r, e] - t_ref) * 1e3
            if seq.rf[r, e]:
                ax_list[0].vlines(t0, 0, al[r, e], color="C3", lw=2)
            for ax, g in ((ax_list[1], gx), (ax_list[2], gy)):
                if g[r, e] != 0 and dt[r, e] > 0:
                    amp = g[r, e] / dt[r, e] * 1e3
                    ax.fill_between([t0, t1], 0, amp, step="pre", color="C0", alpha=0.6, lw=0)
            if seq.adc[r, e]:
                ax_list[3].plot([t1], [1], "|", color="C2")
    for ax, lab in zip(ax_list, ["RF [deg]", "Gx [mT/m]", "Gy [mT/m]", "ADC"]):
        ax.set_ylabel(lab)
    ax_list[-1].set_xlabel("time [ms]")
