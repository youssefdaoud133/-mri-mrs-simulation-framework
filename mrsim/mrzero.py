"""MRzero: supervised learning of sequence parameters through the
differentiable Bloch simulator (paper Eqs. 3-7)."""
import math
import torch
import torch.nn as nn

from .recon import adjoint_recon


def mag(x, eps=1e-12):
    return torch.sqrt(x.real ** 2 + x.imag ** 2 + eps)


def nrmse_t(x, ref):
    return torch.linalg.norm((x - ref).reshape(-1)) / torch.linalg.norm(ref.reshape(-1))


class LearnableGRE(nn.Module):
    """Trainable version of a `gre()` template. Per repetition: flip angle,
    RF phase, prephaser moment (gx, gy) and per-sample readout moment (gx, gy).
    The rewinder is hard-coded to balance the repetition (event roles are fixed,
    as in the paper). init='zero' starts from all-zero RF and gradients."""

    def __init__(self, template, init="zero", noise=0.0, learn_rf=True, learn_grad=True, seed=0):
        super().__init__()
        self.template = template
        R = template.R
        g = torch.Generator().manual_seed(seed)
        rnd = lambda *s: noise * torch.randn(*s, generator=g)
        dev = template.device
        if init == "zero":
            a0, p0 = torch.zeros(R), torch.zeros(R)
            pre0, rd0 = torch.zeros(R, 2), torch.zeros(R, 2)
        else:
            t = template
            a0, p0 = t.alpha[:, 0].cpu(), t.phase[:, 0].cpu()
            pre0 = torch.stack([t.gx[:, 1], t.gy[:, 1]], -1).cpu()
            rd0 = torch.stack([t.gx[:, 2], t.gy[:, 2]], -1).cpu()
        self.alpha = nn.Parameter((a0 + rnd(R)).to(dev), requires_grad=learn_rf)
        self.rf_phase = nn.Parameter((p0 + rnd(R)).to(dev), requires_grad=learn_rf)
        self.pre = nn.Parameter((pre0 + rnd(R, 2)).to(dev), requires_grad=learn_grad)
        self.read = nn.Parameter((rd0 + rnd(R, 2)).to(dev), requires_grad=learn_grad)

    def sequence(self):
        t = self.template
        n = t.n_fov
        s = t.clone()
        alpha, phase, gx, gy = t.alpha.clone(), t.phase.clone(), t.gx.clone(), t.gy.clone()
        alpha[:, 0] = self.alpha
        phase[:, 0] = self.rf_phase
        for G, i in ((gx, 0), (gy, 1)):
            G[:, 1] = self.pre[:, i]
            G[:, 2:n + 2] = self.read[:, i:i + 1].expand(-1, n)
            G[:, n + 2] = -(self.pre[:, i] + n * self.read[:, i])
        s.alpha, s.phase, s.gx, s.gy = alpha, phase, gx, gy
        return s


class LearnableRefocusing(nn.Module):
    """RARE: trainable refocusing flip angles (excitation, timing and gradients fixed)."""

    def __init__(self, template):
        super().__init__()
        self.template = template
        self.fa = nn.Parameter(template.alpha[1:, 0].clone())

    def sequence(self):
        s = self.template.clone()
        a = s.alpha.clone()
        a[1:, 0] = self.fa
        s.alpha = a
        return s


def image_from_sequence(sim, seq, obj, n, coils=None):
    s = sim.simulate(seq, obj, coils)
    return adjoint_recon(s[:, 0], seq.kspace(), n)


def cosine_restart_lr(it, iters, restart_every, min_frac=0.05):
    phase = (it % restart_every) / restart_every if restart_every else it / max(iters, 1)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * phase))


def train(model, loss_fn, iters, lr_groups, restart_every=None, min_frac=0.05, callback=None,
          clip=None, log_every=50, tag=""):
    """Adam with cosine learning-rate decay and warm restarts (the paper uses
    random restarts with step-size resets). lr_groups: list of (params, lr)."""
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in lr_groups])
    base = [lr for _, lr in lr_groups]
    hist = []
    for it in range(iters):
        f = cosine_restart_lr(it, iters, restart_every, min_frac)
        for gparam, b in zip(opt.param_groups, base):
            gparam["lr"] = b * f
        opt.zero_grad()
        loss, info = loss_fn(model, it)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
        opt.step()
        info = {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in info.items()}
        info["iter"] = it
        hist.append(info)
        if callback:
            callback(it, model, info)
        if log_every and (it % log_every == 0 or it == iters - 1):
            print(f"  {tag} iter {it:5d}  " + "  ".join(f"{k}={v:.4g}" for k, v in info.items() if k != "iter"),
                  flush=True)
    return hist
