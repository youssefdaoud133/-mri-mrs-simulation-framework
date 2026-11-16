"""mrsim - a differentiable Bloch-equation MRI / MRS simulation framework.

Built for the SBE 4120 term project as a re-implementation of
"MRzero - Automated discovery of MRI sequences using supervised learning"
(Loktyushin et al., MRM 2021, arXiv:2002.04265), extended with RF pulse
design, classic sequences, non-Cartesian trajectories, gridding, parallel
imaging, compressed sensing, MR spectroscopy and MR fingerprinting.
"""
import math

GAMMA_BAR = 42.577478e6          # Hz / T   (1H)
GAMMA = 2 * math.pi * GAMMA_BAR  # rad / s / T

__all__ = ["GAMMA_BAR", "GAMMA"]
