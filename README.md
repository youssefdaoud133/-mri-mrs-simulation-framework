# mrsim — a differentiable Bloch-equation MRI / MRS simulation framework

SBE 4120 / SBEG 473 term project (Medical Imaging I, Fall 2026).

This project re-implements and reproduces
**"MRzero – Automated discovery of MRI sequences using supervised learning"**
(Loktyushin, Herz, Dang, … Zaiss; *Magn. Reson. Med.* 2021, arXiv:2002.04265).
It also extends the paper's simulator into a general MRI/MRS simulation framework
that covers every topic in the project statement:

* RF pulse design
* classic and parametric sequences
* MR spectroscopy
* non-Cartesian trajectories with gradient imperfections
* gridding and density compensation
* parallel imaging and compressed sensing

Everything is written from scratch in PyTorch and runs on numerical phantoms.
The Bloch simulator is fully differentiable, so sequence parameters can be *learned* by gradient descent, as in MRzero.

---

## 1. Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # torch, numpy, matplotlib only

python tests/run_tests.py           # 10 physics / numerics checks
python run_all.py --quick           # smoke run of everything (~3 min)
python run_all.py                   # full-quality run (~10 min on a 4 GB laptop GPU)
python experiments/03_mrzero_rare_sar.py   # any single experiment
```

Every experiment writes PNG figures and a `metrics.json` file to `results/<experiment>/`.
A CUDA GPU is used when one is available. Pass `--device cpu` to force the CPU, which is slower but works.

---

## 2. Project layout

```
mrsim/                  core library
  bloch.py              differentiable event-based Bloch simulator (MRzero Algorithm 1)
  sequence.py           Sequence container + builders (GRE, SE, RARE, EPI, IR-GRE, arbitrary trajectory),
                        raster rounding, hardware check (Gmax / slew / raster), sequence diagrams
  phantom.py            brain-like + resolution phantoms (PD, T1, T2, T2', B0, B1+), coil maps,
                        sparse synthetic single-voxel / block training set
  rf.py, rf_bloch.py    RF pulses (hard, sinc, Gaussian, adiabatic HS, 2D spiral small-tip design) and a
                        time-stepped rotation-matrix Bloch solver for shaped pulses
  trajectory.py         radial, spiral (time-optimal, variable density), PROPELLER; trapezoids;
                        gradient delay, eddy currents, concomitant fields
  recon.py              FFT, MRzero adjoint E^H, Kaiser-Bessel NUFFT/gridding, Pipe DCF, CG,
                        CG-SENSE (Cartesian + non-Cartesian), analytic SENSE + g-factor, GRAPPA,
                        Haar-wavelet compressed sensing (FISTA)
  mrs.py                metabolite spin systems, PRESS / FID event sequences, spectra, basis fitting
  epg.py                Extended Phase Graph simulator (MRF dictionaries, Bloch cross-check)
  mrzero.py             learnable sequences + training loop (Adam, cosine LR with restarts)
experiments/            01–10, one script per topic (see tables below)
tests/run_tests.py      sanity checks
run_all.py              runs tests + all experiments
results/                generated figures and metrics (included in the zip)
```

### How the simulator works (paper §2.1)

A sequence is an `[R, E]` grid of repetitions × events. Every event has:
- a flip angle α and phase φ (RF at the start of the event)
- gradient moments g<sub>x</sub>, g<sub>y</sub> in cycles/FOV
- a duration Δt
- an ADC flag and an optional ideal-spoiler flag

For every event the simulator applies FLIP(α·B1+, φ) → RELAX(Δt) → FREEPRECESS(Δt) → GRADPRECESS(g) → ADC.
It does this to complex transverse and real longitudinal magnetisation of shape `[batch, voxels, isochromats]`.

- **T2′ (off-resonance spread):** each voxel holds several isochromats with Lorentzian-distributed off-resonance, so spin echoes refocus T2′ and gradient echoes do not.
- **Intravoxel dephasing:** isochromats can optionally be spread over the voxel area, so gradient moments dephase them (needed for FISP/MRF).
- **Speed:** runs of events without RF are evaluated in closed form, which is mathematically identical to stepping event by event but much faster.
- **Gradients:** all operations are differentiable torch ops.
- **Reconstruction:** uses the adjoint of the encoding operator, r = E(g)ᴴ s (paper Eq. 2–3), optionally followed by a neural network (paper Eq. 7).

---

## 3. Paper reproduction (MRzero)

| Paper | Experiment | What is reproduced |
|---|---|---|
| Fig. 3 | `01_mrzero_encoding_rf.py` | RF **and** x/y gradient events learned from zero to reproduce a 5° transient spoiled GRE; k-space, flip angles and image per iteration; NRMSE + SAR curve; generalisation to an unseen phantom |
| Fig. 5 | `02_mrzero_sar_gre.py` | (a) learning without SAR penalty, (b) RF-only optimisation of the Cartesian sequence under a SAR penalty, (c) full learning with SAR penalty |
| Fig. 6 | `03_mrzero_rare_sar.py` | single-shot RARE refocusing flip angles optimised under a strong SAR penalty (brain phantom) |
| Fig. 7 | `03_mrzero_rare_sar.py` | the same, trained on the **sparse synthetic single-voxel dataset** and evaluated on the brain |
| Fig. 9 | `04_mrzero_t1_autoencode.py` | T1 auto-encoding: 6 inversion-prepared GRE readouts with TI/Trec learned from ~0 jointly with a pixel-wise neural network |

## 4. Project-statement coverage

| Statement topic | Where |
|---|---|
| Arbitrary RF pulses (sinc, Gaussian, adiabatic, multidimensional) | `rf.py`, `rf_bloch.py`, exp. 05 (slice profiles, HS inversion, 2D spiral-in excitation) |
| B0 / B1+ inhomogeneity, pulse robustness, slice-profile fidelity | exp. 05 (slice shift vs. off-resonance, flip vs. B1+, inversion robustness maps); B0/B1+ maps in every phantom |
| GRE, SE, EPI construction | `sequence.py` builders, exp. 06 (contrast vs. analytic equations, EPI distortion + N/2 ghost) |
| Parametric imaging (MR fingerprinting) | exp. 10 (FISP-MRF, EPG dictionary, matching → T1/T2/PD maps), exp. 04 (learned T1 mapping) |
| MRS with exact timing | `mrs.py`, exp. 09 (PRESS TE 30/144 ms, J-modulated lactate, shim/linewidth, basis fitting) |
| Timing and gradient rasterisation | `Sequence.rasterize`, `hardware_report`, `plot_sequence` (exp. 06: 10 µs gradient raster, 100 ns ADC raster, Gmax/slew checks) |
| Cartesian, radial, spiral, PROPELLER trajectories | `trajectory.py`, `from_trajectory`, exp. 07 |
| Gradient limits, eddy currents, concomitant fields | time-optimal spiral under Gmax/Smax; delay + eddy-current model; concomitant phase (exp. 07) |
| Density compensation (analytic and iterative) | `radial_dcf`, `pipe_dcf` (exp. 07) |
| Bloch simulation engine (T1/T2, T2′, chemical shift, applied fields) | `bloch.py`, `rf_bloch.py`, `epg.py` |
| Gridding | Kaiser–Bessel `NUFFT` with de-apodisation (validated against the exact NUDFT in the tests) |
| FFT reconstruction, SENSE / GRAPPA, compressed sensing | `recon.py`, exp. 08 |

---

## 5. Results (full run, `python run_all.py`)

Runtime of the full run on an RTX 3050 Laptop (4 GB): about 10 min in total. Exp. 01–04 take 1–4 min each; all others take under 20 s.

### MRzero tasks

| Exp. | Result |
|---|---|
| 01 – learn GRE encoding + RF from zero (32×32, 1500 it.) | NRMSE falls from **96 % → 15.5 %** (best during training **4.7 %**); relative SAR 45 %. A Cartesian-like line pattern emerges from all-zero gradients. On the unseen disc phantom the learned sequence reaches 34 %, so it overfits to the training phantom, as the paper also discusses. |
| 02 – SAR regularisation (24×24) | (a) no SAR penalty: 17 % NRMSE; (b) RF-only with SAR penalty: SAR **−42 %** at 9 % NRMSE, mostly by lowering flips in outer k-space; (c) full learning with SAR penalty: 16 % NRMSE at 33 % SAR |
| 03 – RARE refocusing FA, brain training | SAR reduced to **23 %** of the 180° train at **9.2 %** NRMSE (smooth decreasing flip-angle train) |
| 03 – RARE, sparse synthetic training | SAR **11 %**, NRMSE on the (never seen) brain **12.7 %** |
| 04 – T1 auto-encoding (6 IR-GRE, NN) | median relative T1 error **1.7 %** on the brain; WM 0.83 → 0.834 s, GM 1.33 → 1.29 s, fat 0.37 → 0.38 s, lesion 1.20 → 1.15 s, CSF 4.0 → 3.4 s (thin CSF structures, partial volume); learned TA 9.9 s |

### Framework experiments

| Exp. | Result |
|---|---|
| 05 – RF pulses | sinc TBW 4: FWHM 5.4 mm for a 5 mm slice, pass-band ripple 4 %; TBW 8: ripple 1.4 %, but 2.3× the RF energy. Off-resonance shifts the slice by Δf/(γ̄G) as predicted. Inversion with Mz < −0.9: hard 2 %, sinc 2 %, **adiabatic HS 39 %** of the B1 (0.4–1.6) × Δf (±1 kHz) map. 2D spiral-in excitation: 30.0° inside the target disc, 0.9° outside. |
| 06 – GRE / SE / EPI | simulated tissue/WM signal ratios match the analytic equations (e.g. SE T2w CSF/WM 3.53 vs 3.51, GRE T1w GM/WM 0.751 vs 0.751). GRE-PDw CSF deviates (1.35 vs 0.92) because CSF (T1 = 4 s) is not in steady state after 60 dummies. That transient effect is correct physics, not an error. EPI: B0-induced distortion, and a 0.3-sample readout delay gives an N/2 ghost-to-signal ratio of 0.31 (vs 0.05 without). All sequences pass the Gmax / slew / 10 µs raster check. |
| 07 – non-Cartesian | NRMSE in the head vs. a Cartesian reference with the same k-space support: radial adjoint without DCF 38 %, KB gridding with **Pipe DCF 8.3 %** (identical to the exact NUDFT), ramp DCF 9.5 %, PROPELLER 4.2 %, spiral 11.6 %. The time-optimal spiral reaches the 150 T/m/s slew limit. Imperfections: 3 µs delay 9.9 %, 2 % eddy currents 24.9 %, both 33 %. Concomitant fields at 0.55 T, 20 cm off-centre: 7.5 rad phase, 24 % NRMSE; with correction 11.6 %. |
| 08 – parallel imaging / CS | R = 2: SENSE 1.5 %, GRAPPA 1.5 % (zero-filled 9 %), g-factor mean 1.03. R = 4: SENSE 11 %, GRAPPA 6.7 %, g mean 4.6. Variable-density CS (R = 3 / 4): **8.9 % / 11.8 %** vs CG-SENSE 11.8 % / 13.4 %. Radial with 24 spokes (4.2× under-sampled): gridding 15 %, CG-SENSE 7.9 % |
| 09 – MRS (PRESS) | lactate doublet positive at TE 30 ms and **inverted at TE 144 ms**. NAA linewidth matches Lorentzian theory (2.7 / 5.1 / 12.7 Hz vs 2.9 / 5.3 / 11.9 Hz for T2′ = 200 / 80 / 30 ms). The basis fit recovers all 6 metabolite concentrations within about 3 %. |
| 10 – MR fingerprinting | EPG and isochromat Bloch agree to 0.09 %. Matched T1/T2 within a few % (WM 0.84 / 0.069 s vs 0.83 / 0.070 s, CSF 3.99 / 1.56 s vs 4.0 / 1.5 s). An unmodelled ±10 % B1+ map biases T2 (CSF 1.34 s, fat 0.145 s). |


---

## 6. Validation (tests/run_tests.py)

| Check | Criterion |
|---|---|
| Cartesian adjoint / FFT is the exact inverse | max error < 1e-4 |
| Spoiled GRE steady state vs. Ernst equation | < 0.1 % |
| Spin echo refocuses T2′ (echo = exp(−TE/T2)); the FID at the same TE is attenuated | < 2 % |
| GRE image of the phantom correlates with PD | r > 0.8 |
| Kaiser–Bessel NUFFT vs. exact NUDFT (forward + adjoint, adjointness) | < 1 % |
| Pipe-DCF gridding reconstructs the phantom | < 20 % |
| SENSE R = 2 without noise | < 0.1 % |
| EPG vs. isochromat Bloch for FISP | < 3 % |
| Hard 90° pulse in the RF Bloch solver | exact |
| Simulator gradients w.r.t. flip angles and gradient moments are finite and non-zero | — |

---

## 7. Deviations from the paper (honest notes)

* **Scale.** The paper used matrices of 48–96, 625 isochromats per voxel and up to 7 h per optimisation on a V100.
  Here the MRzero tasks use matrices of 24–32, 1–8 isochromats and a few hundred to 1500 Adam iterations, so each task runs in minutes on a 4 GB laptop GPU.
* **Spoiling.** Gradient/RF spoiling at the end of each TR is modelled as an ideal spoiler (transverse magnetisation set to zero).
  The paper simulated spoiling with isochromats.
  Intravoxel isochromat dephasing is still available (`intravoxel=True`) and is used for FISP/MRF.
* **Learning from zero (Exp. 01).** All flip angles and gradient moments start at zero plus small symmetry-breaking noise: σ ≈ 2 k-space lines for the gradients and 0.1° for the flips.
  Two choices replace the paper's random restarts:
  - a coarse-to-fine curriculum: the target is low-pass filtered during the first half of training;
  - a cosine learning-rate decay.

  Without these the optimiser collapsed into a "blob" local minimum, with all lines at the k-space centre.
  The event roles (RF, prephaser, readout, balanced rewinder) are hard-coded per repetition, as in the paper.
* **T1 auto-encoding (Exp. 04).** The training set mixes single voxels with small uniform 3×3 and 5×5 blocks (the paper allows "single voxels or small blocks").
  With single voxels only, the network was biased on extended tissue, because the transient centric readout makes the point-spread function depend on T1.
* **Phantoms.** The phantoms are procedurally generated with literature 3 T relaxation times; no BrainWeb download is needed.
  "In vivo" and phantom scanner measurements, and pulseq export, are outside the scope of a simulation-only project.
* **MRS.** Lactate J-coupling is modelled with the weak-coupling spin-echo modulation cos(πJ·TE) instead of a full density-matrix simulation.
* **Parallel imaging / CS.** Coil maps are analytic. The CS weight λ = 0.003·max|x| was picked from a 3-value sweep (0.003, 0.01, 0.03), and the RARE SAR weights from a small sweep. The two RARE runs use different weights (0.13 for the brain, 0.005 for sparse training) because their losses have different scales.
  The radial CG-SENSE example uses forward-model data.

## 8. References

1. Loktyushin A. et al., *MRzero – Automated discovery of MRI sequences using supervised learning*, MRM 2021 (arXiv:2002.04265).
2. Weigel M., *Extended phase graphs: dephasing, RF pulses, and echoes – pure and simple*, JMRI 2015.
3. Pipe J.G., Menon P., *Sampling density compensation in MRI*, MRM 1999.
4. Beatty P.J. et al., *Rapid gridding reconstruction with a minimal oversampling ratio*, IEEE TMI 2005.
5. Pruessmann K.P. et al., *SENSE: Sensitivity encoding for fast MRI*, MRM 1999; Griswold M.A. et al., *GRAPPA*, MRM 2002.
6. Lustig M. et al., *Sparse MRI*, MRM 2007; *Time-optimal gradient waveform design*, IEEE TMI 2008.
7. Pauly J. et al., *A k-space analysis of small-tip-angle excitation*, JMR 1989; Silver M.S. et al., hyperbolic-secant adiabatic pulses, JMR 1984.
8. Ma D. et al., *Magnetic resonance fingerprinting*, Nature 2013; Jiang Y. et al., *MR fingerprinting using FISP*, MRM 2015.
9. Bernstein M.A. et al., *Concomitant gradient terms in phase contrast MR*, MRM 1998.
