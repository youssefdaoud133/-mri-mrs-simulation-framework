# mrsim: can a laptop rediscover an MRI sequence from zero?
 
A differentiable Bloch-equation MRI / MRS simulation framework, written from scratch in PyTorch.
SBE 4120 / SBEG 473 term project (Medical Imaging I, Fall 2026), MRI Team 1.
 
We reproduce **"MRzero – Automated discovery of MRI sequences using supervised learning"**
(Loktyushin et al., *Magn. Reson. Med.* 2021, [arXiv:2002.04265](https://arxiv.org/abs/2002.04265)) at a much smaller scale,
then extend the simulator to RF design, non-Cartesian imaging, parallel imaging, compressed sensing, spectroscopy and MR fingerprinting.
Everything runs on numerical phantoms; nothing was measured on a scanner.
 
**Short answer: partly.** The more constrained tasks came closest to the paper. Learning the full encoding from a random start was only partly reproduced.
 
![Task 1: k-space lines, flip angles and image during training](results/01_mrzero_encoding_rf/fig3_kspace_fa_images.png)
 
*Task 1 during training. Top: k-space lines. Middle: flip angle of each repetition. Bottom: reconstructed image. Last column: target.*
 
## Contents
 
1. [Results at a glance](#1-results-at-a-glance)
2. [How it works](#2-how-it-works)
3. [Detailed results](#3-detailed-results)
4. [Validation](#4-validation-testsrun_testspy)
5. [Quick start](#5-quick-start)
6. [Project layout](#6-project-layout)
7. [Project-statement coverage](#7-project-statement-coverage)
8. [Deviations from the paper](#8-deviations-from-the-paper)
9. [References](#9-references)
 
---
 
## 1. Results at a glance
 
| Task | Measure | Ours | Paper | Outcome |
|---|---|---|---|---|
| 1. Learn encoding + RF | Training NRMSE | 15.5 % | about 10 % (Fig. 3), below 20 % (Fig. 4) | Partial |
| 1. Learn encoding + RF | NRMSE on an unseen disc phantom | 33.9 % | – | Overfits |
| 2a. No SAR penalty | Largest flip angle | 5.7° | multiples of 180° | Not reproduced |
| 2b. RF only, SAR penalty | SAR reduction | 42.4 % (at 9.1 % NRMSE) | 27 % | SAR reduced, with an image error |
| 2c. Full learning, SAR penalty | Relative SAR, compared with 2a | 33.4 % vs 52.6 % | – | SAR reduced, error not higher |
| 3. RARE, brain training | Relative SAR | 23.1 % (at 9.2 % NRMSE) | 15 % | Partial |
| 3. RARE, sparse training | Relative SAR | 10.9 % (at 12.7 % NRMSE) | 10 % | Matched |
| 4. T1 auto-encoding | Median T1 error over brain voxels | 1.7 % | – | Good, except CSF (−15.4 %) |
 
NRMSE is the image error relative to the target. Relative SAR is Σα² divided by the Σα² of the target sequence.
Each result comes from one random seed.
 
---
 
## 2. How it works
 
```
sequence ──► Bloch simulation ──► adjoint reconstruction ──► loss ──► Adam update
   ▲                                                                     │
   └─────────────────────────── repeat ──────────────────────────────────┘
```
 
**Trained parameters in Task 1 (32 × 32 image, 32 repetitions):**
 
| Parameter | In the code | Count |
|---|---|---|
| Flip angle | `alpha` | 32 |
| RF phase | `rf_phase` | 32 |
| Prephaser moment (x, y) | `pre` | 64 |
| Readout moment per sample (x, y) | `read` | 64 |
| **Total** | | **192** |
 
The timing (TR, TE) is fixed, and the rewinder is calculated from the prephaser and readout.
The loss is `NRMSE² + 0.01 × relative SAR`. The first 750 iterations use a blurred target that sharpens gradually; the last 750 use the true target.
 
### The simulator (paper §2.1)
 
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
 
## 3. Detailed results
 
All figures and `metrics.json` files are in `results/`.
 
### 3.1 MRzero tasks
 
#### Task 1: learn encoding and RF (`01_mrzero_encoding_rf.py`, paper Fig. 3)
 
- The error falls from 96.3 % to **15.5 %** and relative SAR ends at 45 %.
- The flip angles clearly adapt, from below 1° to roughly 1–5° (target: 5°).
- The k-space lines stay close to their random start. They do not form the nearly parallel lines seen in the paper.
- On a disc phantom it never saw, the error is **33.9 %**, 2.2 times the training error.
- `best_nrmse` in `metrics.json` (4.7 %) was measured against the blurred target, so it is not comparable with the final 15.5 %.
 
A possible cause of the remaining error is that the lines crowd the k-space centre, where the paper notes that the plain adjoint reconstruction blurs. We have not tested this.
 
![Task 1 training curve](results/01_mrzero_encoding_rf/fig3f_training_curve.png)
 
*The jump at iteration 750 is the switch from the blurred to the true target.*
 
![Learned sequence on the brain and on the unseen disc phantom](results/01_mrzero_encoding_rf/generalisation.png)
 
#### Task 2: SAR regularisation (`02_mrzero_sar_gre.py`, paper Fig. 5)
 
| Run | What is learned | SAR weight λ | NRMSE | Relative SAR | Largest flip angle |
|---|---|---|---|---|---|
| (a) | RF + gradients, random start | 0 | 17.0 % | 52.6 % | 5.7° |
| (b) | RF only, starting from the target | 0.05 | 9.1 % | 57.6 % | 4.9° |
| (c) | RF + gradients, random start | 0.01 | 15.6 % | 33.4 % | 4.7° |
 
- In (b) the highest flip angles stay at the centre of k-space and the outer lines are lowered, as in the paper. Run (b) starts at zero error, so its SAR saving costs 9.1 % NRMSE.
- Compared with (a), the penalty in (c) lowers SAR without raising the error.
- The very large flip angles of the paper's unpenalised run did not appear in (a).
 
![SAR regularisation, runs a, b and c](results/02_mrzero_sar_gre/fig5_sar_regularisation.png)
 
#### Task 3: RARE refocusing flip angles (`03_mrzero_rare_sar.py`, paper Figs. 6 and 7)
 
| Training data | λ | Relative SAR | NRMSE on the brain |
|---|---|---|---|
| Brain phantom | 0.13 | **23.1 %** (paper 15 %) | 9.2 % |
| Sparse single voxels | 0.005 | **10.9 %** (paper 10 %) | 12.7 % (brain never seen in training) |
 
Both trains start high and end low. The brain-trained one has a bump just before the k-space centre; the sparse-trained one falls smoothly.
 
![RARE trained on the brain phantom](results/03_mrzero_rare_sar/fig6_rare_brain_training.png)
 
![RARE trained on sparse voxels](results/03_mrzero_rare_sar/fig7_rare_sparse_training.png)
 
#### Task 4: T1 auto-encoding (`04_mrzero_t1_autoencode.py`, paper Fig. 9)
 
| Tissue | True T1 (s) | Predicted T1 (s) | Error |
|---|---|---|---|
| White matter | 0.83 | 0.834 ± 0.013 | +0.5 % |
| Grey matter | 1.33 | 1.290 ± 0.036 | −3.0 % |
| Fat | 0.37 | 0.380 ± 0.012 | +2.6 % |
| Lesion | 1.20 | 1.153 ± 0.011 | −3.9 % |
| CSF | 4.00 | 3.384 ± 0.270 | **−15.4 %** |
 
The median error over all brain voxels is 1.7 %. The learned acquisition takes 9.9 s. CSF is underestimated; its structures are thin in this phantom, so partial volume is a likely reason.
 
![T1 auto-encoding](results/04_mrzero_t1_autoencode/fig9_t1_autoencoding.png)
 
### 3.2 Framework extensions
 
| Exp. | Result |
|---|---|
| 05 – RF pulses | sinc TBW 4: FWHM 5.4 mm for a 5 mm slice, pass-band ripple 4 %; TBW 8: ripple 1.4 %, but 2.3× the RF energy. Off-resonance shifts the slice by Δf/(γ̄G) as predicted. Inversion with Mz < −0.9: hard 2 %, sinc 2 %, **adiabatic HS 39 %** of the B1 (0.4–1.6) × Δf (±1 kHz) map. 2D spiral-in excitation: 30.0° inside the target disc, 0.9° outside. |
| 06 – GRE / SE / EPI | most simulated tissue/WM signal ratios are close to the analytic equations (e.g. SE T2w CSF/WM 3.53 vs 3.51, GRE T1w GM/WM 0.751 vs 0.751). CSF deviates in GRE T2*w (0.79 vs 0.90) and SE T1w (0.48 vs 0.45). GRE-PDw CSF deviates (1.35 vs 0.92) because CSF (T1 = 4 s) is not in steady state after 60 dummies. That transient effect is correct physics, not an error. EPI: B0-induced distortion, and a 0.3-sample readout delay gives an N/2 ghost-to-signal ratio of 0.31 (vs 0.05 without). All sequences pass the Gmax / slew / 10 µs raster check. |
| 07 – non-Cartesian | NRMSE in the head vs. a Cartesian reference with the same k-space support: radial adjoint without DCF 38 %, KB gridding with **Pipe DCF 8.3 %** (identical to the exact NUDFT), ramp DCF 9.5 %, PROPELLER 4.2 %, spiral 11.6 %. The time-optimal spiral reaches the 150 T/m/s slew limit. Imperfections: 3 µs delay 9.9 %, 2 % eddy currents 24.9 %, both 33 %. Concomitant fields at 0.55 T, 20 cm off-centre: 7.5 rad phase, 24 % NRMSE; with correction 11.6 %. |
| 08 – parallel imaging / CS | R = 2: SENSE 1.5 %, GRAPPA 1.5 % (zero-filled 9 %), g-factor mean 1.03. R = 4: SENSE 11 %, GRAPPA 6.7 %, g mean 4.6. Variable-density CS (R = 3 / 4): **8.9 % / 11.8 %** vs CG-SENSE 11.8 % / 13.4 %. Radial with 24 spokes (4.2× under-sampled): gridding 15 %, CG-SENSE 7.9 % |
| 09 – MRS (PRESS) | lactate doublet positive at TE 30 ms and **inverted at TE 144 ms**. NAA linewidth matches Lorentzian theory (2.7 / 5.1 / 12.7 Hz vs 2.9 / 5.3 / 11.9 Hz for T2′ = 200 / 80 / 30 ms). The basis fit recovers all 6 metabolite concentrations within 3.7 %. |
| 10 – MR fingerprinting | EPG and isochromat Bloch agree to 0.09 %. Matched T1/T2 within a few % (WM 0.84 / 0.069 s vs 0.83 / 0.070 s, CSF 3.99 / 1.56 s vs 4.0 / 1.5 s). An unmodelled ±10 % B1+ map biases T2 (CSF 1.34 s, fat 0.145 s). |
 
**Selected figures**
 
| | |
|---|---|
| ![RF slice profiles](results/05_rf_pulse_design/slice_profiles_b0_b1_2d.png) RF pulses and slice profiles | ![Sequence diagrams](results/06_classic_sequences/sequence_diagrams.png) GRE, SE and EPI sequence diagrams |
| ![Non-Cartesian](results/07_noncartesian/noncartesian_recons.png) Non-Cartesian reconstructions | ![Parallel imaging](results/08_parallel_cs/parallel_imaging.png) SENSE and GRAPPA |
| ![PRESS](results/09_mrs/mrs_press.png) PRESS spectra | ![MRF](results/10_mr_fingerprinting/mrf_maps.png) MR fingerprinting maps |
 
---
 
## 4. Validation (tests/run_tests.py)
 
All 10 checks pass.
 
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
 
## 5. Quick start
 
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
 
## 6. Project layout
 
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
 
---
 
## 7. Project-statement coverage
 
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
 
## 8. Deviations from the paper
 
* **Scale.** The paper used matrices of 48–96, 625 isochromats per voxel and up to 7 h per optimisation on a V100.
  Here the MRzero tasks use matrices of 24–32, 1–8 isochromats and a few hundred to 1500 Adam iterations, so each task runs in minutes on a 4 GB laptop GPU.
* **Spoiling.** Gradient/RF spoiling at the end of each TR is modelled as an ideal spoiler (transverse magnetisation set to zero).
  The paper simulated spoiling with isochromats.
  Intravoxel isochromat dephasing is still available (`intravoxel=True`) and is used for FISP/MRF.
* **Learning from zero (Exp. 01).** All flip angles and gradient moments start at zero plus random noise: σ = 0.1° for the flips and σ = 2 for the prephaser moments and for the readout moment **per sample**. Over 32 samples this makes a typical initial readout about twice as long as the target line, so many samples start outside the target k-space area.
  Two choices replace the paper's random restarts:
  - a coarse-to-fine curriculum: the target is low-pass filtered during the first half of training;
  - a cosine learning-rate decay.
 
  Without these the optimiser collapsed into a "blob" local minimum, with all lines at the k-space centre.
  The event roles (RF, prephaser, readout, balanced rewinder) are hard-coded per repetition, as in the paper. The read gradients are learned here; in the paper they are fixed in Fig. 3 and learned in Fig. 4.
* **T1 auto-encoding (Exp. 04).** The training set mixes single voxels with small uniform 3×3 and 5×5 blocks (the paper allows "single voxels or small blocks").
  With single voxels only, the network was biased on extended tissue, because the transient centric readout makes the point-spread function depend on T1.
* **Phantoms.** The phantoms are procedurally generated with literature 3 T relaxation times; no BrainWeb download is needed.
  "In vivo" and phantom scanner measurements, and pulseq export, are outside the scope of a simulation-only project.
* **MRS.** Lactate J-coupling is modelled with the weak-coupling spin-echo modulation cos(πJ·TE) instead of a full density-matrix simulation.
* **Parallel imaging / CS.** Coil maps are analytic. The CS weight λ = 0.003·max|x| was picked from a 3-value sweep (0.003, 0.01, 0.03), and the RARE SAR weights from a small sweep. The two RARE runs use different weights (0.13 for the brain, 0.005 for sparse training) because their losses have different scales.
  The radial CG-SENSE example uses forward-model data.
 
**Main limitations:** small matrices, a single random seed per experiment, hand-picked hyper-parameters, numerical phantoms only, and an unexplained CSF deviation in SE T1w.
 
---
 
## 9. References
 
1. Loktyushin A. et al., *MRzero – Automated discovery of MRI sequences using supervised learning*, MRM 2021 (arXiv:2002.04265).
2. Weigel M., *Extended phase graphs: dephasing, RF pulses, and echoes – pure and simple*, JMRI 2015.
3. Pipe J.G., Menon P., *Sampling density compensation in MRI*, MRM 1999.
4. Beatty P.J. et al., *Rapid gridding reconstruction with a minimal oversampling ratio*, IEEE TMI 2005.
5. Pruessmann K.P. et al., *SENSE: Sensitivity encoding for fast MRI*, MRM 1999; Griswold M.A. et al., *GRAPPA*, MRM 2002.
6. Lustig M. et al., *Sparse MRI*, MRM 2007; *Time-optimal gradient waveform design*, IEEE TMI 2008.
7. Pauly J. et al., *A k-space analysis of small-tip-angle excitation*, JMR 1989; Silver M.S. et al., hyperbolic-secant adiabatic pulses, JMR 1984.
8. Ma D. et al., *Magnetic resonance fingerprinting*, Nature 2013; Jiang Y. et al., *MR fingerprinting using FISP*, MRM 2015.
9. Bernstein M.A. et al., *Concomitant gradient terms in phase contrast MR*, MRM 1998.
 
