# Cascade Hunters: exact forward-model inversion for the scored task, solver-calibrated cascade features for real samples

Machine Learning for Microscopy Hackathon 3 (15–17 December 2026), challenge **2.3 Cascade Hunters: Teaching AI to
Read Magic-Angle Graphene** (Constructor / University of Hamburg).

**In one paragraph.** For the scored task we do not train a black box: we invert the published measurement model
exactly. Every distortion of the microscope is either eliminated in closed form (per-column setpoint scale, smooth
tunnelling background) or fitted as a nuisance parameter (gate offset, lever arm and non-linearity, bias offset,
tip gating, broadening), after a model-free particle-hole pre-calibration. The 86 grid cascades are then ranked by
profile likelihood. This identifies **every** validation item exactly (dev 60/60, 360/360 on an independent
validation set drawn from the public generator, 60/60 on out-of-distribution items with 3× the hard-level
distortions) and separates the best from the second-best cascade on all 240 hidden test items by at least 2.35×
in loss. For the real experiments we first measure how the IPT solver differs from the CT-QMC reference, using
features defined identically on theory and data (resets, pinned windows, branch energies, CNP gap): IPT nearly
doubles both cascade energy scales. Raw IPT is rejected (p < 0.05) on 4 of the 5 STM maps that can test it;
calibrated for the solver bias, **no map is rejected** (p ≥ 0.08), held-out energies are **predicted within 2σ on
6/6 maps** (raw IPT: 2/6), and the two measurements the challenge names as one device (Wong 2020, Oh 2021)
**land at the same ε within 0.7σ** (joint LRT p = 0.55). The AA-site maps sit at **ε ≈ 3.9–4.8**, the strong-coupling
edge of the grid (heterostrain could mimic part of this: in CT-QMC, +0.15 % strain alone raises the gap/branch ratio by
35 %). **θ is practically unidentifiable at B = 0, and we show why:** the feature profile Δχ²(θ) stays ≤ 0.44 across
1.00–1.10°, and our Task 2 inverter, exact on θ for 480/480 pseudo-experiments, returns the grid edge (θ = 1.00°,
ε = 8.0) when fed **noiseless CT-QMC** spectra computed at 1.05°, ε = 6. In Task 2 the noise is 0.02× the θ signal;
the IPT–CT-QMC solver difference alone is 1.17× it. A magnetic field restores a geometric handle: the
Středa spacing in Yu 2022's scanning-SET data gives **1.048 ± 0.011°** and **1.076 ± 0.011°** (authors: 1.06°, 1.09°).
On the AB maps, the remote-band valleys track μ(ν) like Zhang 2026's planar tunnelling (r = 0.95; detrended
sawtooth 0.72); at 9 T only the CNP gap shrinks (−44 %, 3.7σ; branch-only ε agrees with 0 T within 0.36σ), a field
effect outside the B = 0 model. Across all seven experimental papers, late resets also appear in probes with no tip
(planar tunnelling, optical exciton sensing), and the CT-QMC cascade melts at ≈ 41 K (11.6 K temperature grid), as
Zhang 2026's dμ/dn does (43 K).

## Results at a glance

| | baseline | ours |
|---|---|---|
| dev (60 items, official scorer `python -m cascade_hunters.score`) | 0.833 | **1.000** (60/60 exact, 2σ coverage 1.00) |
| val360: 360 items, same generator, independent seed (weighted near-hit) | 0.857 | **1.000** (360/360 exact) |
| val360 hard (120) near-hit | 0.775 | **1.000** |
| extreme60: 60 items with 3× the hard-level distortions (OOD) | 0.517 | **1.000** (60/60 exact) |
| hidden test (240): margin best vs 2nd-best cascade | — | ≥ 2.35× everywhere; median 139× / 44× / 15× (easy / medium / hard) |
| hidden test: agreement with an independent amortised SBI model | — | 240/240 near, 234/240 exact; the 6 others get σθ = 0.011 |

Submission files: [`submissions/test_submission.csv`](submissions/test_submission.csv) (240 rows, with σ),
[`submissions/dev_submission.csv`](submissions/dev_submission.csv),
[`submissions/real_experiments_submission.csv`](submissions/real_experiments_submission.csv) (real samples).
Two-page summary: [`report/summary.pdf`](report/summary.pdf). Video script: [`report/video_script.md`](report/video_script.md).

### What the challenge asks, and where it is answered

| the challenge statement asks for | answer (details below) | evidence |
|---|---|---|
| **Task 1** — features (pinned windows, resets, branch energies) of theory and experiment side by side; where theory works and where it fails | one feature code for the 86 IPT cascades, CT-QMC, our new solver runs and 6 STM maps. Works: the energy scales, once the solver bias is removed. Fails: resets come later than in any solver, pinned windows are narrower than CT-QMC's, electron–hole asymmetry | [`features_theory.csv`](results/task3_v2/features_theory.csv), [`features_experiment.csv`](results/task3_v2/features_experiment.csv), Fig. 2–3 |
| **Task 2** — (θ, ε, w0/w1) for 240 test pseudo-experiments, with uncertainties | exact inversion of the measurement model; dev 1.000, 2σ coverage 1.00 | [`test_submission.csv`](submissions/test_submission.csv) |
| **Task 3** — fit θ, ε, w0/w1 blind, then compare with the measured twist angle | fit on the energy features; θ is not identifiable (posterior = prior), shown rather than forced; measured angles compared afterwards | [`real_experiments_submission.csv`](submissions/real_experiments_submission.csv), [`fits.csv`](results/task3_v2/fits.csv) |
| … which features drive the fit | the CNP gap (dropping it triples σε), then the branch energies; θ moves them less than the calibration error; resets and pinned windows carry little ε information and serve as held-out tests | [`feature_sensitivity.csv`](results/task3_v2/feature_sensitivity.csv), `drop_*` columns of `fits.csv` |
| … consistency: Wong 2020 and Oh 2021, two measurements of the same device | ε = 4.8 ± 1.1 vs 3.9 ± 0.7: 0.69σ apart, posterior overlap 0.86; also device B at 0 T vs 9 T: 0.50σ | [`consistency.csv`](results/task3_v2/consistency.csv) |
| … check the solver bias against QMC before reading ε | measured at the QMC point: gap ×0.51, branch ×0.57, pinned +0.14, resets +0.08; raw IPT is rejected on 4/5 maps, the calibrated model on none | [`solver_bias.json`](results/task3_v2/solver_bias.json), [`predictive_checks_summary.csv`](results/task3_v2/predictive_checks_summary.csv) |
| … code that reproduces the fit from the spectra | one command, about 2 minutes on a laptop CPU; from a clean copy in a fresh environment it regenerates every Task 3 table and both submission CSVs byte for byte | [`scripts/14_task3_features_fit.py`](scripts/14_task3_features_fit.py) |
| **Deep diagnostics & all 7 papers** — practical θ limit, V2-on-QMC test, Středa θ, AB & 9 T diagnostics, T\* & late resets across probes | V2 on clean QMC (1.05°, ε=6) shifts to 1.00°, ε=8; profile Δχ²(θ) ≤ 0.44; Yu Středa θ = 1.048° & 1.076° (vs 1.06° & 1.09°); fixed-window AB Δμ(ν) matches Zhang at r = 0.95 (0 T) & 0.89 (9 T); CT-QMC cascade melts at T½ ≈ 41 K (11.6 K grid) vs 42.7 K in Zhang; late resets also in probes with no tip | [`scripts/19_deep_physics_proofs.py`](scripts/19_deep_physics_proofs.py), [`theta_identifiability_proof.json`](results/task3_v2/theta_identifiability_proof.json), [`hofstadter_streda_theta.csv`](results/task3_v2/hofstadter_streda_theta.csv), [`ab_site_and_9t_resolution.csv`](results/task3_v2/ab_site_and_9t_resolution.csv), [`multimodal_all7_papers.csv`](results/task3_v2/multimodal_all7_papers.csv), Fig. 6 |
| **Stretch** — new solver points beyond the grid, checked against QMC | three new full cascades: the IPT bias is the impurity solver (not the mean field, not the temperature); Oh 2021 at its measured 1.13° | [`scripts/15_stretch_runs.py`](scripts/15_stretch_runs.py), [`results/offgrid_dmft/`](results/offgrid_dmft) |

![Task 2](report/figures/fig1_task2.png)

## Task 2 — Identify (scored)

Physics inverter V2 ([`src/cascade_bayes`](src/cascade_bayes)), 4.8 s per item on a 4-core laptop CPU:

1. **Model-free particle-hole pre-calibration** ([`sym_calibrator.py`](src/cascade_bayes/sym_calibrator.py)).
   The theory obeys A(ω, −ν) = A(−ω, ν); the measured map breaks it only through the axis distortions (gate offset,
   non-linearity, bias offset). Restoring the centrosymmetry recovers them before any theory is consulted.
2. **Fast forward screening of all 86 cascades** ([`forward_fast.py`](src/cascade_bayes/forward_fast.py), numba):
   pre-broadened bank; the per-column setpoint scale and a smooth background are eliminated in closed form, so tip
   glitches and column jitter cannot bias the ranking.
3. **Profile-likelihood polish** ([`inverter.py`](src/cascade_bayes/inverter.py)): 6-D Powell over the nuisance
   parameters, then an 8-D refinement including filling inhomogeneity (Gauss-Hermite) for the leading cascades;
   a multi-start rescue triggers when the best loss is too high.
4. **Uncertainties** ([`scripts/13_calibrated_sigmas.py`](scripts/13_calibrated_sigmas.py)): Bayesian model average
   of V2 and an independent amortised SBI classifier ([`sbi_model.py`](src/cascade_bayes/sbi_model.py)). Where both
   agree, σ is a quarter of the grid step (θ 0.005°, ε 0.25, w0/w1 0.025); where they disagree (6 hard test items,
   by one θ step) σθ = 0.011, so 2σ covers both answers. 2σ coverage: 1.00 on dev, val360 and extreme60.

Ablation: without step 1, 3 of 120 hard items need the rescue; with it, none. The inverter uses only `didv`, `bias`
and `gate`, never `current` or the answers.

## Task 1 — Compare: the same features on theory and experiment

[`src/cascade_bayes/cascade_features.py`](src/cascade_bayes/cascade_features.py) puts every map (IPT, CT-QMC, new
tbg-ipt runs, STM data) on a common footing — 1.5 meV resolution on a wide ±85 meV grid (avoiding artificial
clipping of wide-gap IPT models at small ε), flat-band background removed, each gate column normalised (removes
the setpoint effect), common filling grid — and measures:

* **reset**: offset of the reset after each integer (steepest drop of the weight at E_F);
* **pinned**: width of the pinned window between consecutive resets (weight at E_F above mid-range);
* **branch**: true Hubbard branch energy ("tooth height", tracked on the active opposite-sign side of E_F: E > 0 for
  hole doping ν < 0, E < 0 for electron doping ν > 0, avoiding empty-side noise and AB-site remote conduction bands);
* **gap**: CNP gap between the strongest interior peaks above and below E_F.

Experimental uncertainties are the spread over 31 analysis variants (resolution, E_F window, derivative step,
filling offset ±0.05, lever arm ±2 %).

![cascades](report/figures/fig2_cascades.png)
![features](report/figures/fig3_features.png)

**Where theory works:** every STM map shows resets near integer fillings and windows with weight pinned at E_F;
the CNP gaps (20–50 meV) and branch energies (14–32 meV) have the size THF predicts once the solver bias is removed
(Task 3). Momentum-resolved QTM (`xiao2026`) gives a larger gap and stronger pinning on the flat-band panel than at
Γ (gap 34 vs 16 meV, pinned 0.59 vs 0.39), as heavy *f* vs light *c* character implies. The chemical potential
μ(ν) (`zhang2026`, 11.5 K) shares the sawtooth of the IPT cascades once a linear background is removed (r = 0.69
median over the 86 grid cascades, range 0.33–0.86); that background is ~10× flatter than in theory and is not
modelled.
**Where it fails:** (i) IPT nearly doubles *both* energy scales: at the CT-QMC reference point (θ = 1.05°, ε = 6,
w0/w1 = 0.8, 11.6 K) the CNP gap is 54.8 meV in IPT vs 28.0 meV in CT-QMC (×0.51), and the Hubbard branch
energy is 46.3 vs 26.2 meV (×0.57); (ii) IPT pins less and resets earlier (pinned width 0.37 vs 0.51, reset
offset −0.18 vs −0.10) — the bias the organisers describe, now quantified; (iii) every STM map resets *later*
than every theory cascade provided (+0.03…+0.37 after the integer, mean +0.21; IPT −0.18, CT-QMC −0.10, strained
CT-QMC −0.04, 8-band CT-QMC 0.00), and its pinned windows (mean 0.37) are narrower than CT-QMC's 0.51; (iv) theory
is particle–hole symmetric by construction, while the electron-side branch lies above the hole-side one by
9 ± 3 meV (Wong device A), 11 ± 3 meV (device B, 0 T) and 17 ± 3 meV (device B, 9 T); Oh 2021 (2 ± 3 meV) and
Choi 2021 (−4 ± 3 meV) are symmetric within errors.

The features do not hinge on how the tip couples to the *f* and *c* states: weighting *c* as much as *f*
(map = A_f + r_cf A_c, r_cf 0.1 → 1) moves the IPT gap by ≤ 4.5 meV, the branch by ≤ 2 meV and the filling
features by ≤ 0.04 ([`tip_ratio_sensitivity.csv`](results/task3_v2/tip_ratio_sensitivity.csv)).

## Task 3 — Explore: where the real samples sit

Pipeline: [`scripts/14_task3_features_fit.py`](scripts/14_task3_features_fit.py) → [`results/task3_v2/`](results/task3_v2).

1. **Solver bias first.** Feature ratios/offsets CT-QMC vs IPT at the reference point (above) define a
   QMC-calibrated theory: energies × 0.51 (gap) and × 0.57 (branch), filling features + 0.08 (reset) and + 0.14
   (pinned); 30 % of each correction is added as model error.
2. **What can drive a fit** (emulator fitted to all 86 grid cascades: energies linear in θ, 1/ε and w0/w1 with a
   1/ε × w0/w1 term, so they stay monotonic in the interaction U/ε; RMS 1.7 meV on the gap and 3.7 meV on the
   branch; [`feature_sensitivity.csv`](results/task3_v2/feature_sensitivity.csv)):

   | change across the grid | θ 1.00→1.10° [per (ε, w0/w1) slice] | ε 4→10 | w0/w1 0.7→0.9 | model noise |
   |---|---|---|---|---|
   | CNP gap (meV) | +0.17 [−4.6 … +9.1] | **−45.2** | +12.7 | 1.7 |
   | branch energy (meV) | +2.74 [−5.6 … +4.9] | **−24.1** | +3.6 | 3.7 |
   | reset offset (Δν) | −0.09 [−0.25 … +0.29] | −0.02 | +0.10 | 0.08 |
   | pinned width | −0.02 [−0.09 … +0.10] | +0.11 | +0.02 | 0.03 |

   Both cascade energy scales track the interaction strength U/ε monotonically across all 86 models; w0/w1 shifts
   the gap by ~25 %. θ moves the features by only a few meV per 0.1° at fixed ε and w0/w1, with a sign set by
   w0/w1: θ is degenerate with ε and w0/w1, and its effect is below the solver-calibration error (≈ 8 meV on the
   gap). Within THF+DMFT, θ is not identifiable from the spectra. The filling features carry little information on
   ε: over the whole range ε 4 → 10 the reset moves by −0.02 (model noise 0.08) and the pinned width by +0.11
   (model noise 0.03, but experimental errors of 0.05–0.11 and a +0.14 calibration offset), so they stay out of the
   fit and serve as held-out tests.
3. **Blind fit** of (θ, ε, w0/w1) with a flat prior on θ 1.00–1.10°, ε 2.5–14, w0/w1 0.7–0.9, on the energy-scale
   features (CNP gap, hole branch, electron branch). Rotating the two branches into their mean and difference splits
   χ² exactly into a particle–hole-symmetric part and an antisymmetric part that the symmetric theory cannot fit,
   `χ² = χ²_sym + χ²_asym`. The authors' twist angles are used only afterwards.

![task3](report/figures/fig4_task3.png)

| STM panel (device, site) | ε raw IPT | **ε QMC-calibrated [68 %]** | χ² raw → calibrated (sym + asym) | dof | θ posterior / measured |
|---|---|---|---|---|---|
| Wong 2020 Fig. 1c, full map (device A, AA) | 8.0 | **4.8 [3.8, 5.7]** | 10.0 → **1.2** (0.2 + 0.8) | 1 | = prior / 1.06° |
| Wong 2020 Fig. 1c, high-res file (A, AA, hole side) | 7.9 | **4.8 [3.7, 5.9]** | 6.6 → **0.5** (0.5 + 0) | 0 | = prior / 1.06° |
| Wong 2020 Fig. 3a, 0 T (device B, AB) | 10.2 | **6.7 [4.9, 8.5]** | 6.2 → **1.7** (0.3 + 1.1) | 1 | = prior / 1.05° |
| Wong 2020 Fig. 3b, 9 T (B, AB) | 12.9 | **8.2 [5.8, 10.9]** | 9.4 → **3.0** (0.2 + 2.7) | 1 | = prior / 1.05° |
| Oh 2021 Fig. 1c (device A, AA, 0.4 % strain) | 7.1 | **3.9 [3.3, 4.5]** | 4.6 → **0.05** (0.0 + 0.05) | 1 | = prior / 1.13° |
| Choi 2021 Fig. 4a (AB, on WSe₂) | 11.0 | **6.8 [5.0, 8.7]** | 0.4 → **0.13** (0.0 + 0.12) | 1 | = prior / 1.06° |

The intervals of the three AA-site maps reach below ε = 4, the edge of the grid, where the emulator extrapolates
in 1/ε (flag `eps_below_grid` in the CSV).

* **The solver bias decides the reading.** Raw IPT is rejected at the 5 % level on 4 of the 5 maps that have a
  degree of freedom (p = 0.002–0.03; it cannot reach the sixth either) and reads ε = 7.1–12.9. Calibrated, no map is
  rejected (p ≥ 0.08) and ε drops to 3.9–8.2.
* **Held-out tests** ([`predictive_checks_summary.csv`](results/task3_v2/predictive_checks_summary.csv)). Fitted on
  the two branches only, the calibrated model predicts the CNP gap within 2σ on 6/6 maps (raw IPT: 2/6); fitted on
  the gap only, it predicts the branches on 6/6 (raw: 3/6). The filling features are not predicted: resets on 2/6
  (the data reset later, mean z = +2.2) and pinned widths on 4/6 (raw IPT 6/6, the data pin less than CT-QMC) —
  the missing physics of Task 1, not a fitting problem.
* **Consistency** ([`consistency.csv`](results/task3_v2/consistency.csv)). The two measurements the challenge names
  as one device, Wong 2020 Fig. 1c and Oh 2021 Fig. 1c, give ε = 4.8 ± 1.1 and 3.9 ± 0.7: **0.69σ apart**
  (posterior overlap 0.86; raw IPT 0.93σ), with the same w0/w1 (0.83) and θ uninformative for both, although the
  authors measured 1.06° and 1.13°. The two files of Wong's Fig. 1c agree to 0.04σ. Device B at 0 T and at 9 T
  agrees to 0.50σ after calibration (1.87σ raw).
* **Where the samples sit & selective gap/branch shifts.** The three AA-site maps, taken where the *f* orbitals sit,
  give ε = 3.9–4.8 (joint LRT Wong-A vs Oh-A: Δχ² = 0.36, p = 0.55). Their scale-free gap/branch ratio (1.71 ± 0.13 to
  2.09 ± 0.24) is reached in the unstrained grid only at ε = 4 with w0/w1 = 0.9, and CT-QMC with +0.15 % heterostrain
  independently shifts gap/branch upward by +35 % (1.07 → 1.44 by suppressing branch −23 % at nearly fixed gap +4 %,
  consistent with the 5/5 positive `gap_from_branch` residuals at 0 T). The AB-site maps read larger ε from their energy
  scale (6.7–8.2), but device B's 0 T ratio (1.78 ± 0.20) remains strong-coupling-like: the AB flat-band cascade is
  uniformly smaller in amplitude, so we read interaction strength from the AA sites.
* **What the 9 T map adds.** Its residual is almost entirely antisymmetric (χ²_asym = 2.7 of 3.0): the electron
  branch lies 17 ± 3 meV above the hole branch, against 11 ± 3 meV at 0 T on the same device (the change is 1.5σ).
  What does change significantly is the CNP gap, 35.5 → 20.0 meV (3.7σ): the field acts on the CNP state, which a
  B = 0 theory does not describe.
* **θ.** The blind θ posterior equals the prior (1.05 ± 0.03°) on every map. Fitting the reset offsets alone gives
  θ = 1.02–1.05° (± 0.02–0.03°) on every device, Oh 2021 (measured 1.13°) included: the resets do not track the
  measured angle.

## Deep Physics Diagnostics — Practical θ Limit, Magneto-Geometric Cross-Check, AB & 9 T Physics, and All-7-Papers Unification

Pipeline: [`scripts/19_deep_physics_proofs.py`](scripts/19_deep_physics_proofs.py) →
[`theta_identifiability_proof.json`](results/task3_v2/theta_identifiability_proof.json),
[`theta_identifiability_table.csv`](results/task3_v2/theta_identifiability_table.csv),
[`hofstadter_streda_theta.csv`](results/task3_v2/hofstadter_streda_theta.csv),
[`two_fluid_decomposition.csv`](results/task3_v2/two_fluid_decomposition.csv),
[`ab_site_and_9t_resolution.csv`](results/task3_v2/ab_site_and_9t_resolution.csv),
[`temperature_crossover.csv`](results/task3_v2/temperature_crossover.csv),
[`multimodal_all7_papers.csv`](results/task3_v2/multimodal_all7_papers.csv).

![deep_physics](report/figures/fig6_deep_physics.png)

1. **Practical non-identifiability of θ at B = 0 (resolving Task 2 vs Task 3) & B > 0 magneto-geometric cross-check.**
   * *Microscopic THF Hamiltonian* ([`thf_hamiltonian_grid.csv`](results/task3_v2/thf_hamiltonian_grid.csv)): across all
     86 grid cascades, the flat-band Γ-point half-bandwidth M(θ) anti-correlates with θ (r = −0.996) and **crosses zero
     at 1.081°** (+9.2 meV at 1.00° → +0.1 meV at 1.08° → −2.3 meV at 1.10°), while |γ(θ, w0/w1)| varies linearly with
     both θ (+142 meV/deg) and w0/w1 (−145 meV), generating `cos(∂A/∂θ, ∂A/∂w) = −0.71` in 2D A(ω, ν).
   * *Why Task 2 still achieves 480/480 exact on θ:* in full 2D A(ω, ν) (|ω| ≤ 75 meV, |ν| ≤ 3.6), 68 % of the 0.10°
     θ-gradient is orthogonal to (ε, w0/w1) (`‖∂_θ^⊥ A · 0.10°‖ = 0.923`), with **76.4 %** in `|ω| < 25 meV` (43.8 %
     in `|ω| < 10 meV`). Across all **660** Task 2 items, **609/660 (92.3 %)** have an adjacent ±0.02° θ-neighbor as
     runner-up — yet because hard measurement noise has L2 norm `0.021` (**0.022×** the orthogonal θ-signal; idealized
     white-noise CRLB baseline `2 × 10⁻⁵ deg`), exact inversion separates that neighbor by a median 46×.
   * *Practical non-identifiability in Task 3 (norms, projections & direct operational test):* in the same 2D space,
     coherent model differences have comparable or larger L2 norm (`‖A_QMC − A_IPT‖ = 1.076 = 1.17×` orthogonal θ,
     42.6 % inside `|ω| < 10 meV`; `0.927 = 1.00×` even after 0.54× energy scaling; +0.15 % strain `0.55×`; 8-band
     `0.64×`). Because L2 norms alone are an upper bound (first-order linear projections onto θ are small while
     out-of-manifold residuals dominate), we run the **direct operational test**: feeding **noiseless CT-QMC** spectra
     (`qmc_thf_11p6K` and `qmc_thf_strain_11p6K`, true `1.05°, ε = 6.0, w0/w1 = 0.8`) directly into our 480/480 V2
     inverter drives full-map predictions to the grid boundary (**`θ = 1.00°, ε = 8.0, w0/w1 = 0.70`**, `L2/L1 = 1.03×`).
     On our feature fits, prior-free profile variation across `[1.00°, 1.10°]` is **`max Δχ²(θ) = 0.05–0.44 ≪ 1.0`**
     (Oh 2021's published `1.13°` lies above the grid and is checked via our off-grid `1.13°` DMFT cascade).
   * *Independent magneto-geometric cross-check at B > 0* ([`hofstadter_streda_theta.csv`](results/task3_v2/hofstadter_streda_theta.csv)):
     turning on B_⊥ quantises flux per moiré cell via the Středa spacing `Δν(B) = B A_M(θ)/Φ₀`, free of DMFT solver
     bias. On **both** `Yu 2022` compressibility devices (8 field slices `7.0–10.5 T`, propagating slice scatter and ±2 %
     lever-arm calibration error), blind inversion yields **`θ = 1.048 ± 0.011°`** on `fig1d` (authors' `1.06°`) and
     **`1.076 ± 0.011°`** on `ext_data_fig4` (authors' `1.09°`), recovering the inter-device difference **`Δθ = +0.028°`
     vs `+0.030°`** (a geometric measurement for the Yu devices, showing which observable lifts the B = 0 degeneracy).
2. **AB-site remote-band evidence & B = 9 T selective CNP reconstruction.**
   * *Fixed-window AB remote-band Δμ(ν) tracking* ([`ab_site_and_9t_resolution.csv`](results/task3_v2/ab_site_and_9t_resolution.csv),
     Fig. 6B): using a ν-independent window `[20, 75] meV` (no prior slope; the mean gap moves by `< 0.1 meV` for
     `[18, 78]` and `[22, 82] meV`), the remote valence/conduction valleys in `wong2020/fig3a` (0 T) and `fig3b`
     (9 T) give the same remote-band separation (**`91.3 ± 5.5` vs `93.6 ± 3.3 meV`**, consistent with CT-QMC's
     `83.5–101 meV`) and extract `Δμ(ν)` (`5.56` and `4.92 meV/ν`), correlating with `zhang2026` planar tunnelling at
     **`r = 0.949` (0 T; detrended sawtooth `r = 0.723`)** and **`r = 0.893` (9 T)**. On momentum-resolved QTM and
     CT-QMC ([`two_fluid_decomposition.csv`](results/task3_v2/two_fluid_decomposition.csv)), two-fluid templates
     (`0.54× A_f` vs unscaled `A_c`, `Σ_c = 0`) cleanly separate flat-band (`xiao2026/fig4a` `c_share = 0.00, r_f = +0.48`)
     from Γ-point *c*-band spectra (`xiao2026/fig4b` `c_share = 1.00, r_c = +0.41`; `qmc_thf_Gamma` `1.00, r_c = +0.47`).
   * *Selective 9 T CNP narrowing vs intact Hubbard branches:* from 0 T to 9 T on Device B, the CNP gap drops −44 %
     (`35.5 → 20.0 meV`, `3.7σ`) while Hubbard branches remain intact (`20.0 → 23.9 meV`; **branch-only ε agrees with
     0 T to `0.36σ`**: `8.8 ± 2.7` vs `7.5 ± 2.7`), a field-selective change at CNP that the B = 0 model does not
     describe. The mechanism is open: K-IVC order in CT-QMC (`cascade_plot_5`, 5.8 K) cuts the gap the same way
     (28 → 9.5 meV at a fixed branch), and at 9 T the flux per moiré cell is already `Φ/Φ₀ ≈ 0.34`, so orbital
     effects are not small.
3. **Unifying all 7 experimental papers & CT-QMC temperature plots.**
   * *Zero-parameter heavy-fermion T\* crossover* ([`temperature_crossover.csv`](results/task3_v2/temperature_crossover.csv),
     Fig. 6C): downward-crossing interpolation on CT-QMC `temperature_plot_1/2/3` shows fractional-filling Kondo peak
     melting at **`T½ = 41.4 K`** for ν = −1.5 (grid node `46.4 K`; `30.9 K` at ν = −2.0), whereas the ν = 0 Mott gap
     depth stays near unity up to `46 K` and crosses 0.5 at **`T½ = 56.6 K`** (node `58.0 K`). Real cascade contrast
     (`zhang2026/fig2b_dmu_dn`, `4.5–87 K`) melts at **`T½ = 42.7 K`**, the same scale as CT-QMC at ν = −1.5 with no
     free parameter. The CT-QMC temperature grid is coarse (11.6 K steps around 40 K), so this is agreement of scale,
     not a few-per-cent match.
   * *Late integer resets across probes, and μ(ν) slopes, in all 7 papers*
     ([`multimodal_all7_papers.csv`](results/task3_v2/multimodal_all7_papers.csv)): probes with no tip at all — planar
     tunnelling through hBN (`zhang2026`: mean `+0.19`) and optical 2s-exciton sensing (`hu2025`: mean `+0.13`,
     positive at `|ν| = 2, 3`) — and two other probes, scanning-SET compressibility (`yu2022/fig1c` two-sided steepest
     rise: **6/6 > 0, mean `+0.22`**) and 2D-rectified QTM (`xiao2026/fig4a`: `+0.13`, both sides > 0), all reset
     past the integer, so late resets are not just STM tip gating; while all four `μ(ν)` sources
     (`Zhang 3.8`, `Wong AB 5.6`, `Xiao 8.1 & 10.0 meV/ν`) exhibit 6–15× suppression relative to bare IPT (`58.6 meV/ν`).

## Stretch — new cascades beyond the grid

[`scripts/15_stretch_runs.py`](scripts/15_stretch_runs.py) runs the solver (tbg-ipt) at the grid's full filling
resolution (ν step 0.1, mirrored; ε = 6, w0/w1 = 0.8), and the same feature code compares all three new cascades
with the grid, CT-QMC and the data ([`results/offgrid_dmft/`](results/offgrid_dmft)):

| cascade | CNP gap (meV) | branch (meV) | pinned width | reset Δν |
|---|---|---|---|---|
| IPT grid, θ = 1.05° (mean of 1.04° and 1.06°), 11.6 K | 54.8 | 46.3 | 0.37 | −0.18 |
| **new:** IPT with the CT-QMC mean field (`IPT_TERMS=lmf`), 1.05° | 55.0 | 47.7 | 0.35 | −0.20 |
| **new:** IPT at T = 5.8 K, 1.05° (step 0.1, 34/38 fillings converged) | 49.0 | 40.6 | 0.30 | −0.22 |
| IPT grid, θ = 1.10° | 52.0 | 44.0 | 0.34 | −0.25 |
| **new:** IPT at θ = 1.13° (outside the grid, 11.6 K) | 49.0 | 38.6 | 0.33 | −0.25 |
| CT-QMC, θ = 1.05°, 11.6 K (reference) | 28.0 | 26.2 | 0.51 | −0.10 |
| Oh 2021 data (measured θ = 1.13°, 0.4 % strain) | 50.0 | 29.2 | 0.42 | +0.23 |

![stretch](report/figures/fig5_stretch.png)

* **The IPT bias is the impurity solver, not the mean field or the temperature.** Replacing the grid's Hartree–Fock
  mean field by Lorenzo Crippa's CT-QMC one (`IPT_TERMS=lmf`) leaves every feature at its IPT value (gap 55.0 vs
  54.8 meV), and cooling to **5.8 K** lowers the gap and branch by only 11–12 % (49.0 and 40.6 meV, against 28.0
  and 26.2 meV in CT-QMC at 11.6 K). The factor of two comes from the second-order IPT self-energy, which is what
  the Task 3 calibration corrects. At 5.8 K, 34 of the 38 fillings computed converged (|ν| = 0.6, 1.7, 2.0 and 2.8
  did not; 3.8–3.9 were not run).
* **Oh 2021 at its measured angle.** With the THF parameters extrapolated linearly to 1.13° (all of them linear
  across 1.00–1.10° to within 1.5 %, M within 0.13 meV), IPT lowers the gap and branch by 11 % and 17 % relative to
  1.05°. A larger angle makes the cascade smaller, so Oh's large gap (50 meV) needs strong coupling, the calibrated
  fit's ε ≈ 3.9, not a different angle. Raw IPT at 1.13° and ε = 6 happens to match Oh's gap (49 vs 50 meV) but not
  its branch (38.6 vs 29.2 meV) or its resets (−0.25 vs +0.23).
* **U₂ Hartree term** (`IPT_TERMS=u2`, coarser ν step 0.2): the gap stays at 53 meV. Its μ(ν) sawtooth correlation
  with Zhang 2026 (r = 0.81) lies inside the spread of the 86 grid cascades (0.33–0.86), so we do not count it as an
  improvement.

## Reproduce

Python ≥ 3.11, CPU only. About 30 min for Task 2 on 4 cores, 2 min for Task 1/3, 0.5–1.5 h per stretch run (slowest at 5.8 K).

```bash
git clone <this repository> && cd <repository>
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"        # also installs the organisers' starter kit cascade-hunters (pinned commit)
# data (~300 MB) from https://huggingface.co/datasets/omniscale-ai/cascade-hunters
python -c "from huggingface_hub import snapshot_download as s; s('omniscale-ai/cascade-hunters', repo_type='dataset', local_dir='data/cascade_hunters')"
export CASCADE_HUNTERS_DATA=$PWD/data/cascade_hunters   # Windows: $env:CASCADE_HUNTERS_DATA="$PWD\data\cascade_hunters"

# Task 2
python scripts/05_eval_v2_benchmark.py --split dev        # -> results/v2_dev_*  (60/60)
python scripts/05_eval_v2_benchmark.py --split test       # -> results/v2_test_* (~20 min)
python scripts/07_train_eval_sbi.py                        # independent SBI model (cross-check, uncertainties)
python scripts/13_calibrated_sigmas.py                     # -> submissions/test_submission.csv, dev_submission.csv
python -m cascade_hunters.score submissions/dev_submission.csv
# optional validation: python scripts/02_build_val360.py; python scripts/05_eval_v2_benchmark.py --split val360|extreme60|ablation_nosym

# Task 1 + 3 + Deep Physics Proofs (all 7 papers + CT-QMC temperature plots)
python scripts/14_task3_features_fit.py                   # -> results/task3_v2/, submissions/real_experiments_submission.csv
python scripts/19_deep_physics_proofs.py                  # -> theta CRLB proof, AB/9T resolution, all-7-papers T* & resets

# Stretch (needs the solver: git clone https://github.com/omniscale-ai/tbg-ipt external/tbg-ipt)
python scripts/15_stretch_runs.py

# Quick CLI for any single map or spectrum
cascade-bayes invert pe_0896 --split dev --fast           # -> exact recovery + nuisance parameters
cascade-bayes features wong2020/fig1c_low_res             # -> unified 4 cascade features

python scripts/16_figures.py                               # -> report/figures/ (figs 1–6)
python scripts/17_build_summary.py                         # -> report/summary.pdf (needs Edge or Chrome)
python scripts/18_build_video.py                           # -> report/video/ (Azure Neural TTS via edge-tts + ffmpeg)
python scripts/20_preflight_check.py                       # -> verify deliverables, tags & cookie-free (incognito) URLs
pytest                                                     # 19 unit, invariance, physics, CLI & deliverable tests
```

Checked from a clean copy of the files in this repository, in a fresh virtual environment: the tests pass, the
official scorer gives 1.000 on dev, and `13_calibrated_sigmas.py` and `14_task3_features_fit.py` regenerate
`submissions/*.csv` and every table in `results/task3_v2/` byte for byte. GitHub Actions runs the tests on
every push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

## Layout

| path | content |
|---|---|
| `src/cascade_bayes/` | inverter (`sym_calibrator`, `forward_fast`, `inverter`, `theory_bank`), SBI cross-check (`sbi_model`), features (`cascade_features`, `physics_features`), CLI (`__main__`) |
| `scripts/` | numbered pipeline above; `legacy/` holds an earlier exploratory version of Task 1/3 (superseded) |
| `results/` | validation details, loss matrices, Task 3 tables (`task3_v2/`), off-grid runs; `legacy/` holds the outputs of the superseded version |
| `submissions/` | the CSVs to submit |
| `report/` | two-page summary (PDF and its HTML template), figures, video script and subtitles |

## Ideas we tested and rejected

We checked several ideas for the two weak spots (θ, and the AB / 9 T maps) on the data before using them. These did not
survive:

* **A "remote-band weight" (50–100 meV) as an ε proxy.** The window is not covered by Oh 2021, and on the other maps the
  weight anti-correlates with the fitted ε (r = −0.735), so it cannot explain the AA/AB split. The remote-band *valleys*
  are used instead, to read μ(ν) on the AB maps.
* **One shared θ across maps (hierarchical model, √5 narrower θ).** The devices have different measured angles
  (1.05–1.13°), so a shared θ is the wrong model.
* **θ differences from CNP-gap differences between devices.** ε and heterostrain move the gap more than θ does (Task 3
  emulator: 0–9 meV per 0.1° against −45 meV for ε 4 → 10), so a gap difference does not give Δθ.
* **The slope of μ(ν) as a θ feature.** The slope is set by the Hartree term and screening and is degenerate with ε;
  IPT gives 58.6 meV/ν against 4–10 meV/ν in the data, a model mismatch rather than a θ signal.
* **Literature priors on θ.** The challenge asks to fit θ from the spectra and to use the measured angle only as a check.
* **"6/6 predictive coverage is too good."** For 95 % intervals the chance of covering all six is 0.95⁶ = 0.74, so 6/6
  is the most likely outcome.
* **Calling scanning-SET (Yu 2022) and QTM (Xiao 2026) data "tip-free".** Both use a probe; only planar tunnelling
  (Zhang 2026) and optical sensing (Hu 2025) do not.
* **A full-map fit of the real data.** The IPT maps are biased (fed noiseless CT-QMC, our inverter lands on the grid edge),
  and a CT-QMC-calibrated emulator of full spectra would need more than the 3–4 CT-QMC points in the dataset.
* **DMFT in a magnetic field for the 9 T map.** The tbg-ipt solver has no orbital field; we report the 9 T change as a
  measured effect outside the B = 0 model.

## Limitations

* The CT-QMC calibration is measured at one point (θ = 1.05°, ε = 6, w0/w1 = 0.8) and applied as a constant ratio or
  offset; 30 % of it is carried as model error.
* With two effective parameters (ε, w0/w1; θ is inert) and three energy features, each fit has one degree of freedom,
  so a small χ² alone proves little; the held-out predictions and the consistency pairs are the real tests.
* The AA-site ε intervals reach below the grid's ε = 4, where the emulator extrapolates in 1/ε.
* The theory is local, paramagnetic, particle–hole symmetric and at B = 0. The AB-site energy scales, the late
  resets, the electron–hole asymmetry and the 9 T gap are diagnosed as residuals, not fitted.
* The feature extractor runs unchanged on every map; on real data the reset and branch estimates are noisier than
  on theory (their spread over analysis variants is in the tables). QTM (Xiao 2026) and planar tunnelling
  (Zhang 2026) measure other quantities than the local STM spectrum; their features are tabulated but not fitted.
* The pseudo-experiment validation sets come from the public generator; the hidden test uses a secret seed of the
  same generator.

## Data, licences, citations

Code: MIT ([`LICENSE`](LICENSE)). Data are not redistributed here; they keep their licences (see the dataset README). `xiao2026` and
`yu2022` were shared by their authors for the hackathon only. THF model and DMFT: G. Rai, L. Crippa et al.,
PRX 14, 031045 (2024); parameters: D. Călugăru et al., arXiv:2303.03429; solver and dataset: tbg-ipt,
omniscale-ai/cascade-hunters; CT-QMC reference: L. Crippa; experiments: Wong et al., Nature 582, 198 (2020);
Oh et al., Nature 600, 240 (2021); Choi et al., Nat. Phys. 17, 1375 (2021); Zhang et al., Nat. Commun. (2026);
Xiao et al., Nature 653, 68 (2026); Yu et al., Nat. Phys. (2022); Hu et al., Nat. Commun. (2025).

**AI assistance.** Development was assisted by AI coding agents. Every number reported here is
produced by the scripts in this repository from the public data.
