# Cascade Hunters — 2-Minute Video Presentation Script & Storyboard

**Target Duration:** ~1 min 56 sec (116 s, synced to `report/demo_presentation.mp4` and `report/slides/slide_01..06.png`)
**Challenge:** 2.3. Cascade Hunters: Teaching AI to Read Magic-Angle Graphene (ML for Microscopy Hackathon 3)

---

## Slide 1 (0:00 – 0:16) | Title & Key Breakthroughs
- **Visual:** `report/slides/slide_01.png` — Problem framing + 5 headline KPI cards (Dev 1.000, Val360, Extreme OOD 3×, 240/240 Hidden Test Cross-Verification, Blind Real STM $\hat{\theta}$).
- **Narration (~40 words):**
  > "Magic-angle twisted bilayer graphene exhibits striking electronic cascades in scanning tunneling spectroscopy, directly encoding the underlying correlated Hamiltonian parameters $(\theta, \varepsilon, w_0/w_1)$. However, real STM measurements entangle this physics with 18 unknown experimental nuisances—breaking naive correlation baselines on miscalibrated and mixed data."

## Slide 2 (0:16 – 0:36) | Symmetry-Guided Physics Bayesian Inversion
- **Visual:** `report/slides/slide_02.png` — 4-stage pipeline + Figure 1 walkthrough on `pe_0896` (hard mixed case where official baseline failed, while our solver recovers exact truth at $r > 0.998$ and sharp unimodal posterior).
- **Narration (~55 words):**
  > "We solve this inverse problem using only $dI/dV$—zero shortcuts—in four physical stages. First, we exploit exact particle-hole centrosymmetry, $A(\omega, -\nu) = A(-\omega, \nu)$, to recover the gate offset, quadratic nonlinearity, and bias shift model-free before consulting theory. Next, closed-form profile likelihood eliminates arbitrary WKB backgrounds and column glitches with 100% invariance, feeding a parallel Numba forward engine with Gauss-Hermite smearing and adaptive multi-start rescue."

## Slide 3 (0:36 – 0:56) | Benchmarks, Ablations & 240-Case Hidden Test Audit
- **Visual:** `report/slides/slide_03.png` — Figure 2: 4-way benchmark comparison (Official Baseline vs Amortized SBI vs V2 w/o Symmetry vs Full V2) across `dev`, `val360`, and `extreme60` (3× OOD), plus hidden test identifiability margins.
- **Narration (~55 words):**
  > "Across 720 controlled benchmarks, our Physics Bayesian Inverter achieves 100% exact recovery on official Dev, dominates our independent 360-case validation suite, and maintains 60 out of 60 exact hits even at 3× extreme out-of-distribution distortion where amortized machine learning degrades. Removing centrosymmetry causes sharp drops on hard cases. On all 240 hidden test cases, independent SBI cross-verification agrees 240/240 within near-hit tolerance."

## Slide 4 (0:56 – 1:16) | Task 1: Orthogonal Parameter Control & IPT vs CT-QMC Bias
- **Visual:** `report/slides/slide_04.png` — Figure 3: Sub-pixel ridge extraction showing near-orthogonal control of $w_0/w_1$ and $\varepsilon$, quantified IPT-vs-CT-QMC solver bias, and heterostrain comparison.
- **Narration (~50 words):**
  > "In Task 1, sub-pixel ridge extraction across all 86 IPT models reveals near-orthogonal parameter control: $w_0/w_1$ uniquely governs the charge-neutrality pseudogap depth ($r = -0.94$), while $\varepsilon$ sets the Hubbard energy scale ($r = -0.95$). Comparing against CT-QMC reveals a systematic solver bias: IPT yields 1.69× wider Hubbard gaps and 45% narrower pinned windows, shifting inferred $\varepsilon$ by $+3.20$."

## Slide 5 (1:16 – 1:38) | Task 3: Blind Real-Experiment Calibration (7 Published Datasets)
- **Visual:** `report/slides/slide_05.png` — Figures 4 & 5: Blind $\hat{\theta}$ parity against reported `twist_angle_deg`, QMC-debiased $(\theta, \varepsilon)$ clustering of Wong 2020 & Oh 2021, CT-QMC strain selection, Zhang 2026 $\Delta\mu(\nu)$ sawtooth ($r=0.85$), and Xiao 2026 QTM momentum filtering.
- **Narration (~60 words):**
  > "Applying our blind inverter to all seven published experimental datasets—without peeking at reported twist angles—recovers Wong 2020 within $0.002^\circ\text{--}0.012^\circ$ and places QMC-debiased $\varepsilon_{\text{eff}}$ cleanly in the hBN window ($4.5\text{--}6.0$). Direct CT-QMC phase selection favors $0.15\%$ heterostrain on 5 of 6 STM panels, half-side fits uncover consistent electron–hole asymmetry across Wong and Oh, and detrended Zhang 2026 chemical-potential sawtooths match blind IPT at $r = 0.85$."

## Slide 6 (1:38 – 1:56) | Stretch Goal: Off-Grid `tbg-ipt` DMFT & Outlook
- **Visual:** `report/slides/slide_06.png` — Figure 6: Three newly computed off-grid $\theta = 1.05^\circ$ DMFT cascades ($T = 5.8\text{ K}$, $+H_{U_2}$, and Lorenzo Crippa's `lmf` mean field) with quantitative comparison against CT-QMC and Wong 2020.
- **Narration (~45 words):**
  > "Finally, we ran three new off-grid `tbg-ipt` DMFT calculations at exact magic angle $\theta = 1.05^\circ$: lowering temperature to $5.8\text{ K}$, adding the $H_{U_2}$ Hartree term, and switching to Crippa's CT-QMC mean field—disentangling impurity-solver bias from mean-field decoupling and pinpointing heterostrain and particle-hole asymmetry as the key physics for next-generation cascade libraries."
