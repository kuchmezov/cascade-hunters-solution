# Video script (~2.5 min)

Slides: `report/video/build/slide_XX.png`; built by `scripts/18_build_video.py`.

**Slide 1.** Cascade Hunters. For the scored pseudo-experiments, we invert the STM measurement model exactly. For real samples, we first measure the bias of the fast IPT solver against CT-QMC, and only then read the samples.

**Slide 2.** In magic-angle graphene, tunnelling spectra jump and reset at every integer filling. This is a cascade. The organisers simulated eighty-six cascades with DMFT, varying the twist angle, the dielectric screening epsilon, and the tunnelling ratio. Which simulation matches a real microscope measurement?

**Slide 3.** Instead of training a black box, we invert the published measurement model directly. Theory is particle-hole symmetric, so the asymmetry of a measured map reveals the gate and bias distortions, completely model-free. Next, all eighty-six cascades are screened with setpoint scale and background eliminated in closed form, and the leading candidates are refined by profile likelihood.

**Slide 4.** Every validation item is identified exactly: sixty of sixty on the official scorer, three hundred sixty of three hundred sixty on fresh data, and sixty of sixty at three-times out-of-distribution distortion. On all two hundred forty hidden test items, the winner beats the runner-up by at least two point three five times, matching an independent SBI classifier on every item.

**Slide 5.** For real data, identical code measures four features on theory and experiment: the reset after each integer, the pinned window, the Hubbard branch, and the charge-neutrality gap. At the reference point, IPT nearly doubles both energy scales relative to CT-QMC: fifty-five versus twenty-eight meV on the gap, forty-six versus twenty-six on the branch. And every sample resets later than any solver.

**Slide 6.** Raw IPT is rejected on four of five testable maps; calibrated to CT-QMC, none is rejected, and held-out energies are predicted on all six. Wong twenty-twenty and Oh twenty-twenty-one agree within zero point seven sigma, p equals zero point five five, at epsilon around four.

**Slide 7.** At zero field, theta is practically unidentifiable: fed noiseless CT-QMC at one point zero five degrees, our exact inverter lands on the grid edge, because the solver error is as large as the whole theta signal. A magnetic field restores a geometric handle: the Streda spacing in Yu's data returns both twist angles to about one percent. At nine tesla only the charge-neutrality gap shrinks, a field effect beyond the zero-field model.

**Slide 8.** For the stretch goal, we ran three new full solver cascades. Putting Crippa's CT-QMC mean field inside IPT changes nothing, and cooling to five point eight Kelvin trims energies by only eleven percent: the factor of two comes from the IPT impurity solver itself. At Oh's one point one three degrees the cascade shrinks, confirming strong coupling.

**Slide 9.** Every number, figure and cascade is reproducible on a laptop CPU with nineteen automated tests and a command-line tool. Thank you.
