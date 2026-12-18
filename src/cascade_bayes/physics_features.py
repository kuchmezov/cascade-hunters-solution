"""Physical cascade feature extraction and CT-QMC reference loaders for Task 1 (Compare) and Task 3 (Explore).

Extracts physically meaningful observables from any spectral map M(E, nu):
  - Sub-pixel parabolic ridge trajectory E_ridge(nu)
  - Pinned-at-E_F windows (widths per filling sector, total pinned fraction)
  - Cascade reset positions nu_reset and offsets delta_nu from integer fillings
  - Hubbard splitting at CNP (nu ~ 0) and branch energies after resets
  - Peak sharpness / FWHM at E_F (quasiparticle coherence proxy)
  - Particle-hole asymmetry metrics (comparing nu > 0 vs nu < 0)
  - Chemical potential mu(nu) & inverse compressibility dmu/dnu sawtooth descriptors
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


def subpixel_ridge(
    M: np.ndarray,
    E: np.ndarray,
    emax: float = 60.0,
    smooth_mev: float = 1.2,
    interior_only: bool = True,
    detrend_bg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (E_ridge, peak_height) per filling column with parabolic sub-pixel peak refinement.

    When `interior_only=True`, prefers true interior local maxima (Ms[k] >= Ms[k-1] and Ms[k] >= Ms[k+1])
    so rising WKB tunneling / remote-band tails at |E| -> emax do not mask the flat-band cascade peaks.
    When `detrend_bg=True`, divides by a smooth gate-averaged bias baseline before peak finding.
    """
    E = np.asarray(E, dtype=np.float64)
    sel = np.abs(E) <= emax + 1e-9
    Es = E[sel]
    diffs = np.abs(np.diff(Es))
    pos_diffs = diffs[diffs > 1e-9]
    dE = float(np.median(pos_diffs)) if len(pos_diffs) else 1.0
    Ms = np.asarray(M, dtype=np.float64)[sel]
    Ms = np.clip(Ms, 0.0, None)
    if smooth_mev > 0 and dE > 1e-6:
        Ms = gaussian_filter1d(Ms, min(200.0, max(smooth_mev / dE, 1e-3)), axis=0)
    if detrend_bg and Ms.shape[0] > 10:
        # Smooth bias-only envelope across all fillings (removes WKB barrier / remote band rise)
        env = np.nanpercentile(Ms, 35, axis=1)
        env = gaussian_filter1d(env, max(12.0 / max(dE, 0.2), 2.0))
        env = np.maximum(env, 0.15 * float(np.nanmedian(env)) + 1e-12)
        Ms_search = Ms / env[:, None]
    else:
        Ms_search = Ms

    n_e, n_g = Ms_search.shape
    ridge = np.empty(n_g, dtype=np.float64)
    val = np.empty(n_g, dtype=np.float64)
    for j in range(n_g):
        col = Ms_search[:, j]
        k = -1
        if interior_only and n_e >= 5:
            # Find interior local maxima strictly inside [2, n_e - 3]
            is_max = (col[1:-1] >= col[:-2]) & (col[1:-1] >= col[2:])
            cand = np.where(is_max)[0] + 1
            cand = cand[(cand >= 2) & (cand <= n_e - 3)]
            if len(cand) > 0:
                k = int(cand[np.argmax(col[cand])])
        if k < 0:
            k = int(np.argmax(col))
        if 0 < k < n_e - 1:
            y0, y1, y2 = col[k - 1], col[k], col[k + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            else:
                delta = 0.0
            ridge[j] = Es[k] + delta * (Es[1] - Es[0])
            val[j] = Ms[k, j]
        else:
            ridge[j] = Es[k]
            val[j] = Ms[k, j]
    return ridge, val


def hubbard_cnp_splitting(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    emax: float = 50.0,
    smooth_mev: float = 1.5,
    interior_only: bool = True,
) -> dict:
    """Measure lower/upper Hubbard peak positions near charge neutrality (|nu| <= 0.15)."""
    E = np.asarray(E, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    cnp_cols = np.abs(nu) <= 0.15
    if not np.any(cnp_cols):
        cnp_cols = np.arange(len(nu)) == int(np.argmin(np.abs(nu)))
    prof = np.nanmean(np.asarray(M, dtype=np.float64)[:, cnp_cols], axis=1)
    diffs = np.abs(np.diff(E))
    pos_diffs = diffs[diffs > 1e-9]
    dE = float(np.median(pos_diffs)) if len(pos_diffs) else 1.0
    prof_s = gaussian_filter1d(np.clip(prof, 0.0, None), min(200.0, max(smooth_mev / dE, 1e-3)))

    def _find_side_peak(lo, hi):
        mask = (E >= lo) & (E <= hi)
        if np.sum(mask) < 3:
            return float("nan"), float("nan")
        idx_m = np.where(mask)[0]
        sub = prof_s[idx_m]
        if interior_only and len(sub) >= 3:
            lm = (sub[1:-1] >= sub[:-2]) & (sub[1:-1] >= sub[2:])
            c = np.where(lm)[0] + 1
            if len(c) > 0:
                best = idx_m[c[np.argmax(sub[c])]]
                return float(E[best]), float(prof_s[best])
        best = idx_m[np.argmax(sub)]
        return float(E[best]), float(prof_s[best])

    e_lhb, p_lhb = _find_side_peak(-emax, -2.0)
    e_uhb, p_uhb = _find_side_peak(2.0, emax)
    z_idx = int(np.argmin(np.abs(E)))
    p_peak = 0.5 * (p_lhb + p_uhb) if (np.isfinite(p_lhb) and np.isfinite(p_uhb)) else 1.0
    dip_ratio = float(prof_s[z_idx] / (p_peak + 1e-12))
    return dict(E_LHB_meV=e_lhb, E_UHB_meV=e_uhb, hubbard_gap_meV=e_uhb - e_lhb, cnp_dip_ratio=dip_ratio)


def extract_cascade_features(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    emax: float = 55.0,
    pin_tol: float = 4.5,
    jump_mev: float = 8.0,
    smooth_mev: float = 1.5,
    detrend_bg: bool = False,
) -> dict:
    """Extract comprehensive physical cascade descriptors from spectral map M(E, nu)."""
    E = np.asarray(E, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)

    # Sort nu ascending and E ascending
    if E[0] > E[-1]:
        E = E[::-1]
        M = M[::-1, :]
    if nu[0] > nu[-1]:
        nu = nu[::-1]
        M = M[:, ::-1]

    # Restrict to |nu| <= 4.05
    nu_sel = (nu >= -4.05) & (nu <= 4.05)
    nu = nu[nu_sel]
    M = M[:, nu_sel]

    # Normalize each column to unit mean over |E| <= emax
    esel = np.abs(E) <= emax + 1e-9
    pos = np.clip(M[esel], 0.0, None)
    cs = np.nanmean(pos, axis=0)
    cs = np.where(cs > 1e-12, cs, 1.0)
    Mn = M / cs[None, :]

    ridge, peak_h = subpixel_ridge(Mn, E, emax=emax, smooth_mev=smooth_mev, interior_only=True, detrend_bg=detrend_bg)
    pin_mask = np.abs(ridge) <= pin_tol

    # Contiguous pinned intervals
    windows = []
    start = None
    prev = None
    for m, n in zip(pin_mask, nu):
        if m and start is None:
            start = float(n)
        if not m and start is not None:
            windows.append((start, float(prev)))
            start = None
        prev = float(n)
    if start is not None:
        windows.append((start, float(prev)))

    # Resets: jumps in ridge > jump_mev
    dr = np.diff(ridge)
    r_idx = np.where(np.abs(dr) > jump_mev)[0]
    resets = [0.5 * float(nu[i] + nu[i + 1]) for i in r_idx]
    reset_jumps = [float(abs(dr[i])) for i in r_idx]

    # Per-sector pinned width & dominant reset position in each integer sector k in {-3,-2,-1,0,1,2,3}
    sector_pin_widths = {}
    sector_resets = {}
    sector_branch_e = {}
    dnu = np.gradient(nu) if len(nu) > 1 else np.ones_like(nu)
    for k in (-3, -2, -1, 0, 1, 2, 3):
        in_sec = (nu >= k) & (nu < k + 1)
        if np.any(in_sec):
            sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"] = float(np.sum(dnu[in_sec & pin_mask]))
            # Max |ridge| after reset inside sector (upper/lower branch energy scale)
            sector_branch_e[f"branch_e_{k:+d}_{k+1:+d}"] = float(np.percentile(np.abs(ridge[in_sec]), 90))
        else:
            sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"] = float("nan")
            sector_branch_e[f"branch_e_{k:+d}_{k+1:+d}"] = float("nan")

    # Match resets nearest to integer targets -3,-2,-1,+1,+2,+3 within +-0.55
    for target_int in (-3, -2, -1, 1, 2, 3):
        cands = [(r, jmp) for r, jmp in zip(resets, reset_jumps) if abs(r - target_int) <= 0.55]
        if cands:
            # Pick strongest jump near integer
            best_r = max(cands, key=lambda t: t[1])[0]
            sector_resets[f"reset_{target_int:+d}"] = float(best_r)
        else:
            sector_resets[f"reset_{target_int:+d}"] = float("nan")

    # Positive-side averages (nu > 0) and negative-side averages (nu < 0)
    pos_sec = [sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"] for k in (0, 1, 2) if np.isfinite(sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"])]
    neg_sec = [sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"] for k in (-3, -2, -1) if np.isfinite(sector_pin_widths[f"pin_w_{k:+d}_{k+1:+d}"])]
    pos_offsets = [sector_resets[f"reset_{k:+d}"] - k for k in (1, 2, 3) if np.isfinite(sector_resets[f"reset_{k:+d}"])]
    neg_offsets = [-(sector_resets[f"reset_{k:+d}"] - k) for k in (-1, -2, -3) if np.isfinite(sector_resets[f"reset_{k:+d}"])]

    cnp = hubbard_cnp_splitting(Mn, E, nu, emax=min(70.0, float(np.max(np.abs(E)))), smooth_mev=smooth_mev)

    # Particle-hole asymmetry metric (if both sides present)
    ph_asym_pin = float(np.mean(pos_sec) - np.mean(neg_sec)) if (pos_sec and neg_sec) else float("nan")
    # Spectral energy spread (weighted RMS energy of spectral weight within |E| <= emax)
    W_pos = np.clip(Mn[esel], 0.0, None)
    e_rms = float(np.sqrt(np.sum((E[esel, None] ** 2) * W_pos) / (np.sum(W_pos) + 1e-12)))

    out = dict(
        pinned_fraction=float(np.mean(pin_mask)),
        n_windows=len(windows),
        n_resets=len(resets),
        mean_pin_width_pos=float(np.mean(pos_sec)) if pos_sec else float("nan"),
        mean_pin_width_neg=float(np.mean(neg_sec)) if neg_sec else float("nan"),
        ph_asym_pin_width=ph_asym_pin,
        mean_reset_offset_pos=float(np.mean(pos_offsets)) if pos_offsets else float("nan"),
        mean_reset_offset_neg=float(np.mean(neg_offsets)) if neg_offsets else float("nan"),
        mean_branch_energy_meV=float(np.nanmean(list(sector_branch_e.values()))),
        spectral_e_rms_meV=e_rms,
        mean_pinned_peak_height=float(np.mean(peak_h[pin_mask])) if np.any(pin_mask) else float("nan"),
        **cnp,
        **sector_pin_widths,
        **sector_resets,
        **sector_branch_e,
    )
    out["_ridge"] = ridge
    out["_nu"] = nu
    out["_windows"] = windows
    out["_resets"] = resets
    return out


def _load_three_col_qmc(path: Path, occ_offset: float = 12.0) -> dict:
    """Parse Lorenzo Crippa's 3-column QMC files: (occupation, omega_meV, A)."""
    data = np.loadtxt(path)
    occ = np.round(data[:, 0], 6)
    w = np.round(data[:, 1], 6)
    A = data[:, 2]
    nu_vals = np.unique(occ) - occ_offset
    w_vals = np.unique(w)
    # Reshape carefully via index lookup (handles any ordering)
    n_nu, n_w = len(nu_vals), len(w_vals)
    M = np.full((n_w, n_nu), np.nan, dtype=np.float64)
    nu_idx = np.searchsorted(np.unique(occ), occ)
    w_idx = np.searchsorted(w_vals, w)
    M[w_idx, nu_idx] = A
    return dict(w=w_vals, nu=nu_vals, A=M)


def load_qmc_reference(data_dir: Path) -> dict[str, dict]:
    """Load key CT-QMC reference cascades from theory/qmc/."""
    qdir = data_dir / "theory" / "qmc"
    out = {}

    # cascade_plot_1: 8-band model, 5.8 K (non-uniform w grid with duplicate points -> resample uniformly)
    cp1 = qdir / "cascade_plot_1"
    if (cp1 / "cascades_full.dat").exists():
        w1 = np.loadtxt(cp1 / "w.dat")
        nu1 = np.loadtxt(cp1 / "nu.dat")
        A1 = np.loadtxt(cp1 / "cascades_full.dat")
        if A1.shape == (len(nu1), len(w1)):
            A1 = A1.T
        # Deduplicate w1 and interpolate onto uniform 0.5 meV grid
        w1_u, uidx = np.unique(w1, return_index=True)
        A1_u = A1[uidx]
        w_unif = np.arange(-120.0, 120.01, 0.5)
        A1_reg = np.column_stack([np.interp(w_unif, w1_u, A1_u[:, j]) for j in range(A1_u.shape[1])])
        out["qmc_8band_5p8K"] = dict(w=w_unif, nu=nu1, A=A1_reg, label="CT-QMC 8-band (5.8K, strain 0)")

    # cascade_plot_5: ordered K-IVC / K-IVC+VP (5.8K, nu in [-2.55, 0], mirror to +2.55)
    if (qdir / "cascade_plot_5" / "A_tot.csv").exists():
        data5 = np.loadtxt(qdir / "cascade_plot_5" / "A_tot.csv", delimiter=",", skiprows=1)
        nu5 = np.unique(np.round(data5[:, 0], 6))
        w5 = np.unique(np.round(data5[:, 1], 6))
        M5 = np.full((len(w5), len(nu5)), np.nan, dtype=np.float64)
        ni = np.searchsorted(nu5, np.round(data5[:, 0], 6))
        wi = np.searchsorted(w5, np.round(data5[:, 1], 6))
        M5[wi, ni] = data5[:, 2]
        neg = nu5 < -1e-9
        nu5_full = np.concatenate([nu5, -nu5[neg][::-1]])
        M5_full = np.concatenate([M5, M5[::-1, neg][:, ::-1]], axis=1)
        out["qmc_thf_ordered_5p8K"] = dict(w=w5, nu=nu5_full, A=M5_full, label="CT-QMC THF Ordered K-IVC (5.8K)")

    # cascade_plot_2: THF model, 0% strain, 11.6 K (direct match to IPT!)
    if (qdir / "cascade_plot_2" / "aw_tot.dat").exists():
        d = _load_three_col_qmc(qdir / "cascade_plot_2" / "aw_tot.dat")
        d["label"] = "CT-QMC THF (11.6K, strain 0%)"
        out["qmc_thf_11p6K"] = d

    # cascade_plot_3: THF model, 0.15% strain relaxed, 11.6 K
    if (qdir / "cascade_plot_3" / "aw_tot.dat").exists():
        d = _load_three_col_qmc(qdir / "cascade_plot_3" / "aw_tot.dat")
        d["label"] = "CT-QMC THF (11.6K, strain 0.15%)"
        out["qmc_thf_strain_11p6K"] = d

    # cascade_plot_4: Gamma and K momentum-resolved, 0.15% strain, 11.6 K
    if (qdir / "cascade_plot_4" / "aw_tot_G.dat").exists():
        dG = _load_three_col_qmc(qdir / "cascade_plot_4" / "aw_tot_G.dat")
        dG["label"] = "CT-QMC THF Gamma (11.6K, strain 0.15%)"
        out["qmc_thf_Gamma"] = dG
    if (qdir / "cascade_plot_4" / "aw_tot_K.dat").exists():
        dK = _load_three_col_qmc(qdir / "cascade_plot_4" / "aw_tot_K.dat")
        dK["label"] = "CT-QMC THF K (11.6K, strain 0.15%)"
        out["qmc_thf_K"] = dK

    # cascade_plot_6: THF 46.4 K
    if (qdir / "cascade_plot_6" / "Aw_tot.dat").exists():
        d6 = _load_three_col_qmc(qdir / "cascade_plot_6" / "Aw_tot.dat")
        d6["label"] = "CT-QMC THF (46.4K, strain 0%)"
        out["qmc_thf_46p4K"] = d6

    return out
