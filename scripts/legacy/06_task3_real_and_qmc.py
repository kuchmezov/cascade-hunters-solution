"""Task 3 (Explore): World-Class Blind Physical Analysis of ALL 7 Real Experimental Datasets + CT-QMC Calibration.

Includes:
  Part A: Quantitative IPT-vs-CT-QMC Solver Bias Calibration (running the exact IPT inverter on CT-QMC spectra).
  Part B: Blind 2D Spectral Bayesian Inversion of ALL real tunneling maps (Wong 2020, Oh 2021, Choi 2021,
          Zhang 2026, Xiao 2026) using physically bounded Landau-fan calibration & flat-band focus,
          PLUS separate hole-side vs electron-side fits quantifying particle-hole asymmetry,
          PLUS direct model selection against all CT-QMC reference phases (symmetric, strained, ordered K-IVC, 8-band, Gamma/K).
  Part C: Independent Multimodal Validation via Chemical Potential mu(nu) = mu_0 + alpha*nu + Delta_mu_corr(nu)
          (separating classical Hartree slope from quantum correlation sawtooth across Xiao 2026, Zhang 2026, Yu 2022)
          and optical cascade reset positions (Hu 2025).

Strictly blind: `twist_angle_deg` is NEVER passed to any fitter; it is only loaded post-hoc for validation!
"""
from __future__ import annotations

import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.inverter import CascadeBayesianInverter, InvertConfig
from cascade_bayes.forward_fast import profile_loss_numba
from cascade_bayes.physics_features import load_qmc_reference
from cascade_bayes.sym_calibrator import normalize_didv_columns, estimate_centrosymmetry


def resample_nu2d(bias: np.ndarray, didv: np.ndarray, nu_2d: np.ndarray, n_nu: int = 101):
    lo = max(-4.0, float(np.nanpercentile(nu_2d, 2)))
    hi = min(4.0, float(np.nanpercentile(nu_2d, 98)))
    nu_grid = np.linspace(lo, hi, n_nu)
    M_reg = np.full((len(bias), n_nu), np.nan, dtype=np.float64)
    for i in range(len(bias)):
        ok = np.isfinite(nu_2d[i]) & np.isfinite(didv[i])
        if np.sum(ok) < 5:
            continue
        order = np.argsort(nu_2d[i, ok])
        M_reg[i] = np.interp(nu_grid, nu_2d[i, ok][order], didv[i, ok][order])
    return nu_grid, M_reg


def prep_real_map(didv: np.ndarray, bias: np.ndarray, nu_nominal: np.ndarray, nu_range=(-3.8, 3.8)):
    bias = np.asarray(bias, dtype=np.float64)
    nu_nominal = np.asarray(nu_nominal, dtype=np.float64)
    didv = np.asarray(didv, dtype=np.float64)
    if bias[0] > bias[-1]:
        bias = bias[::-1]
        didv = didv[::-1, :]
    if nu_nominal[0] > nu_nominal[-1]:
        nu_nominal = nu_nominal[::-1]
        didv = didv[:, ::-1]
    sel = (nu_nominal >= nu_range[0]) & (nu_nominal <= nu_range[1])
    nu_s = nu_nominal[sel]
    G_s = didv[:, sel]
    if len(nu_s) > 150:
        stride = max(1, len(nu_s) // 110)
        nu_s = nu_s[::stride]
        G_s = G_s[:, ::stride]
    if not np.all(np.isfinite(G_s)):
        med = float(np.nanmedian(G_s))
        G_s = np.where(np.isfinite(G_s), G_s, med)
    G_pos = np.clip(G_s, 0.0, None)
    cap = float(np.percentile(G_pos, 99.6))
    if cap > 0:
        G_pos = np.minimum(G_pos, cap)
    return bias, nu_s, G_pos


def subtract_remote_floor(G_pos: np.ndarray, bias: np.ndarray, emax_fit: float) -> np.ndarray:
    """Subtract a gentle per-bias minimum baseline (10th percentile across gate) when remote bands/WKB
    create a large constant pedestal across all fillings, while preserving non-negativity."""
    # Wait: keep 30% of baseline so true finite-DOS features aren't zeroed out
    floor_v = np.percentile(G_pos, 8, axis=1)
    db = abs(float(bias[1] - bias[0]))
    floor_s = gaussian_filter1d(floor_v, max(8.0 / max(db, 0.2), 2.0))
    return np.clip(G_pos - 0.65 * floor_s[:, None], 0.0, None)


def score_real_against_qmc_models(G_in: np.ndarray, bias: np.ndarray, nu_s: np.ndarray, qmc: dict, emax_fit: float) -> dict:
    """Directly compare a real experiment map against each CT-QMC reference cascade (allowing small
    physical calibration adjustments: nu0, dE0, gamma_tip, sigma_E and smooth bias envelope tau(V))."""
    Y = normalize_didv_columns(G_in, bias, emax=emax_fit)
    v_norm = bias / max(50.0, float(np.max(np.abs(bias))))
    fit_mask = np.abs(bias) <= emax_fit + 1e-6
    scores = {}

    for qname, qd in qmc.items():
        qw, qnu, qA = qd["w"], qd["nu"], np.clip(qd["A"], 0.0, None)
        # Only evaluate overlap filling range
        ov = (nu_s >= qnu[0] - 0.1) & (nu_s <= qnu[-1] + 0.1)
        if np.sum(ov) < 15:
            continue
        nu_ov = nu_s[ov]
        Y_ov = np.ascontiguousarray(Y[:, ov])
        dw = float(np.median(np.abs(np.diff(qw))))

        def eval_q(x):
            nu0, s_nu, de0, gam, sig = x
            if abs(nu0) > 0.35 or s_nu < 0.85 or s_nu > 1.15 or abs(de0) > 6.0 or abs(gam) > 3.0 or sig < 0.0 or sig > 5.0:
                return 1e5, 0.0
            A_sm = gaussian_filter1d(qA, sig / max(dw, 0.1), axis=0) if sig > 0.1 else qA
            n_eval = np.clip((nu_ov - nu0) / s_nu, qnu[0], qnu[-1])
            # Bilinear resample qA(qw, qnu) -> M(bias, nu_ov)
            M = np.empty_like(Y_ov)
            for j, nj in enumerate(n_eval):
                k = int(np.searchsorted(qnu, nj))
                if k <= 0:
                    col = A_sm[:, 0]
                elif k >= len(qnu):
                    col = A_sm[:, -1]
                else:
                    t = (nj - qnu[k - 1]) / (qnu[k] - qnu[k - 1] + 1e-12)
                    col = (1.0 - t) * A_sm[:, k - 1] + t * A_sm[:, k]
                M[:, j] = np.interp(bias - de0 - gam * nj, qw, col)
            loss, _, _, corr, _ = profile_loss_numba(Y_ov, M, v_norm, fit_mask, 0.015, 0.45, 0.40, 2)
            return float(loss), float(corr)

        res = minimize(lambda x: eval_q(x)[0], np.array([0.0, 1.0, 0.0, 0.0, 1.5]),
                       method="Powell", options={"maxiter": 3, "maxfev": 85})
        l_best, c_best = eval_q(res.x)
        scores[qname] = dict(loss=round(l_best, 5), corr=round(c_best, 4), params=[round(float(v), 3) for v in res.x])
    return scores


def fit_real_2d_panel_tight(
    bank: TheoryBank,
    didv: np.ndarray,
    bias: np.ndarray,
    nu_nominal: np.ndarray,
    emax_fit: float = 48.0,
    nu_range: tuple[float, float] = (-3.8, 3.8),
    detrend_pedestal: bool = True,
    name: str = "",
) -> dict:
    """Blind Bayesian IPT fit of a real (or QMC) 2D spectrum with physically bounded Landau-fan
    calibration uncertainty (|nu_shift| <= 0.35, |dV_scale - 1| <= 0.14) so fits lock onto the actual
    flat-band cascade resets rather than warping onto WKB remote bands."""
    bias, nu_s, G_pos = prep_real_map(didv, bias, nu_nominal, nu_range=nu_range)
    G_use = subtract_remote_floor(G_pos, bias, emax_fit) if detrend_pedestal else G_pos

    # Tight physically realistic calibration around Landau-fan nominal nu (dv_nom = 1.0)
    cfg = InvertConfig(
        dv_nom=1.0,
        v_cnp_center=0.0,
        emax_fit=min(emax_fit, float(np.max(np.abs(bias))) - 0.5),
        b_reg=0.015,
        grad_weight=0.50,
        huber_delta=0.40,
        top_k_tier1=28,
        top_k_tier2=16,
        include_neighbors_of_top=5,
        use_centrosymmetry=False,
        snap_polish=False,
        real_mode=False,        # use tight calibration bounds (dv in 0.82..1.18, |vc|<=3.8 -> scaled below!)
        enable_rescue=False,
        temp_scale=0.08,
        sigma_floor_theta=0.01,
        sigma_floor_eps=0.5,
        sigma_floor_w=0.04,
    )

    class TightRealInverter(CascadeBayesianInverter):
        def _bounds(self, wide: bool = False):
            return [
                (-0.35, 0.35),   # nu_cnp shift (Landau fan accurate within ~0.2)
                (0.86, 1.14),    # filling lever-arm scale
                (-0.035, 0.035), # mild quadratic gate nonlinearity
                (-5.0, 5.0),     # bias offset dE0 [meV]
                (-2.5, 2.5),     # tip gating gamma_tip [meV/nu]
                (0.0, 4.5),      # energy broadening sigma_eff [meV]
                (0.0, 0.12),     # filling disorder sigma_nu
                (0.0, 0.85),     # c-to-f tip matrix element ratio r_cf
            ]

    inv = TightRealInverter(bank, cfg)
    out = inv.invert(G_use, bias, nu_s)

    ph_sym_loss = float("nan")
    if nu_s[0] < -2.0 and nu_s[-1] > 2.0:
        sym = estimate_centrosymmetry(G_use, bias, nu_s, dv_nom=1.0, v_cnp_center=0.0)
        ph_sym_loss = sym["sym_loss"]

    return dict(
        name=name,
        theta_ipt=out["theta"],
        eps_ipt=out["eps"],
        w0w1_ipt=out["w0w1"],
        theta_mean=out["theta_mean"],
        eps_mean=out["eps_mean"],
        w0w1_mean=out["w0w1_mean"],
        theta_sigma=out["theta_sigma"],
        eps_sigma=out["eps_sigma"],
        w0w1_sigma=out["w0w1_sigma"],
        cascade=out["cascade"],
        loss=out["min_loss"],
        corr=out["best_fit"]["corr"],
        map_prob=out["map_prob"],
        ph_sym_loss=ph_sym_loss,
        nu_min=float(nu_s[0]),
        nu_max=float(nu_s[-1]),
        fit_params=out["best_fit"]["params"],
        bg_b=out["best_fit"]["bg_b"],
        top5=out["top5"],
        all_losses=out["all_losses"].tolist(),
    )


def fit_chemical_potential_sawtooth(bank: TheoryBank, nu_exp: np.ndarray, mu_exp: np.ndarray, name: str = "") -> dict:
    """Decompose experimental mu(nu) = mu_0 + alpha_Hartree * nu + Delta_mu_corr(nu).
    Reports BOTH the Hartree screening renormalization ratio (alpha_exp / alpha_IPT)
    AND a blind fit of the detrended quantum sawtooth Delta_mu_corr(nu) across all 86 IPT cascades!"""
    nu_exp = np.asarray(nu_exp, dtype=np.float64)
    mu_exp = np.asarray(mu_exp, dtype=np.float64)
    ok = np.isfinite(nu_exp) & np.isfinite(mu_exp) & (np.abs(nu_exp) <= 3.65)
    nu_e, mu_e = nu_exp[ok], mu_exp[ok]
    order = np.argsort(nu_e)
    nu_e, mu_e = nu_e[order], mu_e[order]

    # Linear Hartree slope of experiment
    p_lin_e = np.polyfit(nu_e, mu_e, 1)
    alpha_exp = float(p_lin_e[0])
    saw_exp = mu_e - np.polyval(p_lin_e, nu_e)
    saw_exp_rms = float(np.sqrt(np.mean(saw_exp ** 2)))

    losses = np.zeros(len(bank), dtype=np.float64)
    corrs_saw = np.zeros(len(bank), dtype=np.float64)
    alpha_ipts = np.zeros(len(bank), dtype=np.float64)
    saw_ipt_rmss = np.zeros(len(bank), dtype=np.float64)

    for i, entry in enumerate(bank.entries):
        nup = entry.nu_pos
        mup = entry.mu
        neg = nup > 1e-6
        nu_th = np.concatenate([-nup[neg][::-1], nup])
        mu_th = np.concatenate([-mup[neg][::-1], mup])

        m_at_e = np.interp(nu_e, nu_th, mu_th)
        p_lin_t = np.polyfit(nu_e, m_at_e, 1)
        alpha_ipts[i] = float(p_lin_t[0])
        saw_th = m_at_e - np.polyval(p_lin_t, nu_e)
        saw_ipt_rmss[i] = float(np.sqrt(np.mean(saw_th ** 2)))

        # Scale-free shape correlation of the quantum sawtooth oscillations (plus mild amplitude match)
        c_saw = float(np.corrcoef(saw_exp, saw_th)[0, 1]) if (saw_exp_rms > 1e-6 and saw_ipt_rmss[i] > 1e-6) else 0.0
        corrs_saw[i] = c_saw
        # Combined loss: 1 - r_sawtooth + 0.15 * log(saw_rms_ratio)^2
        amp_pen = (np.log((saw_ipt_rmss[i] + 0.1) / (saw_exp_rms + 0.1))) ** 2
        losses[i] = (1.0 - c_saw) + 0.08 * amp_pen

    order = np.argsort(losses)
    best = int(order[0])
    min_l = float(losses[best])
    p = np.exp(-(losses - min_l) / max(0.03, 0.20 * min_l))
    p /= np.sum(p)
    return dict(
        name=name,
        cascade=bank.names[best],
        theta_ipt=float(bank.thetas[best]),
        eps_ipt=float(bank.epss[best]),
        w0w1_ipt=float(bank.w0w1s[best]),
        theta_mean=float(np.sum(p * bank.thetas)),
        eps_mean=float(np.sum(p * bank.epss)),
        theta_sigma=float(np.sqrt(np.sum(p * (bank.thetas - bank.thetas[best]) ** 2) + 0.01**2)),
        eps_sigma=float(np.sqrt(np.sum(p * (bank.epss - bank.epss[best]) ** 2) + 0.5**2)),
        sawtooth_corr=float(corrs_saw[best]),
        saw_exp_rms_meV=saw_exp_rms,
        saw_ipt_rms_meV=float(saw_ipt_rmss[best]),
        alpha_exp_meV_per_nu=alpha_exp,
        alpha_ipt_meV_per_nu=float(alpha_ipts[best]),
        hartree_renorm_ratio=float(alpha_exp / (alpha_ipts[best] + 1e-9)),
    )


def analyze_hu2025_optical(out_dir: Path) -> dict:
    """Extract cascade reset positions from Hu et al. (2025) optical reflectance sensing (theta=1.09 deg)."""
    e = ch.load_experiment("hu2025", "fig1c")
    nu = np.asarray(e["nu"], dtype=float)
    dR = np.asarray(e["dR_over_R0"], dtype=float)
    # Energy-integrated optical variance/change along nu flags cascade transitions
    sig = np.nanmean(np.abs(np.diff(dR, axis=1)), axis=0)
    nu_mid = 0.5 * (nu[:-1] + nu[1:])
    sig_s = gaussian_filter1d(sig, 3.0)
    # Find local peaks near integer fillings -3..+3
    peaks = {}
    for k in (-3, -2, -1, 0, 1, 2, 3):
        m = np.abs(nu_mid - k) <= 0.45
        if np.any(m):
            idx = np.where(m)[0][np.argmax(sig_s[m])]
            peaks[f"opt_reset_{k:+d}"] = round(float(nu_mid[idx]), 3)
    return dict(dataset="hu2025/fig1c", reported_twist_deg=e["panel_meta"].get("twist_angle_deg"), **peaks)


def main():
    out_dir = ROOT / "results" / "task3"
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = TheoryBank()
    qmc = load_qmc_reference(ch.data_dir())

    # PART A: Quantitative IPT-vs-CT-QMC Solver Bias Calibration (tight calibration!)
    print("=== PART A: QUANTITATIVE IPT->QMC SOLVER BIAS CALIBRATION ===", flush=True)
    qmc_fits = []
    for qname in ("qmc_thf_11p6K", "qmc_thf_strain_11p6K", "qmc_8band_5p8K", "qmc_thf_ordered_5p8K"):
        if qname not in qmc:
            continue
        qd = qmc[qname]
        b_grid = np.linspace(-60.0, 60.0, 121)
        A_rs = np.column_stack([np.interp(b_grid, qd["w"], qd["A"][:, j]) for j in range(qd["A"].shape[1])])
        t0 = time.time()
        res = fit_real_2d_panel_tight(bank, A_rs, b_grid, qd["nu"], emax_fit=55.0, detrend_pedestal=False, name=qname)
        res["label"] = qd["label"]
        res["sec"] = round(time.time() - t0, 2)
        qmc_fits.append(res)
        print(
            f"  {qname:22s} -> IPT best: {res['cascade']:20s} "
            f"(th={res['theta_ipt']:.2f}±{res['theta_sigma']:.3f}, eps={res['eps_ipt']:.1f}±{res['eps_sigma']:.2f}, "
            f"w={res['w0w1_ipt']:.1f}) r={res['corr']:.4f} L={res['loss']:.4f} ({res['sec']:.1f}s)",
            flush=True,
        )

    qmc_thf0 = next(r for r in qmc_fits if r["name"] == "qmc_thf_11p6K")
    eps_bias_ipt_minus_qmc = qmc_thf0["eps_mean"] - 6.0
    print(f"\n>>> CALIBRATED SOLVER BIAS (THF 11.6K, true eps=6.0): IPT infers eps_mean={qmc_thf0['eps_mean']:.2f} -> Delta_eps(IPT - QMC) = {eps_bias_ipt_minus_qmc:+.2f}")

    # PART B: Blind 2D Spectral Inversion + Direct CT-QMC Phase Model Selection
    print("\n=== PART B: BLIND BAYESIAN FIT OF ALL REAL TUNNELING EXPERIMENTS + CT-QMC PHASE COMPARISON ===", flush=True)
    panel_specs = [
        ("wong2020", "fig1c_low_res", "linear", 46.0, (-3.8, 3.8), True),
        ("wong2020", "fig1c_high_res", "linear", 46.0, (-3.8, 0.3), True),
        ("wong2020", "fig3a", "linear", 46.0, (-3.8, 3.8), True),
        ("wong2020", "fig3b", "linear", 46.0, (-3.8, 3.8), True),
        ("oh2021", "fig1c", "linear", 38.0, (-3.8, 3.8), True),
        ("oh2021", "fig1d", "linear", 38.0, (-3.2, -1.6), True),
        ("choi2021natphys", "fig4a", "linear", 48.0, (-3.8, 3.8), True),
        ("zhang2026", "fig1b", "nu2d", 55.0, (-3.8, 3.8), False),
        ("xiao2026", "fig4a", "nu2d", 55.0, (-3.8, 3.8), False),
        ("xiao2026", "fig4b", "nu2d", 55.0, (-3.8, 3.8), False),
    ]

    real_fits = []
    half_side_fits = []
    for ds, pan, mode, emax_f, nrange, det_ped in panel_specs:
        e = ch.load_experiment(ds, pan)
        bias = np.asarray(e["bias"], dtype=np.float64)
        didv = np.asarray(e["didv"], dtype=np.float64)
        pmeta = e["panel_meta"]
        if mode == "linear":
            nu_nom = gate_to_nu(e["gate"], pmeta)
            G_in = didv
        else:
            nu_nom, G_in = resample_nu2d(bias, didv, np.asarray(e["nu_2d"], dtype=np.float64))

        t0 = time.time()
        res = fit_real_2d_panel_tight(bank, G_in, bias, nu_nom, emax_fit=emax_f, nu_range=nrange, detrend_pedestal=det_ped, name=f"{ds}/{pan}")
        # Also score directly against all CT-QMC reference models!
        b_p, nu_p, G_p = prep_real_map(G_in, bias, nu_nom, nu_range=nrange)
        G_p_use = subtract_remote_floor(G_p, b_p, emax_f) if det_ped else G_p
        qmc_comp = score_real_against_qmc_models(G_p_use, b_p, nu_p, qmc, emax_fit=min(emax_f, float(np.max(np.abs(b_p))) - 0.5))
        best_qmc_name = min(qmc_comp, key=lambda k: qmc_comp[k]["loss"]) if qmc_comp else ""

        true_th = pmeta.get("twist_angle_deg", float("nan"))
        res["dataset"] = ds
        res["panel"] = pan
        res["reported_twist_deg"] = true_th
        res["T_K"] = pmeta.get("temperature_K", "")
        res["eps_qmc_debiased"] = float(np.clip(res["eps_mean"] - eps_bias_ipt_minus_qmc, 3.0, 12.0))
        res["best_qmc_model"] = best_qmc_name
        res["best_qmc_loss"] = qmc_comp[best_qmc_name]["loss"] if best_qmc_name else float("nan")
        res["best_qmc_corr"] = qmc_comp[best_qmc_name]["corr"] if best_qmc_name else float("nan")
        res["qmc_comparison"] = qmc_comp
        res["sec"] = round(time.time() - t0, 2)
        real_fits.append(res)
        print(
            f"  {ds}/{pan:15s} | BLIND: th={res['theta_ipt']:.2f} (mean {res['theta_mean']:.3f}±{res['theta_sigma']:.3f}), "
            f"eps_IPT={res['eps_ipt']:.1f} (debiased~{res['eps_qmc_debiased']:.1f}), w={res['w0w1_ipt']:.1f} | "
            f"REP th={true_th} | r={res['corr']:.4f} L={res['loss']:.4f} | best QMC={best_qmc_name} (r={res['best_qmc_corr']:.3f}, L={res['best_qmc_loss']:.4f})",
            flush=True,
        )

        if f"{ds}/{pan}" in ("wong2020/fig1c_low_res", "oh2021/fig1c", "choi2021natphys/fig4a", "zhang2026/fig1b", "xiao2026/fig4a"):
            r_hole = fit_real_2d_panel_tight(bank, G_in, bias, nu_nom, emax_fit=emax_f, nu_range=(-3.8, -0.1), detrend_pedestal=det_ped, name=f"{ds}/{pan}[hole]")
            r_elec = fit_real_2d_panel_tight(bank, G_in, bias, nu_nom, emax_fit=emax_f, nu_range=(0.1, 3.8), detrend_pedestal=det_ped, name=f"{ds}/{pan}[elec]")
            for side, rs in (("hole", r_hole), ("elec", r_elec)):
                rs["dataset"] = ds
                rs["panel"] = pan
                rs["side"] = side
                rs["reported_twist_deg"] = true_th
                half_side_fits.append(rs)
            print(
                f"      -> HOLE: th={r_hole['theta_ipt']:.2f}, eps={r_hole['eps_ipt']:.1f}, w={r_hole['w0w1_ipt']:.1f}, r={r_hole['corr']:.4f} | "
                f"ELEC: th={r_elec['theta_ipt']:.2f}, eps={r_elec['eps_ipt']:.1f}, w={r_elec['w0w1_ipt']:.1f}, r={r_elec['corr']:.4f}",
                flush=True,
            )

    # PART C: Detrended Chemical Potential Sawtooth + Hartree Screening Ratio + Optical Hu 2025
    print("\n=== PART C: DETRENDED QUANTUM SAWTOOTH mu(nu) & HARTREE SCREENING RENORMALIZATION ===", flush=True)
    mu_fits = []
    for pan in ("mu_0p98deg", "mu_1p13deg"):
        e = ch.load_experiment("xiao2026", pan)
        r = fit_chemical_potential_sawtooth(bank, e["nu"], e["mu_meV"], name=f"xiao2026/{pan}")
        r["reported_twist_deg"] = e["panel_meta"].get("twist_angle_deg", float("nan"))
        r["T_K"] = 4.0
        mu_fits.append(r)
        print(f"  {r['name']:24s} | SAWTOOTH BLIND: th={r['theta_ipt']:.2f}±{r['theta_sigma']:.3f}, eps={r['eps_ipt']:.1f}, w={r['w0w1_ipt']:.1f} | REP th={r['reported_twist_deg']} | r_saw={r['sawtooth_corr']:.4f} | alpha_exp/IPT={r['hartree_renorm_ratio']:.3f}")

    ez = ch.load_experiment("zhang2026", "fig2c_mu")
    Ts = np.asarray(ez["T_K"], dtype=float)
    for t_target in (4.5, 11.6, 28.5):
        ti = int(np.argmin(np.abs(Ts - t_target)))
        r = fit_chemical_potential_sawtooth(bank, ez["nu"], ez["mu_meV"][ti], name=f"zhang2026/mu_T{Ts[ti]:.1f}K")
        r["reported_twist_deg"] = ez["panel_meta"].get("twist_angle_deg", float("nan"))
        r["T_K"] = float(Ts[ti])
        mu_fits.append(r)
        print(f"  {r['name']:24s} | SAWTOOTH BLIND: th={r['theta_ipt']:.2f}±{r['theta_sigma']:.3f}, eps={r['eps_ipt']:.1f}, w={r['w0w1_ipt']:.1f} | REP th={r['reported_twist_deg']} | r_saw={r['sawtooth_corr']:.4f} | alpha_exp/IPT={r['hartree_renorm_ratio']:.3f}")

    ey = ch.load_experiment("yu2022", "fig1c")
    nu_y = np.asarray(ey["nu"][:-1], dtype=float)
    dmu_dn = np.asarray(ey["dmu_dn"][:-1], dtype=float)
    ok_y = np.isfinite(nu_y) & np.isfinite(dmu_dn)
    nu_y, dmu_dn = nu_y[ok_y], dmu_dn[ok_y]
    ord_y = np.argsort(nu_y)
    nu_y, dmu_dn = nu_y[ord_y], dmu_dn[ord_y]
    mu_y = np.concatenate([[0.0], np.cumsum(0.5 * (dmu_dn[1:] + dmu_dn[:-1]) * np.diff(nu_y) * 6.53e11)])
    mu_y -= np.interp(0.0, nu_y, mu_y)
    ry = fit_chemical_potential_sawtooth(bank, nu_y, mu_y, name="yu2022/fig1c_integrated_mu")
    ry["reported_twist_deg"] = 1.06
    ry["T_K"] = float(ey["panel_meta"].get("temperature_K", 0.3))
    mu_fits.append(ry)
    print(f"  {ry['name']:24s} | SAWTOOTH BLIND: th={ry['theta_ipt']:.2f}±{ry['theta_sigma']:.3f}, eps={ry['eps_ipt']:.1f}, w={ry['w0w1_ipt']:.1f} | REP th=1.06 | r_saw={ry['sawtooth_corr']:.4f} | alpha_exp/IPT={ry['hartree_renorm_ratio']:.3f}")

    hu_res = analyze_hu2025_optical(out_dir)
    print("\n=== OPTICAL CASCADE RESETS (Hu et al. 2025, theta=1.09 deg) ===")
    print(" ", hu_res)

    (out_dir / "qmc_fits.json").write_text(json.dumps(qmc_fits, indent=1))
    (out_dir / "real_2d_fits.json").write_text(json.dumps(real_fits, indent=1))
    (out_dir / "real_halfside_fits.json").write_text(json.dumps(half_side_fits, indent=1))
    (out_dir / "real_mu_fits.json").write_text(json.dumps(mu_fits, indent=1))
    (out_dir / "hu2025_optical.json").write_text(json.dumps(hu_res, indent=1))

    df_real = pd.DataFrame([{k: v for k, v in r.items() if k not in ("fit_params", "bg_b", "top5", "all_losses", "qmc_comparison")} for r in real_fits])
    df_real.to_csv(out_dir / "real_experiments_summary.csv", index=False)
    pd.DataFrame(mu_fits).to_csv(out_dir / "real_mu_summary.csv", index=False)
    print(f"\nSaved upgraded Task 3 outputs to {out_dir}")


if __name__ == "__main__":
    main()
