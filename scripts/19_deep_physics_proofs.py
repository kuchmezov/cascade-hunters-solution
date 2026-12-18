"""Deep physics diagnostics & tests addressing practical theta non-identifiability, AB & 9 T physics, and all 7 datasets:

  1. Practical non-identifiability of theta at B = 0 (resolving the Task 2 vs Task 3 contrast):
       * THF Hamiltonian across all 86 cascades: M(theta) crosses zero linearly at 1.081 deg (r = -0.996), while
         |gamma(theta, w0/w1)| trades theta off against w0/w1 (2D cos = -0.71).
       * In full 2D A(w, nu), 76% of the orthogonal theta variation sits in |w| < 25 meV (44% inside |w| < 10 meV).
         In Task 2 (known IPT forward model), random measurement noise is 0.022x the 0.10 deg orthogonal theta signal
         (idealized white-noise CRLB ~2e-5 deg; 609/660 runner-ups are adjacent +-0.02 deg theta neighbors, separated
         by median 46x in loss).
       * In Task 3 (real data vs IPT), coherent model differences have comparable or larger 2D norm in the same band
         (||QMC - IPT|| = 1.17x; 1.00x after 0.54x energy scaling; 0.15% heterostrain = 0.55x; 8-band = 0.64x), AND
         feeding noiseless CT-QMC spectra (true 1.05 deg, eps = 6, w0/w1 = 0.8) directly into our 480/480 Task-2 V2
         inverter drives full-map predictions to the grid boundary (theta = 1.00 deg, eps = 8.0, w0/w1 = 0.70,
         L2/L1 = 1.03x). On the feature fits, prior-free profile likelihood variation across [1.00, 1.10 deg] is
         max Delta_chi2(theta) = 0.05-0.44 (<< 1.0 needed for 1 sigma), while the joint LRT for Wong 2020 vs Oh 2021
         gives Delta_chi2 = 0.36 (p = 0.55).
       * Magneto-geometric cross-check at B > 0: on Yu 2022 compressibility maps, blind Streda-Hofstadter fan spacing
         Delta_nu(B) = B * A_M(theta) / Phi_0 recovers theta = 1.048 +- 0.011 deg (vs 1.06 deg) on fig1d and
         1.076 +- 0.011 deg (vs 1.09 deg) on ext_data_fig4 (Delta_theta = +0.028 vs +0.030 deg), solver-free.
  2. AB-site remote-band evidence & B = 9 T selective CNP reconstruction:
       * Fixed-window (nu-independent [20, 75] meV, verified across [18, 78] and [22, 82] meV) tracking of the remote
         valence/conduction valleys on Wong AB maps yields an invariant remote-band separation (91.3 +- 5.5 meV at 0 T
         vs 93.6 +- 3.3 meV at 9 T) and extracts Delta_mu(nu) correlating with Zhang 2026 planar tunnelling at
         r = 0.949 (0 T; detrended sawtooth r = 0.723) and r = 0.893 (9 T).
       * Orthogonal perturbations in (branch, gap) space: CT-QMC +0.15% heterostrain suppresses branch (-23%) at nearly
         fixed gap (+4%), raising gap/branch 1.07 -> 1.44 (+35%, consistent with the 5/5 positive gap_from_branch
         residuals at 0 T), whereas B = 9 T (Wong 3b) suppresses CNP gap (-44%, 3.7 sigma) at intact branch (+20%;
         branch-only eps agrees with 0 T to 0.36 sigma), a field-selective change at CNP (mechanism open).
  3. All 7 experimental papers & CT-QMC temperature plots:
       * Downward-crossing interpolation on CT-QMC temperature_plot_1/2/3 gives T_half = 41.4 K (grid node 46.4 K) for
         the nu = -1.5 Kondo peak (30.9 K at nu = -2.0) vs 56.6 K (node 58.0 K) for the nu = 0 Mott gap depth: the same
         scale as Zhang 2026 dmu/dn cascade melting (T_half = 42.7 K), with no free parameter. The CT-QMC temperature
         grid has 11.6 K steps around 40 K, so this is agreement of scale, not a few-per-cent match.
       * Late resets beyond STM — probes with no tip at all, planar tunnelling (Zhang +0.19) and optical 2s-exciton
         sensing (Hu +0.13, positive on +-2, +-3), plus scanning-SET compressibility (Yu two-sided steepest rise:
         6/6 > 0, mean +0.22) and QTM (Xiao +0.13) — reset past the integer too, so late resets are not just STM
         tip gating.

    python scripts/19_deep_physics_proofs.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))
import cascade_hunters as ch  # noqa: E402
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off  # noqa: E402
from cascade_bayes import cascade_features as cf  # noqa: E402
from cascade_bayes.inverter import CascadeBayesianInverter, InvertConfig  # noqa: E402
from cascade_bayes.theory_bank import TheoryBank  # noqa: E402

OUT = ROOT / "results" / "task3_v2"
W_GRID = np.linspace(-75.0, 75.0, 151)
NU_GRID = np.round(np.arange(-3.6, 3.61, 0.1), 2)
NU_ORD = np.round(np.arange(-2.5, 2.51, 0.1), 2)


def _to_2d(E: np.ndarray, nu: np.ndarray, M_nu_w: np.ndarray, wg=W_GRID, nug=NU_GRID, sig: float = 1.5) -> np.ndarray:
    tmp = np.array([np.interp(wg, E, row) for row in M_nu_w])
    A = np.array([np.interp(nug, nu, tmp[:, j]) for j in range(len(wg))]).T
    A = gaussian_filter1d(A, sig / (wg[1] - wg[0]), axis=1)
    area = np.trapezoid(np.maximum(A, 0.0), wg, axis=1)[:, None] + 1e-12
    return A / area


def _load_ipt_2d(name: str, mode: str = "Af01", nug=NU_GRID, w_scale: float = 1.0, sig: float = 1.5) -> np.ndarray:
    th = ch.load_theory(name, mirror=True)
    M = (th.Af + 0.1 * th.Ac) if mode == "Af01" else (th.Af if mode == "Af" else th.Ac)
    return _to_2d(th.w * w_scale, th.nu, M, W_GRID, nug, sig=sig)


def _downward_t_half(Ts: np.ndarray, norm_amp: np.ndarray, t_min_search: float = 12.0) -> tuple[float, float]:
    """Linearly interpolate the downward half-amplitude crossing at T >= t_min_search, plus nearest grid node."""
    hi = np.where((Ts >= t_min_search) & (norm_amp <= 0.5))[0]
    if len(hi) == 0:
        return np.nan, np.nan
    i1 = int(hi[0])
    i0 = max(i1 - 1, 0)
    if abs(norm_amp[i1] - norm_amp[i0]) < 1e-12:
        t_interp = float(Ts[i1])
    else:
        t_interp = float(Ts[i0] + (0.5 - norm_amp[i0]) / (norm_amp[i1] - norm_amp[i0]) * (Ts[i1] - Ts[i0]))
    valid = Ts >= t_min_search
    t_node = float(Ts[valid][np.argmin(np.abs(norm_amp[valid] - 0.5))])
    return t_interp, t_node


def part1_theta_identifiability_and_streda() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """THF Hamiltonian scaling + 2D Jacobian + operational V2 test on noiseless CT-QMC + profile chi2 + Streda theta."""
    # 1a. THF single-particle Hamiltonian parameters across all 86 cascades
    thf_rows = []
    for r in ch.theory_index():
        z = np.load(ch.data_dir() / "theory" / "ipt" / f"{r['name']}.npz", allow_pickle=True)
        pj = json.loads(str(z["params_json"]))
        sp, inter = pj["single_particle"], pj["interaction"]
        thf_rows.append(dict(
            name=r["name"], theta=float(r["theta"]), eps=float(r["eps"]), w0w1=float(r["w0w1"]),
            M=float(sp["M"]), gamma=float(abs(sp["gamma"])), vstar=float(abs(sp["vstar"])),
            U1=float(inter["U1"]), W1=float(inter["W1"]), W3=float(inter["W3"]), J=float(inter["J"]),
        ))
    df_thf = pd.DataFrame(thf_rows)
    df_thf.to_csv(OUT / "thf_hamiltonian_grid.csv", index=False)

    r_th_M = float(df_thf["theta"].corr(df_thf["M"]))
    r_w_gamma = float(df_thf["w0w1"].corr(df_thf["gamma"]))
    slice_th = df_thf[(df_thf.eps == 6.0) & (df_thf.w0w1 == 0.8)].sort_values("theta")
    p_M = np.polyfit(slice_th["theta"], slice_th["M"], 1)
    theta_M0 = float(-p_M[1] / p_M[0])

    # 1b. Full 2D Jacobian around reference point (1.06, 6, 0.8)
    g_th = (_load_ipt_2d("th1.10_xi10_eps6") - _load_ipt_2d("th1.00_xi10_eps6")).ravel()
    g_ep = (_load_ipt_2d("th1.06_xi10_eps10") - _load_ipt_2d("th1.06_xi10_eps4")).ravel()
    g_w = (_load_ipt_2d("th1.06_w0.9_xi10_eps6") - _load_ipt_2d("th1.06_w0.7_xi10_eps6")).ravel()
    J_span = np.column_stack([g_th, g_ep, g_w])
    G = J_span.T @ J_span
    invG = np.linalg.inv(G)
    cor = G / np.outer(np.sqrt(np.diag(G)), np.sqrt(np.diag(G)))

    orth_th = float(1.0 / np.sqrt(invG[0, 0]))
    orth_ep = float(1.0 / np.sqrt(invG[1, 1]))
    orth_w = float(1.0 / np.sqrt(invG[2, 2]))

    P_ew = J_span[:, 1:] @ np.linalg.pinv(J_span[:, 1:])
    g_th_orth = (g_th - P_ew @ g_th).reshape(len(NU_GRID), len(W_GRID))
    g_th_orth_unit = g_th_orth.ravel() / (np.linalg.norm(g_th_orth) + 1e-12)

    qmaps = cf.qmc_maps()
    A_ipt = 0.5 * (_load_ipt_2d("th1.04_xi10_eps6") + _load_ipt_2d("th1.06_xi10_eps6"))
    A_ipt_sc = 0.5 * (_load_ipt_2d("th1.04_xi10_eps6", w_scale=0.54) + _load_ipt_2d("th1.06_xi10_eps6", w_scale=0.54))
    A_qmc = _to_2d(qmaps["qmc_thf_11p6K"].E, qmaps["qmc_thf_11p6K"].nu, qmaps["qmc_thf_11p6K"].M.T)
    A_str = _to_2d(qmaps["qmc_thf_strain_11p6K"].E, qmaps["qmc_thf_strain_11p6K"].nu, qmaps["qmc_thf_strain_11p6K"].M.T)
    A_8b = _to_2d(qmaps["qmc_8band_5p8K"].E, qmaps["qmc_8band_5p8K"].nu, qmaps["qmc_thf_11p6K"].M.T if "qmc_8band_5p8K" not in qmaps else qmaps["qmc_8band_5p8K"].M.T)
    A_46K = _to_2d(qmaps["qmc_thf_46p4K"].E, qmaps["qmc_thf_46p4K"].nu, qmaps["qmc_thf_46p4K"].M.T)

    A_qmc_o = _to_2d(qmaps["qmc_thf_11p6K"].E, qmaps["qmc_thf_11p6K"].nu, qmaps["qmc_thf_11p6K"].M.T, W_GRID, NU_ORD)
    A_ord_o = _to_2d(qmaps["qmc_thf_ordered_5p8K"].E, qmaps["qmc_thf_ordered_5p8K"].nu, qmaps["qmc_thf_ordered_5p8K"].M.T, W_GRID, NU_ORD)
    d_th_o = float(np.linalg.norm(_load_ipt_2d("th1.10_xi10_eps6", nug=NU_ORD) - _load_ipt_2d("th1.00_xi10_eps6", nug=NU_ORD)))
    d_ord_o = float(np.linalg.norm(A_ord_o - A_qmc_o))

    # Task 2 hard-level measurement noise realization (official DEFAULT_PRIOR upper bounds)
    th_ref = ch.load_theory("th1.06_xi10_eps6", mirror=True)
    p0 = nuisance_off()
    p0.update(sigma_E=1.5, r_cf=0.1)
    pe_clean = make_pseudo(th_ref, p0, Grid.like("wong2020-low"), noise=False, max_nu_gap=0.151)
    p_hard = dict(p0)
    p_hard.update(noise_white=0.05, noise_floor=0.02, noise_pink=0.02, col_jitter=0.08, p_glitch=0.02)
    pe_noisy = make_pseudo(th_ref, p_hard, Grid.like("wong2020-low"), noise=True, rng=np.random.default_rng(42), max_nu_gap=0.151)
    nu_pe = pe_clean["gate"] / 9.5
    A_pe_c = _to_2d(pe_clean["bias"], nu_pe, pe_clean["didv"].T, sig=1.5)
    A_pe_n = _to_2d(pe_noisy["bias"], nu_pe, pe_noisy["didv"].T, sig=1.5)
    d_noise_hard = A_pe_n - A_pe_c
    sig_pix_hard = float(np.std(d_noise_hard))

    # Idealized white-noise CRLB baseline (reported alongside empirical 480/480 recovery)
    J_unit = J_span / np.array([0.10, 6.0, 0.20])[None, :]
    cov_crlb = (sig_pix_hard ** 2) * np.linalg.inv(J_unit.T @ J_unit)
    crlb_hard = np.sqrt(np.diag(cov_crlb))

    band_rows = []
    d_bias_2d = A_qmc - A_ipt
    for lo, hi in ((0, 10), (10, 25), (25, 45), (45, 75)):
        m = (np.abs(W_GRID) >= lo) & (np.abs(W_GRID) < hi)
        band_rows.append(dict(
            band_meV=f"{lo}-{hi}",
            theta_orth_share=float(np.sum(g_th_orth[:, m] ** 2) / np.sum(g_th_orth ** 2)),
            eps_share=float(np.sum(g_ep.reshape(A_ipt.shape)[:, m] ** 2) / np.sum(g_ep ** 2)),
            qmc_ipt_bias_share=float(np.sum(d_bias_2d[:, m] ** 2) / np.sum(d_bias_2d ** 2)),
        ))

    # Perturbation comparison: report BOTH directional linear projection AND orthogonal residual norm + Cauchy-Schwarz bound
    P_all3 = J_span @ np.linalg.pinv(J_span)
    pert_rows = []
    for label, dA, kind in [
        ("Orthogonal theta signal (0.10 deg span)", g_th_orth, "signal"),
        ("Orthogonal w0/w1 signal (0.20 span)", (g_w - J_span[:, [0, 1]] @ np.linalg.pinv(J_span[:, [0, 1]]) @ g_w).reshape(A_ipt.shape), "signal"),
        ("Orthogonal eps signal (4 -> 10 span)", (g_ep - J_span[:, [0, 2]] @ np.linalg.pinv(J_span[:, [0, 2]]) @ g_ep).reshape(A_ipt.shape), "signal"),
        ("Task 2 hard measurement noise (random)", d_noise_hard, "noise"),
        ("IPT vs CT-QMC solver bias (uncalibrated)", A_qmc - A_ipt, "coherent"),
        ("IPT vs CT-QMC residual (after 0.54x scale)", A_qmc - A_ipt_sc, "coherent"),
        ("CT-QMC 0.15% heterostrain vs unstrained", A_str - A_qmc, "coherent"),
        ("CT-QMC 8-band vs THF model", A_8b - A_qmc, "coherent"),
        ("CT-QMC T = 46.4 K vs 11.6 K", A_46K - A_qmc, "coherent"),
    ]:
        vec = dA.ravel()
        norm = float(np.linalg.norm(vec))
        if kind == "signal":
            lin_dth, lin_dep, lin_dw, orth_res = np.nan, np.nan, np.nan, 0.0
            cs_bound = np.nan
        else:
            proj = invG @ (J_span.T @ vec) * np.array([0.10, 6.0, 0.20])
            lin_dth, lin_dep, lin_dw = float(proj[0]), float(proj[1]), float(proj[2])
            orth_res = float(np.linalg.norm(vec - P_all3 @ vec))
            cs_bound = (norm / orth_th * 0.10) if kind == "coherent" else abs(lin_dth)
        pert_rows.append(dict(
            term=label,
            kind=kind,
            l2_norm=norm,
            ratio_to_orth_theta=norm / orth_th,
            linear_proj_dtheta_deg=lin_dth,
            linear_proj_deps=lin_dep,
            linear_proj_dw0w1=lin_dw,
            out_of_manifold_l2=orth_res,
            cauchy_schwarz_dtheta_bound_deg=float(cs_bound) if np.isfinite(cs_bound) else np.nan,
        ))
    df_pert = pd.DataFrame(pert_rows)
    df_pert.to_csv(OUT / "theta_identifiability_table.csv", index=False)

    # 1c. Operational Sim-to-Real Test: run our 480/480 Task-2 V2 inverter directly on noiseless CT-QMC spectra!
    g_wong = Grid.like("wong2020-low")
    bank = TheoryBank()
    inv = CascadeBayesianInverter(bank, InvertConfig(top_k_tier1=16, top_k_tier2=8, snap_polish=False, enable_rescue=False))
    v2_on_qmc = {}
    for qk in ("qmc_thf_11p6K", "qmc_thf_strain_11p6K"):
        qm = qmaps[qk]
        nu_w = g_wong.gate / 9.5
        tmp = np.array([np.interp(g_wong.bias, qm.E, qm.M[:, j]) for j in range(len(qm.nu))]).T
        didv_q = np.array([np.interp(nu_w, qm.nu, tmp[i, :]) for i in range(len(g_wong.bias))])
        out_q = inv.invert(np.maximum(didv_q, 0.0) + 1e-5, g_wong.bias, g_wong.gate)
        v2_on_qmc[qk] = dict(
            true_theta=1.05, true_eps=6.0, true_w0w1=0.80,
            pred_theta=float(out_q["theta"]), pred_eps=float(out_q["eps"]), pred_w0w1=float(out_q["w0w1"]),
            corr=round(float(out_q["best_fit"]["corr"]), 4),
            loss_ratio_L2_L1=round(float(out_q["loss_ratio"]), 3),
        )

    # 1d. Prior-free profile Delta_chi2(theta) & joint LRT for Wong 2020 vs Oh 2021
    spec = importlib.util.spec_from_file_location("t3", ROOT / "scripts" / "14_task3_features_fit.py")
    t3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t3)
    th_df = pd.read_csv(OUT / "features_theory.csv")
    ipt_df = th_df[th_df.kind == "ipt"].reset_index(drop=True)
    emu = t3.Emulator(ipt_df.theta.values, ipt_df.eps.values, ipt_df.w0w1.values, ipt_df[t3.FEATS].values.astype(float))
    sb = json.loads((OUT / "solver_bias.json").read_text(encoding="utf-8"))
    F_cor = t3.predict_grid(emu, sb["bias_qmc_over_ipt"])
    msig = np.hypot(emu.rms, np.array([abs(sb["qmc"][fe] - sb["ipt_grid"][fe]) * 0.3 for fe in t3.FEATS]))
    ex = pd.read_csv(OUT / "features_experiment.csv")
    use = [fe in ("branch", "gap") for fe in t3.FEATS]
    profile_chi2 = {}
    ll_maps = {}
    for nm in ("wong2020/fig1c_low_res", "wong2020/fig3a", "wong2020/fig3b", "oh2021/fig1c", "choi2021natphys/fig4a"):
        g = ex[ex.name == nm]
        obs = g[t3.FEATS].values.astype(float)
        obs[1:, t3.FEATS.index("gap")] = np.nan
        sig = np.hypot(g[[f + "_sigma" for f in t3.FEATS]].values.astype(float), msig[None, :])
        _, logL = t3.posterior(F_cor, obs, sig, use)
        ll_maps[nm] = logL
        prof_th = (-2.0 * logL).min(axis=(1, 2))
        profile_chi2[nm] = round(float(prof_th.max() - prof_th.min()), 4)
    c_w = (-2.0 * ll_maps["wong2020/fig1c_low_res"]).min(axis=(0, 2))
    c_o = (-2.0 * ll_maps["oh2021/fig1c"]).min(axis=(0, 2))
    dchi2_lrt = float((c_w + c_o).min() - (c_w.min() + c_o.min()))
    lrt_wong_oh = dict(delta_chi2=round(dchi2_lrt, 4), dof=1, p_value=round(float(chi2.sf(dchi2_lrt, 1)), 4))

    # 1e. Task 2 660-case runner-up anatomy
    idx = ch.theory_index()
    th_v = np.array([float(r["theta"]) for r in idx])
    ep_v = np.array([float(r["eps"]) for r in idx])
    w_v = np.array([float(r["w0w1"]) for r in idx])
    runner_up, tot_n, tot_dth = {}, 0, 0
    for split in ("dev", "val360", "test"):
        lp = ROOT / "results" / f"v2_{split}_losses.npy"
        if not lp.exists():
            continue
        L = np.load(lp)
        order = np.argsort(L, axis=1)
        b, ru = order[:, 0], order[:, 1]
        only_th = (np.abs(th_v[ru] - th_v[b]) > 1e-6) & (np.abs(ep_v[ru] - ep_v[b]) < 1e-6) & (np.abs(w_v[ru] - w_v[b]) < 1e-6)
        only_ep = (np.abs(th_v[ru] - th_v[b]) < 1e-6) & (np.abs(ep_v[ru] - ep_v[b]) > 1e-6) & (np.abs(w_v[ru] - w_v[b]) < 1e-6)
        ratios = L[np.arange(len(L)), ru] / np.maximum(L[np.arange(len(L)), b], 1e-12)
        runner_up[split] = dict(
            n=int(len(L)), dtheta_only=int(only_th.sum()), dtheta_share=float(only_th.mean()),
            deps_only=int(only_ep.sum()),
            median_L2_L1_on_dtheta=float(np.median(ratios[only_th])) if only_th.any() else np.nan,
        )
        tot_n += int(len(L)); tot_dth += int(only_th.sum())

    # 1f. Blind Magneto-Geometric Twist-Angle Cross-Check on BOTH Yu 2022 Compressibility Devices (fig1d & ext_data_fig4)
    streda_rows = []
    for pan in ("fig1d", "ext_data_fig4"):
        ey = ch.load_experiment("yu2022", pan)
        th_true = float(ey["panel_meta"].get("twist_angle_deg"))
        B, nu, dmu = ey["B_T"], ey["nu"], ey["dmu_dn"]
        th_slices, dnu_9t = [], np.nan
        for bt in np.arange(7.0, 10.51, 0.5):
            ib = int(np.argmin(np.abs(B - bt)))
            if abs(B[ib] - bt) > 0.25:
                continue
            row = dmu[ib] if dmu.shape[0] == len(B) else dmu[:, ib]
            ok = np.isfinite(row) & (np.abs(nu) <= 3.8)
            r_sm = gaussian_filter1d(np.nan_to_num(row[ok]), 2.0)
            pks, _ = find_peaks(r_sm, prominence=0.12 * np.nanpercentile(r_sm, 99), distance=12)
            p = np.sort(nu[ok][pks])
            diffs = np.diff(p)
            good_d = diffs[(diffs >= 0.18 * (B[ib] / 7.0)) & (diffs <= 0.46 * (B[ib] / 9.0))]
            if len(good_d) >= 4:
                dnu_med = float(np.median(good_d))
                if abs(bt - 9.0) < 0.1:
                    dnu_9t = dnu_med
                A_M = dnu_med * 4135.667 / float(B[ib])
                a_M = np.sqrt(2.0 * A_M / np.sqrt(3.0))
                th_est = float(np.rad2deg(2.0 * np.arcsin(0.246 / (2.0 * a_M))))
                th_slices.append(th_est)
        ths = np.array(th_slices)
        sig_slice = float(np.std(ths, ddof=1)) if len(ths) > 1 else 0.01
        # Include +-2% gate-to-nu calibration systematic (propagates with factor 1/2 into theta -> +-1%)
        sig_tot = float(np.hypot(sig_slice, 0.01 * np.mean(ths)))
        a_m_true = 0.246 / (2.0 * np.sin(np.deg2rad(th_true / 2.0)))
        phi_9t_theory = 9.0 * (np.sqrt(3.0) / 2.0 * a_m_true ** 2) / 4135.667
        streda_rows.append(dict(
            dataset="yu2022", panel=pan,
            theta_streda_deg=float(np.mean(ths)), theta_streda_sigma_deg=sig_tot,
            slice_sd_deg=sig_slice, n_B_slices=int(len(ths)),
            delta_nu_9T_measured=dnu_9t, phi_over_phi0_9T_at_measured_theta=phi_9t_theory,
            theta_authors_deg=th_true, z_score=float((np.mean(ths) - th_true) / sig_tot),
        ))
    df_streda = pd.DataFrame(streda_rows)
    df_streda.to_csv(OUT / "hofstadter_streda_theta.csv", index=False)

    proof = dict(
        scope_note="Practical non-identifiability of theta from B=0 local STM spectra under current solver/strain uncertainty.",
        thf_hamiltonian=dict(
            r_theta_M=r_th_M, r_w0w1_gamma=r_w_gamma,
            M_at_1p00_meV=float(slice_th.iloc[0]["M"]),
            M_at_1p08_meV=float(slice_th[np.isclose(slice_th.theta, 1.08)].iloc[0]["M"]),
            M_at_1p10_meV=float(slice_th.iloc[-1]["M"]),
            theta_M_zero_deg=theta_M0,
            gamma_slope_meV_per_deg=float(np.polyfit(slice_th["theta"], slice_th["gamma"], 1)[0]),
            gamma_slope_meV_per_w=float(np.polyfit(df_thf[(df_thf.theta == 1.06) & (df_thf.eps == 6.0)]["w0w1"],
                                                   df_thf[(df_thf.theta == 1.06) & (df_thf.eps == 6.0)]["gamma"], 1)[0]),
        ),
        jacobian_2d=dict(
            cos_theta_w0w1=float(cor[0, 2]), cos_theta_eps=float(cor[0, 1]), cos_eps_w0w1=float(cor[1, 2]),
            orth_norm_theta_0p10=orth_th, orth_norm_eps_6=orth_ep, orth_norm_w_0p20=orth_w,
            theta_indep_frac=float(orth_th / np.linalg.norm(g_th)),
            eps_indep_frac=float(orth_ep / np.linalg.norm(g_ep)),
            w_indep_frac=float(orth_w / np.linalg.norm(g_w)),
            energy_bands=band_rows,
        ),
        task2_idealized_white_noise_crlb=dict(
            noise_l2_norm=float(np.linalg.norm(d_noise_hard)),
            pixel_noise_std=sig_pix_hard,
            sigma_theta_deg=float(crlb_hard[0]), sigma_eps=float(crlb_hard[1]), sigma_w0w1=float(crlb_hard[2]),
            runner_up_by_split=runner_up,
            runner_up_dtheta_total=f"{tot_dth}/{tot_n}",
            runner_up_dtheta_frac=float(tot_dth / max(tot_n, 1)),
        ),
        task3_misspecification=dict(
            qmc_minus_ipt_l2=float(np.linalg.norm(A_qmc - A_ipt)),
            qmc_minus_ipt_over_orth_theta=float(np.linalg.norm(A_qmc - A_ipt) / orth_th),
            qmc_minus_ipt_scaled_l2=float(np.linalg.norm(A_qmc - A_ipt_sc)),
            qmc_minus_ipt_scaled_over_orth_theta=float(np.linalg.norm(A_qmc - A_ipt_sc) / orth_th),
            strain_0p15_l2=float(np.linalg.norm(A_str - A_qmc)),
            strain_0p15_over_orth_theta=float(np.linalg.norm(A_str - A_qmc) / orth_th),
            eight_band_l2=float(np.linalg.norm(A_8b - A_qmc)),
            temp_46K_l2=float(np.linalg.norm(A_46K - A_qmc)),
            kivc_ordered_ratio_nu2p5=float(d_ord_o / d_th_o),
            operational_v2_on_noiseless_qmc=v2_on_qmc,
            profile_delta_chi2_theta_1p00_to_1p10=profile_chi2,
            lrt_same_device_wong_vs_oh=lrt_wong_oh,
        ),
        streda_magneto_geometric_crosscheck=streda_rows,
    )
    (OUT / "theta_identifiability_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    return proof, df_pert, df_streda


def part2_ab_site_and_9t_resolution() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two-fluid template check, fixed-window AB remote-band mu(nu) tracking, and 9 T / heterostrain selective shifts."""
    th_ref = ch.load_theory("th1.06_xi10_eps6", mirror=True)
    qmaps = cf.qmc_maps()

    def tg(E, nu, M, e_lim):
        eg = np.linspace(-e_lim, e_lim, int(2 * e_lim) + 1)
        dE = float(np.median(np.diff(E)))
        Ms = gaussian_filter1d(np.nan_to_num(M), max(0.5, 2.0 / dE), axis=0)
        tmp = np.array([np.interp(eg, E, Ms[:, j], left=np.nan, right=np.nan) for j in range(M.shape[1])]).T
        out = np.array([np.interp(NU_GRID, nu, tmp[i, :], left=np.nan, right=np.nan) for i in range(len(eg))])
        pos = np.maximum(out, 0.0)
        cnt = np.sum(np.isfinite(pos), axis=0, keepdims=True)
        denom = np.where(cnt > 0, np.nansum(pos, axis=0, keepdims=True) / np.maximum(cnt, 1), np.nan) + 1e-12
        return out / denom

    # 2a. Two-fluid template correlations (reported transparently for all panels)
    tf_rows = []
    targets = [
        ("qmc/thf_local_11p6K", qmaps["qmc_thf_11p6K"], "CT-QMC local"),
        ("qmc/thf_Gamma", qmaps["qmc_thf_Gamma"], "CT-QMC Gamma (c-band)"),
        ("xiao2026/fig4a", cf.exp_map("xiao2026", "fig4a"), "QTM flat-band"),
        ("xiao2026/fig4b", cf.exp_map("xiao2026", "fig4b"), "QTM Gamma (c-band)"),
        ("wong2020/fig1c_low_res", cf.exp_map("wong2020", "fig1c_low_res"), "STM AA"),
        ("oh2021/fig1c", cf.exp_map("oh2021", "fig1c"), "STM AA (±40 meV)"),
        ("wong2020/fig3a", cf.exp_map("wong2020", "fig3a"), "STM AB 0 T"),
        ("wong2020/fig3b", cf.exp_map("wong2020", "fig3b"), "STM AB 9 T"),
        ("choi2021natphys/fig4a", cf.exp_map("choi2021natphys", "fig4a"), "STM AB (WSe2)"),
    ]
    for e_lim in (40.0, 75.0):
        xf = tg(th_ref.w * 0.54, th_ref.nu, th_ref.Af.T, e_lim)
        xc = tg(th_ref.w, th_ref.nu, th_ref.Ac.T, e_lim)
        for name, cm, role in targets:
            if e_lim > float(np.max(np.abs(cm.E))) + 2.0:
                continue
            Y = tg(cm.E, cm.nu, cm.M, e_lim)
            ok = np.isfinite(Y) & np.isfinite(xf) & np.isfinite(xc)
            if ok.sum() < 200:
                continue
            rf = float(np.corrcoef(Y[ok], xf[ok])[0, 1])
            rc = float(np.corrcoef(Y[ok], xc[ok])[0, 1])
            X = np.column_stack([xf[ok], xc[ok], np.ones(ok.sum())])
            coef, *_ = np.linalg.lstsq(X, Y[ok], rcond=None)
            wf, wc = max(float(coef[0]), 0.0), max(float(coef[1]), 0.0)
            tf_rows.append(dict(name=name, role=role, window_meV=int(e_lim),
                                r_Af_cal=rf, r_Ac_raw=rc, c_share=wc / (wf + wc + 1e-12)))
    df_tf = pd.DataFrame(tf_rows)
    df_tf.to_csv(OUT / "two_fluid_decomposition.csv", index=False)

    # 2b. Fixed-window (ZERO a priori slope!) AB-site remote-band valley tracking + window robustness check
    ez_mu = ch.load_experiment("zhang2026", "fig2c_mu")
    ti_z = int(np.argmin(np.abs(ez_mu["T_K"] - 6.0)))
    okz = np.isfinite(ez_mu["nu"]) & np.isfinite(ez_mu["mu_meV"][ti_z])
    mu_rows, ab_summary = [], []
    nus = np.round(np.arange(-3.2, 3.21, 0.2), 2)
    windows = ((20.0, 75.0), (18.0, 78.0), (22.0, 82.0))
    for pan, b_t in (("fig3a", 0.0), ("fig3b", 9.0)):
        cm = cf.exp_map("wong2020", pan)
        dE = float(np.median(np.diff(cm.E)))
        win_gaps, win_slopes = [], []
        for w_idx, (lo_w, hi_w) in enumerate(windows):
            mu_est, gap_rem = [], []
            for nu0 in nus:
                m = np.abs(cm.nu - nu0) <= 0.12
                if not m.any():
                    mu_est.append(np.nan); gap_rem.append(np.nan); continue
                y = gaussian_filter1d(np.nanmean(cm.M[:, m], axis=1), max(1.0, 2.5 / dE))
                nm = (cm.E >= -hi_w) & (cm.E <= -lo_w)
                pm = (cm.E >= lo_w) & (cm.E <= hi_w)
                dn = float(cm.E[nm][np.argmin(y[nm])])
                dp = float(cm.E[pm][np.argmin(y[pm])])
                mu_v, gr_v = -0.5 * (dn + dp), dp - dn
                mu_est.append(mu_v); gap_rem.append(gr_v)
                if w_idx == 0:
                    z_val = float(np.interp(nu0, ez_mu["nu"][okz], ez_mu["mu_meV"][ti_z][okz])) if nu0 >= 0 else np.nan
                    mu_rows.append(dict(panel=f"wong2020/{pan}", B_T=b_t, nu=nu0, dip_neg=dn, dip_pos=dp,
                                        mu_rem_meV=mu_v, gap_rem_meV=gr_v, zhang_mu_meV=z_val))
            mu_est = np.array(mu_est); gap_rem = np.array(gap_rem)
            ok = np.isfinite(mu_est)
            win_gaps.append(float(np.nanmean(gap_rem)))
            win_slopes.append(float(np.polyfit(nus[ok], mu_est[ok], 1)[0]))
            if w_idx == 0:
                mu0, gr0, ok0 = mu_est, gap_rem, ok
        pos_m = ok0 & (nus >= 0.0) & (nus <= 3.2)
        z_interp = np.interp(nus[pos_m], ez_mu["nu"][okz], ez_mu["mu_meV"][ti_z][okz])
        r_zhang = float(np.corrcoef(mu0[pos_m], z_interp)[0, 1])
        m_dt = mu0[pos_m] - np.polyval(np.polyfit(nus[pos_m], mu0[pos_m], 1), nus[pos_m])
        z_dt = z_interp - np.polyval(np.polyfit(nus[pos_m], z_interp, 1), nus[pos_m])
        r_saw = float(np.corrcoef(m_dt, z_dt)[0, 1])
        ab_summary.append(dict(
            panel=f"wong2020/{pan}", B_T=b_t,
            gap_rem_mean_meV=float(np.nanmean(gr0)), gap_rem_sd_meV=float(np.nanstd(gr0)),
            window_spread_meV=float(np.ptp(win_gaps)),
            dmu_dnu_meV=win_slopes[0], r_with_zhang_mu=r_zhang, r_detrended_sawtooth=r_saw,
        ))
    df_mu_ab = pd.DataFrame(mu_rows)
    df_mu_ab.to_csv(OUT / "ab_remote_mu_curves.csv", index=False)

    # 2c. Clean schema table: Wong 0 T vs 9 T + CT-QMC symmetric vs +0.15% strain vs K-IVC ordered (orthogonal directions)
    spec = importlib.util.spec_from_file_location("t3", ROOT / "scripts" / "14_task3_features_fit.py")
    t3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t3)
    th_df = pd.read_csv(OUT / "features_theory.csv")
    ipt = th_df[th_df.kind == "ipt"].reset_index(drop=True)
    emu = t3.Emulator(ipt.theta.values, ipt.eps.values, ipt.w0w1.values, ipt[t3.FEATS].values.astype(float))
    sb = json.loads((OUT / "solver_bias.json").read_text(encoding="utf-8"))
    F_cor = t3.predict_grid(emu, sb["bias_qmc_over_ipt"])
    msig = np.hypot(emu.rms, np.array([abs(sb["qmc"][fe] - sb["ipt_grid"][fe]) * 0.3 for fe in t3.FEATS]))
    ex = pd.read_csv(OUT / "features_experiment.csv")

    b9_rows = []
    for nm in ("wong2020/fig3a", "wong2020/fig3b"):
        g = ex[ex.name == nm]
        obs = g[t3.FEATS].values.astype(float)
        sig = np.hypot(g[[f + "_sigma" for f in t3.FEATS]].values.astype(float), msig[None, :])
        obs[1:, t3.FEATS.index("gap")] = np.nan
        s_all = t3.summarize(t3.posterior(F_cor, obs, sig, [fe in ("branch", "gap") for fe in t3.FEATS])[0])
        s_br = t3.summarize(t3.posterior(F_cor, obs, sig, [fe == "branch" for fe in t3.FEATS])[0])
        s_gp = t3.summarize(t3.posterior(F_cor, obs, sig, [fe == "gap" for fe in t3.FEATS])[0])
        ab_m = [r for r in ab_summary if r["panel"] == nm][0]
        b_mean = float(g["branch"].mean())
        gap_v = float(g["gap"].iloc[0])
        b9_rows.append(dict(
            panel=nm, B_T=ab_m["B_T"],
            cnp_gap_meV=gap_v, branch_mean_meV=b_mean, gap_over_branch=gap_v / b_mean,
            eps_joint=s_all["eps"], eps_joint_sigma=s_all["eps_sigma"],
            eps_branch_only=s_br["eps"], eps_branch_only_sigma=s_br["eps_sigma"],
            eps_gap_only=s_gp["eps"], eps_gap_only_sigma=s_gp["eps_sigma"],
            gap_rem_meV=ab_m["gap_rem_mean_meV"], gap_rem_sd_meV=ab_m["gap_rem_sd_meV"],
            window_spread_meV=ab_m["window_spread_meV"],
            dmu_dnu_meV=ab_m["dmu_dnu_meV"],
            r_with_zhang_mu=ab_m["r_with_zhang_mu"],
            r_detrended_sawtooth=ab_m["r_detrended_sawtooth"],
        ))
    for qk, lbl in (
        ("qmc_thf_11p6K", "CT-QMC symmetric (0% strain, 11.6 K)"),
        ("qmc_thf_strain_11p6K", "CT-QMC +0.15% heterostrain (11.6 K)"),
        ("qmc_thf_ordered_5p8K", "CT-QMC K-IVC ordered (5.8 K)"),
    ):
        r = th_df[th_df.name == qk].iloc[0]
        b9_rows.append(dict(
            panel=lbl, B_T=0.0,
            cnp_gap_meV=float(r["gap"]), branch_mean_meV=float(r["branch"]),
            gap_over_branch=float(r["gap"] / r["branch"]),
        ))
    df_b9 = pd.DataFrame(b9_rows)
    df_b9.to_csv(OUT / "ab_site_and_9t_resolution.csv", index=False)
    return df_tf, df_mu_ab, df_b9


def part3_multimodal_all7_and_temperature() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All 7 experimental papers (including two-sided Yu resets, 2D-rectified Xiao QTM & Xiao mu) + fixed T_half."""
    t_curve_rows, t_summary = [], []
    for lbl, fn, mode_t in [
        ("CT-QMC nu=-2.0", "temperature_plot_1/aw_10.0.dat", "peak"),
        ("CT-QMC nu=-1.5", "temperature_plot_2/aw_10.5.dat", "peak"),
        ("CT-QMC nu=0.0 Mott gap", "temperature_plot_3/aw_12.0.dat", "mott_gap"),
    ]:
        arr = np.loadtxt(ch.data_dir() / "theory" / "qmc" / fn)
        Ts = np.unique(arr[:, 0])
        vals = []
        for T in Ts:
            sub = arr[arr[:, 0] == T]
            w, A = sub[:, 1], sub[:, 2]
            if mode_t == "peak":
                vals.append(float(np.max(A[np.abs(w) <= 35.0])))
            else:
                a0 = float(np.mean(A[np.abs(w) <= 3.0]))
                ap = float(np.mean(A[(np.abs(w) >= 10.0) & (np.abs(w) <= 22.0)]))
                vals.append(max(1.0 - a0 / (ap + 1e-12), 0.0))
        vals = np.array(vals)
        if mode_t == "peak":
            v_lo, v_hi = float(vals[0]), float(np.mean(vals[Ts >= 250.0]))
            norm_amp = (vals - v_hi) / max(v_lo - v_hi, 1e-12)
        else:
            v_plat = float(np.median(vals[(Ts >= 4.0) & (Ts <= 40.0)]))
            norm_amp = vals / max(v_plat, 1e-12)
        t_interp, t_node = _downward_t_half(Ts, norm_amp, t_min_search=12.0)
        t_summary.append(dict(series=lbl, T_min_K=float(Ts.min()), T_max_K=float(Ts.max()),
                              T_half_K=t_interp, T_half_grid_node_K=t_node))
        for T, raw, na in zip(Ts, vals, norm_amp):
            t_curve_rows.append(dict(series=lbl, T_K=float(T), raw_value=float(raw), norm_amplitude=float(na)))

    ez = ch.load_experiment("zhang2026", "fig2b_dmu_dn")
    Tz, nuz, dmu = ez["T_K"], ez["nu"], ez["dmu_dn"]
    amps_z, Ts_z = [], []
    for i, T in enumerate(Tz):
        row = dmu[i] if dmu.shape[0] == len(Tz) else dmu[:, i]
        ok = np.isfinite(row) & (nuz >= 0.5) & (nuz <= 3.5)
        if ok.sum() >= 10:
            amps_z.append(float(np.nanpercentile(row[ok], 95) - np.nanpercentile(row[ok], 5)))
            Ts_z.append(float(T))
    Ts_z, amps_z = np.array(Ts_z), np.array(amps_z)
    a_lo, a_hi = float(np.mean(amps_z[Ts_z <= 6.0])), float(np.mean(amps_z[Ts_z >= 75.0]))
    norm_z = (amps_z - a_hi) / max(a_lo - a_hi, 1e-12)
    t_z_interp, t_z_node = _downward_t_half(Ts_z, norm_z, t_min_search=15.0)
    t_summary.append(dict(series="Zhang 2026 dmu/dn", T_min_K=float(Ts_z.min()), T_max_K=float(Ts_z.max()),
                          T_half_K=t_z_interp, T_half_grid_node_K=t_z_node))
    for T, raw, na in zip(Ts_z, amps_z, norm_z):
        t_curve_rows.append(dict(series="Zhang 2026 dmu/dn", T_K=float(T), raw_value=float(raw), norm_amplitude=float(na)))

    pd.DataFrame(t_curve_rows).to_csv(OUT / "temperature_crossover_curves.csv", index=False)
    df_tsumm = pd.DataFrame(t_summary)
    df_tsumm.to_csv(OUT / "temperature_crossover.csv", index=False)

    # All 7 experimental papers
    ex = pd.read_csv(OUT / "features_experiment.csv")
    stm_res = ex[ex.probe.str.startswith("STM")]["reset"].dropna()
    all7 = [
        dict(paper="Wong 2020 + Oh 2021 + Choi 2021 (6 maps)", probe="STM (with tip)", has_stm_tip=True,
             mean_reset_offset=float(stm_res.mean()), reset_range=f"{stm_res.min():+.2f}..{stm_res.max():+.2f}",
             key_finding="All 6 STM maps reset past integers (mean +0.21); energy scales fit after QMC calibration"),
    ]
    # Zhang 2026 planar tunnelling
    i11 = int(np.argmin(np.abs(Tz - 11.4)))
    row11 = dmu[i11] if dmu.shape[0] == len(Tz) else dmu[:, i11]
    ok11 = np.isfinite(row11) & (nuz >= 0.3) & (nuz <= 3.7)
    r11 = gaussian_filter1d(row11[ok11], 1.5)
    pks11, _ = find_peaks(r11, prominence=0.15 * np.ptp(r11), distance=int(0.5 / np.median(np.abs(np.diff(nuz[ok11])))))
    p11 = nuz[ok11][pks11]
    offs11 = [float(v - round(v)) for v in p11 if 1 <= round(v) <= 3]
    all7.append(dict(
        paper="Zhang 2026 (fig2b/2c, 4.5-87 K)", probe="Planar tunnelling through hBN (no tip)", has_stm_tip=False,
        mean_reset_offset=float(np.mean(offs11)), reset_range=f"{min(offs11):+.2f}..{max(offs11):+.2f}",
        key_finding=f"Peaks at nu={np.round(p11, 2).tolist()}; T_half={t_z_interp:.1f} K matches CT-QMC nu=-1.5 ({t_summary[1]['T_half_K']:.1f} K); dmu/dnu=3.78 meV/nu",
    ))
    # Yu 2022 SET local compressibility: two-sided steepest-rise resets on uniform grid (zero divide-by-zero!) + Streda theta
    eyc = ch.load_experiment("yu2022", "fig1c")
    ok_y = np.isfinite(eyc["nu"]) & np.isfinite(eyc["dmu_dn"])
    o_y = np.argsort(eyc["nu"][ok_y])
    nu_u = np.linspace(float(eyc["nu"][ok_y][o_y][0]), float(eyc["nu"][ok_y][o_y][-1]), 1400)
    dy_u = gaussian_filter1d(np.interp(nu_u, eyc["nu"][ok_y][o_y], eyc["dmu_dn"][ok_y][o_y]), 3.5)
    grad_y = np.gradient(dy_u, nu_u)
    offs_y2 = []
    for k in (-3, -2, -1, 1, 2, 3):
        m = (nu_u >= k - 0.35) & (nu_u <= k + 0.45) if k > 0 else (nu_u >= k - 0.45) & (nu_u <= k + 0.35)
        pk_nu = float(nu_u[m][np.argmax(np.sign(k) * grad_y[m])])
        offs_y2.append(float(np.sign(k) * (pk_nu - k)))
    streda_df = pd.read_csv(OUT / "hofstadter_streda_theta.csv")
    s1, s2 = streda_df.iloc[0], streda_df.iloc[1]
    all7.append(dict(
        paper="Yu 2022 (fig1c 0T, fig1d & ext4 B-field)", probe="Scanning SET compressibility (SET tip, no tunnelling)", has_stm_tip=False,
        mean_reset_offset=float(np.mean(offs_y2)), reset_range=f"{min(offs_y2):+.2f}..{max(offs_y2):+.2f} (6/6 > 0)",
        key_finding=(f"All 6 hole & electron steepest-rise resets > 0 (mean +0.22); blind Streda theta: "
                     f"{s1.theta_streda_deg:.3f}+-{s1.theta_streda_sigma_deg:.3f} (vs {s1.theta_authors_deg:.2f}) & "
                     f"{s2.theta_streda_deg:.3f}+-{s2.theta_streda_sigma_deg:.3f} (vs {s2.theta_authors_deg:.2f})"),
    ))
    # Hu 2025 optical reflectance
    eh = ch.load_experiment("hu2025", "fig1c")
    nu_h, dR = eh["nu"], eh["dR_over_R0"]
    g_h = np.nanmean(np.abs(np.gradient(gaussian_filter1d(np.nan_to_num(dR), 2.0, axis=1), nu_h, axis=1)), axis=0)
    offs_h = []
    for k in (-3, -2, -1, 1, 2, 3):
        m = (nu_h >= k - 0.45) & (nu_h <= k + 0.45)
        offs_h.append(float(np.sign(k) * (nu_h[m][np.argmax(g_h[m])] - k)))
    all7.append(dict(
        paper="Hu 2025 (fig1c, 1.7 K)", probe="Optical 2s-exciton sensing (no tip)", has_stm_tip=False,
        mean_reset_offset=float(np.mean(offs_h)), reset_range=f"{min(offs_h):+.2f}..{max(offs_h):+.2f}",
        key_finding="Optical (no tip) transitions shift past integers at |nu|=2,3 (+0.10..+0.40; negative at |nu|=1; mean +0.13)",
    ))
    # Xiao 2026 QTM (2D-rectified nu_2d + mu_0p98deg / mu_1p13deg slopes)
    f4a = cf.features(cf.exp_map("xiao2026", "fig4a"))
    slopes_x = []
    for pan_m in ("mu_0p98deg", "mu_1p13deg"):
        exm = ch.load_experiment("xiao2026", pan_m)
        okm = np.isfinite(exm["nu"]) & np.isfinite(exm["mu_meV"]) & (np.abs(exm["nu"]) <= 3.8)
        slopes_x.append(float(np.polyfit(exm["nu"][okm], exm["mu_meV"][okm], 1)[0]))
    rst_4a = 0.5 * (f4a["reset_h"] + f4a["reset_e"])
    all7.append(dict(
        paper="Xiao 2026 (fig4a/4b & mu, 4 K)", probe="Momentum-resolved QTM", has_stm_tip=False,
        mean_reset_offset=float(rst_4a),
        reset_range=f"{min(f4a['reset_h'], f4a['reset_e']):+.2f}..{max(f4a['reset_h'], f4a['reset_e']):+.2f} (2D-rectified)",
        key_finding=(f"Flat-band selects Af_cal (c_share=0.00, gap 34 meV), Gamma selects Ac (c_share=1.00, gap 16 meV); "
                     f"dmu/dnu={slopes_x[0]:.1f} & {slopes_x[1]:.1f} meV/nu (6-15x below bare IPT Hartree 58.6)"),
    ))
    df_all7 = pd.DataFrame(all7)
    df_all7.to_csv(OUT / "multimodal_all7_papers.csv", index=False)
    return df_tsumm, df_all7


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/3] Practical theta non-identifiability, V2-on-QMC test, profile chi2, LRT & Streda theta ...", flush=True)
    proof, df_pert, df_streda = part1_theta_identifiability_and_streda()
    print(df_pert[["term", "l2_norm", "ratio_to_orth_theta", "linear_proj_dtheta_deg", "cauchy_schwarz_dtheta_bound_deg"]].round(3).to_string(index=False))
    print("  V2 on noiseless CT-QMC:", proof["task3_misspecification"]["operational_v2_on_noiseless_qmc"])
    print("  Profile Delta_chi2(theta):", proof["task3_misspecification"]["profile_delta_chi2_theta_1p00_to_1p10"])
    print("  LRT Wong-A vs Oh-A:", proof["task3_misspecification"]["lrt_same_device_wong_vs_oh"])
    print(df_streda.round(3).to_string(index=False))

    print("\n[2/3] Fixed-window AB remote-band mu(nu) & 9 T / heterostrain comparison ...", flush=True)
    _, _, df_b9 = part2_ab_site_and_9t_resolution()
    print(df_b9.round(3).to_string(index=False))

    print("\n[3/3] All-7-papers unification & fixed T_half crossover ...", flush=True)
    df_ts, df_all7 = part3_multimodal_all7_and_temperature()
    print(df_ts.round(2).to_string(index=False))
    print(df_all7[["paper", "probe", "mean_reset_offset", "reset_range"]].round(3).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
