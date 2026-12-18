"""Stretch Goal: Run off-grid THF+DMFT(IPT) calculations using external/tbg-ipt!

Computes THREE physically targeted off-grid cascades at exact magic angle theta=1.05 deg (interpolated
off-grid between 1.04 and 1.06), eps=6.0, w0/w1=0.8 (step=0.2, sample_len=6, 20 fillings nu=0..3.8):
  1. `offgrid_th1.05_eps6_T5.8K`: Lower temperature T=5.8 K (matching Wong 2020 ~5.6K and CT-QMC 5.8K).
  2. `offgrid_th1.05_eps6_T11.6K_u2`: T=11.6 K with `IPT_TERMS=u2` (adds H_U2 Hartree term 6*U2*nu_f
     from Calugaru et al. 2025 Eq. S4.90, testing if it removes deep f-ridge drift at high nu).
  3. `offgrid_th1.05_eps6_T11.6K_lmf`: T=11.6 K with `IPT_TERMS=lmf` (Lorenzo Crippa's CT-QMC
     Hartree-only mean field directly inside IPT! Disentangles impurity-solver bias from mean-field
     decoupling bias in our discovered Delta_eps = +3.20 IPT-vs-CT-QMC shift!).

Then quantitatively compares all new off-grid cascades against:
  - Nearest on-grid IPT cascades (th1.04/1.06_xi10_eps6, eps8, eps10 at T=11.6 K)
  - CT-QMC reference (qmc_thf_11p6K and qmc_8band_5p8K)
  - Real STM/QTM/mu experiments (wong2020/fig1c_low_res, wong2020/fig3a, xiao2026/fig4a, zhang2026/fig2c_mu)
"""
from __future__ import annotations

import os
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.params import write_params
from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.io import mirrored, gate_to_nu
from cascade_bayes.physics_features import extract_cascade_features, load_qmc_reference
from cascade_bayes.forward_fast import profile_loss_numba
from cascade_bayes.sym_calibrator import normalize_didv_columns
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d


def run_tbg_ipt_sweep(
    run_name: str,
    theta: float,
    eps: float,
    w0w1: float,
    T_K: float,
    ipt_terms: str = "",
    step: float = 0.2,
    sample_len: int = 6,
    nproc: int = 6,
    stop: float = 3.8,
    maxit: int = 120,
    params: dict | None = None,
) -> Path:
    out_dir = ROOT / "results" / "offgrid_dmft" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "cascade_merged.npz"
    if done_marker.exists():
        print(f"[{run_name}] already completed at {done_marker}", flush=True)
        return done_marker

    params_path = out_dir / "params.json"
    if params is not None:   # e.g. extrapolated outside the grid (scripts/15_stretch_runs.py)
        params_path.write_text(json.dumps(params, indent=1))
    else:
        write_params(params_path, theta=theta, eps=eps, w0w1=w0w1)

    env = os.environ.copy()
    env["IPT_NPROC"] = str(nproc)
    env["IPT_PARAMS"] = str(params_path)
    if ipt_terms:
        env["IPT_TERMS"] = ipt_terms
    else:
        env.pop("IPT_TERMS", None)

    sweep_py = ROOT / "external" / "tbg-ipt" / "src" / "sweep.py"
    cmd = [
        sys.executable,
        str(sweep_py),
        "--start", "0.0",
        "--stop", str(stop),
        "--step", str(step),
        "--T", str(T_K),
        "--sample_len", str(sample_len),
        "--maxit", str(maxit),
        "--maxit_try", "80",
        "--retries", "2",
        "--dir", str(out_dir),
    ]
    print(f"\n=== RUNNING OFF-GRID DMFT: {run_name} (theta={theta}, eps={eps}, w={w0w1}, T={T_K}K, terms='{ipt_terms}') ===", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=False)
    print(f"[{run_name}] sweep finished with code {proc.returncode} in {time.time()-t0:.1f}s", flush=True)

    # Package converged nu_*.npz into a clean mirrored TheoryCascade npz (including chemical potential mu)
    cas = TheoryCascade.load(out_dir, converged_only=True)
    cas_m = mirrored(cas)
    mu_map = {}
    for f in sorted(out_dir.glob("nu_*.npz")):
        r = np.load(f)
        if bool(r["converged"]):
            mu_map[round(float(f.stem[3:]), 3)] = float(r["mu"])
    mu_pos = np.array([mu_map[round(float(n), 3)] for n in cas.nu], dtype=np.float64)
    np.savez_compressed(
        done_marker,
        w=cas_m.w,
        nu=cas_m.nu,
        Af=cas_m.Af,
        Ac=cas_m.Ac,
        nu_pos=cas.nu,
        mu_pos=mu_pos,
        theta=theta,
        eps=eps,
        w0w1=w0w1,
        T_K=T_K,
        ipt_terms=ipt_terms,
    )
    print(f"[{run_name}] saved merged cascade ({len(cas.nu)} pos pts -> {len(cas_m.nu)} mirrored pts) to {done_marker}", flush=True)
    return done_marker


def compare_cascade_to_target(M_th: np.ndarray, w_th: np.ndarray, nu_th: np.ndarray,
                              G_obs: np.ndarray, bias_obs: np.ndarray, nu_obs: np.ndarray,
                              emax_fit: float = 48.0) -> dict:
    """Compare a theory map M_th(n_w, n_nu) to a target map G_obs(n_bias, n_gate) with small calibration polish."""
    Y = normalize_didv_columns(G_obs, bias_obs, emax=emax_fit)
    v_norm = bias_obs / max(50.0, float(np.max(np.abs(bias_obs))))
    fit_mask = np.abs(bias_obs) <= emax_fit + 1e-6
    dw = float(np.median(np.abs(np.diff(w_th))))

    def eval_x(x):
        nu0, s_nu, de0, gam, sig = x
        if abs(nu0) > 0.35 or s_nu < 0.86 or s_nu > 1.14 or abs(de0) > 5.0 or abs(gam) > 2.5 or sig < 0.0 or sig > 4.5:
            return 1e5, 0.0
        A_sm = gaussian_filter1d(M_th, sig / max(dw, 0.1), axis=0) if sig > 0.1 else M_th
        n_eval = np.clip((nu_obs - nu0) / s_nu, nu_th[0], nu_th[-1])
        M = np.empty_like(Y)
        for j, nj in enumerate(n_eval):
            k = int(np.searchsorted(nu_th, nj))
            if k <= 0:
                col = A_sm[:, 0]
            elif k >= len(nu_th):
                col = A_sm[:, -1]
            else:
                t = (nj - nu_th[k - 1]) / (nu_th[k] - nu_th[k - 1] + 1e-12)
                col = (1.0 - t) * A_sm[:, k - 1] + t * A_sm[:, k]
            M[:, j] = np.interp(bias_obs - de0 - gam * nj, w_th, col)
        loss, _, _, corr, _ = profile_loss_numba(Y, M, v_norm, fit_mask, 0.015, 0.45, 0.40, 2)
        return float(loss), float(corr)

    res = minimize(lambda x: eval_x(x)[0], np.array([0.0, 1.0, 0.0, 0.0, 1.2]),
                   method="Powell", options={"maxiter": 3, "maxfev": 90})
    l_best, c_best = eval_x(res.x)
    return dict(loss=round(l_best, 5), corr=round(c_best, 4))


def evaluate_offgrid_results(merged_paths: dict[str, Path]):
    out_dir = ROOT / "results" / "offgrid_dmft"
    qmc = load_qmc_reference(ch.data_dir())

    # Assemble candidate theories: on-grid reference + off-grid runs
    cands = {}
    mu_cands = {}
    for on_name in ("th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps8", "th1.06_xi10_eps10"):
        c = ch.load_theory(on_name, mirror=True)
        cands[f"ongrid_{on_name}"] = (c.w, c.nu, (c.Af + 0.1 * c.Ac).T)
        z_raw = np.load(ch.data_dir() / "theory" / "ipt" / f"{on_name}.npz")
        mu_cands[f"ongrid_{on_name}"] = (z_raw["nu"].astype(np.float64), z_raw["mu"].astype(np.float64))

    for run_name, p in merged_paths.items():
        if p.exists():
            z = np.load(p)
            cands[run_name] = (z["w"], z["nu"], (z["Af"] + 0.1 * z["Ac"]).T)
            if "mu_pos" in z and "nu_pos" in z:
                mu_cands[run_name] = (z["nu_pos"].astype(np.float64), z["mu_pos"].astype(np.float64))

    # Load Zhang 2026 mu(nu) at T~11.5 K for chemical-potential slope & sawtooth comparison
    ez = ch.load_experiment("zhang2026", "fig2c_mu")
    ti_z = int(np.argmin(np.abs(ez["T_K"] - 11.6)))
    ok_z = np.isfinite(ez["nu"]) & np.isfinite(ez["mu_meV"][ti_z]) & (np.abs(ez["nu"]) <= 3.65)
    nu_z = ez["nu"][ok_z]
    mu_z = ez["mu_meV"][ti_z][ok_z]
    slope_z = float(np.polyfit(nu_z, mu_z, 1)[0])
    saw_z = mu_z - np.polyval(np.polyfit(nu_z, mu_z, 1), nu_z)

    # Extract physical features for all
    feat_rows = []
    for name, (w, nu, A) in cands.items():
        f = extract_cascade_features(A, w, nu, emax=55.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
        hartree_slope = np.nan
        r_sawtooth = np.nan
        if name in mu_cands:
            nu_p, mu_p = mu_cands[name]
            neg = nu_p > 1e-6
            nu_full = np.concatenate([-nu_p[neg][::-1], nu_p])
            mu_full = np.concatenate([-mu_p[neg][::-1], mu_p])
            m_at_z = np.interp(nu_z, nu_full, mu_full)
            p_lin = np.polyfit(nu_z, m_at_z, 1)
            hartree_slope = float(p_lin[0])
            saw_t = m_at_z - np.polyval(p_lin, nu_z)
            r_sawtooth = float(np.corrcoef(saw_z, saw_t)[0, 1])
        feat_rows.append(dict(
            model=name,
            pinned_fraction=round(f["pinned_fraction"], 3),
            mean_pin_width_pos=round(f["mean_pin_width_pos"], 3),
            hubbard_gap_meV=round(f["hubbard_gap_meV"], 2),
            cnp_dip_ratio=round(f["cnp_dip_ratio"], 3),
            mean_branch_energy_meV=round(f["mean_branch_energy_meV"], 2),
            mu_hartree_slope=round(hartree_slope, 2) if np.isfinite(hartree_slope) else np.nan,
            zhang_sawtooth_r=round(r_sawtooth, 3) if np.isfinite(r_sawtooth) else np.nan,
        ))
    # Add QMC references to same table
    for qn in ("qmc_thf_11p6K", "qmc_8band_5p8K"):
        qd = qmc[qn]
        f = extract_cascade_features(qd["A"], qd["w"], qd["nu"], emax=55.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
        feat_rows.append(dict(
            model=qn,
            pinned_fraction=round(f["pinned_fraction"], 3),
            mean_pin_width_pos=round(f["mean_pin_width_pos"], 3),
            hubbard_gap_meV=round(f["hubbard_gap_meV"], 2),
            cnp_dip_ratio=round(f["cnp_dip_ratio"], 3),
            mean_branch_energy_meV=round(f["mean_branch_energy_meV"], 2),
            mu_hartree_slope=np.nan,
            zhang_sawtooth_r=np.nan,
        ))

    df_feat = pd.DataFrame(feat_rows)
    print(f"\n=== OFF-GRID vs ON-GRID IPT vs CT-QMC FEATURE COMPARISON (Zhang 2026 T=11.5K mu slope = {slope_z:.2f} meV/nu) ===")
    print(df_feat.to_string(index=False))
    df_feat.to_csv(out_dir / "offgrid_feature_comparison.csv", index=False)

    # Score against CT-QMC and real STM (Wong 2020 fig1c_low_res & fig3a)
    targets = {}
    b_q = np.linspace(-60.0, 60.0, 121)
    for qn in ("qmc_thf_11p6K", "qmc_8band_5p8K"):
        qd = qmc[qn]
        A_rs = np.column_stack([np.interp(b_q, qd["w"], qd["A"][:, j]) for j in range(qd["A"].shape[1])])
        # Subsample nu to ~80 cols
        st = max(1, len(qd["nu"]) // 80)
        targets[qn] = (b_q, qd["nu"][::st], np.clip(A_rs[:, ::st], 0.0, None), 55.0)

    for ds, pan in (("wong2020", "fig1c_low_res"), ("wong2020", "fig3a")):
        e = ch.load_experiment(ds, pan)
        nu = gate_to_nu(e["gate"], e["panel_meta"])
        sel = (nu >= -3.8) & (nu <= 3.8)
        G = np.clip(e["didv"][:, sel], 0.0, None)
        floor_v = gaussian_filter1d(np.percentile(G, 8, axis=1), 6.0)
        G_det = np.clip(G - 0.65 * floor_v[:, None], 0.0, None)
        targets[f"{ds}/{pan}"] = (e["bias"], nu[sel], G_det, 46.0)

    comp_rows = []
    for cname, (w, nu, A) in cands.items():
        row = {"model": cname}
        for tname, (tb, tnu, tG, emax) in targets.items():
            sc = compare_cascade_to_target(A, w, nu, tG, tb, tnu, emax_fit=emax)
            row[f"{tname}_L"] = sc["loss"]
            row[f"{tname}_r"] = sc["corr"]
        comp_rows.append(row)
    df_comp = pd.DataFrame(comp_rows)
    print("\n=== OFF-GRID FIT SCORES AGAINST CT-QMC AND REAL STM ===")
    print(df_comp.to_string(index=False))
    df_comp.to_csv(out_dir / "offgrid_target_comparison.csv", index=False)


def main():
    p1 = run_tbg_ipt_sweep(
        "offgrid_th1.05_eps6_T5.8K",
        theta=1.05, eps=6.0, w0w1=0.8, T_K=5.8, ipt_terms="", step=0.2, sample_len=6, nproc=6
    )
    p2 = run_tbg_ipt_sweep(
        "offgrid_th1.05_eps6_T11.6K_u2",
        theta=1.05, eps=6.0, w0w1=0.8, T_K=11.6, ipt_terms="u2", step=0.2, sample_len=6, nproc=6
    )
    p3 = run_tbg_ipt_sweep(
        "offgrid_th1.05_eps6_T11.6K_lmf",
        theta=1.05, eps=6.0, w0w1=0.8, T_K=11.6, ipt_terms="lmf", step=0.2, sample_len=6, nproc=6
    )
    evaluate_offgrid_results({
        "offgrid_th1.05_eps6_T5.8K": p1,
        "offgrid_th1.05_eps6_T11.6K_u2": p2,
        "offgrid_th1.05_eps6_T11.6K_lmf": p3,
    })


if __name__ == "__main__":
    main()
