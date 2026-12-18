"""Task 1 (Compare): Quantitative extraction of physical cascade features across:
  1. All 86 THF+DMFT(IPT) theory cascades
  2. CT-QMC reference spectra (8-band 5.8K, THF 11.6K unstrained, THF 11.6K 0.15% strain, THF 46.4K, Gamma/K)
  3. All real experimental tunneling maps (Wong 2020, Oh 2021, Choi 2021, Zhang 2026, Xiao 2026)

Also quantifies the systematic IPT-vs-CT-QMC solver bias (narrower pinned windows, earlier resets,
effective epsilon bias when fitting QMC with IPT).
"""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.physics_features import extract_cascade_features, load_qmc_reference


def resample_nu2d_to_grid(bias, didv, nu_2d, nu_grid=None):
    """Interpolate a bias-gated 2D map (where nu depends on both gate and bias, e.g. zhang2026, xiao2026)
    onto a regular (bias, nu) grid so cascade features are measured at constant filling nu."""
    if nu_grid is None:
        lo = max(-4.0, float(np.nanpercentile(nu_2d, 2)))
        hi = min(4.0, float(np.nanpercentile(nu_2d, 98)))
        nu_grid = np.linspace(lo, hi, 161)
    M_reg = np.full((len(bias), len(nu_grid)), np.nan, dtype=np.float64)
    for i in range(len(bias)):
        n_row = nu_2d[i]
        y_row = didv[i]
        ok = np.isfinite(n_row) & np.isfinite(y_row)
        if np.sum(ok) < 5:
            continue
        order = np.argsort(n_row[ok])
        nx = n_row[ok][order]
        yx = y_row[ok][order]
        M_reg[i] = np.interp(nu_grid, nx, yx, left=np.nan, right=np.nan)
    # Fill tiny edge NaNs with nearest finite along nu
    for i in range(len(bias)):
        row = M_reg[i]
        if np.any(np.isnan(row)) and np.any(np.isfinite(row)):
            ok = np.isfinite(row)
            M_reg[i] = np.interp(nu_grid, nu_grid[ok], row[ok])
    return nu_grid, M_reg


def main():
    out_dir = ROOT / "results" / "task1"
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = TheoryBank()

    # 1. All 86 IPT cascades (broadened lightly by 1.0 meV for smooth feature parity with STM)
    ipt_rows = []
    for entry in bank.entries:
        # Af + 0.1 * Ac at raw resolution (0.6 meV smooth inside extract_cascade_features)
        M = (entry.Af_raw + 0.1 * entry.Ac_raw).T  # (n_w, n_nu)
        feat = extract_cascade_features(M, bank.w_full, entry.nu, emax=60.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
        row = {k: v for k, v in feat.items() if not k.startswith("_")}
        row.update(
            source="IPT",
            name=entry.name,
            theta=entry.theta,
            eps=entry.eps,
            w0w1=entry.w0w1,
            mu_span_meV=float(2.0 * np.max(np.abs(entry.mu))),
        )
        ipt_rows.append(row)
    df_ipt = pd.DataFrame(ipt_rows)
    df_ipt.to_csv(out_dir / "ipt_features.csv", index=False)
    print(f"Extracted features for {len(df_ipt)} IPT cascades.")

    # Compute physical sensitivities of IPT cascade features to (theta, eps, w0w1)
    print("\n=== IPT FEATURE CORRELATIONS WITH (theta, eps, w0w1) ===")
    feat_cols = [
        "pinned_fraction", "mean_pin_width_pos", "mean_reset_offset_pos",
        "hubbard_gap_meV", "cnp_dip_ratio", "mean_branch_energy_meV",
        "spectral_e_rms_meV", "mu_span_meV", "reset_+1", "reset_+2", "reset_+3",
    ]
    corr_tbl = df_ipt[feat_cols + ["theta", "eps", "w0w1"]].corr()[["theta", "eps", "w0w1"]].loc[feat_cols]
    print(corr_tbl.round(3).to_string())
    corr_tbl.to_csv(out_dir / "ipt_param_correlations.csv")

    # 2. CT-QMC Reference Cascades
    qmc = load_qmc_reference(ch.data_dir())
    qmc_rows = []
    for qname, qd in qmc.items():
        if qname in ("qmc_thf_Gamma", "qmc_thf_K"):
            continue
        feat = extract_cascade_features(qd["A"], qd["w"], qd["nu"], emax=60.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
        row = {k: v for k, v in feat.items() if not k.startswith("_")}
        row.update(source="CT-QMC", name=qname, label=qd["label"])
        qmc_rows.append(row)
    df_qmc = pd.DataFrame(qmc_rows)
    df_qmc.to_csv(out_dir / "qmc_features.csv", index=False)
    print("\n=== CT-QMC REFERENCE FEATURES ===")
    cols_show = ["name", "pinned_fraction", "mean_pin_width_pos", "mean_reset_offset_pos",
                 "hubbard_gap_meV", "cnp_dip_ratio", "mean_branch_energy_meV", "reset_+1", "reset_+2", "reset_+3"]
    print(df_qmc[cols_show].round(3).to_string(index=False))

    # Direct apples-to-apples comparison: CT-QMC THF 11.6K vs IPT at theta=1.06/1.05, w0w1=0.8, eps=4..10
    print("\n=== APPLES-TO-APPLES: CT-QMC THF (11.6K, strain 0) vs IPT (theta=1.06, w0w1=0.8, eps=4..10) ===")
    ipt_ref = df_ipt[(df_ipt["theta"] == 1.06) & (df_ipt["w0w1"] == 0.8)].sort_values("eps")
    print(ipt_ref[["name", "eps"] + cols_show[1:]].round(3).to_string(index=False))

    # 3. Real Experimental Datasets
    exp_specs = [
        ("wong2020", "fig1c_low_res", "linear"),
        ("wong2020", "fig1c_high_res", "linear"),
        ("wong2020", "fig3a", "linear"),
        ("wong2020", "fig3b", "linear"),
        ("oh2021", "fig1c", "linear"),
        ("choi2021natphys", "fig4a", "linear"),
        ("zhang2026", "fig1b", "nu2d"),
        ("xiao2026", "fig4a", "nu2d"),
        ("xiao2026", "fig4b", "nu2d"),
    ]
    exp_rows = []
    for ds, pan, mode in exp_specs:
        e = ch.load_experiment(ds, pan)
        bias = np.asarray(e["bias"], dtype=np.float64)
        didv = np.asarray(e["didv"], dtype=np.float64)
        pmeta = e["panel_meta"]
        emax_use = min(48.0, float(np.max(np.abs(bias))) - 1.0)
        if mode == "linear":
            nu = gate_to_nu(e["gate"], pmeta)
            M = didv
        else:
            nu, M = resample_nu2d_to_grid(bias, didv, np.asarray(e["nu_2d"], dtype=np.float64))
        feat = extract_cascade_features(M, bias, nu, emax=emax_use, pin_tol=4.5, jump_mev=7.0, smooth_mev=1.5, detrend_bg=True)
        row = {k: v for k, v in feat.items() if not k.startswith("_")}
        row.update(
            source="Experiment",
            dataset=ds,
            panel=pan,
            name=f"{ds}/{pan}",
            twist_angle_deg_reported=pmeta.get("twist_angle_deg", float("nan")),
            T_K=pmeta.get("temperature_K", float("nan")),
            emax_used=emax_use,
        )
        exp_rows.append(row)
    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(out_dir / "experiment_features.csv", index=False)
    print("\n=== REAL EXPERIMENT CASCADE FEATURES ===")
    ecols = ["name", "twist_angle_deg_reported", "T_K", "pinned_fraction",
             "mean_pin_width_pos", "mean_pin_width_neg", "ph_asym_pin_width",
             "mean_reset_offset_pos", "mean_reset_offset_neg", "hubbard_gap_meV", "mean_branch_energy_meV"]
    print(df_exp[ecols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
