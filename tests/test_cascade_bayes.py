"""Unit and integration tests for cascade_bayes physics kernels, invariance properties, and submission validation."""
import os
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.forward_fast import (
    _GH_X, _GH_W, gate_to_nu_numba, render_cascade_numba, profile_loss_numba,
)
from cascade_bayes.sym_calibrator import normalize_didv_columns, estimate_centrosymmetry


@pytest.fixture(scope="module")
def bank():
    return TheoryBank()


def test_gate_to_nu_exact_inverse():
    gate = np.linspace(-38.0, 38.0, 77)
    for v_cnp in (-1.2, 0.0, 1.3):
        for dv in (8.8, 9.5, 10.3):
            for c_nl in (-0.12, 0.0, 0.11):
                nu = gate_to_nu_numba(gate, v_cnp, dv, c_nl)
                gate_rec = v_cnp + dv * nu + c_nl * nu * nu
                assert np.allclose(gate_rec, gate, atol=1e-9)


def test_forward_matches_make_pseudo_noiseless(bank):
    """Verify Numba render_cascade_numba matches cascade_hunters._pseudoexp.make_pseudo on noiseless data."""
    entry = bank.entries[10]
    cas = ch.load_theory(entry.name, mirror=True)
    p = nuisance_off()
    p.update(
        V_cnp=0.8, dV_per_nu=9.9, c_nl=-0.06,
        dE0=-0.7, gamma_tip=0.6, sigma_E=1.2, sigma_nu=0.03, r_cf=0.15,
        kappa=0.15, c1=1e-3, c2=-5e-6,
    )
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), noise=False, max_nu_gap=0.151)
    Y = normalize_didv_columns(pe["didv"], pe["bias"], emax=75.0)
    M, oob = render_cascade_numba(
        entry.Af_crop, entry.Ac_crop, entry.nu, len(entry.nu),
        bank.w_crop_start, bank.dw, bank.sigma_grid,
        pe["bias"], pe["gate"],
        p["V_cnp"], p["dV_per_nu"], p["c_nl"], p["dE0"], p["gamma_tip"],
        p["sigma_E"], p["sigma_nu"], p["r_cf"], True, _GH_X, _GH_W,
    )
    v_norm = pe["bias"] / 75.0
    fit_mask = np.abs(pe["bias"]) <= 75.0
    loss, amp_mse, grad_loss, corr, b = profile_loss_numba(Y, M, v_norm, fit_mask, 0.05, 0.35, 0.35, 3)
    assert oob < 1e-6
    assert corr > 0.9985
    assert loss < 0.002


def test_profile_loss_glitch_invariance(bank):
    """Analytic column-scale elimination must be 100% invariant to multiplicative tip glitches and column jitter."""
    entry = bank.entries[5]
    cas = ch.load_theory(entry.name, mirror=True)
    p = nuisance_off()
    p.update(sigma_E=1.0, r_cf=0.1)
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), noise=False, max_nu_gap=0.151)

    # Apply severe random column jitter + 5x tip glitches to 10% of columns
    rng = np.random.default_rng(123)
    didv_glitched = pe["didv"].copy()
    scales = np.exp(rng.normal(0, 0.3, size=didv_glitched.shape[1]))
    scales[::10] *= 5.0
    didv_glitched *= scales[None, :]

    Y1 = normalize_didv_columns(pe["didv"], pe["bias"], emax=75.0)
    Y2 = normalize_didv_columns(didv_glitched, pe["bias"], emax=75.0)
    assert np.allclose(Y1, Y2, atol=1e-10)


def test_centrosymmetry_recovers_hard_distortion(bank):
    """Model-free centrosymmetry must recover (V_cnp, c_nl, dE0) accurately without knowing the cascade."""
    entry = bank.entries[25]
    cas = ch.load_theory(entry.name, mirror=True)
    p = nuisance_off()
    p.update(V_cnp=1.15, dV_per_nu=10.1, c_nl=-0.09, dE0=-0.95, gamma_tip=0.8, sigma_E=1.2)
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), noise=False, max_nu_gap=0.151)
    est = estimate_centrosymmetry(pe["didv"], pe["bias"], pe["gate"])
    assert abs(est["V_cnp"] - p["V_cnp"]) < 0.25
    assert abs(est["c_nl"] - p["c_nl"]) < 0.04
    assert abs(est["dE0"] - p["dE0"]) < 0.25


def test_physics_features_ipt_and_qmc():
    """Verify sub-pixel ridge & Hubbard-gap extraction on IPT and CT-QMC cascades."""
    from cascade_bayes.physics_features import extract_cascade_features, load_qmc_reference

    c = ch.load_theory("th1.06_xi10_eps6", mirror=True)
    A = (c.Af + 0.1 * c.Ac).T
    f_ipt = extract_cascade_features(A, c.w, c.nu, emax=55.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
    assert 0.2 < f_ipt["pinned_fraction"] < 0.8
    assert 20.0 < f_ipt["hubbard_gap_meV"] < 70.0
    assert 0.0 < f_ipt["cnp_dip_ratio"] < 1.5

    qmc = load_qmc_reference(ch.data_dir())
    assert "qmc_thf_11p6K" in qmc and "qmc_thf_strain_11p6K" in qmc
    qd = qmc["qmc_thf_11p6K"]
    f_qmc = extract_cascade_features(qd["A"], qd["w"], qd["nu"], emax=55.0, pin_tol=4.5, jump_mev=8.0, smooth_mev=1.5)
    # Known physical solver bias: IPT Hubbard gap > CT-QMC Hubbard gap at eps=6
    assert f_ipt["hubbard_gap_meV"] > f_qmc["hubbard_gap_meV"]


def test_end_to_end_inverter_on_hard_mixed_dev(bank):
    """End-to-end CascadeBayesianInverter must exactly recover hard-mixed dev case pe_0896 (where baseline fails)."""
    from cascade_bayes.inverter import CascadeBayesianInverter

    pe = ch.load_pseudo("pe_0896", "dev")
    truth = ch.dev_answers()["pe_0896"]
    inv = CascadeBayesianInverter(bank)
    out = inv.invert(pe["didv"], pe["bias"], pe["gate"])
    assert abs(out["theta"] - truth["theta"]) < 1e-6
    assert abs(out["eps"] - truth["eps"]) < 1e-6
    assert abs(out["w0w1"] - truth["w0w1"]) < 1e-6
    assert out["best_fit"]["corr"] > 0.98
    assert out["loss_ratio"] > 2.0


def test_final_submissions_schema_and_sanity():
    """Validate final test_submission.csv and dev_submission.csv once generated."""
    import pandas as pd
    from cascade_hunters.score import score

    test_csv = ROOT / "submissions" / "test_submission.csv"
    if not test_csv.exists():
        pytest.skip("submissions/test_submission.csv not yet generated")
    df_t = pd.read_csv(test_csv)
    expected_cols = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    assert list(df_t.columns) == expected_cols
    assert len(df_t) == 240
    assert df_t["id"].tolist() == ch.pseudo_ids("test")
    assert not df_t.isna().any().any()
    assert df_t["theta"].between(1.00, 1.10).all()
    assert df_t["eps"].between(4.0, 10.0).all()
    assert df_t["w0w1"].isin([0.7, 0.8, 0.9]).all()
    assert (df_t["theta_sigma"] > 0).all() and (df_t["eps_sigma"] > 0).all() and (df_t["w0w1_sigma"] > 0).all()

    dev_csv = ROOT / "submissions" / "dev_submission.csv"
    if dev_csv.exists():
        df_d = pd.read_csv(dev_csv)
        assert len(df_d) == 60
        sub = {r["id"]: r.to_dict() for _, r in df_d.iterrows()}
        ans = ch.dev_answers()
        sc = score(sub, ans)
        assert sc["overall"] >= 0.999
        for lev in ("easy", "medium", "hard"):
            assert sc[lev]["exact"] >= 0.999
            assert sc[lev]["near"] >= 0.999


def test_cascade_features_symmetry_and_solver_bias():
    """Unified features: theory is particle-hole symmetric, and the IPT -> CT-QMC bias has the documented sign
    (IPT: earlier resets, narrower pinned windows, larger CNP gap)."""
    from cascade_bayes import cascade_features as cf

    ipt = cf.ipt_map("th1.04_xi10_eps6")
    R = cf.standardize(ipt)
    cols = np.isfinite(R).all(axis=0)
    assert np.allclose(R[:, cols].sum(axis=0), 1.0, atol=1e-6)  # every column normalised (setpoint effect removed)
    f = cf.features(ipt, R=R)
    for fe in ("reset", "branch", "pinned"):
        assert abs(f[f"{fe}_h"] - f[f"{fe}_e"]) < 1e-9
    q = cf.features(cf.qmc_maps()["qmc_thf_11p6K"])
    assert f["reset_e"] < q["reset_e"]
    assert f["pinned_e"] < q["pinned_e"]
    assert f["gap"] > 1.5 * q["gap"]


def test_cascade_features_unclipped_branch_monotonic():
    """True Hubbard branch energy must scale monotonically with interaction 1/eps (no 45 meV clipping artifact)."""
    from cascade_bayes import cascade_features as cf

    b4 = cf.features(cf.ipt_map("th1.06_xi10_eps4"))["branch_e"]
    b6 = cf.features(cf.ipt_map("th1.06_xi10_eps6"))["branch_e"]
    b10 = cf.features(cf.ipt_map("th1.06_xi10_eps10"))["branch_e"]
    assert b4 > b6 > b10 > 20.0


def test_real_experiments_fits_pass_and_are_consistent():
    """Task 3 deliverable: after the CT-QMC calibration no STM map is rejected (chi2 test at 5 %), the held-out
    energies are predicted, and the two measurements the challenge names as one device (Wong 2020, Oh 2021) agree."""
    import pandas as pd
    from scipy.stats import chi2

    p = ROOT / "submissions" / "real_experiments_submission.csv"
    if not p.exists():
        pytest.skip("submissions/real_experiments_submission.csv not yet generated")
    df = pd.read_csv(p)
    assert len(df) == 6
    assert df[["eps", "eps_sigma", "theta", "w0w1"]].notna().all().all()
    testable = df[df["dof"] >= 1]
    pvals = chi2.sf(testable["chi2_min"], testable["dof"])
    assert (pvals > 0.05).all(), f"calibrated fit rejected: {testable[['dataset', 'panel', 'chi2_min']]}"

    t3 = ROOT / "results" / "task3_v2"
    cons = pd.read_csv(t3 / "consistency.csv").set_index("pair")
    same_device = cons.loc["wong2020/fig1c_low_res vs oh2021/fig1c"]
    assert same_device["d_eps_over_sigma"] < 1.0
    pred = pd.read_csv(t3 / "predictive_checks_summary.csv").set_index(["check", "mode"])
    for check in ("gap_from_branch", "branch_from_gap"):
        assert pred.loc[(check, "qmc"), "within_2sigma"] == 1.0


def test_profile_loss_wkb_background_invariance():
    """Analytic bias-envelope profiling must remove smooth exponential WKB tunnelling backgrounds cleanly."""
    v = np.linspace(-1.0, 1.0, 151)
    nu = np.linspace(-3.5, 3.5, 71)
    V, NU = np.meshgrid(v, nu, indexing="ij")
    M = 0.2 + np.exp(-((V - 0.25 * np.sin(np.pi * NU)) / 0.14) ** 2) + 0.5 * np.exp(-((V + 0.35) / 0.18) ** 2)
    tau_true = np.exp(0.28 * v - 0.12 * v ** 2)
    rng = np.random.default_rng(7)
    col_scales = np.exp(rng.normal(0.0, 0.25, size=M.shape[1]))
    Y_raw = (tau_true[:, None] * col_scales[None, :]) * M
    Y = Y_raw / (np.mean(Y_raw, axis=0, keepdims=True) + 1e-12)
    fit_mask = np.ones(len(v), dtype=np.bool_)
    loss, amp_mse, grad_loss, corr, b = profile_loss_numba(Y, M, v, fit_mask, 0.01, 0.35, 0.35, 5)
    assert corr > 0.999
    assert loss < 0.005
    assert abs(b[0] - 0.28) < 0.05
    assert abs(b[1] + 0.12) < 0.05


def test_sbi_feature_extractor_finiteness_and_glitch_invariance(bank):
    """SBI aligned feature extractor must be finite and invariant to random per-column scales & 5x tip glitches."""
    from cascade_bayes.sbi_model import extract_aligned_sbi_features

    entry = bank.entries[12]
    cas = ch.load_theory(entry.name, mirror=True)
    p = nuisance_off()
    p.update(sigma_E=1.1, r_cf=0.1, V_cnp=0.4, dE0=-0.3)
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), noise=False, max_nu_gap=0.151)
    f1 = extract_aligned_sbi_features(pe["didv"], pe["bias"], pe["gate"])

    rng = np.random.default_rng(99)
    scales = np.exp(rng.normal(0.0, 0.3, size=pe["didv"].shape[1]))
    scales[::9] *= 5.0
    f2 = extract_aligned_sbi_features(pe["didv"] * scales[None, :], pe["bias"], pe["gate"])
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2, atol=1e-6)


def test_stored_benchmarks_480_exact_and_bma_coverage():
    """Stored validation outputs must show 480/480 exact across dev+val360+extreme60, and test sigmas cover SBI disputes."""
    import pandas as pd

    for fn, expected_n in (("v2_dev_details.csv", 60), ("v2_val360_details.csv", 360), ("v2_extreme60_details.csv", 60)):
        df = pd.read_csv(ROOT / "results" / fn)
        assert len(df) == expected_n
        assert int(df["exact"].sum()) == expected_n
        assert int(df["near"].sum()) == expected_n

    df_t = pd.read_csv(ROOT / "submissions" / "test_submission.csv")
    df_sbi = pd.read_csv(ROOT / "results" / "sbi" / "sbi_test_details.csv")
    m = df_t.merge(df_sbi[["id", "theta", "eps", "w0w1"]], on="id", suffixes=("", "_sbi"))
    assert len(m) == 240
    # 240/240 near agreement with independent SBI
    assert ((m["theta"] - m["theta_sbi"]).abs() <= 0.021).all()
    assert ((m["eps"] - m["eps_sbi"]).abs() <= 1.001).all()
    assert ((m["w0w1"] - m["w0w1_sbi"]).abs() < 1e-6).all()
    # Every single-step SBI disagreement must carry inflated theta_sigma covering both grid points at 2 sigma
    disagree = (m["theta"] - m["theta_sbi"]).abs() > 1e-6
    assert disagree.sum() == 6
    assert (m.loc[disagree, "theta_sigma"] >= 0.010).all()


def test_emulator_strict_monotonicity_across_full_box():
    """Task 3 1/eps energy emulator must remain strictly positive and strictly decreasing in eps across [2.5, 14]."""
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location("t3_mod", ROOT / "scripts" / "14_task3_features_fit.py")
    t3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t3)

    th_df = pd.read_csv(ROOT / "results" / "task3_v2" / "features_theory.csv")
    ipt = th_df[th_df.kind == "ipt"].reset_index(drop=True)
    emu = t3.Emulator(ipt.theta.values, ipt.eps.values, ipt.w0w1.values, ipt[t3.FEATS].values.astype(float))
    F = t3.predict_grid(emu, None)
    for fe in ("branch", "gap"):
        k = t3.FEATS.index(fe)
        vals = F[..., k]
        assert np.all(vals > 0.0), f"Non-positive emulator prediction for {fe}"
        # Monotonic decrease along eps axis (axis=1) everywhere in the (theta, eps, w0w1) box
        assert np.all(np.diff(vals, axis=1) < 0.0), f"Non-monotonic emulator in eps for {fe}"


def test_offgrid_stretch_cascades_integrity():
    """All three full-resolution step-0.1 off-grid DMFT stretch runs must load cleanly and produce finite features."""
    from cascade_bayes import cascade_features as cf

    base = ROOT / "results" / "offgrid_dmft"
    for name in ("s01_th1.05_eps6_w0.8_T11.6K_lmf", "s01_th1.05_eps6_w0.8_T5.8K", "s01_th1.13_eps6_w0.8_T11.6K"):
        d = base / name
        assert (d / "cascade_merged.npz").exists(), f"Missing {d}"
        cm = cf.offgrid_map(d)
        f = cf.features(cm)
        v = cf.symmetric_vector(f)
        assert np.all(np.isfinite(v)), f"Non-finite features for {name}: {v}"
        for fe in ("reset", "branch", "pinned"):
            assert abs(f[f"{fe}_h"] - f[f"{fe}_e"]) < 1e-6


def test_deep_physics_proofs_reproducible():
    """Validate outputs of scripts/19_deep_physics_proofs.py: practical theta limit, V2-on-QMC, Streda, AB/9T & T_half."""
    import json
    import pandas as pd

    t3 = ROOT / "results" / "task3_v2"
    proof = json.loads((t3 / "theta_identifiability_proof.json").read_text(encoding="utf-8"))
    assert proof["thf_hamiltonian"]["r_theta_M"] < -0.99
    assert 1.07 < proof["thf_hamiltonian"]["theta_M_zero_deg"] < 1.09
    crlb = proof["task2_idealized_white_noise_crlb"]
    assert crlb["noise_l2_norm"] < 0.05 * proof["jacobian_2d"]["orth_norm_theta_0p10"]
    assert crlb["runner_up_dtheta_frac"] > 0.90

    mis = proof["task3_misspecification"]
    assert mis["qmc_minus_ipt_over_orth_theta"] > 1.1
    assert mis["strain_0p15_over_orth_theta"] > 0.5
    # Operational full-map test: V2 on noiseless CT-QMC (true 1.05, eps=6) misses due to solver mismatch
    v2q = mis["operational_v2_on_noiseless_qmc"]["qmc_thf_11p6K"]
    assert abs(v2q["pred_theta"] - 1.05) >= 0.03 and abs(v2q["pred_eps"] - 6.0) >= 1.0
    # Prior-free profile Delta_chi2(theta) across [1.00, 1.10] is flat (<< 1.0 for 1 sigma) on all 5 maps
    assert all(v < 0.6 for v in mis["profile_delta_chi2_theta_1p00_to_1p10"].values())
    assert mis["lrt_same_device_wong_vs_oh"]["p_value"] > 0.3

    streda = pd.read_csv(t3 / "hofstadter_streda_theta.csv").set_index("panel")
    assert abs(streda.loc["fig1d", "theta_streda_deg"] - 1.06) < 0.025
    assert abs(streda.loc["ext_data_fig4", "theta_streda_deg"] - 1.09) < 0.025

    ab = pd.read_csv(t3 / "ab_site_and_9t_resolution.csv").set_index("panel")
    assert ab.loc["wong2020/fig3a", "r_with_zhang_mu"] > 0.90
    assert ab.loc["wong2020/fig3a", "r_detrended_sawtooth"] > 0.65
    assert ab.loc["wong2020/fig3b", "r_with_zhang_mu"] > 0.85
    assert ab.loc["wong2020/fig3a", "window_spread_meV"] < 1.0
    assert abs(ab.loc["wong2020/fig3a", "gap_rem_meV"] - ab.loc["wong2020/fig3b", "gap_rem_meV"]) < 5.0

    tc = pd.read_csv(t3 / "temperature_crossover.csv").set_index("series")
    # Fixed downward-crossing T_half: Kondo ~41 K matches Zhang ~43 K; Mott gap ~57 K (no 2.3 K low-T bug!)
    assert 38.0 < tc.loc["CT-QMC nu=-1.5", "T_half_K"] < 47.0
    assert 50.0 < tc.loc["CT-QMC nu=0.0 Mott gap", "T_half_K"] < 65.0
    assert abs(tc.loc["CT-QMC nu=-1.5", "T_half_K"] - tc.loc["Zhang 2026 dmu/dn", "T_half_K"]) < 4.0

    a7 = pd.read_csv(t3 / "multimodal_all7_papers.csv")
    non_stm = a7[~a7["has_stm_tip"]]  # planar tunnelling, scanning SET, optics, QTM: none uses an STM tip
    assert len(non_stm) >= 4
    assert (non_stm["mean_reset_offset"] > 0.0).all()


def test_preflight_tags_and_deliverables():
    """Verify submission_meta.json & SUBMISSION.md enforce SPM/AFM + Digital Twin and exclude 'AI agents'."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("pf", ROOT / "scripts" / "20_preflight_check.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    assert pf.main(["--offline"]) == 0
    sub_p = ROOT / "SUBMISSION.md"  # local submission notes, git-ignored: absent in a clean clone and in CI
    if sub_p.exists():
        sub_md = sub_p.read_text(encoding="utf-8")
        assert "SPM/AFM" in sub_md and "Digital Twin" in sub_md and "AI agents" in sub_md


def test_cli_features_and_invert(capsys):
    """Verify the cascade_bayes CLI works cleanly for both `features` and `invert --fast --json`."""
    import json
    from cascade_bayes.__main__ import main as cli_main

    rc = cli_main(["features", "wong2020/fig1c_low_res", "--json"])
    assert rc == 0
    out_f = json.loads(capsys.readouterr().out)
    assert out_f["label"] == "wong2020/fig1c_low_res"
    assert 40.0 < out_f["gap"] < 52.0

    rc2 = cli_main(["invert", "pe_0896", "--split", "dev", "--fast", "--json"])
    assert rc2 == 0
    out_i = json.loads(capsys.readouterr().out)
    truth = ch.dev_answers()["pe_0896"]
    assert abs(out_i["theta"] - truth["theta"]) < 1e-6
    assert abs(out_i["eps"] - truth["eps"]) < 1e-6
    assert abs(out_i["w0w1"] - truth["w0w1"]) < 1e-6


def test_deliverables_pdf_srt_and_readme_links():
    """Verify 2-page PDF summary, valid SRT subtitles, no template placeholders, and no broken links in README.md."""
    import re

    pdf_p = ROOT / "report" / "summary.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 20_000
    raw = pdf_p.read_bytes()
    # Count PDF /Type /Page objects (excluding /Pages)
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
    assert 1 <= n_pages <= 2, f"summary.pdf must be <= 2 pages, found {n_pages}"

    srt_p = ROOT / "report" / "video" / "cascade_hunters.srt"
    assert srt_p.exists()
    srt_txt = srt_p.read_text(encoding="utf-8")
    assert "-->" in srt_txt and "{{" not in srt_txt

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "{{" not in readme
    for m in re.finditer(r"!?\[[^\]]+\]\(([^)]+)\)", readme):
        href = m.group(1).strip()
        if href.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target = ROOT / href.split("#")[0]
        assert target.exists(), f"Broken link in README.md: {href}"
