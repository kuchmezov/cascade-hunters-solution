"""Task 1 + Task 3: cascade features of theory and experiment, the IPT -> CT-QMC solver bias, and blind fits.

Steps (all features from src/cascade_bayes/cascade_features.py, measured the same way on every map):
 1. Features of the 86 IPT grid cascades, the CT-QMC references and the off-grid tbg-ipt runs.
 2. Solver bias at the QMC point (theta = 1.05, eps = 6, w0/w1 = 0.8, 11.6 K): IPT on the grid (mean of the
    theta = 1.04 / 1.06 neighbours), IPT with Crippa's mean field (off-grid run `lmf`), CT-QMC (cascade_plot_2).
 3. Emulator: every feature as a quadratic function of (theta, 1/eps, w0/w1) fitted on the grid (residual = model
    error); sensitivities d feature / d parameter.
 4. Experimental features with uncertainties: 31 analysis variants (resolution, E_F window, derivative step,
    filling offset +-0.05 and lever arm +-2 %); sigma = spread of the variants (with a floor).
 5. Blind posterior over (theta, eps, w0/w1) for every panel and side, with the raw IPT emulator and with the
    QMC-corrected one (additive for filling features, multiplicative for energies). twist_angle_deg is NOT used.
 6. What drives the fit (Fisher shares and drop-one-feature ablation), consistency of measurements of one device.
 7. Only then: comparison with the authors' twist angles.

    python scripts/14_task3_features_fit.py            # writes results/task3_v2/ and submissions/real_experiments_submission.csv
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))
import cascade_hunters as ch  # noqa: E402
from cascade_bayes import cascade_features as cf  # noqa: E402

OUT = ROOT / "results" / "task3_v2"
FEATS = ["reset", "branch", "pinned", "gap"]
FIT = ["branch", "gap"]        # energy scales: the features that carry (eps, w0/w1); reset/pinned are solver diagnostics
UNITS = dict(reset="nu", branch="meV", pinned="share", gap="meV")
FLOOR = dict(reset=0.05, branch=2.0, pinned=0.05, gap=3.0)          # resolution floors of the experimental features
ENERGY = {"branch", "gap"}
QMC_POINT = dict(theta=1.05, eps=6.0, w0w1=0.8)
PANELS = [  # (dataset, panel, device id, probe)
    ("wong2020", "fig1c_low_res", "Wong-A", "STM AA"),
    ("wong2020", "fig1c_high_res", "Wong-A", "STM AA"),
    ("wong2020", "fig3a", "Wong-B", "STM AB"),
    ("wong2020", "fig3b", "Wong-B", "STM AB, 9 T"),
    ("oh2021", "fig1c", "Oh-A", "STM AA"),
    ("oh2021", "fig1d", "Oh-A", "STM AA"),
    ("choi2021natphys", "fig4a", "Choi", "STM"),
    ("zhang2026", "fig1b", "Zhang", "planar tunnelling"),
    ("xiao2026", "fig4a", "Xiao", "QTM"),
    ("xiao2026", "fig4b", "Xiao", "QTM (Gamma)"),
]
PAIRS = [  # (map a, map b, why they should land at the same point)
    ("wong2020/fig1c_low_res", "oh2021/fig1c",
     "same device according to the challenge statement (Wong 2020 and Oh 2021); AA sites, measured 1.06 vs 1.13 deg"),
    ("wong2020/fig1c_high_res", "oh2021/fig1c", "as above, with the high-resolution file of Wong 2020 Fig. 1c"),
    ("wong2020/fig1c_low_res", "wong2020/fig1c_high_res", "two files of Wong 2020 Fig. 1c (device A, AA site)"),
    ("wong2020/fig3a", "wong2020/fig3b", "Wong 2020 device B, AB site, 0 T vs 9 T"),
    ("oh2021/fig1c", "oh2021/fig1d", "Oh 2021 device A, full map vs high-resolution zoom"),
]


# --------------------------------------------------------------------------------------------- helpers
def label(name):
    m = re.match(r"th([\d.]+)(?:_w([\d.]+))?_xi(\d+)_eps(\d+)", name)
    return float(m[1]), float(m[4]), float(m[2] or 0.8)


def design(theta, eps, w, kind="energy"):
    """Energy features: linear in 1/eps (guaranteed monotonic in interaction strength U ~ 1/eps, avoiding
    unphysical quadratic turn-overs at small eps), linear in theta and w0/w1 with (1/eps)*w0/w1 interaction.
    Filling features: linear in all three."""
    t = (np.asarray(theta, float) - 1.05) / 0.05
    u = 6.0 / np.asarray(eps, float)
    v = (np.asarray(w, float) - 0.8) / 0.1
    if kind == "energy":
        return np.stack([np.ones_like(t), t, u, v, u * v], axis=-1)
    return np.stack([np.ones_like(t), t, u, v], axis=-1)


class Emulator:
    """Per-feature regression on the IPT grid; NaN rows are skipped; rms = residual (model) error."""

    def __init__(self, theta, eps, w, Y: np.ndarray):
        self.coef, self.rms = [], []
        for k, fe in enumerate(FEATS):
            X = design(theta, eps, w, "energy" if fe in ENERGY else "filling")
            ok = np.isfinite(Y[:, k])
            c, *_ = np.linalg.lstsq(X[ok], Y[ok, k], rcond=None)
            r = Y[ok, k] - X[ok] @ c
            self.coef.append(c); self.rms.append(float(np.sqrt(np.sum(r ** 2) / max(ok.sum() - X.shape[1], 1))))
        self.rms = np.array(self.rms)

    def __call__(self, theta, eps, w):
        cols = [design(theta, eps, w, "energy" if fe in ENERGY else "filling") @ self.coef[k] for k, fe in enumerate(FEATS)]
        return np.stack(cols, axis=-1)


def _mean2(a, b) -> float:
    vals = [float(x) for x in (a, b) if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else np.nan


def theory_features():
    rows = []
    for r in ch.theory_index():
        f = cf.features(cf.ipt_map(r["name"]))
        th, ep, w = label(r["name"])
        v = cf.symmetric_vector(f)
        rows.append(dict(name=r["name"], kind="ipt", theta=th, eps=ep, w0w1=w, **dict(zip(FEATS, v)),
                         pinned_all=_mean2(f.get("pinned_all_h"), f.get("pinned_all_e"))))
    qmc = cf.qmc_maps()
    for key, cm in qmc.items():
        f = cf.features(cm)
        rows.append(dict(name=key, kind="qmc", **dict(zip(FEATS, cf.symmetric_vector(f))),
                         reset_h=f.get("reset_h"), reset_e=f.get("reset_e"),
                         pinned_all=_mean2(f.get("pinned_all_h"), f.get("pinned_all_e"))))
    for d in sorted((ROOT / "results" / "offgrid_dmft").iterdir()):
        if d.is_dir() and (d / "cascade_merged.npz").exists():
            cm = cf.offgrid_map(d)
            f = cf.features(cm)
            rows.append(dict(name=d.name, kind="offgrid", theta=cm.meta.get("theta"), eps=cm.meta.get("eps"),
                             w0w1=cm.meta.get("w0w1"), T_K=cm.meta.get("T_K"), terms=cm.meta.get("ipt_terms"),
                             **dict(zip(FEATS, cf.symmetric_vector(f))),
                             pinned_all=_mean2(f.get("pinned_all_h"), f.get("pinned_all_e"))))
    return pd.DataFrame(rows)


def tip_ratio_sensitivity(names=("th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps4", "th1.06_xi10_eps10"),
                          ratios=(0.1, 0.3, 1.0)) -> pd.DataFrame:
    """Do the features depend on how the tip couples to f vs c states (map = A_f + r_cf A_c)?
    r_cf = 0.1 is the default (AA site, mostly f weight); r_cf = 1 weighs c as much as f."""
    rows = []
    for name in names:
        th, ep, w = label(name)
        for r_cf in ratios:
            f = cf.features(cf.ipt_map(name, r_cf=r_cf))
            rows.append(dict(name=name, theta=th, eps=ep, w0w1=w, r_cf=r_cf, **dict(zip(FEATS, cf.symmetric_vector(f)))))
    out = pd.DataFrame(rows)
    for fe in FEATS:   # change relative to the default r_cf = 0.1 of the same cascade
        out[f"d_{fe}"] = out[fe] - out.groupby("name")[fe].transform("first")
    return out


def experiment_features():
    settings = cf.bootstrap_settings()
    central = cf.Settings()
    rows = []
    for ds, panel, dev, probe in PANELS:
        try:
            cm = cf.exp_map(ds, panel)
        except Exception as e:  # pragma: no cover
            print(f"  skip {ds}/{panel}: {e}")
            continue
        f0 = cf.features(cm, central)
        boot = {side: np.array([cf.side_vector(cf.features(cm, s), side) for s in settings]) for side in ("h", "e")}
        for side in ("h", "e"):
            v0 = cf.side_vector(f0, side)
            B = boot[side]
            row = dict(name=f"{ds}/{panel}", dataset=ds, panel=panel, device=dev, probe=probe, side=side,
                       T_K=cm.meta.get("T_K"), site=cm.meta.get("site"))
            for k, fe in enumerate(FEATS):
                col = B[:, k]
                frac = float(np.isfinite(col).mean())
                sd = float(np.nanstd(col)) if frac > 0 else np.nan
                row[fe] = v0[k] if frac >= 0.5 else np.nan
                row[f"{fe}_sigma"] = float(np.hypot(sd, FLOOR[fe])) if frac >= 0.5 else np.nan
                row[f"{fe}_found"] = frac
            row["pinned_all"] = f0.get(f"pinned_all_{side}", np.nan)
            row["e_mid"] = f0.get("e_mid", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- inference
TH = np.round(np.arange(1.00, 1.10 + 1e-9, 0.0025), 4)
EP = np.round(np.arange(2.5, 14.0 + 1e-9, 0.1), 3)
WW = np.round(np.arange(0.70, 0.90 + 1e-9, 0.0125), 4)
GT, GE, GW = np.meshgrid(TH, EP, WW, indexing="ij")


def predict_grid(emu: Emulator, bias: dict | None):
    F = emu(GT.ravel(), GE.ravel(), GW.ravel()).reshape(GT.shape + (len(FEATS),))
    if bias is not None:
        for k, fe in enumerate(FEATS):
            if fe in ENERGY:
                F[..., k] = F[..., k] * bias[fe]
            else:
                F[..., k] = F[..., k] + bias[fe]
    return F


def posterior(F, obs: np.ndarray, sig: np.ndarray, use: list[bool]):
    """obs, sig: (n_obs, n_feat). Gaussian likelihood, flat prior on the (theta, eps, w) box."""
    logL = np.zeros(F.shape[:3])
    for o, s in zip(obs, sig):
        for k in range(len(FEATS)):
            if use[k] and np.isfinite(o[k]) and np.isfinite(s[k]):
                logL -= 0.5 * ((F[..., k] - o[k]) / s[k]) ** 2
    p = np.exp(logL - logL.max())
    return p / p.sum(), logL


def summarize(p):
    out = {}
    for name, G in (("theta", GT), ("eps", GE), ("w0w1", GW)):
        m = float((p * G).sum()); sd = float(np.sqrt((p * (G - m) ** 2).sum()))
        axis_vals = {"theta": TH, "eps": EP, "w0w1": WW}[name]
        marg = p.sum(axis=tuple(i for i in range(3) if i != ["theta", "eps", "w0w1"].index(name)))
        cdf = np.cumsum(marg)
        lo = float(axis_vals[np.searchsorted(cdf, 0.16)]); hi = float(axis_vals[min(np.searchsorted(cdf, 0.84), len(axis_vals) - 1)])
        out[name] = m; out[f"{name}_sigma"] = sd; out[f"{name}_lo68"] = lo; out[f"{name}_hi68"] = hi
    i = np.unravel_index(np.argmax(p), p.shape)
    out.update(theta_map=float(TH[i[0]]), eps_map=float(EP[i[1]]), w0w1_map=float(WW[i[2]]))
    return out


def prior_sd():
    p = np.ones(GT.shape) / GT.size
    return {k: summarize(p)[f"{k}_sigma"] for k in ("theta", "eps", "w0w1")}


def bhattacharyya(p, q):
    return float(np.sum(np.sqrt(p * q)))


def _predict(p, F, k, msig):
    """Posterior predictive mean and sd of feature k (emulator spread under p plus model error)."""
    m = float((p * F[..., k]).sum())
    return m, float(np.sqrt((p * (F[..., k] - m) ** 2).sum() + msig[k] ** 2))


def predictive_checks(stm: pd.DataFrame, models) -> pd.DataFrame:
    """Out-of-sample tests. With 2 effective parameters (eps, w0/w1) the energy fit has ~1 dof, so a small chi2 is
    not evidence by itself. Instead each check fits on some features and predicts one it never saw:
      gap_from_branch : fit both branch energies -> predict the CNP gap;
      branch_from_gap : fit the CNP gap -> predict the side-averaged branch energy;
      reset / pinned  : fit the energies (the Task 3 fit) -> predict the filling features (side-averaged).
    z = (observed - predicted) / sqrt(sd_pred^2 + sigma_obs^2)."""
    ib, ig = FEATS.index("branch"), FEATS.index("gap")
    rows = []
    for name, g in stm.groupby("name", sort=False):
        obs = g[FEATS].values.astype(float)
        sig_obs = g[[f + "_sigma" for f in FEATS]].values.astype(float)
        for mode, F, msig in models:
            sig = np.hypot(sig_obs, msig[None, :])
            obs1 = obs.copy()
            obs1[1:, ig] = np.nan                           # the gap is shared by both sides
            tests = []
            if np.isfinite(obs[:, ib]).any() and np.isfinite(obs[0, ig]):
                p, _ = posterior(F, obs1, sig, [fe == "branch" for fe in FEATS])
                tests.append(("gap_from_branch", p, ig, obs[0, ig], sig_obs[0, ig]))
                p, _ = posterior(F, obs1, sig, [fe == "gap" for fe in FEATS])
                b = obs[:, ib][np.isfinite(obs[:, ib])]
                sb = sig_obs[:, ib][np.isfinite(obs[:, ib])]
                tests.append(("branch_from_gap", p, ib, float(b.mean()), float(np.sqrt(np.sum(sb ** 2))) / len(sb)))
            p_e, _ = posterior(F, obs1, sig, [fe in FIT for fe in FEATS])
            for fe in ("reset", "pinned"):
                k = FEATS.index(fe)
                ok = np.isfinite(obs[:, k])
                if ok.any():
                    tests.append((fe, p_e, k, float(obs[ok, k].mean()), float(np.sqrt(np.sum(sig_obs[ok, k] ** 2))) / ok.sum()))
            for check, p, k, o, so in tests:
                m, sd = _predict(p, F, k, msig)
                rows.append(dict(name=name, mode=mode, check=check, observed=o, sigma_obs=so, predicted=m,
                                 sd_pred=sd, z=(o - m) / float(np.hypot(sd, so))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1] theory features ...", flush=True)
    th = theory_features()
    th.to_csv(OUT / "features_theory.csv", index=False)
    ipt = th[th.kind == "ipt"].reset_index(drop=True)
    print(ipt[FEATS].describe().round(3).to_string())
    print("[1b] sensitivity to the tip's f/c coupling ratio ...", flush=True)
    tr = tip_ratio_sensitivity()
    tr.to_csv(OUT / "tip_ratio_sensitivity.csv", index=False)
    print(tr[["name", "r_cf"] + FEATS].round(3).to_string(index=False))

    print("[2] solver bias at the QMC point ...", flush=True)
    nb = ipt[(ipt.eps == 6.0) & (ipt.w0w1 == 0.8) & (ipt.theta.isin([1.04, 1.06]))]
    f_ipt = nb[FEATS].mean().to_dict()
    qmc = th[th.kind == "qmc"].set_index("name")
    f_qmc = qmc.loc["qmc_thf_11p6K", FEATS].to_dict()
    bias = {fe: (f_qmc[fe] / f_ipt[fe] if fe in ENERGY else f_qmc[fe] - f_ipt[fe]) for fe in FEATS}
    off = th[th.kind == "offgrid"].set_index("name")
    solver = dict(point=QMC_POINT, ipt_grid=f_ipt, qmc=f_qmc, bias_qmc_over_ipt=bias,
                  qmc_strain=qmc.loc["qmc_thf_strain_11p6K", FEATS].to_dict() if "qmc_thf_strain_11p6K" in qmc.index else None,
                  qmc_46K=qmc.loc["qmc_thf_46p4K", FEATS].to_dict() if "qmc_thf_46p4K" in qmc.index else None,
                  offgrid={k: off.loc[k, FEATS].to_dict() for k in off.index})
    (OUT / "solver_bias.json").write_text(json.dumps(solver, indent=1, default=float))
    print(json.dumps(solver, indent=1, default=lambda x: round(float(x), 3))[:2500])

    print("[3] emulator ...", flush=True)
    Y = ipt[FEATS].values.astype(float).copy()
    emu = Emulator(ipt.theta.values, ipt.eps.values, ipt.w0w1.values, Y)
    # sensitivities: change of each feature across the grid range of each parameter, in units of its model error
    sens = {}
    for k, fe in enumerate(FEATS):
        base = emu(1.05, 6.0, 0.8)[k]
        sens[fe] = dict(
            d_theta_1p00_to_1p10=float(emu(1.10, 6.0, 0.8)[k] - emu(1.00, 6.0, 0.8)[k]),
            d_eps_4_to_10=float(emu(1.05, 10.0, 0.8)[k] - emu(1.05, 4.0, 0.8)[k]),
            d_w_0p7_to_0p9=float(emu(1.05, 6.0, 0.9)[k] - emu(1.05, 6.0, 0.7)[k]),
            emulator_rms=float(emu.rms[k]), value_at_qmc_point=float(base), solver_bias_qmc_minus_ipt=float(f_qmc[fe] - f_ipt[fe]))
    pd.DataFrame(sens).T.to_csv(OUT / "feature_sensitivity.csv")
    print(pd.DataFrame(sens).T.round(3).to_string())

    print("[4] experimental features (31 analysis variants each) ...", flush=True)
    ex = experiment_features()
    ex.to_csv(OUT / "features_experiment.csv", index=False)
    print(ex[["name", "side"] + FEATS + [f + "_sigma" for f in FEATS]].round(3).to_string())

    print("[5] blind posteriors ...", flush=True)
    F_raw = predict_grid(emu, None)
    F_cor = predict_grid(emu, bias)
    # model error: emulator rms + 30 % of the solver correction (its own uncertainty)
    model_sig_raw = np.array([emu.rms[k] for k in range(len(FEATS))])
    corr_unc = np.array([abs(f_qmc[fe] - f_ipt[fe]) * 0.3 for fe in FEATS])
    model_sig_cor = np.hypot(model_sig_raw, corr_unc)
    psd = prior_sd()
    fits, posts = [], {}
    stm = ex[ex.probe.str.startswith("STM")]
    for name, g in stm.groupby("name", sort=False):
        for mode, F, msig in (("raw", F_raw, model_sig_raw), ("qmc", F_cor, model_sig_cor)):
            for sides in (("h", "e"), ("h",), ("e",)):
                gg = g[g.side.isin(sides)]
                obs = gg[FEATS].values.astype(float)
                sig = np.hypot(gg[[f + "_sigma" for f in FEATS]].values.astype(float), msig[None, :])
                # the CNP gap is shared by both sides: count it once
                if len(sides) == 2:
                    obs[1:, FEATS.index("gap")] = np.nan
                n_used = int(np.isfinite(obs).sum())
                if n_used == 0:
                    continue
                use = [fe in FIT for fe in FEATS]
                if not any(np.isfinite(obs[:, k]).any() for k in range(len(FEATS)) if use[k]):
                    continue
                n_used = int(sum(np.isfinite(obs[:, k]).sum() for k in range(len(FEATS)) if use[k]))
                p, logL = posterior(F, obs, sig, use)
                s = summarize(p)
                chi2_min = float(-2 * logL.max())
                # Orthogonal decomposition for joint (h+e) fit: symmetric energy scale chi2_sym + PH asymmetry chi2_asym
                chi2_sym, chi2_asym, branch_asym = np.nan, np.nan, np.nan
                if len(sides) == 2:
                    bi = FEATS.index("branch")
                    gi = FEATS.index("gap")
                    bh, be = obs[0, bi], obs[1, bi]
                    sh, se = sig[0, bi], sig[1, bi]
                    if np.isfinite(bh) and np.isfinite(be):
                        branch_asym = float(0.5 * (be - bh))
                        # Variance of (be - bh) using only per-side measurement/emulator variance
                        chi2_asym = float((be - bh) ** 2 / (sh ** 2 + se ** 2))
                        # Symmetric branch observation (mean of h and e)
                        obs_sym = np.array([[np.nan, 0.5 * (bh + be), np.nan, obs[0, gi]]])
                        sig_sym = np.array([[np.nan, float(np.hypot(0.5 * np.hypot(gg.iloc[0]["branch_sigma"], gg.iloc[1]["branch_sigma"]), msig[bi])),
                                             np.nan, sig[0, gi]]])
                        _, logL_sym = posterior(F, obs_sym, sig_sym, use)
                        chi2_sym = float(-2 * logL_sym.max())
                    else:
                        chi2_sym = chi2_min
                        chi2_asym = 0.0
                row = dict(name=name, device=g.device.iloc[0], probe=g.probe.iloc[0], mode=mode, sides="+".join(sides),
                           n_features=n_used, chi2_min=chi2_min, chi2_sym=chi2_sym, chi2_asym=chi2_asym,
                           branch_asym_meV=branch_asym, e_mid_meV=float(gg.iloc[0].get("e_mid", np.nan)), **s)
                for k in ("theta", "eps", "w0w1"):
                    row[f"{k}_info_gain"] = psd[k] / max(s[f"{k}_sigma"], 1e-9)
                # drivers: drop-one-feature ablation (posterior sd ratio) for the joint fit
                if len(sides) == 2 and mode == "qmc":
                    for k, fe in enumerate(FEATS):
                        if fe not in FIT:
                            continue
                        use2 = [(j != k) and (FEATS[j] in FIT) for j in range(len(FEATS))]
                        p2, _ = posterior(F, obs, sig, use2)
                        s2 = summarize(p2)
                        for par in ("theta", "eps", "w0w1"):
                            row[f"drop_{fe}_{par}_sd"] = s2[f"{par}_sigma"]
                    posts[name] = p
                    # what the only theta-sensitive feature would say: theta from the reset offsets alone
                    for m2, F2, ms2 in (("raw", F_raw, model_sig_raw), ("qmc", F_cor, model_sig_cor)):
                        sig2 = np.hypot(gg[[f + "_sigma" for f in FEATS]].values.astype(float), ms2[None, :])
                        p3, _ = posterior(F2, gg[FEATS].values.astype(float), sig2, [fe == "reset" for fe in FEATS])
                        s3 = summarize(p3)
                        row[f"theta_from_reset_{m2}"] = s3["theta"]; row[f"theta_from_reset_{m2}_sigma"] = s3["theta_sigma"]
                fits.append(row)
    fits = pd.DataFrame(fits)
    fits.to_csv(OUT / "fits.csv", index=False)
    show = fits[fits.sides == "h+e"][["name", "mode", "n_features", "chi2_min", "theta", "theta_sigma", "eps", "eps_sigma",
                                      "w0w1", "w0w1_sigma", "theta_info_gain", "eps_info_gain", "w0w1_info_gain"]]
    print(show.round(3).to_string())

    print("[6] consistency of measurements of one device ...", flush=True)
    cons = []
    J = fits[(fits.sides == "h+e") & (fits["mode"] == "qmc")].set_index("name")
    for a, b, why in PAIRS:
        if a in posts and b in posts:
            row = dict(pair=f"{a} vs {b}", bhattacharyya=bhattacharyya(posts[a], posts[b]))
            for k in ("theta", "eps", "w0w1"):
                row[f"d_{k}_over_sigma"] = float(abs(J.loc[a, k] - J.loc[b, k]) / np.hypot(J.loc[a, f"{k}_sigma"], J.loc[b, f"{k}_sigma"]))
            Jr = fits[(fits.sides == "h+e") & (fits["mode"] == "raw")].set_index("name")
            row["d_eps_over_sigma_raw_ipt"] = float(abs(Jr.loc[a, "eps"] - Jr.loc[b, "eps"])
                                                    / np.hypot(Jr.loc[a, "eps_sigma"], Jr.loc[b, "eps_sigma"]))
            row["why"] = why
            cons.append(row)
    cons = pd.DataFrame(cons)
    cons.to_csv(OUT / "consistency.csv", index=False)
    print(cons.round(3).to_string())

    print("[6b] posterior predictive checks on held-out features ...", flush=True)
    pred = predictive_checks(stm, (("raw", F_raw, model_sig_raw), ("qmc", F_cor, model_sig_cor)))
    pred.to_csv(OUT / "predictive_checks.csv", index=False)
    print(pred.round(3).to_string())
    summ = (pred.groupby(["check", "mode"])["z"]
            .agg(n="count", mean_z="mean", rms_z=lambda z: float(np.sqrt(np.mean(np.square(z)))),
                 within_2sigma=lambda z: float(np.mean(np.abs(z) <= 2.0))).reset_index())
    summ.to_csv(OUT / "predictive_checks_summary.csv", index=False)
    print(summ.round(3).to_string())

    print("[7] post-hoc comparison with the authors' twist angles ...", flush=True)
    meas = {}
    for ds, panel, *_ in PANELS:
        try:
            meas[f"{ds}/{panel}"] = ch.load_experiment(ds, panel)["panel_meta"].get("twist_angle_deg")
        except Exception:
            meas[f"{ds}/{panel}"] = None
    J = J.reset_index()
    J["twist_angle_deg_measured"] = J.name.map(meas)
    J["theta_z"] = (J.theta - J.twist_angle_deg_measured.astype(float)) / J.theta_sigma
    J.to_csv(OUT / "fits_joint_qmc_with_measured_theta.csv", index=False)
    print(J[["name", "theta", "theta_sigma", "theta_lo68", "theta_hi68", "twist_angle_deg_measured", "theta_z", "theta_info_gain"]].round(3).to_string())

    # second CSV of the submission (real experiments)
    sub = J[["name", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma", "eps_lo68", "eps_hi68",
             "chi2_min", "chi2_sym", "chi2_asym", "branch_asym_meV", "n_features"]].copy()
    raw = fits[(fits.sides == "h+e") & (fits["mode"] == "raw")].set_index("name")
    sub["eps_ipt_raw"] = sub.name.map(raw.eps); sub["eps_ipt_raw_sigma"] = sub.name.map(raw.eps_sigma)
    # dof: the energy fit has 2 effective parameters (eps, w0/w1; theta is inert, see feature_sensitivity.csv)
    sub["dof"] = (sub["n_features"] - 2).clip(lower=0)
    # the IPT grid spans eps = 4-10: flag posteriors that lean on the emulator below the grid
    sub["eps_below_grid"] = sub["eps_lo68"] < 4.0
    sub.insert(0, "panel", sub.name.str.split("/").str[1]); sub.insert(0, "dataset", sub.name.str.split("/").str[0])
    sub = sub.drop(columns=["name"]).round(4)
    sub.to_csv(ROOT / "submissions" / "real_experiments_submission.csv", index=False)

    print("[8] multimodal cross-checks (QTM momentum, mu(nu) sawtooth) ...", flush=True)
    mm_rows = []
    # (a) Xiao 2026 QTM flat-band vs Gamma-point (values computed here, not typed in)
    xq = {pan: ex[ex.name == f"xiao2026/{pan}"] for pan in ("fig4a", "fig4b")}
    if all(len(g) for g in xq.values()):
        a, b = xq["fig4a"], xq["fig4b"]
        cmp_txt = (f"flat-band panel: gap {a.gap.iloc[0]:.0f} meV, pinned {a.pinned.mean():.2f}; "
                   f"Gamma-point panel: gap {b.gap.iloc[0]:.0f} meV, pinned {b.pinned.mean():.2f}")
        for pan, desc in [("fig4a", "QTM flat-band (AA/K)"), ("fig4b", "QTM Gamma-point (c-band)")]:
            g = xq[pan]
            mm_rows.append(dict(dataset="xiao2026", panel=pan, modality=desc, metric="gap_meV / pinned",
                                value=f"{g.gap.iloc[0]:.1f} meV / {g.pinned.mean():.2f}", comparison=cmp_txt))
    # (b) Zhang 2026 chemical potential mu(nu) sawtooth at T=11.5 K (matching IPT 11.6 K)
    ez = ch.load_experiment("zhang2026", "fig2c_mu")
    ti = int(np.argmin(np.abs(ez["T_K"] - 11.6)))
    ok = np.isfinite(ez["nu"]) & np.isfinite(ez["mu_meV"][ti]) & (np.abs(ez["nu"]) <= 3.65)
    nu_z, mu_z = ez["nu"][ok], ez["mu_meV"][ti][ok]
    p_z = np.polyfit(nu_z, mu_z, 1)
    saw_z = mu_z - np.polyval(p_z, nu_z)
    def sawtooth(src_p):
        z = np.load(src_p)
        nu_p = (z["nu_pos"] if "nu_pos" in z.files else z["nu"]).astype(float)
        mu_p = (z["mu_pos"] if "mu_pos" in z.files else z["mu"]).astype(float)
        neg = nu_p > 1e-6
        nu_f = np.concatenate([-nu_p[neg][::-1], nu_p])
        mu_f = np.concatenate([-mu_p[neg][::-1], mu_p])
        m_i = np.interp(nu_z, nu_f, mu_f)
        p_t = np.polyfit(nu_z, m_i, 1)
        return float(np.corrcoef(saw_z, m_i - np.polyval(p_t, nu_z))[0, 1]), float(p_t[0])

    # the whole grid first: the best of 86 correlations is a post-hoc pick, so report the distribution
    grid_r = {r["name"]: sawtooth(ch.data_dir() / "theory" / "ipt" / f"{r['name']}.npz")[0] for r in ch.theory_index()}
    rr = np.array(list(grid_r.values()))
    best = max(grid_r, key=grid_r.get)
    mm_rows.append(dict(dataset="zhang2026", panel="fig2c_mu (T=11.5K)", modality="Compressibility mu(nu)",
                        metric="sawtooth_r over all 86 IPT grid cascades",
                        value=f"median {np.median(rr):.3f}, range {rr.min():.3f}..{rr.max():.3f}",
                        comparison=f"best grid cascade {best} (post-hoc pick out of 86, not a fit)"))
    for lbl, src_p in [
        ("IPT grid (1.06°, eps=6)", ch.data_dir() / "theory" / "ipt" / "th1.06_xi10_eps6.npz"),
        ("Off-grid +H_U2 (1.05°, eps=6)", ROOT / "results" / "offgrid_dmft" / "offgrid_th1.05_eps6_T11.6K_u2" / "cascade_merged.npz"),
    ]:
        if not src_p.exists():
            continue
        r_saw, slope_t = sawtooth(src_p)
        mm_rows.append(dict(
            dataset="zhang2026", panel="fig2c_mu (T=11.5K)", modality="Compressibility mu(nu)",
            metric=f"sawtooth_r / slope_ratio ({lbl})",
            value=f"r = {r_saw:.3f} / {p_z[0] / slope_t:.3f}",
            comparison=(f"linear background: exp {p_z[0]:.2f} vs theory {slope_t:.1f} meV per unit filling "
                        f"(not modelled here); the sawtooth after removing it is compared"),
        ))
    df_mm = pd.DataFrame(mm_rows)
    df_mm.to_csv(OUT / "multimodal_crosscheck.csv", index=False)
    print(df_mm[["dataset", "panel", "metric", "value"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
