"""Calibrated per-case uncertainties for the Task 2 submission.

Two independent estimators are combined by Bayesian model averaging (equal weights):
  * the physics inverter V2: profile likelihood with an unknown noise variance,
    log p_k = -(N_eff / 2) * log(L_k / L_min), with N_eff = number of gate columns
    (each column has its own profiled scale, so columns are the independent units);
  * the amortised SBI classifier, represented by its MAP cascade (its raw class probabilities are much softer
    than its validated accuracy, so they are used only through the MAP).
Sigmas are the marginal posterior standard deviations of (theta, eps, w0/w1), added in quadrature to a floor of a
quarter of the grid step (theta 0.005 deg, eps 0.25, w0/w1 0.025).  The point estimate stays the V2 MAP, which
is the validated estimator (dev 60/60, val360 360/360, extreme60 60/60 exact).

The 2-sigma coverage (the organisers' definition: |dtheta| <= 2 sigma_theta and |deps| <= 2 sigma_eps) is checked on
every labelled split before the test CSV is written.

    python scripts/13_calibrated_sigmas.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))
import cascade_hunters as ch  # noqa: E402

FLOOR = dict(theta=0.005, eps=0.25, w0w1=0.025)
W_SBI = 0.5


def grid():
    rows = ch.theory_index()
    names = [r["name"] for r in rows]
    lab = [ch._pseudo_set.label(n) if hasattr(ch, "_pseudo_set") else None for n in names]
    if lab[0] is None:  # fallback parser
        import re
        lab = []
        for n in names:
            m = re.match(r"th([\d.]+)(?:_w([\d.]+))?_xi(\d+)_eps(\d+)", n)
            lab.append(dict(theta=float(m[1]), w0w1=float(m[2] or 0.8), eps=float(m[4])))
    th = np.array([l["theta"] for l in lab]); ep = np.array([l["eps"] for l in lab]); w = np.array([l["w0w1"] for l in lab])
    return names, th, ep, w


def v2_posterior(losses: np.ndarray, n_eff: float) -> np.ndarray:
    lr = np.log(np.maximum(losses, 1e-300) / np.min(losses, axis=1, keepdims=True))
    logp = -0.5 * n_eff * lr
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def onehot_map(P: np.ndarray) -> np.ndarray:
    out = np.zeros_like(P)
    out[np.arange(P.shape[0]), np.argmax(P, axis=1)] = 1.0
    return out


def summarize(post: np.ndarray, th, ep, w, map_idx: np.ndarray) -> pd.DataFrame:
    out = []
    for i in range(post.shape[0]):
        p = post[i]
        j = map_idx[i]
        sd = {}
        for key, arr in (("theta", th), ("eps", ep), ("w0w1", w)):
            var = float(np.sum(p * (arr - arr[j]) ** 2))  # spread around the reported (MAP) value
            sd[key] = float(np.sqrt(var + FLOOR[key] ** 2))
        out.append(dict(theta=th[j], eps=ep[j], w0w1=w[j], theta_sigma=sd["theta"], eps_sigma=sd["eps"],
                        w0w1_sigma=sd["w0w1"], p_map=float(p[j])))
    return pd.DataFrame(out)


def coverage(df: pd.DataFrame, truth: pd.DataFrame) -> dict:
    dt = np.abs(df.theta.values - truth.true_theta.values)
    de = np.abs(df.eps.values - truth.true_eps.values)
    cov = (dt <= 2 * df.theta_sigma.values + 1e-9) & (de <= 2 * df.eps_sigma.values + 1e-9)
    exact = (dt < 1e-6) & (de < 1e-6) & (np.abs(df.w0w1.values - truth.true_w.values) < 1e-6)
    return dict(n=len(df), exact=float(exact.mean()), cover2s=float(cov.mean()),
                med_sig_theta=float(np.median(df.theta_sigma)), med_sig_eps=float(np.median(df.eps_sigma)))


def main():
    names, th, ep, w = grid()
    assert len(names) == 86
    n_eff = 101.0  # gate columns of the Wong 2020 low-res grid used by all pseudo-experiments
    report = {}
    for split in ("dev", "val360", "extreme60"):
        L = np.load(ROOT / "results" / f"v2_{split}_losses.npy")
        P_sbi = np.load(ROOT / "results" / "sbi" / f"sbi_{split}_probs.npy")
        det = pd.read_csv(ROOT / "results" / f"v2_{split}_details.csv")
        map_idx = np.argmin(L, axis=1)
        assert all(names[k] == c for k, c in zip(map_idx, det.pred_c)), "bank order mismatch"
        post = (1 - W_SBI) * v2_posterior(L, n_eff) + W_SBI * onehot_map(P_sbi)
        df = summarize(post, th, ep, w, map_idx)
        report[split] = coverage(df, det)
        for lev in ("easy", "medium", "hard"):
            m = (det.level == lev).values
            if not m.any():
                continue
            report[f"{split}:{lev}"] = coverage(df[m].reset_index(drop=True), det[m].reset_index(drop=True))
    print(pd.DataFrame(report).T.round(4).to_string())

    # ---- test split ----
    L = np.load(ROOT / "results" / "v2_test_losses.npy")
    P_sbi = np.load(ROOT / "results" / "sbi" / "sbi_test_probs.npy")
    det = pd.read_csv(ROOT / "results" / "v2_test_details.csv")
    map_idx = np.argmin(L, axis=1)
    assert all(names[k] == c for k, c in zip(map_idx, det.cascade)), "bank order mismatch (test)"
    post = (1 - W_SBI) * v2_posterior(L, n_eff) + W_SBI * onehot_map(P_sbi)
    df = summarize(post, th, ep, w, map_idx)
    df.insert(0, "id", det.id.values)
    sub = df[["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]].copy()
    sub["theta"] = sub.theta.round(2); sub["eps"] = sub.eps.round(1); sub["w0w1"] = sub.w0w1.round(2)
    for c in ("theta_sigma", "eps_sigma", "w0w1_sigma"):
        sub[c] = sub[c].round(4)
    old = pd.read_csv(ROOT / "submissions" / "test_submission.csv")
    same = (old.set_index("id")[["theta", "eps", "w0w1"]].sort_index()
            .equals(sub.set_index("id")[["theta", "eps", "w0w1"]].sort_index()))
    print(f"point estimates unchanged vs previous submission: {same}")
    assert sub.isna().sum().sum() == 0 and len(sub) == 240
    sub.to_csv(ROOT / "submissions" / "test_submission.csv", index=False)
    wide = sub[sub.theta_sigma >= 0.0099]
    print(f"test: median sigma_theta={sub.theta_sigma.median():.4f}, sigma_eps={sub.eps_sigma.median():.3f}; "
          f"{len(wide)} cases with sigma_theta >= 0.01 (two estimators disagree): {', '.join(wide.id)}")

    # dev submission with the same rule (for the official scorer)
    L = np.load(ROOT / "results" / "v2_dev_losses.npy")
    P_sbi = np.load(ROOT / "results" / "sbi" / "sbi_dev_probs.npy")
    det = pd.read_csv(ROOT / "results" / "v2_dev_details.csv")
    post = (1 - W_SBI) * v2_posterior(L, n_eff) + W_SBI * onehot_map(P_sbi)
    df = summarize(post, th, ep, w, np.argmin(L, axis=1))
    df.insert(0, "id", det.id.values)
    dsub = df[["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]].round(4)
    dsub.to_csv(ROOT / "submissions" / "dev_submission.csv", index=False)
    print("wrote submissions/test_submission.csv and submissions/dev_submission.csv")


if __name__ == "__main__":
    main()
