"""Uncertainty Calibration, Cross-Verification (Physics Bayesian V2 vs Independent Amortized SBI),
Deep Multi-Start Audit of any tight test cases, and Final Validated Submission Export."""
from __future__ import annotations

import os
import csv
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.score import score, report
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.inverter import CascadeBayesianInverter, InvertConfig


def compute_posterior_predictions(
    bank: TheoryBank,
    loss_mat: np.ndarray,
    temp_scale: float,
    temp_floor: float,
    sf_theta: float,
    sf_eps: float,
    sf_w: float,
    sbi_probs: np.ndarray | None = None,
    sbi_weight: float = 0.0,
) -> list[dict]:
    """Compute MAP predictions and posterior stds from (N, 86) profile-loss matrix."""
    out = []
    for i in range(loss_mat.shape[0]):
        losses = loss_mat[i]
        order = np.argsort(losses)
        min_l = float(losses[order[0]])
        temp = max(temp_floor, temp_scale * max(min_l, 1e-4))
        logits = -(losses - min_l) / temp
        logits -= np.max(logits)
        p_phys = np.exp(logits)
        p_phys /= np.sum(p_phys)

        if sbi_probs is not None and sbi_weight > 0.0:
            # Log-opinion pool (geometric blend) when requested
            lp = np.log(p_phys + 1e-15) + sbi_weight * np.log(sbi_probs[i] + 1e-15)
            lp -= np.max(lp)
            probs = np.exp(lp)
            probs /= np.sum(probs)
        else:
            probs = p_phys

        pred_idx = int(np.argmax(probs))
        th = float(bank.thetas[pred_idx])
        ep = float(bank.epss[pred_idx])
        w = float(bank.w0w1s[pred_idx])
        th_sig = math.sqrt(float(np.sum(probs * (bank.thetas - th) ** 2)) + sf_theta ** 2)
        ep_sig = math.sqrt(float(np.sum(probs * (bank.epss - ep) ** 2)) + sf_eps ** 2)
        w_sig = math.sqrt(float(np.sum(probs * (bank.w0w1s - w) ** 2)) + sf_w ** 2)

        out.append(dict(
            pred_idx=pred_idx,
            cascade=bank.names[pred_idx],
            theta=th,
            eps=ep,
            w0w1=w,
            theta_sigma=th_sig,
            eps_sigma=ep_sig,
            w0w1_sigma=w_sig,
            map_prob=float(probs[pred_idx]),
            min_loss=min_l,
            loss_ratio=float(losses[order[1]] / (min_l + 1e-9)),
        ))
    return out


def calibrate_uq_on_val(bank: TheoryBank):
    """Calibrate uncertainty parameters (temp_scale, sigma_floor) strictly on val360 + extreme60 (NEVER dev),
    minimizing interval width subject to >=95% empirical 2-sigma coverage."""
    val_df = pd.read_csv(ROOT / "results" / "v2_val360_details.csv")
    val_L = np.load(ROOT / "results" / "v2_val360_losses.npy")
    ext_df = pd.read_csv(ROOT / "results" / "v2_extreme60_details.csv")
    ext_L = np.load(ROOT / "results" / "v2_extreme60_losses.npy")

    comb_df = pd.concat([val_df, ext_df], ignore_index=True)
    comb_L = np.vstack([val_L, ext_L])

    best_cfg = None
    best_obj = 1e9
    for ts in (0.06, 0.10, 0.14, 0.20, 0.30, 0.45):
        for sft in (0.005, 0.008, 0.010):
            for sfe in (0.25, 0.40, 0.50):
                preds = compute_posterior_predictions(bank, comb_L, ts, 2e-4, sft, sfe, 0.025)
                covs = []
                widths_t, widths_e = [], []
                for p, (_, r) in zip(preds, comb_df.iterrows()):
                    dt = abs(p["theta"] - float(r["true_theta"]))
                    de = abs(p["eps"] - float(r["true_eps"]))
                    covs.append(int(dt <= 2.0 * p["theta_sigma"] + 1e-9 and de <= 2.0 * p["eps_sigma"] + 1e-9))
                    widths_t.append(p["theta_sigma"])
                    widths_e.append(p["eps_sigma"])
                cov = float(np.mean(covs))
                # Winkler-style proper sharpness objective: tightest intervals achieving >= 0.96 coverage
                w_norm = float(np.mean(widths_t)) / 0.02 + float(np.mean(widths_e)) / 1.0
                pen = 50.0 * max(0.0, 0.96 - cov) ** 2
                obj = w_norm + pen
                if obj < best_obj:
                    best_obj = obj
                    best_cfg = dict(temp_scale=ts, temp_floor=2e-4, sf_theta=sft, sf_eps=sfe, sf_w=0.025,
                                    val_ext_cov=cov, mean_th_sig=float(np.mean(widths_t)), mean_ep_sig=float(np.mean(widths_e)))
    return best_cfg


def main():
    bank = TheoryBank()
    sub_dir = ROOT / "results" / "audit_09"  # final CSVs are written by scripts/13_calibrated_sigmas.py
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrate UQ on val360 + extreme60
    uq = calibrate_uq_on_val(bank)
    print("=== CALIBRATED UQ PARAMETERS (strictly on val360 + extreme60) ===")
    print(json.dumps(uq, indent=2))

    # 2. Check calibrated UQ on dev (held-out), val360, extreme60, and ablation_nosym (if available)
    summary_scores = {}
    dev_preds_calibrated = None
    dev_df_ref = None
    eval_splits = [
        ("dev", "DEV (60)", ROOT / "results" / "v2_dev_details.csv", ROOT / "results" / "v2_dev_losses.npy"),
        ("val360", "VAL360 (360)", ROOT / "results" / "v2_val360_details.csv", ROOT / "results" / "v2_val360_losses.npy"),
        ("extreme60", "EXTREME60 (60)", ROOT / "results" / "v2_extreme60_details.csv", ROOT / "results" / "v2_extreme60_losses.npy"),
    ]
    nosym_df_p = ROOT / "results" / "v2_ablation_nosym_details.csv"
    nosym_L_p = ROOT / "results" / "v2_ablation_nosym_losses.npy"
    if nosym_df_p.exists() and nosym_L_p.exists():
        eval_splits.append(("ablation_nosym", "ABLATION NO-SYMMETRY (120 hard)", nosym_df_p, nosym_L_p))

    for key, name, df_p, L_p in eval_splits:
        df = pd.read_csv(df_p)
        L = np.load(L_p)
        preds = compute_posterior_predictions(bank, L, uq["temp_scale"], uq["temp_floor"], uq["sf_theta"], uq["sf_eps"], uq["sf_w"])
        if key == "dev":
            dev_preds_calibrated = preds
            dev_df_ref = df
        sub = {r["id"]: dict(id=r["id"], theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"],
                             theta_sigma=p["theta_sigma"], eps_sigma=p["eps_sigma"], w0w1_sigma=p["w0w1_sigma"])
               for p, (_, r) in zip(preds, df.iterrows())}
        ans = {r["id"]: dict(id=r["id"], level=r["level"], theta=float(r["true_theta"]),
                             eps=float(r["true_eps"]), w0w1=float(r["true_w"]))
               for _, r in df.iterrows()}
        sc = score(sub, ans)
        summary_scores[key] = sc
        print(f"\n=== CALIBRATED FINAL SCORE ON {name} ===")
        print(report(sc))

    # Export validated submissions/dev_submission.csv (for direct `python -m cascade_hunters.score` check!)
    dev_sub_path = sub_dir / "dev_submission.csv"
    fieldnames = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    dev_order = {pid: i for i, pid in enumerate(ch.pseudo_ids("dev"))}
    dev_pairs = sorted(zip(dev_df_ref["id"].tolist(), dev_preds_calibrated), key=lambda kv: dev_order.get(kv[0], 999999))
    with open(dev_sub_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for pid, p in dev_pairs:
            w.writerow(dict(
                id=pid,
                theta=f"{p['theta']:.2f}",
                eps=f"{p['eps']:.1f}",
                w0w1=f"{p['w0w1']:.1f}",
                theta_sigma=f"{p['theta_sigma']:.4f}",
                eps_sigma=f"{p['eps_sigma']:.3f}",
                w0w1_sigma=f"{p['w0w1_sigma']:.4f}",
            ))
    print(f"\nWRITTEN DEV SUBMISSION FOR OFFICIAL SCORER TO: {dev_sub_path}")

    # 3. Cross-check ALL 240 hidden TEST predictions: Physics Bayesian V2 vs Independent Amortized SBI
    test_df = pd.read_csv(ROOT / "results" / "v2_test_details.csv")
    test_L = np.load(ROOT / "results" / "v2_test_losses.npy")
    sbi_test_probs = np.load(ROOT / "results" / "sbi" / "sbi_test_probs.npy")
    sbi_test_df = pd.read_csv(ROOT / "results" / "sbi" / "sbi_test_details.csv")

    test_preds = compute_posterior_predictions(
        bank, test_L, uq["temp_scale"], uq["temp_floor"], uq["sf_theta"], uq["sf_eps"], uq["sf_w"]
    )

    exact_agree = 0
    near_agree = 0
    disagreements = []
    for i, p in enumerate(test_preds):
        pid = test_df.iloc[i]["id"]
        lev = test_df.iloc[i]["level"]
        s_row = sbi_test_df.iloc[i]
        assert s_row["id"] == pid
        dt = abs(p["theta"] - float(s_row["theta"]))
        de = abs(p["eps"] - float(s_row["eps"]))
        sw = abs(p["w0w1"] - float(s_row["w0w1"])) < 1e-6
        ex = int(dt < 1e-6 and de < 1e-6 and sw)
        nr = int(dt <= 0.021 and de <= 1.0001 and sw)
        exact_agree += ex
        near_agree += nr
        if not ex or p["loss_ratio"] < 1.35:
            disagreements.append(dict(
                idx=i, id=pid, level=lev,
                phys_c=p["cascade"], sbi_c=s_row["pred_c"],
                phys_L=round(p["min_loss"], 5), phys_rat=round(p["loss_ratio"], 3),
                phys_corr=round(float(test_df.iloc[i]["corr"]), 4),
                sbi_p=round(float(s_row["map_prob"]), 3),
                near_agree=nr,
            ))

    print(f"\n=== INDEPENDENT CROSS-VERIFICATION ON 240 HIDDEN TEST CASES (Physics V2 vs Amortized SBI) ===")
    print(f"  Exact agreement: {exact_agree}/240 ({100*exact_agree/240:.1f}%)")
    print(f"  Near  agreement: {near_agree}/240 ({100*near_agree/240:.1f}%)")
    if disagreements:
        print(f"  Cases with SBI disagreement or loss_ratio < 1.35 ({len(disagreements)}):")
        print(pd.DataFrame(disagreements).to_string(index=False))

    # 4. Deep Multi-Start Audit on ANY test case where phys_rat < 1.50 or SBI disagrees on near-hit!
    audit_indices = [d["idx"] for d in disagreements if (d["phys_rat"] < 1.50 or d["near_agree"] == 0)]
    if audit_indices:
        print(f"\n=== RUNNING DEEP MULTI-START AUDIT ON {len(audit_indices)} FLAGGED TEST CASES ===", flush=True)
        inv_deep = CascadeBayesianInverter(
            bank,
            InvertConfig(
                coarse_stride=1,
                top_k_tier1=28,
                top_k_tier2=18,
                include_neighbors_of_top=6,
                rescue_loss_threshold=0.0,  # ALWAYS run wide multi-start rescue!
                enable_rescue=True,
                temp_scale=uq["temp_scale"],
                temp_floor=uq["temp_floor"],
                sigma_floor_theta=uq["sf_theta"],
                sigma_floor_eps=uq["sf_eps"],
                sigma_floor_w=uq["sf_w"],
            ),
        )
        for idx in audit_indices:
            pid = test_df.iloc[idx]["id"]
            pe = ch.load_pseudo(pid, "test")
            out_d = inv_deep.invert(pe["didv"], pe["bias"], pe["gate"])
            # Keep strictly better (lower-loss) physics solution
            merged_L = np.minimum(test_L[idx], out_d["all_losses"])
            test_L[idx] = merged_L
            old_c = test_preds[idx]["cascade"]
            new_p = compute_posterior_predictions(
                bank, merged_L[None, :], uq["temp_scale"], uq["temp_floor"], uq["sf_theta"], uq["sf_eps"], uq["sf_w"]
            )[0]
            test_preds[idx] = new_p
            changed = "CHANGED!" if new_p["cascade"] != old_c else "CONFIRMED"
            print(
                f"  AUDIT {pid}: {changed:9s} old={old_c} -> new={new_p['cascade']} "
                f"L={new_p['min_loss']:.5f} rat={new_p['loss_ratio']:.3f} r={out_d['best_fit']['corr']:.4f}",
                flush=True,
            )
        np.save(ROOT / "results" / "v2_test_losses_audited.npy", test_L)

    # 5. Export FINAL validated submissions/test_submission.csv (in canonical pseudo_ids('test') order)
    sub_path = sub_dir / "test_submission.csv"
    fieldnames = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    test_order = {pid: i for i, pid in enumerate(ch.pseudo_ids("test"))}
    test_pairs = sorted(
        [(test_df.iloc[i]["id"], p) for i, p in enumerate(test_preds)],
        key=lambda kv: test_order.get(kv[0], 999999),
    )
    with open(sub_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for pid, p in test_pairs:
            w.writerow(dict(
                id=pid,
                theta=f"{p['theta']:.2f}",
                eps=f"{p['eps']:.1f}",
                w0w1=f"{p['w0w1']:.1f}",
                theta_sigma=f"{p['theta_sigma']:.4f}",
                eps_sigma=f"{p['eps_sigma']:.3f}",
                w0w1_sigma=f"{p['w0w1_sigma']:.4f}",
            ))

    # Strict validation of submission CSV
    df_sub = pd.read_csv(sub_path)
    expected_ids = ch.pseudo_ids("test")
    assert len(df_sub) == 240, f"Expected 240 rows, got {len(df_sub)}"
    assert df_sub["id"].tolist() == expected_ids, "ID ordering/set mismatch with pseudo/test!"
    assert not df_sub.isna().any().any(), "NaNs found in submission!"
    assert (df_sub["theta"].between(0.99, 1.11)).all()
    assert (df_sub["eps"].between(3.9, 10.1)).all()
    assert (df_sub["w0w1"].between(0.69, 0.91)).all()
    assert (df_sub["theta_sigma"] > 0).all() and (df_sub["eps_sigma"] > 0).all() and (df_sub["w0w1_sigma"] > 0).all()
    print(f"\nVALIDATED FINAL SUBMISSION WRITTEN TO: {sub_path} ({len(df_sub)} rows, 0 NaNs)")
    print(df_sub.head(8).to_string(index=False))

    # Distribution sanity check across predicted test parameters
    print("\n=== TEST PREDICTION DISTRIBUTION SANITY CHECK (240 cases) ===")
    print("  theta counts:", df_sub["theta"].value_counts().sort_index().to_dict())
    print("  eps   counts:", df_sub["eps"].value_counts().sort_index().to_dict())
    print("  w0w1  counts:", df_sub["w0w1"].value_counts().sort_index().to_dict())

    # Save reproducible calibration & audit summary JSON
    audit_json = dict(
        uq=uq,
        scores=summary_scores,
        test_cross_verification=dict(
            total=240,
            exact_agree_vs_sbi=exact_agree,
            near_agree_vs_sbi=near_agree,
            n_audited=len(audit_indices),
            min_loss_ratio=float(min(p["loss_ratio"] for p in test_preds)),
            median_loss_ratio=float(np.median([p["loss_ratio"] for p in test_preds])),
            disagreements=disagreements,
        ),
        test_distribution=dict(
            theta={str(k): int(v) for k, v in df_sub["theta"].value_counts().sort_index().items()},
            eps={str(k): int(v) for k, v in df_sub["eps"].value_counts().sort_index().items()},
            w0w1={str(k): int(v) for k, v in df_sub["w0w1"].value_counts().sort_index().items()},
        ),
    )
    (ROOT / "results" / "calibration_and_audit_summary.json").write_text(json.dumps(audit_json, indent=2))
    print(f"SAVED CALIBRATION & AUDIT SUMMARY TO: {ROOT / 'results' / 'calibration_and_audit_summary.json'}")

    # Also write real experiments submission CSV if Task 3 summary exists
    real_sum_path = ROOT / "results" / "task3" / "real_experiments_summary.csv"
    if real_sum_path.exists():
        df_r = pd.read_csv(real_sum_path)
        df_r_sub = df_r[["dataset", "panel", "theta_ipt", "eps_ipt", "w0w1_ipt",
                         "theta_sigma", "eps_sigma", "w0w1_sigma", "eps_qmc_debiased", "corr", "best_qmc_model"]].copy()
        df_r_sub.columns = ["dataset", "panel", "theta", "eps", "w0w1",
                            "theta_sigma", "eps_sigma", "w0w1_sigma", "eps_qmc_debiased", "fit_corr", "best_qmc_phase"]
        df_r_sub.to_csv(sub_dir / "real_experiments_submission.csv", index=False)
        print(f"WRITTEN REAL EXPERIMENTS SUMMARY CSV TO: {sub_dir / 'real_experiments_submission.csv'}")


if __name__ == "__main__":
    main()
