"""Train and evaluate the independent Amortized Simulation-Based Inference (SBI) classifier
on synthetic realizations of all 86 cascades, and score it on dev, val360, extreme60, and test."""
import os
import csv
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.score import score, report
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.sbi_model import AmortizedCascadeSBI, extract_aligned_sbi_features


def eval_split_sbi(sbi: AmortizedCascadeSBI, name: str, items: list[dict], out_prefix: Path):
    t0 = time.time()
    sub = {}
    ans = {}
    probs_mat = np.zeros((len(items), len(sbi.bank)), dtype=np.float64)
    rows = []
    for i, it in enumerate(items):
        out = sbi.predict(it["didv"], it["bias"], it["gate"])
        probs_mat[i] = out["probs"]
        pid = it["id"]
        sub[pid] = dict(
            id=pid, theta=out["theta"], eps=out["eps"], w0w1=out["w0w1"],
            theta_sigma=out["theta_sigma"], eps_sigma=out["eps_sigma"], w0w1_sigma=out["w0w1_sigma"],
        )
        if "theta" in it:
            ans[pid] = dict(id=pid, level=it["level"], profile=it["profile"],
                            theta=it["theta"], eps=it["eps"], w0w1=it["w0w1"])
            dt = abs(out["theta"] - it["theta"])
            de = abs(out["eps"] - it["eps"])
            sw = abs(out["w0w1"] - it["w0w1"]) < 1e-6
            rows.append(dict(id=pid, level=it["level"], profile=it["profile"],
                             exact=int(dt < 1e-6 and de < 1e-6 and sw),
                             near=int(dt <= 0.021 and de <= 1.0001 and sw),
                             pred_c=out["cascade"], true_c=it["cascade"], map_prob=out["map_prob"]))
        else:
            rows.append(dict(id=pid, level=it["level"], pred_c=out["cascade"],
                             theta=out["theta"], eps=out["eps"], w0w1=out["w0w1"], map_prob=out["map_prob"]))
    elapsed = time.time() - t0
    np.save(f"{out_prefix}_probs.npy", probs_mat)
    pd.DataFrame(rows).to_csv(f"{out_prefix}_details.csv", index=False)
    print(f"\n=== AMORTIZED SBI ON {name} ({len(items)} items in {elapsed:.1f}s, {elapsed/len(items):.2f}s/case) ===")
    if ans:
        res = score(sub, ans)
        print(report(res))
        df = pd.DataFrame(rows)
        print("Near-hit by (level, profile):")
        print(df.groupby(["level", "profile"])["near"].mean().unstack().round(3))
    return probs_mat


def load_local_dir(folder: Path):
    with open(folder / "answers.csv") as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        d = folder / r["id"]
        items.append(dict(
            id=r["id"], level=r["level"], profile=r["profile"], cascade=r["cascade"],
            theta=float(r["theta"]), eps=float(r["eps"]), w0w1=float(r["w0w1"]),
            didv=np.load(d / "didv.npy").astype(float),
            bias=np.load(d / "bias.npy").astype(float),
            gate=np.load(d / "gate.npy").astype(float),
        ))
    return items


def main():
    bank = TheoryBank()
    sbi = AmortizedCascadeSBI(bank, n_pca=140, seed=42)

    t0 = time.time()
    print("Generating 36 x 86 = 3096 synthetic training realizations for Amortized SBI...", flush=True)
    X_tr, y_tr = sbi.generate_training_data(n_per_cascade=36, seed=202612)
    print(f"Generated X={X_tr.shape} in {time.time()-t0:.1f}s. Fitting PCA + MLP + ExtraTrees...", flush=True)
    t1 = time.time()
    sbi.fit(X_tr, y_tr)
    print(f"Fitted Amortized SBI in {time.time()-t1:.1f}s (PCA var explained: {sbi.pca.explained_variance_ratio_.sum():.3f})", flush=True)

    # Save trained model
    out_dir = ROOT / "results" / "sbi"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sbi_model.pkl", "wb") as f:
        pickle.dump(dict(scaler=sbi.scaler, pca=sbi.pca, mlp=sbi.mlp, et=sbi.et), f)

    # Evaluate on dev
    ans = ch.dev_answers()
    dev_items = []
    for pid, a in sorted(ans.items()):
        pe = ch.load_pseudo(pid, "dev")
        dev_items.append(dict(id=pid, level=a["level"], profile=a["profile"], cascade=a["cascade"],
                              theta=a["theta"], eps=a["eps"], w0w1=a["w0w1"],
                              didv=pe["didv"], bias=pe["bias"], gate=pe["gate"]))
    eval_split_sbi(sbi, "DEV (60)", dev_items, out_dir / "sbi_dev")

    # Evaluate on val360
    val_items = load_local_dir(ROOT / "results" / "val360")
    eval_split_sbi(sbi, "VAL360 (360)", val_items, out_dir / "sbi_val360")

    # Evaluate on extreme60 if exists
    ext_dir = ROOT / "results" / "extreme60"
    if (ext_dir / "answers.csv").exists():
        ext_items = load_local_dir(ext_dir)
        eval_split_sbi(sbi, "EXTREME60 (60)", ext_items, out_dir / "sbi_extreme60")

    # Evaluate on hidden test (240)
    test_items = []
    for pid in ch.pseudo_ids("test"):
        pe = ch.load_pseudo(pid, "test")
        test_items.append(dict(id=pid, level=pe["meta"]["level"],
                               didv=pe["didv"], bias=pe["bias"], gate=pe["gate"]))
    eval_split_sbi(sbi, "TEST (240)", test_items, out_dir / "sbi_test")


if __name__ == "__main__":
    main()
