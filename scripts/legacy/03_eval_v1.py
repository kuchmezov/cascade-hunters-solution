"""Evaluate V1 Physics-Informed Hierarchical Bayesian Inverter on dev (60) and sample of val360,
and verify centrosymmetry pre-calibration accuracy against true nuisance parameters."""
import os
import json
import csv
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.score import score, report
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.inverter import CascadeBayesianInverter, InvertConfig
from cascade_bayes.sym_calibrator import estimate_centrosymmetry


def check_centrosymmetry_val(val_dir: Path, n_check: int = 80):
    print("=== CHECKING MODEL-FREE CENTROSYMMETRY PRE-CALIBRATION ON VAL360 (hard miscalibrated/mixed) ===")
    with open(val_dir / "answers.csv") as f:
        rows = list(csv.DictReader(f))
    hard_rows = [r for r in rows if r["level"] == "hard" and r["profile"] in ("miscalibrated", "mixed")][:n_check]
    t0 = time.time()
    errs_vc, errs_cnl, errs_de = [], [], []
    raw_vc, raw_cnl, raw_de = [], [], []
    for r in hard_rows:
        d = val_dir / r["id"]
        didv = np.load(d / "didv.npy").astype(float)
        bias = np.load(d / "bias.npy").astype(float)
        gate = np.load(d / "gate.npy").astype(float)
        tp = json.loads((d / "truth.json").read_text())["params"]
        est = estimate_centrosymmetry(didv, bias, gate)
        errs_vc.append(abs(est["V_cnp"] - tp["V_cnp"]))
        errs_cnl.append(abs(est["c_nl"] - tp["c_nl"]))
        errs_de.append(abs(est["dE0"] - tp["dE0"]))
        raw_vc.append(abs(tp["V_cnp"]))
        raw_cnl.append(abs(tp["c_nl"]))
        raw_de.append(abs(tp["dE0"]))
    dt = time.time() - t0
    print(f"Evaluated {len(hard_rows)} hard miscalibrated/mixed cases in {dt:.1f}s ({dt/len(hard_rows):.2f}s/case)")
    print(f"  |V_cnp error|: raw MAE={np.mean(raw_vc):.3f} V -> sym MAE={np.mean(errs_vc):.3f} V (med={np.median(errs_vc):.3f}, p90={np.percentile(errs_vc, 90):.3f})")
    print(f"  |c_nl  error|: raw MAE={np.mean(raw_cnl):.4f}   -> sym MAE={np.mean(errs_cnl):.4f}   (med={np.median(errs_cnl):.4f}, p90={np.percentile(errs_cnl, 90):.4f})")
    print(f"  |dE0   error|: raw MAE={np.mean(raw_de):.3f} mV -> sym MAE={np.mean(errs_de):.3f} mV (med={np.median(errs_de):.3f}, p90={np.percentile(errs_de, 90):.3f})")


def eval_on_dev(inv: CascadeBayesianInverter):
    print("\n=== EVALUATING V1 INVERTER ON OFFICIAL DEV (60 cases) ===")
    ans = ch.dev_answers()
    sub = {}
    rows = []
    t0 = time.time()
    for idx, (pid, a) in enumerate(sorted(ans.items()), 1):
        pe = ch.load_pseudo(pid, "dev")
        t1 = time.time()
        out = inv.invert(pe["didv"], pe["bias"], pe["gate"])
        elapsed = time.time() - t1
        sub[pid] = dict(
            id=pid,
            theta=out["theta"],
            eps=out["eps"],
            w0w1=out["w0w1"],
            theta_sigma=out["theta_sigma"],
            eps_sigma=out["eps_sigma"],
            w0w1_sigma=out["w0w1_sigma"],
        )
        dt = abs(out["theta"] - a["theta"])
        de = abs(out["eps"] - a["eps"])
        sw = abs(out["w0w1"] - a["w0w1"]) < 1e-6
        exact = int(dt < 1e-6 and de < 1e-6 and sw)
        near = int(dt <= 0.021 and de <= 1.0001 and sw)
        rows.append(dict(
            id=pid, level=a["level"], profile=a["profile"],
            exact=exact, near=near, dt=dt, de=de, sw=int(sw),
            true_c=a["cascade"], pred_c=out["cascade"],
            min_loss=out["min_loss"], map_prob=out["map_prob"],
            corr=out["best_fit"]["corr"], sec=elapsed,
            th_sig=out["theta_sigma"], ep_sig=out["eps_sigma"],
        ))
        if idx % 10 == 0 or near == 0:
            mark = "OK" if exact else ("NEAR" if near else "MISS")
            print(f"  [{idx:2d}/60] {pid} ({a['level']:6s} {a['profile']:13s}) {mark:4s} true={a['cascade']} pred={out['cascade']} loss={out['min_loss']:.4f} r={out['best_fit']['corr']:.4f} p={out['map_prob']:.2f} ({elapsed:.2f}s)", flush=True)
    tot = time.time() - t0
    print(f"\nTotal dev time: {tot:.1f}s ({tot/len(ans):.2f}s/case)")
    res = score(sub, ans)
    print(report(res))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "dev_v1_details.csv", index=False)
    print("\nV1 dev near-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["near"].mean().unstack().round(3))
    print("\nV1 dev exact-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["exact"].mean().unstack().round(3))
    misses = df[df["exact"] == 0]
    if len(misses):
        print(f"\nNon-exact cases on dev ({len(misses)}):")
        print(misses[["id", "level", "profile", "true_c", "pred_c", "dt", "de", "sw", "min_loss", "corr", "map_prob"]].to_string(index=False))


if __name__ == "__main__":
    t0 = time.time()
    bank = TheoryBank()
    print(f"Loaded TheoryBank ({len(bank)} cascades) in {time.time()-t0:.2f}s")
    inv = CascadeBayesianInverter(bank, InvertConfig())
    pe0 = ch.load_pseudo(ch.pseudo_ids("dev")[0], "dev")
    t1 = time.time()
    _ = inv.invert(pe0["didv"], pe0["bias"], pe0["gate"])
    print(f"Numba JIT warmup + 1st invert: {time.time()-t1:.2f}s")
    eval_on_dev(inv)
