"""Build a strict, independent 360-item synthetic validation benchmark (120 easy / 120 medium / 120 hard,
30 per distortion profile per level) using the exact forward generator with a completely disjoint seed (99991).
Also evaluates the official Baseline on val360 for low-variance comparison."""
import os
import json
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters._pseudo_set import PROFILES, LEVELS, params_for, label
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score, report


def build_val360(out_dir: Path, n_per_level: int = 120, seed: int = 99991):
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / "answers.csv"
    if ans_path.exists():
        print(f"val360 already exists at {out_dir}")
        return

    idx = ch.theory_index()
    names = sorted(r["name"] for r in idx)
    cas = {n: ch.load_theory(n, mirror=True) for n in names}
    rng = np.random.default_rng(seed)
    grid = Grid.like("wong2020-low")

    rows = []
    k = 0
    for level, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            name = names[int(rng.integers(len(names)))]
            sub_seed = int(rng.integers(2**31))
            r = np.random.default_rng(sub_seed)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cas[name], p, grid, r, max_nu_gap=0.151)
            pid = f"val_{k:04d}"
            k += 1
            d = out_dir / pid
            d.mkdir(parents=True, exist_ok=True)
            for key in ("bias", "gate", "didv", "current"):
                np.save(d / f"{key}.npy", pe[key].astype(np.float32))
            meta = dict(
                id=pid, level=level,
                units=dict(bias="mV", gate="V", didv="nS", current="nA"),
                layout="arrays (n_bias, n_gate)",
                nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=9.5),
                setpoint=dict(V_set=p["V_set"], I_set=p["I_set"]),
            )
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
            truth = dict(
                id=pid, level=level, profile=prof, cascade=name, **label(name),
                params=p, seed=sub_seed, glitch_columns=pe["truth"]["glitch_columns"],
            )
            (d / "truth.json").write_text(json.dumps(truth, indent=1))
            rows.append(dict(id=pid, level=level, profile=prof, cascade=name,
                             theta=truth["theta"], eps=truth["eps"], w0w1=truth["w0w1"]))

    with open(ans_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "level", "profile", "cascade", "theta", "eps", "w0w1"])
        w.writeheader()
        w.writerows(rows)
    print(f"Generated {len(rows)} validation pseudo-experiments at {out_dir}")


def eval_baseline_val360(out_dir: Path):
    with open(out_dir / "answers.csv") as f:
        ans = {r["id"]: {**r, "theta": float(r["theta"]), "eps": float(r["eps"]), "w0w1": float(r["w0w1"])}
               for r in csv.DictReader(f)}
    bl = Baseline()
    sub = {}
    rows = []
    for pid, a in ans.items():
        d = out_dir / pid
        didv = np.load(d / "didv.npy").astype(float)
        gate = np.load(d / "gate.npy").astype(float)
        pred = bl.predict(didv, gate)
        sub[pid] = dict(id=pid, theta=pred["theta"], eps=pred["eps"], w0w1=pred["w0w1"])
        dt = abs(pred["theta"] - a["theta"])
        de = abs(pred["eps"] - a["eps"])
        sw = abs(pred["w0w1"] - a["w0w1"]) < 1e-6
        rows.append(dict(id=pid, level=a["level"], profile=a["profile"],
                         exact=int(dt < 1e-6 and de < 1e-6 and sw),
                         near=int(dt <= 0.021 and de <= 1.0001 and sw)))
    res = score(sub, ans)
    print("\n=== OFFICIAL BASELINE ON VAL360 ===")
    print(report(res))
    df = pd.DataFrame(rows)
    print("\nNear-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["near"].mean().unstack().round(3))
    print("\nExact-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["exact"].mean().unstack().round(3))


if __name__ == "__main__":
    val_dir = ROOT / "results" / "val360"
    build_val360(val_dir)
    eval_baseline_val360(val_dir)
