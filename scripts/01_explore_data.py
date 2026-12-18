"""Step 1: Exhaustive inspection of Cascade Hunters dataset (theory/ipt, theory/qmc, pseudo/dev, pseudo/test, experiment)
and baseline reproduction on dev split."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("CASCADE_HUNTERS_DATA", str(Path(__file__).resolve().parents[1] / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score, report


def main():
    dd = ch.data_dir()
    print("=== DATA DIR ===", dd)

    # 1. Theory IPT grid
    idx = ch.theory_index()
    df_idx = pd.DataFrame(idx)
    print(f"\n=== THEORY IPT ({len(df_idx)} cascades) ===")
    print("thetas:", sorted(df_idx["theta"].unique()))
    print("eps:", sorted(df_idx["eps"].unique()))
    print("w0w1:", sorted(df_idx["w0w1"].unique()))
    print("xi_nm:", sorted(df_idx["xi_nm"].unique()))
    print("T_K:", sorted(df_idx["T_K"].unique()))
    print("n_points:", df_idx["n_points"].value_counts().to_dict())
    print("nu_max:", df_idx["nu_max"].value_counts().to_dict())
    print("\nMissing (theta, eps, w0w1) combinations:")
    all_t = sorted(df_idx["theta"].unique())
    all_e = sorted(df_idx["eps"].unique())
    all_w = sorted(df_idx["w0w1"].unique())
    present = set(zip(df_idx["theta"], df_idx["eps"], df_idx["w0w1"]))
    missing = [(t, e, w) for t in all_t for e in all_e for w in all_w if (t, e, w) not in present]
    print(f"Grid size {len(all_t)}x{len(all_e)}x{len(all_w)}={len(all_t)*len(all_e)*len(all_w)}, present={len(present)}, missing={len(missing)}")
    for m in missing:
        print("  missing:", m)

    # Check sample theory shapes & w grid
    c0 = ch.load_theory(idx[0]["name"])
    print(f"\nSample theory {idx[0]['name']}: w={c0.w.shape} [{c0.w[0]}..{c0.w[-1]}] dw={c0.w[1]-c0.w[0]:.4f}, nu={c0.nu.shape} [{c0.nu[0]}..{c0.nu[-1]}], Af={c0.Af.shape}, Ac={c0.Ac.shape}")
    # Check if all cascades share exact same w grid
    same_w = all(np.allclose(ch.load_theory(r["name"]).w, c0.w) for r in idx)
    nu_shapes = {ch.load_theory(r["name"]).nu.shape for r in idx}
    print("All share exact w grid:", same_w, "| distinct nu shapes:", nu_shapes)

    # 2. Theory QMC
    qmc_dir = dd / "theory" / "qmc"
    print(f"\n=== THEORY QMC ({qmc_dir}) ===")
    if qmc_dir.exists():
        for p in sorted(qmc_dir.rglob("*")):
            if p.is_file():
                info = ""
                if p.suffix == ".npz":
                    z = np.load(p)
                    info = " keys=" + str({k: z[k].shape for k in z.files})
                print(f"  {p.relative_to(qmc_dir)} ({p.stat().st_size} B){info}")

    # 3. Pseudo dev & test
    for split in ("dev", "test"):
        ids = ch.pseudo_ids(split)
        levels = {}
        shapes = set()
        bias_ranges = set()
        gate_lens = []
        meta_keys = set()
        for pid in ids:
            pe = ch.load_pseudo(pid, split)
            lev = pe["meta"]["level"]
            levels[lev] = levels.get(lev, 0) + 1
            shapes.add(pe["didv"].shape)
            bias_ranges.add((round(float(pe["bias"][0]), 2), round(float(pe["bias"][-1]), 2), len(pe["bias"])))
            gate_lens.append(len(pe["gate"]))
            meta_keys.update(pe["meta"].keys())
        print(f"\n=== PSEUDO {split.upper()} ({len(ids)} items) ===")
        print("  levels:", levels)
        print("  bias_ranges:", bias_ranges)
        print("  gate_len min/med/max:", min(gate_lens), int(np.median(gate_lens)), max(gate_lens))
        print("  meta keys:", sorted(meta_keys))
        print("  sample meta:", ch.load_pseudo(ids[0], split)["meta"])

    # 4. Dev answers distribution
    ans = ch.dev_answers()
    df_ans = pd.DataFrame(ans.values())
    print("\n=== DEV ANSWERS BREAKDOWN ===")
    print(df_ans.groupby(["level", "profile"]).size().unstack(fill_value=0))

    # 5. Real experiments
    exps = ch.list_experiments()
    print(f"\n=== REAL EXPERIMENTS ({len(exps)} datasets) ===")
    for ds, panels in exps.items():
        print(f"  Dataset: {ds} -> panels: {panels}")
        for pan in panels:
            e = ch.load_experiment(ds, pan)
            arrs = {k: (v.shape, str(v.dtype)) for k, v in e.items() if isinstance(v, np.ndarray)}
            pmeta = e["panel_meta"]
            m = e["meta"]
            print(f"    [{pan}] arrays={arrs}")
            print(f"      meta keys={list(m.keys())} | panel_meta keys={list(pmeta.keys())}")
            for k in ("T_K", "V_mod_mV", "twist_angle_deg", "notes", "gate_to_filling"):
                if k in pmeta:
                    print(f"      panel.{k}: {pmeta[k]}")
                elif k in m:
                    print(f"      meta.{k}: {m[k]}")

    # 6. Reproduce baseline on dev & diagnose errors by (level, profile)
    print("\n=== BASELINE REPRODUCTION ON DEV ===")
    bl = Baseline()
    sub = {}
    err_rows = []
    for pid, a in ans.items():
        pe = ch.load_pseudo(pid, "dev")
        pred = bl.predict(pe["didv"], pe["gate"])
        sub[pid] = dict(id=pid, theta=pred["theta"], eps=pred["eps"], w0w1=pred["w0w1"])
        dt = abs(pred["theta"] - a["theta"])
        de = abs(pred["eps"] - a["eps"])
        sw = abs(pred["w0w1"] - a["w0w1"]) < 1e-6
        exact = int(dt < 1e-6 and de < 1e-6 and sw)
        near = int(dt <= 0.021 and de <= 1.0001 and sw)
        err_rows.append(dict(id=pid, level=a["level"], profile=a["profile"], exact=exact, near=near,
                             dt=dt, de=de, sw=int(sw), score=pred["score"],
                             true_c=a["cascade"], pred_c=pred["cascade"], ng=len(pe["gate"])))
    res = score(sub, ans)
    print(report(res))
    df_err = pd.DataFrame(err_rows)
    print("\nBaseline near-hit by (level, profile):")
    print(df_err.groupby(["level", "profile"])["near"].mean().unstack().round(3))
    print("\nBaseline exact-hit by (level, profile):")
    print(df_err.groupby(["level", "profile"])["exact"].mean().unstack().round(3))
    print("\nBaseline misses on dev:")
    print(df_err[df_err["near"] == 0][["id", "level", "profile", "true_c", "pred_c", "dt", "de", "sw", "score", "ng"]].to_string(index=False))


if __name__ == "__main__":
    main()
