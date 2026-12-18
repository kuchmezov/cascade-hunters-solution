"""Comprehensive V2 benchmark runner supporting:
  --split dev        (60 official dev cases)
  --split val360     (360 independent synthetic validation cases, 120/level)
  --split extreme60  (60 OOD stress-test cases at scale=3.0, 1.5x harder than hard)
  --split test       (240 hidden test cases -> writes submissions/test_submission.csv + diagnostics)
  --ablation_nosym   (runs without centrosymmetry pre-calibration on hard val360 subset)

Saves full (N, 86) profile-loss matrices to results/ for rigorous post-hoc UQ calibration & SBI ensembling.
"""
import os
import sys
import csv
import json
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))

import cascade_hunters as ch
from cascade_hunters._pseudo_set import PROFILES, params_for, label
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_hunters.score import score, report
from cascade_bayes.theory_bank import TheoryBank
from cascade_bayes.inverter import CascadeBayesianInverter, InvertConfig


def ensure_extreme60(out_dir: Path, seed: int = 77777):
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / "answers.csv"
    if ans_path.exists():
        return
    idx = ch.theory_index()
    names = sorted(r["name"] for r in idx)
    cas = {n: ch.load_theory(n, mirror=True) for n in names}
    rng = np.random.default_rng(seed)
    grid = Grid.like("wong2020-low")
    profs = [list(PROFILES)[i % len(PROFILES)] for i in range(60)]
    rng.shuffle(profs)
    rows = []
    for k, prof in enumerate(profs):
        name = names[int(rng.integers(len(names)))]
        sub_seed = int(rng.integers(2**31))
        r = np.random.default_rng(sub_seed)
        p = params_for(PROFILES[prof], 3.0, r, jitter=(0.7, 1.3))  # scale=3.0 (1.5x harder than hard!)
        pe = make_pseudo(cas[name], p, grid, r, max_nu_gap=0.151)
        pid = f"ext_{k:04d}"
        d = out_dir / pid
        d.mkdir(parents=True, exist_ok=True)
        for key in ("bias", "gate", "didv", "current"):
            np.save(d / f"{key}.npy", pe[key].astype(np.float32))
        truth = dict(id=pid, level="hard", profile=prof, cascade=name, **label(name), params=p)
        (d / "truth.json").write_text(json.dumps(truth, indent=1))
        rows.append(dict(id=pid, level="hard", profile=prof, cascade=name,
                         theta=truth["theta"], eps=truth["eps"], w0w1=truth["w0w1"]))
    with open(ans_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "level", "profile", "cascade", "theta", "eps", "w0w1"])
        w.writeheader()
        w.writerows(rows)
    print(f"Generated 60 OOD extreme (scale=3.0) cases at {out_dir}")


def run_labeled_split(inv: CascadeBayesianInverter, split_name: str, items: list[dict], out_prefix: Path):
    t0 = time.time()
    sub = {}
    rows = []
    loss_mat = np.zeros((len(items), len(inv.bank)), dtype=np.float64)
    ans = {}

    for i, it in enumerate(items, 1):
        pid = it["id"]
        t1 = time.time()
        out = inv.invert(it["didv"], it["bias"], it["gate"])
        elapsed = time.time() - t1
        loss_mat[i - 1] = out["all_losses"]
        sub[pid] = dict(
            id=pid,
            theta=out["theta"],
            eps=out["eps"],
            w0w1=out["w0w1"],
            theta_sigma=out["theta_sigma"],
            eps_sigma=out["eps_sigma"],
            w0w1_sigma=out["w0w1_sigma"],
        )
        ans[pid] = dict(
            id=pid, level=it["level"], profile=it["profile"],
            theta=it["theta"], eps=it["eps"], w0w1=it["w0w1"], cascade=it["cascade"],
        )
        dt = abs(out["theta"] - it["theta"])
        de = abs(out["eps"] - it["eps"])
        sw = abs(out["w0w1"] - it["w0w1"]) < 1e-6
        exact = int(dt < 1e-6 and de < 1e-6 and sw)
        near = int(dt <= 0.021 and de <= 1.0001 and sw)
        rows.append(dict(
            id=pid, level=it["level"], profile=it["profile"],
            true_c=it["cascade"], pred_c=out["cascade"],
            true_theta=it["theta"], true_eps=it["eps"], true_w=it["w0w1"],
            pred_theta=out["theta"], pred_eps=out["eps"], pred_w=out["w0w1"],
            theta_sigma=out["theta_sigma"], eps_sigma=out["eps_sigma"], w0w1_sigma=out["w0w1_sigma"],
            exact=exact, near=near, dt=dt, de=de, sw=int(sw),
            min_loss=out["min_loss"], second_loss=out["second_loss"],
            loss_margin=out["loss_margin"], loss_ratio=out["loss_ratio"],
            map_prob=out["map_prob"], corr=out["best_fit"]["corr"],
            rescued=int(out["rescued"]), sec=elapsed,
            fit_params=json.dumps(out["best_fit"]["params"]),
        ))
        if i % 20 == 0 or near == 0 or i == len(items):
            mark = "OK" if exact else ("NEAR" if near else "MISS")
            print(
                f"  [{i:3d}/{len(items)}] {pid} ({it['level']:6s} {it['profile']:13s}) {mark:4s} "
                f"true={it['cascade']} pred={out['cascade']} L={out['min_loss']:.4f} "
                f"rat={out['loss_ratio']:.2f} r={out['best_fit']['corr']:.4f} resc={int(out['rescued'])} ({elapsed:.2f}s)",
                flush=True,
            )

    tot = time.time() - t0
    print(f"\n=== {split_name} COMPLETE: {tot:.1f}s ({tot/len(items):.2f}s/case) ===")
    res = score(sub, ans)
    print(report(res))
    df = pd.DataFrame(rows)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{out_prefix}_details.csv", index=False)
    np.save(f"{out_prefix}_losses.npy", loss_mat)
    print("\nNear-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["near"].mean().unstack().round(3))
    print("\nExact-hit by (level, profile):")
    print(df.groupby(["level", "profile"])["exact"].mean().unstack().round(3))
    non_ex = df[df["exact"] == 0]
    if len(non_ex):
        print(f"\nNon-exact cases ({len(non_ex)}/{len(df)}):")
        print(non_ex[["id", "level", "profile", "true_c", "pred_c", "dt", "de", "sw", "min_loss", "loss_ratio", "corr", "rescued"]].head(25).to_string(index=False))
    return res, df, loss_mat


def load_local_dir_items(folder: Path, level_filter=None):
    with open(folder / "answers.csv") as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        if level_filter and r["level"] != level_filter:
            continue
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "val360", "extreme60", "ablation_nosym", "test"], required=True)
    args = ap.parse_args()

    t0 = time.time()
    bank = TheoryBank()
    print(f"Loaded TheoryBank ({len(bank)} cascades) in {time.time()-t0:.2f}s", flush=True)
    cfg = InvertConfig(use_centrosymmetry=(args.split != "ablation_nosym"))
    inv = CascadeBayesianInverter(bank, cfg)

    # Warmup JIT
    pe0 = ch.load_pseudo(ch.pseudo_ids("dev")[0], "dev")
    _ = inv.invert(pe0["didv"], pe0["bias"], pe0["gate"])

    if args.split == "dev":
        ans = ch.dev_answers()
        items = []
        for pid, a in sorted(ans.items()):
            pe = ch.load_pseudo(pid, "dev")
            items.append(dict(id=pid, level=a["level"], profile=a["profile"], cascade=a["cascade"],
                              theta=a["theta"], eps=a["eps"], w0w1=a["w0w1"],
                              didv=pe["didv"], bias=pe["bias"], gate=pe["gate"]))
        run_labeled_split(inv, "DEV (V2)", items, ROOT / "results" / "v2_dev")

    elif args.split == "extreme60":
        ext_dir = ROOT / "results" / "extreme60"
        ensure_extreme60(ext_dir)
        items = load_local_dir_items(ext_dir)
        run_labeled_split(inv, "EXTREME60 (scale=3.0 OOD, V2)", items, ROOT / "results" / "v2_extreme60")

    elif args.split == "val360":
        items = load_local_dir_items(ROOT / "results" / "val360")
        run_labeled_split(inv, "VAL360 (360 cases, V2)", items, ROOT / "results" / "v2_val360")

    elif args.split == "ablation_nosym":
        items = load_local_dir_items(ROOT / "results" / "val360", level_filter="hard")
        run_labeled_split(inv, "ABLATION NO-CENTROSYMMETRY (120 hard val360)", items, ROOT / "results" / "v2_ablation_nosym")

    elif args.split == "test":
        ids = ch.pseudo_ids("test")
        t0 = time.time()
        rows = []
        loss_mat = np.zeros((len(ids), len(bank)), dtype=np.float64)
        for i, pid in enumerate(ids, 1):
            pe = ch.load_pseudo(pid, "test")
            t1 = time.time()
            out = inv.invert(pe["didv"], pe["bias"], pe["gate"])
            elapsed = time.time() - t1
            loss_mat[i - 1] = out["all_losses"]
            rows.append(dict(
                id=pid,
                level=pe["meta"]["level"],
                theta=out["theta"],
                eps=out["eps"],
                w0w1=out["w0w1"],
                theta_sigma=round(out["theta_sigma"], 5),
                eps_sigma=round(out["eps_sigma"], 4),
                w0w1_sigma=round(out["w0w1_sigma"], 4),
                cascade=out["cascade"],
                min_loss=out["min_loss"],
                second_loss=out["second_loss"],
                loss_margin=out["loss_margin"],
                loss_ratio=out["loss_ratio"],
                map_prob=out["map_prob"],
                corr=out["best_fit"]["corr"],
                rescued=int(out["rescued"]),
                sec=elapsed,
                fit_params=json.dumps(out["best_fit"]["params"]),
            ))
            if i % 20 == 0 or out["min_loss"] > 0.012 or out["loss_ratio"] < 1.15 or i == len(ids):
                flag = " !CHECK!" if (out["min_loss"] > 0.012 or out["loss_ratio"] < 1.15) else ""
                print(
                    f"  [{i:3d}/{len(ids)}] {pid} ({pe['meta']['level']:6s}) pred={out['cascade']} "
                    f"L={out['min_loss']:.4f} rat={out['loss_ratio']:.2f} r={out['best_fit']['corr']:.4f} "
                    f"p={out['map_prob']:.3f} resc={int(out['rescued'])} ({elapsed:.2f}s){flag}",
                    flush=True,
                )
        tot = time.time() - t0
        print(f"\n=== TEST (240 cases) COMPLETE in {tot:.1f}s ({tot/len(ids):.2f}s/case) ===")
        df = pd.DataFrame(rows)
        (ROOT / "results").mkdir(parents=True, exist_ok=True)
        df.to_csv(ROOT / "results" / "v2_test_details.csv", index=False)
        np.save(ROOT / "results" / "v2_test_losses.npy", loss_mat)
        print(df.groupby("level")[["min_loss", "loss_ratio", "corr", "map_prob", "rescued"]].describe().round(4))


if __name__ == "__main__":
    main()
