"""Command-line interface for `cascade_bayes` (STM cascade inversion & unified feature extraction).

Examples:
    python -m cascade_bayes invert pe_0896 --split dev
    python -m cascade_bayes invert my_spectrum.npz --json
    python -m cascade_bayes features wong2020/fig1c_low_res
    python -m cascade_bayes features th1.06_xi10_eps6 --theory
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from . import CascadeBayesianInverter, CascadeMap, InvertConfig, TheoryBank, features as extract_features
from . import cascade_features as cf


def _ensure_data_env() -> None:
    root_data = Path(__file__).resolve().parents[2] / "data" / "cascade_hunters"
    if "CASCADE_HUNTERS_DATA" not in os.environ and root_data.exists():
        os.environ["CASCADE_HUNTERS_DATA"] = str(root_data)


def cmd_invert(args: argparse.Namespace) -> int:
    _ensure_data_env()
    p = Path(args.target)
    if p.exists():
        z = np.load(p, allow_pickle=True)
        didv, bias, gate = np.asarray(z["didv"], float), np.asarray(z["bias"], float), np.asarray(z["gate"], float)
        label = p.name
    else:
        import cascade_hunters as ch
        pe = ch.load_pseudo(args.target, args.split)
        didv, bias, gate = pe["didv"], pe["bias"], pe["gate"]
        label = f"{args.split}/{args.target}"

    cfg = InvertConfig()
    if args.fast:
        cfg.top_k_tier1 = 8
        cfg.top_k_tier2 = 4
        cfg.snap_polish = False
    bank = TheoryBank()
    inv = CascadeBayesianInverter(bank, cfg)
    out = inv.invert(didv, bias, gate)
    bf = out["best_fit"]
    nuis_names = ("V_cnp_V", "dV_per_nu_V", "c_nl_V", "dE0_meV", "gamma_tip_meV_per_nu", "sigma_E_meV", "sigma_nu", "r_cf")
    nuis = {k: round(float(v), 4) for k, v in zip(nuis_names, bf["params"])}

    payload = dict(
        target=label,
        cascade=out["cascade"],
        theta=out["theta"],
        eps=out["eps"],
        w0w1=out["w0w1"],
        theta_sigma=round(out["theta_sigma"], 4),
        eps_sigma=round(out["eps_sigma"], 4),
        w0w1_sigma=round(out["w0w1_sigma"], 4),
        corr=round(bf["corr"], 4),
        min_loss=round(out["min_loss"], 6),
        loss_ratio=round(out["loss_ratio"], 3),
        rescued=bool(out["rescued"]),
        nuisance_params=nuis,
        top3=out["top5"][:3],
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Target   : {payload['target']}")
        print(f"Cascade  : {payload['cascade']}  (r = {payload['corr']:.4f}, L2/L1 = {payload['loss_ratio']:.2f}x)")
        print(f"Params   : theta = {payload['theta']:.2f} +- {payload['theta_sigma']:.4f} deg | "
              f"eps = {payload['eps']:.1f} +- {payload['eps_sigma']:.3f} | "
              f"w0/w1 = {payload['w0w1']:.2f} +- {payload['w0w1_sigma']:.4f}")
        print(f"Nuisance : V_cnp={nuis['V_cnp_V']:+.3f} V, dV/dnu={nuis['dV_per_nu_V']:.3f} V, "
              f"c_nl={nuis['c_nl_V']:+.4f} V, dE0={nuis['dE0_meV']:+.3f} meV, sigma_E={nuis['sigma_E_meV']:.2f} meV")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    _ensure_data_env()
    p = Path(args.target)
    if p.exists():
        z = np.load(p, allow_pickle=True)
        E = np.asarray(z["bias" if "bias" in z.files else "w"], float)
        nu = np.asarray(z["nu"], float)
        M = np.asarray(z["didv" if "didv" in z.files else "A"], float)
        cm = CascadeMap(*cf._sorted(E, nu, M), p.stem, "exp" if "didv" in z.files else "ipt")
    elif args.theory:
        cm = cf.ipt_map(args.target)
    elif "/" in args.target:
        ds, pan = args.target.split("/", 1)
        cm = cf.exp_map(ds, pan)
    else:
        cm = cf.ipt_map(args.target)

    f = extract_features(cm)
    clean = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None)
             for k, v in f.items() if not isinstance(v, str)}
    clean = {"label": f["label"], "kind": f["kind"], **clean}
    if args.json:
        print(json.dumps(clean, indent=2))
    else:
        print(f"Map      : {clean['label']} ({clean['kind']})")
        print(f"CNP gap  : {clean.get('gap')} meV  (e_mid = {clean.get('e_mid')} meV)")
        print(f"Branch   : hole = {clean.get('branch_h')} meV | elec = {clean.get('branch_e')} meV")
        print(f"Pinned   : hole = {clean.get('pinned_h')} | elec = {clean.get('pinned_e')}")
        print(f"Reset dn : hole = {clean.get('reset_h')} | elec = {clean.get('reset_e')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cascade-bayes", description="Physics-informed STM cascade inversion & feature toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("invert", help="Invert an STM dI/dV(V, V_g) map against the 86-cascade THF-DMFT bank")
    p_inv.add_argument("target", help="Path to .npz (with bias, gate, didv) or pseudo-experiment id (e.g. pe_0896)")
    p_inv.add_argument("--split", default="dev", choices=("dev", "test"), help="Dataset split when target is a pseudo id")
    p_inv.add_argument("--fast", action="store_true", help="Skip snapped Gauss-Hermite polish for quick preview (~1.5 s)")
    p_inv.add_argument("--json", action="store_true", help="Output structured JSON")
    p_inv.set_defaults(func=cmd_invert)

    p_fe = sub.add_parser("features", help="Extract unified cascade features (CNP gap, Hubbard branch, pinned width, resets)")
    p_fe.add_argument("target", help="Experiment 'dataset/panel' (e.g. wong2020/fig1c_low_res), theory name, or .npz path")
    p_fe.add_argument("--theory", action="store_true", help="Treat target as an IPT theory cascade name")
    p_fe.add_argument("--json", action="store_true", help="Output structured JSON")
    p_fe.set_defaults(func=cmd_features)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
