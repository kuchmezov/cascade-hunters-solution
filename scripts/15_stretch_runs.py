"""Stretch goal: new tbg-ipt cascades off the grid, at the filling resolution of the grid (step 0.1).

Runs (sequential, ~45-60 min each with 6 threads; already finished runs are skipped):
  1. lmf   theta 1.05, eps 6, w0/w1 0.8, 11.6 K, IPT_TERMS=lmf: IPT with Lorenzo Crippa's CT-QMC mean field, i.e. the
           same model and mean field as the CT-QMC reference cascade_plot_2 -> the remaining difference to QMC is the
           impurity solver alone.
  2. th113 theta 1.13 (outside the grid, the angle the authors measured for the Oh 2021 device), eps 6, w0/w1 0.8.
           cascade_hunters.params only interpolates inside the grid; every THF parameter is linear in theta across the
           grid nodes (deviation < 1.5 % of its value; M, which changes sign near 1.08, < 0.13 meV), so it is
           extrapolated with a straight line through all six nodes theta = 1.00-1.10 (the exact source would be the
           tables of Calugaru et al., arXiv:2303.03429).
  3. T5p8  theta 1.05, eps 6, w0/w1 0.8 at 5.8 K (the experiments are at 0.2-6 K, the grid at 11.6 K).

    python scripts/15_stretch_runs.py [names...]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("offgrid", ROOT / "scripts" / "08_stretch_offgrid_dmft.py")
og = importlib.util.module_from_spec(spec)
spec.loader.exec_module(og)

def extrapolated_params(theta: float, eps: float, w0w1: float) -> dict:
    """THF parameters at theta outside the grid: per-parameter straight-line fit through the grid nodes (same eps, w0w1)."""
    import numpy as np
    from cascade_hunters.params import thf_params

    nodes = [1.00, 1.02, 1.04, 1.06, 1.08, 1.10]
    P = [thf_params(t, eps, w0w1)["thf"] for t in nodes]
    thf = {}
    for k in P[0]:
        v = np.array([p[k] for p in P], dtype=float)
        thf[k] = float(np.polyval(np.polyfit(nodes, v, 1), theta))
    thf["THETA"] = theta
    return dict(source="linear extrapolation in theta of the cascade_hunters.params grid parameters (Calugaru et al., "
                       "arXiv:2303.03429, xi = 10 nm) through the nodes theta = 1.00-1.10; interactions scaled as 1/eps",
                point=dict(theta=theta, w0w1=w0w1, xi_nm=10, eps=eps), thf=thf)


RUNS = {
    "lmf": dict(run_name="s01_th1.05_eps6_w0.8_T11.6K_lmf", theta=1.05, eps=6.0, w0w1=0.8, T_K=11.6, ipt_terms="lmf"),
    "th113": dict(run_name="s01_th1.13_eps6_w0.8_T11.6K", theta=1.13, eps=6.0, w0w1=0.8, T_K=11.6, ipt_terms=""),
    "T5p8": dict(run_name="s01_th1.05_eps6_w0.8_T5.8K", theta=1.05, eps=6.0, w0w1=0.8, T_K=5.8, ipt_terms=""),
}


def main(names):
    for n in names or list(RUNS):
        cfg = dict(RUNS[n])
        if not 1.0 - 1e-9 <= cfg["theta"] <= 1.1 + 1e-9:
            cfg["params"] = extrapolated_params(cfg["theta"], cfg["eps"], cfg["w0w1"])
        og.run_tbg_ipt_sweep(step=0.1, sample_len=6, nproc=7, stop=3.9, maxit=160, **cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
