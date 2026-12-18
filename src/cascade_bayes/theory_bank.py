"""Preloaded bank of all 86 THF+DMFT(IPT) theory cascades with precomputed multi-scale Gaussian broadening
for sub-millisecond forward evaluation in Numba, plus exact raw arrays for Stage-3 full forward polish."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

import cascade_hunters as ch


def ensure_data_env() -> Path:
    if "CASCADE_HUNTERS_DATA" not in os.environ:
        local = Path(__file__).resolve().parents[2] / "data" / "cascade_hunters"
        if local.exists():
            os.environ["CASCADE_HUNTERS_DATA"] = str(local)
    return ch.data_dir()


@dataclass
class CascadeEntry:
    idx: int
    name: str
    theta: float
    eps: float
    w0w1: float
    nu: np.ndarray          # (n_nu,) float64
    Af_crop: np.ndarray     # (n_sig, n_nu, n_wc) float64, pre-broadened along w
    Ac_crop: np.ndarray     # (n_sig, n_nu, n_wc) float64, pre-broadened along w
    Af_raw: np.ndarray      # (n_nu, n_w) float64, full w grid for exact make_pseudo polish
    Ac_raw: np.ndarray      # (n_nu, n_w) float64
    mu: np.ndarray          # (n_nu_pos,) chemical potential from npz
    nu_pos: np.ndarray      # (n_nu_pos,) >= 0 fillings
    n_f: np.ndarray         # (n_nu_pos,) f-orbital occupation


class TheoryBank:
    """Loads all 86 IPT cascades and precomputes multi-sigma broadened tables on [-120, 120] meV.

    Because energy broadening (linear convolution in w) commutes with linear mixture (Af + r_cf * Ac)
    and filling smearing (Gauss-Hermite sum in nu), precomputing Af and Ac on a small grid of Gaussian
    widths sigma_grid reduces 2D forward synthesis from ~10 ms to <0.08 ms per evaluation in Numba.
    """

    def __init__(
        self,
        sigma_grid: tuple[float, ...] = (0.0, 0.6, 1.2, 2.0, 3.0, 4.5),
        w_crop_mev: float = 120.0,
    ):
        ensure_data_env()
        self.index = ch.theory_index()
        self.sigma_grid = np.asarray(sigma_grid, dtype=np.float64)
        self.w_crop_mev = float(w_crop_mev)

        c0 = ch.load_theory(self.index[0]["name"], mirror=True)
        self.w_full = np.asarray(c0.w, dtype=np.float64)
        self.dw = float(self.w_full[1] - self.w_full[0])
        crop_mask = np.abs(self.w_full) <= w_crop_mev + 1e-9
        self.w_crop = self.w_full[crop_mask].copy()
        self.w_crop_start = float(self.w_crop[0])
        self.n_wc = len(self.w_crop)

        self.entries: list[CascadeEntry] = []
        self.thetas = np.zeros(len(self.index), dtype=np.float64)
        self.epss = np.zeros(len(self.index), dtype=np.float64)
        self.w0w1s = np.zeros(len(self.index), dtype=np.float64)
        self.names: list[str] = []

        # Also store padded contiguous tensors (N_cas, N_sig, MAX_NU, N_wc) for batch Numba screening
        max_nu = 81
        n_cas = len(self.index)
        n_sig = len(self.sigma_grid)
        self.nu_pad = np.full((n_cas, max_nu), 1e6, dtype=np.float64)
        self.nu_len = np.zeros(n_cas, dtype=np.int32)
        self.nu_min = np.zeros(n_cas, dtype=np.float64)
        self.nu_max = np.zeros(n_cas, dtype=np.float64)
        self.Af_bank = np.zeros((n_cas, n_sig, max_nu, self.n_wc), dtype=np.float64)
        self.Ac_bank = np.zeros((n_cas, n_sig, max_nu, self.n_wc), dtype=np.float64)

        for i, row in enumerate(self.index):
            c = ch.load_theory(row["name"], mirror=True)
            raw_npz = np.load(ch.data_dir() / f"theory/ipt/{row['name']}.npz")
            nu = np.asarray(c.nu, dtype=np.float64)
            Af = np.asarray(c.Af, dtype=np.float64)
            Ac = np.asarray(c.Ac, dtype=np.float64)
            n_nu = len(nu)

            Af_c = np.empty((n_sig, n_nu, self.n_wc), dtype=np.float64)
            Ac_c = np.empty((n_sig, n_nu, self.n_wc), dtype=np.float64)
            for s_idx, sig in enumerate(self.sigma_grid):
                if sig <= 1e-9:
                    Af_c[s_idx] = Af[:, crop_mask]
                    Ac_c[s_idx] = Ac[:, crop_mask]
                else:
                    sig_px = sig / self.dw
                    Af_c[s_idx] = gaussian_filter1d(Af, sig_px, axis=1, mode="nearest")[:, crop_mask]
                    Ac_c[s_idx] = gaussian_filter1d(Ac, sig_px, axis=1, mode="nearest")[:, crop_mask]

            self.nu_pad[i, :n_nu] = nu
            self.nu_len[i] = n_nu
            self.nu_min[i] = float(nu[0])
            self.nu_max[i] = float(nu[-1])
            self.Af_bank[i, :, :n_nu, :] = Af_c
            self.Ac_bank[i, :, :n_nu, :] = Ac_c

            self.thetas[i] = row["theta"]
            self.epss[i] = row["eps"]
            self.w0w1s[i] = row["w0w1"]
            self.names.append(row["name"])
            self.entries.append(
                CascadeEntry(
                    idx=i,
                    name=row["name"],
                    theta=row["theta"],
                    eps=row["eps"],
                    w0w1=row["w0w1"],
                    nu=nu,
                    Af_crop=Af_c,
                    Ac_crop=Ac_c,
                    Af_raw=Af,
                    Ac_raw=Ac,
                    mu=np.asarray(raw_npz["mu"], dtype=np.float64),
                    nu_pos=np.asarray(raw_npz["nu"], dtype=np.float64),
                    n_f=np.asarray(raw_npz["n_f"], dtype=np.float64),
                )
            )

        # Precompute exact pairwise near-hit adjacency matrix (for Bayes-optimal near-hit decision)
        dt = np.abs(self.thetas[:, None] - self.thetas[None, :])
        de = np.abs(self.epss[:, None] - self.epss[None, :])
        sw = np.abs(self.w0w1s[:, None] - self.w0w1s[None, :]) < 1e-6
        self.near_matrix = ((dt <= 0.021) & (de <= 1.0001) & sw).astype(np.float64)

    def __len__(self) -> int:
        return len(self.entries)

    def get_by_name(self, name: str) -> CascadeEntry:
        return self.entries[self.names.index(name)]
