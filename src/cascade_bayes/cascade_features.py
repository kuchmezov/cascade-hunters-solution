"""Cascade features measured in the same way on theory (IPT grid, off-grid tbg-ipt runs, CT-QMC) and on experiment.

Every map M(E, nu) is first brought to a common representation, so that a feature means the same thing everywhere:
  * energy grid E = -85..85 meV in 0.5 meV steps (unclipped for wide-gap IPT models at small eps), common Gaussian
    resolution `sigma_e` (meV);
  * smooth background removed column by column: a straight line through the lowest 20 % of the points within the
    flat-band window |E| <= min(50, E_avail) is subtracted and the result clipped at zero;
  * every column normalised to unit weight inside its finite window (this removes the STM setpoint effect, which
    rescales every gate column of dI/dV by an unknown factor);
  * filling grid nu = -3.95..3.95 in 0.05 steps, linear interpolation inside the measured range, NaN outside.

Features (theory maps are particle-hole symmetric by construction; experiments are measured on each side,
`h` = hole side nu < 0, `e` = electron side nu > 0, integer n = 1, 2, 3 counted away from charge neutrality):
  reset   offset of the reset after integer n, d_n = |nu_r| - n, where nu_r is the steepest drop of the weight at
          E_F, P(nu) (defined below), within n - 0.3 < |nu| < n + 0.7 ("IPT makes the resets earlier": smaller d_n);
  branch  true Hubbard cascade branch energy E_n (meV, "tooth height"): tracks the prominent Hubbard peak on the
          active opposite-sign side of E_F (sgn = -side: E > 0 for hole doping nu < 0, E < 0 for electron doping
          nu > 0), avoiding both empty-side noise and opposite-side remote conduction bands at AB sites; the 90th
          percentile of its distance from E_F within n - 0.3 < |nu| < n + 0.7 measures the Hubbard scale;
  pinned  width of the pinned window between consecutive resets n and n + 1: the share of that interval in which
          the weight at E_F, P(nu) = sum_{|E|<delta} M / sum_{|E|<50} M, lies above the midpoint of its range
          ("IPT makes the pinned windows narrower": smaller share). `pinned_all` is the same share over
          0.3 < |nu| < 3.7 (no reset detection needed; a diagnostic);
  gap     charge-neutrality gap Delta_CNP (meV): distance between the strongest interior peak above and below E_F
          in the spectrum averaged over |nu| < 0.15; `e_mid` records their midpoint (particle-hole energy shift).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

E_GRID = np.arange(-85.0, 85.0 + 1e-9, 0.5)
NU_GRID = np.round(np.arange(-3.95, 3.95 + 1e-9, 0.05), 4)
FEATURES = ("reset", "branch", "pinned")  # per side
ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    p = os.environ.get("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))
    os.environ["CASCADE_HUNTERS_DATA"] = p
    return Path(p)


@dataclass
class CascadeMap:
    """Raw map: E (meV, increasing), nu (increasing), M with shape (len(E), len(nu))."""
    E: np.ndarray
    nu: np.ndarray
    M: np.ndarray
    label: str
    kind: str  # ipt | offgrid | qmc | exp
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- loaders
def _sorted(E, nu, M):
    E = np.asarray(E, float); nu = np.asarray(nu, float); M = np.asarray(M, float)
    oe = np.argsort(E); on = np.argsort(nu)
    return E[oe], nu[on], M[oe][:, on]


def ipt_map(name: str, r_cf: float = 0.1) -> CascadeMap:
    """IPT grid cascade, A_f + r_cf A_c (the STM tip at an AA site sees mostly f weight), mirrored to nu < 0."""
    data_dir()
    import cascade_hunters as ch
    th = ch.load_theory(name)
    E, nu, M = _sorted(th.w, th.nu, (th.Af + r_cf * th.Ac).T)
    return CascadeMap(E, nu, M, name, "ipt", dict(th.meta) if isinstance(th.meta, dict) else {})


def offgrid_map(run_dir: str | Path, r_cf: float = 0.1) -> CascadeMap:
    """Off-grid tbg-ipt run merged by scripts/08_stretch_offgrid_dmft.py (already mirrored)."""
    z = np.load(Path(run_dir) / "cascade_merged.npz", allow_pickle=True)
    E, nu, M = _sorted(z["w"], z["nu"], (z["Af"] + r_cf * z["Ac"]).T)
    meta = {k: (z[k].item() if z[k].shape == () else None) for k in ("theta", "eps", "w0w1", "T_K", "ipt_terms") if k in z.files}
    return CascadeMap(E, nu, M, Path(run_dir).name, "offgrid", meta)


def qmc_maps() -> dict[str, CascadeMap]:
    from .physics_features import load_qmc_reference
    out = {}
    for key, d in load_qmc_reference(data_dir()).items():
        E, nu, M = _sorted(d["w"], d["nu"], d["A"])
        out[key] = CascadeMap(E, nu, M, key, "qmc", dict(label=d.get("label", key)))
    return out


def exp_map(dataset: str, panel: str) -> CascadeMap:
    """Real map with the authors' gate-to-filling calibration (per-pixel nu_2d taken at the bias closest to 0)."""
    data_dir()
    import cascade_hunters as ch
    e = ch.load_experiment(dataset, panel)
    pm = e["panel_meta"]
    bias = np.asarray(e["bias"], float)
    D = np.asarray(e["didv"], float)
    if "nu_2d" in e:
        nu2 = np.asarray(e["nu_2d"], float)
        nu_lo = float(np.nanmax(np.nanmin(nu2, axis=1)))
        nu_hi = float(np.nanmin(np.nanmax(nu2, axis=1)))
        nu = np.linspace(max(nu_lo, -4.8), min(nu_hi, 4.8), D.shape[1])
        M_rect = np.empty((len(bias), len(nu)))
        for i in range(len(bias)):
            r_nu, r_d = nu2[i], D[i]
            ok = np.isfinite(r_nu) & np.isfinite(r_d)
            o = np.argsort(r_nu[ok])
            M_rect[i] = np.interp(nu, r_nu[ok][o], r_d[ok][o], left=np.nan, right=np.nan)
        D = M_rect
    else:
        nu = np.asarray(ch.io.gate_to_nu(e["gate"], pm), float)
    good = np.isfinite(nu)
    E, nu, M = _sorted(bias, nu[good], D[:, good])
    # merge duplicated fillings (some maps repeat a gate value)
    nu_u, inv = np.unique(np.round(nu, 4), return_inverse=True)
    if len(nu_u) < len(nu):
        Mu = np.zeros((len(E), len(nu_u)))
        cnt = np.bincount(inv)
        for j, k in enumerate(inv):
            Mu[:, k] += M[:, j]
        M = Mu / cnt; nu = nu_u
    meta = dict(dataset=dataset, panel=panel, T_K=pm.get("temperature_K"), site=pm.get("site"),
                twist_angle_deg=pm.get("twist_angle_deg"), heterostrain_percent=pm.get("heterostrain_percent"))
    return CascadeMap(E, nu, M, f"{dataset}/{panel}", "exp", meta)


# ----------------------------------------------------------------------------------------------- standardisation
@dataclass
class Settings:
    sigma_e: float = 1.5   # common Gaussian energy resolution (meV)
    delta: float = 3.0     # half-width of the E_F window for the pinning weight (meV)
    h: float = 0.10        # half-step of the filling derivative
    nu_shift: float = 0.0  # calibration perturbations, used only for experiments (bootstrap)
    nu_scale: float = 1.0


def standardize(cm: CascadeMap, s: Settings = Settings()) -> np.ndarray:
    """Return M on (E_GRID, NU_GRID): resolution, background removal, column normalisation, filling resampling."""
    E, nu, M = cm.E, cm.nu * s.nu_scale + s.nu_shift, cm.M
    # energy: smooth on the native grid, then interpolate to E_GRID
    dE = float(np.median(np.diff(E)))
    Ms = gaussian_filter1d(np.nan_to_num(M), max(s.sigma_e / dE, 1e-3), axis=0, mode="nearest")
    Mi = np.empty((len(E_GRID), M.shape[1]))
    for j in range(M.shape[1]):
        Mi[:, j] = np.interp(E_GRID, E, Ms[:, j], left=np.nan, right=np.nan)
    e_avail = float(min(abs(E.min()), abs(E.max())))
    e_norm = min(50.0, e_avail)
    # background fit within flat-band window |E| <= e_norm; column normalised over all finite E_GRID points
    out = np.full_like(Mi, np.nan)
    for j in range(Mi.shape[1]):
        c = Mi[:, j]
        ok = np.isfinite(c)
        ok_n = ok & (np.abs(E_GRID) <= e_norm)
        if ok_n.sum() < 40:
            continue
        Ec, cc = E_GRID[ok_n], c[ok_n]
        q = cc <= np.quantile(cc, 0.2)
        p = np.polyfit(Ec[q], cc[q], 1)
        r = np.clip(c[ok] - np.polyval(p, E_GRID[ok]), 0.0, None)
        tot = r.sum()
        if tot <= 0:
            continue
        col = np.full(len(E_GRID), np.nan)
        col[ok] = r / tot
        out[:, j] = col
    # filling resampling (only inside the measured range, no extrapolation)
    core = np.abs(E_GRID) <= max(10.0, e_norm - 2.0)
    good = np.isfinite(out[core]).all(axis=0)
    nu_g, out_g = nu[good], out[:, good]
    R = np.full((len(E_GRID), len(NU_GRID)), np.nan)
    if len(nu_g) < 4:
        return R
    inside = (NU_GRID >= nu_g.min()) & (NU_GRID <= nu_g.max())
    for i in range(len(E_GRID)):
        if np.isfinite(out_g[i]).all():
            R[i, inside] = np.interp(NU_GRID[inside], nu_g, out_g[i])
    # do not bridge gaps larger than 0.25 in filling
    gaps = np.diff(nu_g)
    for k in np.where(gaps > 0.25)[0]:
        R[:, (NU_GRID > nu_g[k]) & (NU_GRID < nu_g[k + 1])] = np.nan
    return R


# ----------------------------------------------------------------------------------------------- features
def _jump_curve(R: np.ndarray, s: Settings) -> np.ndarray:
    k = max(int(round(s.h / 0.05)), 1)
    core = np.abs(E_GRID) <= 35.0
    Rc = R[core]
    J = np.full(R.shape[1], np.nan)
    J[k:-k] = np.nansum(np.abs(Rc[:, 2 * k:] - Rc[:, :-2 * k]), axis=0)
    bad = ~np.isfinite(Rc[:, 2 * k:]).all(axis=0) | ~np.isfinite(Rc[:, :-2 * k]).all(axis=0)
    J[k:-k][bad] = np.nan
    return J


def pinning_curve(R: np.ndarray, s: Settings) -> np.ndarray:
    m = np.abs(E_GRID) <= s.delta
    m_fb = np.abs(E_GRID) <= 50.0
    with np.errstate(invalid="ignore", divide="ignore"):
        num = np.nansum(R[m], axis=0)
        den = np.nansum(R[m_fb], axis=0)
        bad = ~np.isfinite(R[m]).all(axis=0) | (den <= 0)
        out = np.where(bad, np.nan, num / np.where(den > 0, den, 1.0))
        return out


def _best_shift(a: np.ndarray, b: np.ndarray, max_shift: float = 40.0) -> float:
    """Energy shift (meV) of spectrum b relative to a that maximises their overlap (b(E) ~ a(E - shift))."""
    n = int(max_shift / 0.5)
    a = a - a.mean(); b = b - b.mean()
    best, arg = -np.inf, 0
    for k in range(-n, n + 1):
        if k >= 0:
            v = np.dot(a[:len(a) - k], b[k:])
        else:
            v = np.dot(a[-k:], b[:len(b) + k])
        if v > best:
            best, arg = v, k
    return arg * 0.5


def _side_features(R, J, P, side: int, s: Settings, kind: str = "ipt", e_avail: float = 85.0) -> dict:
    """side = +1 (electron) or -1 (hole). Works on |nu| so that both sides use the same definitions.

    Reset after integer n: the steepest drop of the weight at E_F, -dP/d|nu|, inside n - 0.3 < |nu| < n + 0.7.
    Branch energy: tracks the true Hubbard cascade branch on the active opposite-sign side of E_F
    (sgn = -side: E > 0 for hole doping nu < 0, E < 0 for electron doping nu > 0), unclipped up to 78 meV on
    theory and restricted to min(48, e_avail - 2) meV on experiments (excluding remote bands).
    """
    out = {}
    resets = {}
    a = side * NU_GRID
    dP = np.full_like(P, np.nan)
    dP[1:-1] = side * (P[2:] - P[:-2]) / 0.1  # d P / d|nu|
    for n in (1, 2, 3):
        lo, hi = n - 0.3, n + 0.7
        sel = np.where((a > lo) & (a < hi))[0]
        ok = sel[np.isfinite(dP[sel])]
        if len(ok) < 12:
            continue
        span = a[ok]
        if span.min() > lo + 0.1 or span.max() < hi - 0.1:
            continue
        j = ok[np.argmin(dP[ok])]
        nu_r = NU_GRID[j]
        resets[n] = nu_r
        out[f"reset_{n}"] = side * nu_r - n
    # True Hubbard cascade branch on the active opposite-sign side of E_F (sgn = -side)
    e_br_max = 78.0 if kind != "exp" else min(48.0, e_avail - 2.0)
    sgn = -side
    for n in (1, 2, 3):
        m = np.where((a > n - 0.3) & (a < n + 0.7))[0]
        e_sel = (sgn * E_GRID >= 4.0) & (sgn * E_GRID <= e_br_max)
        if len(m) < 12 or not np.isfinite(R[e_sel][:, m]).all():
            continue
        Ee = np.abs(E_GRID[e_sel])
        pos = []
        for j in m:
            c = R[e_sel, j]
            pk, pr = find_peaks(c, prominence=0.12 * (c.max() - c.min() + 1e-12))
            if len(pk):
                pos.append(Ee[pk[np.argmax(pr["prominences"])]])
        if len(pos) >= 0.35 * len(m):
            out[f"branch_{n}"] = float(np.percentile(pos, 90))
    # pinned window between consecutive resets (n, n + 1): share of that interval with P above its midpoint
    keys = sorted(resets)
    for n0, n1 in zip(keys[:-1], keys[1:]):
        if n1 != n0 + 1:
            continue
        m = (a > side * resets[n0] + 0.05) & (a < side * resets[n1])
        p = P[m]
        if m.sum() < 5 or np.isfinite(p).mean() < 0.8:
            continue
        p = p[np.isfinite(p)]
        rng = p.max() - p.min()
        if rng > 0:
            out[f"pinned_{n0}"] = float(np.mean((p - p.min()) / rng > 0.5))
    # pinned share: fraction of 0.3 < |nu| < 3.7 where the weight at E_F is above the midpoint of its range
    m = (a > 0.3) & (a < 3.7)
    p = P[m]
    if m.sum() >= 40 and np.isfinite(p).mean() > 0.85:
        p = p[np.isfinite(p)]
        rng = p.max() - p.min()
        if rng > 0:
            out["pinned_all"] = float(np.mean((p - p.min()) / rng > 0.5))
    for f in FEATURES:
        vals = [v for k, v in out.items() if k.startswith(f + "_")]
        out[f] = float(np.mean(vals)) if vals else np.nan
    return out


def cnp_gap_and_mid(R: np.ndarray, kind: str = "ipt", e_avail: float = 85.0) -> tuple[float, float]:
    m = np.abs(NU_GRID) < 0.15
    if m.sum() < 2 or not np.isfinite(R[np.abs(E_GRID) <= min(35.0, e_avail - 2.0)][:, m]).all():
        return np.nan, np.nan
    fin_rows = np.isfinite(R[:, m]).any(axis=1)
    spec = np.full(len(E_GRID), np.nan)
    if fin_rows.any():
        spec[fin_rows] = np.nanmean(R[fin_rows][:, m], axis=1)
    e_cnp_max = 75.0 if kind != "exp" else min(48.0, e_avail - 1.5)

    def _top_peak(mask):
        idx = np.where(mask & np.isfinite(spec))[0]
        if len(idx) < 5:
            return np.nan
        sub = spec[idx]
        if np.max(sub) <= 0:
            return np.nan
        pks, _ = find_peaks(sub, prominence=0.05 * (sub.max() - sub.min() + 1e-12))
        if len(pks):
            return float(E_GRID[idx[pks[np.argmax(sub[pks])]]])
        return float(E_GRID[idx[np.argmax(sub)]])

    ep_pos = _top_peak((E_GRID >= 2.0) & (E_GRID <= e_cnp_max))
    ep_neg = _top_peak((E_GRID <= -2.0) & (E_GRID >= -e_cnp_max))
    if not (np.isfinite(ep_pos) and np.isfinite(ep_neg)):
        return np.nan, np.nan
    return float(ep_pos - ep_neg), float(0.5 * (ep_pos + ep_neg))


def cnp_gap(R: np.ndarray, kind: str = "ipt", e_avail: float = 85.0) -> float:
    return cnp_gap_and_mid(R, kind=kind, e_avail=e_avail)[0]


def features(cm: CascadeMap, s: Settings = Settings(), R: np.ndarray | None = None) -> dict:
    """Feature dictionary of one map: per side `<feature>_<side>` (+ per-n values), `gap`, and `e_mid`."""
    if R is None:
        R = standardize(cm, s)
    e_avail = float(min(abs(cm.E.min()), abs(cm.E.max())))
    J = _jump_curve(R, s)
    P = pinning_curve(R, s)
    out = dict(label=cm.label, kind=cm.kind)
    for side, tag in ((-1, "h"), (+1, "e")):
        for k, v in _side_features(R, J, P, side, s, kind=cm.kind, e_avail=e_avail).items():
            out[f"{k}_{tag}"] = v
    gap, e_mid = cnp_gap_and_mid(R, kind=cm.kind, e_avail=e_avail)
    out["gap"] = gap
    out["e_mid"] = e_mid
    return out


def bootstrap_settings(n_extra: bool = True) -> list[Settings]:
    """Analysis-choice variations used to estimate the measurement uncertainty of experimental features."""
    out = []
    for se in (1.0, 1.5, 2.5):
        for de in (2.0, 3.0, 5.0):
            for h in (0.075, 0.10, 0.15):
                out.append(Settings(sigma_e=se, delta=de, h=h))
    if n_extra:
        for sh in (-0.05, 0.05):
            out.append(Settings(nu_shift=sh))
        for sc in (0.98, 1.02):
            out.append(Settings(nu_scale=sc))
    return out


def side_vector(f: dict, side: str) -> np.ndarray:
    """(reset, branch, pinned, gap) for one side; theory uses the mean of both sides (they are identical)."""
    return np.array([f.get(f"reset_{side}", np.nan), f.get(f"branch_{side}", np.nan),
                     f.get(f"pinned_{side}", np.nan), f.get("gap", np.nan)], float)


def symmetric_vector(f: dict) -> np.ndarray:
    v = np.vstack([side_vector(f, "h"), side_vector(f, "e")])
    fin = np.isfinite(v).any(axis=0)
    out = np.full(v.shape[1], np.nan)
    if fin.any():
        out[fin] = np.nanmean(v[:, fin], axis=0)
    return out
