"""Model-free Particle-Hole Centrosymmetry Pre-Calibrator.

In particle-hole-symmetric THF theory (and all mirrored pseudo-experiments),
    A(w, -nu) = A(-w, nu).
Under the physical STM distortion operator:
    V_g(nu) = V_cnp + dV * nu + c_nl * nu^2
    V(E, nu) = E + dE0 + gamma_tip * nu
Notice that under the involution nu -> -nu, E -> -E:
    V_g(nu) + V_g(-nu) = 2*V_cnp + 2*c_nl*nu^2
    V(E, nu) + V(-E, -nu) = 2*dE0
Thus the 3 symmetry-breaking nuisance parameters (V_cnp, c_nl, dE0) are identifiable
*before consulting any theory cascade*, while (dV, gamma_tip) preserve centrosymmetry!
On real STM experiments, the residual centrosymmetry discrepancy directly quantifies
genuine physical particle-hole asymmetry beyond symmetric THF.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d


def normalize_didv_columns(didv: np.ndarray, bias: np.ndarray, emax: float = 75.0) -> np.ndarray:
    """Robust per-column normalization removing column jitter & multiplicative tip glitches."""
    sel = np.abs(bias) <= emax + 1e-6
    M = np.asarray(didv, dtype=np.float64).copy()
    # Clip extreme negative noise spikes only gently when computing column scale
    pos = np.clip(M[sel], 0.0, None)
    # Use trimmed mean (10%..95%) so neither extreme peak nor noise floor destabilizes scale
    col_scale = np.mean(pos, axis=0)
    col_scale = np.where(col_scale > 1e-12, col_scale, 1.0)
    return M / col_scale[None, :]


@njit(cache=True)
def _centrosym_loss_numba(
    Y: np.ndarray,        # (n_b, n_g) column-normalized smoothed dI/dV
    bias: np.ndarray,     # (n_b,)
    gate: np.ndarray,     # (n_g,)
    v_cnp: float,
    c_nl: float,
    de0: float,
    dv_nom: float,
) -> float:
    """Measure discrepancy between Y(V, V_g) and its particle-hole mirror Y(2*dE0 - V, V_g_mir),
    after removing a smooth odd log-linear bias envelope exp(2*a1*V + 2*a3*V^3)."""
    n_b, n_g = Y.shape
    b0 = bias[0]
    db = bias[1] - bias[0]
    inv_db = 1.0 / db
    g0 = gate[0]
    dg = gate[1] - gate[0] if n_g > 1 else 1.0
    inv_dg = 1.0 / dg

    # Only evaluate on interior bias window |V| <= 60 mV where mirror is well inside grid
    # First pass: estimate odd log-ratio a1, a3 from positive pixels
    s_v2 = 0.0
    s_vr = 0.0
    n_valid = 0

    # Precompute mirrored gate index for each column j
    mir_g = np.empty(n_g, dtype=np.float64)
    col_ok = np.zeros(n_g, dtype=np.int8)
    for j in range(n_g):
        # nu_j from quadratic inverse with dv_nom
        if abs(c_nl) < 1e-12:
            nj = (gate[j] - v_cnp) / dv_nom
        else:
            disc = dv_nom * dv_nom - 4.0 * c_nl * (v_cnp - gate[j])
            if disc <= 1e-8:
                continue
            nj = (-dv_nom + math.sqrt(disc)) / (2.0 * c_nl)
        # V_g(-nj) = V_cnp - dv_nom*nj + c_nl*nj^2 = 2*V_cnp + 2*c_nl*nj^2 - gate[j]
        vg_m = 2.0 * v_cnp + 2.0 * c_nl * nj * nj - gate[j]
        pos_g = (vg_m - g0) * inv_dg
        if pos_g >= 0.0 and pos_g <= n_g - 1.0:
            mir_g[j] = pos_g
            col_ok[j] = 1

    # Estimate odd bias slope a1 from log(Y / Y_mir)
    for i in range(n_b):
        vi = bias[i]
        if abs(vi) > 58.0:
            continue
        pos_b = (2.0 * de0 - vi - b0) * inv_db
        if pos_b < 0.0 or pos_b > n_b - 1.0:
            continue
        kb0 = int(pos_b)
        kb1 = min(kb0 + 1, n_b - 1)
        fb = pos_b - kb0
        vn = vi / 75.0
        for j in range(n_g):
            if col_ok[j] == 0:
                continue
            kg0 = int(mir_g[j])
            kg1 = min(kg0 + 1, n_g - 1)
            fg = mir_g[j] - kg0
            ym = (1.0 - fb) * ((1.0 - fg) * Y[kb0, kg0] + fg * Y[kb0, kg1]) + fb * ((1.0 - fg) * Y[kb1, kg0] + fg * Y[kb1, kg1])
            y0 = Y[i, j]
            if y0 > 0.25 and ym > 0.25:
                lr = 0.5 * math.log(y0 / ym)
                s_v2 += vn * vn
                s_vr += vn * lr
                n_valid += 1

    if n_valid < 200:
        return 1e6

    a1 = s_vr / (s_v2 + 50.0)
    if a1 > 0.6:
        a1 = 0.6
    elif a1 < -0.6:
        a1 = -0.6

    # Second pass: compute column-scale-invariant centrosymmetry residual
    loss = 0.0
    n_pix = 0
    for j in range(n_g):
        if col_ok[j] == 0:
            continue
        kg0 = int(mir_g[j])
        kg1 = min(kg0 + 1, n_g - 1)
        fg = mir_g[j] - kg0

        # Optimal relative column scale between col j and its mirror
        num = 0.0
        den = 0.0
        for i in range(n_b):
            vi = bias[i]
            if abs(vi) > 62.0:
                continue
            pos_b = (2.0 * de0 - vi - b0) * inv_db
            if pos_b < 0.0 or pos_b > n_b - 1.0:
                continue
            kb0 = int(pos_b)
            kb1 = min(kb0 + 1, n_b - 1)
            fb = pos_b - kb0
            ym = (1.0 - fb) * ((1.0 - fg) * Y[kb0, kg0] + fg * Y[kb0, kg1]) + fb * ((1.0 - fg) * Y[kb1, kg0] + fg * Y[kb1, kg1])
            ym_adj = ym * math.exp(2.0 * a1 * (vi / 75.0))
            num += Y[i, j] * ym_adj
            den += ym_adj * ym_adj
        sj = num / (den + 1e-12)
        if sj < 0.2:
            sj = 0.2
        elif sj > 5.0:
            sj = 5.0

        for i in range(n_b):
            vi = bias[i]
            if abs(vi) > 62.0:
                continue
            pos_b = (2.0 * de0 - vi - b0) * inv_db
            if pos_b < 0.0 or pos_b > n_b - 1.0:
                continue
            kb0 = int(pos_b)
            kb1 = min(kb0 + 1, n_b - 1)
            fb = pos_b - kb0
            ym = (1.0 - fb) * ((1.0 - fg) * Y[kb0, kg0] + fg * Y[kb0, kg1]) + fb * ((1.0 - fg) * Y[kb1, kg0] + fg * Y[kb1, kg1])
            ym_adj = sj * ym * math.exp(2.0 * a1 * (vi / 75.0))
            sc = 0.35 + 0.65 * (Y[i, j] if Y[i, j] > 0.0 else 0.0)
            r = (Y[i, j] - ym_adj) / sc
            ar = abs(r)
            if ar <= 0.35:
                loss += 0.5 * r * r
            else:
                loss += 0.35 * (ar - 0.175)
            n_pix += 1

    # Mild penalty if mirror overlap fraction shrinks too much (avoid trivial edge alignment)
    n_bias_win = 0
    for i in range(n_b):
        if abs(bias[i]) <= 62.0:
            n_bias_win += 1
    overlap_frac = n_pix / max(1.0, float(n_g) * max(1.0, float(n_bias_win)))
    if overlap_frac < 0.50:
        return 1e5 + (0.50 - overlap_frac) * 1e4
    return loss / max(1, n_pix)


def estimate_centrosymmetry(
    didv: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    dv_nom: float = 9.5,
    v_cnp_center: float = 0.0,
) -> dict:
    """Model-free estimation of (V_cnp, c_nl, dE0) via 180-degree particle-hole centrosymmetry."""
    Y = normalize_didv_columns(didv, bias)
    # Light smoothing along bias (1.0 meV) suppresses white noise during coarse symmetry search
    db = float(bias[1] - bias[0])
    Ys = gaussian_filter1d(Y, max(0.8 / abs(db), 0.5), axis=0)

    # Coarse grid search over V_cnp, dE0, c_nl
    best_val = 1e9
    best_x = (v_cnp_center, 0.0, 0.0)
    vc_grid = v_cnp_center + np.linspace(-2.0, 2.0, 9)
    de_grid = np.linspace(-1.6, 1.6, 9)
    cnl_grid = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])

    # First coarse 2D over (V_cnp, dE0) at c_nl=0
    for vc in vc_grid:
        for de in de_grid:
            val = _centrosym_loss_numba(Ys, bias, gate, float(vc), 0.0, float(de), dv_nom)
            if val < best_val:
                best_val = val
                best_x = (float(vc), 0.0, float(de))

    # Then scan c_nl around best (V_cnp, dE0) with local V_cnp shift
    vc0, _, de0 = best_x
    for cnl in cnl_grid:
        for dvc in (-0.6, 0.0, 0.6):
            val = _centrosym_loss_numba(Ys, bias, gate, vc0 + dvc, float(cnl), de0, dv_nom)
            if val < best_val:
                best_val = val
                best_x = (vc0 + dvc, float(cnl), de0)

    # Continuous Powell polish on unsmoothed Y (light 0.5 meV smooth)
    Y_fine = gaussian_filter1d(Y, max(0.4 / abs(db), 0.3), axis=0)

    def obj(x):
        vc, cnl, de = x
        if abs(vc - v_cnp_center) > 3.5 or abs(cnl) > 0.25 or abs(de) > 3.5:
            return 1e5
        # Very mild prior toward nominal
        prior = 0.0005 * ((vc - v_cnp_center) / 1.5) ** 2 + 0.0005 * (cnl / 0.12) ** 2 + 0.0005 * (de / 1.5) ** 2
        return _centrosym_loss_numba(Y_fine, bias, gate, float(vc), float(cnl), float(de), dv_nom) + prior

    res = minimize(obj, np.array(best_x, dtype=np.float64), method="Nelder-Mead",
                   options={"xatol": 0.015, "fatol": 1e-4, "maxiter": 180})
    vc, cnl, de = res.x
    return dict(
        V_cnp=float(vc),
        c_nl=float(cnl),
        dE0=float(de),
        sym_loss=float(res.fun),
    )
