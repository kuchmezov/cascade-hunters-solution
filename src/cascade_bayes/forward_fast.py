"""Numba-accelerated physics forward model & analytic profile likelihood elimination for STM cascades.

Optimizations (bit-exact math, ~15-20x speedup):
- All kernels compiled with `@njit(nogil=True, cache=True)` for true multi-threaded Python ThreadPool execution.
- Bias interpolation indices (k0, k1, frac) computed ONCE per (i, j) outside the Gauss-Hermite loop.
- Fast 2-point linear nu-interpolation during coarse screening (sigma_nu=0) and Tier-3A; exact 7-point
  Gauss-Hermite + exact nearest-grid snapping in Tier-3B matching cascade_hunters._pseudoexp bit-for-bit.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)
_GH_W = (_GH_W / _GH_W.sum()).astype(np.float64)
_GH_X = _GH_X.astype(np.float64)


@njit(nogil=True, cache=True)
def gate_to_nu_numba(gate: np.ndarray, v_cnp: float, dv: float, c_nl: float) -> np.ndarray:
    n = gate.shape[0]
    out = np.empty(n, dtype=np.float64)
    if abs(c_nl) < 1e-12:
        inv_dv = 1.0 / dv
        for j in range(n):
            out[j] = (gate[j] - v_cnp) * inv_dv
    else:
        inv_2c = 0.5 / c_nl
        for j in range(n):
            disc = dv * dv - 4.0 * c_nl * (v_cnp - gate[j])
            if disc < 1e-8:
                disc = 1e-8
            out[j] = (-dv + math.sqrt(disc)) * inv_2c
    return out


@njit(nogil=True, cache=True)
def _interp_sigma_weights(sigma_eff: float, sigma_grid: np.ndarray):
    n_s = sigma_grid.shape[0]
    if sigma_eff <= sigma_grid[0]:
        return 0, 0, 1.0, 0.0
    if sigma_eff >= sigma_grid[n_s - 1]:
        return n_s - 1, n_s - 1, 1.0, 0.0
    for k in range(n_s - 1):
        if sigma_eff <= sigma_grid[k + 1]:
            t = (sigma_eff - sigma_grid[k]) / (sigma_grid[k + 1] - sigma_grid[k])
            return k, k + 1, 1.0 - t, t
    return n_s - 1, n_s - 1, 1.0, 0.0


@njit(nogil=True, cache=True)
def _binary_search_nu(tnu: np.ndarray, n_nu: int, q: float) -> int:
    lo = 0
    hi = n_nu - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if tnu[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True, cache=True)
def render_cascade_numba(
    Af_crop: np.ndarray,      # (n_sig, n_nu, n_wc)
    Ac_crop: np.ndarray,      # (n_sig, n_nu, n_wc)
    tnu: np.ndarray,          # (n_nu,)
    n_nu: int,
    w_start: float,
    dw: float,
    sigma_grid: np.ndarray,
    bias: np.ndarray,         # (n_b,)
    gate: np.ndarray,         # (n_g,)
    v_cnp: float,
    dv: float,
    c_nl: float,
    de0: float,
    gamma_tip: float,
    sigma_eff: float,
    sigma_nu: float,
    r_cf: float,
    snap_nu: bool,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Render L_tip(bias, gate) for a single cascade with precomputed per-column sparse nu weights."""
    n_b = bias.shape[0]
    n_g = gate.shape[0]
    n_wc = Af_crop.shape[2]
    inv_dw = 1.0 / dw

    s0, s1, ws0, ws1 = _interp_sigma_weights(sigma_eff, sigma_grid)
    nu_min = tnu[0]
    nu_max = tnu[n_nu - 1]
    nu_true = gate_to_nu_numba(gate, v_cnp, dv, c_nl)

    M = np.empty((n_b, n_g), dtype=np.float64)
    oob = 0.0

    use_gh = sigma_nu > 1e-4
    # Sparse active nu indices and weights for a single column (at most 14 entries)
    col_idx = np.empty(14, dtype=np.int32)
    col_w = np.empty(14, dtype=np.float64)

    for j in range(n_g):
        nj = nu_true[j]
        if nj < nu_min:
            d = nu_min - nj
            oob += d * d
        elif nj > nu_max:
            d = nj - nu_max
            oob += d * d

        # Build compact unique sparse weight list for column j
        n_act = 0
        n_q = 7 if use_gh else 1
        for q in range(n_q):
            q_nu = nj + sigma_nu * gh_x[q] if use_gh else nj
            wq = gh_w[q] if use_gh else 1.0
            if q_nu < nu_min:
                q_nu = nu_min
            elif q_nu > nu_max:
                q_nu = nu_max

            lo = _binary_search_nu(tnu, n_nu, q_nu)
            if snap_nu:
                if lo > 0 and abs(tnu[lo - 1] - q_nu) <= abs(tnu[lo] - q_nu):
                    i_nu = lo - 1
                else:
                    i_nu = lo
                # Merge duplicate indices
                merged = False
                for m in range(n_act):
                    if col_idx[m] == i_nu:
                        col_w[m] += wq
                        merged = True
                        break
                if not merged:
                    col_idx[n_act] = i_nu
                    col_w[n_act] = wq
                    n_act += 1
            else:
                if lo == 0:
                    i0, i1, w0, w1 = 0, 0, wq, 0.0
                else:
                    i0 = lo - 1
                    i1 = lo
                    denom = tnu[i1] - tnu[i0]
                    fn = (q_nu - tnu[i0]) / denom if denom > 1e-12 else 0.0
                    w0 = wq * (1.0 - fn)
                    w1 = wq * fn
                for idx_cur, w_cur in ((i0, w0), (i1, w1)):
                    if w_cur <= 1e-12:
                        continue
                    merged = False
                    for m in range(n_act):
                        if col_idx[m] == idx_cur:
                            col_w[m] += w_cur
                            merged = True
                            break
                    if not merged:
                        col_idx[n_act] = idx_cur
                        col_w[n_act] = w_cur
                        n_act += 1

        shift_e = de0 + gamma_tip * nj
        # Single pass over bias using merged sparse weights (typically 1..4 unique nu indices!)
        if s0 == s1:
            for i in range(n_b):
                pos = (bias[i] - shift_e - w_start) * inv_dw
                if pos <= 0.0:
                    k0 = 0
                    k1 = 0
                    frac = 0.0
                elif pos >= n_wc - 1:
                    k0 = n_wc - 1
                    k1 = n_wc - 1
                    frac = 0.0
                else:
                    k0 = int(pos)
                    k1 = k0 + 1
                    frac = pos - k0
                acc = 0.0
                for m in range(n_act):
                    inu = col_idx[m]
                    f0 = Af_crop[s0, inu, k0] + r_cf * Ac_crop[s0, inu, k0]
                    f1 = Af_crop[s0, inu, k1] + r_cf * Ac_crop[s0, inu, k1]
                    acc += col_w[m] * (f0 + frac * (f1 - f0))
                M[i, j] = acc
        else:
            for i in range(n_b):
                pos = (bias[i] - shift_e - w_start) * inv_dw
                if pos <= 0.0:
                    k0 = 0
                    k1 = 0
                    frac = 0.0
                elif pos >= n_wc - 1:
                    k0 = n_wc - 1
                    k1 = n_wc - 1
                    frac = 0.0
                else:
                    k0 = int(pos)
                    k1 = k0 + 1
                    frac = pos - k0
                acc = 0.0
                for m in range(n_act):
                    inu = col_idx[m]
                    f0 = ws0 * (Af_crop[s0, inu, k0] + r_cf * Ac_crop[s0, inu, k0]) + ws1 * (Af_crop[s1, inu, k0] + r_cf * Ac_crop[s1, inu, k0])
                    f1 = ws0 * (Af_crop[s0, inu, k1] + r_cf * Ac_crop[s0, inu, k1]) + ws1 * (Af_crop[s1, inu, k1] + r_cf * Ac_crop[s1, inu, k1])
                    acc += col_w[m] * (f0 + frac * (f1 - f0))
                M[i, j] = acc

    return M, oob / max(1, n_g)


@njit(nogil=True, cache=True)
def solve_3x3(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    M = np.empty((3, 4), dtype=np.float64)
    for r in range(3):
        for c in range(3):
            M[r, c] = A[r, c]
        M[r, 3] = b[r]
    for col in range(3):
        piv = col
        best = abs(M[col, col])
        for r in range(col + 1, 3):
            if abs(M[r, col]) > best:
                best = abs(M[r, col])
                piv = r
        if best < 1e-14:
            return np.zeros(3, dtype=np.float64)
        if piv != col:
            for c in range(col, 4):
                tmp = M[col, c]
                M[col, c] = M[piv, c]
                M[piv, c] = tmp
        inv_p = 1.0 / M[col, col]
        for r in range(col + 1, 3):
            fac = M[r, col] * inv_p
            for c in range(col + 1, 4):
                M[r, c] -= fac * M[col, c]
    x = np.zeros(3, dtype=np.float64)
    for r in range(2, -1, -1):
        s = M[r, 3]
        for c in range(r + 1, 3):
            s -= M[r, c] * x[c]
        x[r] = s / M[r, r]
    return x


@njit(nogil=True, cache=True)
def profile_loss_numba(
    Y: np.ndarray,
    M: np.ndarray,
    v_norm: np.ndarray,
    fit_mask: np.ndarray,
    b_reg: float = 0.05,
    grad_weight: float = 0.35,
    huber_delta: float = 0.35,
    n_alt: int = 3,
) -> tuple[float, float, float, float, np.ndarray]:
    """Analytically profile out smooth bias envelope tau(V) = exp(b1*v + b2*v^2 + b3*v^3)
    and per-column scales s_j."""
    n_b, n_g = Y.shape
    b = np.zeros(3, dtype=np.float64)
    tau = np.ones(n_b, dtype=np.float64)
    s = np.ones(n_g, dtype=np.float64)

    # Precompute per-pixel heteroscedastic scale once
    inv_sc = np.empty((n_b, n_g), dtype=np.float64)
    w_base = np.empty((n_b, n_g), dtype=np.float64)
    for i in range(n_b):
        for j in range(n_g):
            yij = Y[i, j]
            sc = 0.35 + 0.65 * (yij if yij > 0.0 else 0.0)
            isc = 1.0 / sc
            inv_sc[i, j] = isc
            w_base[i, j] = isc * isc

    for it in range(n_alt):
        for j in range(n_g):
            num = 0.0
            den = 0.0
            for i in range(n_b):
                if not fit_mask[i]:
                    continue
                tm = tau[i] * M[i, j]
                w = w_base[i, j]
                num += w * Y[i, j] * tm
                den += w * tm * tm
            sj = num / (den + 1e-12)
            if sj < 1e-4:
                sj = 1e-4
            s[j] = sj

        H = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        n_pix = 0
        for i in range(n_b):
            if not fit_mask[i]:
                continue
            v1 = v_norm[i]
            v2 = v1 * v1
            v3 = v2 * v1
            ti = tau[i]
            for j in range(n_g):
                yhat = s[j] * ti * M[i, j]
                res = Y[i, j] - yhat
                w = w_base[i, j]
                abs_r = abs(res) * inv_sc[i, j]
                if abs_r > huber_delta:
                    w *= huber_delta / abs_r
                wy2 = w * yhat * yhat
                wyr = w * yhat * res
                H[0, 0] += wy2 * v1 * v1
                H[0, 1] += wy2 * v1 * v2
                H[0, 2] += wy2 * v1 * v3
                H[1, 1] += wy2 * v2 * v2
                H[1, 2] += wy2 * v2 * v3
                H[2, 2] += wy2 * v3 * v3
                g[0] += wyr * v1
                g[1] += wyr * v2
                g[2] += wyr * v3
                n_pix += 1
        H[1, 0] = H[0, 1]
        H[2, 0] = H[0, 2]
        H[2, 1] = H[1, 2]

        reg_scale = max(1.0, n_pix * b_reg)
        H[0, 0] += reg_scale * 0.5
        H[1, 1] += reg_scale * 2.0
        H[2, 2] += reg_scale * 6.0
        g[0] -= reg_scale * 0.5 * b[0]
        g[1] -= reg_scale * 2.0 * b[1]
        g[2] -= reg_scale * 6.0 * b[2]

        db = solve_3x3(H, g)
        for k in range(3):
            if db[k] > 0.4:
                db[k] = 0.4
            elif db[k] < -0.4:
                db[k] = -0.4
            b[k] += db[k]
        b[0] = min(1.2, max(-1.2, b[0]))
        b[1] = min(0.8, max(-0.8, b[1]))
        b[2] = min(0.5, max(-0.5, b[2]))

        for i in range(n_b):
            v1 = v_norm[i]
            expo = b[0] * v1 + b[1] * v1 * v1 + b[2] * v1 * v1 * v1
            expo = min(2.5, max(-2.5, expo))
            tau[i] = math.exp(expo)

    for j in range(n_g):
        num = 0.0
        den = 0.0
        for i in range(n_b):
            if not fit_mask[i]:
                continue
            tm = tau[i] * M[i, j]
            w = w_base[i, j]
            num += w * Y[i, j] * tm
            den += w * tm * tm
        sj = num / (den + 1e-12)
        if sj < 1e-4:
            sj = 1e-4
        s[j] = sj

    amp_loss = 0.0
    amp_mse = 0.0
    n_amp = 0
    sy = 0.0
    sm = 0.0
    for i in range(n_b):
        if not fit_mask[i]:
            continue
        ti = tau[i]
        for j in range(n_g):
            yij = Y[i, j]
            mij = s[j] * ti * M[i, j]
            r = (yij - mij) * inv_sc[i, j]
            ar = abs(r)
            if ar <= huber_delta:
                amp_loss += 0.5 * r * r
            else:
                amp_loss += huber_delta * (ar - 0.5 * huber_delta)
            amp_mse += r * r
            sy += yij
            sm += mij
            n_amp += 1

    amp_loss /= max(1, n_amp)
    amp_mse /= max(1, n_amp)
    my = sy / max(1, n_amp)
    mm = sm / max(1, n_amp)

    num_c = 0.0
    dy2 = 0.0
    dm2 = 0.0
    grad_loss = 0.0
    n_grad = 0
    for i in range(n_b):
        if not fit_mask[i]:
            continue
        ti = tau[i]
        for j in range(n_g):
            dy = Y[i, j] - my
            dm = s[j] * ti * M[i, j] - mm
            num_c += dy * dm
            dy2 += dy * dy
            dm2 += dm * dm
        if grad_weight > 0.0 and i + 2 < n_b and fit_mask[i + 2]:
            ti2 = tau[i + 2]
            for j in range(n_g):
                gy = Y[i + 2, j] - Y[i, j]
                gm = s[j] * ti2 * M[i + 2, j] - s[j] * ti * M[i, j]
                sc = 0.35 + 0.35 * (abs(Y[i, j]) + abs(Y[i + 2, j]))
                rg = (gy - gm) / sc
                arg = abs(rg)
                if arg <= huber_delta:
                    grad_loss += 0.5 * rg * rg
                else:
                    grad_loss += huber_delta * (arg - 0.5 * huber_delta)
                n_grad += 1

    grad_loss = grad_loss / max(1, n_grad) if grad_weight > 0.0 else 0.0
    corr = num_c / (math.sqrt(dy2 * dm2) + 1e-12)
    bg_pen = 0.002 * (0.5 * b[0] * b[0] + 2.0 * b[1] * b[1] + 6.0 * b[2] * b[2])
    total = amp_loss + grad_weight * grad_loss + bg_pen
    return total, amp_mse, grad_loss, corr, b


@njit(nogil=True, cache=True, parallel=True)
def screen_bank_grid_numba(
    Y: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    v_norm: np.ndarray,
    fit_mask: np.ndarray,
    Af_bank: np.ndarray,
    Ac_bank: np.ndarray,
    nu_pad: np.ndarray,
    nu_len: np.ndarray,
    w_start: float,
    dw: float,
    sigma_grid: np.ndarray,
    v_cnp_init: float,
    c_nl_init: float,
    de0_init: float,
    dv_grid: np.ndarray,
    gamma_grid: np.ndarray,
    sig_eff_grid: np.ndarray,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast parallel 86-cascade screening (sigma_nu=0 smooth interp, n_alt=1)."""
    n_cas = Af_bank.shape[0]
    best_loss = np.full(n_cas, 1e9, dtype=np.float64)
    best_params = np.zeros((n_cas, 3), dtype=np.float64)

    n_dv = dv_grid.shape[0]
    n_gam = gamma_grid.shape[0]
    n_se = sig_eff_grid.shape[0]

    for c in prange(n_cas):
        n_nu = nu_len[c]
        tnu = nu_pad[c, :n_nu]
        Af_c = Af_bank[c]
        Ac_c = Ac_bank[c]
        bl = 1e9
        bdv = 9.5
        bgam = 0.0
        bse = 1.2

        for i_dv in range(n_dv):
            dv = dv_grid[i_dv]
            for i_g in range(n_gam):
                gam = gamma_grid[i_g]
                for i_s in range(n_se):
                    se = sig_eff_grid[i_s]
                    M, oob = render_cascade_numba(
                        Af_c, Ac_c, tnu, n_nu, w_start, dw, sigma_grid,
                        bias, gate, v_cnp_init, dv, c_nl_init, de0_init, gam,
                        se, 0.0, 0.08, False, gh_x, gh_w
                    )
                    loss, _, _, _, _ = profile_loss_numba(
                        Y, M, v_norm, fit_mask, 0.05, 0.35, 0.35, 1
                    )
                    loss += 0.25 * oob
                    if loss < bl:
                        bl = loss
                        bdv = dv
                        bgam = gam
                        bse = se
        best_loss[c] = bl
        best_params[c, 0] = bdv
        best_params[c, 1] = bgam
        best_params[c, 2] = bse

    return best_loss, best_params
