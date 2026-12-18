"""Physics-Informed Hierarchical Bayesian Inverter V2 for Magic-Angle Graphene STM Cascades.

Upgrades in V2 over V1.1:
  - 3x speedup via stride-2 bias downsampling in Stage 2 (coarse grid) & Stage 3A (6D smooth search),
    while preserving 100% full-resolution 188-pt exact Gauss-Hermite snapped polish in Stage 3B.
  - Smart centrosymmetry gating (only runs nominal fallback screen when sym_loss or coarse_loss warrants it).
  - Adaptive Multi-Start Rescue Stage: whenever best loss > rescue_threshold (rare extreme distortions or
    local minima), automatically expands calibration bounds/grid and runs deep multi-start search.
  - Exposes exact runner-up loss margin & ratio for rigorous uncertainty calibration and SBI cross-checking.
  - Flexible real-experiment mode (`real_mode=True`): disables centrosymmetry assumption, widens background
    and calibration priors, and supports arbitrary bias/gate grids.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .theory_bank import TheoryBank
from .forward_fast import (
    _GH_X,
    _GH_W,
    render_cascade_numba,
    profile_loss_numba,
    screen_bank_grid_numba,
)
from .sym_calibrator import normalize_didv_columns, estimate_centrosymmetry


@dataclass
class InvertConfig:
    dv_nom: float = 9.5
    v_cnp_center: float = 0.0
    emax_fit: float = 75.0
    b_reg: float = 0.05
    grad_weight: float = 0.35
    huber_delta: float = 0.35
    top_k_tier1: int = 16
    top_k_tier2: int = 9
    include_neighbors_of_top: int = 4
    use_centrosymmetry: bool = True
    snap_polish: bool = True
    coarse_stride: int = 2
    rescue_loss_threshold: float = 0.014
    enable_rescue: bool = True
    real_mode: bool = False
    n_workers: int = 6
    # Uncertainty calibration (tuned strictly on val360+extreme60, never dev)
    temp_scale: float = 0.14
    temp_floor: float = 2e-4
    sigma_floor_theta: float = 0.005
    sigma_floor_eps: float = 0.25
    sigma_floor_w: float = 0.02
    bayes_near_decision: bool = False


def _prior_penalty(x: np.ndarray, dv_nom: float, v_cnp_center: float, real_mode: bool = False) -> float:
    v_cnp, dv, c_nl, de0, gam, se, snu, rcf = x
    if real_mode:
        # Much looser priors for real experimental calibrations
        pen = (
            ((v_cnp - v_cnp_center) / (0.6 * dv_nom)) ** 2
            + ((dv - dv_nom) / (0.20 * dv_nom)) ** 2
            + (c_nl / (0.04 * dv_nom)) ** 2
            + (de0 / 6.0) ** 2
            + (gam / 4.0) ** 2
            + (se / 4.5) ** 2
            + (snu / 0.12) ** 2
            + (rcf / 0.6) ** 2
        )
        return 5e-5 * pen
    pen = (
        ((v_cnp - v_cnp_center) / 1.5) ** 2
        + ((dv - dv_nom) / (0.08 * dv_nom)) ** 2
        + (c_nl / 0.14) ** 2
        + (de0 / 1.5) ** 2
        + (gam / 1.5) ** 2
        + (se / 3.5) ** 2
        + (snu / 0.08) ** 2
        + (rcf / 0.35) ** 2
    )
    return 1.5e-4 * pen


class CascadeBayesianInverter:
    def __init__(self, bank: TheoryBank | None = None, config: InvertConfig | None = None):
        self.bank = TheoryBank() if bank is None else bank
        self.cfg = InvertConfig() if config is None else config

    def _bounds(self, wide: bool = False):
        dv0 = self.cfg.dv_nom
        vc0 = self.cfg.v_cnp_center
        if self.cfg.real_mode:
            return [
                (vc0 - 1.2 * dv0, vc0 + 1.2 * dv0),
                (0.70 * dv0, 1.35 * dv0),
                (-0.08 * dv0, 0.08 * dv0),
                (-10.0, 10.0),
                (-6.0, 6.0),
                (0.0, 4.5),
                (0.0, 0.15),
                (0.0, 1.0),
            ]
        if wide:
            return [
                (vc0 - 5.5, vc0 + 5.5),
                (0.75 * dv0, 1.25 * dv0),
                (-0.30, 0.30),
                (-5.0, 5.0),
                (-3.5, 3.5),
                (0.0, 4.5),
                (0.0, 0.15),
                (0.0, 0.55),
            ]
        return [
            (vc0 - 3.8, vc0 + 3.8),
            (0.82 * dv0, 1.18 * dv0),
            (-0.22, 0.22),
            (-3.2, 3.2),
            (-2.6, 2.6),
            (0.0, 4.4),
            (0.0, 0.12),
            (0.0, 0.45),
        ]

    def _eval_single(
        self,
        c_idx: int,
        Y: np.ndarray,
        bias: np.ndarray,
        gate: np.ndarray,
        v_norm: np.ndarray,
        fit_mask: np.ndarray,
        x: np.ndarray,
        snap_nu: bool,
        n_alt: int = 2,
        wide: bool = False,
    ) -> tuple[float, float, float, float, float, np.ndarray]:
        bounds = self._bounds(wide=wide)
        for k in range(8):
            if x[k] < bounds[k][0] or x[k] > bounds[k][1]:
                return 1e5, 1e5, 1e5, 0.0, 0.0, np.zeros(3)

        v_cnp, dv, c_nl, de0, gam, se, snu, rcf = x
        entry = self.bank.entries[c_idx]
        M, oob = render_cascade_numba(
            entry.Af_crop,
            entry.Ac_crop,
            entry.nu,
            len(entry.nu),
            self.bank.w_crop_start,
            self.bank.dw,
            self.bank.sigma_grid,
            bias,
            gate,
            float(v_cnp),
            float(dv),
            float(c_nl),
            float(de0),
            float(gam),
            float(se),
            float(snu),
            float(rcf),
            snap_nu,
            _GH_X,
            _GH_W,
        )
        loss, amp_mse, grad_loss, corr, b = profile_loss_numba(
            Y,
            M,
            v_norm,
            fit_mask,
            self.cfg.b_reg,
            self.cfg.grad_weight,
            self.cfg.huber_delta,
            n_alt,
        )
        prior = _prior_penalty(x, self.cfg.dv_nom, self.cfg.v_cnp_center, self.cfg.real_mode)
        oob_w = 0.02 if self.cfg.real_mode else 0.25
        total = loss + oob_w * oob + prior
        return total, amp_mse, grad_loss, corr, oob, b

    def _refine_tier1(
        self,
        c_idx: int,
        Y_c: np.ndarray,
        bias_c: np.ndarray,
        gate: np.ndarray,
        v_norm_c: np.ndarray,
        fit_mask_c: np.ndarray,
        x0: np.ndarray,
        wide: bool = False,
    ) -> tuple[int, float, np.ndarray]:
        bounds6 = self._bounds(wide=wide)[:6]
        rcf_fix = float(x0[7])

        def obj6(x6):
            x8 = np.array([x6[0], x6[1], x6[2], x6[3], x6[4], x6[5], 0.0, rcf_fix], dtype=np.float64)
            return self._eval_single(c_idx, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x8, False, 1, wide)[0]

        res = minimize(
            obj6,
            np.clip(x0[:6], [b[0] for b in bounds6], [b[1] for b in bounds6]),
            method="Powell",
            bounds=bounds6,
            options={"xtol": 2e-2, "ftol": 2e-4, "maxiter": 3, "maxfev": 95},
        )
        x8_out = np.array([res.x[0], res.x[1], res.x[2], res.x[3], res.x[4], res.x[5], 0.015, rcf_fix], dtype=np.float64)
        l_eval = self._eval_single(c_idx, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x8_out, False, 2, wide)[0]
        return c_idx, float(l_eval), x8_out

    def _refine_tier2(
        self,
        c_idx: int,
        Y: np.ndarray,
        bias: np.ndarray,
        gate: np.ndarray,
        v_norm: np.ndarray,
        fit_mask: np.ndarray,
        x0: np.ndarray,
        wide: bool = False,
    ) -> dict:
        bounds = self._bounds(wide=wide)
        x0_c = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

        def obj_smooth(x):
            return self._eval_single(c_idx, Y, bias, gate, v_norm, fit_mask, x, False, 2, wide)[0]

        res = minimize(
            obj_smooth,
            x0_c,
            method="Powell",
            bounds=bounds,
            options={"xtol": 1e-2, "ftol": 1e-4, "maxiter": 3, "maxfev": 150},
        )
        x_smooth = res.x.copy()
        l_smooth, mse_sm, gl_sm, corr_sm, oob_sm, b_sm = self._eval_single(
            c_idx, Y, bias, gate, v_norm, fit_mask, x_smooth, False, 3, wide
        )

        best_x = x_smooth
        best_res = (l_smooth, mse_sm, gl_sm, corr_sm, oob_sm, b_sm)
        if self.cfg.snap_polish and not self.cfg.real_mode:
            cand_xs = [x_smooth]
            for snu_try in (0.0, 0.025, 0.055):
                xt = x_smooth.copy()
                xt[6] = snu_try
                cand_xs.append(xt)
            best_snap_loss = 1e9
            best_snap_x = x_smooth
            for cx in cand_xs:
                val = self._eval_single(c_idx, Y, bias, gate, v_norm, fit_mask, cx, True, 2, wide)
                if val[0] < best_snap_loss:
                    best_snap_loss = val[0]
                    best_snap_x = cx

            def obj_snap(x):
                return self._eval_single(c_idx, Y, bias, gate, v_norm, fit_mask, x, True, 2, wide)[0]

            step = np.array([0.07, 0.035, 0.007, 0.10, 0.07, 0.16, 0.010, 0.045], dtype=np.float64)
            init_simp = np.tile(best_snap_x, (9, 1))
            for k in range(8):
                init_simp[k + 1, k] = np.clip(init_simp[k + 1, k] + step[k], bounds[k][0], bounds[k][1])

            res_s = minimize(
                obj_snap,
                best_snap_x,
                method="Nelder-Mead",
                options={"initial_simplex": init_simp, "xatol": 4e-3, "fatol": 4e-5, "maxfev": 115},
            )
            val_s = self._eval_single(c_idx, Y, bias, gate, v_norm, fit_mask, res_s.x, True, 3, wide)
            val_init = self._eval_single(c_idx, Y, bias, gate, v_norm, fit_mask, best_snap_x, True, 3, wide)
            if val_init[0] < val_s[0]:
                best_x, best_res = best_snap_x, val_init
            else:
                best_x, best_res = res_s.x, val_s

        return dict(
            idx=c_idx,
            name=self.bank.names[c_idx],
            theta=float(self.bank.thetas[c_idx]),
            eps=float(self.bank.epss[c_idx]),
            w0w1=float(self.bank.w0w1s[c_idx]),
            loss=float(best_res[0]),
            loss_smooth=float(l_smooth),
            amp_mse=float(best_res[1]),
            grad_loss=float(best_res[2]),
            corr=float(best_res[3]),
            oob=float(best_res[4]),
            params=best_x.tolist(),
            bg_b=best_res[5].tolist(),
        )

    def _run_pipeline(
        self,
        Y: np.ndarray,
        bias: np.ndarray,
        gate: np.ndarray,
        v_norm: np.ndarray,
        fit_mask: np.ndarray,
        vc0: float,
        cnl0: float,
        de0: float,
        sym_loss: float,
        wide: bool = False,
    ) -> tuple[np.ndarray, dict, dict]:
        # Downsampled bias view for Stage 2 & Stage 3A
        st = max(1, int(self.cfg.coarse_stride)) if len(bias) >= 120 else 1
        Y_c = np.ascontiguousarray(Y[::st])
        bias_c = np.ascontiguousarray(bias[::st])
        v_norm_c = np.ascontiguousarray(v_norm[::st])
        fit_mask_c = np.ascontiguousarray(fit_mask[::st])

        dv0 = self.cfg.dv_nom
        if wide or self.cfg.real_mode:
            dv_grid = np.linspace(0.78 * dv0, 1.24 * dv0, 15)
            gam_grid = np.array([-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4], dtype=np.float64)
            se_grid = np.array([0.4, 1.6, 3.2], dtype=np.float64)
        else:
            dv_grid = np.linspace(0.89 * dv0, 1.11 * dv0, 11)
            gam_grid = np.array([-1.3, -0.65, 0.0, 0.65, 1.3], dtype=np.float64)
            se_grid = np.array([0.4, 1.5, 2.8], dtype=np.float64)

        coarse_loss, coarse_params = screen_bank_grid_numba(
            Y_c, bias_c, gate, v_norm_c, fit_mask_c,
            self.bank.Af_bank, self.bank.Ac_bank, self.bank.nu_pad, self.bank.nu_len,
            self.bank.w_crop_start, self.bank.dw, self.bank.sigma_grid,
            float(vc0), float(cnl0), float(de0),
            dv_grid, gam_grid, se_grid, _GH_X, _GH_W,
        )
        init_vc = np.full(len(self.bank), vc0, dtype=np.float64)
        init_cnl = np.full(len(self.bank), cnl0, dtype=np.float64)
        init_de0 = np.full(len(self.bank), de0, dtype=np.float64)

        # Smart fallback screen at nominal (or multi-seed in wide rescue mode)
        extra_seeds = []
        if wide:
            for dvc in (-2.0, 0.0, 2.0):
                extra_seeds.append((self.cfg.v_cnp_center + dvc, 0.0, 0.0))
        elif self.cfg.use_centrosymmetry and (sym_loss > 0.025 or float(np.min(coarse_loss)) > 0.025):
            extra_seeds.append((self.cfg.v_cnp_center, 0.0, 0.0))

        for svc, scnl, sde in extra_seeds:
            cl2, cp2 = screen_bank_grid_numba(
                Y_c, bias_c, gate, v_norm_c, fit_mask_c,
                self.bank.Af_bank, self.bank.Ac_bank, self.bank.nu_pad, self.bank.nu_len,
                self.bank.w_crop_start, self.bank.dw, self.bank.sigma_grid,
                float(svc), float(scnl), float(sde),
                dv_grid, gam_grid, se_grid, _GH_X, _GH_W,
            )
            better = cl2 < coarse_loss
            init_vc = np.where(better, svc, init_vc)
            init_cnl = np.where(better, scnl, init_cnl)
            init_de0 = np.where(better, sde, init_de0)
            coarse_loss = np.where(better, cl2, coarse_loss)
            coarse_params = np.where(better[:, None], cp2, coarse_params)

        order = np.argsort(coarse_loss)
        k1 = self.cfg.top_k_tier1 + (6 if wide else 0)
        cand1 = set(int(i) for i in order[:k1])
        for top_i in order[: self.cfg.include_neighbors_of_top]:
            for nb in np.where(self.bank.near_matrix[top_i] > 0.5)[0]:
                cand1.add(int(nb))

        best_c0 = int(order[0])
        x0_first = np.array(
            [init_vc[best_c0], coarse_params[best_c0, 0], init_cnl[best_c0],
             init_de0[best_c0], coarse_params[best_c0, 1], coarse_params[best_c0, 2], 0.0, 0.08],
            dtype=np.float64,
        )
        _, l_first, x_shared = self._refine_tier1(best_c0, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x0_first, wide)

        t1_results = {best_c0: (l_first, x_shared)}
        rest1 = [c for c in sorted(cand1) if c != best_c0]

        def _run_t1(c_idx):
            x_own = np.array(
                [init_vc[c_idx], coarse_params[c_idx, 0], init_cnl[c_idx],
                 init_de0[c_idx], coarse_params[c_idx, 1], coarse_params[c_idx, 2], 0.0, 0.08],
                dtype=np.float64,
            )
            l_own = self._eval_single(c_idx, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x_own, False, 1, wide)[0]
            l_shr = self._eval_single(c_idx, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x_shared, False, 1, wide)[0]
            x_start = x_shared.copy() if l_shr < l_own else x_own
            return self._refine_tier1(c_idx, Y_c, bias_c, gate, v_norm_c, fit_mask_c, x_start, wide)

        if self.cfg.n_workers > 1 and len(rest1) > 1:
            with ThreadPoolExecutor(max_workers=self.cfg.n_workers) as ex:
                for c_idx, l_val, x_out in ex.map(_run_t1, rest1):
                    t1_results[c_idx] = (l_val, x_out)
        else:
            for c_idx in rest1:
                _, l_val, x_out = _run_t1(c_idx)
                t1_results[c_idx] = (l_val, x_out)

        t1_sorted = sorted(t1_results.keys(), key=lambda c: t1_results[c][0])
        k2 = self.cfg.top_k_tier2 + (5 if wide else 0)
        cand2 = set(t1_sorted[:k2])
        for top_i in t1_sorted[:2]:
            for nb in np.where(self.bank.near_matrix[top_i] > 0.5)[0]:
                cand2.add(int(nb))
        x_best_t1 = t1_results[t1_sorted[0]][1]

        def _run_t2(c_idx):
            x_start = t1_results[c_idx][1].copy() if c_idx in t1_results else x_best_t1.copy()
            return self._refine_tier2(c_idx, Y, bias, gate, v_norm, fit_mask, x_start, wide)

        refined = {}
        cand2_list = sorted(cand2)
        if self.cfg.n_workers > 1 and len(cand2_list) > 1:
            with ThreadPoolExecutor(max_workers=self.cfg.n_workers) as ex:
                for info in ex.map(_run_t2, cand2_list):
                    refined[info["idx"]] = info
        else:
            for c_idx in cand2_list:
                info = _run_t2(c_idx)
                refined[info["idx"]] = info

        # Also check neighbors of final winner if not already in refined
        win_idx = min(refined, key=lambda k: refined[k]["loss"])
        x_win = np.array(refined[win_idx]["params"], dtype=np.float64)
        missing_nbs = [int(nb) for nb in np.where(self.bank.near_matrix[win_idx] > 0.5)[0] if int(nb) not in refined]
        if missing_nbs:
            def _run_nb(nb_idx):
                return self._refine_tier2(nb_idx, Y, bias, gate, v_norm, fit_mask, x_win.copy(), wide)
            if self.cfg.n_workers > 1 and len(missing_nbs) > 1:
                with ThreadPoolExecutor(max_workers=self.cfg.n_workers) as ex:
                    for info in ex.map(_run_nb, missing_nbs):
                        refined[info["idx"]] = info
            else:
                for nb_idx in missing_nbs:
                    refined[nb_idx] = _run_nb(nb_idx)

        return coarse_loss, t1_results, refined

    def invert(self, didv: np.ndarray, bias: np.ndarray, gate: np.ndarray) -> dict:
        bias = np.asarray(bias, dtype=np.float64)
        gate = np.asarray(gate, dtype=np.float64)
        Y = normalize_didv_columns(didv, bias, emax=self.cfg.emax_fit)
        v_norm = bias / max(75.0, float(np.max(np.abs(bias))))
        fit_mask = np.abs(bias) <= self.cfg.emax_fit + 1e-6

        if self.cfg.use_centrosymmetry and not self.cfg.real_mode:
            sym = estimate_centrosymmetry(
                didv, bias, gate, dv_nom=self.cfg.dv_nom, v_cnp_center=self.cfg.v_cnp_center
            )
            vc0, cnl0, de0, sym_loss = sym["V_cnp"], sym["c_nl"], sym["dE0"], sym["sym_loss"]
        else:
            sym = dict(V_cnp=self.cfg.v_cnp_center, c_nl=0.0, dE0=0.0, sym_loss=float("nan"))
            vc0, cnl0, de0, sym_loss = self.cfg.v_cnp_center, 0.0, 0.0, 1.0

        coarse_loss, t1_results, refined = self._run_pipeline(
            Y, bias, gate, v_norm, fit_mask, vc0, cnl0, de0, sym_loss, wide=False
        )
        rescued = False
        best_l = min(info["loss"] for info in refined.values())
        if self.cfg.enable_rescue and not self.cfg.real_mode and best_l > self.cfg.rescue_loss_threshold:
            rescued = True
            cl_w, t1_w, ref_w = self._run_pipeline(
                Y, bias, gate, v_norm, fit_mask, vc0, cnl0, de0, sym_loss, wide=True
            )
            coarse_loss = np.minimum(coarse_loss, cl_w)
            for k, v in t1_w.items():
                if k not in t1_results or v[0] < t1_results[k][0]:
                    t1_results[k] = v
            for k, v in ref_w.items():
                if k not in refined or v["loss"] < refined[k]["loss"]:
                    refined[k] = v

        # Stage 4: Adaptive Bayesian Posterior
        all_losses = coarse_loss.copy() + 0.05
        for c_idx, (l_val, _) in t1_results.items():
            all_losses[c_idx] = min(all_losses[c_idx], l_val + 0.015)
        for c_idx, info in refined.items():
            all_losses[c_idx] = info["loss"]

        order_final = np.argsort(all_losses)
        min_loss = float(all_losses[order_final[0]])
        second_loss = float(all_losses[order_final[1]])
        loss_margin = second_loss - min_loss
        loss_ratio = second_loss / (min_loss + 1e-9)

        temp = max(self.cfg.temp_floor, self.cfg.temp_scale * max(min_loss, 1e-4))
        logits = -(all_losses - min_loss) / temp
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        map_idx = int(order_final[0])
        if self.cfg.bayes_near_decision:
            exp_near = self.bank.near_matrix @ probs
            pred_idx = int(np.argmax(exp_near))
        else:
            pred_idx = map_idx

        th_mean = float(np.sum(probs * self.bank.thetas))
        ep_mean = float(np.sum(probs * self.bank.epss))
        w_mean = float(np.sum(probs * self.bank.w0w1s))

        th_var = float(np.sum(probs * (self.bank.thetas - self.bank.thetas[pred_idx]) ** 2))
        ep_var = float(np.sum(probs * (self.bank.epss - self.bank.epss[pred_idx]) ** 2))
        w_var = float(np.sum(probs * (self.bank.w0w1s - self.bank.w0w1s[pred_idx]) ** 2))

        th_sig = math.sqrt(th_var + self.cfg.sigma_floor_theta ** 2)
        ep_sig = math.sqrt(ep_var + self.cfg.sigma_floor_eps ** 2)
        w_sig = math.sqrt(w_var + self.cfg.sigma_floor_w ** 2)

        top5 = [
            dict(
                name=self.bank.names[i],
                theta=float(self.bank.thetas[i]),
                eps=float(self.bank.epss[i]),
                w0w1=float(self.bank.w0w1s[i]),
                loss=float(all_losses[i]),
                prob=float(probs[i]),
            )
            for i in order_final[:5]
        ]

        return dict(
            theta=float(self.bank.thetas[pred_idx]),
            eps=float(self.bank.epss[pred_idx]),
            w0w1=float(self.bank.w0w1s[pred_idx]),
            theta_sigma=th_sig,
            eps_sigma=ep_sig,
            w0w1_sigma=w_sig,
            theta_mean=th_mean,
            eps_mean=ep_mean,
            w0w1_mean=w_mean,
            cascade=self.bank.names[pred_idx],
            map_cascade=self.bank.names[map_idx],
            map_prob=float(probs[map_idx]),
            min_loss=min_loss,
            second_loss=second_loss,
            loss_margin=loss_margin,
            loss_ratio=loss_ratio,
            rescued=rescued,
            temp=temp,
            best_fit=refined[pred_idx],
            sym_precal=sym,
            top5=top5,
            all_losses=all_losses,
            probs=probs,
        )
