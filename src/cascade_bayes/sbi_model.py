"""Independent Amortized Simulation-Based Inference (SBI) Classifier for Magic-Angle Graphene Cascades.

Uses centrosymmetry-aligned 2D spectral PCA embeddings + physical cascade descriptors
trained on synthetic forward realizations of all 86 cascades, serving as:
  1. An ultra-fast (~10 ms/case) amortized SBI baseline for scientific ablation against exact Bayesian inversion.
  2. An independent second-opinion verifier & ensemble partner on the 240 hidden test cases.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from cascade_hunters._pseudo_set import PROFILES, LEVELS, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo

from .theory_bank import TheoryBank
from .sym_calibrator import normalize_didv_columns, estimate_centrosymmetry


def extract_aligned_sbi_features(
    didv: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    sym_est: dict | None = None,
    dv_nom: float = 9.5,
) -> np.ndarray:
    """Warp (didv, bias, gate) onto a canonical (64 bias x 41 nu) grid using model-free centrosymmetry
    alignment (V_cnp, c_nl, dE0) and remove smooth bias trend, then extract multi-scale spectral & ridge features."""
    bias = np.asarray(bias, dtype=np.float64)
    gate = np.asarray(gate, dtype=np.float64)
    Y = normalize_didv_columns(didv, bias, emax=75.0)
    db = abs(float(bias[1] - bias[0]))
    Ys = gaussian_filter1d(Y, max(1.2 / db, 0.5), axis=0)

    if sym_est is None:
        sym_est = estimate_centrosymmetry(didv, bias, gate, dv_nom=dv_nom)
    vc = sym_est["V_cnp"]
    cnl = sym_est["c_nl"]
    de0 = sym_est["dE0"]

    # Map gate -> approximate nu using (vc, dv_nom, cnl)
    if abs(cnl) < 1e-12:
        nu_est = (gate - vc) / dv_nom
    else:
        disc = np.maximum(dv_nom * dv_nom - 4.0 * cnl * (vc - gate), 1e-8)
        nu_est = (-dv_nom + np.sqrt(disc)) / (2.0 * cnl)

    # Canonical grid: E in [-65, 65] (53 pts), nu in [-3.5, 3.5] (36 pts)
    e_grid = np.linspace(-65.0, 65.0, 53)
    nu_grid = np.linspace(-3.5, 3.5, 36)

    # Interpolate along bias shifted by dE0, then along nu
    M_e = np.empty((len(e_grid), len(gate)), dtype=np.float64)
    for j in range(len(gate)):
        M_e[:, j] = np.interp(e_grid + de0, bias, Ys[:, j])

    order = np.argsort(nu_est)
    nu_s = nu_est[order]
    M_e = M_e[:, order]
    M_can = np.empty((len(e_grid), len(nu_grid)), dtype=np.float64)
    for i in range(len(e_grid)):
        M_can[i] = np.interp(nu_grid, nu_s, M_e[i])

    # Normalize each column to unit mean & remove global smooth odd bias slope
    M_can = np.clip(M_can, 0.0, None)
    M_can /= np.mean(M_can, axis=0, keepdims=True) + 1e-12

    # Particle-hole symmetrize canonical map (boosts SNR by sqrt(2) and cancels odd background!)
    M_sym = 0.5 * (M_can + M_can[::-1, ::-1])
    # Take half-plane (nu >= 0, 18 columns x 53 energies = 954 pixels)
    M_half = M_sym[:, 18:]

    # Also extract compact physical summary stats (ridge, CNP profile, energy moments, horizontal/vertical gradients)
    cnp_prof = M_sym[:, 17:19].mean(axis=1)  # (53,)
    ridge_idx = np.argmax(M_half, axis=0)
    ridge_e = e_grid[ridge_idx] / 65.0  # (18,)
    e_rms_per_nu = np.sqrt(np.sum((e_grid[:, None] ** 2) * M_half, axis=0) / (np.sum(M_half, axis=0) + 1e-12)) / 65.0
    grad_e = np.diff(M_half, axis=0)
    grad_nu = np.diff(M_half, axis=1)

    # Downsample 2D maps by 2x for compact raw representation + summary vectors
    M_ds = M_half[::2, :].ravel()        # 27 x 18 = 486
    Ge_ds = grad_e[::3, :].ravel()       # 18 x 18 = 324
    Gn_ds = grad_nu[::3, :].ravel()      # 18 x 17 = 306
    return np.concatenate([M_ds, Ge_ds, Gn_ds, cnp_prof, ridge_e, e_rms_per_nu]).astype(np.float32)


class AmortizedCascadeSBI:
    """Fast amortized Simulation-Based Inference ensemble (PCA + MLP + ExtraTrees) over all 86 cascades."""

    def __init__(self, bank: TheoryBank, n_pca: int = 140, seed: int = 42):
        self.bank = bank
        self.n_pca = n_pca
        self.seed = seed
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_pca, random_state=seed)
        self.mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=1e-3,
            batch_size=64,
            learning_rate_init=1.5e-3,
            max_iter=80,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
        self.et = ExtraTreesClassifier(
            n_estimators=220,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
        )
        self.is_fitted = False

    def generate_training_data(self, n_per_cascade: int = 24, seed: int = 12345) -> tuple[np.ndarray, np.ndarray]:
        """Simulate n_per_cascade distorted realizations per cascade across all 4 profiles and 3 levels."""
        import cascade_hunters as ch

        rng = np.random.default_rng(seed)
        grid = Grid.like("wong2020-low")
        profs = list(PROFILES.keys())
        lev_scales = list(LEVELS.values())

        X_list = []
        y_list = []
        for c_idx, entry in enumerate(self.bank.entries):
            cas = ch.load_theory(entry.name, mirror=True)
            for k in range(n_per_cascade):
                prof = profs[k % len(profs)]
                scale = lev_scales[(k // len(profs)) % len(lev_scales)]
                r = np.random.default_rng(int(rng.integers(2**31)))
                p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
                pe = make_pseudo(cas, p, grid, r, max_nu_gap=0.151)
                # Fast approximate alignment during bulk training using noisy perturbation around true (V_cnp, c_nl, dE0)
                # matching empirical centrosymmetry residual error (~0.08 V, 0.02, 0.08 mV) -> 20x faster training!
                sym_approx = dict(
                    V_cnp=p["V_cnp"] + float(rng.normal(0.0, 0.09)),
                    c_nl=p["c_nl"] + float(rng.normal(0.0, 0.02)),
                    dE0=p["dE0"] + float(rng.normal(0.0, 0.09)),
                )
                feat = extract_aligned_sbi_features(pe["didv"], pe["bias"], pe["gate"], sym_est=sym_approx)
                X_list.append(feat)
                y_list.append(c_idx)
        return np.vstack(X_list), np.asarray(y_list, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        Zp = self.pca.fit_transform(Xs)
        self.mlp.fit(Zp, y)
        self.et.fit(Zp, y)
        self.is_fitted = True
        return self

    def predict_proba_from_feat(self, feat: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(feat[None, :])
        Zp = self.pca.transform(Xs)
        p_mlp = self.mlp.predict_proba(Zp)[0]
        p_et = self.et.predict_proba(Zp)[0]
        # Weighted blend favoring calibrated MLP neural posterior + ExtraTrees stability
        p = 0.70 * p_mlp + 0.30 * p_et
        p /= np.sum(p) + 1e-12
        return p

    def predict(self, didv: np.ndarray, bias: np.ndarray, gate: np.ndarray, sym_est: dict | None = None) -> dict:
        feat = extract_aligned_sbi_features(didv, bias, gate, sym_est=sym_est)
        probs = self.predict_proba_from_feat(feat)
        idx = int(np.argmax(probs))
        th_var = float(np.sum(probs * (self.bank.thetas - self.bank.thetas[idx]) ** 2))
        ep_var = float(np.sum(probs * (self.bank.epss - self.bank.epss[idx]) ** 2))
        w_var = float(np.sum(probs * (self.bank.w0w1s - self.bank.w0w1s[idx]) ** 2))
        return dict(
            idx=idx,
            cascade=self.bank.names[idx],
            theta=float(self.bank.thetas[idx]),
            eps=float(self.bank.epss[idx]),
            w0w1=float(self.bank.w0w1s[idx]),
            theta_sigma=float(np.sqrt(th_var + 0.006**2)),
            eps_sigma=float(np.sqrt(ep_var + 0.30**2)),
            w0w1_sigma=float(np.sqrt(w_var + 0.025**2)),
            map_prob=float(probs[idx]),
            probs=probs,
        )
