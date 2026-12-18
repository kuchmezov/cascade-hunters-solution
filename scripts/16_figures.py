"""Figures for the summary and the video (PNG, 200 dpi) -> report/figures/.

    python scripts/16_figures.py
Needs: results of scripts 05/07/13 (Task 2) and 14 (Task 1/3); the stretch figure uses scripts/15 runs if present.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade_hunters"))
from cascade_bayes import cascade_features as cf  # noqa: E402

OUT = ROOT / "report" / "figures"
T3 = ROOT / "results" / "task3_v2"
# validated default categorical slots (dataviz palette): 1 blue, 2 orange, 3 aqua; text inks; recessive grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#a8a8a8"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "font.family": "DejaVu Sans",
})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


# ------------------------------------------------------------------------------------------- Figure 1: Task 2
def fig_task2():
    base = json.loads((ROOT / "results" / "baseline_summary.json").read_text())
    ours = {}
    for split in ("dev", "val360", "extreme60"):
        d = pd.read_csv(ROOT / "results" / f"v2_{split}_details.csv")
        w = {"easy": 1, "medium": 2, "hard": 3}
        lv = d.groupby("level").near.mean()
        ours[split] = dict(overall=sum(w[k] * lv[k] for k in lv.index) / sum(w[k] for k in lv.index),
                           hard=float(d[d.level == "hard"].near.mean()))
    sbi = {}
    for split in ("dev", "val360", "extreme60"):
        d = pd.read_csv(ROOT / "results" / "sbi" / f"sbi_{split}_details.csv")
        w = {"easy": 1, "medium": 2, "hard": 3}
        lv = d.groupby("level").near.mean()
        sbi[split] = dict(overall=sum(w[k] * lv[k] for k in lv.index) / sum(w[k] for k in lv.index),
                          hard=float(d[d.level == "hard"].near.mean()))
    groups = [("dev (60, official answers)", "dev", "overall"), ("val360 (360, weighted)", "val360", "overall"),
              ("val360 hard (120)", "val360", "hard"), ("extreme60 (OOD, 3x distortions)", "extreme60", "hard")]
    bvals = [base[s]["overall"] if k == "overall" else base[s]["hard"]["near"] for _, s, k in groups]
    svals = [sbi[s][k] for _, s, k in groups]
    ovals = [ours[s][k] for _, s, k in groups]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    y = np.arange(len(groups))[::-1]
    h = 0.24
    for off, vals, col, lab in ((h, bvals, BASE, "baseline (correlation matcher)"), (0, svals, AQUA, "amortised SBI (ours, 0.2 s)"),
                                (-h, ovals, BLUE, "physics inverter V2 (ours, 5 s)")):
        a.barh(y + off, vals, height=h * 0.86, color=col, label=lab)
        for yy, v in zip(y + off, vals):
            a.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
    a.set_yticks(y); a.set_yticklabels([g[0] for g in groups])
    a.set_xlim(0.4, 1.12); a.set_xlabel("near-hit rate (|Δθ|≤0.02°, |Δε|≤1, same w0/w1)")
    a.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0.0, -0.2), ncol=3, handlelength=1.2, columnspacing=1.0)
    a.set_title("Task 2: identification accuracy", loc="left", fontsize=11, color=INK)

    t = pd.read_csv(ROOT / "results" / "v2_test_details.csv")
    for k, lev in enumerate(("easy", "medium", "hard")):
        r = np.log10(t[t.level == lev].loss_ratio.values)
        jitter = (np.random.default_rng(k).random(len(r)) - 0.5) * 0.35
        b.scatter(r, k + jitter, s=10, color=BLUE, alpha=0.7, linewidths=0)
        b.text(3.45, k, f"median\n{10 ** np.median(r):.0f}×", ha="left", va="center", fontsize=8, color=INK)
    b.axvline(0, color=INK2, lw=0.8, ls="--")
    b.set_yticks([0, 1, 2]); b.set_yticklabels(["easy", "medium", "hard"])
    b.set_xticks([0, 1, 2, 3]); b.set_xticklabels(["1×", "10×", "100×", "1000×"]); b.set_xlim(-0.2, 3.95)
    b.set_xlabel("loss of 2nd-best / best grid cascade (240 test items)")
    b.set_title("Hidden test: every item separated (min 2.35×)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, "fig1_task2.png")


# ------------------------------------------------------------------------------------------- Figure 2: cascades
def fig_cascades():
    q = cf.qmc_maps()
    maps = [("IPT  θ=1.04°, ε=6, w0/w1=0.8", cf.ipt_map("th1.04_xi10_eps6")),
            ("CT-QMC (Crippa), same model", q["qmc_thf_11p6K"]),
            ("Wong 2020, device A (1.06°)", cf.exp_map("wong2020", "fig1c_low_res")),
            ("Oh 2021, device A (1.13°)", cf.exp_map("oh2021", "fig1c"))]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (title, cm) in zip(axs, maps):
        R = cf.standardize(cm)
        f = cf.features(cm, R=R)
        e_vis = np.abs(cf.E_GRID) <= 50.0
        ax.set_facecolor("#000004")
        ax.pcolormesh(cf.NU_GRID, cf.E_GRID[e_vis], np.nan_to_num(R[e_vis], nan=0.0), shading="auto", cmap="magma",
                      vmin=0, vmax=np.nanpercentile(R[e_vis], 99.3), rasterized=True)
        for side, tag in ((-1, "h"), (1, "e")):
            for n in (1, 2, 3):
                v = f.get(f"reset_{n}_{tag}")
                if v is not None and np.isfinite(v):
                    x = side * (n + v)
                    ax.plot([x, x], [42, 50], color="#ffffff", lw=2)
        g = f.get("gap")
        em = f.get("e_mid", 0.0)
        if g is not None and np.isfinite(g):
            em = 0.0 if (em is None or not np.isfinite(em)) else em
            ax.annotate("", xy=(0.0, em + g / 2), xytext=(0.0, em - g / 2), arrowprops=dict(arrowstyle="<->", color=AQUA, lw=1.5))
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.set_xlim(-4, 4); ax.set_ylim(-50, 50); ax.grid(False)
        ax.set_xlabel("filling ν")
        ax.text(0.02, 0.03, f"gap {g:.0f} meV" if g == g else "", transform=ax.transAxes, color="white", fontsize=8.5)
    axs[0].set_ylabel("energy E − E_F (meV)")
    fig.suptitle("Cascades on a common footing (same resolution, background removed, columns normalised). "
                 "White ticks: detected resets; arrow: CNP gap", fontsize=9, color=INK2, y=1.02)
    fig.tight_layout()
    _save(fig, "fig2_cascades.png")


# ------------------------------------------------------------------------------------------- Figure 3: features
def fig_features(compact: bool = False):
    """compact=True: print variant for the 2-page summary (devices numbered, legend in the caption)."""
    th = pd.read_csv(T3 / "features_theory.csv")
    ex = pd.read_csv(T3 / "features_experiment.csv")
    ipt = th[th.kind == "ipt"]
    qmc = th[th.kind == "qmc"].set_index("name")
    stm = ex[ex.probe.str.startswith("STM")].copy()
    stm["short"] = stm.name.map(lambda s: {"wong2020/fig1c_low_res": "Wong A", "wong2020/fig1c_high_res": "Wong A hi-res",
                                           "wong2020/fig3a": "Wong B", "wong2020/fig3b": "Wong B 9T", "oh2021/fig1c": "Oh A",
                                           "choi2021natphys/fig4a": "Choi"}.get(s, s))
    feats = [("reset", "reset offset after integer ν", "Δν"), ("pinned", "pinned-window width", "share of interval"),
             ("branch", "branch energy (tooth height)", "meV"), ("gap", "CNP gap", "meV")]
    stm = stm[np.isfinite(stm[["reset", "branch", "pinned", "gap"]].values.astype(float)).any(axis=1)]
    devs = list(dict.fromkeys(stm.short))
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.0) if compact else (14, 3.9))
    for ax, (fe, title, unit) in zip(axs, feats):
        vals = ipt[fe].values
        xj = (np.random.default_rng(1).random(len(vals)) - 0.5) * 0.4
        ax.scatter(xj, vals, s=9, color=BLUE, alpha=0.5, linewidths=0)
        nb = ipt[(ipt.eps == 6) & (ipt.w0w1 == 0.8) & ipt.theta.isin([1.04, 1.06])][fe].mean()
        ax.scatter([0.0], [nb], marker="D", s=46, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        for k, (key, mk) in enumerate((("qmc_thf_11p6K", "o"), ("qmc_thf_strain_11p6K", "s"), ("qmc_thf_46p4K", "^"))):
            if key in qmc.index:
                ax.scatter([1.0 + 0.16 * (k - 1)], [qmc.loc[key, fe]], marker=mk, s=46, color=ORANGE,
                           edgecolors="white", linewidths=1.5, zorder=3)
        for k, nm in enumerate(devs):
            g = stm[stm.short == nm]
            for j, (_, r) in enumerate(g.iterrows()):
                if fe == "gap" and j > 0:
                    continue
                v, sd = r[fe], r[f"{fe}_sigma"]
                if np.isfinite(v):
                    x = 2.4 + k + (0.14 if r.side == "e" and fe != "gap" else (-0.14 if fe != "gap" else 0))
                    ax.errorbar([x], [v], yerr=[sd], fmt="o" if (r.side == "h" or fe == "gap") else "s", ms=4.5, color=INK,
                                ecolor=INK2, elinewidth=1, capsize=0, mfc=INK if (r.side == "h" or fe == "gap") else "white")
        ax.set_xticks([0, 1] + [2.4 + k for k in range(len(devs))])
        if compact:
            ax.set_xticklabels(["IPT\ngrid", "CT-\nQMC"] + [str(k + 1) for k in range(len(devs))], fontsize=8, rotation=0)
        else:
            ax.set_xticklabels(["IPT\ngrid", "CT-\nQMC"] + devs, fontsize=7.5, rotation=0)
            for lab in ax.get_xticklabels()[2:]:
                lab.set_rotation(55); lab.set_ha("right")
        ax.set_xlim(-0.5, 2.4 + len(devs) - 0.5)
        ax.axvline(1.7, color=GRID, lw=1)
        ax.set_title(title, loc="left", fontsize=10, color=INK); ax.set_ylabel(unit)
    if compact:
        fig.tight_layout()
        _save(fig, "fig3_features_compact.png")
        return
    fig.tight_layout()
    axs[0].text(0.0, -0.42, "◆ IPT at the QMC point (θ=1.05°, ε=6, w0/w1=0.8)    CT-QMC: ● THF 11.6 K  ■ +0.15% strain  ▲ 46 K    "
                "experiment: ● hole side  □ electron side, ±1σ over 31 analysis variants",
                transform=axs[0].transAxes, fontsize=8, color=INK2)
    _save(fig, "fig3_features.png")


# ------------------------------------------------------------------------------------------- Figure 4: Task 3
def fig_task3():
    f = pd.read_csv(T3 / "fits.csv")
    j = f[f.sides == "h+e"]
    names = list(dict.fromkeys(j.name))
    short = {"wong2020/fig1c_low_res": "Wong 2020 A (low-res)", "wong2020/fig1c_high_res": "Wong 2020 A (high-res)",
             "wong2020/fig3a": "Wong 2020 B (0 T)", "wong2020/fig3b": "Wong 2020 B (9 T)", "oh2021/fig1c": "Oh 2021 A",
             "choi2021natphys/fig4a": "Choi 2021"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 3.6), gridspec_kw=dict(wspace=0.43, width_ratios=[1.25, 1]))
    y = np.arange(len(names))[::-1]
    for yy, nm in zip(y, names):
        for mode, col, off in (("raw", BLUE, 0.14), ("qmc", ORANGE, -0.14)):
            r = j[(j.name == nm) & (j["mode"] == mode)].iloc[0]
            a.plot([r.eps_lo68, r.eps_hi68], [yy + off] * 2, color=col, lw=3, solid_capstyle="round")
            a.scatter([r.eps], [yy + off], color=col, s=28, zorder=3, edgecolors="white", linewidths=1.2)
        rr = j[(j.name == nm) & (j["mode"] == "raw")].iloc[0]; rq0 = j[(j.name == nm) & (j["mode"] == "qmc")].iloc[0]
        extra = f" ({rq0.chi2_sym:.1f}+{rq0.chi2_asym:.1f})" if nm == "wong2020/fig3b" else ""
        a.text(14.3, yy, f"{rr.chi2_min:4.1f} → {rq0.chi2_min:3.1f}{extra}", fontsize=7.3, color=INK2, va="center", ha="left")
    a.axvspan(4, 10, color="#f3f3f3", zorder=0)
    a.set_ylim(y.min() - 0.8, y.max() + 0.5)
    a.text(7, y.min() - 0.62, "IPT grid range", ha="center", fontsize=7.5, color=INK2)
    a.text(14.3, y.max() + 0.6, "χ² raw → QMC", fontsize=7.3, color=INK2, ha="left")
    a.set_yticks(y); a.set_yticklabels([short.get(n, n) for n in names])
    a.set_xlim(2.4, 14.1); a.set_xlabel("dielectric constant ε (posterior mean, 68% interval)")
    a.plot([], [], color=BLUE, lw=3, label="raw IPT emulator"); a.plot([], [], color=ORANGE, lw=3, label="QMC-calibrated")
    a.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0.0, -0.22), ncol=2)
    a.set_title("Task 3: ε from the cascade energy scales", loc="left", fontsize=11, color=INK)
    # right: the scale-free test. The gap/branch ratio does not depend on an overall energy calibration.
    th = pd.read_csv(T3 / "features_theory.csv")
    ex = pd.read_csv(T3 / "features_experiment.csv")
    ipt = th[th.kind == "ipt"]
    xmax, ymax = 60.0, 95.0
    for r_ in (1.0, 1.5, 2.0):
        b.plot([0, xmax], [0, r_ * xmax], color=BASE, lw=0.8, ls="--", zorder=1)
        xl = min(xmax - 1.0, (ymax - 3.0) / r_)
        b.text(xl, r_ * xl, f"{r_:g}×", fontsize=7.5, color=INK2, ha="right", va="bottom")
    b.scatter(ipt.branch, ipt.gap, c=6.0 / ipt.eps, cmap="Blues", vmin=0.2, vmax=1.6, s=14, edgecolors=BLUE,
              linewidths=0.4, zorder=2, label="IPT grid (darker = smaller ε)")
    sb_ = json.loads((T3 / "solver_bias.json").read_text())["bias_qmc_over_ipt"]
    b.scatter(ipt.branch * sb_["branch"], ipt.gap * sb_["gap"], s=12, facecolors="none", edgecolors=ORANGE,
              linewidths=0.6, alpha=0.75, zorder=2, label="IPT grid, CT-QMC-calibrated")
    q = th.set_index("name")
    for key, mk, lab in (("qmc_thf_11p6K", "o", "CT-QMC 11.6 K"), ("qmc_thf_strain_11p6K", "s", "CT-QMC +0.15% strain"),
                         ("qmc_thf_46p4K", "^", "CT-QMC 46 K")):
        if key in q.index:
            b.scatter([q.loc[key, "branch"]], [q.loc[key, "gap"]], marker=mk, s=46, color=ORANGE, edgecolors="white",
                      linewidths=0.8, zorder=4, label=lab)
    num = {n: i + 1 for i, n in enumerate(names)}
    for nm in names:
        g = ex[ex.name == nm]
        bb = g.branch.dropna(); sb = g.loc[bb.index, "branch_sigma"]
        if not len(bb) or not np.isfinite(g.gap.iloc[0]):
            continue
        x, sx = bb.mean(), float(np.sqrt(np.sum(sb ** 2))) / len(sb)
        b.errorbar([x], [g.gap.iloc[0]], xerr=[sx], yerr=[g.gap_sigma.iloc[0]], fmt="o", ms=4.5, color=INK,
                   ecolor=INK, elinewidth=0.9, capsize=1.5, zorder=5)
        b.annotate(str(num[nm]), (x, g.gap.iloc[0]), xytext=(4, 2), textcoords="offset points", fontsize=7.5, color=INK)
    b.errorbar([], [], xerr=[], yerr=[], fmt="o", ms=4.5, color=INK, label="STM maps 1–6 (as listed left)")
    b.set_xlim(10, xmax); b.set_ylim(10, ymax)
    b.set_xlabel("Hubbard branch energy (meV)"); b.set_ylabel("CNP gap (meV)")
    b.legend(loc="upper left", fontsize=7.2, bbox_to_anchor=(1.0, 1.0), ncol=1, handletextpad=0.3)
    b.set_title("Gap vs branch (dashed: gap/branch ratio)", loc="left", fontsize=11, color=INK)
    _save(fig, "fig4_task3.png")


# ------------------------------------------------------------------------------------------- Figure 5: stretch
STRETCH_RUNS = [  # (label, source, key, colour); source: grid (theta), offgrid (run dir), qmc (name), exp (panel)
    ("IPT grid, θ 1.05° (11.6 K)", "grid", (1.04, 1.06), BLUE),
    ("IPT + CT-QMC mean field (new)", "offgrid", "s01_th1.05_eps6_w0.8_T11.6K_lmf", AQUA),
    ("IPT at 5.8 K (new)", "offgrid", "s01_th1.05_eps6_w0.8_T5.8K", AQUA),
    ("IPT at 5.8 K (coarse run)", "offgrid_fallback", "offgrid_th1.05_eps6_T5.8K", AQUA),
    ("IPT grid, θ 1.10°", "grid", (1.10,), BLUE),
    ("IPT at θ 1.13° (new, off grid)", "offgrid", "s01_th1.13_eps6_w0.8_T11.6K", AQUA),
    ("CT-QMC, θ 1.05° (reference)", "qmc", "qmc_thf_11p6K", ORANGE),
    ("Oh 2021 data (θ 1.13°)", "exp", "oh2021/fig1c", INK),
]


def stretch_rows() -> pd.DataFrame:
    th = pd.read_csv(T3 / "features_theory.csv")
    ex = pd.read_csv(T3 / "features_experiment.csv")
    ipt = th[(th.kind == "ipt") & (th.eps == 6) & (th.w0w1 == 0.8)]
    feats = ["reset", "pinned", "branch", "gap"]
    rows = []
    for lab, src, key, col in STRETCH_RUNS:
        if src == "grid":
            g = ipt[ipt.theta.isin(key)]
            v = g[feats].mean() if len(g) else None
        elif src in ("offgrid", "qmc", "offgrid_fallback"):
            if src == "offgrid_fallback" and any(r["label"].startswith(lab.split(" (")[0]) for r in rows):
                continue   # the full-resolution run exists
            g = th[th.name == key]
            v = g.iloc[0][feats] if len(g) else None
            src = "offgrid" if src == "offgrid_fallback" else src
        else:
            g = ex[ex.name == key]
            v = g[feats].astype(float).mean() if len(g) else None
        if v is not None:
            rows.append(dict(label=lab, colour=col, src=src, **{f: float(v[f]) for f in feats}))
    return pd.DataFrame(rows)


def fig_stretch():
    df = stretch_rows()
    ex = pd.read_csv(T3 / "features_experiment.csv")
    stm = ex[ex.probe.str.startswith("STM")]
    feats = [("reset", "reset offset (Δν)"), ("pinned", "pinned-window width"), ("branch", "branch energy (meV)"),
             ("gap", "CNP gap (meV)")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, (fe, title) in zip(axs, feats):
        lo, hi = np.nanmin(stm[fe].astype(float)), np.nanmax(stm[fe].astype(float))
        ax.axvspan(lo, hi, color="#000000", alpha=0.06, lw=0)
        for yy, (_, r) in zip(y, df.iterrows()):
            if np.isfinite(r[fe]):
                mk = "X" if r.src == "exp" else ("D" if r.src == "offgrid" else "o")
                ax.scatter([r[fe]], [yy], s=70 if mk != "X" else 80, marker=mk, color=r.colour,
                           edgecolors="white", linewidths=1.2, zorder=3)
                lab = (f"{r[fe]:.2f}" if fe in ("reset", "pinned") else f"{r[fe]:.0f}").replace("-", "\u2212")
                ax.text(r[fe], yy + 0.28, lab, ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.margins(x=0.1)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylim(-0.7, len(df) - 0.3)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(df.label, fontsize=8.5)
    axs[-1].text(1.0, -0.2, "grey band: range of the six STM panels", transform=axs[-1].transAxes,
                 ha="right", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, "fig5_stretch.png")


def fig_deep_physics():
    """Three-panel proof figure: (A) theta identifiability theorem, (B) AB-site remote-band mu(nu) & 9 T invariance,
    (C) zero-parameter heavy-fermion T* temperature crossover (CT-QMC vs Zhang 2026)."""
    p_tbl = T3 / "theta_identifiability_table.csv"
    p_mu = T3 / "ab_remote_mu_curves.csv"
    p_tc = T3 / "temperature_crossover_curves.csv"
    if not (p_tbl.exists() and p_mu.exists() and p_tc.exists()):
        return
    tbl = pd.read_csv(p_tbl)
    mu_df = pd.read_csv(p_mu)
    tc_df = pd.read_csv(p_tc)
    proof = json.loads((T3 / "theta_identifiability_proof.json").read_text(encoding="utf-8"))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.6, 3.65), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0], wspace=0.33))

    # --- Panel A: theta identifiability (signal vs Task 2 noise vs Task 3 coherent perturbations)
    keep = [
        ("Orthogonal theta signal (0.10 deg span)", "θ signal (0.10° orth.)", BLUE),
        ("Task 2 hard measurement noise (random)", "Task 2 hard noise", AQUA),
        ("IPT vs CT-QMC solver bias (uncalibrated)", "IPT vs CT-QMC bias", ORANGE),
        ("IPT vs CT-QMC residual (after 0.54x scale)", "IPT vs QMC (0.54× cal.)", ORANGE),
        ("CT-QMC 8-band vs THF model", "8-band vs THF (QMC)", "#c45a28"),
        ("CT-QMC 0.15% heterostrain vs unstrained", "0.15% strain (QMC)", "#c45a28"),
        ("CT-QMC T = 46.4 K vs 11.6 K", "46 K vs 11.6 K (QMC)", BASE),
    ]
    sub_idx = tbl.set_index("term")
    y = np.arange(len(keep))[::-1]
    for yy, (key, lab, col) in zip(y, keep):
        v = float(sub_idx.loc[key, "ratio_to_orth_theta"])
        a.barh(yy, v, height=0.62, color=col, alpha=0.92, zorder=3)
        a.text(v + 0.03, yy, f"{v:.2f}×", va="center", ha="left", fontsize=8, color=INK)
    a.axvline(1.0, color=BLUE, ls="--", lw=1.0, zorder=2)
    a.set_yticks(y)
    a.set_yticklabels([k[1] for k in keep], fontsize=8.3)
    a.set_xlim(0, 1.42)
    a.set_xlabel("2D spectral L2 norm / orthogonal θ signal")
    a.grid(axis="y", visible=False)
    th0 = proof["thf_hamiltonian"]["theta_M_zero_deg"]
    v2q = proof["task3_misspecification"]["operational_v2_on_noiseless_qmc"]["qmc_thf_11p6K"]
    a.text(0.98, 0.04,
           f"M(θ) → 0 at {th0:.2f}° (r = −0.996)\n"
           f"V2 on clean QMC (1.05°, ε=6):\n"
           f"→ θ={v2q['pred_theta']:.2f}°, ε={v2q['pred_eps']:.0f} (L2/L1={v2q['loss_ratio_L2_L1']:.2f}×)",
           transform=a.transAxes, ha="right", va="bottom", fontsize=7.2, color=INK2,
           bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, alpha=0.92))
    a.set_title("A. Practical θ limit at B=0 (Task 2 vs Task 3)", loc="left", fontsize=9.8, color=INK)

    # --- Panel B: AB-site remote-band mu(nu) tracking (0 T vs 9 T) vs Zhang 2026 (dynamic values from CSV!)
    ab_res = pd.read_csv(T3 / "ab_site_and_9t_resolution.csv").set_index("panel")
    r0 = float(ab_res.loc["wong2020/fig3a", "r_with_zhang_mu"])
    r9 = float(ab_res.loc["wong2020/fig3b", "r_with_zhang_mu"])
    gr0, gs0 = float(ab_res.loc["wong2020/fig3a", "gap_rem_meV"]), float(ab_res.loc["wong2020/fig3a", "gap_rem_sd_meV"])
    gr9, gs9 = float(ab_res.loc["wong2020/fig3b", "gap_rem_meV"]), float(ab_res.loc["wong2020/fig3b", "gap_rem_sd_meV"])
    for pan, col, lab, mk in [("wong2020/fig3a", BLUE, f"Wong AB 0 T (r = {r0:.2f})", "o"),
                              ("wong2020/fig3b", ORANGE, f"Wong AB 9 T (r = {r9:.2f})", "s")]:
        g = mu_df[mu_df.panel == pan].sort_values("nu")
        m0 = float(g.loc[g.nu.abs().idxmin(), "mu_rem_meV"])
        b.plot(g.nu, g.mu_rem_meV - m0, color=col, lw=1.6, marker=mk, ms=3.5, label=lab, zorder=3)
    gz = mu_df[(mu_df.panel == "wong2020/fig3a") & mu_df.zhang_mu_meV.notna()].sort_values("nu")
    z0 = float(gz.loc[gz.nu.abs().idxmin(), "zhang_mu_meV"])
    b.plot(gz.nu, gz.zhang_mu_meV - z0, color=INK, lw=2.0, ls="--", label="Zhang 2026 μ(ν) (planar)", zorder=4)
    b.axhline(0, color=BASE, lw=0.7)
    b.axvline(0, color=BASE, lw=0.7)
    b.set_xlabel("filling ν")
    b.set_ylabel("Δμ(ν) from remote-band midpoint (meV)")
    b.legend(loc="upper left", fontsize=7.4)
    b.text(0.98, 0.04, f"fixed window (no prior slope)\nΔ_rem = {gr0:.0f}±{gs0:.0f} (0 T) vs {gr9:.0f}±{gs9:.0f} meV (9 T)",
           transform=b.transAxes, ha="right", va="bottom", fontsize=7.2, color=INK2,
           bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, alpha=0.92))
    b.set_title("B. AB remote-band μ(ν): 0 T & 9 T vs Zhang", loc="left", fontsize=9.8, color=INK)

    # --- Panel C: Zero-parameter heavy-fermion T* crossover (dynamic T_half from CSV!)
    ts_idx = pd.read_csv(T3 / "temperature_crossover.csv").set_index("series")
    th_k = float(ts_idx.loc["CT-QMC nu=-1.5", "T_half_K"])
    th_m = float(ts_idx.loc["CT-QMC nu=0.0 Mott gap", "T_half_K"])
    th_z = float(ts_idx.loc["Zhang 2026 dmu/dn", "T_half_K"])
    for ser, col, ls, lw, lab in [
        ("CT-QMC nu=-1.5", BLUE, "-", 2.1, f"CT-QMC ν=−1.5 Kondo (T½ = {th_k:.1f} K)"),
        ("CT-QMC nu=0.0 Mott gap", BASE, "--", 1.6, f"CT-QMC ν=0 Mott gap (T½ = {th_m:.1f} K)"),
    ]:
        g = tc_df[(tc_df.series == ser) & (tc_df.T_K >= 4.0) & (tc_df.T_K <= 130)].sort_values("T_K")
        c.plot(g.T_K, g.norm_amplitude, color=col, ls=ls, lw=lw, label=lab, zorder=3)
    gz2 = tc_df[tc_df.series == "Zhang 2026 dmu/dn"].sort_values("T_K")
    c.scatter(gz2.T_K, gz2.norm_amplitude, s=16, color=ORANGE, edgecolors="white", linewidths=0.4,
              label=f"Zhang 2026 dμ/dn (T½ = {th_z:.1f} K)", zorder=4)
    c.axhline(0.5, color=GRID, ls=":", lw=1.0)
    c.set_xscale("log")
    c.set_xlim(4, 130)
    c.set_ylim(-0.08, 1.15)
    c.set_xticks([5, 10, 20, 45, 80, 120])
    c.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    c.set_xlabel("temperature T (K)")
    c.set_ylabel("normalised cascade / peak amplitude")
    c.legend(loc="lower left", fontsize=7.3)
    c.set_title("C. Zero-fit T* crossover: QMC vs Zhang 2026", loc="left", fontsize=9.8, color=INK)

    _save(fig, "fig6_deep_physics.png")


if __name__ == "__main__":
    fig_task2()
    fig_cascades()
    fig_features()
    fig_features(compact=True)
    fig_task3()
    fig_stretch()
    fig_deep_physics()
