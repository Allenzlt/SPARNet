# -*- coding: utf-8 -*-
"""
render_figures.py
Generates all 8 double-column publication figures (fig1_concept .. fig8_case_study in .pdf, .svg, and 600-DPI .png)
directly from verified experimental archives under results/, writing them into figures/.
"""
from __future__ import annotations

import glob
import json
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.transforms import ScaledTranslation
import matplotlib.gridspec as gridspec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RES_DIR = os.path.join(REPO_ROOT, "results")
OUT_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

width_mm = 181.9
W_IN = width_mm / 25.4

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.color": "#DCE1E6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
})

NAVY = "#1B365D"
TEAL = "#197265"
AMBER = "#B86B1B"
CRIMSON = "#A6362E"
SLATE = "#4A6B82"
PURPLE = "#5B4B8A"
GREY = "#7B8790"

LIGHT_BLUE = "#EBF2F7"
LIGHT_TEAL = "#E6F4F1"
LIGHT_AMBER = "#FCF3E6"
LIGHT_RED = "#F9ECEB"
LIGHT_GREY = "#F4F6F8"


def style_data_axis(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.75)


def add_panel_label(fig: plt.Figure, ax: plt.Axes, letter: str, dx_pt: float = 0.0, dy_pt: float = -30.0) -> None:
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    ax.text(
        0.5, 0.0, f"({letter})",
        transform=ax.transAxes + offset,
        fontsize=9.0, fontweight="normal", va="top", ha="center", color="#111111",
    )


def export_figure(fig: plt.Figure, stem: str) -> None:
    fig.canvas.draw()
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.svg"))
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=600)
    plt.close(fig)
    print(f"[EXPORTED] {stem}.{{pdf,svg,png}} -> {OUT_DIR}")


def make_fig1() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 93.0 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.988, top=0.90, bottom=0.195, wspace=0.22)

    t = np.linspace(0.0, 14.0, 400)
    up_peer = 0.92 * (1.0 - np.exp(-0.95 * np.maximum(t - 1.5, 0.0)))
    dn_peer_true = -1.00 / (1.0 + np.exp(-0.62 * (t - 6.8))) + 1.00 / (1.0 + np.exp(0.62 * 6.8))
    dn_peer_true = dn_peer_true / abs(dn_peer_true[-1]) * 1.00
    sym_pred = -0.44 / (1.0 + np.exp(-0.65 * (t - 5.5))) + 0.44 / (1.0 + np.exp(0.65 * 5.5))
    panic_spike = -0.66 * np.exp(-0.5 * ((t - 11.2) / 0.55) ** 2)
    sym_pred_total = sym_pred + panic_spike

    ax = axes[0]
    style_data_axis(ax)
    add_panel_label(fig, ax, "a")
    ax.axvspan(10.2, 12.2, color=LIGHT_RED, alpha=0.68, zorder=0)
    ax.plot(t, up_peer, color=SLATE, lw=1.6, ls="--", label="Target $+3\\sigma$ upside drift", zorder=3)
    ax.plot(t, dn_peer_true, color=NAVY, lw=2.0, label="Target $-3\\sigma$ bad-news drift", zorder=4)
    ax.plot(t, sym_pred_total, color=CRIMSON, lw=1.8, ls="-.", label="Sign-symmetric GNN ($w^+=w^-$)", zorder=5)
    ax.axhline(0.0, color="#555555", lw=0.7, zorder=1)
    ax.axvline(1.5, color="#666666", ls=":", lw=0.9, zorder=1)
    ax.text(1.75, 1.02, "Shock $t_0$", fontsize=7.3, color="#333333")

    mask_under = (t >= 2.5) & (t <= 9.2)
    ax.fill_between(t[mask_under], dn_peer_true[mask_under], sym_pred_total[mask_under], color=LIGHT_AMBER, alpha=0.82, zorder=2)
    ax.annotate(
        "Failure 1 (calm):\nUnder-extracts slow\ndownside drift",
        xy=(6.3, -0.52), xytext=(0.35, -1.94),
        ha="left", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.1, mutation_scale=8.5, connectionstyle="arc3,rad=-0.10"),
        fontsize=7.0, color="#7D4910", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_AMBER, ec=AMBER, lw=0.75),
        zorder=6,
    )
    ax.annotate(
        "Failure 2 (selloff $S_t$):\nCrash-beta leakage\n$\\Delta\\beta_j r_t^{\\mathrm{mkt}}$",
        xy=(11.2, -1.10), xytext=(13.65, -1.94),
        ha="right", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.1, mutation_scale=8.5, connectionstyle="arc3,rad=0.10"),
        fontsize=7.0, color=CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_RED, ec=CRIMSON, lw=0.75),
        zorder=6,
    )
    ax.set_title("Sign-symmetric STGNN paradox")
    ax.set_xlabel("Calendar time $t$ (trading days)")
    ax.set_ylabel("Normalized residual response")
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(-2.06, 1.92)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", frameon=True, framealpha=0.96, fontsize=7.0, borderpad=0.32, labelspacing=0.26)

    ax = axes[1]
    style_data_axis(ax)
    add_panel_label(fig, ax, "b")
    ax.axvspan(10.2, 12.2, color=LIGHT_TEAL, alpha=0.65, zorder=0)
    ax.plot(t, up_peer, color="#9FB1BC", lw=1.3, ls=":", zorder=2)
    ax.plot(t, dn_peer_true, color="#8399A8", lw=1.4, ls=":", label="Oracle upside / downside drift", zorder=2)
    ax.plot(t, 0.88 * up_peer, color=SLATE, lw=1.7, label="SPARNet $\\mathcal{P}^+$ ($D_+=5$)", zorder=3)
    ax.plot(t, 0.94 * dn_peer_true, color=TEAL, lw=2.1, label="SPARNet $\\mathcal{P}^-$ ($D_-=15$, CSBO+SPIG)", zorder=4)
    ax.axhline(0.0, color="#555555", lw=0.7, zorder=1)
    ax.axvline(1.5, color="#666666", ls=":", lw=0.9, zorder=1)
    ax.text(1.75, 1.02, "Shock $t_0$", fontsize=7.3, color="#333333")
    ax.annotate(
        "Polarity decoupling:\n$D_-=15$ + friction\ngating ($w^{-,*} \\neq w^{+,*}$)",
        xy=(6.0, -0.42), xytext=(0.35, -1.94),
        ha="left", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1, mutation_scale=8.5, connectionstyle="arc3,rad=-0.10"),
        fontsize=7.0, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_TEAL, ec=TEAL, lw=0.75),
        zorder=6,
    )
    ax.annotate(
        "Panic isolation:\nCSBO strips $\\Delta\\beta_j r_t^{\\mathrm{mkt}}$;\nSPIG sets $w^- \\to 0$",
        xy=(11.2, -0.94), xytext=(13.65, -1.94),
        ha="right", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, mutation_scale=8.5, connectionstyle="arc3,rad=0.10"),
        fontsize=7.0, color=NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BLUE, ec=NAVY, lw=0.75),
        zorder=6,
    )
    ax.set_title("SPARNet dual-polarity & panic gate")
    ax.set_xlabel("Calendar time $t$ (trading days)")
    ax.set_ylabel("Normalized residual response")
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(-2.06, 1.92)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", frameon=True, framealpha=0.96, fontsize=7.0, borderpad=0.32, labelspacing=0.26)
    export_figure(fig, "fig1_concept")


def make_fig2(diag: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 81.0 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.990, top=0.88, bottom=0.26, wspace=0.32)

    # Panel a: Real CSI 500 Polarity CCF (lags -4..14)
    c5 = diag["csi500_2013_2025"]
    lags = np.array(c5["lags"], dtype=float)
    pos_m = np.array(c5["pos_ccf_mean"], dtype=float)
    pos_se = np.array(c5["pos_ccf_se"], dtype=float)
    neg_m = np.array(c5["neg_ccf_mean"], dtype=float)
    neg_se = np.array(c5["neg_ccf_se"], dtype=float)

    ax = axes[0]
    style_data_axis(ax)
    add_panel_label(fig, ax, "a")
    # Plot predictive horizon lags l >= -3 (with lag 0 scaled/clipped or focus on l in [-3..14] predictive window)
    m_lag = lags != 0
    # Show full lags [-4..14] with broken/capped visual emphasis on predictive lags l >= 1 by plotting l >= 1 & pre-lags cleanly
    lags_pred = lags[lags >= 1]
    p_pred, p_se_p = pos_m[lags >= 1], pos_se[lags >= 1]
    n_pred, n_se_p = neg_m[lags >= 1], neg_se[lags >= 1]
    lags_pre = lags[lags <= -1]
    p_pre, n_pre = pos_m[lags <= -1], neg_m[lags <= -1]

    ax.fill_between(lags_pred, p_pred - 1.96 * p_se_p, p_pred + 1.96 * p_se_p, color=SLATE, alpha=0.18)
    ax.fill_between(lags_pred, n_pred - 1.96 * n_se_p, n_pred + 1.96 * n_se_p, color=CRIMSON, alpha=0.18)
    ax.plot(lags_pre, p_pre, color=SLATE, lw=1.2, ls=":")
    ax.plot(lags_pre, n_pre, color=CRIMSON, lw=1.2, ls=":")
    ax.plot(lags_pred, p_pred, color=SLATE, lw=1.6, marker="s", ms=2.8, label=f"Pos. ({c5['pos_peak_lag_d'][0]:.1f} d)")
    ax.plot(lags_pred, n_pred, color=CRIMSON, lw=1.9, marker="o", ms=3.0, label=f"Neg. ({c5['neg_peak_lag_d'][0]:.1f} d)")
    ax.axhline(0.0, color="#555555", lw=0.75)
    ax.axvline(1.0, color="#444444", ls="--", lw=0.85)
    ax.axvspan(1.0, 14.0, color=LIGHT_RED, alpha=0.32, zorder=0)
    y_hi = max(float(np.max(p_pred + 1.96 * p_se_p)), float(np.max(n_pred + 1.96 * n_se_p)), 0.026) * 1.48
    y_lo = min(float(np.min(p_pred - 1.96 * p_se_p)), float(np.min(n_pred - 1.96 * n_se_p)), -0.017) * 1.30
    ax.set_title("Predictive CCF ($l \\geq 1$, CSI 500)")
    ax.set_xlabel("Forecast lag $l$ (days)")
    ax.set_ylabel("Leader $\\to$ follower response")
    ax.set_xlim(-4, 14)
    ax.set_ylim(y_lo, y_hi)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel b: Calm Polarity Asymmetry vs. Panic Sym/CSBO Utility (exact Table I, mean +/- 1 SE)
    sp_d = diag["sp500_2013_2025"]
    c5_d = diag["csi500_2013_2025"]

    ax = axes[1]
    style_data_axis(ax)
    add_panel_label(fig, ax, "b", dy_pt=-32.0)
    labels_b = ["Calm\nPos.", "Calm\nNeg.", "Panic\nSym.", "Panic\nCSBO"]
    c5_m = np.array([
        c5_d["calm_pos_utility"]["mean_x1e3"],
        c5_d["calm_neg_utility"]["mean_x1e3"],
        c5_d["panic_sym_utility"]["mean_x1e3"],
        c5_d["panic_csbo_utility"]["mean_x1e3"],
    ])
    c5_se = np.array([
        c5_d["calm_pos_utility"]["se_x1e3"],
        c5_d["calm_neg_utility"]["se_x1e3"],
        c5_d["panic_sym_utility"]["se_x1e3"],
        c5_d["panic_csbo_utility"]["se_x1e3"],
    ])
    sp_m = np.array([
        sp_d["calm_pos_utility"]["mean_x1e3"],
        sp_d["calm_neg_utility"]["mean_x1e3"],
        sp_d["panic_sym_utility"]["mean_x1e3"],
        sp_d["panic_csbo_utility"]["mean_x1e3"],
    ])
    sp_se = np.array([
        sp_d["calm_pos_utility"]["se_x1e3"],
        sp_d["calm_neg_utility"]["se_x1e3"],
        sp_d["panic_sym_utility"]["se_x1e3"],
        sp_d["panic_csbo_utility"]["se_x1e3"],
    ])

    xb = np.arange(len(labels_b))
    w = 0.35
    ax.axvspan(1.5, 3.6, color=LIGHT_RED, alpha=0.28, zorder=0)
    ax.axvline(1.5, color="#777777", ls="--", lw=0.85, zorder=1)
    ax.bar(xb - w / 2, c5_m, w, yerr=c5_se, capsize=2.2, error_kw={"lw": 0.85}, color=NAVY, alpha=0.92, label="CSI 500", zorder=3)
    ax.bar(xb + w / 2, sp_m, w, yerr=sp_se, capsize=2.2, error_kw={"lw": 0.85}, color=CRIMSON, alpha=0.88, label="S&P 500", zorder=3)
    ax.axhline(0.0, color="#333333", lw=0.85, zorder=2)
    ax.text(0.5, 1.92, "Calm regime", ha="center", va="top", fontsize=7.0, color=NAVY, fontweight="bold")
    ax.text(2.55, 1.92, "Panic (high SE)", ha="center", va="top", fontsize=7.0, color=CRIMSON, fontweight="bold")
    ax.set_title("Calm polarity & panic CSBO")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("OOS utility ($\\times 10^{-3}$, $\\pm 1$ SE)")
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-2.15, 2.08)
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    # Panel c: Unconditional Friction-Sliced Polarity Gaps (exact Table I, mean +/- 1 SE)
    ax = axes[2]
    style_data_axis(ax)
    add_panel_label(fig, ax, "c", dy_pt=-32.0)
    cats_c = ["CSI 500\n(Rongzi list)", "S&P 500\n(Fric. tercile)"]
    hi_m = np.array([
        c5_d["polarity_gap_non_short_x1e3"][0],
        sp_d["polarity_gap_non_short_x1e3"][0],
    ])
    hi_se = np.array([
        c5_d["polarity_gap_non_short_x1e3"][1],
        sp_d["polarity_gap_non_short_x1e3"][1],
    ])
    lo_m = np.array([
        c5_d["polarity_gap_short_elig_x1e3"][0],
        sp_d["polarity_gap_short_elig_x1e3"][0],
    ])
    lo_se = np.array([
        c5_d["polarity_gap_short_elig_x1e3"][1],
        sp_d["polarity_gap_short_elig_x1e3"][1],
    ])
    xc = np.arange(len(cats_c))
    wc = 0.30
    ax.bar(xc - wc / 2, hi_m, wc, yerr=hi_se, capsize=2.5, error_kw={"lw": 0.9}, color=CRIMSON, alpha=0.88, label="Non-Short / Hi-Fric.", zorder=3)
    ax.bar(xc + wc / 2, lo_m, wc, yerr=lo_se, capsize=2.5, error_kw={"lw": 0.9}, color=TEAL, alpha=0.90, label="Short-Elig. / Lo-Fric.", zorder=3)
    ax.axhline(0.0, color="#333333", lw=0.85, zorder=2)
    ax.text(0.08, -0.50, "Uncond. $p=0.81$\n(FE test: Table 4)", ha="center", va="center", fontsize=6.6, color="#444444")
    ax.text(1.00, -0.34, "Diff. $p=0.079$", ha="center", va="center", fontsize=6.8, color=CRIMSON, fontweight="bold")
    ax.set_title("Friction-sliced polarity gap")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c)
    ax.set_ylabel("Polarity gap $\\Delta_{\\mathrm{pol}}$ ($\\times 10^{-3}$)")
    ax.set_xlim(-0.60, 1.58)
    ax.set_ylim(-0.66, 0.72)
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    export_figure(fig, "fig2_empirical_motivation")


def make_fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 76.0 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.990, top=0.88, bottom=0.24, wspace=0.32)

    ax = axes[0]
    style_data_axis(ax)
    add_panel_label(fig, ax, "a")
    gap = np.linspace(0.0, 0.75, 200)
    for dist_name, c_factor, col, ls in [
        ("Student-$t_4$ shocks", 0.146, CRIMSON, "-"),
        ("Gaussian shocks", 0.095, NAVY, "--"),
        ("High noise ($\\sigma_\\eta^2=2\\sigma_\\xi^2$)", 0.041, SLATE, "-."),
    ]:
        ax.plot(gap, c_factor * (gap ** 2) * 100.0, color=col, lw=1.8, ls=ls, label=dist_name)
    ax.set_title("Symmetric excess risk (Prop. 1)")
    ax.set_xlabel("Friction gap $(\\alpha_i^+ - \\alpha_i^-)$")
    ax.set_ylabel("Excess risk $\\Delta\\mathcal{R}_{\\mathrm{sym}}$ ($\\times 10^{-2}$)")
    ax.set_xlim(0.0, 0.75); ax.set_ylim(0.0, 8.8); ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", frameon=True)

    ax = axes[1]
    style_data_axis(ax)
    add_panel_label(fig, ax, "b")
    vm = np.linspace(0.0, 4.0, 250)
    v_u, c_ru, delta_beta = 1.0, 0.55, 0.85
    w_norm = c_ru / v_u
    dr_fixed = 2.0 * w_norm * c_ru - (w_norm ** 2) * (v_u + (delta_beta ** 2) * vm)
    w_opt_sym = c_ru / (v_u + (delta_beta ** 2) * vm + 0.25)
    dr_opt_sym = 2.0 * w_opt_sym * c_ru - (w_opt_sym ** 2) * (v_u + (delta_beta ** 2) * vm + 0.25)
    w_opt_semi = c_ru / (v_u + 0.08 * vm + 0.25)
    dr_opt_semi = 2.0 * w_opt_semi * c_ru - (w_opt_semi ** 2) * (v_u + 0.08 * vm + 0.25)
    vm_crit = v_u / (delta_beta ** 2)
    ax.plot(vm, dr_opt_semi, color=TEAL, lw=2.0, label="SPARNet (CSBO + SPIG)")
    ax.plot(vm, dr_opt_sym, color=NAVY, lw=1.6, ls="--", label="SPIG only (sym. beta)")
    ax.plot(vm, dr_fixed, color=CRIMSON, lw=1.8, ls="-.", label="Fixed weight $w_{\\mathrm{norm}}^*$")
    ax.axhline(0.0, color="#333333", lw=0.85)
    ax.axvline(vm_crit, color=CRIMSON, ls=":", lw=1.0)
    ax.axvspan(vm_crit, 4.0, color=LIGHT_RED, alpha=0.48, zorder=0)
    ax.text(2.22, -0.45, "Risk inflation\n$v_M > v_u / \\Delta\\beta_j^2$", ha="center", va="center", fontsize=7.2, color=CRIMSON, fontweight="bold")
    ax.set_title("Panic crossover (Props. 2-3)")
    ax.set_xlabel("Panic moment $v_M(S_t)$")
    ax.set_ylabel("Risk reduction $\\Delta\\mathcal{R}^-$")
    ax.set_xlim(0.0, 4.0); ax.set_ylim(-0.58, 0.64); ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[2]
    style_data_axis(ax)
    add_panel_label(fig, ax, "c")
    lam = np.linspace(0.0, 1.0, 250)
    S_plus2, S_minus2, v_u_4 = 0.018, 0.012, 0.00075
    S_all2 = S_plus2 + S_minus2
    q_plus = S_plus2 / S_all2
    for d_beta, col, lbl in [(0.42, TEAL, "High asym. ($\\delta_\\beta=0.42$)"), (0.28, NAVY, "Mod. asym. ($\\delta_\\beta=0.28$)")]:
        u = lam * q_plus
        mse_lam = ((u ** 2) * (d_beta ** 2) + ((1.0 - u) ** 2) * (v_u_4 / S_minus2) + (u ** 2) * (v_u_4 / S_plus2)) * 100.0
        lam_star = 1.0 / (1.0 + (d_beta ** 2) / (v_u_4 * (1.0 / S_plus2 + 1.0 / S_minus2)))
        u_star = lam_star * q_plus
        mse_star = ((u_star ** 2) * (d_beta ** 2) + ((1.0 - u_star) ** 2) * (v_u_4 / S_minus2) + (u_star ** 2) * (v_u_4 / S_plus2)) * 100.0
        ax.plot(lam, mse_lam, color=col, lw=1.9, label=lbl)
        ax.scatter([lam_star], [mse_star], color=col, s=36, zorder=6, edgecolor="white", lw=0.8)
        ax.axvline(lam_star, color=col, ls=":", lw=0.95)
    ax.annotate("OLS ($\\lambda=0$)", xy=(0.015, (v_u_4 / S_minus2) * 100.0), xytext=(0.03, 3.18), ha="left", arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9), fontsize=7.1)
    ax.annotate("Sym. ($\\lambda=1$)", xy=(0.98, ((q_plus ** 2) * (0.42 ** 2) + v_u_4 / S_all2) * 100.0), xytext=(0.59, 7.95), ha="left", arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9), fontsize=7.0, color=TEAL)
    ax.set_title("Semi-beta MSE (Prop. 4)")
    ax.set_xlabel("Shrinkage weight $\\lambda$")
    ax.set_ylabel("MSE($\\hat{\\beta}_{j,\\lambda}^-$) ($\\times 10^{-2}$)")
    ax.set_xlim(0.0, 1.0); ax.set_ylim(2.7, 10.6); ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", frameon=True)
    export_figure(fig, "fig3_theory")


def make_fig4() -> None:
    """
    Publication-grade vector architecture schematic for SPARNet:
    - Pure white canvas, single dark ink (#111827), muted 2-hue + 1-accent palette
    - Strictly orthogonal routing (zero diagonal spaghetti crossings)
    - Solid borders for module containers; dotted arrows exclusively for M4 training supervision
    - Embedded miniature algorithmic glyphs (LSTM cells, piecewise semi-beta kink, multi-scale
      causal conv kernels, KxK PGD matrix, purged walk-forward timeline, circular synthesis node)
    """
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(W_IN, 108.0 / 25.4))
    fig.subplots_adjust(left=0.006, right=0.994, top=0.988, bottom=0.012)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 58.0)
    ax.axis("off")

    INK = "#111827"
    BORDER_NEU = "#64748B"
    FILL_M1 = "#F4F7FB"
    FILL_M2 = "#F1FAF8"
    FILL_M3 = "#FDF5F5"
    FILL_M4 = "#FCF9F2"
    TEAL_DARK = "#0F766E"
    CRIM_DARK = "#B91C1C"
    AMBER_DARK = "#9A5B13"

    def container(x, y, w, h, title, fc, ec, badge=""):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.18,rounding_size=0.75",
            facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=1,
        ))
        # Subtle top header bar
        hdr_h = 2.8
        ax.add_patch(FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h,
            boxstyle="round,pad=0.18,rounding_size=0.65",
            facecolor=ec, edgecolor=ec, linewidth=0.5, zorder=2,
        ))
        ax.text(x + w / 2.0, y + h - hdr_h / 2.0 - 0.05, title,
                ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=3)

    def card(x, y, w, h, title, ec=BORDER_NEU, fc="#FFFFFF", lw=0.85):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.14,rounding_size=0.55",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        ))
        if title:
            ax.text(x + w / 2.0, y + h - 1.55, title,
                    ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=4)

    def ortho_arrow(pts, color=INK, lw=1.1, ls="-", zorder=6):
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = float(np.hypot(dx, dy))
        ux, uy = dx / max(seg_len, 1e-9), dy / max(seg_len, 1e-9)
        # Stop continuous shaft inside the filled triangle head so corners never break
        # and line caps never poke past the arrowhead tip (works for solid & dashed lines)
        tip_back = min(0.32, seg_len * 0.45)
        shaft_pts = list(pts[:-1]) + [(x1 - ux * tip_back, y1 - uy * tip_back)]
        xs = [p[0] for p in shaft_pts]
        ys = [p[1] for p in shaft_pts]
        ax.plot(
            xs, ys, color=color, lw=lw, ls=ls,
            solid_capstyle="butt", solid_joinstyle="miter",
            dash_capstyle="butt", dash_joinstyle="miter",
            zorder=zorder,
        )
        head_start = (x1 - ux * min(0.38, seg_len * 0.55), y1 - uy * min(0.38, seg_len * 0.55))
        ax.add_patch(FancyArrowPatch(
            head_start, (x1, y1),
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=color, linewidth=lw, linestyle="-",
            shrinkA=0.0, shrinkB=0.0,
            zorder=zorder + 0.5,
        ))

    def branch_dot(x, y, color=INK):
        ax.scatter([x], [y], s=11, color=color, zorder=7)

    # =========================================================================
    # COLUMN 0: INPUT TENSORS (x = 0.6 .. 14.8)
    # =========================================================================
    card(0.6, 39.2, 14.2, 10.6, "Market Panel", ec=BORDER_NEU, fc="#FFFFFF")
    ax.text(7.7, 45.2, "OHLCV $X_t \\in \\mathbb{R}^{N_t \\times L_{\\mathrm{in}} \\times 16}$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(7.7, 42.9, "Liquidity $U_t \\in \\mathbb{R}^{N_t \\times L_{\\mathrm{in}} \\times 8}$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(7.7, 40.7, "Context $\\mathbf{m}_t \\in \\mathbb{R}^{11}$ ($L_{\\mathrm{in}}\\!\\!=\\!32$)", ha="center", va="center", fontsize=5.8, color=INK, zorder=4)

    card(0.6, 26.8, 14.2, 10.2, "Factor Stream", ec=BORDER_NEU, fc="#FFFFFF")
    ax.text(7.7, 32.8, "Demeaned $\\tilde{F}_t \\in \\mathbb{R}^{4}$", ha="center", va="center", fontsize=6.3, color=INK, zorder=4)
    ax.text(7.7, 30.5, "Daily returns $r_{j,t}$", ha="center", va="center", fontsize=6.3, color=INK, zorder=4)
    ax.text(7.7, 28.3, "Trailing $L_\\beta = 120$ d", ha="center", va="center", fontsize=6.3, color=INK, zorder=4)

    card(0.6, 16.0, 14.2, 8.8, "Graph & Frictions", ec=BORDER_NEU, fc="#FFFFFF")
    ax.text(7.7, 21.1, "Sparse graph $E_{t_m}$ ($K\\!=\\!20$)", ha="center", va="center", fontsize=6.2, color=INK, zorder=4)
    ax.text(7.7, 19.0, "Short-sale $f_{i,t}^{\\mathrm{fric}}$ (5D)", ha="center", va="center", fontsize=6.2, color=INK, zorder=4)
    ax.text(7.7, 17.0, "Tail telemetry $C_t^{\\mathrm{tail}}$ (3D)", ha="center", va="center", fontsize=6.2, color=INK, zorder=4)

    # =========================================================================
    # COLUMN 1: M1 REFERENCE BACKBONE & SINGLE-INTERCEPT CSBO (x = 17.4 .. 36.8)
    # =========================================================================
    container(17.4, 16.0, 19.4, 35.8, "M1: Reference & CSBO", FILL_M1, NAVY)

    # M1a: 2-Layer LSTM Backbone + miniature cell glyph
    card(18.5, 37.8, 17.2, 10.2, "2-Layer LSTM Backbone", ec=NAVY)
    # Miniature 3-cell stacked LSTM glyph
    for idx_c, cx in enumerate([20.2, 23.6, 27.0]):
        ax.add_patch(Rectangle((cx, 42.3), 2.3, 1.8, fc="#DCE6F2", ec=NAVY, lw=0.65, zorder=4))
        ax.add_patch(Rectangle((cx, 40.1), 2.3, 1.8, fc="#EBF1F8", ec=NAVY, lw=0.65, zorder=4))
        if idx_c < 2:
            ax.plot([cx + 2.3, cx + 3.4], [43.2, 43.2], color=NAVY, lw=0.65, zorder=5)
            ax.plot([cx + 2.3, cx + 3.4], [41.0, 41.0], color=NAVY, lw=0.65, zorder=5)
    ax.text(32.8, 43.1, "$h_{i,t}$", ha="center", va="center", fontsize=6.6, color=INK, zorder=4)
    ax.text(32.8, 40.9, "$\\hat{y}_{i,t}^{0,H}$", ha="center", va="center", fontsize=6.6, color=NAVY, fontweight="bold", zorder=4)
    ax.text(27.1, 38.8, "Calm-regime align ($\\bar{c}_t^{\\mathrm{tail}}\\! <\\! 0.75$)", ha="center", va="center", fontsize=5.9, color=INK, zorder=4)

    # M1b: Single-Intercept CSBO + miniature piecewise kink-slope glyph
    card(18.5, 17.2, 17.2, 19.2, "Single-Intercept CSBO", ec=NAVY)
    # Mini piecewise beta kink axes (left side inside M1b)
    gx0, gy0, gw, gh = 19.3, 24.0, 6.6, 8.4
    ax.add_patch(Rectangle((gx0, gy0), gw, gh, fc="#FAFCFF", ec="#CBD5E1", lw=0.6, zorder=4))
    ax.plot([gx0 + 0.5, gx0 + gw - 0.4], [gy0 + gh * 0.48, gy0 + gh * 0.48], color="#94A3B8", lw=0.55, zorder=5)
    ax.plot([gx0 + gw * 0.48, gx0 + gw * 0.48], [gy0 + 0.4, gy0 + gh - 0.4], color="#94A3B8", lw=0.55, zorder=5)
    ax.plot([gx0 + 0.7, gx0 + gw * 0.48], [gy0 + 1.0, gy0 + gh * 0.48], color=CRIM_DARK, lw=1.45, zorder=6)
    ax.plot([gx0 + gw * 0.48, gx0 + gw - 0.6], [gy0 + gh * 0.48, gy0 + gh * 0.76], color=SLATE, lw=1.35, zorder=6)
    ax.plot([gx0 + 0.7, gx0 + gw - 0.6], [gy0 + 2.2, gy0 + gh * 0.70], color="#94A3B8", lw=0.75, ls="--", zorder=5)
    ax.text(gx0 + 0.85, gy0 + 3.05, "$\\beta^-$", fontsize=5.6, color=CRIM_DARK, fontweight="bold", zorder=6)
    ax.text(gx0 + 4.75, gy0 + 6.95, "$\\beta^+$", fontsize=5.6, color=SLATE, fontweight="bold", zorder=6)
    # Right-side equations inside M1b
    ax.text(30.7, 31.3, "Shared $\\hat{\\alpha}_j$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(30.7, 28.7, "Adaptive $\\hat{\\lambda}^*$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(30.7, 26.0, "$\\hat{\\beta}_{j,\\lambda}^{\\pm}$ (16)", ha="center", va="center", fontsize=5.9, color=INK, zorder=4)
    # Orthogonal split box at bottom of M1b
    ax.add_patch(FancyBboxPatch((19.4, 18.1), 15.4, 4.3, boxstyle="round,pad=0.10,rounding_size=0.35", fc="#EEF4FA", ec=NAVY, lw=0.65, zorder=4))
    ax.text(27.1, 21.0, "Disjoint split: $u_{j,t}^+ u_{j,t}^- \\equiv 0$", ha="center", va="center", fontsize=6.0, fontweight="bold", color=NAVY, zorder=5)
    ax.text(27.1, 19.1, "$\\widehat{\\Delta\\beta}_{j,t-1},\\; \\hat{\\sigma}_{\\beta^-,j,t-1}$", ha="center", va="center", fontsize=5.8, color=INK, zorder=5)

    # =========================================================================
    # COLUMN 2: M2 POLARITY-DECOUPLED DPGE (x = 39.8 .. 61.6)
    # =========================================================================
    container(39.8, 16.0, 21.8, 35.8, "M2: DPGE", FILL_M2, TEAL_DARK)

    # M2a: Upside Channel P+ (short lag D+ = 5)
    card(41.0, 34.0, 19.4, 14.0, "Upside Channel $\\mathcal{P}^+$", ec=SLATE)
    ax.add_patch(Rectangle((42.4, 41.3), 5.8, 3.6, fc="#F8FAFC", ec="#CBD5E1", lw=0.6, zorder=4))
    for r_i, (kw, col_k) in enumerate([(1.2, "#94A3B8"), (2.6, "#64748B"), (4.0, SLATE)]):
        yy = 43.9 - r_i * 1.05
        ax.add_patch(Rectangle((47.7 - kw, yy), kw, 0.65, fc=col_k, ec="none", zorder=5))
    ax.text(47.4, 40.0, "$D_+\\!=\\!5$ d (multi-scale)", ha="center", va="center", fontsize=5.3, color=INK, zorder=4)
    ax.text(54.4, 44.1, "$\\psi_+^H(\\mathbf{u}_{j,t}^+)$", ha="center", va="center", fontsize=6.1, color=INK, zorder=4)
    ax.text(54.4, 41.9, "$+\\, e_{j\\to i,t}$", ha="center", va="center", fontsize=5.8, color=SLATE, fontweight="bold", zorder=4)
    ax.text(50.7, 38.2, "GELU MLP $g_m^{+,H}$", ha="center", va="center", fontsize=5.8, color=INK, zorder=4)
    ax.text(50.7, 35.8, "Active-masked $m_{j\\to i}^{+,H}$ (20)", ha="center", va="center", fontsize=5.9, color=SLATE, fontweight="bold", zorder=4)

    # M2b: Downside Channel P- (extended lag D- = 15 + friction conditioning)
    card(41.0, 17.2, 19.4, 15.2, "Downside Channel $\\mathcal{P}^-$", ec=TEAL_DARK)
    ax.add_patch(Rectangle((42.4, 25.2), 6.8, 3.8, fc="#F0FDFA", ec="#99F6E4", lw=0.65, zorder=4))
    for r_i, (kw, col_k) in enumerate([(1.5, "#5EEAD4"), (3.4, "#14B8A6"), (5.8, TEAL_DARK)]):
        yy = 28.0 - r_i * 1.12
        ax.add_patch(Rectangle((48.7 - kw, yy), kw, 0.70, fc=col_k, ec="none", zorder=5))
    ax.text(46.8, 23.9, "$D_-\\!=\\!15$ d ($3\\times$ reach)", ha="center", va="center", fontsize=5.3, color=TEAL_DARK, fontweight="bold", zorder=4)
    ax.text(54.8, 27.9, "$\\psi_-^H(\\mathbf{u}_{j,t}^-)$", ha="center", va="center", fontsize=6.2, color=INK, zorder=4)
    ax.text(54.8, 25.4, "$+\\, f_{i,t}^{\\mathrm{fric}},\\, e_{j\\to i,t}$", ha="center", va="center", fontsize=5.9, color=TEAL_DARK, fontweight="bold", zorder=4)
    ax.text(50.7, 21.1, "Friction-conditioned MLP $g_m^{-,H}$", ha="center", va="center", fontsize=5.9, color=INK, zorder=4)
    ax.text(50.7, 18.7, "Active-masked $m_{j\\to i}^{-,H}$ (21)", ha="center", va="center", fontsize=5.9, color=TEAL_DARK, fontweight="bold", zorder=4)

    # =========================================================================
    # COLUMN 3: M3 PANIC-ISOLATED SPIG & GERSHGORIN PGD (x = 64.4 .. 87.6)
    # =========================================================================
    container(64.4, 16.0, 23.2, 35.8, "M3: SPIG & PGD", FILL_M3, CRIM_DARK)

    # M3a: Variance-Ratio Gate
    card(65.6, 33.4, 20.8, 14.6, "Asymmetric Variance-Ratio Gate", ec=CRIM_DARK)
    ax.text(76.0, 44.3, "Student-$t_5$ utility: $(\\hat{d}_{j\\to i}^{p,H},\\, \\hat{s}_{j\\to i}^{p,H})$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(76.0, 40.7, "$r_{j\\to i}^{p,H} = \\frac{\\max(\\hat{d}^p, 0)}{\\max(\\hat{d}^p, 0) + \\alpha_{u,p} \\hat{s}^2 + \\beta_{\\mathrm{tail}}\\mathbb{I}_{p=-}\\hat{\\sigma}_{\\mathrm{leak}}^2}$",
            ha="center", va="center", fontsize=5.9, color=INK, zorder=4)
    ax.add_patch(FancyBboxPatch((66.8, 34.4), 8.6, 2.7, boxstyle="round,pad=0.08,rounding_size=0.3", fc="#E6F4F1", ec=TEAL_DARK, lw=0.6, zorder=4))
    ax.text(71.1, 35.75, "Calm: $w^-\\!>\\!w^+$", ha="center", va="center", fontsize=5.8, color=TEAL_DARK, fontweight="bold", zorder=5)
    ax.add_patch(FancyBboxPatch((76.6, 34.4), 8.6, 2.7, boxstyle="round,pad=0.08,rounding_size=0.3", fc="#FEE2E2", ec=CRIM_DARK, lw=0.6, zorder=4))
    ax.text(80.9, 35.75, "Panic: $w^-\\!\\to\\!0$", ha="center", va="center", fontsize=5.8, color=CRIM_DARK, fontweight="bold", zorder=5)

    # M3b: 5-Step Gershgorin PGD QP + miniature KxK matrix glyph
    card(65.6, 17.2, 20.8, 14.2, "5-Step Gershgorin PGD QP", ec=CRIM_DARK)
    mx0, my0, cell = 66.7, 22.0, 1.22
    q_vals = [
        [0.0, 0.7, 0.3, 0.2],
        [0.7, 0.0, 0.5, 0.1],
        [0.3, 0.5, 0.0, 0.8],
        [0.2, 0.1, 0.8, 0.0],
    ]
    for r_m in range(4):
        for c_m in range(4):
            v = q_vals[r_m][c_m]
            fc_m = "#FFFFFF" if v == 0 else ("#FECACA" if v < 0.5 else "#DC2626")
            ax.add_patch(Rectangle((mx0 + c_m * cell, my0 + (3 - r_m) * cell), cell, cell, fc=fc_m, ec="#94A3B8", lw=0.4, zorder=4))
    ax.text(mx0 + 2 * cell, my0 - 1.25, "$Q_{i,t}^{p,\\mathrm{off}}$ ($K\\!\\times\\!K$)", ha="center", va="center", fontsize=5.5, color=INK, zorder=4)
    ax.text(79.1, 27.1, "$\\eta_{i,t}^p = (1\\!+\\!2\\rho_{\\mathrm{pgd}}\\|Q^{p,\\mathrm{off}}\\|_\\infty)^{-1}$", ha="center", va="center", fontsize=5.5, color=INK, zorder=4)
    ax.text(79.1, 24.4, "Box QP: $0 \\leq g \\leq w_{i,t}^{p,H}$", ha="center", va="center", fontsize=5.8, color=INK, zorder=4)
    ax.text(79.1, 21.8, "Shrunk gate $g_{j\\to i}^{p,H}$", ha="center", va="center", fontsize=5.9, color=CRIM_DARK, fontweight="bold", zorder=4)
    ax.text(76.0, 18.4, "Abstained edges remain identically $0$", ha="center", va="center", fontsize=5.6, color=INK, zorder=4)

    # =========================================================================
    # COLUMN 4: SCALE-PRESERVING RESIDUAL SYNTHESIS & OUTPUT (x = 89.8 .. 99.4)
    # =========================================================================
    sx, sy = 94.6, 42.2
    ax.add_patch(Circle((sx, sy), 2.35, fc="#FFFFFF", ec=NAVY, lw=1.35, zorder=5))
    ax.text(sx, sy, "$+$", ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY, zorder=6)

    card(89.8, 17.2, 9.6, 18.2, "Synthesis", ec=NAVY, fc="#F8FAFC", lw=1.15)
    ax.text(94.6, 30.8, "$\\hat{Y}_{i,t}^H = \\hat{y}_{i,t}^{0,H}$", ha="center", va="center", fontsize=6.1, color=INK, zorder=4)
    ax.text(94.6, 26.8, "$+\\sum_{p}\\!\\zeta^p\\!\\frac{\\sum g^p m^p}{K_{\\mathrm{ref}} + \\sum g^p}$", ha="center", va="center", fontsize=5.8, color=NAVY, zorder=4)
    ax.text(94.6, 22.1, "Val. linear calib.", ha="center", va="center", fontsize=5.7, color=INK, zorder=4)
    ax.text(94.6, 19.2, "$\\mathcal{O}(N_t K^2)$/day infer.", ha="center", va="center", fontsize=5.5, fontweight="bold", color=TEAL_DARK, zorder=4)

    # =========================================================================
    # BOTTOM TIER: M4 BLOCK-0 PURGED CROSS-FITTING (x = 0.6 .. 99.4, y = 1.0 .. 11.4)
    # =========================================================================
    container(0.6, 1.0, 98.8, 10.4, "M4: Purged Cross-Fitting & Multi-Task Supervision (Training Only)", FILL_M4, AMBER_DARK)

    segs = [
        (1.8, 8.2, "#E2E8F0", "#475569", "$\\mathcal{B}_0$ Burn-in\n(2 yr)"),
        (10.0, 2.5, "#FEE2E2", CRIM_DARK, "22d"),
        (12.5, 19.8, "#DBEAFE", NAVY, "$\\mathcal{D}_{\\mathrm{tr}}$: Purged Blocks (4 yr)"),
        (32.3, 2.5, "#FEE2E2", CRIM_DARK, "22d"),
        (34.8, 7.6, "#D1FAE5", TEAL_DARK, "$\\mathcal{D}_{\\mathrm{val}}$\n(1 yr)"),
        (42.4, 2.5, "#FEE2E2", CRIM_DARK, "22d"),
        (44.9, 7.9, "#F1F5F9", BORDER_NEU, "Test\n$[t_m,t_{m+1})$"),
    ]
    for sx0, sw, sfc, sec, slbl in segs:
        ax.add_patch(Rectangle((sx0, 2.7), sw, 4.4, fc=sfc, ec=sec, lw=0.7, zorder=3))
        ax.text(sx0 + sw / 2.0, 4.9, slbl, ha="center", va="center", fontsize=5.6, color=INK, fontweight="bold" if sw > 10 else "normal", zorder=4)
    ax.text(27.3, 1.8, "Double-sided 22-day purge gaps prevent $H\\!=\\!20$-day look-ahead overlap", ha="center", va="center", fontsize=5.7, color=INK, zorder=4)

    ax.add_patch(FancyBboxPatch((54.2, 2.3), 43.9, 5.2, boxstyle="round,pad=0.12,rounding_size=0.45", fc="#FFFFFF", ec=AMBER_DARK, lw=0.7, zorder=3))
    ax.text(76.15, 6.1, "Out-of-fold single-edge utility target $d_{j\\to i,t}^{p,H}$ (28) $\\longrightarrow$ Student-$t_5$ NLL", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    ax.text(76.15, 3.7, "$L = L_{\\mathrm{H}} + \\lambda_r R + \\lambda_{\\mathrm{ref}} L_{\\mathrm{H}}^0 + \\lambda_{\\mathrm{align}} L_{\\mathrm{align}} + \\lambda_u \\sum L_t^p + \\lambda_s L_{\\mathrm{sp}}$",
            ha="center", va="center", fontsize=5.8, color=AMBER_DARK, fontweight="bold", zorder=4)

    # =========================================================================
    # CLEAN ORTHOGONAL ROUTING (SEAMLESS 90-DEGREE CORNERS, FLUSH BOX CONTACTS)
    # =========================================================================
    ortho_arrow([(14.94, 44.5), (18.36, 44.5)], color=NAVY, lw=1.15)
    ortho_arrow([(14.94, 31.9), (18.36, 31.9)], color=NAVY, lw=1.15)

    # Top Reference Skip Highway: flush from top of M1 container -> top of (+) circle
    ortho_arrow([(27.1, 51.98), (27.1, 54.8), (94.6, 54.8), (94.6, 44.55)], color=NAVY, lw=1.25)
    ax.text(60.8, 56.2, "Graph-free reference skip connection $\\hat{y}_{i,t}^{0,H}$ (exact fallback under bilateral abstention)",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=NAVY, zorder=6)

    # M1a (h_{i,t}) -> M2a & M2b
    ortho_arrow([(35.84, 42.9), (40.86, 42.9)], color=NAVY, lw=1.05)
    branch_dot(38.4, 42.9, NAVY)
    ortho_arrow([(38.4, 42.9), (38.4, 29.0), (40.86, 29.0)], color=NAVY, lw=1.05)

    # M1b (u_j^+ and u_j^-) -> M2a and M2b
    ortho_arrow([(35.84, 26.5), (37.5, 26.5), (37.5, 37.8), (40.86, 37.8)], color=SLATE, lw=1.05)
    ortho_arrow([(35.84, 20.3), (40.86, 20.3)], color=TEAL_DARK, lw=1.15)

    # I3 (E_t, f_fric, C_tail) -> seamless bottom bus y=13.6
    ax.plot([7.7, 7.7, 76.0], [15.86, 13.6, 13.6], color=BORDER_NEU, lw=1.0, solid_joinstyle="miter", zorder=5)
    branch_dot(50.7, 13.6, BORDER_NEU)
    ortho_arrow([(50.7, 13.6), (50.7, 17.06)], color=TEAL_DARK, lw=1.05)
    ortho_arrow([(76.0, 13.6), (76.0, 17.06)], color=CRIM_DARK, lw=1.05)
    ax.text(33.2, 14.55, "Graph $E_{t_m}$, friction $f_{i,t}^{\\mathrm{fric}}$, tail stress $C_t^{\\mathrm{tail}}$",
            ha="center", va="center", fontsize=5.7, color=INK, zorder=6)

    # M2a & M2b -> M3a
    ortho_arrow([(60.54, 41.0), (65.46, 41.0)], color=SLATE, lw=1.1)
    ortho_arrow([(60.54, 24.8), (63.0, 24.8), (63.0, 37.5), (65.46, 37.5)], color=TEAL_DARK, lw=1.15)

    # M3a -> M3b
    ortho_arrow([(76.0, 33.26), (76.0, 31.54)], color=CRIM_DARK, lw=1.15)

    # M3b -> Synthesis (+)
    ortho_arrow([(86.54, 24.3), (88.7, 24.3), (88.7, 42.2), (92.25, 42.2)], color=CRIM_DARK, lw=1.2)

    # Synthesis (+) -> Forecast card (clean straight downward arrow)
    ortho_arrow([(94.6, 39.85), (94.6, 35.54)], color=NAVY, lw=1.25)

    # M4 dashed upward supervision arrows (crisp dashes + solid arrowheads, flush container-to-container)
    dash_sup = (0, (2.6, 1.8))
    ortho_arrow([(19.6, 11.58), (19.6, 15.82)], color=AMBER_DARK, lw=1.05, ls=dash_sup)
    ortho_arrow([(45.5, 11.58), (45.5, 15.82)], color=AMBER_DARK, lw=1.05, ls=dash_sup)
    ortho_arrow([(70.5, 11.58), (70.5, 15.82)], color=AMBER_DARK, lw=1.05, ls=dash_sup)

    export_figure(fig, "fig4_architecture")


def make_fig5(master: dict) -> None:
    fig = plt.figure(figsize=(W_IN, 108.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.85, 1.0], hspace=0.28, wspace=0.24, left=0.082, right=0.988, top=0.92, bottom=0.165)

    configs = [
        ("csi500", "CSI 500 top-decile (net 20 bps)", 0, "a", "c", [
            ("SPAR_Net", "SPARNet (Ours)", TEAL, "-", 2.0),
            ("RDST", "RDST", NAVY, "--", 1.35),
            ("LSTM", "LSTM (Ref.)", AMBER, "-.", 1.25),
            ("GraphAsReg", "Graph-as-Reg.", SLATE, ":", 1.25),
            ("MASTER", "MASTER", CRIMSON, ":", 1.15),
            ("TCN", "TCN", "#7B8790", "--", 1.05),
        ], [(2018.0, 2019.0), (2020.05, 2020.35), (2022.0, 2023.0), (2024.0, 2024.25)]),
        ("sp500", "S&P 500 top-decile (net 10 bps)", 1, "b", "d", [
            ("SPAR_Net", "SPARNet (Ours)", TEAL, "-", 2.0),
            ("LSTM", "LSTM (Ref.)", NAVY, "--", 1.35),
            ("GraphAsReg", "Graph-as-Reg.", AMBER, "-.", 1.25),
            ("SGCN", "SGCN", SLATE, ":", 1.25),
            ("MASTER", "MASTER", CRIMSON, ":", 1.15),
            ("TCN", "TCN", "#7B8790", "--", 1.05),
        ], [(2018.75, 2019.0), (2020.08, 2020.35), (2022.0, 2022.85)]),
    ]

    for mkt, title, col_i, lbl_w, lbl_d, series_list, bands in configs:
        sums = master["markets"][mkt]["summaries"]
        ax_w = fig.add_subplot(gs[0, col_i])
        ax_d = fig.add_subplot(gs[1, col_i], sharex=ax_w)
        style_data_axis(ax_w); style_data_axis(ax_d)
        add_panel_label(fig, ax_w, lbl_w, dy_pt=-8.0); add_panel_label(fig, ax_d, lbl_d, dy_pt=-30.0)

        w_max, w_min, dd_min = 1.5, 0.9, -20.0
        for tag, label, col, ls, lw in series_list:
            if tag not in sums:
                continue
            wc = np.asarray(sums[tag]["curves"]["wealth_curve"], dtype=float)
            dc = np.asarray(sums[tag]["curves"]["dd_curve"], dtype=float)
            dates_x = np.linspace(2018.0, 2026.0, len(wc))
            ax_w.plot(dates_x, wc, color=col, ls=ls, lw=lw, label=label)
            ax_d.plot(dates_x, dc, color=col, ls=ls, lw=lw * 0.85)
            w_max = max(w_max, float(np.max(wc)))
            w_min = min(w_min, float(np.min(wc)))
            dd_min = min(dd_min, float(np.min(dc)))
            if tag == "SPAR_Net":
                ax_d.fill_between(dates_x, dc, 0.0, color=TEAL, alpha=0.14)

        ew = sums["SPAR_Net"].get("ew_benchmark", {})
        if "wealth_curve" in ew:
            wc_ew = np.asarray(ew["wealth_curve"], dtype=float)
            dc_ew = np.asarray(ew["dd_curve"], dtype=float)
            dates_x = np.linspace(2018.0, 2026.0, len(wc_ew))
            ax_w.plot(dates_x, wc_ew, color="#B0BEC5", ls="-", lw=0.95, label="EW Benchmark")
            ax_d.plot(dates_x, dc_ew, color="#B0BEC5", ls="-", lw=0.85)
            w_max = max(w_max, float(np.max(wc_ew)))
            w_min = min(w_min, float(np.min(wc_ew)))
            dd_min = min(dd_min, float(np.min(dc_ew)))

        for a in (ax_w, ax_d):
            for s_yr, e_yr in bands:
                a.axvspan(s_yr, e_yr, color=LIGHT_RED, alpha=0.42, zorder=0)
            a.grid(True, alpha=0.6)
        ax_w.set_title(title)
        ax_w.set_ylabel("Cumulative wealth")
        ax_w.set_ylim(max(0.35, w_min * 0.88), w_max * 1.18)
        ax_w.legend(loc="upper left", ncol=2, frameon=True, columnspacing=0.65, handlelength=1.35)
        plt.setp(ax_w.get_xticklabels(), visible=False)
        ax_d.set_ylabel("Drawdown (%)")
        ax_d.set_xlabel("Evaluation year (2018-2025)")
        ax_d.set_ylim(dd_min * 1.12, 2.5)

    export_figure(fig, "fig5_portfolio_wealth")


def make_fig6(master: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 80.0 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.988, top=0.88, bottom=0.24, wspace=0.25)

    f6 = master["fig6"]
    q_data = f6["fig6a_quintiles"]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    q_labels = ["Q1\nCalm", "Q2", "Q3", "Q4", "Q5\nPanic"]
    qx = np.arange(5)

    abs_neg = np.array([q_data[q]["spar_abs_neg_pct"][0] for q in qs], dtype=float)
    abs_neg_sd = np.array([q_data[q]["spar_abs_neg_pct"][1] or 0.0 for q in qs], dtype=float)
    abs_pos = np.array([q_data[q]["spar_abs_pos_pct"][0] for q in qs], dtype=float)
    abs_pos_sd = np.array([q_data[q]["spar_abs_pos_pct"][1] or 0.0 for q in qs], dtype=float)
    abs_sym = np.array([q_data[q]["sym_abs_pct"][0] for q in qs], dtype=float)
    abs_sym_sd = np.array([q_data[q]["sym_abs_pct"][1] or 0.0 for q in qs], dtype=float)

    ax = axes[0]
    style_data_axis(ax)
    add_panel_label(fig, ax, "a")
    ax.fill_between(qx, abs_neg - abs_neg_sd, abs_neg + abs_neg_sd, color=TEAL, alpha=0.18)
    ax.fill_between(qx, abs_pos - abs_pos_sd, abs_pos + abs_pos_sd, color=SLATE, alpha=0.15)
    ax.fill_between(qx, abs_sym - abs_sym_sd, abs_sym + abs_sym_sd, color=CRIMSON, alpha=0.14)
    ax.plot(qx, abs_neg, color=TEAL, lw=2.0, marker="o", ms=4.2, label="SPARNet $w^-$ abstention")
    ax.plot(qx, abs_pos, color=SLATE, lw=1.6, marker="s", ms=3.8, ls="--", label="SPARNet $w^+$ abstention")
    ax.plot(qx, abs_sym, color=CRIMSON, lw=1.6, marker="^", ms=3.8, ls="-.", label="SPAR-Sym ($D=15$)")

    y_lo = max(0.0, min(float(np.min(abs_neg)), float(np.min(abs_pos)), float(np.min(abs_sym))) - 14.0)
    y_hi = min(100.0, max(float(np.max(abs_neg)), float(np.max(abs_pos)), float(np.max(abs_sym))) + 15.0)
    ax.set_title("Abstention vs tail stress $\\bar{c}_t^{\\mathrm{tail}}$")
    ax.set_xticks(qx); ax.set_xticklabels(q_labels)
    ax.set_ylabel("Edge abstention rate (%)")
    ax.set_ylim(y_lo, y_hi)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    ax = axes[1]
    style_data_axis(ax)
    add_panel_label(fig, ax, "b")
    att = f6["fig6b_attribution"]
    m_keys = [("TCN", "TCN"), ("MASTER", "MASTER"), ("FactorGCL", "FacGCL"), ("RDST", "RDST"), ("SPAR_Sym", "Sym"), ("SPAR_Net", "SPARNet")]
    mx = np.arange(len(m_keys))
    w = 0.25

    ev_v = np.array([att[k]["csi500_eviction_lift_ann_pct"][0] or 0.0 for k, _ in m_keys], dtype=float)
    ev_s = np.array([att[k]["csi500_eviction_lift_ann_pct"][1] or 0.0 for k, _ in m_keys], dtype=float)
    ll_v = np.array([att[k]["sp500_long_leg_ff5_alpha_pct"][0] or 0.0 for k, _ in m_keys], dtype=float)
    ll_s = np.array([att[k]["sp500_long_leg_ff5_alpha_pct"][1] or 0.0 for k, _ in m_keys], dtype=float)
    sl_v = np.array([att[k]["sp500_short_leg_ff5_alpha_pct"][0] or 0.0 for k, _ in m_keys], dtype=float)
    sl_s = np.array([att[k]["sp500_short_leg_ff5_alpha_pct"][1] or 0.0 for k, _ in m_keys], dtype=float)

    ax.bar(mx - w, ev_v, w, yerr=ev_s, capsize=2.0, error_kw={"lw": 0.8}, color=NAVY, alpha=0.92, label="CSI 500 lift (vs TCN)")
    ax.bar(mx, ll_v, w, yerr=ll_s, capsize=2.0, error_kw={"lw": 0.8}, color=SLATE, alpha=0.88, label="S&P 500 long FF5 $\\alpha$")
    ax.bar(mx + w, sl_v, w, yerr=sl_s, capsize=2.0, error_kw={"lw": 0.8}, color=TEAL, alpha=0.92, label="S&P 500 short FF5 $\\alpha$")
    ax.axhline(0.0, color="#333333", lw=0.8)
    all_b = np.concatenate([ev_v - ev_s, ev_v + ev_s, ll_v - ll_s, ll_v + ll_s, sl_v - sl_s, sl_v + sl_s])
    ax.set_title("Loser screening & long-short alpha")
    ax.set_xticks(mx); ax.set_xticklabels([lbl for _, lbl in m_keys])
    ax.set_ylabel("Annualized return attribution (%)")
    ax.set_ylim(min(0.0, float(np.min(all_b)) * 1.25), max(2.0, float(np.max(all_b)) * 1.32))
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    export_figure(fig, "fig6_mechanism")


def make_fig7(master: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 126.0 / 25.4))
    fig.subplots_adjust(left=0.098, right=0.922, top=0.93, bottom=0.142, hspace=0.49, wspace=0.56)
    c5 = master["markets"]["csi500"]["summaries"]

    def get_ric(t):
        return c5[t]["H20"]["ric"][0], (c5[t]["H20"]["ric"][1] or 0.0)

    def get_shp(t):
        return c5[t]["portfolio"]["net_sharpe"][0], (c5[t]["portfolio"]["net_sharpe"][1] or 0.0)

    def get_ls_shp(t):
        return c5[t]["portfolio"]["ls_net_sharpe"][0], (c5[t]["portfolio"]["ls_net_sharpe"][1] or 0.0)

    # Panel a: Plug-in Generality (Long-Short Net Sharpe across 4 backbones on CSI 500)
    ax0 = axes[0, 0]
    style_data_axis(ax0)
    add_panel_label(fig, ax0, "a", dy_pt=-22.0)
    bbs = [
        ("LSTM", "LSTM", "PlugIn_LSTM_Sym", "PlugIn_LSTM_SPAR"),
        ("TCN", "TCN", "PlugIn_TCN_Sym", "PlugIn_TCN_SPAR"),
        ("GWNet", "GraphWaveNet", "PlugIn_GWNet_Sym", "PlugIn_GWNet_SPAR"),
        ("MASTER", "MASTER", "PlugIn_MASTER_Sym", "PlugIn_MASTER_SPAR"),
    ]
    bx = np.arange(len(bbs))
    w = 0.26
    b_v = np.array([get_ls_shp(b)[0] for _, b, _, _ in bbs])
    b_s = np.array([get_ls_shp(b)[1] for _, b, _, _ in bbs])
    sy_v = np.array([get_ls_shp(sy)[0] for _, _, sy, _ in bbs])
    sy_s = np.array([get_ls_shp(sy)[1] for _, _, sy, _ in bbs])
    sp_v = np.array([get_ls_shp(sp)[0] for _, _, _, sp in bbs])
    sp_s = np.array([get_ls_shp(sp)[1] for _, _, _, sp in bbs])

    ax0.bar(bx - w, b_v, w, yerr=b_s, capsize=2.0, error_kw={"lw": 0.8}, color="#95A5A6", label="Native backbone")
    ax0.bar(bx, sy_v, w, yerr=sy_s, capsize=2.0, error_kw={"lw": 0.8}, color=SLATE, label="+ SPAR-Sym ($D=15$)")
    ax0.bar(bx + w, sp_v, w, yerr=sp_s, capsize=2.0, error_kw={"lw": 0.8}, color=TEAL, label="+ SPARNet (full)")
    ax0.set_title("Plug-in generality (CSI 500)")
    ax0.set_xticks(bx); ax0.set_xticklabels([n for n, _, _, _ in bbs])
    ax0.set_ylabel("Long-Short Net Sharpe")
    y0_min = max(0.0, float(min(np.min(b_v - b_s), np.min(sy_v - sy_s), np.min(sp_v - sp_s))) * 0.75)
    y0_max = float(max(np.max(b_v + b_s), np.max(sy_v + sy_s), np.max(sp_v + sp_s))) * 1.62
    ax0.set_ylim(y0_min, y0_max)
    ax0.grid(True, axis="y", alpha=0.6)
    ax0.legend(loc="upper right", frameon=True, framealpha=0.95)

    def plot_sens(ax, letter, x_vals, tags, vline_x, title, xlabel, adapt_tag=None):
        style_data_axis(ax, keep_right=True)
        add_panel_label(fig, ax, letter)
        xa = np.array(x_vals, dtype=float)
        ra = np.array([get_ric(t)[0] for t in tags], dtype=float)
        rs = np.array([get_ric(t)[1] for t in tags], dtype=float)
        sa = np.array([get_shp(t)[0] for t in tags], dtype=float)
        ss = np.array([get_shp(t)[1] for t in tags], dtype=float)

        ax.fill_between(xa, ra - rs, ra + rs, color=NAVY, alpha=0.14)
        l1 = ax.plot(xa, ra, color=NAVY, lw=1.8, marker="o", ms=3.8, label="Rank IC")
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.tick_params(direction="out", length=3.0, width=0.75, colors=TEAL)
        ax_r.fill_between(xa, sa - ss, sa + ss, color=TEAL, alpha=0.13)
        l2 = ax_r.plot(xa, sa, color=TEAL, lw=1.8, ls="--", marker="s", ms=3.8, label="Net Sharpe")
        handles, labels = l1 + l2, ["Rank IC", "Net Sharpe"]
        if adapt_tag and adapt_tag in c5:
            ad_s = get_shp(adapt_tag)[0]
            l3 = ax_r.axhline(ad_s, color=CRIMSON, ls="-.", lw=1.1, label="Adaptive $\\hat{\\lambda}^*$ (Shp)")
            handles.append(l3); labels.append("Adaptive $\\hat{\\lambda}^*$ (Shp)")
        if vline_x is not None:
            ax.axvline(vline_x, color=AMBER, ls=":", lw=1.1)
        ax.set_title(title); ax.set_xlabel(xlabel)
        ax.set_ylabel("Rank IC", color=NAVY); ax.tick_params(axis="y", colors=NAVY)
        ax_r.set_ylabel("Net Sharpe", color=TEAL)
        r_pad = max(0.003, (float(np.max(ra + rs)) - float(np.min(ra - rs))) * 0.45)
        s_pad = max(0.04, (float(np.max(sa + ss)) - float(np.min(sa - ss))) * 0.45)
        ax.set_ylim(float(np.min(ra - rs)) - r_pad, float(np.max(ra + rs)) + r_pad * 0.8)
        ax_r.set_ylim(float(np.min(sa - ss)) - s_pad, float(np.max(sa + ss)) + s_pad * 0.8)
        ax.grid(True, alpha=0.6)
        ax.legend(handles, labels, loc="lower center", frameon=True, framealpha=0.95)

    plot_sens(
        axes[0, 1], "b", [0.0, 0.15, 0.30, 0.50, 0.75, 1.0],
        ["Sens_lam_0.00", "Sens_lam_0.15", "Sens_lam_0.30", "Sens_lam_0.50", "Sens_lam_0.75", "NoCSBO"],
        None, "Semi-beta shrinkage $\\lambda$", "Prior weight $\\lambda$ ($0$=ridge, $1$=sym.)", adapt_tag="SPAR_Net",
    )
    plot_sens(
        axes[1, 0], "c", [5, 10, 15, 20, 25],
        ["EqualShortWin", "Sens_Dneg_10", "SPAR_Net", "Sens_Dneg_20", "Sens_Dneg_25"],
        15.0, "Downside lag depth $D_-$", "Downside window $D_-$ (days, $D_+=5$)",
    )
    plot_sens(
        axes[1, 1], "d", [0.0, 0.25, 0.50, 0.75, 1.0, 1.5],
        ["NoPanicIso", "Sens_btail_0.25", "SPAR_Net", "Sens_btail_0.75", "Sens_btail_1.00", "Sens_btail_1.50"],
        0.50, "Tail penalty weight $\\beta_{\\mathrm{tail}}$", "Panic variance weight $\\beta_{\\mathrm{tail}}$",
    )
    export_figure(fig, "fig7_generality_sensitivity")


def make_fig8(master: dict) -> None:
    cs = master["fig8_case_studies"]
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 86.0 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.922, top=0.88, bottom=0.21, wspace=0.38)
    days = np.array(cs["rel_days"], dtype=float)

    ep1 = cs["episode1_calm"]
    ax = axes[0]
    style_data_axis(ax, keep_right=True)
    add_panel_label(fig, ax, "a")
    src_ret = np.array(ep1["leader_cum_res_pct"], dtype=float)
    tgt_ret = np.array(ep1["peer_cum_res_pct"], dtype=float)
    g_sp1 = np.array(ep1["spar_gate_g_neg"], dtype=float)
    g_sy1 = np.array(ep1["sym_gate_w"], dtype=float)

    ax.axvspan(0.0, 8.0, color=LIGHT_TEAL, alpha=0.50, zorder=0)
    ax.plot(days, src_ret, color=NAVY, lw=1.8, marker="o", ms=2.8, label=f"Leader {cs['leader_code']} (%)")
    ax.plot(days, tgt_ret, color=AMBER, lw=1.9, marker="s", ms=2.8, label=f"Peer {cs['target_code']} (%)")
    ax.axvline(0, color="#555555", ls=":", lw=0.9); ax.axhline(0, color="#888888", lw=0.65)

    ax_g = ax.twinx()
    ax_g.spines["top"].set_visible(False)
    ax_g.plot(days, g_sp1, color=TEAL, lw=1.9, ls="--", label="SPARNet gate $g^-$")
    ax_g.plot(days, g_sy1, color=CRIMSON, lw=1.5, ls="-.", label="SPAR-Sym gate")
    g1_max = max(float(np.max(g_sp1)), float(np.max(g_sy1)), 0.4)
    ax_g.set_ylim(-g1_max * 0.55, g1_max * 1.25)
    ax_g.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax_g.set_ylabel("Gate weight", color=TEAL); ax_g.tick_params(axis="y", colors=TEAL)

    y1_lo = min(float(np.min(src_ret)), float(np.min(tgt_ret)), -4.0) * 1.48
    y1_hi = max(float(np.max(src_ret)), float(np.max(tgt_ret)), 1.5) * 1.35
    ax.set_title(f"Calm ({ep1['event_date']}): ${ep1['leader_shock_z']:.1f}\\sigma$ shock")
    ax.set_xlabel("Days from event $t_0$"); ax.set_ylabel("Cum. residual return (%)")
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(y1_lo, y1_hi); ax.grid(True, alpha=0.6)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax_g.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower center", ncol=2, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.25)

    ep2 = cs["episode2_panic"]
    ax = axes[1]
    style_data_axis(ax, keep_right=True)
    add_panel_label(fig, ax, "b")
    sym_c = np.array(ep2["sym_cum_res_pct"], dtype=float)
    csb_c = np.array(ep2["csbo_cum_res_pct"], dtype=float)
    g_sp2 = np.array(ep2["spar_gate_g_neg"], dtype=float)
    g_sy2 = np.array(ep2["sym_gate_w"], dtype=float)

    ax.axvspan(-0.4, 5.0, color=LIGHT_RED, alpha=0.48, zorder=0)
    ax.plot(days, sym_c, color=CRIMSON, lw=1.8, marker="^", ms=2.8, label=f"Sym. res. ({ep2['sym_res_t0_pct']:+.1f}%)")
    ax.plot(days, csb_c, color=NAVY, lw=1.9, marker="o", ms=2.8, label=f"CSBO res. ({ep2['csbo_res_t0_pct']:+.1f}%)")
    ax.axvline(0, color="#555555", ls=":", lw=0.9); ax.axhline(0, color="#888888", lw=0.65)

    ax_g2 = ax.twinx()
    ax_g2.spines["top"].set_visible(False)
    ax_g2.plot(days, g_sy2, color=CRIMSON, lw=1.6, ls="-.", label="SPAR-Sym gate")
    ax_g2.plot(days, g_sp2, color=TEAL, lw=2.0, ls="--", label="SPARNet $g^-$")
    g2_max = max(float(np.max(g_sp2)), float(np.max(g_sy2)), 0.4)
    ax_g2.set_ylim(-g2_max * 0.55, g2_max * 1.25)
    ax_g2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_g2.set_ylabel("Gate weight", color=TEAL); ax_g2.tick_params(axis="y", colors=TEAL)

    y2_lo = min(float(np.min(sym_c)), float(np.min(csb_c)), -3.0) * 1.98
    y2_hi = max(float(np.max(sym_c)), float(np.max(csb_c)), 1.5) * 1.35
    ax.set_title(f"Selloff ({ep2['event_date']}, $r_{{\\mathrm{{mkt}}}}={ep2['mkt_ret_pct']:+.1f}\\%$)")
    ax.set_xlabel("Days from selloff $t_0$"); ax.set_ylabel("Cum. residual return (%)")
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(y2_lo, y2_hi); ax.grid(True, alpha=0.6)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax_g2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower center", ncol=2, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.25)

    export_figure(fig, "fig8_case_study")


def main() -> None:
    master_path = os.path.join(RES_DIR, "sparnet_master_results.json")
    with open(master_path, "r", encoding="utf-8") as f:
        master = json.load(f)
    diag = master["diagnostics_and_table6"]

    make_fig1()
    make_fig2(diag)
    make_fig3()
    make_fig4()
    make_fig5(master)
    make_fig6(master)
    make_fig7(master)
    make_fig8(master)

    print("All 8 real-data figures rendered successfully!")


if __name__ == "__main__":
    main()
