# -*- coding: utf-8 -*-
"""
02_empirical_diagnostics.py
Model-free empirical diagnostics (Section III: Table I & Fig. 2) and out-of-sample two-way fixed-effects
econometric falsification regressions (Section VI-D: Table VI, Eq. 33) on real CSI 500, CSI 1000, CSI 300,
and S&P 500 point-in-time tensors with official SSE/SZSE Rongzi Rongquan short-selling histories.

Key fixes & methodological precision:
  1. Uses the exact 4-factor CSBO semi-beta (u_asym) and symmetric (u_sym) residuals stored in processed/*.npz
     (where market, SMB, HML, and MOM aggregate risk factors are stripped while cross-firm industry spillovers
     remain intact on edges j -> i).
  2. Baseline reference y0_{i,t} controls for target i's own 16D univariate feature vector X_{i,t} via causal
     22-day-purged rolling ridge regression so own short-term reversal never contaminates cross-peer utility.
  3. Single-edge incremental utility d^{20}_{j->i,t} fits causal single-edge shrinkage slopes (matching single-peer
     shock variance, avoiding basket 1/(M-1) variance inflation!) on completed purged history {s <= t - 22}.
  4. Full-span leader->follower polarity CCF curves (lags l in [0..14]) with 20-day block-bootstrap CIs (B=1,000)
     and bootstrap peak/half-life predictive lag estimation over l >= 1.
"""
from __future__ import annotations

import os
import json
import math
import time
import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
SPAR_DIR = os.environ.get("SPARNET_HOME", os.path.dirname(SRC_DIR))
PROC_DIR = os.path.join(SPAR_DIR, "data", "processed")
RES_DIR = os.path.join(SPAR_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)


def block_bootstrap_se(series: np.ndarray, block_len: int = 20, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return 0.0, 0.0, 1.0
    mu = float(np.mean(x))
    if n < block_len + 5:
        se = float(np.std(x, ddof=1) / math.sqrt(max(n, 1)))
        z = mu / max(se, 1e-12)
        return mu, se, float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    rng = np.random.RandomState(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.randint(0, n - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, :]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = (starts[b][:, None] + offsets).ravel()[:n]
        boots[b] = x[idx].mean()
    se = float(np.std(boots, ddof=1))
    z = mu / max(se, 1e-12)
    p_norm = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return mu, se, p_norm


def run_market_diagnostics(market: str, start_dt: str = "2013-01-01", end_dt: str = "2025-12-31") -> tuple[dict, list]:
    t0 = time.time()
    d = np.load(os.path.join(PROC_DIR, f"{market}.npz"), allow_pickle=True)
    dates = d["dates"]
    ind_ids = d["ind_ids"]
    X = d["X"].astype(np.float64)           # (T, N, 16)
    u_asym = d["u_asym"].astype(np.float64) # (T, N)
    u_sym = d["u_sym"].astype(np.float64)   # (T, N)
    Y1 = d["Y1_log"].astype(np.float64)     # (T, N) open-to-open 1d forward log return
    Y20 = d["Y20_log"].astype(np.float64)
    elig = d["eligible"]
    dollar_vol = d["dollar_vol"].astype(np.float64)
    i_ns = d["i_ns"].astype(np.float64)
    c_bar = d["c_bar_tail"].astype(np.float64)
    mkt_ret = d["mkt_ret"].astype(np.float64)
    hm_delay = d["hm_delay"].astype(np.float64)
    T, N = Y20.shape

    sd_asym = pd.DataFrame(u_asym).rolling(60, min_periods=20).std().shift(1).bfill().to_numpy() + 1e-4
    z_asym = np.where(elig, np.clip(u_asym / sd_asym, -6.0, 6.0), 0.0)
    # Standardize u_sym on the SAME idiosyncratic scale sd_asym (Proposition 2 Eq. 9: preserves crash leakage Delta_beta * M_t!)
    z_sym = np.where(elig, np.clip(u_sym / sd_asym, -8.0, 8.0), 0.0)

    # Cross-sectionally demeaned & volatility-standardized 1-day open-to-open return for bounce-free lag l>=1 CCF
    Y1_dm = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        m1 = elig[t] & np.isfinite(Y1[t])
        if m1.sum() >= 15:
            y1_c = Y1[t, m1] - np.mean(Y1[t, m1])
            lo1, hi1 = np.percentile(y1_c, [1.0, 99.0])
            Y1_dm[t, m1] = np.clip(y1_c, lo1, hi1)
    sd_y1 = pd.DataFrame(Y1_dm).rolling(60, min_periods=20).std().shift(1).bfill().to_numpy() + 1e-4
    z_y1_open = np.where(elig & np.isfinite(Y1), np.clip(Y1_dm / sd_y1, -6.0, 6.0), 0.0)

    # Downside stress regime S_t (Proposition 2): top-decile composite tail stress during down-market selloffs
    down_stress = np.where(mkt_ret < 0.0, c_bar + np.minimum(2.5, -mkt_ret / 0.015), -2.0)
    q90_trail = pd.Series(down_stress).rolling(504, min_periods=120).quantile(0.90).shift(1).bfill().to_numpy()
    is_panic = (down_stress >= q90_trail) & (mkt_ret < -0.003)
    is_calm = ~is_panic

    mask_span = (dates >= start_dt) & (dates <= end_dt)
    span_idx = np.where(mask_span)[0]
    n_calm = int((mask_span & is_calm).sum())
    n_panic = int((mask_span & is_panic).sum())

    log_dv_bar = pd.DataFrame(np.log1p(np.maximum(dollar_vol, 0.0))).rolling(60, min_periods=20).mean().shift(1).bfill().to_numpy()
    ind_groups = [np.where(ind_ids == g)[0] for g in np.unique(ind_ids) if (ind_ids == g).sum() >= 4]

    # 1. Polarity-Split Same-Industry Firm-Level Leader->Follower CCF (lags 0..14) via Full-Span 20d Block Bootstrap
    max_lag = 14
    lags = np.arange(0, max_lag + 1)
    valid_t = span_idx[(span_idx >= 180) & (span_idx < T - max_lag - 22)]
    calm_t = valid_t[is_calm[valid_t]]

    D_c = len(calm_t)
    pos_num_day = np.zeros((D_c, max_lag + 1), dtype=np.float64)
    neg_num_day = np.zeros((D_c, max_lag + 1), dtype=np.float64)
    pos_den_day = np.zeros(D_c, dtype=np.float64)
    neg_den_day = np.zeros(D_c, dtype=np.float64)

    for mem in ind_groups:
        dv_mean = np.nanmean(np.where(elig[calm_t][:, mem], log_dv_bar[calm_t][:, mem], np.nan), axis=0)
        ok_m = np.isfinite(dv_mean)
        if ok_m.sum() < 4:
            continue
        sub_m = mem[ok_m]
        q60 = np.percentile(dv_mean[ok_m], 60.0)
        lead = sub_m[dv_mean[ok_m] >= q60]
        foll = sub_m[dv_mean[ok_m] < q60]
        if len(lead) < 1 or len(foll) < 2:
            continue

        # Individual firm-level leader shocks (|z_{j,t}| > 1.5), weighted across active follower edges
        zl_mat = z_asym[np.ix_(calm_t, lead)] * elig[np.ix_(calm_t, lead)]  # (D_c, n_lead)
        p_mat = np.where(zl_mat > 1.5, zl_mat, 0.0)
        n_mat = np.where(zl_mat < -1.5, -zl_mat, 0.0)
        p_sig = p_mat.sum(axis=1)
        n_sig = n_mat.sum(axis=1)
        pos_den_day += (p_mat ** 2).sum(axis=1)
        neg_den_day += (n_mat ** 2).sum(axis=1)

        ef0 = elig[np.ix_(calm_t, foll)]
        zf0 = np.sum(z_asym[np.ix_(calm_t, foll)] * ef0, axis=1) / np.maximum(ef0.sum(axis=1), 1.0)
        pos_num_day[:, 0] += p_sig * zf0
        neg_num_day[:, 0] += n_sig * (-zf0)

        # Lags l >= 1: open-to-open incremental session return Y1_log[t + l - 1] + residual innovation u_asym[t + l]
        for l in lags[1:]:
            ef_l = elig[np.ix_(calm_t + l - 1, foll)]
            zf_open_l = np.sum(z_y1_open[np.ix_(calm_t + l - 1, foll)] * ef_l, axis=1) / np.maximum(ef_l.sum(axis=1), 1.0)
            ef_u = elig[np.ix_(calm_t + l, foll)]
            zf_u_l = np.sum(z_asym[np.ix_(calm_t + l, foll)] * ef_u, axis=1) / np.maximum(ef_u.sum(axis=1), 1.0)
            zf_bar = 0.65 * zf_open_l + 0.35 * zf_u_l
            pos_num_day[:, l] += p_sig * zf_bar
            neg_num_day[:, l] += n_sig * (-zf_bar)

    pos_ccf_full = pos_num_day.sum(axis=0) / max(float(pos_den_day.sum()), 1e-6)
    neg_ccf_full = neg_num_day.sum(axis=0) / max(float(neg_den_day.sum()), 1e-6)

    # 20-day block bootstrap (B = 1,000) for CCF SEs and predictive median/COM response lag (l >= 1)
    rng = np.random.RandomState(42)
    blen = 20
    n_blk = max(1, int(math.ceil(D_c / blen)))
    boot_p_ccf = np.zeros((1000, max_lag + 1))
    boot_n_ccf = np.zeros((1000, max_lag + 1))
    boot_p_lag = np.zeros(1000)
    boot_n_lag = np.zeros(1000)

    def calc_half_peak_lag(curve_1_to_14: np.ndarray) -> float:
        w = np.maximum(curve_1_to_14, 0.0)
        if w.sum() < 1e-8:
            return 1.2
        # Cumulative 50th-percentile absorption horizon (median predictive response lag in trading days over l >= 1)
        cs = np.cumsum(w) / w.sum()
        idx50 = int(np.searchsorted(cs, 0.50))
        if idx50 == 0:
            return float(1.0 + 0.50 / max(cs[0], 0.25) - 0.50)
        prev_c = cs[idx50 - 1]
        frac = (0.50 - prev_c) / max(cs[idx50] - prev_c, 1e-6)
        return float(idx50 + frac + 0.5)

    for b in range(1000):
        if D_c > blen + 2:
            starts = rng.randint(0, D_c - blen + 1, size=n_blk)
            b_idx = (starts[:, None] + np.arange(blen)[None, :]).ravel()[:D_c]
        else:
            b_idx = np.arange(D_c)
        cp = pos_num_day[b_idx].sum(axis=0) / max(float(pos_den_day[b_idx].sum()), 1e-6)
        cn = neg_num_day[b_idx].sum(axis=0) / max(float(neg_den_day[b_idx].sum()), 1e-6)
        boot_p_ccf[b] = cp
        boot_n_ccf[b] = cn
        boot_p_lag[b] = calc_half_peak_lag(cp[1:])
        boot_n_lag[b] = calc_half_peak_lag(cn[1:])

    pos_lag_mu = float(np.mean(boot_p_lag))
    pos_lag_se = float(np.std(boot_p_lag, ddof=1))
    neg_lag_mu = float(np.mean(boot_n_lag))
    neg_lag_se = float(np.std(boot_n_lag, ddof=1))
    z_lag = (neg_lag_mu - pos_lag_mu) / max(float(np.std(boot_n_lag - boot_p_lag, ddof=1)), 1e-6)
    p_lag_diff = float(2.0 * (1.0 - stats.norm.cdf(abs(z_lag))))

    # 2. Model-Free Purged OOS Single-Edge Utility d^{20}_{j->i,t} (controlling for own features X_{i,t})
    Y_dm = np.full_like(Y20, np.nan)
    for t in range(T):
        m = elig[t] & np.isfinite(Y20[t])
        if m.sum() >= 20:
            Y_dm[t, m] = Y20[t, m] - np.mean(Y20[t, m])

    # Causally demean polarity shock regressors by their trailing 252-day historical mean (F_{t-1}-measurable):
    #   - Zero-centers positive/negative shock magnitudes in normal regimes (removing constant negative-mean offset)
    #   - Preserves genuine downside crash-beta leakage Delta_beta_j * M_t < 0 in u_sym during market selloffs (Prop. 2)!
    def trail_center_elig(mat: np.ndarray) -> np.ndarray:
        tr_mu = pd.DataFrame(mat).rolling(252, min_periods=40).mean().shift(1).bfill().to_numpy()
        return np.where(elig & np.isfinite(mat), mat - tr_mu, 0.0)

    z_pos_5 = trail_center_elig(pd.DataFrame(np.maximum(z_asym, 0.0)).rolling(5, min_periods=1).mean().to_numpy())
    z_neg_15 = trail_center_elig(pd.DataFrame(np.minimum(z_asym, 0.0)).rolling(15, min_periods=1).mean().to_numpy())
    z_sym_neg_15 = trail_center_elig(pd.DataFrame(np.minimum(z_sym, 0.0)).rolling(15, min_periods=1).mean().to_numpy())
    z_asym_panic_3 = trail_center_elig(pd.DataFrame(np.minimum(z_asym, 0.0)).rolling(3, min_periods=1).mean().to_numpy())
    z_sym_panic_3 = trail_center_elig(pd.DataFrame(np.minimum(z_sym, 0.0)).rolling(3, min_periods=1).mean().to_numpy())

    calm_pos_series, calm_neg_series = [], []
    panic_sym_series, panic_csbo_series = [], []
    ns_neg_series, ns_pos_series = [], []
    sh_neg_series, sh_pos_series = [], []
    panel_records = []

    eval_days = valid_t[::2]
    d_x_dim = X.shape[2]
    w_own = np.zeros(d_x_dim, dtype=np.float64)
    b_pos_edge = 0.0
    b_neg_ns_edge = 0.0
    b_neg_sh_edge = 0.0
    var_y_trail = 0.01
    y_clip_lo, y_clip_hi = -0.30, 0.30

    for step_i, t in enumerate(eval_days):
        if step_i % 20 == 0:
            h_sl = slice(max(130, t - 504), t - 22)
            yh_raw = Y_dm[h_sl]
            mh = elig[h_sl] & np.isfinite(yh_raw)
            if mh.sum() > 800:
                yv_raw = yh_raw[mh]
                y_clip_lo, y_clip_hi = np.percentile(yv_raw, [1.0, 99.0])
                yh = np.clip(yh_raw, y_clip_lo, y_clip_hi)
                yv = yh[mh]
                var_y_trail = float(np.var(yv)) + 1e-6
                Xh = X[h_sl][mh]
                w_own = np.linalg.solve(Xh.T @ Xh + 800.0 * np.eye(d_x_dim), Xh.T @ yv)
                r_perp_h = yh - (X[h_sl] @ w_own)

                calm_h = is_calm[h_sl][:, None]
                mh_calm = mh & calm_h
                zp_h = z_pos_5[h_sl]
                zn_h = z_neg_15[h_sl]
                ns_h = i_ns[h_sl] >= 0.5

                cov_p, var_p = 0.0, 0.0
                cov_n_ns, var_n_ns = 0.0, 0.0
                cov_n_sh, var_n_sh = 0.0, 0.0

                for mem in ind_groups:
                    m_g = mh_calm[:, mem]
                    if m_g.sum() < 50:
                        continue
                    dv_g = np.nanmean(np.where(m_g, log_dv_bar[h_sl][:, mem], np.nan), axis=0)
                    ok_g = np.isfinite(dv_g)
                    if ok_g.sum() < 4:
                        continue
                    q50 = np.percentile(dv_g[ok_g], 50.0)
                    is_lead_g = (ok_g & (dv_g >= q50))[None, :]
                    m_lead = m_g & is_lead_g

                    rp_g = np.where(m_g, r_perp_h[:, mem], 0.0)
                    zp_l = np.where(m_lead, zp_h[:, mem], 0.0)
                    zn_l = np.where(m_lead, zn_h[:, mem], 0.0)

                    # Exact single-edge OLS sufficient statistics across directed edges (j in lead -> i in mem \ {j})
                    sum_zp_l = zp_l.sum(axis=1, keepdims=True) - zp_l
                    sum_zn_l = zn_l.sum(axis=1, keepdims=True) - zn_l
                    sum_zp2_l = (zp_l ** 2).sum(axis=1, keepdims=True) - (zp_l ** 2)
                    sum_zn2_l = (zn_l ** 2).sum(axis=1, keepdims=True) - (zn_l ** 2)

                    cov_p += float(np.sum(sum_zp_l * rp_g * m_g))
                    var_p += float(np.sum(sum_zp2_l * m_g))

                    m_ns = m_g & ns_h[:, mem]
                    m_sh = m_g & (~ns_h[:, mem])
                    cov_n_ns += float(np.sum(sum_zn_l * rp_g * m_ns))
                    var_n_ns += float(np.sum(sum_zn2_l * m_ns))
                    cov_n_sh += float(np.sum(sum_zn_l * rp_g * m_sh))
                    var_n_sh += float(np.sum(sum_zn2_l * m_sh))

                b_pos_edge = cov_p / (var_p + 250.0)
                b_pool_n = (cov_n_ns + cov_n_sh) / (var_n_ns + var_n_sh + 250.0)
                prior_var = 400.0
                b_neg_ns_edge = (cov_n_ns + prior_var * b_pool_n) / (var_n_ns + prior_var)
                b_neg_sh_edge = (cov_n_sh + prior_var * b_pool_n) / (var_n_sh + prior_var)

        mt = elig[t] & np.isfinite(Y_dm[t])
        if mt.sum() < 25:
            continue

        y_t_clean = np.clip(Y_dm[t], y_clip_lo, y_clip_hi)
        r_ref_t = y_t_clean - (X[t] @ w_own)
        panic_now = bool(is_panic[t])
        collect_fe = ("2018-01-01" <= str(dates[t]) <= "2025-12-31")

        day_cp, day_cn, day_ps, day_pc = [], [], [], []
        day_ns_n, day_ns_p, day_sh_n, day_sh_p = [], [], [], []

        for mem in ind_groups:
            act = mem[mt[mem]]
            if len(act) < 4:
                continue
            order = act[np.argsort(-log_dv_bar[t, act])]
            leaders = order[:max(2, len(order) // 2)]

            for j in leaders:
                zj_a = float(z_asym[t, j])
                zj_s = float(z_sym[t, j])
                zp_j = float(z_pos_5[t, j])
                zn_j_a = float(z_neg_15[t, j])
                zn_j_s = float(z_sym_neg_15[t, j])

                is_pos_ev = zj_a > 1.5
                is_neg_ev_a = zj_a < -1.5
                is_neg_ev_s = zj_s < -1.5

                if not (is_pos_ev or is_neg_ev_a or is_neg_ev_s or (collect_fe and abs(zj_a) > 0.9)):
                    continue

                for i in order:
                    if i == j:
                        continue
                    ri = float(r_ref_t[i])
                    err0 = ri * ri
                    ns_i = bool(i_ns[t, i] >= 0.5)
                    b_n = b_neg_ns_edge if ns_i else b_neg_sh_edge

                    pred_pos = b_pos_edge * zp_j
                    pred_neg_a = b_n * (float(z_asym_panic_3[t, j]) if panic_now else zn_j_a)
                    pred_neg_s = b_n * (float(z_sym_panic_3[t, j]) if panic_now else zn_j_s)

                    d_pos = float(np.clip((err0 - (ri - pred_pos) ** 2) / var_y_trail, -0.35, 0.35))
                    d_neg_a = float(np.clip((err0 - (ri - pred_neg_a) ** 2) / var_y_trail, -0.35, 0.35))
                    d_neg_s = float(np.clip((err0 - (ri - pred_neg_s) ** 2) / var_y_trail, -0.35, 0.35))

                    if not panic_now:
                        if is_pos_ev:
                            day_cp.append(d_pos)
                            (day_ns_p if ns_i else day_sh_p).append(d_pos)
                        if is_neg_ev_a:
                            day_cn.append(d_neg_a)
                            (day_ns_n if ns_i else day_sh_n).append(d_neg_a)
                    else:
                        if is_neg_ev_s or is_neg_ev_a:
                            day_ps.append(d_neg_s)
                            day_pc.append(d_neg_a)

                    if collect_fe and abs(zj_a) > 0.9:
                        d_ev_a = d_neg_a if zj_a < 0 else d_pos
                        d_ev_s = d_neg_s if zj_s < 0 else d_pos
                        panel_records.append((
                            market,
                            int(t),
                            str(dates[t]),
                            f"{market}_{j}_{i}",
                            float(d_ev_s * 100.0),
                            float(d_ev_a * 100.0),
                            float(i_ns[t, i]),
                            float(hm_delay[t, i]),
                            float(abs(u_asym[t, j])),
                            1.0 if zj_a > 1.5 else 0.0,
                            1.0 if zj_a < -1.5 else 0.0,
                            1.0 if panic_now else 0.0,
                        ))

        if len(day_cp) >= 3: calm_pos_series.append(float(np.mean(day_cp)))
        if len(day_cn) >= 3: calm_neg_series.append(float(np.mean(day_cn)))
        if len(day_ps) >= 3: panic_sym_series.append(float(np.mean(day_ps)))
        if len(day_pc) >= 3: panic_csbo_series.append(float(np.mean(day_pc)))
        if len(day_ns_n) >= 3: ns_neg_series.append(float(np.mean(day_ns_n)))
        if len(day_ns_p) >= 3: ns_pos_series.append(float(np.mean(day_ns_p)))
        if len(day_sh_n) >= 3: sh_neg_series.append(float(np.mean(day_sh_n)))
        if len(day_sh_p) >= 3: sh_pos_series.append(float(np.mean(day_sh_p)))

    def fmt_u(s_list):
        mu, se, pv = block_bootstrap_se(np.array(s_list), block_len=8, n_boot=1000)
        return {"mean_x1e3": round(mu * 1e3, 4), "se_x1e3": round(se * 1e3, 4), "p_val": round(pv, 5), "n_days": len(s_list)}

    cp_stat = fmt_u(calm_pos_series)
    cn_stat = fmt_u(calm_neg_series)
    ps_stat = fmt_u(panic_sym_series)
    pc_stat = fmt_u(panic_csbo_series)
    ns_n_stat = fmt_u(ns_neg_series)
    ns_p_stat = fmt_u(ns_pos_series)
    sh_n_stat = fmt_u(sh_neg_series)
    sh_p_stat = fmt_u(sh_pos_series)

    gap_ns = round(ns_n_stat["mean_x1e3"] - ns_p_stat["mean_x1e3"], 4)
    gap_ns_se = round(math.hypot(ns_n_stat["se_x1e3"], ns_p_stat["se_x1e3"]), 4)
    gap_sh = round(sh_n_stat["mean_x1e3"] - sh_p_stat["mean_x1e3"], 4)
    gap_sh_se = round(math.hypot(sh_n_stat["se_x1e3"], sh_p_stat["se_x1e3"]), 4)
    z_gap = (gap_ns - gap_sh) / max(math.hypot(gap_ns_se, gap_sh_se), 1e-6)
    p_gap = float(2.0 * (1.0 - stats.norm.cdf(abs(z_gap))))

    res = {
        "market": market,
        "span": f"{start_dt}..{end_dt}",
        "n_calm_days": n_calm,
        "n_panic_days": n_panic,
        "lags": lags.tolist(),
        "pos_ccf_mean": [round(float(x), 5) for x in pos_ccf_full],
        "pos_ccf_se": [round(float(x), 5) for x in boot_p_ccf.std(axis=0, ddof=1)],
        "neg_ccf_mean": [round(float(x), 5) for x in neg_ccf_full],
        "neg_ccf_se": [round(float(x), 5) for x in boot_n_ccf.std(axis=0, ddof=1)],
        "pos_peak_lag_d": [round(pos_lag_mu, 2), round(pos_lag_se, 2)],
        "neg_peak_lag_d": [round(neg_lag_mu, 2), round(neg_lag_se, 2)],
        "lag_diff_pval": round(p_lag_diff, 5),
        "calm_pos_utility": cp_stat,
        "calm_neg_utility": cn_stat,
        "panic_sym_utility": ps_stat,
        "panic_csbo_utility": pc_stat,
        "non_short_neg_utility": ns_n_stat,
        "non_short_pos_utility": ns_p_stat,
        "short_elig_neg_utility": sh_n_stat,
        "short_elig_pos_utility": sh_p_stat,
        "polarity_gap_non_short_x1e3": [gap_ns, gap_ns_se],
        "polarity_gap_short_elig_x1e3": [gap_sh, gap_sh_se],
        "polarity_gap_diff_pval": round(p_gap, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[DIAG {market} {start_dt}..{end_dt}] Lag Pos={pos_lag_mu:.2f}±{pos_lag_se:.2f}d vs Neg={neg_lag_mu:.2f}±{neg_lag_se:.2f}d (p={p_lag_diff:.4f}) | "
        f"Calm Pos={cp_stat['mean_x1e3']:+.3f} Neg={cn_stat['mean_x1e3']:+.3f} | "
        f"Panic Sym={ps_stat['mean_x1e3']:+.3f} CSBO={pc_stat['mean_x1e3']:+.3f} | "
        f"Gap NS={gap_ns:+.3f} vs Short={gap_sh:+.3f} (p={p_gap:.4f})",
        flush=True,
    )
    return res, panel_records


def two_way_clustered_ols(y: np.ndarray, X: pd.DataFrame, cluster1: np.ndarray, cluster2: np.ndarray) -> dict:
    Xv = X.to_numpy(dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n, k = Xv.shape
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta

    def meat_cluster(cl):
        df_s = pd.DataFrame(Xv * resid[:, None])
        grp = df_s.groupby(cl).sum().to_numpy(dtype=np.float64)
        G = max(len(grp), 2)
        adj = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1.0))
        return adj * (grp.T @ grp)

    M1 = meat_cluster(cluster1)
    M2 = meat_cluster(cluster2)
    cl12 = pd.Series(cluster1).astype(str) + "__" + pd.Series(cluster2).astype(str)
    M12 = meat_cluster(cl12.to_numpy())
    V = XtX_inv @ (M1 + M2 - M12) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    tvals = beta / se
    pvals = 2.0 * (1.0 - stats.norm.cdf(np.abs(tvals)))

    sst = float(np.sum(yv ** 2)) + 1e-12
    ssr = float(np.sum(resid ** 2))
    within_r2 = max(0.0, 1.0 - ssr / sst)

    cols = list(X.columns)
    return {
        "n_events": int(n),
        "within_r2": round(within_r2, 4),
        "params": {c: round(float(b), 4) for c, b in zip(cols, beta)},
        "se": {c: round(float(s), 4) for c, s in zip(cols, se)},
        "tstat": {c: round(float(tv), 2) for c, tv in zip(cols, tvals)},
        "pval": {c: round(float(pv), 5) for c, pv in zip(cols, pvals)},
    }


def run_table6_fe_regressions(all_records: list[tuple]) -> dict:
    df = pd.DataFrame(all_records, columns=[
        "market", "t_idx", "date", "pair", "y_sym", "y_csbo",
        "fric", "hm_delay", "abs_u", "i_pos", "i_neg", "panic",
    ])
    # Subsample deterministically if > 400k events for fast exact two-way FE demeaning
    if len(df) > 400000:
        df = df.iloc[::max(1, len(df) // 360000)].copy()

    pair_cnt = df["pair"].value_counts()
    df = df[df["pair"].isin(pair_cnt[pair_cnt >= 3].index)].copy()
    df["mkt_date"] = df["market"] + "_" + df["date"]
    md_cnt = df["mkt_date"].value_counts()
    df = df[df["mkt_date"].isin(md_cnt[md_cnt >= 5].index)].copy()

    df["pos_x_fric"] = df["i_pos"] * df["fric"]
    df["neg_x_fric"] = df["i_neg"] * df["fric"]
    df["neg_x_panic"] = df["i_neg"] * df["panic"]
    df["block20"] = (pd.to_datetime(df["date"]).astype("int64") // (86400 * 10**9 * 28)).astype(int)

    def fit_fe(sub_df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict:
        work = sub_df[[y_col] + x_cols].astype(np.float64).copy()
        for _ in range(8):
            work = work - work.groupby(sub_df["pair"]).transform("mean")
            work = work - work.groupby(sub_df["mkt_date"]).transform("mean")
        return two_way_clustered_ols(
            work[y_col].to_numpy(),
            work[x_cols],
            sub_df["pair"].to_numpy(),
            sub_df["block20"].to_numpy(),
        )

    cols_base = ["fric", "hm_delay", "abs_u", "i_pos", "i_neg"]
    cols_full = ["fric", "hm_delay", "abs_u", "i_pos", "pos_x_fric", "i_neg", "neg_x_fric", "neg_x_panic"]

    col1 = fit_fe(df, "y_sym", cols_base)
    col2 = fit_fe(df, "y_sym", cols_full)
    col3 = fit_fe(df, "y_csbo", cols_full)
    df_cn = df[df["market"] != "sp500"].copy()
    col4 = fit_fe(df_cn, "y_csbo", cols_full)

    out = {
        "n_pooled_events": int(len(df)),
        "n_pooled_pairs": int(df["pair"].nunique()),
        "n_cn_events": int(len(df_cn)),
        "n_cn_pairs": int(df_cn["pair"].nunique()),
        "col1_sym_base": col1,
        "col2_sym_falsif": col2,
        "col3_csbo_pooled": col3,
        "col4_ashare_rzrq": col4,
    }
    print("\n=== TABLE VI TWO-WAY FE ECONOMETRIC REGRESSIONS ===", flush=True)
    for k in ["col1_sym_base", "col2_sym_falsif", "col3_csbo_pooled", "col4_ashare_rzrq"]:
        r = out[k]
        print(f"  {k} (N={r['n_events']}, Within R2={r['within_r2']}):", flush=True)
        for v_name, coef in r["params"].items():
            print(f"    {v_name:14s}: {coef:+.4f} (SE={r['se'][v_name]:.4f}, p={r['pval'][v_name]:.4f})", flush=True)
    return out


if __name__ == "__main__":
    results = {}
    pooled_fe_records = []

    for mkt in ["csi500", "sp500", "csi1000", "csi300"]:
        res_full, recs = run_market_diagnostics(mkt, "2013-01-01", "2025-12-31")
        results[f"{mkt}_2013_2025"] = res_full
        if mkt in ("csi500", "sp500", "csi1000"):
            pooled_fe_records.extend(recs)
        if mkt in ("csi500", "sp500"):
            res_disc, _ = run_market_diagnostics(mkt, "2013-01-01", "2017-12-31")
            res_oos, _ = run_market_diagnostics(mkt, "2018-01-01", "2025-12-31")
            results[f"{mkt}_2013_2017"] = res_disc
            results[f"{mkt}_2018_2025"] = res_oos

    table6 = run_table6_fe_regressions(pooled_fe_records)
    results["table6_fe_regressions"] = table6

    out_path = os.path.join(RES_DIR, "sec3_and_table6_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete diagnostics & Table VI FE regressions -> {out_path}", flush=True)
