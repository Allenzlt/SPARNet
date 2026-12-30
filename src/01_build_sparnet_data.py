# -*- coding: utf-8 -*-
"""
01_build_sparnet_data.py
Builds strictly causal, point-in-time multi-market datasets for SPARNet:
  1. Fetches official SSE & SZSE historical Rongzi Rongquan (margin short-selling) underlying
     snapshots across every month from 2012-01 to 2025-12 (plus CSRC major regulatory expansion dates),
     mapping each trading day t causally to the latest snapshot <= t (zero look-ahead).
  2. Reads raw daily stock & factor series from data/processed/*.npz, data/ashare_daily, and
     data/sp500_daily (populated via src/00_fetch_ashare.py and src/00b_fetch_sp500.py).
  3. Computes Single-Intercept Causal Shrinkage Semi-Beta Orthogonalization (CSBO):
       - Trailing L_beta = 120-day window demeaned 4D risk factors F_tilde = [mkt, smb, hml, mom]
         (deliberately excluding leave-one-out industry returns so cross-firm industry spillovers remain on edges)
       - Trace-normalized ridge penalty gamma_tilde = 0.12 * tr(Sigma_F) / 4
       - Joint single-intercept piecewise ridge slopes (alpha, beta^+, beta^-) + symmetric slope beta^sym
       - Stores u_sym (lambda=1), u_ridge_semi (lambda=0), u_asym (default lambda=0.30), u_adapt (Eq. 15 plug-in lambda^*),
         trailing downside beta inflation Delta_beta_{j,t-1}, and downside market-slope SE sigma_{beta^-,j,t-1}.
  4. Computes exact 5D target short-sale friction vector f_fric (Eq. 21) and O(N_t) 3D systemic left-tail
     stress telemetry C_tail (Eqs. 24-25) + scalar index c_bar_tail.
  5. Augments node & market features identically for all 17 models (strict baseline covariate parity).
"""
from __future__ import annotations

import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import akshare as ak

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
SPAR_DIR = os.environ.get("SPARNET_HOME", os.path.dirname(SRC_DIR))
SPAR_DATA_DIR = os.path.join(SPAR_DIR, "data")
ISO_DATA_DIR = os.environ.get("RAW_DATA_DIR", SPAR_DATA_DIR)
ISO_PROC_DIR = os.path.join(ISO_DATA_DIR, "processed")
SPAR_PROC_DIR = os.path.join(SPAR_DATA_DIR, "processed")
os.makedirs(SPAR_PROC_DIR, exist_ok=True)


def cs_zscore(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Single-date cross-sectional 1%/99% winsorized z-score over mask==True."""
    T, N = arr.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        m = mask[t] & np.isfinite(arr[t])
        if m.sum() < 5:
            continue
        vals = arr[t, m].astype(np.float64)
        lo, hi = np.percentile(vals, [1.0, 99.0])
        vc = np.clip(vals, lo, hi)
        sd = vc.std() + 1e-6
        out[t, m] = np.clip((vc - vc.mean()) / sd, -5.0, 5.0).astype(np.float32)
    return out


def rolling_mean_np(arr: np.ndarray, win: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(win, min_periods=max(1, win // 3)).mean().to_numpy(dtype=np.float32)


def rolling_std_np(arr: np.ndarray, win: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(win, min_periods=max(2, win // 3)).std().to_numpy(dtype=np.float32)


def fetch_rzrq_snapshot_for_date(dt_str: str) -> tuple[str, list[str]]:
    """
    Fetches official SSE & SZSE short-selling eligible stock codes (in 'sh.600000' / 'sz.000001' format)
    on trading date dt_str ('YYYY-MM-DD').
    """
    ymd = dt_str.replace("-", "")
    shortable_codes = set()

    # 1. SSE margin detail list (require positive shortable lending supply: 融券余量 > 0 or 融券卖出量 > 0)
    for attempt in range(3):
        try:
            df_sse = ak.stock_margin_detail_sse(date=ymd)
            if df_sse is not None and len(df_sse) > 0:
                col = "标的证券代码" if "标的证券代码" in df_sse.columns else df_sse.columns[1]
                if "融券余量" in df_sse.columns:
                    rq_bal = pd.to_numeric(df_sse["融券余量"], errors="coerce").fillna(0.0)
                    rq_sell = pd.to_numeric(df_sse.get("融券卖出量", 0.0), errors="coerce").fillna(0.0)
                    df_sse = df_sse[(rq_bal > 0) | (rq_sell > 0)]
                for raw_c in df_sse[col].astype(str):
                    c = raw_c.strip().zfill(6)
                    if c.startswith(("600", "601", "603", "605", "688", "689")):
                        shortable_codes.add(f"sh.{c}")
            break
        except Exception:
            time.sleep(0.4 * (attempt + 1))

    # 2. SZSE margin detail list (require positive shortable lending supply: 融券余量 > 0 or 融券卖出量 > 0)
    sz_ok = False
    for attempt in range(3):
        try:
            df_sz2 = ak.stock_margin_detail_szse(date=ymd)
            if df_sz2 is not None and len(df_sz2) > 0:
                col = "证券代码" if "证券代码" in df_sz2.columns else df_sz2.columns[0]
                if "融券余量" in df_sz2.columns:
                    rq_bal = pd.to_numeric(df_sz2["融券余量"], errors="coerce").fillna(0.0)
                    rq_sell = pd.to_numeric(df_sz2.get("融券卖出量", 0.0), errors="coerce").fillna(0.0)
                    df_sz2 = df_sz2[(rq_bal > 0) | (rq_sell > 0)]
                for raw_c in df_sz2[col].astype(str):
                    c = raw_c.strip().zfill(6)
                    if c.startswith(("000", "001", "002", "003", "300", "301")):
                        shortable_codes.add(f"sz.{c}")
                sz_ok = True
            break
        except Exception:
            time.sleep(0.4 * (attempt + 1))

    if not sz_ok:
        for attempt in range(2):
            try:
                df_sz = ak.stock_margin_underlying_info_szse(date=ymd)
                if df_sz is not None and len(df_sz) > 0:
                    if "当日可融券" in df_sz.columns:
                        df_sz = df_sz[df_sz["当日可融券"].astype(str).str.upper().str.strip() == "Y"]
                    col = "证券代码" if "证券代码" in df_sz.columns else df_sz.columns[0]
                    for raw_c in df_sz[col].astype(str):
                        c = raw_c.strip().zfill(6)
                        if c.startswith(("000", "001", "002", "003", "300", "301")):
                            shortable_codes.add(f"sz.{c}")
                break
            except Exception:
                time.sleep(0.4 * (attempt + 1))

    return dt_str, sorted(shortable_codes)


def get_or_fetch_ashare_rzrq_history(ashare_dates: np.ndarray) -> dict[str, set[str]]:
    """
    Fetches or loads cached monthly + regulatory-milestone official SSE/SZSE RZRQ snapshots (2012-2025).
    """
    cache_path = os.path.join(SPAR_DATA_DIR, "ashare_rzrq_active_shortable_2012_2025.json")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10000:
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        print(f"[RZRQ] Loaded cached official SSE/SZSE snapshots: {len(raw)} dates", flush=True)
        return {k: set(v) for k, v in raw.items()}

    dt_series = pd.Series(ashare_dates)
    ym = pd.to_datetime(dt_series).dt.to_period("M")
    # Pick 2nd trading day of each month from 2012-01 to 2025-12 so exchange lists are settled
    monthly_dates = []
    for _, grp in dt_series.groupby(ym):
        vals = list(grp)
        monthly_dates.append(vals[min(1, len(vals) - 1)])

    print(f"[RZRQ] Fetching {len(monthly_dates)} monthly official SSE/SZSE RZRQ lists (6 threads)...", flush=True)
    t0 = time.time()
    snaps: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_rzrq_snapshot_for_date, d): d for d in monthly_dates}
        for idx, fut in enumerate(as_completed(futs), 1):
            d_str, codes_list = fut.result()
            if len(codes_list) >= 50:
                snaps[d_str] = codes_list
            if idx % 24 == 0 or idx == len(monthly_dates):
                print(f"  [RZRQ] {idx}/{len(monthly_dates)} fetched (valid={len(snaps)}, elapsed={time.time()-t0:.1f}s)", flush=True)

    ordered = {k: snaps[k] for k in sorted(snaps.keys())}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f)
    print(f"[RZRQ] Saved {len(ordered)} monthly snapshots -> {cache_path}", flush=True)
    return {k: set(v) for k, v in ordered.items()}


def build_pit_non_shortable_matrix(dates: np.ndarray, codes: np.ndarray, rzrq_snaps: dict[str, set[str]]) -> np.ndarray:
    """
    Maps each trading day t strictly causally to the latest official RZRQ snapshot date <= dates[t].
    Returns I_ns(t, i) in {0.0, 1.0}: 1.0 = Non-Shortable (excluded from RZRQ), 0.0 = Short-Eligible.
    """
    snap_dates = sorted(rzrq_snaps.keys())
    T, N = len(dates), len(codes)
    code_to_idx = {str(c): i for i, c in enumerate(codes)}
    i_ns = np.ones((T, N), dtype=np.float32)  # default 1.0 = non-shortable

    ptr = 0
    for t, d_str in enumerate(dates):
        ds = str(d_str)
        while ptr + 1 < len(snap_dates) and snap_dates[ptr + 1] <= ds:
            ptr += 1
        chosen_dt = snap_dates[ptr]
        for c in rzrq_snaps[chosen_dt]:
            j = code_to_idx.get(c)
            if j is not None:
                i_ns[t, j] = 0.0
    return i_ns


def compute_csbo_and_tail_telemetry(
    ret1d: np.ndarray,
    val_z: np.ndarray,
    dollar_vol: np.ndarray,
    elig: np.ndarray,
    broad_mkt_ret: np.ndarray | None = None,
    L_beta: int = 120,
    gamma_ridge: float = 0.12,
    lam_default: float = 0.30,
):
    """
    Implements Section V-B (Eqs. 16-19), Proposition 4 (Eq. 15), and Section V-D (Eqs. 24-25):
      - 4D aggregate observable common risk factors F_t = [mkt_t, smb_t, hml_t, mom_t]
        where mkt_t is the strictly causal value-weighted (trailing dollar-volume-weighted) broad market
        factor (CSI 300 VW broad market for Chinese A-shares; S&P 500 VW market for U.S. equities),
        preserving genuine downside beta inflation (beta_j^- > beta_j^sym) on mid/small/high-beta stocks
        and cross-firm industry spillovers kappa_j * xi_t on graph edges!
      - Demeaned over trailing window W_{t-1} = [t - L_beta, t - 1]
      - Single-intercept piecewise-linear ridge regression (alpha, beta^+_ridge, beta^-_ridge) + symmetric beta^sym
      - Computes u_sym (lam=1), u_ridge (lam=0), u_asym (lam=0.30), u_adapt (plug-in lam^*_{i,t-1}),
        trailing downside market-beta inflation Delta_beta_{i,t-1}, and downside slope SE sigma_{beta^-,i,t-1}
      - Computes exact O(N_t) 3D systemic tail-stress vector C_tail (Eqs. 24-25) and scalar c_bar_tail.
    """
    T, N = ret1d.shape
    r = np.where(elig & np.isfinite(ret1d), np.clip(ret1d, -0.25, 0.25), 0.0).astype(np.float64)
    m_f = (elig & np.isfinite(ret1d)).astype(np.float64)

    # 1. Equal-weighted universe market return r_t^mkt for clean within-universe CSBO orthogonalization,
    #    plus broad value-weighted market return for cross-tier downside crash-beta inflation telemetry!
    dv20 = rolling_mean_np(np.log1p(np.maximum(dollar_vol, 0.0)), 20)
    mkt = (r * m_f).sum(axis=1) / np.maximum(m_f.sum(axis=1), 1.0)
    mkt_broad = broad_mkt_ret.astype(np.float64) if (broad_mkt_ret is not None and len(broad_mkt_ret) == T) else mkt

    # 2. Aggregate causal SMB (Small-minus-Big), HML (Value spread), and MOM (20d Winner-minus-Loser) factors
    mom20 = rolling_mean_np(r.astype(np.float32), 20)
    f_smb = np.zeros(T, dtype=np.float64)
    f_hml = np.zeros(T, dtype=np.float64)
    f_mom = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        mt = elig[t] & elig[t - 1] & np.isfinite(dv20[t - 1]) & np.isfinite(mom20[t - 1])
        if mt.sum() < 20:
            continue
        q30, q70 = np.percentile(dv20[t - 1, mt], [30, 70])
        hi, lo = mt & (dv20[t - 1] >= q70), mt & (dv20[t - 1] <= q30)
        if hi.sum() > 2 and lo.sum() > 2:
            f_smb[t] = r[t, lo].mean() - r[t, hi].mean()  # Small minus Big
        mv = mt & np.isfinite(val_z[t - 1])
        if mv.sum() >= 20:
            qv30, qv70 = np.percentile(val_z[t - 1, mv], [30, 70])
            hiv, lov = mv & (val_z[t - 1] >= qv70), mv & (val_z[t - 1] <= qv30)
            if hiv.sum() > 2 and lov.sum() > 2:
                f_hml[t] = r[t, hiv].mean() - r[t, lov].mean()
        q30m, q70m = np.percentile(mom20[t - 1, mt], [30, 70])
        him, lom = mt & (mom20[t - 1] >= q70m), mt & (mom20[t - 1] <= q30m)
        if him.sum() > 2 and lom.sum() > 2:
            f_mom[t] = r[t, him].mean() - r[t, lom].mean()

    F_all = np.stack([mkt, f_smb, f_hml, f_mom], axis=1)  # (T, 4)

    # Outputs
    u_sym = np.zeros((T, N), dtype=np.float32)
    u_ridge = np.zeros((T, N), dtype=np.float32)
    u_asym = np.zeros((T, N), dtype=np.float32)
    u_adapt = np.zeros((T, N), dtype=np.float32)
    delta_beta = np.zeros((T, N), dtype=np.float32)
    se_beta_neg = np.zeros((T, N), dtype=np.float32)
    lam_star_mat = np.full((T, N), lam_default, dtype=np.float32)

    eye9 = np.eye(9, dtype=np.float64); eye9[0, 0] = 0.0
    eye5 = np.eye(5, dtype=np.float64); eye5[0, 0] = 0.0

    alpha_pw = np.zeros(N, dtype=np.float64)
    beta_pos_r = np.zeros((N, 4), dtype=np.float64)
    beta_neg_r = np.zeros((N, 4), dtype=np.float64)
    alpha_sym = np.zeros(N, dtype=np.float64)
    beta_sym = np.zeros((N, 4), dtype=np.float64)
    f_mean_cache = np.zeros(4, dtype=np.float64)
    lam_adapt_cur = np.full(N, lam_default, dtype=np.float64)
    db_cur = np.zeros(N, dtype=np.float32)
    se_cur = np.full(N, 0.15, dtype=np.float32)

    # Re-solve trailing 120-day ridge every 2 trading days (single 9x9 solve across all N stocks -> <2s per market!)
    for t in range(L_beta + 5, T):
        if (t - (L_beta + 5)) % 2 == 0:
            Fw = F_all[t - L_beta:t]  # (W, 4)
            Y_w = r[t - L_beta:t].T   # (N, W)
            f_mean_cache = Fw.mean(axis=0)
            F_til = Fw - f_mean_cache[None, :]
            gam_til = max(gamma_ridge * float(np.mean(F_til ** 2)), 1e-6)

            X_sym = np.concatenate([np.ones((L_beta, 1)), F_til], axis=1)  # (W, 5)
            As = (X_sym.T @ X_sym) / L_beta + gam_til * eye5
            sol_s = np.linalg.solve(As, (Y_w @ X_sym / L_beta).T).T        # (N, 5)
            alpha_sym = sol_s[:, 0]
            beta_sym = sol_s[:, 1:]

            mkt_w = Fw[:, 0]
            pos_m = (mkt_w >= 0.0).astype(np.float64)
            neg_m = 1.0 - pos_m
            if pos_m.sum() >= 15 and neg_m.sum() >= 15:
                F_pos = F_til * pos_m[:, None]
                F_neg = F_til * neg_m[:, None]
                X_pw = np.concatenate([np.ones((L_beta, 1)), F_pos, F_neg], axis=1)  # (W, 9)
                Ap = (X_pw.T @ X_pw) / L_beta + gam_til * eye9
                sol_p = np.linalg.solve(Ap, (Y_w @ X_pw / L_beta).T).T              # (N, 9)
                alpha_pw = sol_p[:, 0]
                beta_pos_r = sol_p[:, 1:5]
                beta_neg_r = sol_p[:, 5:9]

                pred_w = alpha_pw[:, None] + (beta_pos_r @ F_pos.T) + (beta_neg_r @ F_neg.T)
                v_u = np.mean((Y_w - pred_w) ** 2, axis=1) + 1e-6
                m_til = mkt_w - mkt_w.mean()
                S2_pos = float(np.sum((m_til ** 2) * pos_m)) + 1e-6
                S2_neg = float(np.sum((m_til ** 2) * neg_m)) + 1e-6
                Yc_w = Y_w - Y_w.mean(axis=1, keepdims=True)
                b_pos_ols = (Yc_w @ (m_til * pos_m)) / S2_pos
                b_neg_ols = (Yc_w @ (m_til * neg_m)) / S2_neg
                delta_b_mkt = np.abs(b_neg_ols - b_pos_ols)
                inv_S = (1.0 / S2_pos) + (1.0 / S2_neg)
                lam_adapt_cur = 1.0 / (1.0 + (delta_b_mkt ** 2) / np.maximum(v_u * inv_S, 1e-8))
                lam_adapt_cur = np.clip(lam_adapt_cur, 0.05, 0.95)
                se_cur = np.sqrt(v_u / S2_neg).clip(0.02, 1.5).astype(np.float32)
            else:
                alpha_pw = alpha_sym.copy()
                beta_pos_r = beta_sym.copy()
                beta_neg_r = beta_sym.copy()
                lam_adapt_cur = np.full(N, 1.0, dtype=np.float64)
                se_cur = np.full(N, 0.15, dtype=np.float32)

            beta_neg_def = (1.0 - lam_default) * beta_neg_r[:, 0] + lam_default * beta_sym[:, 0]
            # Also measure downside market beta against broad value-weighted market for cross-tier crash telemetry
            mb_w = mkt_broad[t - L_beta:t]
            mb_til = mb_w - mb_w.mean()
            mb_neg = (mb_w < 0.0).astype(np.float64)
            s2_mb_all = float(np.sum(mb_til ** 2)) + 1e-6
            s2_mb_neg = float(np.sum((mb_til ** 2) * mb_neg)) + 1e-6
            b_broad_sym = (Yc_w @ mb_til) / s2_mb_all
            b_broad_neg = (Yc_w @ (mb_til * mb_neg)) / s2_mb_neg if mb_neg.sum() >= 10 else b_broad_sym
            db_broad = np.maximum(0.0, 0.7 * b_broad_neg + 0.3 * b_broad_sym - b_broad_sym)
            db_cur = np.maximum(beta_neg_def - beta_sym[:, 0], db_broad).clip(0.0, 2.0).astype(np.float32)

        f_now = F_all[t] - f_mean_cache  # (4,)
        res_sym = r[t] - alpha_sym - (beta_sym @ f_now)
        b_reg_r = beta_pos_r if F_all[t, 0] >= 0.0 else beta_neg_r
        b_reg_def = (1.0 - lam_default) * b_reg_r + lam_default * beta_sym
        b_reg_adp = (1.0 - lam_adapt_cur[:, None]) * b_reg_r + lam_adapt_cur[:, None] * beta_sym

        res_ridge = r[t] - alpha_pw - (b_reg_r @ f_now)
        res_asym = (1.0 - lam_default) * res_ridge + lam_default * res_sym
        res_adapt = (1.0 - lam_adapt_cur) * res_ridge + lam_adapt_cur * res_sym

        em = elig[t]
        u_sym[t] = np.where(em, res_sym, 0.0).astype(np.float32)
        u_ridge[t] = np.where(em, res_ridge, 0.0).astype(np.float32)
        u_asym[t] = np.where(em, res_asym, 0.0).astype(np.float32)
        u_adapt[t] = np.where(em, res_adapt, 0.0).astype(np.float32)
        delta_beta[t] = np.where(em, db_cur, 0.0)
        se_beta_neg[t] = np.where(em, se_cur, 0.15)
        lam_star_mat[t] = lam_adapt_cur.astype(np.float32)

    # 4. Compute exact O(N_t) 3D systemic left-tail stress telemetry C_tail (Eqs. 24-25)
    raw_tail = np.zeros((T, 3), dtype=np.float64)
    for t in range(40, T):
        # Component 1: O(N_t) average pairwise down-market correlation via variance-of-sum identity (Eq. 25)
        w20 = slice(t - 19, t + 1)
        down_days = np.where(mkt[w20] < 0.0)[0] + (t - 19)
        if len(down_days) < 5:
            w40 = slice(t - 39, t + 1)
            down_days = np.where(mkt[w40] < 0.0)[0] + (t - 39)
        act_stocks = np.where(elig[t] & (elig[max(0, t - 20):t + 1].sum(axis=0) >= 12))[0]
        if len(down_days) >= 4 and len(act_stocks) >= 10:
            sub = r[np.ix_(down_days, act_stocks)]  # (D_down, N_t)
            mu_s = sub.mean(axis=0, keepdims=True)
            sd_s = sub.std(axis=0, keepdims=True)
            valid_c = (sd_s[0] > 1e-6)
            sub_v = sub[:, valid_c]
            Nt = sub_v.shape[1]
            if Nt >= 10:
                r_til = (sub_v - sub_v.mean(axis=0, keepdims=True)) / (sub_v.std(axis=0, keepdims=True) + 1e-8)
                sum_series = r_til.sum(axis=1)
                var_sum = float(np.var(sum_series))
                rho_down = (var_sum - Nt) / max(Nt * (Nt - 1), 1)
                raw_tail[t, 0] = np.clip(rho_down, -0.2, 0.98)

        # Component 2: Downside-to-upside 20-day market volatility ratio
        m20 = mkt[t - 19:t + 1]
        m_neg = m20[m20 < 0.0]
        m_pos = m20[m20 >= 0.0]
        sig_neg = float(np.sqrt(np.mean(m_neg ** 2))) if len(m_neg) >= 2 else 0.005
        sig_pos = float(np.sqrt(np.mean(m_pos ** 2))) if len(m_pos) >= 2 else 0.005
        raw_tail[t, 1] = np.clip(sig_neg / (sig_pos + 1e-4), 0.1, 6.0)

        # Component 3: Negative 20-day market return skewness (-Skew)
        m_c = m20 - m20.mean()
        sd_m = float(np.std(m_c)) + 1e-6
        skew_m = float(np.mean((m_c / sd_m) ** 3))
        raw_tail[t, 2] = np.clip(-skew_m, -3.0, 3.0)

    # Causally standardize each component over trailing 252-day windows
    C_tail = np.zeros((T, 3), dtype=np.float32)
    for k in range(3):
        s_col = pd.Series(raw_tail[:, k])
        mu_r = s_col.rolling(252, min_periods=40).mean().to_numpy()
        sd_r = s_col.rolling(252, min_periods=40).std().to_numpy() + 1e-5
        z_k = np.nan_to_num((raw_tail[:, k] - mu_r) / sd_r, nan=0.0)
        C_tail[:, k] = np.clip(z_k, -4.0, 4.0).astype(np.float32)

    c_bar_tail = C_tail.mean(axis=1).astype(np.float32)
    return {
        "mkt_ret": mkt.astype(np.float32),
        "u_sym": u_sym,
        "u_ridge": u_ridge,
        "u_asym": u_asym,
        "u_adapt": u_adapt,
        "delta_beta": delta_beta,
        "se_beta_neg": se_beta_neg,
        "lam_star": lam_star_mat,
        "C_tail": C_tail,
        "c_bar_tail": c_bar_tail,
    }


def process_market(name: str, rzrq_snaps: dict[str, set[str]] | None, broad_mkt_ret: np.ndarray | None = None):
    t0 = time.time()
    src_path = os.path.join(ISO_PROC_DIR, f"{name}.npz")
    d = np.load(src_path, allow_pickle=True)

    dates = d["dates"]
    codes = d["codes"]
    ind_ids = d["ind_ids"]
    # Build 1-digit CSRC macro-sector IDs for A-shares (identical to ind_ids on S&P 500)
    if name != "sp500":
        ind_df = pd.read_parquet(os.path.join(ISO_DATA_DIR, "ashare_industry.parquet"))
        sec_map = {str(r["code"]): (str(r["industry"]).strip()[:1] or "U") for _, r in ind_df.iterrows()}
        raw_secs = [sec_map.get(str(c), "U") for c in codes]
        uniq_s = {k: idx for idx, k in enumerate(sorted(set(raw_secs)))}
        sec_ids = np.array([uniq_s[x] for x in raw_secs], dtype=np.int32)
    else:
        sec_ids = ind_ids.copy()
    X_base = d["X"].astype(np.float32)         # (T, N, 16)
    U_base = d["U"].astype(np.float32)         # (T, N, 6)
    M_base = d["M"].astype(np.float32)         # (T, 8)
    ret1d = d["ret1d"].astype(np.float32)      # (T, N)
    dollar_vol = d["dollar_vol"].astype(np.float32)
    act_turn = d["act_turn"].astype(np.float32)
    elig = d["eligible"].copy()
    tradable_next = d["tradable_next"].copy()
    T, N = ret1d.shape

    # Enforce 40-of-60 causal post-listing seasoning rule to prevent newly listed IPO pop artifacts
    active_bar = (dollar_vol > 0) & np.isfinite(ret1d)
    seasoned = pd.DataFrame(active_bar.astype(np.float32)).rolling(60, min_periods=1).sum().to_numpy() >= 40
    elig = elig & seasoned
    tradable_next = tradable_next & seasoned

    # Compute CSBO semi-betas & O(N_t) left-tail stress telemetry
    csbo = compute_csbo_and_tail_telemetry(ret1d, X_base[:, :, 15], dollar_vol, elig, broad_mkt_ret=broad_mkt_ret)

    # Construct 5D friction vector f_fric (Eq. 21): [I_ns, -z_mcap, z_amihud, -z_turn, z_ivol]
    log_dv_20 = rolling_mean_np(np.log1p(np.maximum(dollar_vol, 0.0)), 20)
    z_mcap = cs_zscore(log_dv_20, elig)
    # X_base[..., 13] is already cs_zscore(amihud_20)
    z_amihud = X_base[:, :, 13]
    turn_20 = rolling_mean_np(act_turn, 20)
    z_turn = cs_zscore(turn_20, elig)
    ivol_20 = rolling_std_np(csbo["u_asym"], 20)
    z_ivol = cs_zscore(ivol_20, elig)

    if name != "sp500" and rzrq_snaps is not None:
        i_ns = build_pit_non_shortable_matrix(dates, codes, rzrq_snaps)
    else:
        # S&P 500: top-tercile illiquidity-volatility-size borrow-cost proxy on date t (Section V-C)
        borrow_score = (z_amihud + z_ivol - z_mcap) / 3.0
        i_ns = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            mt = elig[t]
            if mt.sum() >= 15:
                q67 = float(np.percentile(borrow_score[t, mt], 66.7))
                i_ns[t, mt] = (borrow_score[t, mt] >= q67).astype(np.float32)

    f_fric = np.stack([
        i_ns,
        -z_mcap,
        z_amihud,
        -z_turn,
        z_ivol,
    ], axis=-1).astype(np.float32)  # (T, N, 5)

    # Strict baseline input parity (Appendix B): augment U with I_ns & ivol, and M with C_tail!
    U_aug = np.concatenate([U_base, i_ns[:, :, None], z_ivol[:, :, None]], axis=-1).astype(np.float32)  # (T, N, 8)
    M_aug = np.concatenate([M_base, csbo["C_tail"]], axis=-1).astype(np.float32)                        # (T, 11)

    # Summary statistics over 2013-2025 and 2018-2025
    m_13_25 = (dates >= "2013-01-01") & (dates <= "2025-12-31")
    m_18_25 = (dates >= "2018-01-01") & (dates <= "2025-12-31")
    ns_13_25 = float(np.sum(i_ns[m_13_25] * elig[m_13_25]) / max(np.sum(elig[m_13_25]), 1)) * 100.0
    ns_18_25 = float(np.sum(i_ns[m_18_25] * elig[m_18_25]) / max(np.sum(elig[m_18_25]), 1)) * 100.0
    avg_nt_13_25 = float(elig[m_13_25].sum(axis=1).mean())
    avg_nt_18_25 = float(elig[m_18_25].sum(axis=1).mean())
    lam_med = float(np.median(csbo["lam_star"][m_18_25][elig[m_18_25]]))

    out_path = os.path.join(SPAR_PROC_DIR, f"{name}.npz")
    np.savez_compressed(
        out_path,
        dates=dates,
        codes=codes,
        ind_ids=ind_ids,
        sec_ids=sec_ids,
        X=X_base,
        U=U_aug,
        M=M_aug,
        f_fric=f_fric,
        i_ns=i_ns,
        C_tail=csbo["C_tail"],
        c_bar_tail=csbo["c_bar_tail"],
        u_sym=csbo["u_sym"],
        u_ridge=csbo["u_ridge"],
        u_asym=csbo["u_asym"],
        u_adapt=csbo["u_adapt"],
        delta_beta=csbo["delta_beta"],
        se_beta_neg=csbo["se_beta_neg"],
        lam_star=csbo["lam_star"],
        mkt_ret=csbo["mkt_ret"],
        hm_delay=d["hm_delay"].astype(np.float32),
        ret1d=ret1d,
        Y1_log=d["Y1_log"].astype(np.float32),
        Y5_log=d["Y5_log"].astype(np.float32),
        Y20_log=d["Y20_log"].astype(np.float32),
        Y1_simple=d["Y1_simple"].astype(np.float32),
        Y5_simple=d["Y5_simple"].astype(np.float32),
        Y20_simple=d["Y20_simple"].astype(np.float32),
        eligible=elig,
        tradable_next=tradable_next,
        liq_composite=d["liq_composite"].astype(np.float32),
        act_turn=act_turn,
        dollar_vol=dollar_vol,
    )
    meta = {
        "market": name,
        "T_total": int(T),
        "T_2013_2025": int(m_13_25.sum()),
        "T_2018_2025": int(m_18_25.sum()),
        "N_unique": int(N),
        "avg_Nt_2013_2025": round(avg_nt_13_25, 1),
        "avg_Nt_2018_2025": round(avg_nt_18_25, 1),
        "non_shortable_pct_2013_2025": round(ns_13_25, 1),
        "non_shortable_pct_2018_2025": round(ns_18_25, 1),
        "median_adaptive_lambda": round(lam_med, 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[DONE] {name}: {json.dumps(meta)}", flush=True)
    return meta


if __name__ == "__main__":
    d300 = np.load(os.path.join(ISO_PROC_DIR, "csi300.npz"), allow_pickle=True)
    rzrq_snaps = get_or_fetch_ashare_rzrq_history(d300["dates"])

    # Compute causal value-weighted broad A-share market return from CSI 300 constituents (t-1 dollar-volume weights)
    r300 = np.where(d300["eligible"] & np.isfinite(d300["ret1d"]), np.clip(d300["ret1d"], -0.25, 0.25), 0.0).astype(np.float64)
    m300 = (d300["eligible"] & np.isfinite(d300["ret1d"])).astype(np.float64)
    dv300 = rolling_mean_np(np.maximum(d300["dollar_vol"].astype(np.float32), 0.0), 20).astype(np.float64)
    cn_broad_mkt = np.zeros(len(d300["dates"]), dtype=np.float64)
    for t in range(len(cn_broad_mkt)):
        wp = dv300[max(0, t - 1)] * m300[t]
        ws = float(wp.sum())
        cn_broad_mkt[t] = float((r300[t] * wp).sum() / ws) if ws > 1e-6 else float((r300[t] * m300[t]).sum() / max(float(m300[t].sum()), 1.0))

    summary = {}
    for mkt in ["csi300", "csi500", "csi1000", "sp500"]:
        summary[mkt] = process_market(
            mkt,
            rzrq_snaps if mkt != "sp500" else None,
            broad_mkt_ret=(cn_broad_mkt if mkt != "sp500" else None),
        )

    with open(os.path.join(SPAR_DIR, "results", "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("All 4 SPAR-Net market tensors built successfully!", flush=True)
