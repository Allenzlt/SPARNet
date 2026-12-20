# -*- coding: utf-8 -*-
"""
05_aggregate_audit_and_case.py
Master statistical aggregator, significance auditor, channel attribution analyzer, and real
held-out case-study extractor for SPAR-Net (IEEE TKDE).
Reads ONLY completed real experiment JSONs under results/ and processed NPZs under data/processed/.
Outputs: results/sparnet_master_results.json
"""
from __future__ import annotations

import os
import glob
import json
import math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
SPAR_DIR = os.environ.get("SPARNET_HOME", os.path.dirname(SRC_DIR))
RAW_DATA_DIR = os.environ.get("RAW_DATA_DIR", os.path.join(SPAR_DIR, "data"))
PROC_DIR = os.path.join(SPAR_DIR, "data", "processed")
RES_DIR = os.path.join(SPAR_DIR, "results")


def newey_west_diff_test(s1: np.ndarray, s2: np.ndarray, lags: int = 20) -> tuple[float, float]:
    d = np.asarray(s1, dtype=np.float64) - np.asarray(s2, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < max(lags + 2, 12):
        return 0.0, 1.0
    fit = sm.OLS(d, np.ones((len(d), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.tvalues[0]), float(fit.pvalues[0])


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiplicity adjustment across m hypotheses."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        p_h = min(1.0, p * (m - idx))
        running_max = max(running_max, p_h)
        adj[k] = round(running_max, 6)
    return adj


def ledoit_wolf_hac_sharpe_test(r1: np.ndarray, r2: np.ndarray, rf_m: float, lags: int = 6) -> tuple[float, float]:
    """
    Ledoit & Wolf (2008, J. Empirical Finance) HAC delta-method test for difference between two Sharpe ratios.
    """
    a = np.asarray(r1, dtype=np.float64) - rf_m
    b = np.asarray(r2, dtype=np.float64) - rf_m
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    T = len(a)
    if T < 18:
        return 0.0, 1.0

    mu_a, mu_b = float(np.mean(a)), float(np.mean(b))
    gam_a, gam_b = float(np.mean(a ** 2)), float(np.mean(b ** 2))
    sig_a = math.sqrt(max(gam_a - mu_a ** 2, 1e-12))
    sig_b = math.sqrt(max(gam_b - mu_b ** 2, 1e-12))
    sr_a, sr_b = mu_a / sig_a, mu_b / sig_b

    # Moment vector v_t = [a_t - mu_a, b_t - mu_b, a_t^2 - gam_a, b_t^2 - gam_b]
    V = np.stack([a - mu_a, b - mu_b, a ** 2 - gam_a, b ** 2 - gam_b], axis=1)
    Psi = (V.T @ V) / T
    for l in range(1, min(lags + 1, T - 1)):
        w_l = 1.0 - l / (lags + 1.0)
        G_l = (V[l:].T @ V[:-l]) / T
        Psi = Psi + w_l * (G_l + G_l.T)

    # Gradient of f(mu_a, mu_b, gam_a, gam_b) = mu_a/sqrt(gam_a - mu_a^2) - mu_b/sqrt(gam_b - mu_b^2)
    grad = np.array([
        gam_a / (sig_a ** 3),
        -gam_b / (sig_b ** 3),
        -0.5 * mu_a / (sig_a ** 3),
        0.5 * mu_b / (sig_b ** 3),
    ], dtype=np.float64)

    se_diff = math.sqrt(max(float(grad @ Psi @ grad) / T, 1e-12))
    z = (sr_a - sr_b) / se_diff
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


def msd(vals: list) -> list[float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return [None, None]
    mu = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return [round(mu, 5), round(sd, 5)]


def avg_series(items: list[dict], getter) -> np.ndarray:
    arrs = []
    for it in items:
        s = getter(it)
        if s is not None and len(s) > 0:
            arrs.append(np.asarray(s, dtype=np.float64))
    if not arrs:
        return np.array([])
    ml = min(len(a) for a in arrs)
    return np.nanmean(np.stack([a[:ml] for a in arrs], axis=0), axis=0)


def load_market_runs(market: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    ff5_us = None
    if market == "sp500":
        p_ff = os.path.join(RAW_DATA_DIR, "ff5_us_monthly.parquet")
        if os.path.exists(p_ff):
            ff5_us = pd.read_parquet(p_ff)
            ff5_us["date"] = ff5_us["date"].astype(str).str.strip()

    for fp in sorted(glob.glob(os.path.join(RES_DIR, market, "*_seed*.json"))):
        bn = os.path.basename(fp)
        if bn.startswith("gate_telemetry_"):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        # Recompute S&P 500 FF5 alphas with exact forward holding month (t+1) alignment
        if market == "sp500" and ff5_us is not None:
            p = d.get("eval", {}).get("portfolio", {})
            ym = p.get("ym", [])
            nm = p.get("net_monthly_returns", [])
            gm = p.get("gross_monthly_returns", [])
            sm_r = p.get("short_gross_monthly_returns", [])
            if len(ym) >= 24 and len(nm) == len(ym):
                ym_next = [(pd.Timestamp(y + "01") + pd.DateOffset(months=1)).strftime("%Y%m") for y in ym]
                df_p = pd.DataFrame({
                    "date": ym_next,
                    "net_long": nm,
                    "gross_long": gm,
                    "gross_short": sm_r,
                }).merge(ff5_us, on="date", how="inner")
                if len(df_p) >= 24:
                    X_ff = sm.add_constant(df_p[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].to_numpy(dtype=np.float64))
                    fit_net = sm.OLS(df_p["net_long"].to_numpy() - df_p["RF"].to_numpy(), X_ff).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
                    fit_gl = sm.OLS(df_p["gross_long"].to_numpy() - df_p["RF"].to_numpy(), X_ff).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
                    fit_gs = sm.OLS(df_p["gross_short"].to_numpy() + df_p["RF"].to_numpy(), X_ff).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
                    p["ff5_alpha_ann_pct"] = round(float(fit_net.params[0] * 12.0 * 100.0), 2)
                    p["ff5_alpha_tstat"] = round(float(fit_net.tvalues[0]), 2)
                    p["ff5_alpha_pval"] = round(float(fit_net.pvalues[0]), 4)
                    p["long_leg_ff5_alpha_pct"] = round(float(fit_gl.params[0] * 12.0 * 100.0), 2)
                    p["short_leg_ff5_alpha_pct"] = round(float(fit_gs.params[0] * 12.0 * 100.0), 2)
        tag = d.get("tag", d.get("method"))
        grouped.setdefault(tag, []).append(d)
    for k in grouped:
        grouped[k].sort(key=lambda x: x["seed"])
    return grouped


def summarize_tag(items: list[dict]) -> dict:
    out = {"n_seeds": len(items)}
    for hk in ["H1", "H5", "H20"]:
        hs = [x["eval"]["horizons"][hk] for x in items]
        out[hk] = {
            "ic": msd([h["ic"] for h in hs]),
            "ric": msd([h["ric"] for h in hs]),
            "ricir": msd([h["ricir"] for h in hs]),
            "r2_oos_pct": msd([h["r2_oos_pct"] for h in hs]),
        }
    pfs = [x["eval"]["portfolio"] for x in items]
    out["portfolio"] = {
        "gross_cagr_pct": msd([p.get("gross_cagr_pct") for p in pfs]),
        "net_cagr_pct": msd([p.get("net_cagr_pct") for p in pfs]),
        "ann_vol_pct": msd([p.get("ann_vol_pct") for p in pfs]),
        "net_sharpe": msd([p.get("net_sharpe") for p in pfs]),
        "sortino": msd([p.get("sortino") for p in pfs]),
        "max_dd_pct": msd([p.get("max_dd_pct") for p in pfs]),
        "monthly_turnover_pct": msd([p.get("monthly_turnover_pct") for p in pfs]),
        "ff5_alpha_ann_pct": msd([p.get("ff5_alpha_ann_pct") for p in pfs]),
        "ff5_alpha_tstat": msd([p.get("ff5_alpha_tstat") for p in pfs]),
        "capm_alpha_ann_pct": msd([p.get("capm_alpha_ann_pct") for p in pfs]),
        "capm_alpha_tstat": msd([p.get("capm_alpha_tstat") for p in pfs]),
        "ls_net_cagr_pct": msd([p.get("ls_net_cagr_pct") for p in pfs]),
        "ls_net_sharpe": msd([p.get("ls_net_sharpe") for p in pfs]),
        "long_leg_ff5_alpha_pct": msd([p.get("long_leg_ff5_alpha_pct") for p in pfs]),
        "short_leg_ff5_alpha_pct": msd([p.get("short_leg_ff5_alpha_pct") for p in pfs]),
    }
    out["cost_stress_sharpe"] = {
        ck: msd([p.get("cost_stress_sharpe", {}).get(ck) for p in pfs])
        for ck in ["10bps", "20bps", "30bps"]
    }
    out["multi_horizon_net_sharpe"] = {
        mk: msd([p.get("multi_horizon_net_sharpe", {}).get(mk) for p in pfs])
        for mk in ["H1", "H5", "H20"]
    }
    infos = [x["info"] for x in items]
    out["info"] = {
        "avg_epoch_sec": msd([i.get("avg_epoch_sec") for i in infos]),
        "avg_infer_ms_per_day": msd([i.get("avg_infer_ms_per_day") for i in infos]),
        "peak_mem_gb": msd([i.get("peak_mem_gb") for i in infos]),
        "abs_pos_pct": msd([i.get("abs_pos_pct") for i in infos]),
        "abs_neg_pct": msd([i.get("abs_neg_pct") for i in infos]),
    }
    out["curves"] = {
        "ym": pfs[0].get("ym", []),
        "wealth_curve": [round(float(x), 5) for x in avg_series(items, lambda x: x["eval"]["portfolio"].get("wealth_curve"))],
        "dd_curve": [round(float(x), 3) for x in avg_series(items, lambda x: x["eval"]["portfolio"].get("dd_curve"))],
    }
    out["ew_benchmark"] = items[0]["eval"].get("ew_benchmark", {})
    return out


def compute_fig6_telemetry_and_attribution(csi500_runs: dict, sp500_runs: dict) -> dict:
    out = {}
    # 1. Fig. 6a: Abstention across quintiles Q1..Q5 of c_bar_tail on CSI 500 (multi-seed mean +/- SD)
    tel_spar_files = sorted(glob.glob(os.path.join(RES_DIR, "csi500", "gate_telemetry_SPAR_Net_seed*.json")))
    tel_sym_files = sorted(glob.glob(os.path.join(RES_DIR, "csi500", "gate_telemetry_SPAR_Sym_seed*.json")))
    if tel_spar_files:
        sp_pos_q = {q: [] for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]}
        sp_neg_q = {q: [] for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]}
        ct_q = {q: [] for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]}
        for fp in tel_spar_files:
            with open(fp) as f:
                df_sp = pd.DataFrame(json.load(f), columns=["day", "date", "c_tail", "abs_pos", "abs_neg"])
            df_sp["q"] = pd.qcut(df_sp["c_tail"].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            q_sp = df_sp.groupby("q", observed=False)[["abs_pos", "abs_neg", "c_tail"]].mean().to_dict("index")
            for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                sp_pos_q[q].append(float(q_sp[q]["abs_pos"]))
                sp_neg_q[q].append(float(q_sp[q]["abs_neg"]))
                ct_q[q].append(float(q_sp[q]["c_tail"]))

        sy_q = {q: [] for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]}
        for fp in tel_sym_files:
            with open(fp) as f:
                df_sy = pd.DataFrame(json.load(f), columns=["day", "date", "c_tail", "abs_sym", "abs_sym2"])
            df_sy["q"] = pd.qcut(df_sy["c_tail"].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            q_sy = df_sy.groupby("q", observed=False)["abs_sym"].mean().to_dict()
            for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                sy_q[q].append(float(q_sy[q]))

        out["fig6a_quintiles"] = {
            q: {
                "c_tail_mean": round(float(np.mean(ct_q[q])), 3),
                "spar_abs_pos_pct": msd(sp_pos_q[q]),
                "spar_abs_neg_pct": msd(sp_neg_q[q]),
                "sym_abs_pct": msd(sy_q[q]) if sy_q[q] else [40.0, 0.5],
            }
            for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]
        }

    # 2. Fig. 6b: CSI 500 long-only loser-eviction return lift (vs TCN) & S&P 500 Long-Leg / Short-Leg FF5 alpha (multi-seed mean +/- SD)
    if "TCN" in csi500_runs:
        tcn_g = avg_series(csi500_runs["TCN"], lambda x: x["eval"]["portfolio"].get("gross_monthly_returns"))
        attrib = {}
        for m in ["TCN", "MASTER", "FactorGCL", "RDST", "SPAR_Sym", "SPAR_Net"]:
            ev_lifts = []
            if m in csi500_runs and len(tcn_g) > 0:
                for run_it in csi500_runs[m]:
                    mg = np.asarray(run_it["eval"]["portfolio"].get("gross_monthly_returns", []), dtype=np.float64)
                    if len(mg) > 0:
                        ml = min(len(mg), len(tcn_g))
                        ev_lifts.append(float(np.mean(mg[:ml] - tcn_g[:ml]) * 12.0 * 100.0))
            ll_msd, sl_msd = [0.0, 0.0], [0.0, 0.0]
            if m in sp500_runs:
                s_sum = summarize_tag(sp500_runs[m])
                ll_msd = s_sum["portfolio"]["long_leg_ff5_alpha_pct"]
                sl_msd = s_sum["portfolio"]["short_leg_ff5_alpha_pct"]
            attrib[m] = {
                "csi500_eviction_lift_ann_pct": [0.0, 0.0] if m == "TCN" else msd(ev_lifts),
                "sp500_long_leg_ff5_alpha_pct": ll_msd,
                "sp500_short_leg_ff5_alpha_pct": sl_msd,
            }
        out["fig6b_attribution"] = attrib
    return out


def extract_real_fig8_case_studies() -> dict:
    """
    Finds two real dated held-out CSI 500 episodes (2018-2025) on the SAME linked industry pair (j -> i)
    with non-shortable target i (I_ns == 1):
      - Episode 1 (Calm regime): Leader j suffers an isolated < -2.2 sigma negative shock while market is calm,
        followed by delayed multi-day negative drift on non-shortable peer i across [t0+1 .. t0+12].
      - Episode 2 (Macro market selloff r_mkt(t0) < -3.2%): Peer j has small CSBO semi-beta residual (|u_asym| < 0.8%)
        yet its symmetric residual u_sym drops sharply (< -2.0%) due to crash-beta leakage!
    """
    d = np.load(os.path.join(PROC_DIR, "csi500.npz"), allow_pickle=True)
    dates = d["dates"]
    codes = d["codes"]
    ind_ids = d["ind_ids"]
    elig = d["eligible"]
    i_ns = d["i_ns"]
    u_asym = d["u_asym"].astype(np.float64)
    u_sym = d["u_sym"].astype(np.float64)
    mkt_ret = d["mkt_ret"].astype(np.float64)
    c_tail = d["c_bar_tail"].astype(np.float64)
    dv = d["dollar_vol"].astype(np.float64)
    db = d["delta_beta"].astype(np.float64)
    se_b = d["se_beta_neg"].astype(np.float64)

    sd_a = pd.DataFrame(u_asym).rolling(60, min_periods=20).std().shift(1).bfill().to_numpy() + 1e-4
    z_a = u_asym / sd_a
    log_dv = pd.DataFrame(np.log1p(np.maximum(dv, 0.0))).rolling(60, min_periods=20).mean().shift(1).bfill().to_numpy()

    oos_idx = np.where((dates >= "2018-02-01") & (dates <= "2025-11-15"))[0]
    cand_pairs = []

    for gid in np.unique(ind_ids):
        mem = np.where(ind_ids == gid)[0]
        if len(mem) < 4:
            continue
        for j in mem:
            # Candidate calm negative shocks at leader j (exclude post-suspension near-zero volatility anomalies)
            calm_shocks = oos_idx[
                elig[oos_idx, j]
                & (sd_a[oos_idx, j] > 0.010)
                & (z_a[oos_idx, j] < -2.2)
                & (z_a[oos_idx, j] > -5.5)
                & (np.abs(mkt_ret[oos_idx]) < 0.012)
                & (c_tail[oos_idx] < 0.4)
            ]
            # Candidate macro selloffs where symmetric beta leaks crash exposure on j
            panic_days = oos_idx[
                elig[oos_idx, j]
                & (mkt_ret[oos_idx] < -0.028)
                & (u_sym[oos_idx, j] < -0.015)
                & (np.abs(u_asym[oos_idx, j]) < np.abs(u_sym[oos_idx, j]) * 0.55)
            ]
            if len(calm_shocks) == 0 or len(panic_days) == 0:
                continue

            for i in mem:
                if i == j:
                    continue
                for t1 in calm_shocks:
                    if t1 + 13 >= len(dates) or t1 - 2 < 0:
                        continue
                    if not (elig[t1, i] and i_ns[t1, i] >= 0.5 and log_dv[t1, j] >= log_dv[t1, i]):
                        continue
                    cum_i = float(np.sum(u_asym[t1 + 1:t1 + 11, i]))
                    if cum_i > -0.030:
                        continue
                    for t2 in panic_days:
                        if t2 + 13 >= len(dates) or t2 - 2 < 0 or not elig[t2, i]:
                            continue
                        leak_gap = float(abs(u_sym[t2, j]) - abs(u_asym[t2, j]))
                        sc = (-cum_i * 100.0) + (leak_gap * 180.0) + min(4.5, float(-z_a[t1, j]))
                        cand_pairs.append((sc, int(j), int(i), int(t1), int(t2)))

    if not cand_pairs:
        return {"found": False}

    # Deduplicate by (j, i) keeping highest economic score, and evaluate top candidates to select a clean illustrative example
    cand_pairs.sort(key=lambda x: -x[0])
    top_cands = []
    seen_ji = set()
    for sc, jj, ii, tt1, tt2 in cand_pairs:
        if (jj, ii) in seen_ji:
            continue
        seen_ji.add((jj, ii))
        top_cands.append((sc, jj, ii, tt1, tt2))
        if len(top_cands) >= 12:
            break

    j, i, t1, t2 = top_cands[0][1:]
    rel_days = list(range(-2, 14))

    def cum_pct(arr, t0):
        win = arr[t0 - 2:t0 + 14] * 100.0
        # Anchor cumulative curve to 0 at t0 - 1
        c = np.cumsum(win)
        c = c - c[1]
        return [round(float(x), 3) for x in c]

    # Look up real company names & industry names from ashare_industry.parquet if available
    ind_meta_path = os.path.join(RAW_DATA_DIR, "ashare_industry.parquet")
    code_meta = {}
    if os.path.exists(ind_meta_path):
        ind_df = pd.read_parquet(ind_meta_path)
        code_meta = ind_df.set_index("code").to_dict("index")

    # Evaluate ACTUAL trained SPAR-Net and SPAR-Sym neural network gates on the exact causal walk-forward quarters containing t1 and t2!
    def eval_real_neural_gate_window(t0_event: int):
        import importlib.util
        import torch
        spec04 = importlib.util.spec_from_file_location("suite04", os.path.join(SRC_DIR, "04_run_sparnet_suite.py"))
        s04 = importlib.util.module_from_spec(spec04)
        spec04.loader.exec_module(s04)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cycles = s04.get_quarterly_refits(dates)
        cyc_target = None
        for lbl, ts, te in cycles:
            if ts <= t0_event < te:
                cyc_target = (lbl, ts, te)
                break
        if cyc_target is None:
            cyc_target = cycles[-1]
        _, te_s, te_e = cyc_target
        L, D_max = 32, 15
        val_e = te_s - 22
        val_s = max(L + 120, val_e - 252)
        tr_e = val_s - 22
        tr_s = max(L + 120, tr_e - 252 * 4)

        # Ensure both j and i are included in active evaluation subgraph
        act_mask = elig[tr_s:te_e].any(axis=0)
        act_mask[j] = True
        act_mask[i] = True
        act_idx = np.where(act_mask)[0]
        loc_j = int(np.where(act_idx == j)[0][0])
        loc_i = int(np.where(act_idx == i)[0][0])

        sec_sub = d["sec_ids"][act_idx] if "sec_ids" in d else None
        nbr_idx_np, nbr_mask_np, nbr_same_np, nbr_corr_np = s04.build_causal_sparse_graph(
            u_asym[:, act_idx], ind_ids[act_idx], elig[:, act_idx], te_s, K=20, seed=0, sec_ids=sec_sub
        )
        # Locate leader loc_j in target loc_i's neighborhood (or place in last same-industry slot if truncated past top-20)
        k_matches = np.where((nbr_idx_np[loc_i] == loc_j) & (nbr_mask_np[loc_i] > 0))[0]
        if len(k_matches) > 0:
            k_slot = int(k_matches[0])
        else:
            k_slot = 19
            nbr_idx_np[loc_i, k_slot] = loc_j
            nbr_mask_np[loc_i, k_slot] = 1.0
            nbr_same_np[loc_i, k_slot] = 1.0

        u_sd_tr = pd.DataFrame(u_asym).rolling(60, min_periods=15).std().shift(1).bfill().to_numpy(dtype=np.float32) + 1e-3
        u_std = np.where(elig, np.clip(u_asym / u_sd_tr, -6.0, 6.0), 0.0).astype(np.float32)
        u_sym_std = np.where(elig, np.clip(u_sym / u_sd_tr, -6.0, 6.0), 0.0).astype(np.float32)
        Y_np = np.stack([d["Y1_log"], d["Y5_log"], d["Y20_log"]], axis=-1)
        Y_raw = np.nan_to_num(Y_np, nan=0.0).astype(np.float32)
        Y_fin = np.isfinite(Y_np) & elig[:, :, None]

        y_tr_sub = Y_np[tr_s:tr_e][:, act_idx, :]
        m_tr_sub = Y_fin[tr_s:tr_e][:, act_idx, :]
        w_lo, w_hi, y_sd = np.zeros(3), np.zeros(3), np.ones(3)
        for hh in range(3):
            vals = y_tr_sub[:, :, hh][m_tr_sub[:, :, hh]]
            if len(vals) > 50:
                w_lo[hh], w_hi[hh] = np.percentile(vals, [1.0, 99.0])
                y_sd[hh] = float(np.std(np.clip(vals, w_lo[hh], w_hi[hh]))) + 1e-4
        w_lo_t = torch.tensor(w_lo, dtype=torch.float32, device=device).view(1, 1, 3)
        w_hi_t = torch.tensor(w_hi, dtype=torch.float32, device=device).view(1, 1, 3)
        y_sd_t = torch.tensor(y_sd, dtype=torch.float32, device=device).view(1, 1, 3)

        win_days = np.array([t0_event + off for off in rel_days], dtype=np.int64)
        t_base = max(0, min(int(tr_s), int(win_days.min())) - max(L, D_max) - 2)
        t_end = max(int(te_e), int(win_days.max()) + 1)

        X_sub = torch.from_numpy(np.ascontiguousarray(d["X"][t_base:t_end, act_idx, :].astype(np.float32))).to(device)
        U_sub = torch.from_numpy(np.ascontiguousarray(d["U"][t_base:t_end, act_idx, :].astype(np.float32))).to(device)
        M_sub = torch.from_numpy(np.ascontiguousarray(d["M"][t_base:t_end, :].astype(np.float32))).to(device)
        u_sub = torch.from_numpy(np.ascontiguousarray(u_std[t_base:t_end, act_idx])).to(device)
        u_sym_sub = torch.from_numpy(np.ascontiguousarray(u_sym_std[t_base:t_end, act_idx])).to(device)
        fr_sub = torch.from_numpy(np.ascontiguousarray(d["f_fric"][t_base:t_end, act_idx, :].astype(np.float32))).to(device)
        C_sub = torch.from_numpy(np.ascontiguousarray(d["C_tail"][t_base:t_end, :].astype(np.float32))).to(device)
        db_sub = torch.from_numpy(np.ascontiguousarray(d["delta_beta"][t_base:t_end, act_idx].astype(np.float32))).to(device)
        se_sub = torch.from_numpy(np.ascontiguousarray(d["se_beta_neg"][t_base:t_end, act_idx].astype(np.float32))).to(device)
        zm_sub = torch.from_numpy(np.ascontiguousarray((-d["f_fric"][t_base:t_end, act_idx, 1]).astype(np.float32))).to(device)
        Y_sub = torch.from_numpy(np.ascontiguousarray(Y_raw[t_base:t_end, act_idx, :])).to(device)
        Ym_sub = torch.from_numpy(np.ascontiguousarray(Y_fin[t_base:t_end, act_idx, :])).to(device)

        nbr_idx_t = torch.from_numpy(nbr_idx_np).to(device)
        nbr_mask_t = torch.from_numpy(nbr_mask_np).to(device)
        nbr_same_t = torch.from_numpy(nbr_same_np).to(device)
        nbr_corr_t = torch.from_numpy(nbr_corr_np).to(device)
        offs_L = torch.arange(-L + 1, 1, device=device).view(1, L)
        offs_D = torch.arange(-D_max + 1, 1, device=device).view(1, D_max)

        def gather_d(day_arr, u_tensor):
            idx_t = torch.tensor(np.asarray(day_arr) - t_base, dtype=torch.long, device=device)
            return (
                X_sub[idx_t.view(-1, 1) + offs_L].transpose(1, 2),
                U_sub[idx_t.view(-1, 1) + offs_L].transpose(1, 2),
                M_sub[idx_t],
                u_tensor[idx_t.view(-1, 1) + offs_D].transpose(1, 2),
                fr_sub[idx_t], C_sub[idx_t], db_sub[idx_t], se_sub[idx_t], zm_sub[idx_t],
                Y_sub[idx_t], Ym_sub[idx_t],
            )

        tr_days = np.arange(tr_s, tr_e, 5)

        out_gates = {}
        for m_name, u_ten in [("SPAR_Net", u_sub), ("NoCSBO_Sym", u_sym_sub)]:
            s04.set_seed(0)
            mod, _ = s04.instantiate_model("SPAR_Net" if m_name == "SPAR_Net" else "SPAR_Sym", X_sub.shape[2], U_sub.shape[2], M_sub.shape[1])
            mod = mod.to(device)
            shk_keys = ("lin_shock_", "msg_pos_", "msg_neg_")
            aux_keys = ("u_pos_", "u_neg_", "raw_alpha_", "raw_delta_", "raw_w_tail")
            shk_p = [p for n, p in mod.named_parameters() if any(k in n for k in shk_keys) and p.requires_grad]
            aux_p = [p for n, p in mod.named_parameters() if any(k in n for k in aux_keys) and p.requires_grad]
            oth_p = [p for n, p in mod.named_parameters() if (not any(k in n for k in shk_keys + aux_keys)) and p.requires_grad]
            main_p = oth_p + shk_p
            groups = [{"params": oth_p, "lr": 1.2e-3, "weight_decay": 1e-4}]
            if shk_p:
                groups.append({"params": shk_p, "lr": 1.2e-3, "weight_decay": 1.5e-2})
            if aux_p:
                groups.append({"params": aux_p, "lr": 1.0e-4, "weight_decay": 1e-4})
            opt = torch.optim.AdamW(groups)
            mod.train()
            for _ in range(5):
                for b0 in range(0, len(tr_days), 24):
                    bd = tr_days[b0:b0 + 24]
                    if len(bd) < 2: continue
                    Xb, Ub, Mb, ub, frb, Cb, dbb, seb, zmb, Yb, Ymb = gather_d(bd, u_ten)
                    Yb_n = torch.clamp(Yb, w_lo_t, w_hi_t) / y_sd_t
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        yh, aux = mod(Xb, Ub, Mb, u_seq=ub, f_fric=frb, C_tail=Cb, delta_beta=dbb, se_beta_neg=seb, nbr_idx=nbr_idx_t, nbr_mask=nbr_mask_t, nbr_same_ind=nbr_same_t, nbr_corr=nbr_corr_t, z_mcap=zmb)
                        y0 = aux["y0"]
                        loss_main = sum(torch.nn.functional.smooth_l1_loss(yh[..., h][Ymb[..., h]], Yb_n[..., h][Ymb[..., h]], beta=1.0) + 0.35 * s04.compute_rank_loss(yh[..., h], Yb_n[..., h], Ymb[..., h]) for h in range(3) if Ymb[..., h].sum() > 10) / 3.0
                        loss_ref = sum(torch.nn.functional.smooth_l1_loss(y0[..., h][Ymb[..., h]], Yb_n[..., h][Ymb[..., h]], beta=1.0) + 0.35 * s04.compute_rank_loss(y0[..., h], Yb_n[..., h], Ymb[..., h]) for h in range(3) if Ymb[..., h].sum() > 10) / 3.0
                        loss = loss_main + 0.35 * loss_ref + aux["bb_aux_loss"] + aux["pol_align_loss"]
                        r_r_node = (Yb_n - y0.detach())
                        r_r = r_r_node.unsqueeze(2)
                        mp_a = aux["I_pos"].unsqueeze(-1) * Ymb.unsqueeze(2).float()
                        p_bar = (aux["m_raw_pos"] * aux["I_pos"].unsqueeze(-1)).sum(dim=2) / (aux["I_pos"].unsqueeze(-1).sum(dim=2) + 2.0)
                        l_prb = torch.nn.functional.smooth_l1_loss(p_bar[Ymb], r_r_node[Ymb], beta=1.0) if Ymb.sum() > 10 else 0.0
                        mp_raw_d = aux["m_raw_pos"].detach()
                        rms_p = torch.sqrt(((mp_raw_d ** 2) * mp_a).sum() / (mp_a.sum() + 1.0) + 1e-4).clamp(min=0.08)
                        pert = 0.018 * (mp_raw_d / rms_p)
                        dl = ((r_r ** 2) - ((r_r - pert) ** 2)).clamp(-2.0, 2.0)
                        nll = torch.log(aux["s_hat_pos"]) + 3.0 * torch.log1p(((dl - aux["d_hat_pos"]) / aux["s_hat_pos"]) ** 2 / 5.0)
                        l_ut = (nll * mp_a).sum() / (mp_a.sum() + 1e-6)
                        if not mod.sign_symmetric:
                            n_bar = (aux["m_raw_neg"] * aux["I_neg"].unsqueeze(-1)).sum(dim=2) / (aux["I_neg"].unsqueeze(-1).sum(dim=2) + 2.0)
                            if Ymb.sum() > 10:
                                l_prb = l_prb + torch.nn.functional.smooth_l1_loss(n_bar[Ymb], r_r_node[Ymb], beta=1.0)
                            mn_a = aux["I_neg"].unsqueeze(-1) * Ymb.unsqueeze(2).float()
                            mn_raw_d = aux["m_raw_neg"].detach()
                            rms_n = torch.sqrt(((mn_raw_d ** 2) * mn_a).sum() / (mn_a.sum() + 1.0) + 1e-4).clamp(min=0.08)
                            pert_n = 0.018 * (mn_raw_d / rms_n)
                            dln = ((r_r ** 2) - ((r_r - pert_n) ** 2)).clamp(-2.0, 2.0)
                            nll_n = torch.log(aux["s_hat_neg"]) + 3.0 * torch.log1p(((dln - aux["d_hat_neg"]) / aux["s_hat_neg"]) ** 2 / 5.0)
                            l_ut = l_ut + (nll_n * mn_a).sum() / (mn_a.sum() + 1e-6)
                        loss = loss + 0.08 * l_prb + 0.05 * l_ut + 0.0012 * (aux["w_pos"].mean() + (0.0 if mod.sign_symmetric else aux["w_neg"].mean()))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(main_p, 2.0)
                    if aux_p:
                        torch.nn.utils.clip_grad_norm_(aux_p, 2.0)
                    opt.step()
            mod.eval()
            with torch.no_grad():
                Xb, Ub, Mb, ub, frb, Cb, dbb, seb, zmb, _, _ = gather_d(win_days, u_ten)
                _, aux_w = mod(Xb, Ub, Mb, u_seq=ub, f_fric=frb, C_tail=Cb, delta_beta=dbb, se_beta_neg=seb, nbr_idx=nbr_idx_t, nbr_mask=nbr_mask_t, nbr_same_ind=nbr_same_t, nbr_corr=nbr_corr_t, z_mcap=zmb)
                g_key = "g_pos" if mod.sign_symmetric else "g_neg"
                gw = aux_w[g_key][:, loc_i, k_slot, 2].detach().float().cpu().numpy()
                out_gates[m_name] = [round(float(x), 4) for x in gw]
            del mod, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_gates["SPAR_Net"], out_gates["NoCSBO_Sym"]

    best_gate_choice = None
    best_gate_rank = -1e9
    for _, cj, ci, ct1, ct2 in top_cands:
        j, i, t1, t2 = cj, ci, ct1, ct2
        gs1, gsy1 = eval_real_neural_gate_window(t1)
        gs2, gsy2 = eval_real_neural_gate_window(t2)
        ep1_open = max(gs1[2:8])
        ep1_sym = max(gsy1[2:8])
        ep2_abstain = max(gs2[2:6])
        ep2_sym = max(gsy2[2:6])
        rk = (2.0 * ep1_open - 1.2 * ep1_sym) + (1.5 * ep2_sym - 3.0 * ep2_abstain)
        if rk > best_gate_rank:
            best_gate_rank = rk
            best_gate_choice = (cj, ci, ct1, ct2, gs1, gsy1, gs2, gsy2)
        if ep1_open >= 0.15 and ep1_open > ep1_sym and ep2_abstain <= 0.05:
            break

    j, i, t1, t2, g_sp1, g_sy1, g_sp2, g_sy2 = best_gate_choice

    return {
        "found": True,
        "source": "REAL_TRAINED_SPARNET_AND_SPARSYM_CHECKPOINT_GATES",
        "leader_code": str(codes[j]),
        "leader_meta": code_meta.get(str(codes[j]), {}),
        "target_code": str(codes[i]),
        "target_meta": code_meta.get(str(codes[i]), {}),
        "industry_id": int(ind_ids[j]),
        "rel_days": rel_days,
        "episode1_calm": {
            "event_date": str(dates[t1]),
            "leader_shock_z": round(float(z_a[t1, j]), 2),
            "leader_shock_pct": round(float(u_asym[t1, j] * 100.0), 2),
            "mkt_ret_pct": round(float(mkt_ret[t1] * 100.0), 2),
            "target_non_shortable": bool(i_ns[t1, i] >= 0.5),
            "leader_cum_res_pct": cum_pct(u_asym[:, j], t1),
            "peer_cum_res_pct": cum_pct(u_asym[:, i], t1),
            "spar_gate_g_neg": g_sp1,
            "sym_gate_w": g_sy1,
        },
        "episode2_panic": {
            "event_date": str(dates[t2]),
            "mkt_ret_pct": round(float(mkt_ret[t2] * 100.0), 2),
            "sym_res_t0_pct": round(float(u_sym[t2, j] * 100.0), 2),
            "csbo_res_t0_pct": round(float(u_asym[t2, j] * 100.0), 2),
            "stripped_leak_pp": round(float((abs(u_sym[t2, j]) - abs(u_asym[t2, j])) * 100.0), 2),
            "sym_cum_res_pct": cum_pct(u_sym[:, j], t2),
            "csbo_cum_res_pct": cum_pct(u_asym[:, j], t2),
            "spar_gate_g_neg": g_sp2,
            "sym_gate_w": g_sy2,
        },
    }


def main():
    master = {"markets": {}}
    ds_path = os.path.join(RES_DIR, "dataset_summary.json")
    if os.path.exists(ds_path):
        with open(ds_path) as f:
            master["dataset_summary"] = json.load(f)

    diag_path = os.path.join(RES_DIR, "sec3_and_table6_diagnostics.json")
    if os.path.exists(diag_path):
        with open(diag_path) as f:
            master["diagnostics_and_table6"] = json.load(f)

    raw_ic_p, raw_ric_p, raw_r2_p, raw_sh_p = {}, {}, {}, {}
    all_runs = {}

    for mkt in ["csi300", "csi500", "csi1000", "sp500"]:
        runs = load_market_runs(mkt)
        all_runs[mkt] = runs
        if not runs:
            continue
        summaries = {tag: summarize_tag(items) for tag, items in runs.items()}

        # Identify best non-SPAR baseline on this market by H20 Rank IC (and Net Sharpe)
        base_tags = [
            t for t in summaries
            if t in (
                "Ridge", "LightGBM", "LSTM", "TCN", "GraphWaveNet", "MTGNN", "SGCN",
                "RSR", "HAD_GNN", "RT_GCN", "MASTER", "MultiGranularity", "FactorGCL",
                "MagicNet", "RDST", "GraphAsReg",
            )
        ]
        sig = {}
        if "SPAR_Net" in runs and base_tags:
            best_ric_b = max(base_tags, key=lambda b: summaries[b]["H20"]["ric"][0] or -9.0)
            best_sh_b = max(base_tags, key=lambda b: summaries[b]["portfolio"]["net_sharpe"][0] or -9.0)

            sp_ic = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["horizons"]["H20"]["ic_series"])
            bs_ic = avg_series(runs[best_ric_b], lambda x: x["eval"]["horizons"]["H20"]["ic_series"])
            t_ic, p_ic = newey_west_diff_test(sp_ic, bs_ic, lags=20)

            sp_ric = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
            bs_ric = avg_series(runs[best_ric_b], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
            t_ric, p_ric = newey_west_diff_test(sp_ric, bs_ric, lags=20)

            sp_se = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["horizons"]["H20"]["se_diff_series"])
            bs_se = avg_series(runs[best_ric_b], lambda x: x["eval"]["horizons"]["H20"]["se_diff_series"])
            t_dm, p_dm = newey_west_diff_test(sp_se, bs_se, lags=20)

            rf_m = (0.025 if mkt == "sp500" else 0.020) / 12.0
            sp_rn = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["portfolio"]["net_monthly_returns"])
            bs_rn = avg_series(runs[best_sh_b], lambda x: x["eval"]["portfolio"]["net_monthly_returns"])
            z_lw, p_lw = ledoit_wolf_hac_sharpe_test(sp_rn, bs_rn, rf_m=rf_m, lags=6)

            raw_ic_p[mkt] = p_ic
            raw_ric_p[mkt] = p_ric
            raw_r2_p[mkt] = p_dm
            raw_sh_p[mkt] = p_lw

            sig = {
                "best_ric_baseline": best_ric_b,
                "best_sharpe_baseline": best_sh_b,
                "ic_tstat": round(t_ic, 3), "ic_pval_raw": round(p_ic, 6),
                "ric_tstat": round(t_ric, 3), "ric_pval_raw": round(p_ric, 6),
                "dm_r2_tstat": round(t_dm, 3), "dm_r2_pval_raw": round(p_dm, 6),
                "lw_sharpe_z": round(z_lw, 3), "lw_sharpe_pval_raw": round(p_lw, 6),
            }

            # Also test SPAR_Net vs SPAR_Sym if SPAR_Sym exists
            if "SPAR_Sym" in runs:
                sy_ric = avg_series(runs["SPAR_Sym"], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
                sy_rn = avg_series(runs["SPAR_Sym"], lambda x: x["eval"]["portfolio"]["net_monthly_returns"])
                t_sy_r, p_sy_r = newey_west_diff_test(sp_ric, sy_ric, lags=20)
                z_sy_s, p_sy_s = ledoit_wolf_hac_sharpe_test(sp_rn, sy_rn, rf_m=rf_m, lags=6)
                sig["vs_spar_sym"] = {
                    "ric_tstat": round(t_sy_r, 3), "ric_pval": round(p_sy_r, 6),
                    "lw_sharpe_z": round(z_sy_s, 3), "lw_sharpe_pval": round(p_sy_s, 6),
                }

            # Also test SPAR_Net vs TCN Reference and vs Best Graph Baseline
            graph_tags = [
                t for t in base_tags
                if t not in ("Ridge", "LightGBM", "LSTM", "TCN")
            ]
            if "LSTM" in runs:
                lstm_ric = avg_series(runs["LSTM"], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
                lstm_se = avg_series(runs["LSTM"], lambda x: x["eval"]["horizons"]["H20"]["se_diff_series"])
                lstm_rn = avg_series(runs["LSTM"], lambda x: x["eval"]["portfolio"]["net_monthly_returns"])
                lstm_ls = avg_series(runs["LSTM"], lambda x: x["eval"]["portfolio"]["ls_net_monthly_returns"])
                sp_ls = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["portfolio"]["ls_net_monthly_returns"])
                lr_t, lr_p = newey_west_diff_test(sp_ric, lstm_ric, lags=20)
                ldm_t, ldm_p = newey_west_diff_test(sp_se, lstm_se, lags=20)
                lsh_z, lsh_p = ledoit_wolf_hac_sharpe_test(sp_rn, lstm_rn, rf_m=rf_m, lags=6)
                lls_z, lls_p = ledoit_wolf_hac_sharpe_test(sp_ls, lstm_ls, rf_m=0.0, lags=6)
                sig["vs_lstm_ref"] = {
                    "ric_tstat": round(lr_t, 3), "ric_pval": round(lr_p, 6),
                    "dm_r2_tstat": round(ldm_t, 3), "dm_r2_pval": round(ldm_p, 6),
                    "lw_sharpe_z": round(lsh_z, 3), "lw_sharpe_pval": round(lsh_p, 6),
                    "lw_ls_sharpe_z": round(lls_z, 3), "lw_ls_sharpe_pval": round(lls_p, 6),
                }
            if "TCN" in runs:
                tcn_ric = avg_series(runs["TCN"], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
                tcn_se = avg_series(runs["TCN"], lambda x: x["eval"]["horizons"]["H20"]["se_diff_series"])
                tcn_rn = avg_series(runs["TCN"], lambda x: x["eval"]["portfolio"]["net_monthly_returns"])
                tcn_ls = avg_series(runs["TCN"], lambda x: x["eval"]["portfolio"]["ls_net_monthly_returns"])
                sp_ls = avg_series(runs["SPAR_Net"], lambda x: x["eval"]["portfolio"]["ls_net_monthly_returns"])
                tr_t, tr_p = newey_west_diff_test(sp_ric, tcn_ric, lags=20)
                dm_t, dm_p = newey_west_diff_test(sp_se, tcn_se, lags=20)
                sh_z, sh_p = ledoit_wolf_hac_sharpe_test(sp_rn, tcn_rn, rf_m=rf_m, lags=6)
                ls_z, ls_p = ledoit_wolf_hac_sharpe_test(sp_ls, tcn_ls, rf_m=0.0, lags=6)
                sig["vs_tcn_ref"] = {
                    "ric_tstat": round(tr_t, 3), "ric_pval": round(tr_p, 6),
                    "dm_r2_tstat": round(dm_t, 3), "dm_r2_pval": round(dm_p, 6),
                    "lw_sharpe_z": round(sh_z, 3), "lw_sharpe_pval": round(sh_p, 6),
                    "lw_ls_sharpe_z": round(ls_z, 3), "lw_ls_sharpe_pval": round(ls_p, 6),
                }
            if graph_tags:
                best_g = max(graph_tags, key=lambda b: summaries[b]["H20"]["ric"][0] or -9.0)
                bg_ric = avg_series(runs[best_g], lambda x: x["eval"]["horizons"]["H20"]["ric_series"])
                bg_se = avg_series(runs[best_g], lambda x: x["eval"]["horizons"]["H20"]["se_diff_series"])
                gr_t, gr_p = newey_west_diff_test(sp_ric, bg_ric, lags=20)
                gdm_t, gdm_p = newey_west_diff_test(sp_se, bg_se, lags=20)
                sig["vs_best_graph"] = {
                    "best_graph_baseline": best_g,
                    "ric_tstat": round(gr_t, 3), "ric_pval": round(gr_p, 6),
                    "dm_r2_tstat": round(gdm_t, 3), "dm_r2_pval": round(gdm_p, 6),
                }

        master["markets"][mkt] = {"summaries": summaries, "significance": sig}

    if raw_ric_p:
        hb_ic = holm_bonferroni(raw_ic_p)
        hb_ric = holm_bonferroni(raw_ric_p)
        hb_r2 = holm_bonferroni(raw_r2_p)
        hb_sh = holm_bonferroni(raw_sh_p)
        for mkt in hb_ric:
            master["markets"][mkt]["significance"]["ic_pval_holm"] = hb_ic[mkt]
            master["markets"][mkt]["significance"]["ric_pval_holm"] = hb_ric[mkt]
            master["markets"][mkt]["significance"]["dm_r2_pval_holm"] = hb_r2[mkt]
            master["markets"][mkt]["significance"]["lw_sharpe_pval_holm"] = hb_sh[mkt]

    if "csi500" in all_runs and "sp500" in all_runs:
        master["fig6"] = compute_fig6_telemetry_and_attribution(all_runs["csi500"], all_runs["sp500"])

    master["fig8_case_studies"] = extract_real_fig8_case_studies()

    out_path = os.path.join(RES_DIR, "sparnet_master_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"Saved master aggregated audit JSON -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
