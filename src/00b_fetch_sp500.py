"""
01b_fetch_sp500.py
Fetches real U.S. S&P 500 daily OHLCV (2012-01-01 to 2025-12-31) via AkShare Sina US API:
  - Raw OHLCV (adjust='') multiplied by exact split/dividend factor (adjust='qfq-factor'),
    preserving strictly positive corporate-action-adjusted prices for open-to-open returns.
  - Also parses Kenneth French official FF5 monthly & daily factors.
"""
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import akshare as ak

BASE_DIR = os.path.join(os.environ.get("SPARNET_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
US_DIR = os.path.join(BASE_DIR, "sp500_daily")
os.makedirs(US_DIR, exist_ok=True)


def parse_ff5(zip_path, out_parquet):
    with zipfile.ZipFile(zip_path) as z:
        csv_name = z.namelist()[0]
        raw = z.read(csv_name).decode("latin1").splitlines()
    rows = []
    started = False
    for line in raw:
        parts = [p.strip() for p in line.split(",")]
        if not started:
            if len(parts) >= 6 and parts[1] == "Mkt-RF":
                started = True
            continue
        if len(parts) < 7 or not parts[0].isdigit():
            if len(rows) > 10:
                break
            continue
        rows.append(parts[:7])
    df = pd.DataFrame(rows, columns=["date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    df.to_parquet(out_parquet, index=False)
    print(f"Parsed {out_parquet}: {len(df)} rows ({df['date'].iloc[0]} to {df['date'].iloc[-1]})", flush=True)


def fetch_one(sym):
    safe = sym.replace("/", "_").replace(".", "_")
    out_path = os.path.join(US_DIR, f"{safe}.parquet")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
        return (sym, True, "cached")
    candidates = [sym]
    if "." in sym:
        candidates.append(sym.replace(".", "-"))
    if "-" in sym:
        candidates.append(sym.replace("-", "."))
    for cand in candidates:
        for attempt in range(3):
            try:
                df = ak.stock_us_hist_sina(symbol=cand, adjust="")
                if df is None or len(df) == 0:
                    continue
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                # Apply multiplicative split factor (qfq-factor) so prices stay strictly positive
                try:
                    fac = ak.stock_us_hist_sina(symbol=cand, adjust="qfq-factor")
                    if fac is not None and len(fac) > 0 and "qfq_factor" in fac.columns:
                        fac = fac.copy()
                        fac["date"] = pd.to_datetime(fac["date"])
                        fac["qfq_factor"] = pd.to_numeric(fac["qfq_factor"], errors="coerce")
                        fac = fac.dropna(subset=["date", "qfq_factor"]).sort_values("date")
                        # Each factor applies from its date forward until the next change (asof backward)
                        df = pd.merge_asof(df, fac[["date", "qfq_factor"]], on="date", direction="backward")
                        df["qfq_factor"] = df["qfq_factor"].bfill().fillna(1.0)
                        for col in ["open", "high", "low", "close"]:
                            df[col] = pd.to_numeric(df[col], errors="coerce") * df["qfq_factor"]
                except Exception:
                    pass
                df = df[(df["date"] >= "2012-01-01") & (df["date"] <= "2025-12-31")].copy()
                if len(df) > 0:
                    df["symbol"] = sym
                    df.to_parquet(out_path, index=False)
                    return (sym, True, f"ok:{len(df)}")
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    return (sym, False, "failed")


if __name__ == "__main__":
    t0 = time.time()
    parse_ff5(os.path.join(BASE_DIR, "ff5_monthly.zip"), os.path.join(BASE_DIR, "ff5_us_monthly.parquet"))
    parse_ff5(os.path.join(BASE_DIR, "ff5_daily.zip"), os.path.join(BASE_DIR, "ff5_us_daily.parquet"))

    meta = pd.read_csv(os.path.join(BASE_DIR, "sp500_companies.csv"))
    meta.to_parquet(os.path.join(BASE_DIR, "sp500_meta.parquet"), index=False)
    syms = sorted(set(meta["Symbol"].astype(str).tolist()) | {"SPY"})
    print(f"Fetching {len(syms)} S&P 500 tickers (+SPY) via Sina US split-adjusted...", flush=True)

    ok, fail = 0, []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one, s): s for s in syms}
        for i, fut in enumerate(as_completed(futs), 1):
            sym, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail.append(sym)
            if i % 50 == 0 or i == len(syms):
                print(f"[SP500] {i}/{len(syms)} done (ok={ok}, fail={len(fail)})", flush=True)
    print(f"SP500 fetch COMPLETE in {time.time()-t0:.1f}s: ok={ok}, fail={len(fail)} ({fail[:10]})", flush=True)
