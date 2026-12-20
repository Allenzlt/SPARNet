"""
01_fetch_ashare.py (Fast, zero-login Sina A-share hfq downloader via AkShare)
Downloads backward-adjusted (hfq) daily OHLCV + true exchange amount + outstanding_share + turnover
for all 2,296 unique CSI 300 / CSI 500 / CSI 1000 constituents (2012-01-01 to 2025-12-31).
Preserves already-downloaded Baostock files and resumes cleanly.
"""
import os
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import akshare as ak

BASE_DIR = os.path.join(os.environ.get("SPARNET_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
DAILY_DIR = os.path.join(BASE_DIR, "ashare_daily")
os.makedirs(DAILY_DIR, exist_ok=True)


def fetch_one(bs_code):
    # bs_code like 'sh.600519' -> sina symbol 'sh600519'
    out_path = os.path.join(DAILY_DIR, f"{bs_code.replace('.', '_')}.parquet")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 400:
        return (bs_code, True, "cached")
    sina_sym = bs_code.replace(".", "")
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_hist_sina(
                symbol=sina_sym, start_date="20120101", end_date="20251231", adjust="hfq"
            )
            if df is not None and len(df) > 0:
                df = df.copy()
                df["code"] = bs_code
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                if "turnover" in df.columns and "turn" not in df.columns:
                    # Convert decimal turnover to percentage to match Baostock convention
                    df["turn"] = pd.to_numeric(df["turnover"], errors="coerce") * 100.0
                df["tradestatus"] = "1"
                df["isST"] = "0"
                df.to_parquet(out_path, index=False)
                return (bs_code, True, f"ok:{len(df)}")
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return (bs_code, False, "fail")


if __name__ == "__main__":
    t0 = time.time()
    with open(os.path.join(BASE_DIR, "ashare_all_codes.json")) as f:
        all_codes = json.load(f)
    df500 = pd.read_parquet(os.path.join(BASE_DIR, "csi500_constituents_pit.parquet"))
    df300 = pd.read_parquet(os.path.join(BASE_DIR, "csi300_constituents_pit.parquet"))
    prio = sorted(set(df500["code"]) | set(df300["code"]))
    rest = [c for c in all_codes if c not in set(prio)]
    ordered = prio + rest
    print(f"Fetching {len(ordered)} A-share stocks via Sina hfq (8 threads)...", flush=True)

    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, c): c for c in ordered}
        for i, fut in enumerate(as_completed(futs), 1):
            _, s, _ = fut.result()
            if s:
                ok += 1
            else:
                fail += 1
            if i % 100 == 0 or i == len(ordered):
                print(f"[ASHARE] {i}/{len(ordered)} done (ok={ok}, fail={fail}, elapsed={time.time()-t0:.1f}s)", flush=True)
    print(f"A-share fetch COMPLETE in {time.time()-t0:.1f}s: ok={ok}, fail={fail}", flush=True)
