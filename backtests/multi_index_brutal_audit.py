"""Brutal Multi-Index Comparison Across NSE Broad Market & Smart-Money Indices.

Caches 5Y adjusted daily Open/Close for ~750 NIFTY Total Market stocks once in
`nifty_total_market_5y.parquet` via DuckDB (`SET memory_limit='4GB';`), then runs
Calendar Month-End + Leading Sector + Max 2/Sector (Post-20% STCG Tax) across:
- NIFTY 50, NIFTY 100, NIFTY 200, NIFTY LARGEMIDCAP 250, NIFTY MIDCAP 150
- NIFTY INDIA FPI 150 (Smart Money FPI favorites)
- NIFTY500 MULTICAP 50:25:25
- NIFTY TOTAL MARKET (~750 stocks)
Plus 50 bps slippage stress on broader indices and FPI-150 live Top-8 picks.
"""

import io
from pathlib import Path
import sys
import urllib.request
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.brutal_stress_audit import brutal_metrics
from backtests.ema_cost_audit import STARTING_CAPITAL
from backtests.sector_calendar_rotation_audit import (
    compute_sector_indices,
    run_calendar_sector_rotation,
)


PARQUET_TM = ROOT / "nifty_total_market_5y.parquet"

INDEX_URLS = {
    "NIFTY 50":                 "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "NIFTY 100":                "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "NIFTY 200":                "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "NIFTY MIDCAP 150":         "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
    "NIFTY LARGEMIDCAP 250":    "https://www.niftyindices.com/IndexConstituent/ind_niftylargemidcap250list.csv",
    "NIFTY INDIA FPI 150":      "https://www.niftyindices.com/IndexConstituent/ind_niftyIndiaFPI150_list.csv",
    "NIFTY500 MULTICAP 50:25:25":"https://www.niftyindices.com/IndexConstituent/ind_nifty500Multicap502525_list.csv",
    "NIFTY TOTAL MARKET":       "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
}


def fetch_index_meta(url: str) -> tuple[set[str], dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    df = df[df["Symbol"].notna()].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df = df[~df["Symbol"].str.contains("Dummy", case=False, na=False)]
    syms = set(df["Symbol"])
    ind_map = dict(zip(df["Symbol"], df["Industry"].astype(str).str.strip()))
    return syms, ind_map


def ensure_total_market_parquet(all_syms: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not PARQUET_TM.exists():
        yf_tickers = sorted({f"{s}.NS" for s in all_syms}) + ["^NSEI"]
        # Download in chunks of 200 to keep VivoBook 16GB RAM lean and avoid Yahoo throttling
        records = []
        chunk_size = 200
        for start in range(0, len(yf_tickers), chunk_size):
            batch = yf_tickers[start : start + chunk_size]
            raw = yf.download(batch, period="5y", interval="1d", progress=False, auto_adjust=True, threads=True)
            opens = raw["Open"].copy()
            closes = raw["Close"].copy()
            if isinstance(opens, pd.Series):
                opens = opens.to_frame(name=batch[0])
                closes = closes.to_frame(name=batch[0])
            opens.index = pd.to_datetime(opens.index).tz_localize(None)
            closes.index = pd.to_datetime(closes.index).tz_localize(None)

            for col in closes.columns:
                sym = col.replace(".NS", "") if col.endswith(".NS") else col
                sub = pd.DataFrame({
                    "Datetime": closes.index,
                    "Symbol": sym,
                    "Open": opens[col].to_numpy(),
                    "Close": closes[col].to_numpy(),
                }).dropna()
                if len(sub) < 250:
                    continue
                daily_jump = sub["Close"].pct_change().dropna()
                if sym != "^NSEI" and ((daily_jump > 0.65).any() or (daily_jump < -0.50).any()):
                    continue
                records.append(sub)

        full = pd.concat(records, ignore_index=True)
        full.to_parquet(PARQUET_TM, index=False)

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df = con.execute(f"SELECT * FROM '{PARQUET_TM.as_posix()}' ORDER BY Datetime, Symbol ASC").fetchdf()
    con.close()

    nifty_df = df[df["Symbol"] == "^NSEI"].sort_values("Datetime").reset_index(drop=True)
    stocks_df = df[df["Symbol"] != "^NSEI"].copy()
    return stocks_df, nifty_df


def main() -> None:
    index_members: dict[str, set[str]] = {}
    master_ind_map: dict[str, str] = {}
    all_syms: set[str] = set()

    for name, url in INDEX_URLS.items():
        syms, imap = fetch_index_meta(url)
        index_members[name] = syms
        master_ind_map.update(imap)
        all_syms |= syms

    stocks_df, nifty_df = ensure_total_market_parquet(all_syms)
    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    nifty_eq = STARTING_CAPITAL * (nifty_c / nifty_c.iloc[200])
    results = [brutal_metrics("Benchmark: NIFTY 50 Index", nifty_eq, [])]
    extra_info = {results[0]["name"]: (50, 0.0)}

    for idx_name, syms in index_members.items():
        cols = [c for c in close_mat.columns if c in syms]
        cm, om = close_mat[cols], open_mat[cols]
        # Run 28.2 bps base for all, plus 50 bps stress for broad/mid/FPI universes
        slip_modes = [(28.2, 0.0, "")]
        if idx_name in ("NIFTY INDIA FPI 150", "NIFTY500 MULTICAP 50:25:25", "NIFTY TOTAL MARKET"):
            slip_modes.append((50.0, 10.9, " [50bps]"))

        for bps_lbl, extra_bps, suffix in slip_modes:
            lbl = f"{idx_name}{suffix}"
            eq, tr, tax = run_calendar_sector_rotation(
                cm, om, nifty_c, master_ind_map,
                top_k=8, use_calendar_month_end=True, max_per_sector=2,
                require_leading_sector=True, cash_annual_yield=0.065, stcg_rate=0.20,
                extra_leg_slippage_bps=extra_bps,
            )
            m = brutal_metrics(lbl, eq, tr)
            results.append(m)
            extra_info[lbl] = (len(cols), tax)

    print("=== BRUTAL MULTI-INDEX AUDIT (CALENDAR MONTH-END + LEADING SECTOR + MAX 2/SEC, POST-20% STCG) ===")
    print("Note: Uses current Dec-2026 constituent lists retroactively over 5Y (survivorship caveat applies).\n")
    hdr = f"{'Index / Universe':<36} {'Stks':>4} {'CAGR %':>7} {'MaxDD':>7} {'Sharpe':>6} {'Sortino':>7} {'Calmar':>6} {'OOS %':>7} {'Worst12M':>9}"
    print(hdr)
    print("-" * len(hdr))
    for m in results:
        n_stks, _ = extra_info[m["name"]]
        print(
            f"{m['name']:<36} "
            f"{n_stks:>4d} "
            f"{m['cagr']:>+6.2f}% "
            f"{m['max_dd']:>6.2f}% "
            f"{m['sharpe']:>6.2f} "
            f"{m['sortino']:>7.2f} "
            f"{m['calmar']:>6.2f} "
            f"{m['ret_r']:>+6.2f}% "
            f"{m['worst_12m']:>+8.2f}%"
        )

    base_only = [m for m in results[1:] if "[50bps]" not in m["name"]]
    best_r = max(base_only, key=lambda x: x["sharpe"])
    worst_r = min(base_only, key=lambda x: x["sharpe"])
    print(f"\nBEST  (Risk-Adj): {best_r['name']} -> CAGR {best_r['cagr']:+.2f}%, Sharpe {best_r['sharpe']:.2f}, Calmar {best_r['calmar']:.2f}, OOS {best_r['ret_r']:+.2f}%")
    print(f"WORSE (Risk-Adj): {worst_r['name']} -> CAGR {worst_r['cagr']:+.2f}%, Sharpe {worst_r['sharpe']:.2f}, Calmar {worst_r['calmar']:.2f}, OOS {worst_r['ret_r']:+.2f}%")

    # Print Dec-24 Top-8 picks specifically for NIFTY INDIA FPI 150 (Smart Money FPIs)
    fpi_cols = [c for c in close_mat.columns if c in index_members["NIFTY INDIA FPI 150"]]
    cm_fpi = close_mat[fpi_cols]
    sec_g, snm, se200, sr20, sr60 = compute_sector_indices(cm_fpi, master_ind_map)
    nr20, nr60 = float(nifty_c.pct_change(20).iloc[-1]), float(nifty_c.pct_change(60).iloc[-1])
    leading_fpi = {ind for ind in sec_g if (float(snm[ind].iloc[-1]) > float(se200[ind].iloc[-1])) and ((float(sr20[ind].iloc[-1]) > nr20) or (float(sr60[ind].iloc[-1]) > nr60))}
    e200 = cm_fpi.ewm(span=200, adjust=False).mean().iloc[-1]
    r126 = cm_fpi.pct_change(126, fill_method=None).iloc[-1]
    v63 = (cm_fpi.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)).iloc[-1]
    sc = (r126 / v63.replace(0.0, np.nan)).dropna()
    elig = sc[(cm_fpi.iloc[-1] > e200) & (r126 > 0)].sort_values(ascending=False)

    print("\n--- SMART MONEY (NIFTY INDIA FPI 150) TOP-8 PICKS AS OF 2026-12-24 ---")
    picks, cnt = [], {}
    for sym, val in elig.items():
        ind = master_ind_map.get(sym, "Other")
        if ind not in leading_fpi or cnt.get(ind, 0) >= 2:
            continue
        picks.append({
            "Rank": len(picks) + 1,
            "Symbol": sym,
            "Industry": ind,
            "Close": round(float(cm_fpi[sym].iloc[-1]), 2),
            "Ret_126d_%": round(float(r126[sym] * 100.0), 2),
            "Vol_63d_%": round(float(v63[sym] * 100.0), 2),
            "Score": round(float(val), 2),
        })
        cnt[ind] = cnt.get(ind, 0) + 1
        if len(picks) >= 8:
            break
    print(pd.DataFrame(picks).to_string(index=False))


if __name__ == "__main__":
    main()
