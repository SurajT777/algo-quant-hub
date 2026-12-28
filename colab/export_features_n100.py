"""Phase 4 Local Exporter: DuckDB + Parquet Zero-Leakage Feature Dataset for Colab T4.

Computes strictly causal monthly rebalance features on NIFTY 100 (stock, NSE Industry
sector, and market/VIX regime) from `nifty100_daily_5y.parquet` using DuckDB
(`SET memory_limit='4GB';`) and saves `colab/n100_features_v1.parquet` with exact
`entry_date` / `exit_date` metadata for Purged Walk-Forward CV in Google Colab Free T4.
"""

from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.multi_index_brutal_audit import INDEX_URLS, ensure_total_market_parquet, fetch_index_meta
from backtests.nifty100_momentum_5y import ensure_nifty100_parquet
from backtests.orb_v4_nifty_audit import _clean_yf
from backtests.sector_calendar_rotation_audit import compute_sector_indices, fetch_industry_map


CNC_RT_COST = 0.002822  # 28.22 bps NSE Equity Delivery round-trip cost


def compute_rsi(series: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def main() -> None:
    universe = "fpi150" if "--universe=fpi150" in sys.argv or ("--universe" in sys.argv and "fpi150" in sys.argv) else "n100"
    if universe == "fpi150":
        fpi_syms, industry_map = fetch_index_meta(INDEX_URLS["NIFTY INDIA FPI 150"])
        stocks_df, nifty_df = ensure_total_market_parquet(fpi_syms)
        stocks_df = stocks_df[stocks_df["Symbol"].isin(fpi_syms)].copy()
        out_parquet = ROOT / "colab" / "fpi150_features_v1.parquet"
    else:
        stocks_df, nifty_df = ensure_nifty100_parquet()
        industry_map = fetch_industry_map()
        out_parquet = ROOT / "colab" / "n100_features_v1.parquet"

    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    dates = close_mat.index
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(dates).ffill()
    nifty_o = nifty_df.set_index("Datetime")["Open"].reindex(dates).ffill()

    vix_raw = _clean_yf(yf.download("^INDIAVIX", period="5y", interval="1d", progress=False, auto_adjust=False))
    vix_raw["Datetime"] = pd.to_datetime(vix_raw["Datetime"]).dt.tz_localize(None)
    vix_s = vix_raw.set_index("Datetime")["Close"].reindex(dates).ffill()

    # Causal Stock Features
    ret5 = close_mat.pct_change(5, fill_method=None)
    ret21 = close_mat.pct_change(21, fill_method=None)
    ret63 = close_mat.pct_change(63, fill_method=None)
    ret126 = close_mat.pct_change(126, fill_method=None)
    dret = close_mat.pct_change(fill_method=None)
    vol21 = dret.rolling(21).std() * np.sqrt(252)
    vol63 = dret.rolling(63).std() * np.sqrt(252)
    vol_ratio = vol21 / vol63.replace(0.0, np.nan)
    risk_adj_mom = ret126 / vol63.replace(0.0, np.nan)

    e20 = close_mat.ewm(span=20, adjust=False).mean()
    e50 = close_mat.ewm(span=50, adjust=False).mean()
    e200 = close_mat.ewm(span=200, adjust=False).mean()
    dist_e20 = close_mat / e20 - 1.0
    dist_e50 = close_mat / e50 - 1.0
    dist_e200 = close_mat / e200 - 1.0
    rsi14 = compute_rsi(close_mat, 14)

    # Sector & Market Regime Features
    sec_groups, sec_norm, sec_e200, sec_r20, sec_r60 = compute_sector_indices(close_mat, industry_map)
    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    nifty_dist_e200 = nifty_c / nifty_e200 - 1.0
    nifty_r20 = nifty_c.pct_change(20)
    nifty_r60 = nifty_c.pct_change(60)
    breadth_e200 = (close_mat > e200).mean(axis=1)

    # Calendar month-end indices after 200d warmup
    rebal_indices = [i for i in range(200, len(dates) - 1) if dates[i].month != dates[i + 1].month]

    rows = []
    for k in range(len(rebal_indices) - 1):
        i = rebal_indices[k]
        i_next = rebal_indices[k + 1]
        entry_idx = i + 1
        exit_idx = i_next + 1
        if exit_idx >= len(dates):
            break

        rebal_dt = dates[i]
        entry_dt = dates[entry_idx]
        exit_dt = dates[exit_idx]

        nifty_fwd_ret = float(nifty_o.iloc[exit_idx] / nifty_o.iloc[entry_idx] - 1.0)
        elig_scores = risk_adj_mom.iloc[i][(close_mat.iloc[i] > e200.iloc[i]) & (ret126.iloc[i] > 0)].dropna()
        if elig_scores.empty:
            continue
        rank_pct_map = elig_scores.rank(pct=True).to_dict()

        for sym in elig_scores.index:
            px_in = float(open_mat[sym].iloc[entry_idx])
            px_out = float(open_mat[sym].iloc[exit_idx])
            if np.isnan(px_in) or np.isnan(px_out) or px_in <= 0:
                continue

            ind = industry_map.get(sym, "Other")
            s_above_e200 = int(float(sec_norm[ind].iloc[i]) > float(sec_e200[ind].iloc[i]))
            s_rs20 = float(sec_r20[ind].iloc[i] - nifty_r20.iloc[i])
            s_rs60 = float(sec_r60[ind].iloc[i] - nifty_r60.iloc[i])
            sec_leading = int(s_above_e200 == 1 and (s_rs20 > 0 or s_rs60 > 0))

            fwd_net_ret = (px_out / px_in) - 1.0 - CNC_RT_COST
            y_beat_nifty = int((fwd_net_ret > nifty_fwd_ret) and (fwd_net_ret > 0.0))

            rows.append({
                "rebal_date": rebal_dt,
                "entry_date": entry_dt,
                "exit_date": exit_dt,
                "symbol": sym,
                "industry": ind,
                "ret_5d": float(ret5[sym].iloc[i]),
                "ret_21d": float(ret21[sym].iloc[i]),
                "ret_63d": float(ret63[sym].iloc[i]),
                "ret_126d": float(ret126[sym].iloc[i]),
                "vol_21d": float(vol21[sym].iloc[i]),
                "vol_63d": float(vol63[sym].iloc[i]),
                "vol_ratio_21_63": float(vol_ratio[sym].iloc[i]),
                "risk_adj_mom_126": float(risk_adj_mom[sym].iloc[i]),
                "mom_rank_pct": float(rank_pct_map[sym]),
                "dist_ema20": float(dist_e20[sym].iloc[i]),
                "dist_ema50": float(dist_e50[sym].iloc[i]),
                "dist_ema200": float(dist_e200[sym].iloc[i]),
                "rsi_14": float(rsi14[sym].iloc[i]),
                "sec_above_ema200": s_above_e200,
                "sec_rs20": s_rs20,
                "sec_rs60": s_rs60,
                "sec_leading": sec_leading,
                "nifty_dist_ema200": float(nifty_dist_e200.iloc[i]),
                "nifty_ret_20d": float(nifty_r20.iloc[i]),
                "nifty_ret_60d": float(nifty_r60.iloc[i]),
                "india_vix": float(vix_s.iloc[i]) if not np.isnan(vix_s.iloc[i]) else 15.0,
                "breadth_above_ema200": float(breadth_e200.iloc[i]),
                "fwd_net_ret": float(fwd_net_ret),
                "fwd_nifty_ret": nifty_fwd_ret,
                "y_beat_nifty": y_beat_nifty,
            })

    feat_df = pd.DataFrame(rows).dropna().reset_index(drop=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_parquet, index=False)

    # Verify with DuckDB (4GB cap)
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    summary = con.execute(f"""
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT rebal_date) AS months,
               COUNT(DISTINCT symbol) AS symbols,
               ROUND(AVG(y_beat_nifty) * 100, 2) AS pos_label_pct,
               ROUND(AVG(fwd_net_ret) * 100, 2) AS avg_fwd_net_pct
        FROM '{out_parquet.as_posix()}'
    """).fetchdf()
    con.close()

    print(f"=== PHASE 4 FEATURE DATASET ({universe.upper()}) EXPORTED -> {out_parquet} ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
