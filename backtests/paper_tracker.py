"""Smart-Money (NIFTY INDIA FPI 150) ₹2L Paper Portfolio & Month-End Rebalance Engine.

Features:
- Real whole-share (integer qty) NSE execution on ₹2,00,000 capital (₹25,000/slot).
- Live 1Y refresh from Yahoo Finance for all 150 FPI 150 stocks + ^NSEI (with >= 252d
  or >= 200d age guard) so Dec-31+ rebalances always use fresh market closes.
- `--rebalance`: Keeps existing Top-8 winners without churn, sells exits (deducting
  28.2 bps CNC sell charges & logging to `backtests/trade_history.csv`), and buys
  new entrants with remaining portfolio equity.
- Clean JSON-friendly helper functions used directly by `dashboard/app.py`.
"""

from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.angel_connector import fetch_angel_nse_quotes, is_angel_configured
from backtests.cloud_state import save_repo_files_batch
from backtests.multi_index_brutal_audit import INDEX_URLS, ensure_total_market_parquet, fetch_index_meta
from backtests.nse_calendar import ist_now, ist_today, is_nse_trading_day, last_trading_day_as_of_now, next_month_rebalance_info
from backtests.sector_calendar_rotation_audit import compute_sector_indices, save_sector_gated_signal_sheet
from backtests.swing_momentum_5y_audit import CNC_PROFILE


PAPER_CAPITAL = 200_000.0
CDSL_DP_CHARGE_INR = 15.93  # Normal discount broker CDSL DP fee (₹13.50 + 18% GST) per exited stock SELL
SIGNAL_CSV = ROOT / "backtests" / "live_signal_sheet.csv"
LEDGER_CSV = ROOT / "backtests" / "paper_ledger.csv"
HISTORY_CSV = ROOT / "backtests" / "trade_history.csv"
ORDER_BOOK_CSV = ROOT / "backtests" / "order_book.csv"
NAV_CSV = ROOT / "backtests" / "nav_history.csv"
SECTOR_CSV = ROOT / "backtests" / "sector_heatmap.csv"
META_JSON = ROOT / "backtests" / "paper_meta.json"


def _load_meta() -> dict:
    if META_JSON.exists():
        return json.loads(META_JSON.read_text(encoding="utf-8"))
    return {
        "starting_capital": PAPER_CAPITAL,
        "nifty_entry": 25280.40,
        "entry_date": "2026-12-24",
        "last_rebalance_date": "2026-12-24",
        "unallocated_cash_inr": 0.0,
        "regime": "RISK-ON",
    }


def _save_meta(meta: dict) -> None:
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _append_today_intraday_row(raw_df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Append today's IST close from 5m candles ONLY where official 1d close is missing/NaN."""
    now_ist = ist_now()
    today_d = now_ist.date()
    if not is_nse_trading_day(today_d) or (now_ist.hour, now_ist.minute) < (15, 25):
        return raw_df
    today_ts = pd.Timestamp(today_d)
    nse_tickers = [t for t in tickers if t.endswith(".NS") or t in ("^NSEI", "^INDIAVIX")]
    if not nse_tickers:
        return raw_df
    if today_ts in raw_df.index:
        missing = [c for c in nse_tickers if c in raw_df.columns and pd.isna(raw_df.loc[today_ts, c])]
        if not missing:
            return raw_df
    else:
        missing = [c for c in nse_tickers if c in raw_df.columns]
    if not missing:
        return raw_df
    try:
        m5 = yf.download(missing, period="2d", interval="5m", progress=False, auto_adjust=True, threads=True)["Close"]
        if isinstance(m5, pd.Series):
            m5 = m5.to_frame(name=missing[0])
        if m5.empty:
            return raw_df
        m5.index = pd.to_datetime(m5.index)
        if m5.index.tz is not None:
            m5.index = m5.index.tz_convert("Asia/Kolkata").tz_localize(None)
        today_rows = m5[m5.index.date == today_d]
        if today_rows.empty:
            return raw_df
        out = raw_df.copy()
        for col in missing:
            if col in today_rows.columns and not today_rows[col].dropna().empty:
                out.loc[today_ts, col] = float(today_rows[col].dropna().iloc[-1])
        return out.sort_index()
    except Exception:
        return raw_df


def _angel_effective_session_date() -> date:
    """Latest active/completed NSE trading date reflected by Angel One LTP quotes."""
    return last_trading_day_as_of_now()


def _overlay_angel_daily_bar(raw_df: pd.DataFrame, syms: list[str]) -> pd.DataFrame:
    """Overlay exact Angel One SmartAPI close/LTP onto the latest active NSE session row."""
    if not is_angel_configured():
        return raw_df
    try:
        aq = fetch_angel_nse_quotes(syms)
        if not aq.get("ok"):
            return raw_df
        eff_ts = pd.Timestamp(_angel_effective_session_date())
        # Never overwrite with an older date if raw_df already has a fresher bar
        if not raw_df.empty and pd.to_datetime(raw_df.index.max()) > eff_ts:
            return raw_df
        out = raw_df.copy()
        for sym, qv in aq["quotes"].items():
            col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
            if col in out.columns and qv["ltp"] > 0:
                out.loc[eff_ts, col] = float(qv["ltp"])
        return out.sort_index()
    except Exception:
        return raw_df


def refresh_fpi150_live_signals(use_live_yf: bool = False, write_csv: bool = True) -> tuple[pd.DataFrame, dict]:
    """Compute Leading-Sector + Max-2/Sector Top-8 signals on NIFTY INDIA FPI 150."""
    fpi_syms, ind_map = fetch_index_meta(INDEX_URLS["NIFTY INDIA FPI 150"])

    if use_live_yf:
        tickers = sorted({f"{s}.NS" for s in fpi_syms}) + ["^NSEI"]
        raw = yf.download(tickers, period="18mo", interval="1d", progress=False, auto_adjust=True, threads=True)["Close"]
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw = _append_today_intraday_row(raw, tickers)
        raw = _overlay_angel_daily_bar(raw, sorted(fpi_syms) + ["^NSEI"])
        nifty_c = raw["^NSEI"].dropna()
        stock_cols = [c for c in raw.columns if c != "^NSEI"]
        close_mat = raw[stock_cols].rename(columns=lambda c: c.replace(".NS", "")).ffill(limit=3)
    else:
        stocks_df, nifty_df = ensure_total_market_parquet(fpi_syms)
        stocks_df = stocks_df[stocks_df["Symbol"].isin(fpi_syms)].copy()
        close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
        nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    mature_cols = [c for c in close_mat.columns if close_mat[c].notna().sum() >= 252]
    close_mat = close_mat[mature_cols]

    sec_groups, sec_norm, sec_e200, sec_r20, sec_r60 = compute_sector_indices(close_mat, ind_map)
    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    n_close = float(nifty_c.iloc[-1])
    n_ema200 = float(nifty_e200.iloc[-1])
    regime_on = n_close > n_ema200
    nr20 = float(nifty_c.pct_change(20).iloc[-1])
    nr60 = float(nifty_c.pct_change(60).iloc[-1])

    leading_sectors = sorted([
        ind for ind in sec_groups
        if (float(sec_norm[ind].iloc[-1]) > float(sec_e200[ind].iloc[-1]))
        and ((float(sec_r20[ind].iloc[-1]) > nr20) or (float(sec_r60[ind].iloc[-1]) > nr60))
    ])

    sec_rows = []
    for ind in sec_groups:
        s_r20 = float(sec_r20[ind].iloc[-1]) * 100.0
        s_r60 = float(sec_r60[ind].iloc[-1]) * 100.0
        rs20 = (float(sec_r20[ind].iloc[-1]) - nr20) * 100.0
        rs60 = (float(sec_r60[ind].iloc[-1]) - nr60) * 100.0
        above = bool(float(sec_norm[ind].iloc[-1]) > float(sec_e200[ind].iloc[-1]))
        is_lead = above and (rs20 > 0 or rs60 > 0)
        sec_rows.append({
            "Sector": ind,
            "Stocks": len(sec_groups[ind]),
            "Above_EMA200": above,
            "Ret_20d_Pct": round(s_r20, 2),
            "Ret_60d_Pct": round(s_r60, 2),
            "RS20_Pct": round(rs20, 2),
            "RS60_Pct": round(rs60, 2),
            "Status": "LEADING" if is_lead else "LAGGING",
        })
    prev_sig_text = SIGNAL_CSV.read_text(encoding="utf-8") if (not write_csv and SIGNAL_CSV.exists()) else None
    if write_csv:
        pd.DataFrame(sec_rows).sort_values(["Status", "RS60_Pct"], ascending=[False, False]).to_csv(SECTOR_CSV, index=False)

    sheet = save_sector_gated_signal_sheet(close_mat, nifty_c, ind_map, top_k=8, max_per_sector=2, min_history_days=252)
    if not write_csv and prev_sig_text is not None:
        SIGNAL_CSV.write_text(prev_sig_text, encoding="utf-8")
    info = {
        "as_of": pd.to_datetime(close_mat.index[-1]).strftime("%Y-%m-%d"),
        "nifty_close": round(n_close, 2),
        "nifty_ema200": round(n_ema200, 2),
        "regime": "RISK-ON" if regime_on else "RISK-OFF",
        "leading_sectors": leading_sectors,
    }
    return sheet, info


def _buy_whole_shares(
    symbol: str, industry: str, entry_date: str, entry_px: float, target_alloc: float, reason: str = ""
) -> tuple[dict, float]:
    est_cost = CNC_PROFILE.compute_leg_cost(target_alloc, "buy")["total"]
    qty = max(0, math.floor((target_alloc - est_cost) / entry_px))
    gross_val = qty * entry_px
    buy_cost = CNC_PROFILE.compute_leg_cost(gross_val, "buy")["total"] if qty > 0 else 0.0
    while qty > 0 and (gross_val + buy_cost) > target_alloc:
        qty -= 1
        gross_val = qty * entry_px
        buy_cost = CNC_PROFILE.compute_leg_cost(gross_val, "buy")["total"] if qty > 0 else 0.0
    idle_cash = target_alloc - gross_val - buy_cost
    row = {
        "Symbol": symbol,
        "Industry": industry,
        "Entry_Date": entry_date,
        "Entry_Price": round(entry_px, 2),
        "Slot_Alloc_INR": round(target_alloc, 2),
        "Entry_Charges_INR": round(buy_cost, 2),
        "Qty": int(qty),
        "Idle_Cash_INR": round(idle_cash, 2),
        "Entry_Reason": reason or f"FPI 150 | Leading Sector ({industry}) | Close > EMA200",
        "Status": "OPEN",
    }
    return row, idle_cash


def _append_orders(new_orders: list[dict]) -> None:
    if not new_orders:
        return
    if ORDER_BOOK_CSV.exists():
        ob = pd.read_csv(ORDER_BOOK_CSV)
        max_id = 0
        if "Order_ID" in ob.columns and not ob.empty:
            for oid in ob["Order_ID"].astype(str):
                if oid.startswith("ORD-") and oid[4:].isdigit():
                    max_id = max(max_id, int(oid[4:]))
        next_num = max(len(ob), max_id) + 1
    else:
        ob = pd.DataFrame()
        next_num = 1
    stamped = []
    for offset, o in enumerate(new_orders):
        item = {"Order_ID": f"ORD-{next_num + offset:04d}", **o}
        stamped.append(item)
    out = pd.concat([ob, pd.DataFrame(stamped)], ignore_index=True) if not ob.empty else pd.DataFrame(stamped)
    out.to_csv(ORDER_BOOK_CSV, index=False)


def _ensure_order_book_seeded(open_df: pd.DataFrame, sig_df: pd.DataFrame) -> pd.DataFrame:
    if ORDER_BOOK_CSV.exists():
        return pd.read_csv(ORDER_BOOK_CSV)
    score_map = dict(zip(sig_df["Symbol"], sig_df["RiskAdj_Score"])) if not sig_df.empty else {}
    seed_orders = []
    for _, r in open_df.iterrows():
        sym = r["Symbol"]
        ind = r.get("Industry", "Unknown")
        qty = int(r["Qty"])
        px = float(r["Entry_Price"])
        gross = round(qty * px, 2)
        chg = float(r["Entry_Charges_INR"])
        sc = score_map.get(sym)
        sc_txt = f"Score {float(sc):.2f} | " if sc is not None else ""
        seed_orders.append({
            "Timestamp_IST": f"{str(r['Entry_Date'])[:10]} 15:26:00 IST",
            "Side": "BUY",
            "Symbol": sym,
            "Industry": ind,
            "Qty": qty,
            "Price_INR": round(px, 2),
            "Gross_INR": gross,
            "CNC_Charges_INR": round(chg, 2),
            "Net_INR": round(gross + chg, 2),
            "Status": "FILLED",
            "Reason": f"FPI 150 | Leading ({ind}) | {sc_txt}Close > EMA200 & Max 2/Sec",
        })
    _append_orders(seed_orders)
    return pd.read_csv(ORDER_BOOK_CSV) if ORDER_BOOK_CSV.exists() else pd.DataFrame()


def init_ledger_if_missing(reinit: bool = False) -> pd.DataFrame:
    if LEDGER_CSV.exists() and not reinit:
        return pd.read_csv(LEDGER_CSV)

    sig, info = refresh_fpi150_live_signals(use_live_yf=False)
    buys = sig[sig["Signal"].str.startswith("BUY")].copy()
    if buys.empty:
        raise ValueError("No active BUY slots in live_signal_sheet.csv (Regime may be RISK-OFF).")

    slot_cap = PAPER_CAPITAL / len(buys)
    rows = []
    orders = []
    for _, r in buys.iterrows():
        ind = r.get("Industry", "Unknown")
        sc = float(r.get("RiskAdj_Score", 0.0))
        reason = f"FPI 150 | Leading ({ind}) | Score {sc:.2f} | Close > EMA200 & Max 2/Sec"
        row, _ = _buy_whole_shares(r["Symbol"], ind, info["as_of"], float(r["Close"]), slot_cap, reason=reason)
        rows.append(row)
        gross = round(row["Qty"] * row["Entry_Price"], 2)
        orders.append({
            "Timestamp_IST": f"{info['as_of']} 15:26:00 IST",
            "Side": "BUY",
            "Symbol": row["Symbol"],
            "Industry": ind,
            "Qty": row["Qty"],
            "Price_INR": row["Entry_Price"],
            "Gross_INR": gross,
            "CNC_Charges_INR": row["Entry_Charges_INR"],
            "Net_INR": round(gross + row["Entry_Charges_INR"], 2),
            "Status": "FILLED",
            "Reason": reason,
        })

    ledger = pd.DataFrame(rows)
    ledger.to_csv(LEDGER_CSV, index=False)
    if ORDER_BOOK_CSV.exists() and reinit:
        ORDER_BOOK_CSV.unlink()
    _append_orders(orders)
    _save_meta({
        "starting_capital": PAPER_CAPITAL,
        "nifty_entry": info["nifty_close"],
        "entry_date": info["as_of"],
        "last_rebalance_date": info["as_of"],
        "unallocated_cash_inr": 0.0,
        "regime": info["regime"],
    })
    return ledger


def fetch_latest_closes(symbols: list[str]) -> dict[str, tuple[str, float, float]]:
    """Fetch 1Y daily closes (patched with live 5m close after 15:25 IST if 1d lags)."""
    tickers = [f"{s}.NS" for s in symbols] + ["^NSEI", "BZ=F", "^INDIAVIX"]
    raw = yf.download(tickers, period="18mo", interval="1d", progress=False, auto_adjust=True)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = _append_today_intraday_row(raw, tickers)
    nifty_s = raw["^NSEI"].dropna()
    as_of = nifty_s.index[-1].strftime("%Y-%m-%d")
    out = {}
    for sym in symbols + ["^NSEI", "BZ=F", "^INDIAVIX"]:
        col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
        if col not in raw.columns or raw[col].dropna().empty:
            out[sym] = (as_of, float("nan"), float("nan"))
            continue
        ser = raw[col].dropna()
        ltp = float(ser.iloc[-1])
        ema200 = float(ser.ewm(span=200, adjust=False).mean().iloc[-1])
        out[sym] = (ser.index[-1].strftime("%Y-%m-%d"), ltp, ema200)
    out["^NSEI"] = (as_of, out["^NSEI"][1], out["^NSEI"][2])

    # Overlay zero-lag Angel One SmartAPI close/LTP (always holds latest NSE session even overnight)
    if is_angel_configured():
        try:
            eff_str = _angel_effective_session_date().strftime("%Y-%m-%d")
            if eff_str >= as_of:
                aq = fetch_angel_nse_quotes(symbols + ["^NSEI", "^INDIAVIX"])
                if aq.get("ok"):
                    qmap = aq["quotes"]
                    for sym, qv in qmap.items():
                        if sym in out and qv["ltp"] > 0:
                            out[sym] = (eff_str, float(qv["ltp"]), out[sym][2])
        except Exception:
            pass
    return out


def _next_month_end_info(as_of_str: str, last_rebalance_str: str | None = None) -> dict:
    return next_month_rebalance_info(as_of_str, last_rebalance_str=last_rebalance_str)


def _update_nav_history(as_of: str, nav_inr: float, port_ret_pct: float, nifty_now: float, nifty_ret_pct: float, alpha_pct: float) -> list[dict]:
    seed_row = {
        "Date": "2026-12-24",
        "NAV_INR": 199726.19,
        "Port_Ret_Pct": -0.14,
        "NIFTY_Close": 25280.40,
        "NIFTY_Ret_Pct": 0.00,
        "Alpha_Pct": -0.14,
    }
    if NAV_CSV.exists():
        hist = pd.read_csv(NAV_CSV)
    else:
        hist = pd.DataFrame([seed_row])

    new_row = {
        "Date": as_of,
        "NAV_INR": round(nav_inr, 2),
        "Port_Ret_Pct": round(port_ret_pct, 2),
        "NIFTY_Close": round(nifty_now, 2),
        "NIFTY_Ret_Pct": round(nifty_ret_pct, 2),
        "Alpha_Pct": round(alpha_pct, 2),
    }
    hist = hist[hist["Date"] != as_of]
    hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True).sort_values("Date").reset_index(drop=True)
    hist.to_csv(NAV_CSV, index=False)
    return hist.to_dict("records")


def get_mtm_snapshot() -> dict:
    """Return full MTM portfolio, macro, EMA200 health, sector heatmap & history."""
    init_ledger_if_missing(reinit=False)
    if not SECTOR_CSV.exists():
        refresh_fpi150_live_signals(use_live_yf=False)
    meta = _load_meta()

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    open_df = con.execute(
        f"SELECT * FROM read_csv_auto('{LEDGER_CSV.as_posix()}') WHERE Status = 'OPEN'"
    ).fetchdf()
    con.close()

    syms = open_df["Symbol"].tolist() if not open_df.empty else []
    prices = fetch_latest_closes(syms)
    as_of, nifty_now, nifty_ema200 = prices["^NSEI"]
    _, brent_now, _ = prices["BZ=F"]
    _, vix_now, _ = prices["^INDIAVIX"]

    nifty_entry = float(meta.get("nifty_entry", 25280.40))
    nifty_ret_pct = ((nifty_now / nifty_entry) - 1.0) * 100.0

    mtm_rows = []
    tot_stock_val = 0.0
    tot_idle_cash = float(meta.get("unallocated_cash_inr", 0.0))
    tot_cost = 0.0

    for _, r in open_df.iterrows():
        sym = r["Symbol"]
        _, cur_px, ema200 = prices[sym]
        if math.isnan(cur_px) or cur_px <= 0:
            cur_px = float(r["Entry_Price"])
        qty = int(r["Qty"])
        idle = float(r["Idle_Cash_INR"])
        stock_val = qty * cur_px
        slot_val = stock_val + idle
        alloc = float(r["Slot_Alloc_INR"])
        pnl = slot_val - alloc
        pnl_pct = (pnl / alloc) * 100.0 if alloc > 0 else 0.0
        dist_e200 = ((cur_px / ema200) - 1.0) * 100.0 if ema200 and not math.isnan(ema200) else 0.0
        health = "BELOW EMA200" if dist_e200 < 0 else ("WATCH" if dist_e200 < 3.0 else "HEALTHY")

        tot_stock_val += stock_val
        tot_idle_cash += idle
        tot_cost += float(r["Entry_Charges_INR"])
        mtm_rows.append({
            "Symbol": sym,
            "Industry": r.get("Industry", ""),
            "Entry_Date": str(r["Entry_Date"])[:10],
            "Entry": float(r["Entry_Price"]),
            "LTP": round(cur_px, 2),
            "EMA200": round(ema200, 2) if not math.isnan(ema200) else None,
            "Dist_EMA200_Pct": round(dist_e200, 2),
            "Health": health,
            "Qty": qty,
            "Stock_INR": round(stock_val, 2),
            "Idle_INR": round(idle, 2),
            "Net_PnL_INR": round(pnl, 2),
            "Net_PnL_Pct": round(pnl_pct, 2),
        })

    start_cap = float(meta.get("starting_capital", PAPER_CAPITAL))
    tot_val = tot_stock_val + tot_idle_cash
    port_ret_pct = ((tot_val / start_cap) - 1.0) * 100.0
    alpha_pct = port_ret_pct - nifty_ret_pct

    nav_hist = _update_nav_history(as_of, tot_val, port_ret_pct, nifty_now, nifty_ret_pct, alpha_pct)
    sig_df = pd.read_csv(SIGNAL_CSV) if SIGNAL_CSV.exists() else pd.DataFrame()
    ob_df = _ensure_order_book_seeded(open_df, sig_df)
    reason_map = {}
    if not ob_df.empty:
        buy_ob = ob_df[ob_df["Side"] == "BUY"]
        reason_map = dict(zip(buy_ob["Symbol"], buy_ob["Reason"]))

    for h in mtm_rows:
        h["Reason"] = reason_map.get(h["Symbol"], f"FPI 150 | Leading ({h['Industry']}) | Close > EMA200")

    hist_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else pd.DataFrame()
    sec_df = pd.read_csv(SECTOR_CSV) if SECTOR_CSV.exists() else pd.DataFrame()

    return {
        "as_of": as_of,
        "starting_capital": round(start_cap, 2),
        "deployed_inr": round(tot_stock_val, 2),
        "idle_cash_inr": round(tot_idle_cash, 2),
        "entry_charges_inr": round(tot_cost, 2),
        "nav_inr": round(tot_val, 2),
        "port_ret_pct": round(port_ret_pct, 2),
        "nifty_entry": round(nifty_entry, 2),
        "nifty_now": round(nifty_now, 2),
        "nifty_ema200": round(nifty_ema200, 2),
        "nifty_ret_pct": round(nifty_ret_pct, 2),
        "alpha_pct": round(alpha_pct, 2),
        "brent_usd": round(brent_now, 2) if not math.isnan(brent_now) else None,
        "india_vix": round(vix_now, 2) if not math.isnan(vix_now) else None,
        "next_rebalance": _next_month_end_info(as_of, meta.get("last_rebalance_date")),
        "last_rebalance_date": meta.get("last_rebalance_date", "2026-12-24"),
        "regime": "RISK-ON" if nifty_now > nifty_ema200 else "RISK-OFF",
        "holdings": mtm_rows,
        "signals": sig_df.head(15).to_dict("records"),
        "sectors": sec_df.to_dict("records"),
        "nav_history": nav_hist,
        "order_book": ob_df.iloc[::-1].to_dict("records") if not ob_df.empty else [],
        "history": hist_df.to_dict("records"),
    }


def preview_rebalance() -> dict:
    """Non-mutating preview of what FPI 150 rebalance would Keep, Sell, Buy + Order Basket."""
    old_ledger = pd.read_csv(LEDGER_CSV) if LEDGER_CSV.exists() else pd.DataFrame()
    open_old = old_ledger[old_ledger["Status"] == "OPEN"].copy() if not old_ledger.empty else pd.DataFrame()
    meta = _load_meta()
    sig_df, info = refresh_fpi150_live_signals(use_live_yf=True, write_csv=False)
    buys = sig_df[sig_df["Signal"].str.startswith("BUY")].copy() if info["regime"] == "RISK-ON" else pd.DataFrame()
    target_syms = set(buys["Symbol"].tolist()) if not buys.empty else set()
    held_syms = set(open_old["Symbol"].tolist()) if not open_old.empty else set()
    freed_idle = float(open_old["Idle_Cash_INR"].sum()) if not open_old.empty and "Idle_Cash_INR" in open_old.columns else 0.0

    # Estimate exact broker basket quantities (ready for 3:25-3:29 PM or 3:31-3:36 PM CAS)
    basket: list[dict] = []
    cash_pool = float(meta.get("unallocated_cash_inr", 0.0)) + freed_idle
    kept_val = 0.0
    sell_rows = []
    buy_px_map = dict(zip(buys["Symbol"], buys["Close"])) if not buys.empty else {}
    all_px = fetch_latest_closes(sorted(held_syms | target_syms)) if (held_syms or target_syms) else {}
    for _, r in open_old.iterrows():
        s = r["Symbol"]
        px = float(all_px.get(s, (info["as_of"], float(r["Entry_Price"]), 0.0))[1])
        if math.isnan(px) or px <= 0:
            px = float(r["Entry_Price"])
        q = int(r["Qty"])
        if s in target_syms:
            kept_val += q * px
        else:
            cash_pool += max(0.0, q * px - 35.0)
            sell_rows.append({"Side": "SELL", "Symbol": s, "Est_Qty": q, "Est_Px": round(px, 2), "Est_Val": round(q * px, 2)})

    basket.extend(sell_rows)
    new_df = buys[~buys["Symbol"].isin(held_syms)] if not buys.empty else pd.DataFrame()
    if info["regime"] == "RISK-ON" and not new_df.empty:
        slot_cap = (cash_pool + kept_val) / max(len(target_syms), 1)
        per_cap = min(slot_cap, cash_pool / len(new_df))
        for _, br in new_df.iterrows():
            s = str(br["Symbol"])
            px = float(buy_px_map.get(s, br["Close"]))
            q = max(0, math.floor((per_cap * 0.998) / px)) if px > 0 else 0
            basket.append({"Side": "BUY", "Symbol": s, "Est_Qty": q, "Est_Px": round(px, 2), "Est_Val": round(q * px, 2)})

    return {
        "as_of": info["as_of"],
        "regime": info["regime"],
        "keep": sorted(held_syms & target_syms),
        "sell": sorted(held_syms - target_syms),
        "buy": [r["Symbol"] for _, r in new_df.iterrows()] if not new_df.empty else [],
        "freed_idle_inr": round(freed_idle, 2),
        "leading_sectors": info["leading_sectors"],
        "basket": basket,
    }


def rebalance_portfolio(sync_github: bool = False, force: bool = False, require_date: str | None = None) -> dict:
    """Run live FPI 150 scan and rebalance paper_ledger.csv (keeps continuing Top-8)."""
    init_ledger_if_missing(reinit=False)
    meta = _load_meta()
    old_ledger = pd.read_csv(LEDGER_CSV)
    open_old = old_ledger[old_ledger["Status"] == "OPEN"].copy()

    sig_df, info = refresh_fpi150_live_signals(use_live_yf=True, write_csv=True)
    rebal_dt = info["as_of"]
    if require_date and rebal_dt != require_date:
        return {
            "skipped": True,
            "reason": f"Waiting for {require_date} finalized close (feed gave {rebal_dt})",
            "rebalance_date": rebal_dt,
            "regime": info["regime"],
            "sold": [],
            "bought": [],
            "kept": open_old["Symbol"].tolist(),
            "leading_sectors": info["leading_sectors"],
            "snapshot": get_mtm_snapshot(),
        }
    if (not force) and str(meta.get("last_rebalance_date", "")) == rebal_dt:
        return {
            "skipped": True,
            "reason": f"Already rebalanced for {rebal_dt}",
            "rebalance_date": rebal_dt,
            "regime": info["regime"],
            "sold": [],
            "bought": [],
            "kept": open_old["Symbol"].tolist(),
            "leading_sectors": info["leading_sectors"],
            "snapshot": get_mtm_snapshot(),
        }

    buys = sig_df[sig_df["Signal"].str.startswith("BUY")].copy() if info["regime"] == "RISK-ON" else pd.DataFrame()
    target_syms = set(buys["Symbol"].tolist()) if not buys.empty else set()

    all_syms = sorted(set(open_old["Symbol"].tolist()) | target_syms)
    prices = fetch_latest_closes(all_syms)

    # 1. Sell exited positions & sweep idle cash from kept positions so no cash sits trapped
    cash_pool = float(meta.get("unallocated_cash_inr", 0.0))
    kept_rows = []
    closed_logs = []
    new_orders = []
    exec_ts = ist_now().strftime("%Y-%m-%d %H:%M:%S IST") if rebal_dt == ist_today().strftime("%Y-%m-%d") else f"{rebal_dt} 15:26:00 IST"

    for _, r in open_old.iterrows():
        sym = r["Symbol"]
        px = prices[sym][1]
        if math.isnan(px) or px <= 0:
            px = float(r["Entry_Price"])
        qty = int(r["Qty"])
        idle = float(r["Idle_Cash_INR"])
        if sym in target_syms:
            kd = r.to_dict()
            if idle > 0:
                cash_pool += idle
                kd["Slot_Alloc_INR"] = round(float(kd["Slot_Alloc_INR"]) - idle, 2)
                kd["Idle_Cash_INR"] = 0.0
            kept_rows.append(kd)
        else:
            gross_proc = qty * px
            sell_cost = (CNC_PROFILE.compute_leg_cost(gross_proc, "sell")["total"] + CDSL_DP_CHARGE_INR) if qty > 0 else 0.0
            net_proc = max(0.0, gross_proc - sell_cost)
            cash_pool += net_proc + idle
            cost_basis = qty * float(r["Entry_Price"]) + float(r["Entry_Charges_INR"])
            realized_pnl = net_proc - cost_basis
            ret_pct = ((net_proc / cost_basis) - 1.0) * 100.0 if cost_basis > 0 else 0.0
            exit_reason = "NIFTY <= EMA200 RISK-OFF Square-Off" if info["regime"] == "RISK-OFF" else "Rotated Out (Dropped from FPI 150 Leading Top-8)"
            new_orders.append({
                "Timestamp_IST": exec_ts,
                "Side": "SELL",
                "Symbol": sym,
                "Industry": r.get("Industry", ""),
                "Qty": qty,
                "Price_INR": round(px, 2),
                "Gross_INR": round(gross_proc, 2),
                "CNC_Charges_INR": round(sell_cost, 2),
                "Net_INR": round(net_proc, 2),
                "Status": "FILLED",
                "Reason": exit_reason,
            })
            closed_logs.append({
                "Symbol": sym,
                "Industry": r.get("Industry", ""),
                "Entry_Date": str(r["Entry_Date"])[:10],
                "Exit_Date": rebal_dt,
                "Entry_Price": float(r["Entry_Price"]),
                "Exit_Price": round(px, 2),
                "Qty": qty,
                "Total_Charges_INR": round(float(r["Entry_Charges_INR"]) + sell_cost, 2),
                "Realized_PnL_INR": round(realized_pnl, 2),
                "Net_Ret_Pct": round(ret_pct, 2),
                "Exit_Reason": exit_reason,
            })

    if closed_logs:
        new_hist = pd.DataFrame(closed_logs)
        if HISTORY_CSV.exists():
            old_hist = pd.read_csv(HISTORY_CSV)
            new_hist = pd.concat([old_hist, new_hist], ignore_index=True)
        new_hist.to_csv(HISTORY_CSV, index=False)

    # 2. Allocate cash pool across new entrants (equal target slot from total NAV)
    kept_syms = {r["Symbol"] for r in kept_rows}
    new_entrants = [r for _, r in buys.iterrows() if r["Symbol"] not in kept_syms] if not buys.empty else []
    sig_close_map = dict(zip(sig_df["Symbol"], sig_df["Close"])) if not sig_df.empty else {}

    def _safe_rebal_px(sym_name: str, fallback_val: float = 0.0) -> float:
        px_v = float(prices.get(sym_name, (rebal_dt, float("nan"), 0.0))[1])
        if math.isnan(px_v) or px_v <= 0:
            sig_v = float(sig_close_map.get(sym_name, float("nan")))
            px_v = sig_v if (not math.isnan(sig_v) and sig_v > 0) else fallback_val
        return px_v

    kept_stock_val = sum(
        int(r["Qty"]) * _safe_rebal_px(r["Symbol"], float(r["Entry_Price"])) + float(r["Idle_Cash_INR"])
        for r in kept_rows
    )
    total_nav = cash_pool + kept_stock_val

    if info["regime"] == "RISK-OFF" or not target_syms:
        new_ledger = pd.DataFrame(columns=old_ledger.columns)
        unalloc_cash = cash_pool
    else:
        slot_cap = total_nav / max(len(target_syms), 1)
        new_rows = list(kept_rows)
        avail_cash = cash_pool
        if new_entrants:
            per_new_cap = min(slot_cap, avail_cash / len(new_entrants))
            for r in new_entrants:
                sym = r["Symbol"]
                ind = r.get("Industry", "Unknown")
                sc = float(r.get("RiskAdj_Score", 0.0))
                px = _safe_rebal_px(sym, float(r.get("Close", 0.0)))
                if px <= 0:
                    continue
                buy_reason = f"FPI 150 | Leading ({ind}) | Score {sc:.2f} | Close > EMA200 & Max 2/Sec"
                row, idle_left = _buy_whole_shares(sym, ind, rebal_dt, px, per_new_cap, reason=buy_reason)
                if row["Qty"] <= 0:
                    continue
                spent = row["Qty"] * px + row["Entry_Charges_INR"]
                avail_cash -= spent
                row["Slot_Alloc_INR"] = round(spent, 2)
                row["Idle_Cash_INR"] = 0.0
                new_rows.append(row)
                gross_b = round(row["Qty"] * px, 2)
                new_orders.append({
                    "Timestamp_IST": exec_ts,
                    "Side": "BUY",
                    "Symbol": sym,
                    "Industry": ind,
                    "Qty": row["Qty"],
                    "Price_INR": round(px, 2),
                    "Gross_INR": gross_b,
                    "CNC_Charges_INR": row["Entry_Charges_INR"],
                    "Net_INR": round(gross_b + row["Entry_Charges_INR"], 2),
                    "Status": "FILLED",
                    "Reason": buy_reason,
                })
        unalloc_cash = avail_cash
        new_ledger = pd.DataFrame(new_rows)

    _append_orders(new_orders)

    new_ledger.to_csv(LEDGER_CSV, index=False)
    meta.update({
        "last_rebalance_date": rebal_dt,
        "unallocated_cash_inr": round(unalloc_cash, 2),
        "regime": info["regime"],
    })
    _save_meta(meta)
    snap = get_mtm_snapshot()

    sync_res = None
    if sync_github:
        batch = {}
        for p in (LEDGER_CSV, ORDER_BOOK_CSV, HISTORY_CSV, NAV_CSV, SIGNAL_CSV, SECTOR_CSV, META_JSON):
            if p.exists():
                batch[f"backtests/{p.name}"] = p.read_text(encoding="utf-8")
        if batch:
            sync_res = save_repo_files_batch(batch, f"Rebalance FPI 150 Portfolio ({rebal_dt} | {info['regime']})")

    return {
        "skipped": False,
        "rebalance_date": rebal_dt,
        "regime": info["regime"],
        "sold": [c["Symbol"] for c in closed_logs],
        "bought": [r["Symbol"] for r in new_entrants],
        "kept": sorted(kept_syms),
        "leading_sectors": info["leading_sectors"],
        "orders": new_orders,
        "snapshot": snap,
        "sync": sync_res,
    }


def main() -> None:
    if "--rebalance" in sys.argv:
        res = rebalance_portfolio()
        print(f"=== REBALANCE COMPLETE ({res['rebalance_date']} | {res['regime']}) ===")
        print(f"Kept: {res['kept']} | Sold: {res['sold']} | Bought: {res['bought']}")
        snap = res["snapshot"]
    else:
        init_ledger_if_missing(reinit="--reinit" in sys.argv)
        snap = get_mtm_snapshot()

    print(f"\n=== SMART MONEY (NIFTY INDIA FPI 150) TOP-8 PAPER TRACKER (As Of {snap['as_of']}) ===")
    print(f"Regime          : {snap['regime']} | Last Rebalance: {snap['last_rebalance_date']}")
    print(f"Starting Capital: ₹{snap['starting_capital']:,.2f} (Deployed: ₹{snap['deployed_inr']:,.2f} | Idle Cash: ₹{snap['idle_cash_inr']:,.2f} | Entry CNC: ₹{snap['entry_charges_inr']:,.2f})")
    print(f"Current NAV     : ₹{snap['nav_inr']:,.2f} ({snap['port_ret_pct']:+.2f}%)")
    print(f"NIFTY Benchmark : {snap['nifty_now']:,.2f} ({snap['nifty_ret_pct']:+.2f}% vs {snap['nifty_entry']:,.2f})")
    print(f"Portfolio Alpha : {snap['alpha_pct']:+.2f}%\n")
    if snap["holdings"]:
        print(pd.DataFrame(snap["holdings"]).to_string(index=False))
    else:
        print("100% CASH (RISK-OFF DEFENSE)")


if __name__ == "__main__":
    main()
