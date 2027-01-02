"""6-Year NIFTY Hedged Option Selling Stress Audit (Lot Size = 65, 0% Naked).

Strictly defined-risk credit spreads & iron condors on NIFTY 50 (India VIX >= 22
panic skip), using DuckDB + Parquet (4GB limit), zero-lookahead t-1 regime
selection, live NSE `fo_mktlots.csv` lot-size lookup (fallback 65), and full
Indian NSE Equity Options brokerage + statutory charges + spread slippage.

Strategies tested across Bullish, Bearish, and Sideways Consolidation regimes:
  - Bullish  (Close > EMA50 & SuperTrend(10,1) Up & ADX >= 18): Bull Put Spread
  - Bearish  (Close < EMA50 & SuperTrend(10,1) Dn & ADX >= 18): Bear Call Spread
  - Sideways (Consolidation / ADX < 20):                      Iron Condor
"""

import json
import math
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

from backtests.orb_v4_nifty_audit import _clean_yf, compute_supertrend, compute_wilder_atr


PARQUET_6Y = ROOT / "nifty_vix_6y.parquet"
CAPITAL = 200_000.0
DEFAULT_NIFTY_LOT = 65  # NSE Circular NSE/FAOP/70616 (Dec-2026 / Jan-2027)


def fetch_live_nifty_lot_size() -> int:
    """Fetch current NIFTY lot size directly from NSE `fo_mktlots.csv`."""
    url = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        text = urllib.request.urlopen(req, timeout=5).read().decode("utf-8", "ignore")
        for line in text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[1] == "NIFTY" and parts[2].isdigit():
                return int(parts[2])
    except Exception:
        pass
    return DEFAULT_NIFTY_LOT


def ensure_6y_nifty_vix_parquet() -> pd.DataFrame:
    """Download 7y ^NSEI + ^INDIAVIX (1y EMA/ADX warmup + 6y OOS) and store in Parquet."""
    if not PARQUET_6Y.exists():
        n_df = yf.download("^NSEI", period="7y", interval="1d", progress=False, auto_adjust=True)
        n_df = _clean_yf(n_df)
        n_df["Datetime"] = pd.to_datetime(n_df["Datetime"]).dt.tz_localize(None)

        v_df = yf.download("^INDIAVIX", period="7y", interval="1d", progress=False, auto_adjust=True)
        v_df = _clean_yf(v_df)[["Datetime", "Close"]].rename(columns={"Close": "VIX"})
        v_df["Datetime"] = pd.to_datetime(v_df["Datetime"]).dt.tz_localize(None)

        merged = pd.merge(n_df, v_df, on="Datetime", how="left").sort_values("Datetime")
        merged["VIX"] = merged["VIX"].ffill().bfill().fillna(15.0)
        merged.to_parquet(PARQUET_6Y, index=False)

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df = con.execute(f"SELECT * FROM '{PARQUET_6Y.as_posix()}' ORDER BY Datetime ASC").fetchdf()
    con.close()
    return df


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot: float, strike: float, t_years: float, iv: float, kind: str, r: float = 0.065) -> float:
    """Black-Scholes European option price for NIFTY weekly proxy."""
    if t_years <= 1e-6:
        return max(0.0, spot - strike) if kind == "CE" else max(0.0, strike - spot)
    vol = max(0.08, iv)
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (r + 0.5 * vol * vol) * t_years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    if kind == "CE":
        return max(0.05, spot * norm_cdf(d1) - strike * math.exp(-r * t_years) * norm_cdf(d2))
    return max(0.05, strike * math.exp(-r * t_years) * norm_cdf(-d2) - spot * norm_cdf(-d1))


def compute_adx(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr = compute_wilder_atr(high, low, close, period).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1 / period, adjust=False).mean().to_numpy()


def _live_opt_rates() -> tuple[float, float, float, float, float]:
    """Read Finance Act 2026 / Post-Budget editable Option STT & statutory rates safely."""
    brok, stt_p, exch_p, stamp_p, slip_p = 20.0, 0.15, 0.03503, 0.003, 0.0075
    cfg_p = ROOT / "backtests" / "tax_charges_config.json"
    if cfg_p.exists():
        try:
            raw = json.loads(cfg_p.read_text(encoding="utf-8"))
            brok = float(raw.get("opt_brok_per_leg", brok))
            stt_p = float(raw.get("opt_stt_sell_pct", stt_p))
            exch_p = float(raw.get("opt_exch_txn_pct", exch_p))
            stamp_p = float(raw.get("opt_stamp_buy_pct", stamp_p))
        except Exception:
            pass
    return brok, stt_p / 100.0, exch_p / 100.0, stamp_p / 100.0, slip_p


def nse_option_leg_cost(premium_value: float, side: str, qty: int) -> float:
    """Real Indian NSE Equity Options cost per executed leg (Finance Act 2026: 0.15% Sell STT)."""
    brok, stt_r, exch_r, stamp_r, slip_r = _live_opt_rates()
    stt = premium_value * stt_r if side == "sell" else 0.0
    exch = premium_value * exch_r
    sebi = premium_value * 0.000001
    stamp = premium_value * stamp_r if side == "buy" else 0.0
    gst = 0.18 * (brok + exch + sebi)
    slip = max(0.5 * qty, premium_value * slip_r)
    return brok + stt + exch + sebi + stamp + gst + slip


def _round50(px: float) -> float:
    return round(px / 50.0) * 50.0


def run_6y_audit(df: pd.DataFrame, lot_size: int, manage_exits: bool = True, use_tp: bool = True, wing_width: float = 300.0) -> dict:
    """Run non-overlapping 5-trading-day hedged option cycles over the last 6 years."""
    df = df.copy()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["ST"] = compute_supertrend(df["High"], df["Low"], df["Close"], length=10, mult=1.0)  # -1 = uptrend, +1 = downtrend
    df["ADX"] = compute_adx(df, period=14)

    cutoff = df["Datetime"].max() - pd.DateOffset(years=6)
    start_idx = int(df[df["Datetime"] >= cutoff].index[0])
    start_idx = max(start_idx, 210)

    equity = CAPITAL
    peak = CAPITAL
    max_dd = 0.0
    trades = []
    eq_curve = [{"Date": df.loc[start_idx, "Datetime"], "Equity": equity}]

    i = start_idx
    n = len(df)

    while i + 5 < n:
        # Strict t-1 signals (Zero Lookahead)
        prev = df.iloc[i - 1]
        vix = float(prev["VIX"])
        c_prev = float(prev["Close"])
        e50 = float(prev["EMA50"])
        e200 = float(prev["EMA200"])
        st_dir = int(prev["ST"])
        adx = float(prev["ADX"])

        if vix >= 22.0:
            i += 5
            eq_curve.append({"Date": df.loc[min(i, n - 1), "Datetime"], "Equity": equity})
            continue

        if c_prev > e50 and c_prev > e200 and st_dir == -1 and adx >= 18.0:
            regime = "BULLISH"
        elif c_prev < e50 and st_dir == 1 and adx >= 18.0:
            regime = "BEARISH"
        else:
            regime = "SIDEWAYS"

        spot0 = float(df.iloc[i]["Open"])
        t0_yr = 5.0 / 252.0
        iv_base = min(0.55, max(0.095, (vix / 100.0) * 1.08))
        exp_move = spot0 * (vix / 100.0) * math.sqrt(t0_yr)

        legs = []  # (kind, side, strike, entry_prem, iv_used)
        if regime == "BULLISH":
            k_short = _round50(spot0 - 0.70 * exp_move)
            k_long = k_short - wing_width
            p_s = bs_price(spot0, k_short, t0_yr, iv_base * 1.05, "PE")
            p_l = bs_price(spot0, k_long, t0_yr, iv_base * 1.12, "PE")
            legs = [("PE", "sell", k_short, p_s, iv_base * 1.05), ("PE", "buy", k_long, p_l, iv_base * 1.12)]
        elif regime == "BEARISH":
            k_short = _round50(spot0 + 0.70 * exp_move)
            k_long = k_short + wing_width
            p_s = bs_price(spot0, k_short, t0_yr, iv_base * 0.98, "CE")
            p_l = bs_price(spot0, k_long, t0_yr, iv_base * 1.04, "CE")
            legs = [("CE", "sell", k_short, p_s, iv_base * 0.98), ("CE", "buy", k_long, p_l, iv_base * 1.04)]
        else:
            k_sp = _round50(spot0 - 1.05 * exp_move)
            k_lp = k_sp - wing_width
            k_sc = _round50(spot0 + 1.05 * exp_move)
            k_lc = k_sc + wing_width
            legs = [
                ("PE", "sell", k_sp, bs_price(spot0, k_sp, t0_yr, iv_base * 1.06, "PE"), iv_base * 1.06),
                ("PE", "buy", k_lp, bs_price(spot0, k_lp, t0_yr, iv_base * 1.14, "PE"), iv_base * 1.14),
                ("CE", "sell", k_sc, bs_price(spot0, k_sc, t0_yr, iv_base * 0.98, "CE"), iv_base * 0.98),
                ("CE", "buy", k_lc, bs_price(spot0, k_lc, t0_yr, iv_base * 1.05, "CE"), iv_base * 1.05),
            ]

        net_credit_pts = sum(p if sd == "sell" else -p for _, sd, _, p, _ in legs)
        if net_credit_pts <= 6.0:
            i += 5
            continue

        entry_cost = sum(nse_option_leg_cost(p * lot_size, sd, lot_size) for _, sd, _, p, _ in legs)
        gross_credit_inr = net_credit_pts * lot_size

        exit_day = i + 4
        exit_reason = "EXPIRY"
        mtm_pts = 0.0

        for d_off in range(5):
            idx = i + d_off
            rem_t = max(0.0, (4 - d_off) / 252.0)
            row_d = df.iloc[idx]
            iv_d = min(0.65, max(0.09, (float(row_d["VIX"]) / 100.0) * 1.08))
            spot_c = float(row_d["Close"])
            spot_h = float(row_d["High"])
            spot_l = float(row_d["Low"])

            # Check intraday worst-case stress first (conservative)
            worst_spot = spot_l if regime == "BULLISH" else (spot_h if regime == "BEARISH" else (spot_l if abs(spot_l - spot0) > abs(spot_h - spot0) else spot_h))
            val_worst = sum(
                (bs_price(worst_spot, k, rem_t, iv_d * 1.08, kd) if sd == "sell" else -bs_price(worst_spot, k, rem_t, iv_d * 1.08, kd))
                for kd, sd, k, _, _ in legs
            )
            val_close = sum(
                (bs_price(spot_c, k, rem_t, iv_d, kd) if sd == "sell" else -bs_price(spot_c, k, rem_t, iv_d, kd))
                for kd, sd, k, _, _ in legs
            )

            pnl_worst = net_credit_pts - val_worst
            pnl_close = net_credit_pts - val_close

            if manage_exits:
                if pnl_worst <= -1.6 * net_credit_pts:
                    mtm_pts = max(-(wing_width - net_credit_pts), -1.6 * net_credit_pts)
                    exit_day = idx
                    exit_reason = "SL 1.6x"
                    break
                if use_tp and d_off < 4 and pnl_close >= 0.55 * net_credit_pts:
                    mtm_pts = pnl_close
                    exit_day = idx
                    exit_reason = "TP 55%"
                    break
            if d_off == 4:
                mtm_pts = max(-(wing_width - net_credit_pts), pnl_close)

        # Exit cost (zero brokerage on worthless OTM expiry, full cost on active close)
        exit_legs_cost = 0.0
        spot_ex = float(df.iloc[exit_day]["Close"])
        for kd, sd, k, _, iv_u in legs:
            opp_sd = "buy" if sd == "sell" else "sell"
            ex_p = bs_price(spot_ex, k, 0.0 if exit_reason == "EXPIRY" else max(0.0, (i + 4 - exit_day) / 252.0), iv_u, kd)
            if exit_reason != "EXPIRY" or ex_p > 0.5:
                exit_legs_cost += nse_option_leg_cost(ex_p * lot_size, opp_sd, lot_size)

        gross_inr = mtm_pts * lot_size
        tot_cost = entry_cost + exit_legs_cost
        net_inr = gross_inr - tot_cost

        equity += net_inr
        peak = max(peak, equity)
        dd = ((equity - peak) / peak) * 100.0
        max_dd = min(max_dd, dd)
        eq_curve.append({"Date": df.loc[exit_day, "Datetime"], "Equity": equity})

        trades.append({
            "Entry_Date": df.loc[i, "Datetime"],
            "Exit_Date": df.loc[exit_day, "Datetime"],
            "Regime": regime,
            "Credit_INR": round(gross_credit_inr, 2),
            "Gross_INR": round(gross_inr, 2),
            "Cost_INR": round(tot_cost, 2),
            "Net_INR": round(net_inr, 2),
            "Exit_Reason": exit_reason,
            "Equity": round(equity, 2),
        })
        i += 5

    tdf = pd.DataFrame(trades)
    yrs = (df.iloc[-1]["Datetime"] - df.loc[start_idx, "Datetime"]).days / 365.25
    tot_ret = ((equity / CAPITAL) - 1.0) * 100.0
    cagr = (((equity / CAPITAL) ** (1.0 / max(yrs, 0.1))) - 1.0) * 100.0
    wins = tdf[tdf["Net_INR"] > 0] if not tdf.empty else pd.DataFrame()
    losses = tdf[tdf["Net_INR"] <= 0] if not tdf.empty else pd.DataFrame()
    gp = float(wins["Net_INR"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net_INR"].sum())) if not losses.empty else 0.0
    pf = gp / gl if gl > 0 else 99.0
    win_rate = (len(wins) / len(tdf) * 100.0) if not tdf.empty else 0.0

    # Early 3Y vs Recent 3Y split
    mid_dt = df.loc[start_idx, "Datetime"] + pd.DateOffset(years=3)
    e_tr = tdf[tdf["Entry_Date"] < mid_dt]
    r_tr = tdf[tdf["Entry_Date"] >= mid_dt]

    return {
        "years": round(yrs, 2),
        "trades": len(tdf),
        "win_rate": round(win_rate, 2),
        "gross_sum": round(float(tdf["Gross_INR"].sum()), 2) if not tdf.empty else 0.0,
        "cost_sum": round(float(tdf["Cost_INR"].sum()), 2) if not tdf.empty else 0.0,
        "net_sum": round(float(tdf["Net_INR"].sum()), 2) if not tdf.empty else 0.0,
        "final_eq": round(equity, 2),
        "tot_ret_pct": round(tot_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "pf": round(pf, 2),
        "worst_week": round(float(tdf["Net_INR"].min()), 2) if not tdf.empty else 0.0,
        "early_3y_net": round(float(e_tr["Net_INR"].sum()), 2) if not e_tr.empty else 0.0,
        "recent_3y_net": round(float(r_tr["Net_INR"].sum()), 2) if not r_tr.empty else 0.0,
        "tdf": tdf,
    }


def main() -> None:
    lot = fetch_live_nifty_lot_size()
    print(f"Live NSE NIFTY Lot Size fetched: {lot}")
    df = ensure_6y_nifty_vix_parquet()
    print(f"Loaded {len(df)} days ({df['Datetime'].min().date()} to {df['Datetime'].max().date()})")

    variants = [
        ("A. Hold-to-Expiry (Hedged 300pt Wings)", False, False),
        ("B. Managed Exit (TP 55% + SL 1.6x)", True, True),
        ("C. Winner Hold + SL 1.6x Only (Best Cost Efficiency)", True, False),
    ]
    for label, managed, use_tp in variants:
        res = run_6y_audit(df, lot_size=lot, manage_exits=managed, use_tp=use_tp)
        print(f"\n=== {label} ===")
        print(f"Years: {res['years']} | Trades: {res['trades']} | WinRate: {res['win_rate']}% | PF: {res['pf']}")
        print(f"Gross PnL: ₹{res['gross_sum']:,.2f} | Friction Paid: ₹{res['cost_sum']:,.2f} | Net PnL: ₹{res['net_sum']:,.2f}")
        print(f"Final Equity: ₹{res['final_eq']:,.2f} ({res['tot_ret_pct']:+.2f}%) | CAGR: {res['cagr_pct']:+.2f}% | MaxDD: {res['max_dd_pct']:.2f}%")
        print(f"Worst Week: ₹{res['worst_week']:,.2f} | Early 3Y Net: ₹{res['early_3y_net']:+,.2f} | Recent 3Y Net: ₹{res['recent_3y_net']:+,.2f}")
        tdf = res["tdf"]
        if not tdf.empty:
            by_reg = tdf.groupby("Regime").agg(
                Trades=("Net_INR", "count"),
                WinPct=("Net_INR", lambda s: round((s > 0).mean() * 100, 1)),
                Gross=("Gross_INR", "sum"),
                Costs=("Cost_INR", "sum"),
                Net=("Net_INR", "sum"),
            )
            print(by_reg.to_string())


if __name__ == "__main__":
    main()
