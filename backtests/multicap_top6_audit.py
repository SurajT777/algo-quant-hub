"""Nifty500 Multicap 50:25:25 — Top 3 Upside & Top 3 Downside Stocks Strategy Audit.

Tests ORB Stats v4, Apex Structure SL + HTF Hybrid, and Apex VWAP+RVOL on the
latest-session (2026-12-24) Top 3 Gainers and Top 3 clean Losers from the
official NSE Nifty500 Multicap 50:25:25 constituents list.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.orb_v4_nifty_audit import (
    _clean_yf,
    compute_wilder_atr,
    run_orb_apex_hybrid,
    run_orb_v4,
)

# Verified 2026-12-24 Top 3 Upside & Top 3 Clean Downside in Nifty500 Multicap 50:25:25
# Note: BOSCHLTD (-11.31% on Dec 24) excluded from 5m replay due to Dec 23 Bonus 3:1 + Split 10->2
# discontinuity in Yahoo Finance unadjusted 5m feed; next clean loser BBOX (-5.69%) included.
TARGET_STOCKS = [
    ("JUBLINGREA", "UPSIDE #1 (+14.89%)"),
    ("GMDCLTD",    "UPSIDE #2 (+7.46%)"),
    ("YESBANK",    "UPSIDE #3 (+6.61%)"),
    ("SJVN",       "DOWNSIDE #2 (-8.03%)"),
    ("OLECTRA",    "DOWNSIDE #3 (-5.83%)"),
    ("BBOX",       "DOWNSIDE #4 (-5.69%, clean)"),
]

COST_MIS_PCT = 0.10  # Realistic NSE Equity Intraday (MIS) RT cost + slippage (~10 bps)


def fetch_stock_data(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ticker = f"{symbol}.NS"
    df5 = _clean_yf(yf.download(ticker, period="60d", interval="5m", progress=False, auto_adjust=False))
    df1d = _clean_yf(yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=True))
    return df5.sort_values("Datetime").reset_index(drop=True), df1d.sort_values("Datetime").reset_index(drop=True)


def run_orb_apex_with_volume(
    df5: pd.DataFrame,
    df1d: pd.DataFrame,
    cost_pct: float = COST_MIS_PCT,
) -> pd.DataFrame:
    """Apex Structure SL + HTF + Intraday VWAP + RVOL > 1.0 (only possible on stocks with Volume)."""
    d5 = df5.copy()
    dt = pd.to_datetime(d5["Datetime"])
    dt = dt.dt.tz_localize("Asia/Kolkata") if dt.dt.tz is None else dt.dt.tz_convert("Asia/Kolkata")
    d5["date_ist"] = dt.dt.date
    d5["tod"] = dt.dt.hour * 60 + dt.dt.minute
    d5["atr14"] = compute_wilder_atr(d5["High"], d5["Low"], d5["Close"], 14)
    d5["ema21"] = d5["Close"].ewm(span=21, adjust=False).mean()
    d5["ema50"] = d5["Close"].ewm(span=50, adjust=False).mean()
    d5["swing_low20"] = d5["Low"].rolling(20).min().shift(1)
    d5["swing_high20"] = d5["High"].rolling(20).max().shift(1)
    d5["tsl_low10"] = d5["Low"].rolling(10).min().shift(1)
    d5["tsl_high10"] = d5["High"].rolling(10).max().shift(1)

    vol_sma = d5["Volume"].rolling(20).mean()
    d5["rvol"] = np.where(vol_sma > 0, d5["Volume"] / vol_sma, 0.0)
    hlc3 = (d5["High"] + d5["Low"] + d5["Close"]) / 3.0
    pv = hlc3 * d5["Volume"]
    d5["vwap"] = pv.groupby(d5["date_ist"]).cumsum() / d5["Volume"].groupby(d5["date_ist"]).cumsum().replace(0, np.nan)

    d1 = df1d.copy()
    d1["date_ist"] = pd.to_datetime(d1["Datetime"]).dt.date
    d_macro = dict(zip(d1["date_ist"], d1["Close"].ewm(span=200, adjust=False).mean().shift(1)))

    open_tod, orb_end, cut_tod, kill_tod = 9 * 60 + 15, 9 * 60 + 30, 14 * 60 + 30, 15 * 60 + 15
    prev_date = None
    orb_h = orb_l = np.nan
    done = False
    t_act = False
    d_ = 0
    e_px = f_sl = f_tp1 = f_tp2 = l_tsl = best = risk = np.nan
    t1 = t2 = False
    trades: list[dict] = []

    rows = d5.to_dict("records")
    for i, r in enumerate(rows):
        cd, tod = r["date_ist"], r["tod"]
        o, h, l, c, atr = r["Open"], r["High"], r["Low"], r["Close"], r["atr14"]
        if prev_date is None or cd != prev_date:
            if t_act:
                pc = rows[i - 1]["Close"]
                rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
                cur_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (pc - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
                trades.append({"r": cur_r})
                t_act = False
            orb_h = orb_l = np.nan
            done = False
            prev_date = cd

        if t_act:
            if tod >= kill_tod:
                rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
                cur_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (c - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
                trades.append({"r": cur_r})
                t_act = False
            elif (l <= l_tsl) if d_ == 1 else (h >= l_tsl):
                fill = min(o, l_tsl) if d_ == 1 else max(o, l_tsl)
                rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
                cur_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (fill - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
                trades.append({"r": cur_r})
                t_act = False
            else:
                if d_ == 1:
                    if not t1 and h >= f_tp1:
                        t1 = True
                    if not t2 and h >= f_tp2:
                        t2 = True
                    best = max(best, h)
                    n_tsl = max(r["tsl_low10"] if not np.isnan(r["tsl_low10"]) else l_tsl, best - 2.5 * atr)
                    if t2:
                        n_tsl = max(n_tsl, f_tp1)
                    elif t1:
                        n_tsl = max(n_tsl, e_px)
                    l_tsl = max(l_tsl, n_tsl)
                else:
                    if not t1 and l <= f_tp1:
                        t1 = True
                    if not t2 and l <= f_tp2:
                        t2 = True
                    best = min(best, l)
                    n_tsl = min(r["tsl_high10"] if not np.isnan(r["tsl_high10"]) else l_tsl, best + 2.5 * atr)
                    if t2:
                        n_tsl = min(n_tsl, f_tp1)
                    elif t1:
                        n_tsl = min(n_tsl, e_px)
                    l_tsl = min(l_tsl, n_tsl)

        if open_tod <= tod < orb_end:
            orb_h = h if np.isnan(orb_h) else max(orb_h, h)
            orb_l = l if np.isnan(orb_l) else min(orb_l, l)

        if not t_act and not done and not np.isnan(orb_h) and tod >= orb_end and open_tod <= tod <= cut_tod and i > 0:
            pc = rows[i - 1]["Close"]
            vwap_v = r["vwap"]
            rvol_ok = r["rvol"] > 1.0
            me = d_macro.get(cd, np.nan)
            x_up = (c > orb_h and pc <= orb_h) and rvol_ok and (np.isnan(vwap_v) or c > vwap_v)
            x_dn = (c < orb_l and pc >= orb_l) and rvol_ok and (np.isnan(vwap_v) or c < vwap_v)
            if not np.isnan(me):
                if c <= me or r["ema21"] <= r["ema50"]:
                    x_up = False
                if c >= me or r["ema21"] >= r["ema50"]:
                    x_dn = False
            if x_up or x_dn:
                d_ = 1 if x_up else -1
                e_px = c
                p_sl = (r["swing_low20"] - 0.5 * atr) if d_ == 1 else (r["swing_high20"] + 0.5 * atr)
                f_sl = p_sl if (not np.isnan(p_sl) and ((d_ == 1 and p_sl < e_px) or (d_ == -1 and p_sl > e_px))) else (e_px - d_ * 1.5 * atr)
                risk = max(abs(e_px - f_sl), atr * 0.2, 0.05)
                f_tp1 = e_px + d_ * 1.5 * risk
                f_tp2 = e_px + d_ * 2.5 * risk
                l_tsl = f_sl
                best = e_px
                t1 = t2 = False
                t_act = True
                done = True

    return pd.DataFrame(trades)


def stats_tuple(r_series: np.ndarray) -> tuple[int, float, float, float, float]:
    if len(r_series) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    n = len(r_series)
    wr = 100.0 * float((r_series > 0).mean())
    avg_r = float(r_series.mean())
    gp = float(r_series[r_series > 0].sum())
    gl = float(-r_series[r_series <= 0].sum())
    pf = gp / gl if gl > 0 else float("inf")
    tot_r = float(r_series.sum())
    return n, wr, avg_r, pf, tot_r


def main() -> None:
    print(f"=== NIFTY500 MULTICAP 50:25:25 — TOP 3 UPSIDE & TOP 3 DOWNSIDE AUDIT (MIS Cost={COST_MIS_PCT:.2f}% RT) ===")
    print("Note: BOSCHLTD (-11.31% Dec 24) excluded from 5m replay due to Dec 23 Bonus 3:1 + Split 10->2 discontinuity; BBOX used.\n")

    agg = {"orb_v4": [], "apex_hyb": [], "apex_vol": []}

    hdr = f"{'Symbol':<11} {'Bucket':<27} | {'ORB v4 (T1)':<24} | {'ORB+Apex HTF (NoVol)':<24} | {'ORB+Apex+VWAP+RVOL':<24}"
    print(hdr)
    print("-" * len(hdr))

    for sym, desc in TARGET_STOCKS:
        df5, df1d = fetch_stock_data(sym)
        out_v4 = run_orb_v4(df5, df1d, min_n=10, use_st=False, cost_pct=COST_MIS_PCT)
        wf_v4 = out_v4["wf"]
        r_v4 = wf_v4[wf_v4["mode"] == 1]["r"].to_numpy() if not wf_v4.empty else np.array([])

        df_hyb = run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_htf=True, cost_pct=COST_MIS_PCT)
        r_hyb = df_hyb["r"].to_numpy() if not df_hyb.empty else np.array([])

        df_vol = run_orb_apex_with_volume(df5, df1d, cost_pct=COST_MIS_PCT)
        r_vol = df_vol["r"].to_numpy() if not df_vol.empty else np.array([])

        agg["orb_v4"].append(r_v4)
        agg["apex_hyb"].append(r_hyb)
        agg["apex_vol"].append(r_vol)

        s1 = stats_tuple(r_v4)
        s2 = stats_tuple(r_hyb)
        s3 = stats_tuple(r_vol)
        print(
            f"{sym:<11} {desc:<27} | "
            f"N={s1[0]:>2d} WR={s1[1]:>4.0f}% {s1[4]:>+5.2f}R   | "
            f"N={s2[0]:>2d} WR={s2[1]:>4.0f}% {s2[4]:>+5.2f}R   | "
            f"N={s3[0]:>2d} WR={s3[1]:>4.0f}% {s3[4]:>+5.2f}R"
        )

    print("\n--- PORTFOLIO TOTAL ACROSS ALL 6 STOCKS (60D 5m, 0.10% MIS COST) ---")
    for key, label in [
        ("orb_v4", "1. ORB Stats v4 (T1 full)"),
        ("apex_hyb", "2. ORB + Apex StructSL + HTF+EMA21/50"),
        ("apex_vol", "3. ORB + Apex StructSL + HTF + VWAP + RVOL>1"),
    ]:
        all_r = np.concatenate([a for a in agg[key] if len(a) > 0])
        n, wr, avg_r, pf, tot_r = stats_tuple(all_r)
        print(f"  {label:<44} | Trades={n:>3d} | Win%={wr:>5.1f}% | Avg R={avg_r:>+6.2f}R | PF={pf:>4.2f} | Total R={tot_r:>+6.2f}R")


if __name__ == "__main__":
    main()
