"""Unbiased Walk-Forward Audit across 12 Pre-Selected Liquid NIFTY 50 Leaders.

Eliminates end-date winner/loser selection bias by testing a fixed sector-balanced
NIFTY 50 basket across 60 trading days (5m, 0.10% MIS cost) and splitting results
into First-Half vs Second-Half to check out-of-sample temporal stability.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.multicap_top6_audit import COST_MIS_PCT, fetch_stock_data, stats_tuple
from backtests.orb_v4_nifty_audit import _clean_yf, run_orb_apex_hybrid, run_orb_v4


NIFTY50_BASKET = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "INFY",
    "TCS",
    "LT",
    "BHARTIARTL",
    "M&M",
    "SUNPHARMA",
    "TATASTEEL",
    "ITC",
]


def load_vix_map() -> dict:
    vix = _clean_yf(yf.download("^INDIAVIX", period="1y", interval="1d", progress=False, auto_adjust=False))
    vix["date_ist"] = pd.to_datetime(vix["Datetime"]).dt.date
    vix["prev_vix"] = vix["Close"].shift(1)
    return dict(zip(vix["date_ist"], vix["prev_vix"]))


def main() -> None:
    vix_map = load_vix_map()
    split_date = pd.Timestamp("2026-11-11").date()  # Midpoint of 2026-09-28 .. 2026-12-24

    print(f"=== UNBIASED NIFTY 50 (12 LEADERS) WALK-FORWARD AUDIT (5m 60D, MIS Cost={COST_MIS_PCT:.2f}% RT) ===")
    hdr = f"{'Symbol':<11} | {'ORB v4 (T1)':<24} | {'Apex StructSL+HTF':<24} | {'+India VIX<18':<24}"
    print(hdr)
    print("-" * len(hdr))

    frames = {"orb_v4": [], "apex_htf": [], "apex_vix": []}

    for sym in NIFTY50_BASKET:
        df5, df1d = fetch_stock_data(sym)

        wf_v4 = run_orb_v4(df5, df1d, min_n=10, use_st=False, cost_pct=COST_MIS_PCT)["wf"]
        sub_v4 = wf_v4[wf_v4["mode"] == 1][["date", "r"]].copy() if not wf_v4.empty else pd.DataFrame(columns=["date", "r"])
        df_htf = run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_htf=True, cost_pct=COST_MIS_PCT)
        df_vix = run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_htf=True, cost_pct=COST_MIS_PCT, vix_map=vix_map, vix_max=18.0)

        frames["orb_v4"].append(sub_v4)
        frames["apex_htf"].append(df_htf)
        frames["apex_vix"].append(df_vix)

        s1 = stats_tuple(sub_v4["r"].to_numpy())
        s2 = stats_tuple(df_htf["r"].to_numpy() if not df_htf.empty else np.array([]))
        s3 = stats_tuple(df_vix["r"].to_numpy() if not df_vix.empty else np.array([]))

        print(
            f"{sym:<11} | "
            f"N={s1[0]:>2d} WR={s1[1]:>4.0f}% {s1[4]:>+6.2f}R  | "
            f"N={s2[0]:>2d} WR={s2[1]:>4.0f}% {s2[4]:>+6.2f}R  | "
            f"N={s3[0]:>2d} WR={s3[1]:>4.0f}% {s3[4]:>+6.2f}R"
        )

    print("\n--- 12-STOCK PORTFOLIO TOTAL & TEMPORAL SPLIT (EARLY vs RECENT 30D) ---")
    for key, label in [
        ("orb_v4", "1. ORB Stats v4 (T1 full)"),
        ("apex_htf", "2. ORB + Apex StructSL + HTF+EMA21/50"),
        ("apex_vix", "3. ORB + Apex StructSL + HTF + VIX<18"),
    ]:
        all_df = pd.concat([f for f in frames[key] if not f.empty], ignore_index=True)
        n, wr, avg_r, pf, tot_r = stats_tuple(all_df["r"].to_numpy())
        early = all_df[all_df["date"] <= split_date]["r"].to_numpy()
        recent = all_df[all_df["date"] > split_date]["r"].to_numpy()
        e_st = stats_tuple(early)
        r_st = stats_tuple(recent)
        print(
            f"  {label:<39} | All: N={n:>3d} WR={wr:>5.1f}% Avg={avg_r:>+6.2f}R PF={pf:>4.2f} Tot={tot_r:>+7.2f}R\n"
            f"    -> Early  (<= Nov 11): N={e_st[0]:>3d} WR={e_st[1]:>5.1f}% Avg={e_st[2]:>+6.2f}R PF={e_st[3]:>4.2f} Tot={e_st[4]:>+7.2f}R\n"
            f"    -> Recent (>  Nov 11): N={r_st[0]:>3d} WR={r_st[1]:>5.1f}% Avg={r_st[2]:>+6.2f}R PF={r_st[3]:>4.2f} Tot={r_st[4]:>+7.2f}R"
        )


if __name__ == "__main__":
    main()
