"""Option A Audit: Failed-ORB Fakeout Fade & ORB Pullback-Retest on 12 NIFTY 50 Leaders + NIFTY 5m.

Evaluates both non-chasing ORB entry architectures on the unbiased 12-stock
NIFTY 50 basket (plus ^NSEI 5m) with zero lookahead, conservative SL-first
execution, 0.10% MIS RT cost, and Early vs Recent 30D temporal split.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.multicap_top6_audit import COST_MIS_PCT, fetch_stock_data, stats_tuple
from backtests.nifty50_basket_audit import NIFTY50_BASKET
from backtests.orb_v4_nifty_audit import compute_wilder_atr, ensure_nifty_intraday_data


def _prepare_5m(df5: pd.DataFrame) -> pd.DataFrame:
    d5 = df5.copy()
    dt = pd.to_datetime(d5["Datetime"])
    dt = dt.dt.tz_localize("Asia/Kolkata") if dt.dt.tz is None else dt.dt.tz_convert("Asia/Kolkata")
    d5["date_ist"] = dt.dt.date
    d5["tod"] = dt.dt.hour * 60 + dt.dt.minute
    d5["atr14"] = compute_wilder_atr(d5["High"], d5["Low"], d5["Close"], 14)
    d5["tsl_low10"] = d5["Low"].rolling(10).min().shift(1)
    d5["tsl_high10"] = d5["High"].rolling(10).max().shift(1)
    return d5


def _exit_tsl_partial(
    rows: list[dict],
    idx_start: int,
    d_: int,
    e_px: float,
    f_sl: float,
    risk: float,
    cost_pct: float,
    kill_tod: int = 15 * 60 + 15,
) -> tuple[float, int]:
    """Replay trade from idx_start+1 using conservative SL-first T1(1.5R)/T2(2.5R)+TSL."""
    f_tp1 = e_px + d_ * 1.5 * risk
    f_tp2 = e_px + d_ * 2.5 * risk
    l_tsl = f_sl
    best = e_px
    t1 = t2 = False
    e_date = rows[idx_start]["date_ist"]

    for j in range(idx_start + 1, len(rows)):
        r = rows[j]
        if r["date_ist"] != e_date:
            pc = rows[j - 1]["Close"]
            rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
            net_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (pc - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
            return net_r, j - 1

        o, h, l, c, atr = r["Open"], r["High"], r["Low"], r["Close"], r["atr14"]
        if r["tod"] >= kill_tod:
            rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
            net_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (c - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
            return net_r, j

        if (l <= l_tsl) if d_ == 1 else (h >= l_tsl):
            fill = min(o, l_tsl) if d_ == 1 else max(o, l_tsl)
            rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
            net_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (fill - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
            return net_r, j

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

    pc = rows[-1]["Close"]
    rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
    net_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (pc - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
    return net_r, len(rows) - 1


def _exit_fixed_target(
    rows: list[dict],
    idx_start: int,
    d_: int,
    e_px: float,
    f_sl: float,
    f_tgt: float,
    risk: float,
    cost_pct: float,
    kill_tod: int = 15 * 60 + 15,
) -> tuple[float, int]:
    """Conservative SL-first exit to a structural target (e.g., opposite ORB edge)."""
    e_date = rows[idx_start]["date_ist"]
    for j in range(idx_start + 1, len(rows)):
        r = rows[j]
        if r["date_ist"] != e_date:
            pc = rows[j - 1]["Close"]
            return d_ * (pc - e_px) / risk - (e_px * cost_pct / 100.0 / risk), j - 1
        o, h, l, c = r["Open"], r["High"], r["Low"], r["Close"]
        if r["tod"] >= kill_tod:
            return d_ * (c - e_px) / risk - (e_px * cost_pct / 100.0 / risk), j
        if (l <= f_sl) if d_ == 1 else (h >= f_sl):
            fill = min(o, f_sl) if d_ == 1 else max(o, f_sl)
            return d_ * (fill - e_px) / risk - (e_px * cost_pct / 100.0 / risk), j
        if (h >= f_tgt) if d_ == 1 else (l <= f_tgt):
            fill = max(o, f_tgt) if d_ == 1 else min(o, f_tgt)
            return d_ * (fill - e_px) / risk - (e_px * cost_pct / 100.0 / risk), j
    pc = rows[-1]["Close"]
    return d_ * (pc - e_px) / risk - (e_px * cost_pct / 100.0 / risk), len(rows) - 1


def run_orb_fade_and_retest(df5: pd.DataFrame, cost_pct: float = COST_MIS_PCT) -> dict[str, pd.DataFrame]:
    """Run A1a (Fade->OppEdge), A1b (Fade->TSL), and A2 (Pullback-Retest->TSL)."""
    d5 = _prepare_5m(df5)
    rows = d5.to_dict("records")
    open_tod, orb_end, cut_tod = 9 * 60 + 15, 9 * 60 + 30, 14 * 60 + 0

    fade_opp: list[dict] = []
    fade_tsl: list[dict] = []
    retest_tsl: list[dict] = []

    # Process day-by-day cleanly to ensure 1 trade per day per mode without cross-contamination
    day_groups: dict = {}
    for idx, r in enumerate(rows):
        day_groups.setdefault(r["date_ist"], []).append(idx)

    for cur_date, idxs in day_groups.items():
        orb_h = orb_l = np.nan
        for idx in idxs:
            r = rows[idx]
            if open_tod <= r["tod"] < orb_end:
                orb_h = r["High"] if np.isnan(orb_h) else max(orb_h, r["High"])
                orb_l = r["Low"] if np.isnan(orb_l) else min(orb_l, r["Low"])
        if np.isnan(orb_h) or np.isnan(orb_l) or orb_h <= orb_l:
            continue

        # Track first breakout direction and trap/retest states
        broke_dir = 0
        trap_ext = np.nan
        fade_done = False
        retest_done = False

        for idx in idxs:
            r = rows[idx]
            tod = r["tod"]
            if tod < orb_end or tod > cut_tod:
                continue
            h, l, c, atr = r["High"], r["Low"], r["Close"], r["atr14"]
            if np.isnan(atr) or atr <= 0:
                continue

            if broke_dir == 0:
                if c > orb_h:
                    broke_dir = 1
                    trap_ext = h
                elif c < orb_l:
                    broke_dir = -1
                    trap_ext = l
                continue

            # Update extreme reached since initial breakout
            if broke_dir == 1:
                trap_ext = max(trap_ext, h)
            else:
                trap_ext = min(trap_ext, l)

            # A1: Failed-ORB Fade (breakout closes back inside ORB)
            if not fade_done:
                if broke_dir == 1 and orb_l < c < orb_h:
                    d_ = -1
                    e_px = c
                    f_sl = trap_ext + 0.25 * atr
                    risk = max(abs(f_sl - e_px), atr * 0.2, 0.05)
                    r_opp, _ = _exit_fixed_target(rows, idx, d_, e_px, f_sl, orb_l, risk, cost_pct)
                    r_tsl, _ = _exit_tsl_partial(rows, idx, d_, e_px, f_sl, risk, cost_pct)
                    fade_opp.append({"date": cur_date, "dir": d_, "r": r_opp})
                    fade_tsl.append({"date": cur_date, "dir": d_, "r": r_tsl})
                    fade_done = True
                elif broke_dir == -1 and orb_l < c < orb_h:
                    d_ = 1
                    e_px = c
                    f_sl = trap_ext - 0.25 * atr
                    risk = max(abs(e_px - f_sl), atr * 0.2, 0.05)
                    r_opp, _ = _exit_fixed_target(rows, idx, d_, e_px, f_sl, orb_h, risk, cost_pct)
                    r_tsl, _ = _exit_tsl_partial(rows, idx, d_, e_px, f_sl, risk, cost_pct)
                    fade_opp.append({"date": cur_date, "dir": d_, "r": r_opp})
                    fade_tsl.append({"date": cur_date, "dir": d_, "r": r_tsl})
                    fade_done = True

            # A2: ORB Pullback-Retest (dips back near broken ORB edge & holds outside)
            if not retest_done:
                if broke_dir == 1 and l <= orb_h + 0.15 * atr and c > orb_h:
                    d_ = 1
                    e_px = c
                    f_sl = min(l, orb_h) - 0.35 * atr
                    risk = max(abs(e_px - f_sl), atr * 0.2, 0.05)
                    r_rt, _ = _exit_tsl_partial(rows, idx, d_, e_px, f_sl, risk, cost_pct)
                    retest_tsl.append({"date": cur_date, "dir": d_, "r": r_rt})
                    retest_done = True
                elif broke_dir == -1 and h >= orb_l - 0.15 * atr and c < orb_l:
                    d_ = -1
                    e_px = c
                    f_sl = max(h, orb_l) + 0.35 * atr
                    risk = max(abs(f_sl - e_px), atr * 0.2, 0.05)
                    r_rt, _ = _exit_tsl_partial(rows, idx, d_, e_px, f_sl, risk, cost_pct)
                    retest_tsl.append({"date": cur_date, "dir": d_, "r": r_rt})
                    retest_done = True

    return {
        "fade_opp": pd.DataFrame(fade_opp),
        "fade_tsl": pd.DataFrame(fade_tsl),
        "retest_tsl": pd.DataFrame(retest_tsl),
    }


def main() -> None:
    split_date = pd.Timestamp("2026-11-11").date()

    # 1. NIFTY 5m Index first (0.06% and 0.12% F&O stress)
    df5_n, _ = ensure_nifty_intraday_data()
    print("=== OPTION A ON NIFTY 5m INDEX (^NSEI, 60D) ===")
    for c_pct in (0.06, 0.12):
        res_n = run_orb_fade_and_retest(df5_n, cost_pct=c_pct)
        print(f"\n[NIFTY 5m, Cost={c_pct:.2f}% RT]")
        for k, label in [
            ("fade_opp",   "A1a. Failed-ORB Fade -> Opp Edge"),
            ("fade_tsl",   "A1b. Failed-ORB Fade -> T1/T2+TSL"),
            ("retest_tsl", "A2.  ORB Retest Bounce -> T1/T2+TSL"),
        ]:
            df_k = res_n[k]
            st = stats_tuple(df_k["r"].to_numpy() if not df_k.empty else np.array([]))
            print(f"  {label:<36} | Trades={st[0]:>2d} | Win%={st[1]:>5.1f}% | Avg={st[2]:>+6.2f}R | PF={st[3]:>4.2f} | Tot={st[4]:>+6.2f}R")

    # 2. Unbiased 12-Stock NIFTY 50 Basket (0.10% MIS RT cost)
    print(f"\n=== OPTION A ON 12 PRE-SELECTED NIFTY 50 LEADERS (60D 5m, MIS Cost={COST_MIS_PCT:.2f}% RT) ===")
    hdr = f"{'Symbol':<11} | {'A1a Fade->OppEdge':<23} | {'A1b Fade->TSL':<23} | {'A2 Retest->TSL':<23}"
    print(hdr)
    print("-" * len(hdr))

    frames = {"fade_opp": [], "fade_tsl": [], "retest_tsl": []}
    for sym in NIFTY50_BASKET:
        df5, _ = fetch_stock_data(sym)
        res = run_orb_fade_and_retest(df5, cost_pct=COST_MIS_PCT)
        for k in frames:
            frames[k].append(res[k])
        s1 = stats_tuple(res["fade_opp"]["r"].to_numpy() if not res["fade_opp"].empty else np.array([]))
        s2 = stats_tuple(res["fade_tsl"]["r"].to_numpy() if not res["fade_tsl"].empty else np.array([]))
        s3 = stats_tuple(res["retest_tsl"]["r"].to_numpy() if not res["retest_tsl"].empty else np.array([]))
        print(
            f"{sym:<11} | "
            f"N={s1[0]:>2d} WR={s1[1]:>4.0f}% {s1[4]:>+6.2f}R | "
            f"N={s2[0]:>2d} WR={s2[1]:>4.0f}% {s2[4]:>+6.2f}R | "
            f"N={s3[0]:>2d} WR={s3[1]:>4.0f}% {s3[4]:>+6.2f}R"
        )

    print("\n--- 12-STOCK PORTFOLIO TOTAL & TEMPORAL SPLIT (EARLY vs RECENT 30D) ---")
    for k, label in [
        ("fade_opp",   "A1a. Failed-ORB Fade -> Opp Edge"),
        ("fade_tsl",   "A1b. Failed-ORB Fade -> T1/T2+TSL"),
        ("retest_tsl", "A2.  ORB Retest Bounce -> T1/T2+TSL"),
    ]:
        all_df = pd.concat([f for f in frames[k] if not f.empty], ignore_index=True)
        st = stats_tuple(all_df["r"].to_numpy())
        e_st = stats_tuple(all_df[all_df["date"] <= split_date]["r"].to_numpy())
        r_st = stats_tuple(all_df[all_df["date"] > split_date]["r"].to_numpy())
        print(
            f"  {label:<36} | All: N={st[0]:>3d} WR={st[1]:>5.1f}% Avg={st[2]:>+6.2f}R PF={st[3]:>4.2f} Tot={st[4]:>+7.2f}R\n"
            f"    -> Early  (<= Nov 11): N={e_st[0]:>3d} WR={e_st[1]:>5.1f}% Avg={e_st[2]:>+6.2f}R PF={e_st[3]:>4.2f} Tot={e_st[4]:>+7.2f}R\n"
            f"    -> Recent (>  Nov 11): N={r_st[0]:>3d} WR={r_st[1]:>5.1f}% Avg={r_st[2]:>+6.2f}R PF={r_st[3]:>4.2f} Tot={r_st[4]:>+7.2f}R"
        )


if __name__ == "__main__":
    main()
