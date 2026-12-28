"""Faithful Python replication & audit of 'ORB Stats v4' on NIFTY 5m intraday data.

Answers two questions directly from NSE NIFTY 5-minute candles (09:15-15:30 IST):
1. Starting 15-min Opening Range (09:15-09:30 IST) behavior: Up vs Down breakouts,
   ORB width vs prev-day ATR(14), fakeout rate, and post-breakout MFE / MAE stats.
2. Walk-forward replay of the three ORB Stats v4 exit modes (T1 full, T2 full,
   T1 half + Chandler Exit trail) net of realistic Indian F&O / intraday costs.
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parent.parent
PARQUET_5M = ROOT / "nifty_5m.parquet"
PARQUET_1D = ROOT / "nifty_1d_for_orb.parquet"


def ensure_nifty_intraday_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download/cache free NIFTY 5m (60d) and 1d (1y) data via yfinance (no API key)."""
    if not PARQUET_5M.exists():
        df5 = yf.download("^NSEI", period="60d", interval="5m", progress=False, auto_adjust=False)
        df5 = _clean_yf(df5)
        df5.to_parquet(PARQUET_5M, index=False)

    if not PARQUET_1D.exists():
        df1d = yf.download("^NSEI", period="1y", interval="1d", progress=False, auto_adjust=False)
        df1d = _clean_yf(df1d)
        df1d.to_parquet(PARQUET_1D, index=False)

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df5 = con.execute(f"SELECT * FROM '{PARQUET_5M.as_posix()}' ORDER BY 1 ASC").fetchdf()
    df1d = con.execute(f"SELECT * FROM '{PARQUET_1D.as_posix()}' ORDER BY 1 ASC").fetchdf()
    con.close()
    return df5, df1d


def _clean_yf(df: pd.DataFrame) -> pd.DataFrame:
    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = [
            "_".join([str(c) for c in col if c not in ("", None)]).strip("_")
            for col in df.columns.to_flat_index()
        ]
    df = df.reset_index()
    rename_map = {}
    for c in df.columns:
        base = c.split("_")[0]
        if base in ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Datetime", "Date"):
            rename_map[c] = "Datetime" if base in ("Datetime", "Date") else base
    return df.rename(columns=rename_map)


def compute_wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False).mean()


def compute_supertrend(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 10, mult: float = 3.0) -> np.ndarray:
    """Standard TradingView ta.supertrend direction (-1 = uptrend, +1 = downtrend)."""
    atr = compute_wilder_atr(high, low, close, length).to_numpy()
    hl2 = ((high + low) / 2.0).to_numpy()
    c = close.to_numpy()
    n = len(c)

    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    final_upper = upper.copy()
    final_lower = lower.copy()
    st_dir = np.ones(n, dtype=int)  # 1 = downtrend, -1 = uptrend

    for i in range(1, n):
        final_upper[i] = upper[i] if (upper[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]) else final_upper[i - 1]
        final_lower[i] = lower[i] if (lower[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]) else final_lower[i - 1]

        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if c[i] > final_upper[i] else 1
        else:
            st_dir[i] = 1 if c[i] < final_lower[i] else -1
    return st_dir


def run_orb_v4(
    df5: pd.DataFrame,
    df1d: pd.DataFrame,
    min_n: int = 10,
    use_st: bool = False,
    cost_pct: float = 0.06,
    gap_max: float = 3.0,
) -> dict:
    """Replay ORB Stats v4 logic bar-by-bar on 5m NIFTY candles."""
    df5 = df5.copy()
    dt = pd.to_datetime(df5["Datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("Asia/Kolkata")
    else:
        dt = dt.dt.tz_convert("Asia/Kolkata")
    df5["dt_ist"] = dt
    df5["date_ist"] = dt.dt.date
    df5["tod"] = dt.dt.hour * 60 + dt.dt.minute

    # Prev-day ATR(14) without lookahead (shifted by 1 trading day)
    df1d = df1d.copy()
    df1d["date_ist"] = pd.to_datetime(df1d["Datetime"]).dt.date
    df1d["atr14"] = compute_wilder_atr(df1d["High"], df1d["Low"], df1d["Close"], 14)
    df1d["prev_atr14"] = df1d["atr14"].shift(1)
    atr_map = dict(zip(df1d["date_ist"], df1d["prev_atr14"]))

    df5["atr_c"] = compute_wilder_atr(df5["High"], df5["Low"], df5["Close"], 14)
    df5["st_dir"] = compute_supertrend(df5["High"], df5["Low"], df5["Close"], 10, 3.0)

    open_tod = 9 * 60 + 15
    orb_end = open_tod + 15  # 09:30
    close_tod = 15 * 60 + 30
    cut_tod = 14 * 60 + 30
    bar_mins = 5
    sl_floor = 0.10

    # Sample buffers (no lookahead)
    samples: list[dict] = []
    wf_trades: list[dict] = []
    breakout_days: list[dict] = []

    # State
    prev_date = None
    prev_close_day = np.nan
    orb_h = np.nan
    orb_l = np.nan
    done_today = False
    day_ok = True

    dir_ = 0
    e_px = np.nan
    e_rng = np.nan
    e_bar = -1
    e_time = None
    e_bkt = -1
    e_oh = np.nan
    e_ol = np.nan
    e_date = None
    best = np.nan
    worst = np.nan
    adv_peak = 0.0
    back_in = False
    fake = False
    first_hit_bar_close = np.nan

    wf_t1 = wf_t2 = wf_sl = wf_risk = np.nan
    cost_r = 0.0
    a_on = b_on = False
    c_stage = 2
    c_r1 = c_stop = c_ext = np.nan

    def bucket(w: float) -> int:
        if np.isnan(w):
            return -1
        return 0 if w < 0.25 else (2 if w > 0.60 else 1)

    def get_levels(d: int, b: int):
        sub = [s for s in samples if s["dir"] == d and (b >= 0 and s["bkt"] == b)]
        by_bkt = len(sub) >= min_n
        if not by_bkt:
            sub = [s for s in samples if s["dir"] == d]
        m = len(sub)
        if m < min_n:
            return np.nan, np.nan, np.nan, np.nan, m, False
        mfes = np.array([s["mfe"] for s in sub])
        t1 = float(np.percentile(mfes, 50))
        t2 = float(np.percentile(mfes, 75))
        t3 = float(np.percentile(mfes, 90))
        win_adv = np.array([s["maep"] for s in sub if s["mfe"] >= t1])
        sl = float(np.percentile(win_adv, 75)) if len(win_adv) > 0 else np.nan
        return t1, t2, t3, sl, m, by_bkt

    rows = df5.to_dict("records")
    for idx, row in enumerate(rows):
        cur_date = row["date_ist"]
        tod = row["tod"]
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        new_day = (prev_date is not None) and (cur_date != prev_date)

        # 1. Manage open trade
        fin = False
        fin_px = np.nan
        if new_day and dir_ != 0:
            fin = True
            fin_px = rows[idx - 1]["Close"]

        if not new_day and dir_ != 0 and idx > e_bar:
            if a_on:
                if (dir_ == 1 and l <= wf_sl) or (dir_ == -1 and h >= wf_sl):
                    fill = min(o, wf_sl) if dir_ == 1 else max(o, wf_sl)
                    r = dir_ * (fill - e_px) / wf_risk - cost_r
                    wf_trades.append({"mode": 1, "dir": dir_, "r": r, "date": e_date, "exit": "SL"})
                    a_on = False
                elif (dir_ == 1 and h >= wf_t1) or (dir_ == -1 and l <= wf_t1):
                    fill = max(o, wf_t1) if dir_ == 1 else min(o, wf_t1)
                    r = dir_ * (fill - e_px) / wf_risk - cost_r
                    wf_trades.append({"mode": 1, "dir": dir_, "r": r, "date": e_date, "exit": "T1"})
                    a_on = False

            if b_on:
                if (dir_ == 1 and l <= wf_sl) or (dir_ == -1 and h >= wf_sl):
                    fill = min(o, wf_sl) if dir_ == 1 else max(o, wf_sl)
                    r = dir_ * (fill - e_px) / wf_risk - cost_r
                    wf_trades.append({"mode": 2, "dir": dir_, "r": r, "date": e_date, "exit": "SL"})
                    b_on = False
                elif (dir_ == 1 and h >= wf_t2) or (dir_ == -1 and l <= wf_t2):
                    fill = max(o, wf_t2) if dir_ == 1 else min(o, wf_t2)
                    r = dir_ * (fill - e_px) / wf_risk - cost_r
                    wf_trades.append({"mode": 2, "dir": dir_, "r": r, "date": e_date, "exit": "T2"})
                    b_on = False

            if c_stage == 0:
                if (dir_ == 1 and l <= wf_sl) or (dir_ == -1 and h >= wf_sl):
                    fill = min(o, wf_sl) if dir_ == 1 else max(o, wf_sl)
                    r = dir_ * (fill - e_px) / wf_risk - cost_r
                    wf_trades.append({"mode": 3, "dir": dir_, "r": r, "date": e_date, "exit": "SL"})
                    c_stage = 2
                elif (dir_ == 1 and h >= wf_t1) or (dir_ == -1 and l <= wf_t1):
                    fill = max(o, wf_t1) if dir_ == 1 else min(o, wf_t1)
                    c_r1 = dir_ * (fill - e_px) / wf_risk
                    c_stage = 1
                    c_stop = e_px
            elif c_stage == 1:
                if (dir_ == 1 and l <= c_stop) or (dir_ == -1 and h >= c_stop):
                    fill = min(o, c_stop) if dir_ == 1 else max(o, c_stop)
                    r = 0.5 * c_r1 + 0.5 * (dir_ * (fill - e_px) / wf_risk) - cost_r
                    wf_trades.append({"mode": 3, "dir": dir_, "r": r, "date": e_date, "exit": "Trail"})
                    c_stage = 2

            c_ext = max(c_ext, h) if dir_ == 1 else min(c_ext, l)
            if c_stage == 1:
                ce = (c_ext - 3.0 * row["atr_c"]) if dir_ == 1 else (c_ext + 3.0 * row["atr_c"])
                c_stop = max(c_stop, ce) if dir_ == 1 else min(c_stop, ce)

            # Excursion tracking
            if dir_ == 1:
                worst = min(worst, l)
                if h > best:
                    best = h
                    adv_peak = max(adv_peak, e_px - worst)
                if c < e_oh:
                    back_in = True
                if back_in and l <= e_ol:
                    fake = True
            else:
                worst = max(worst, h)
                if l < best:
                    best = l
                    adv_peak = max(adv_peak, worst - e_px)
                if c > e_ol:
                    back_in = True
                if back_in and h >= e_oh:
                    fake = True

            if tod + bar_mins >= close_tod:
                fin = True
                fin_px = c

        if fin:
            mfe_pct = (best - e_px if dir_ == 1 else e_px - best) * (100.0 / e_px)
            mae_pct = adv_peak * (100.0 / e_px)
            eod_pct = (fin_px - e_px if dir_ == 1 else e_px - fin_px) * (100.0 / e_px)
            samples.append({
                "date": e_date,
                "dir": dir_,
                "bkt": e_bkt,
                "mfe": mfe_pct,
                "maep": mae_pct,
                "fake": 1 if fake else 0,
                "eod_pct": eod_pct,
                "orb_rng_pct": (e_rng / e_px) * 100.0,
            })
            breakout_days.append(samples[-1])

            if a_on:
                wf_trades.append({"mode": 1, "dir": dir_, "r": dir_ * (fin_px - e_px) / wf_risk - cost_r, "date": e_date, "exit": "EOD"})
                a_on = False
            if b_on:
                wf_trades.append({"mode": 2, "dir": dir_, "r": dir_ * (fin_px - e_px) / wf_risk - cost_r, "date": e_date, "exit": "EOD"})
                b_on = False
            if c_stage == 0:
                wf_trades.append({"mode": 3, "dir": dir_, "r": dir_ * (fin_px - e_px) / wf_risk - cost_r, "date": e_date, "exit": "EOD"})
            elif c_stage == 1:
                r = 0.5 * c_r1 + 0.5 * (dir_ * (fin_px - e_px) / wf_risk) - cost_r
                wf_trades.append({"mode": 3, "dir": dir_, "r": r, "date": e_date, "exit": "EOD"})
            c_stage = 2
            dir_ = 0

        # 2. New session
        if prev_date is None or cur_date != prev_date:
            if prev_date is not None:
                prev_close_day = rows[idx - 1]["Close"]
            day_gap = np.nan if (np.isnan(prev_close_day) or prev_close_day == 0) else (o - prev_close_day) / prev_close_day * 100.0
            day_ok = np.isnan(day_gap) or abs(day_gap) <= gap_max
            orb_h = np.nan
            orb_l = np.nan
            done_today = False
            prev_date = cur_date

        # 3. Opening Range (09:15 - 09:30)
        if open_tod <= tod < orb_end:
            orb_h = h if np.isnan(orb_h) else max(orb_h, h)
            orb_l = l if np.isnan(orb_l) else min(orb_l, l)

        orb_done = (not np.isnan(orb_h)) and (tod >= orb_end)
        rng_now = (orb_h - orb_l) if orb_done else np.nan
        atr_d = atr_map.get(cur_date, np.nan)
        w_ratio = (rng_now / atr_d) if (orb_done and not np.isnan(atr_d) and atr_d > 0) else np.nan
        bkt_now = bucket(w_ratio)

        prev_c = rows[idx - 1]["Close"] if idx > 0 else np.nan
        x_up = orb_done and not np.isnan(prev_c) and (c > orb_h and prev_c <= orb_h)
        x_dn = orb_done and not np.isnan(prev_c) and (c < orb_l and prev_c >= orb_l)

        can_enter = day_ok and orb_done and (tod <= cut_tod) and (dir_ == 0) and (not done_today) and (rng_now > 0)
        long_sig = can_enter and x_up and ((not use_st) or (row["st_dir"] < 0))
        short_sig = can_enter and x_dn and ((not use_st) or (row["st_dir"] > 0))

        if long_sig or short_sig:
            d = 1 if long_sig else -1
            dir_ = d
            e_px = c
            e_rng = rng_now
            e_bar = idx
            e_time = row["dt_ist"]
            e_date = cur_date
            e_bkt = bkt_now
            e_oh = orb_h
            e_ol = orb_l
            best = c
            worst = c
            adv_peak = 0.0
            back_in = False
            fake = False
            done_today = True
            a_on = b_on = False
            c_stage = 2

            t1, t2, t3, sl0, n_used, by_b = get_levels(d, bkt_now)
            slv = np.nan if np.isnan(sl0) else max(sl0, sl_floor)
            if not np.isnan(t1) and not np.isnan(slv):
                wf_t1 = e_px * (1.0 + d * t1 / 100.0)
                wf_t2 = np.nan if np.isnan(t2) else e_px * (1.0 + d * t2 / 100.0)
                wf_sl = e_px * (1.0 - d * slv / 100.0)
                wf_risk = abs(e_px - wf_sl)
                cost_r = e_px * cost_pct / 100.0 / wf_risk
                a_on = True
                b_on = not np.isnan(wf_t2)
                c_stage = 0
                c_r1 = np.nan
                c_stop = np.nan
                c_ext = e_px

    return {"samples": pd.DataFrame(breakout_days), "wf": pd.DataFrame(wf_trades)}


def summarize_wf(wf_df: pd.DataFrame, mode: int, name: str) -> None:
    sub = wf_df[wf_df["mode"] == mode]
    if sub.empty:
        print(f"  {name:<22}: 0 trades (min_n warmup not met)")
        return
    r = sub["r"].to_numpy()
    tr = len(r)
    wins = int((r > 0).sum())
    win_pct = 100.0 * wins / tr
    avg_r = float(r.mean())
    gp = float(r[r > 0].sum())
    gl = float(-r[r <= 0].sum())
    pf = gp / gl if gl > 0 else np.inf
    tot_r = float(r.sum())
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd_r = float(np.max(peak - cum)) if tr > 0 else 0.0
    print(f"  {name:<22} | Trades={tr:>2d} | Win%={win_pct:>5.1f}% | Avg R={avg_r:>+6.2f}R | PF={pf:>4.2f} | Total R={tot_r:>+6.2f}R | Max DD={mdd_r:>5.2f}R")


def run_orb_apex_hybrid(
    df5: pd.DataFrame,
    df1d: pd.DataFrame,
    use_struct_sl: bool = True,
    use_htf: bool = False,
    use_disp: bool = False,
    cost_pct: float = 0.06,
    vix_map: dict | None = None,
    vix_max: float = 18.0,
) -> pd.DataFrame:
    """Test Apex Matrix V70 components on 5m ORB with conservative SL-first ordering."""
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

    d1 = df1d.copy()
    d1["date_ist"] = pd.to_datetime(d1["Datetime"]).dt.date
    d_macro = dict(zip(d1["date_ist"], d1["Close"].ewm(span=200, adjust=False).mean().shift(1)))

    open_tod, orb_end, cut_tod, kill_tod = 9 * 60 + 15, 9 * 60 + 30, 14 * 60 + 30, 15 * 60 + 15
    prev_date = None
    orb_h = orb_l = np.nan
    done = False
    t_act = False
    d_ = 0
    e_date = None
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
                trades.append({"mode": 1, "dir": d_, "r": cur_r, "date": e_date})
                t_act = False
            orb_h = orb_l = np.nan
            done = False
            prev_date = cd

        if t_act:
            if tod >= kill_tod:
                rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
                cur_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (c - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
                trades.append({"mode": 1, "dir": d_, "r": cur_r, "date": e_date})
                t_act = False
            elif (l <= l_tsl) if d_ == 1 else (h >= l_tsl):
                fill = min(o, l_tsl) if d_ == 1 else max(o, l_tsl)
                rem_w = 1.0 - (1 / 3 if t1 else 0.0) - (1 / 3 if t2 else 0.0)
                cur_r = ((1 / 3) * 1.5 if t1 else 0.0) + ((1 / 3) * 2.5 if t2 else 0.0) + rem_w * (d_ * (fill - e_px) / risk) - (e_px * cost_pct / 100.0 / risk)
                trades.append({"mode": 1, "dir": d_, "r": cur_r, "date": e_date})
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
            x_up = c > orb_h and pc <= orb_h
            x_dn = c < orb_l and pc >= orb_l
            if use_disp and not (abs(c - o) > atr * 0.6 and (c > rows[i - 1]["High"] or c < rows[i - 1]["Low"])):
                x_up = x_dn = False
            if use_htf:
                me = d_macro.get(cd, np.nan)
                if not np.isnan(me):
                    if c <= me or r["ema21"] <= r["ema50"]:
                        x_up = False
                    if c >= me or r["ema21"] >= r["ema50"]:
                        x_dn = False
            if vix_map is not None:
                vx = vix_map.get(cd, np.nan)
                if not np.isnan(vx) and vx > vix_max:
                    x_up = x_dn = False
            if x_up or x_dn:
                d_ = 1 if x_up else -1
                e_date = cd
                e_px = c
                if use_struct_sl:
                    p_sl = (r["swing_low20"] - 0.5 * atr) if d_ == 1 else (r["swing_high20"] + 0.5 * atr)
                    f_sl = p_sl if (not np.isnan(p_sl) and ((d_ == 1 and p_sl < e_px) or (d_ == -1 and p_sl > e_px))) else (e_px - d_ * 1.5 * atr)
                else:
                    f_sl = orb_l if d_ == 1 else orb_h
                risk = max(abs(e_px - f_sl), atr * 0.2, 0.05)
                f_tp1 = e_px + d_ * 1.5 * risk
                f_tp2 = e_px + d_ * 2.5 * risk
                l_tsl = f_sl
                best = e_px
                t1 = t2 = False
                t_act = True
                done = True

    return pd.DataFrame(trades)


def main() -> None:
    df5, df1d = ensure_nifty_intraday_data()
    out = run_orb_v4(df5, df1d, min_n=10, use_st=False, cost_pct=0.06)
    smp = out["samples"]
    wf = out["wf"]

    print("=== NIFTY 5m ORB (09:15-09:30 IST) EMPIRICAL AUDIT ===")
    print(f"Data Window   : {df5['Datetime'].iloc[0]} -> {df5['Datetime'].iloc[-1]} ({len(df5)} bars)")
    print(f"Breakout Days : {len(smp)} days")

    for d, label in [(1, "UP Breakout (Long)"), (-1, "DOWN Breakout (Short)")]:
        sub = smp[smp["dir"] == d]
        print(f"\n--- {label} (N={len(sub)}) ---")
        print(f"  Avg ORB Width : {sub['orb_rng_pct'].mean():.2f}% of spot")
        print(f"  MFE P25/50/75/90: {np.percentile(sub['mfe'],25):.2f}% / {np.percentile(sub['mfe'],50):.2f}% / {np.percentile(sub['mfe'],75):.2f}% / {np.percentile(sub['mfe'],90):.2f}%")
        print(f"  MAE-before-peak P50/P75: {np.percentile(sub['maep'],50):.2f}% / {np.percentile(sub['maep'],75):.2f}%")
        print(f"  Fakeout Rate  : {100.0 * sub['fake'].mean():.1f}% (returned inside ORB & hit opposite edge)")
        print(f"  EOD Hold Avg  : {sub['eod_pct'].mean():+.2f}% | EOD Win Rate: {100.0 * (sub['eod_pct'] > 0).mean():.1f}%")

    print("\n--- WALK-FORWARD REPLAY (min_n=10 warmup, cost=0.06% RT) ---")
    summarize_wf(wf, 1, "T1 full")
    summarize_wf(wf, 2, "T2 full")
    summarize_wf(wf, 3, "T1 half + Chandler")

    out_st = run_orb_v4(df5, df1d, min_n=10, use_st=True, cost_pct=0.06)
    print("\n--- WALK-FORWARD WITH SUPERTREND(10,3) FILTER (min_n=10) ---")
    summarize_wf(out_st["wf"], 1, "T1 full (ST)")
    summarize_wf(out_st["wf"], 2, "T2 full (ST)")
    summarize_wf(out_st["wf"], 3, "T1 half + Chandler(ST)")

    print("\n--- APEX MATRIX V70 COMPONENTS ON NIFTY 5m ORB (CONSERVATIVE SL-FIRST) ---")
    summarize_wf(run_orb_apex_hybrid(df5, df1d, use_struct_sl=False, cost_pct=0.06), 1, "Opp-Edge SL (0.06%)")
    summarize_wf(run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, cost_pct=0.06), 1, "Apex StructSL (0.06%)")
    summarize_wf(run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_disp=True, cost_pct=0.06), 1, "+Dispersion (0.06%)")
    summarize_wf(run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_htf=True, cost_pct=0.06), 1, "+HTF+EMA21/50 (0.06%)")
    summarize_wf(run_orb_apex_hybrid(df5, df1d, use_struct_sl=True, use_htf=True, cost_pct=0.12), 1, "+HTF+EMA21/50 (0.12%)")


if __name__ == "__main__":
    main()
