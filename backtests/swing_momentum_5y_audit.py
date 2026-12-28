"""Option B Audit: 5-Year Daily Swing & Momentum Strategies on 12 NIFTY 50 Leaders.

Uses DuckDB + Parquet (4GB memory limit) with strict zero-lookahead
(signal at day t close -> next-day Open execution) and full NSE Equity
Delivery (CNC, ~28.2 bps RT) statutory costs + slippage from ema_cost_audit.py.

Compares 3 textbook daily architectures across 5 years (Early vs Recent OOS split):
1. Daily EMA(20/50) + EMA(200) Trend Filter (per-stock equal-weight portfolio)
2. Daily Donchian(20) Breakout + ATR(14)*2.5 Chandelier Trail + EMA(200)
3. Monthly Top-4 Risk-Adjusted Momentum Rotation (126d Return / 63d Vol + EMA200)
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

from backtests.ema_cost_audit import PROFILES, STARTING_CAPITAL
from backtests.nifty50_basket_audit import NIFTY50_BASKET
from backtests.orb_v4_nifty_audit import _clean_yf, compute_wilder_atr


PARQUET_5Y = ROOT / "nifty50_daily_5y.parquet"
CNC_PROFILE = PROFILES[2]  # NSE Equity Delivery (CNC): 0.10% STT both sides + stamp + exch + SEBI + GST + 3bps/leg slippage


def ensure_5y_daily_parquet() -> pd.DataFrame:
    """Download & cache 5y adjusted daily OHLCV for 12 NIFTY 50 stocks + ^NSEI."""
    if not PARQUET_5Y.exists():
        frames = []
        for sym in NIFTY50_BASKET + ["^NSEI"]:
            ticker = sym if sym.startswith("^") else f"{sym}.NS"
            df = yf.download(ticker, period="5y", interval="1d", progress=False, auto_adjust=True)
            df = _clean_yf(df)
            df["Symbol"] = sym
            df["Datetime"] = pd.to_datetime(df["Datetime"]).dt.tz_localize(None)
            frames.append(df[["Datetime", "Symbol", "Open", "High", "Low", "Close", "Volume"]])
        full = pd.concat(frames, ignore_index=True).dropna(subset=["Open", "High", "Low", "Close"])
        full.to_parquet(PARQUET_5Y, index=False)

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df = con.execute(f"SELECT * FROM '{PARQUET_5Y.as_posix()}' ORDER BY Symbol, Datetime ASC").fetchdf()
    con.close()
    return df


def _simulate_stock_next_open(
    df_sym: pd.DataFrame,
    signal_series: pd.Series,
    alloc_cap: float,
) -> tuple[pd.Series, list[float]]:
    """Simulate a single stock with signal[t] -> execute at Open[t+1], net of CNC costs."""
    dates = df_sym["Datetime"].to_numpy()
    opens = df_sym["Open"].to_numpy()
    closes = df_sym["Close"].to_numpy()
    sig = signal_series.fillna(0).astype(int).to_numpy()

    n = len(df_sym)
    eq = alloc_cap
    equities = np.full(n, alloc_cap, dtype=np.float64)
    in_pos = False
    shares = 0.0
    trade_start_eq = alloc_cap
    trade_rets_bps: list[float] = []

    for i in range(n):
        # Execute yesterday's end-of-day signal at today's Open
        want_pos = (sig[i - 1] == 1) if i > 0 else False

        if not in_pos and want_pos:
            trade_start_eq = eq
            buy_cost = CNC_PROFILE.compute_leg_cost(eq, "buy")["total"]
            investable = max(0.0, eq - buy_cost)
            shares = investable / opens[i] if opens[i] > 0 else 0.0
            in_pos = True
        elif in_pos and not want_pos:
            proceeds = shares * opens[i]
            sell_cost = CNC_PROFILE.compute_leg_cost(proceeds, "sell")["total"]
            eq = max(0.0, proceeds - sell_cost)
            shares = 0.0
            in_pos = False
            if trade_start_eq > 0:
                trade_rets_bps.append(((eq / trade_start_eq) - 1.0) * 10_000.0)

        equities[i] = (shares * closes[i]) if in_pos else eq

    # Mark-to-market open position at final close without fake closed-trade count
    return pd.Series(equities, index=pd.Index(dates, name="Datetime")), trade_rets_bps


def run_ema_trend_portfolio(stock_dfs: dict[str, pd.DataFrame]) -> tuple[pd.Series, list[float]]:
    """Strategy 1: Daily EMA(20) > EMA(50) & Close > EMA(200), equal-weight 12 stocks."""
    per_stock_cap = STARTING_CAPITAL / len(stock_dfs)
    curves = []
    all_trades: list[float] = []
    for sym, df_s in stock_dfs.items():
        c = df_s["Close"]
        e20 = c.ewm(span=20, adjust=False).mean()
        e50 = c.ewm(span=50, adjust=False).mean()
        e200 = c.ewm(span=200, adjust=False).mean()
        sig = ((e20 > e50) & (c > e200)).astype(int)
        # Warmup 200 days before taking trades
        sig.iloc[:200] = 0
        eq_s, tr = _simulate_stock_next_open(df_s, sig, per_stock_cap)
        curves.append(eq_s.rename(sym))
        all_trades.extend(tr)
    port = pd.concat(curves, axis=1).ffill().sum(axis=1)
    return port, all_trades


def run_donchian_atr_portfolio(stock_dfs: dict[str, pd.DataFrame]) -> tuple[pd.Series, list[float]]:
    """Strategy 2: 20d High Breakout + Close > EMA(200), exit on 2.5*ATR(14) trail or 10d Low."""
    per_stock_cap = STARTING_CAPITAL / len(stock_dfs)
    curves = []
    all_trades: list[float] = []

    for sym, df_s in stock_dfs.items():
        h = df_s["High"]
        l = df_s["Low"]
        c = df_s["Close"]
        e200 = c.ewm(span=200, adjust=False).mean()
        atr14 = compute_wilder_atr(h, l, c, 14)
        don_hi20 = h.rolling(20).max().shift(1)
        don_lo10 = l.rolling(10).min().shift(1)

        sig = np.zeros(len(df_s), dtype=int)
        in_pos = 0
        peak_c = 0.0
        trail_stop = 0.0
        for i in range(200, len(df_s)):
            ci = float(c.iloc[i])
            if in_pos == 0:
                if ci > float(don_hi20.iloc[i]) and ci > float(e200.iloc[i]):
                    in_pos = 1
                    peak_c = ci
                    trail_stop = ci - 2.5 * float(atr14.iloc[i])
            else:
                peak_c = max(peak_c, ci)
                trail_stop = max(trail_stop, peak_c - 2.5 * float(atr14.iloc[i]))
                if ci < trail_stop or ci < float(don_lo10.iloc[i]):
                    in_pos = 0
            sig[i] = in_pos

        eq_s, tr = _simulate_stock_next_open(df_s, pd.Series(sig, index=df_s.index), per_stock_cap)
        curves.append(eq_s.rename(sym))
        all_trades.extend(tr)

    port = pd.concat(curves, axis=1).ffill().sum(axis=1)
    return port, all_trades


def run_momentum_rotation_portfolio(
    stock_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    top_k: int = 4,
    rebal_days: int = 21,
) -> tuple[pd.Series, list[float]]:
    """Strategy 3: Monthly Top-4 Risk-Adjusted Momentum (126d ret / 63d vol) + EMA200 & NIFTY>EMA200."""
    # Align close & open matrices across all 12 stocks
    close_mat = pd.concat({s: d.set_index("Datetime")["Close"] for s, d in stock_dfs.items()}, axis=1).ffill()
    open_mat = pd.concat({s: d.set_index("Datetime")["Open"] for s, d in stock_dfs.items()}, axis=1).ffill()
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()
    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()

    ema200_mat = close_mat.ewm(span=200, adjust=False).mean()
    ret126 = close_mat.pct_change(126)
    vol63 = close_mat.pct_change().rolling(63).std() * np.sqrt(252)
    score_mat = ret126 / vol63.replace(0, np.nan)

    dates = close_mat.index
    n = len(dates)
    cash = STARTING_CAPITAL
    holdings: dict[str, float] = {}  # sym -> shares
    entry_cost_basis: dict[str, float] = {}
    trade_rets_bps: list[float] = []
    port_eq = np.full(n, STARTING_CAPITAL, dtype=np.float64)

    target_syms: set[str] = set()
    rebal_pending = False

    for i in range(n):
        # Execute pending rebalance at today's Open
        if rebal_pending:
            # 1. Sell names no longer in target_syms
            for sym in list(holdings.keys()):
                if sym not in target_syms:
                    px = float(open_mat[sym].iloc[i])
                    proceeds = holdings.pop(sym) * px
                    sell_cost = CNC_PROFILE.compute_leg_cost(proceeds, "sell")["total"]
                    net_proc = max(0.0, proceeds - sell_cost)
                    cash += net_proc
                    basis = entry_cost_basis.pop(sym, net_proc)
                    if basis > 0:
                        trade_rets_bps.append(((net_proc / basis) - 1.0) * 10_000.0)

            # 2. Compute current total equity at today's Open
            cur_eq = cash + sum(holdings[s] * float(open_mat[s].iloc[i]) for s in holdings)

            # 3. Rebalance / buy into target_syms (equal slot = cur_eq / top_k)
            if target_syms:
                slot_cap = cur_eq / top_k
                for sym in sorted(target_syms):
                    px = float(open_mat[sym].iloc[i])
                    if np.isnan(px) or px <= 0:
                        continue
                    cur_val = holdings.get(sym, 0.0) * px
                    if sym not in holdings and cash > 100.0:
                        alloc = min(slot_cap, cash)
                        buy_cost = CNC_PROFILE.compute_leg_cost(alloc, "buy")["total"]
                        sh = max(0.0, alloc - buy_cost) / px
                        holdings[sym] = sh
                        entry_cost_basis[sym] = alloc
                        cash -= alloc
                    elif sym in holdings and abs(cur_val - slot_cap) > slot_cap * 0.20:
                        # Trim excess back to cash if drifted >20%
                        if cur_val > slot_cap:
                            trim_val = cur_val - slot_cap
                            sh_trim = trim_val / px
                            sell_cost = CNC_PROFILE.compute_leg_cost(trim_val, "sell")["total"]
                            holdings[sym] -= sh_trim
                            cash += max(0.0, trim_val - sell_cost)
            rebal_pending = False

        # Mark-to-market at Close[i]
        eq_close = cash + sum(holdings[s] * float(close_mat[s].iloc[i]) for s in holdings)
        port_eq[i] = eq_close

        # Decide next rebalance at Close[i] (after 200d warmup)
        if i >= 200 and (i - 200) % rebal_days == 0 and i + 1 < n:
            if float(nifty_c.iloc[i]) <= float(nifty_e200.iloc[i]):
                target_syms = set()
            else:
                row_scores = score_mat.iloc[i]
                eligible = row_scores[
                    (close_mat.iloc[i] > ema200_mat.iloc[i]) & (ret126.iloc[i] > 0)
                ].dropna()
                target_syms = set(eligible.sort_values(ascending=False).head(top_k).index.tolist())
            rebal_pending = True

    return pd.Series(port_eq, index=dates), trade_rets_bps


def summarize_portfolio(
    name: str,
    eq: pd.Series,
    trades_bps: list[float],
    warmup_idx: int = 200,
) -> dict:
    eq_w = eq.iloc[warmup_idx:].copy()
    rets = eq_w.pct_change().dropna()
    years = max((eq_w.index[-1] - eq_w.index[0]).days / 365.25, 0.1)
    tot_ret = ((eq_w.iloc[-1] / eq_w.iloc[0]) - 1.0) * 100.0
    cagr = ((eq_w.iloc[-1] / eq_w.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
    peak = eq_w.cummax()
    max_dd = float(((eq_w - peak) / peak).min() * 100.0)
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252)) if rets.std() > 0 else 0.0

    # Early vs Recent split on post-warmup window
    mid = len(eq_w) // 2
    eq_e = eq_w.iloc[: mid + 1]
    eq_r = eq_w.iloc[mid:]
    ret_e = ((eq_e.iloc[-1] / eq_e.iloc[0]) - 1.0) * 100.0
    dd_e = float(((eq_e - eq_e.cummax()) / eq_e.cummax()).min() * 100.0)
    ret_r = ((eq_r.iloc[-1] / eq_r.iloc[0]) - 1.0) * 100.0
    dd_r = float(((eq_r - eq_r.cummax()) / eq_r.cummax()).min() * 100.0)

    n_tr = len(trades_bps)
    wr = (100.0 * sum(1 for x in trades_bps if x > 0) / n_tr) if n_tr > 0 else 0.0
    exp_bps = float(np.mean(trades_bps)) if n_tr > 0 else 0.0
    avg_w = float(np.mean([x for x in trades_bps if x > 0])) if any(x > 0 for x in trades_bps) else 0.0
    avg_l = float(np.mean([x for x in trades_bps if x <= 0])) if any(x <= 0 for x in trades_bps) else 0.0

    return {
        "name": name,
        "start": eq_w.index[0].strftime("%Y-%m-%d"),
        "end": eq_w.index[-1].strftime("%Y-%m-%d"),
        "split": eq_w.index[mid].strftime("%Y-%m-%d"),
        "tot_ret": tot_ret,
        "cagr": cagr,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "trades": n_tr,
        "wr": wr,
        "exp_bps": exp_bps,
        "avg_w": avg_w,
        "avg_l": avg_l,
        "ret_e": ret_e,
        "dd_e": dd_e,
        "ret_r": ret_r,
        "dd_r": dd_r,
    }


def main() -> None:
    df = ensure_5y_daily_parquet()
    stock_dfs = {s: df[df["Symbol"] == s].reset_index(drop=True) for s in NIFTY50_BASKET}
    nifty_df = df[df["Symbol"] == "^NSEI"].reset_index(drop=True)

    # Benchmarks (post 200d warmup)
    nifty_eq = STARTING_CAPITAL * (nifty_df.set_index("Datetime")["Close"] / nifty_df.set_index("Datetime")["Close"].iloc[200])
    eq_wt_mat = pd.concat({s: d.set_index("Datetime")["Close"] for s, d in stock_dfs.items()}, axis=1).ffill()
    ew_eq = STARTING_CAPITAL * (eq_wt_mat.div(eq_wt_mat.iloc[200]).mean(axis=1))

    eq_s1, tr_s1 = run_ema_trend_portfolio(stock_dfs)
    eq_s2, tr_s2 = run_donchian_atr_portfolio(stock_dfs)
    eq_s3, tr_s3 = run_momentum_rotation_portfolio(stock_dfs, nifty_df, top_k=4, rebal_days=21)

    summaries = [
        summarize_portfolio("Benchmark: NIFTY 50 Index", nifty_eq, []),
        summarize_portfolio("Benchmark: 12-Stock EqWt B&H", ew_eq, []),
        summarize_portfolio("1. Daily EMA(20/50)+EMA200 (CNC)", eq_s1, tr_s1),
        summarize_portfolio("2. Donchian20+ATR2.5+EMA200 (CNC)", eq_s2, tr_s2),
        summarize_portfolio("3. Monthly Top-4 Mom+EMA200 (CNC)", eq_s3, tr_s3),
    ]

    s0 = summaries[0]
    print(f"=== OPTION B: 5-YEAR DAILY SWING & MOMENTUM AUDIT (NSE CNC ~{CNC_PROFILE.round_trip_bps_estimate():.1f} bps RT) ===")
    print(f"Post-Warmup Window: {s0['start']} -> {s0['end']} (Split: {s0['split']})\n")

    hdr = f"{'Strategy':<35} {'Total %':>9} {'CAGR %':>8} {'Max DD':>8} {'Sharpe':>7} {'Trades':>7} {'Win %':>7} {'Exp(bps)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        tr_str = f"{s['trades']:>7d}" if s["trades"] > 0 else "    B&H"
        wr_str = f"{s['wr']:>6.1f}%" if s["trades"] > 0 else "     --"
        ex_str = f"{s['exp_bps']:>+9.1f}" if s["trades"] > 0 else "       --"
        print(
            f"{s['name']:<35} "
            f"{s['tot_ret']:>+8.2f}% "
            f"{s['cagr']:>+7.2f}% "
            f"{s['max_dd']:>7.2f}% "
            f"{s['sharpe']:>7.2f} "
            f"{tr_str} "
            f"{wr_str} "
            f"{ex_str}"
        )

    print("\n--- TEMPORAL CONSISTENCY (EARLY HALF vs RECENT HALF OOS) & TRADE PAYOFF ---")
    for s in summaries:
        extra = ""
        if s["trades"] > 0:
            extra = f" | AvgWin={s['avg_w']:+.0f}bps AvgLoss={s['avg_l']:+.0f}bps"
        print(
            f"  {s['name']:<35} | Early: {s['ret_e']:>+6.2f}% (DD {s['dd_e']:>6.2f}%) "
            f"| Recent: {s['ret_r']:>+6.2f}% (DD {s['dd_r']:>6.2f}%){extra}"
        )


if __name__ == "__main__":
    main()
