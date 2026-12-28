"""5-Year Monthly Risk-Adjusted Momentum Rotation across Full NIFTY 100 Universe.

Uses DuckDB + Parquet (4GB memory limit) with zero-lookahead (signal at Close[t] ->
Next-Day Open[t+1] execution), full NSE Equity Delivery (CNC ~28.2 bps RT) costs,
optional 6.5% p.a. Liquid ETF yield on idle cash, and Early vs Recent OOS split.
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

from backtests.ema_cost_audit import STARTING_CAPITAL
from backtests.swing_momentum_5y_audit import CNC_PROFILE, summarize_portfolio


NIFTY100_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"
PARQUET_N100 = ROOT / "nifty100_daily_5y.parquet"


def ensure_nifty100_parquet() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download/cache 5Y adjusted daily Close/Open for NIFTY 100 + ^NSEI."""
    if not PARQUET_N100.exists():
        req = urllib.request.Request(NIFTY100_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            idx_df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
        syms = [s.strip() for s in idx_df["Symbol"].dropna().unique()]
        yf_tickers = [f"{s}.NS" for s in syms] + ["^NSEI"]

        raw = yf.download(
            yf_tickers,
            period="5y",
            interval="1d",
            progress=False,
            auto_adjust=True,
            threads=True,
        )
        opens = raw["Open"].copy()
        closes = raw["Close"].copy()
        opens.index = pd.to_datetime(opens.index).tz_localize(None)
        closes.index = pd.to_datetime(closes.index).tz_localize(None)

        records = []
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
            # Guard against unadjusted corporate-action glitches
            daily_jump = sub["Close"].pct_change().dropna()
            if sym != "^NSEI" and ((daily_jump > 0.65).any() or (daily_jump < -0.50).any()):
                continue
            records.append(sub)

        full = pd.concat(records, ignore_index=True)
        full.to_parquet(PARQUET_N100, index=False)

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df = con.execute(f"SELECT * FROM '{PARQUET_N100.as_posix()}' ORDER BY Datetime, Symbol ASC").fetchdf()
    con.close()

    nifty_df = df[df["Symbol"] == "^NSEI"].sort_values("Datetime").reset_index(drop=True)
    stocks_df = df[df["Symbol"] != "^NSEI"].copy()
    return stocks_df, nifty_df


def run_nifty100_rotation(
    close_mat: pd.DataFrame,
    open_mat: pd.DataFrame,
    nifty_c: pd.Series,
    top_k: int = 8,
    rebal_days: int = 21,
    cash_annual_yield: float = 0.0,
    use_nifty_regime: bool = True,
) -> tuple[pd.Series, list[float]]:
    """Simulate Monthly Top-K Risk-Adjusted Momentum across NIFTY 100 net of CNC costs."""
    dates = close_mat.index
    n = len(dates)
    daily_cash_rate = (1.0 + cash_annual_yield) ** (1.0 / 252.0) - 1.0

    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    ema200_mat = close_mat.ewm(span=200, adjust=False).mean()
    ret126 = close_mat.pct_change(126, fill_method=None)
    vol63 = close_mat.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)
    score_mat = ret126 / vol63.replace(0.0, np.nan)

    cash = STARTING_CAPITAL
    holdings: dict[str, float] = {}
    basis_map: dict[str, float] = {}
    trade_rets_bps: list[float] = []
    port_eq = np.full(n, STARTING_CAPITAL, dtype=np.float64)

    target_syms: set[str] = set()
    rebal_pending = False

    for i in range(n):
        if i > 0 and cash > 0 and cash_annual_yield > 0:
            cash *= (1.0 + daily_cash_rate)

        if rebal_pending:
            for sym in list(holdings.keys()):
                if sym not in target_syms:
                    px = float(open_mat[sym].iloc[i])
                    if np.isnan(px) or px <= 0:
                        px = float(close_mat[sym].iloc[i - 1])
                    proceeds = holdings.pop(sym) * px
                    sell_cost = CNC_PROFILE.compute_leg_cost(proceeds, "sell")["total"]
                    net_proc = max(0.0, proceeds - sell_cost)
                    cash += net_proc
                    basis = basis_map.pop(sym, net_proc)
                    if basis > 0:
                        trade_rets_bps.append(((net_proc / basis) - 1.0) * 10_000.0)

            cur_eq = cash + sum(
                holdings[s] * (float(open_mat[s].iloc[i]) if not np.isnan(open_mat[s].iloc[i]) else float(close_mat[s].iloc[i - 1]))
                for s in holdings
            )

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
                        holdings[sym] = max(0.0, alloc - buy_cost) / px
                        basis_map[sym] = alloc
                        cash -= alloc
                    elif sym in holdings and abs(cur_val - slot_cap) > slot_cap * 0.25:
                        if cur_val > slot_cap:
                            trim_val = cur_val - slot_cap
                            sell_cost = CNC_PROFILE.compute_leg_cost(trim_val, "sell")["total"]
                            holdings[sym] -= trim_val / px
                            cash += max(0.0, trim_val - sell_cost)
            rebal_pending = False

        eq_close = cash + sum(
            holdings[s] * float(close_mat[s].iloc[i])
            for s in holdings
            if not np.isnan(close_mat[s].iloc[i])
        )
        port_eq[i] = eq_close

        if i >= 200 and (i - 200) % rebal_days == 0 and i + 1 < n:
            if use_nifty_regime and float(nifty_c.iloc[i]) <= float(nifty_e200.iloc[i]):
                target_syms = set()
            else:
                row_scores = score_mat.iloc[i]
                eligible = row_scores[
                    (close_mat.iloc[i] > ema200_mat.iloc[i]) & (ret126.iloc[i] > 0)
                ].dropna()
                target_syms = set(eligible.sort_values(ascending=False).head(top_k).index.tolist())
            rebal_pending = True

    return pd.Series(port_eq, index=dates), trade_rets_bps


def main() -> None:
    stocks_df, nifty_df = ensure_nifty100_parquet()
    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    n_syms = close_mat.shape[1]
    nifty_eq = STARTING_CAPITAL * (nifty_c / nifty_c.iloc[200])
    # Equal-weight benchmark using valid stocks present at day 200
    valid_200 = close_mat.columns[close_mat.iloc[200].notna()]
    ew_eq = STARTING_CAPITAL * (close_mat[valid_200].div(close_mat[valid_200].iloc[200]).mean(axis=1))

    configs = [
        ("1. Top-5  Mom+EMA200 (0% cash)",     dict(top_k=5,  cash_annual_yield=0.0,   use_nifty_regime=True)),
        ("2. Top-8  Mom+EMA200 (0% cash)",     dict(top_k=8,  cash_annual_yield=0.0,   use_nifty_regime=True)),
        ("3. Top-10 Mom+EMA200 (0% cash)",     dict(top_k=10, cash_annual_yield=0.0,   use_nifty_regime=True)),
        ("4. Top-8  Mom+EMA200 (6.5% LiqETF)", dict(top_k=8,  cash_annual_yield=0.065, use_nifty_regime=True)),
        ("5. Top-10 Mom+EMA200 (6.5% LiqETF)", dict(top_k=10, cash_annual_yield=0.065, use_nifty_regime=True)),
        ("6. Top-10 Pure StockMom (No NIFTY)", dict(top_k=10, cash_annual_yield=0.065, use_nifty_regime=False)),
    ]

    summaries = [
        summarize_portfolio("Benchmark: NIFTY 50 Index", nifty_eq, []),
        summarize_portfolio(f"Benchmark: N100 EqWt ({len(valid_200)} stks)", ew_eq, []),
    ]
    for label, kw in configs:
        eq, tr = run_nifty100_rotation(close_mat, open_mat, nifty_c, **kw)
        summaries.append(summarize_portfolio(label, eq, tr))

    s0 = summaries[0]
    print(f"=== NIFTY 100 ({n_syms} clean stocks) MONTHLY MOMENTUM ROTATION (5Y, NSE CNC ~28.2 bps RT) ===")
    print(f"Post-Warmup Window: {s0['start']} -> {s0['end']} (Split: {s0['split']})")
    print("Note: Uses current Dec-2026 NIFTY 100 constituents (mild survivorship bias caveat).\n")

    hdr = f"{'Strategy':<37} {'Total %':>9} {'CAGR %':>8} {'Max DD':>8} {'Sharpe':>7} {'Trades':>7} {'Win %':>7} {'Exp(bps)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        tr_str = f"{s['trades']:>7d}" if s["trades"] > 0 else "    B&H"
        wr_str = f"{s['wr']:>6.1f}%" if s["trades"] > 0 else "     --"
        ex_str = f"{s['exp_bps']:>+9.1f}" if s["trades"] > 0 else "       --"
        print(
            f"{s['name']:<37} "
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
        extra = f" | AvgWin={s['avg_w']:+.0f}bps AvgLoss={s['avg_l']:+.0f}bps" if s["trades"] > 0 else ""
        print(
            f"  {s['name']:<37} | Early: {s['ret_e']:>+6.2f}% (DD {s['dd_e']:>6.2f}%) "
            f"| Recent: {s['ret_r']:>+6.2f}% (DD {s['dd_r']:>6.2f}%){extra}"
        )


if __name__ == "__main__":
    main()
