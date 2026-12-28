"""Brutal Reality Stress Audit for Calendar Month-End + Leading Sector Rotation.

No sugarcoating: evaluates BEST vs WORSE across universes (NIFTY 50 vs NIFTY 100
vs Drop-Top-10 Anti-Survivorship), heavy slippage (28.2 / 50 / 80 bps RT),
1-day delayed execution (t+2 Open), Sortino, Calmar, and worst 12M rolling return.
"""

import io
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.ema_cost_audit import STARTING_CAPITAL
from backtests.nifty100_momentum_5y import ensure_nifty100_parquet
from backtests.sector_calendar_rotation_audit import fetch_industry_map, run_calendar_sector_rotation
from backtests.swing_momentum_5y_audit import summarize_portfolio


NIFTY50_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"


def fetch_nifty50_symbols() -> set[str]:
    req = urllib.request.Request(NIFTY50_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    return set(df["Symbol"].str.strip())


def brutal_metrics(name: str, eq: pd.Series, tr_bps: list[float], warmup: int = 200) -> dict:
    s = summarize_portfolio(name, eq, tr_bps, warmup_idx=warmup)
    eq_w = eq.iloc[warmup:]
    rets = eq_w.pct_change().dropna()
    downside = rets[rets < 0]
    down_std = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252)) if len(downside) > 0 else 0.0
    ann_ret = float(rets.mean() * 252)
    sortino = ann_ret / down_std if down_std > 0 else 0.0
    calmar = abs(s["cagr"] / s["max_dd"]) if s["max_dd"] < 0 else 0.0
    roll_12m = ((eq_w / eq_w.shift(252)) - 1.0).dropna() * 100.0
    worst_12m = float(roll_12m.min()) if not roll_12m.empty else 0.0
    best_12m = float(roll_12m.max()) if not roll_12m.empty else 0.0
    s.update({"sortino": sortino, "calmar": calmar, "worst_12m": worst_12m, "best_12m": best_12m})
    return s


def main() -> None:
    stocks_df, nifty_df = ensure_nifty100_parquet()
    industry_map = fetch_industry_map()
    n50_syms = fetch_nifty50_symbols()

    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    n50_cols = [c for c in close_mat.columns if c in n50_syms]
    valid_200 = close_mat.columns[close_mat.iloc[200].notna()]
    top10_win = set((close_mat[valid_200].iloc[-1] / close_mat[valid_200].iloc[200] - 1.0).sort_values(ascending=False).head(10).index)
    no_top10_cols = [c for c in valid_200 if c not in top10_win]

    nifty_eq = STARTING_CAPITAL * (nifty_c / nifty_c.iloc[200])

    # Run brutal stress battery (all Post-20% STCG Tax + Leading Sector + Max 2/Sector)
    runs = [
        ("Benchmark: NIFTY 50 Index", nifty_eq, []),
    ]

    specs = [
        ("1. N100 Base (28.2 bps, t+1 Open)",      close_mat,                 open_mat,                 0.0,   0),
        ("2. N100 Slip Stress (50 bps RT)",       close_mat,                 open_mat,                 10.9,  0),
        ("3. N100 Extreme Slip (80 bps RT)",      close_mat,                 open_mat,                 25.9,  0),
        ("4. N100 1-Day Late Exec (t+2 Open)",    close_mat,                 open_mat,                 0.0,   1),
        ("5. NIFTY 50 Only (49 stks, 28.2 bps)",  close_mat[n50_cols],       open_mat[n50_cols],       0.0,   0),
        ("6. Worst-Case (NoTop10 + 50bps + Tax)", close_mat[no_top10_cols],  open_mat[no_top10_cols],  10.9,  0),
    ]

    for label, cm, om, extra_bps, delay in specs:
        eq, tr, _ = run_calendar_sector_rotation(
            cm, om, nifty_c, industry_map,
            top_k=8, use_calendar_month_end=True, max_per_sector=2,
            require_leading_sector=True, cash_annual_yield=0.065, stcg_rate=0.20,
            extra_leg_slippage_bps=extra_bps, exec_delay_bars=delay,
        )
        runs.append((label, eq, tr))

    metrics = [brutal_metrics(lbl, eq, tr) for lbl, eq, tr in runs]

    print("=== BRUTAL STRESS AUDIT (POST-20% STCG TAX, LEADING SECTOR + MAX 2/SECTOR) ===")
    hdr = f"{'Scenario':<40} {'CAGR %':>7} {'MaxDD':>7} {'Sharpe':>6} {'Sortino':>7} {'Calmar':>6} {'OOS %':>7} {'Worst12M':>9}"
    print(hdr)
    print("-" * len(hdr))
    for m in metrics:
        print(
            f"{m['name']:<40} "
            f"{m['cagr']:>+6.2f}% "
            f"{m['max_dd']:>6.2f}% "
            f"{m['sharpe']:>6.2f} "
            f"{m['sortino']:>7.2f} "
            f"{m['calmar']:>6.2f} "
            f"{m['ret_r']:>+6.2f}% "
            f"{m['worst_12m']:>+8.2f}%"
        )

    best_s = max(metrics[1:], key=lambda x: x["sharpe"])
    worst_s = min(metrics[1:], key=lambda x: x["cagr"])
    print(f"\nBEST  (Post-Tax Risk-Adj): {best_s['name']} -> CAGR {best_s['cagr']:+.2f}%, Sharpe {best_s['sharpe']:.2f}, Sortino {best_s['sortino']:.2f}, Calmar {best_s['calmar']:.2f}")
    print(f"WORSE (Hardest Stress)   : {worst_s['name']} -> CAGR {worst_s['cagr']:+.2f}%, MaxDD {worst_s['max_dd']:.2f}%, Worst12M {worst_s['worst_12m']:+.2f}% (vs NIFTY {metrics[0]['cagr']:+.2f}% / {metrics[0]['worst_12m']:+.2f}%)")


if __name__ == "__main__":
    main()
