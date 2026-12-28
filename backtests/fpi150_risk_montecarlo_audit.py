"""Remaining Phase 2 & 3 Audit on Smart-Money NIFTY INDIA FPI 150.

1. Compares Equal-Weight (12.5% slot) vs Inverse-Volatility Sizing (1/vol_63d)
   vs Drawdown Circuit Breaker (-10% DD -> 50% exposure) net of 28.2 bps CNC
   and 20% FY STCG tax.
2. Runs 2,000-path 3-Month Block-Bootstrap Monte Carlo simulations on the winning
   FPI 150 monthly return stream to estimate 95% tail Max Drawdown & CAGR bands.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.brutal_stress_audit import brutal_metrics
from backtests.ema_cost_audit import STARTING_CAPITAL
from backtests.multi_index_brutal_audit import INDEX_URLS, ensure_total_market_parquet, fetch_index_meta
from backtests.sector_calendar_rotation_audit import compute_sector_indices
from backtests.swing_momentum_5y_audit import CNC_PROFILE


def run_fpi150_risk_variant(
    close_mat: pd.DataFrame,
    open_mat: pd.DataFrame,
    nifty_c: pd.Series,
    industry_map: dict[str, str],
    use_inv_vol: bool = False,
    dd_breaker_pct: float | None = None,
    cash_annual_yield: float = 0.065,
    stcg_rate: float = 0.20,
) -> pd.Series:
    dates = close_mat.index
    n = len(dates)
    daily_cash_rate = (1.0 + cash_annual_yield) ** (1.0 / 252.0) - 1.0

    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    nifty_r20 = nifty_c.pct_change(20)
    nifty_r60 = nifty_c.pct_change(60)
    ema200_mat = close_mat.ewm(span=200, adjust=False).mean()
    ret126 = close_mat.pct_change(126, fill_method=None)
    vol63 = close_mat.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)
    score_mat = ret126 / vol63.replace(0.0, np.nan)

    sec_groups, sec_norm, sec_e200, sec_r20, sec_r60 = compute_sector_indices(close_mat, industry_map)

    cash = STARTING_CAPITAL
    holdings: dict[str, float] = {}
    basis_map: dict[str, float] = {}
    port_eq = np.full(n, STARTING_CAPITAL, dtype=np.float64)
    peak_eq = STARTING_CAPITAL
    half_risk_mode = False

    fy_realized = 0.0
    carry_loss = 0.0
    cur_fy = dates[0].year + (1 if dates[0].month >= 4 else 0)

    target_weights: dict[str, float] = {}
    rebal_pending = False

    for i in range(n):
        d_dt = dates[i]
        fy = d_dt.year + (1 if d_dt.month >= 4 else 0)
        if fy != cur_fy:
            taxable = fy_realized - carry_loss
            if taxable > 0:
                cash = max(0.0, cash - taxable * stcg_rate)
                carry_loss = 0.0
            else:
                carry_loss = max(0.0, -taxable)
            fy_realized = 0.0
            cur_fy = fy

        if i > 0 and cash > 0:
            cash *= (1.0 + daily_cash_rate)

        if rebal_pending:
            for sym in list(holdings.keys()):
                if sym not in target_weights:
                    px = float(open_mat[sym].iloc[i])
                    if np.isnan(px) or px <= 0:
                        px = float(close_mat[sym].iloc[i - 1])
                    proceeds = holdings.pop(sym) * px
                    sell_cost = CNC_PROFILE.compute_leg_cost(proceeds, "sell")["total"]
                    net_proc = max(0.0, proceeds - sell_cost)
                    cash += net_proc
                    basis = basis_map.pop(sym, net_proc)
                    fy_realized += (net_proc - basis)

            cur_eq = cash + sum(
                holdings[s] * (float(open_mat[s].iloc[i]) if not np.isnan(open_mat[s].iloc[i]) else float(close_mat[s].iloc[i - 1]))
                for s in holdings
            )

            # Rebalance held and new stocks toward target_weights
            for sym, w in sorted(target_weights.items()):
                px = float(open_mat[sym].iloc[i])
                if np.isnan(px) or px <= 0:
                    continue
                target_val = cur_eq * w
                cur_val = holdings.get(sym, 0.0) * px
                if sym not in holdings and cash > 100.0:
                    alloc = min(target_val, cash)
                    buy_cost = CNC_PROFILE.compute_leg_cost(alloc, "buy")["total"]
                    holdings[sym] = max(0.0, alloc - buy_cost) / px
                    basis_map[sym] = alloc
                    cash -= alloc
                elif sym in holdings and abs(cur_val - target_val) > max(target_val * 0.25, 100.0):
                    if cur_val > target_val:
                        trim_val = cur_val - target_val
                        sell_cost = CNC_PROFILE.compute_leg_cost(trim_val, "sell")["total"]
                        frac = min(1.0, trim_val / cur_val) if cur_val > 0 else 0.0
                        cost_part = basis_map.get(sym, 0.0) * frac
                        basis_map[sym] = max(0.0, basis_map.get(sym, 0.0) - cost_part)
                        net_trim = max(0.0, trim_val - sell_cost)
                        fy_realized += (net_trim - cost_part)
                        holdings[sym] -= trim_val / px
                        cash += net_trim
            rebal_pending = False

        eq_close = cash + sum(
            holdings[s] * float(close_mat[s].iloc[i])
            for s in holdings
            if not np.isnan(close_mat[s].iloc[i])
        )
        port_eq[i] = eq_close

        if i >= 200:
            peak_eq = max(peak_eq, eq_close)
            cur_dd_pct = ((eq_close - peak_eq) / peak_eq) * 100.0
            if dd_breaker_pct is not None:
                if cur_dd_pct <= dd_breaker_pct:
                    half_risk_mode = True
                elif cur_dd_pct >= dd_breaker_pct * 0.4:
                    half_risk_mode = False

        if i >= 200 and i + 1 < n and (dates[i].month != dates[i + 1].month):
            if float(nifty_c.iloc[i]) <= float(nifty_e200.iloc[i]):
                target_weights = {}
            else:
                nr20, nr60 = float(nifty_r20.iloc[i]), float(nifty_r60.iloc[i])
                leading = {
                    ind for ind in sec_groups
                    if (float(sec_norm[ind].iloc[i]) > float(sec_e200[ind].iloc[i]))
                    and ((float(sec_r20[ind].iloc[i]) > nr20) or (float(sec_r60[ind].iloc[i]) > nr60))
                }
                elig = score_mat.iloc[i][(close_mat.iloc[i] > ema200_mat.iloc[i]) & (ret126.iloc[i] > 0)].dropna().sort_values(ascending=False)
                picks, cnt = [], {}
                for sym in elig.index:
                    ind = industry_map.get(sym, "Other")
                    if ind not in leading or cnt.get(ind, 0) >= 2:
                        continue
                    picks.append(sym)
                    cnt[ind] = cnt.get(ind, 0) + 1
                    if len(picks) >= 8:
                        break

                exposure = 0.5 if half_risk_mode else 1.0
                if not picks:
                    target_weights = {}
                elif use_inv_vol:
                    inv_v = np.array([1.0 / max(float(vol63[s].iloc[i]), 0.10) for s in picks])
                    w = inv_v / inv_v.sum()
                    # Cap any single stock at 20%
                    w = np.minimum(w, 0.20)
                    w = (w / w.sum()) * (exposure * (len(picks) / 8.0))
                    target_weights = dict(zip(picks, w.tolist()))
                else:
                    target_weights = {s: (exposure / 8.0) for s in picks}
            rebal_pending = True

    return pd.Series(port_eq, index=dates)


def monte_carlo_block_bootstrap(eq_series: pd.Series, n_sims: int = 2000, block_len: int = 3) -> dict:
    """2,000-path 3-month block bootstrap on post-warmup monthly returns."""
    eq_w = eq_series.iloc[200:]
    monthly_eq = eq_w.resample("ME").last().dropna()
    m_rets = monthly_eq.pct_change().dropna().to_numpy()
    m = len(m_rets)
    years = m / 12.0

    rng = np.random.default_rng(42)
    cagrs = np.empty(n_sims)
    mdds = np.empty(n_sims)
    n_blocks = int(np.ceil(m / block_len))

    for s in range(n_sims):
        starts = rng.integers(0, m - block_len + 1, size=n_blocks)
        path = np.concatenate([m_rets[st : st + block_len] for st in starts])[:m]
        cum = np.cumprod(1.0 + path)
        cagrs[s] = (cum[-1] ** (1.0 / years) - 1.0) * 100.0
        peak = np.maximum.accumulate(np.insert(cum, 0, 1.0))[1:]
        mdds[s] = float(np.min((cum - peak) / peak) * 100.0)

    return {
        "months": m,
        "cagr_p05": float(np.percentile(cagrs, 5)),
        "cagr_p50": float(np.percentile(cagrs, 50)),
        "cagr_p95": float(np.percentile(cagrs, 95)),
        "mdd_p50": float(np.percentile(mdds, 50)),
        "mdd_p95_worst": float(np.percentile(mdds, 5)),
        "mdd_p99_worst": float(np.percentile(mdds, 1)),
        "prob_beat_nifty": float(np.mean(cagrs > 9.64) * 100.0),
        "prob_positive": float(np.mean(cagrs > 0.0) * 100.0),
    }


def main() -> None:
    fpi_syms, ind_map = fetch_index_meta(INDEX_URLS["NIFTY INDIA FPI 150"])
    stocks_df, nifty_df = ensure_total_market_parquet(fpi_syms)
    stocks_df = stocks_df[stocks_df["Symbol"].isin(fpi_syms)].copy()

    cm = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    om = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nc = nifty_df.set_index("Datetime")["Close"].reindex(cm.index).ffill()

    variants = [
        ("1. Equal-Weight (12.5% Slot)",          dict(use_inv_vol=False, dd_breaker_pct=None)),
        ("2. Inverse-Volatility (1/Vol63)",       dict(use_inv_vol=True,  dd_breaker_pct=None)),
        ("3. Equal-Weight + (-10% DD Breaker)",   dict(use_inv_vol=False, dd_breaker_pct=-10.0)),
        ("4. Inverse-Vol + (-10% DD Breaker)",    dict(use_inv_vol=True,  dd_breaker_pct=-10.0)),
    ]

    eq_map = {}
    metrics = []
    for label, kw in variants:
        eq = run_fpi150_risk_variant(cm, om, nc, ind_map, **kw)
        eq_map[label] = eq
        metrics.append(brutal_metrics(label, eq, []))

    print("=== FPI 150 RISK-BASED SIZING & CIRCUIT BREAKER AUDIT (POST-20% STCG TAX) ===")
    hdr = f"{'Variant':<38} {'CAGR %':>7} {'MaxDD':>7} {'Sharpe':>6} {'Sortino':>7} {'Calmar':>6} {'OOS %':>7} {'Worst12M':>9}"
    print(hdr)
    print("-" * len(hdr))
    for m in metrics:
        print(
            f"{m['name']:<38} "
            f"{m['cagr']:>+6.2f}% "
            f"{m['max_dd']:>6.2f}% "
            f"{m['sharpe']:>6.2f} "
            f"{m['sortino']:>7.2f} "
            f"{m['calmar']:>6.2f} "
            f"{m['ret_r']:>+6.2f}% "
            f"{m['worst_12m']:>+8.2f}%"
        )

    best_var = max(metrics, key=lambda x: x["calmar"])
    print(f"\nBEST Risk-Adjusted (Calmar): {best_var['name']} (CAGR {best_var['cagr']:+.2f}%, MaxDD {best_var['max_dd']:.2f}%, Calmar {best_var['calmar']:.2f})")

    print("\n=== 2,000-PATH 3-MONTH BLOCK-BOOTSTRAP MONTE CARLO (FPI 150) ===")
    for label in [variants[0][0], best_var["name"] if best_var["name"] != variants[0][0] else variants[1][0]]:
        mc = monte_carlo_block_bootstrap(eq_map[label])
        print(
            f"  {label:<38} | CAGR P05/P50/P95: {mc['cagr_p05']:+.1f}% / {mc['cagr_p50']:+.1f}% / {mc['cagr_p95']:+.1f}% "
            f"| MaxDD P50/95%Tail/99%Tail: {mc['mdd_p50']:.1f}% / {mc['mdd_p95_worst']:.1f}% / {mc['mdd_p99_worst']:.1f}% "
            f"| Prob(>NIFTY 9.64%): {mc['prob_beat_nifty']:.1f}%"
        )


if __name__ == "__main__":
    main()
