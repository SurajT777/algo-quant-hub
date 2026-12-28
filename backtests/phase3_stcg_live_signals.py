"""Phase 3 Audit: 20% Indian STCG Tax Drag, Survivorship Stress Test & Live Signal Sheet.

Runs on cached `nifty100_daily_5y.parquet` via DuckDB (4GB limit):
1. Simulates Top-8 Monthly Momentum + EMA200 + 6.5% LiqETF BEFORE and AFTER
   Indian 20% STCG tax (FY Apr-Mar realized P&L with loss carryforward).
2. Runs a brutal anti-survivorship stress test ("Drop Top-10 Multi-Year Winners"
   from the NIFTY 100 universe) to check if momentum alpha still beats NIFTY 50.
3. Generates the exact paper-trade signal sheet as of the latest close (2026-12-24)
   and saves it to `backtests/live_signal_sheet.csv`.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.ema_cost_audit import STARTING_CAPITAL
from backtests.nifty100_momentum_5y import ensure_nifty100_parquet, run_nifty100_rotation
from backtests.swing_momentum_5y_audit import CNC_PROFILE, summarize_portfolio


SIGNAL_CSV = ROOT / "backtests" / "live_signal_sheet.csv"


def run_rotation_with_stcg(
    close_mat: pd.DataFrame,
    open_mat: pd.DataFrame,
    nifty_c: pd.Series,
    top_k: int = 8,
    rebal_days: int = 21,
    cash_annual_yield: float = 0.065,
    stcg_rate: float = 0.20,
) -> tuple[pd.Series, list[float], float]:
    """Simulate Top-K rotation with Indian FY-end 20% STCG tax & loss carryforward."""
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

    fy_realized_pnl = 0.0
    carryforward_loss = 0.0
    total_tax_paid = 0.0
    cur_fy = dates[0].year + (1 if dates[0].month >= 4 else 0)

    target_syms: set[str] = set()
    rebal_pending = False

    for i in range(n):
        d_dt = dates[i]
        fy = d_dt.year + (1 if d_dt.month >= 4 else 0)
        # Settle FY STCG tax when crossing into new Indian Financial Year (April)
        if fy != cur_fy:
            taxable = fy_realized_pnl - carryforward_loss
            if taxable > 0:
                tax = taxable * stcg_rate
                cash = max(0.0, cash - tax)
                total_tax_paid += tax
                carryforward_loss = 0.0
            else:
                carryforward_loss = max(0.0, -taxable)
            fy_realized_pnl = 0.0
            cur_fy = fy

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
                    fy_realized_pnl += (net_proc - basis)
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
                            frac_sold = min(1.0, trim_val / cur_val) if cur_val > 0 else 0.0
                            cost_part = basis_map.get(sym, 0.0) * frac_sold
                            basis_map[sym] = max(0.0, basis_map.get(sym, 0.0) - cost_part)
                            net_trim = max(0.0, trim_val - sell_cost)
                            fy_realized_pnl += (net_trim - cost_part)
                            holdings[sym] -= trim_val / px
                            cash += net_trim
            rebal_pending = False

        eq_close = cash + sum(
            holdings[s] * float(close_mat[s].iloc[i])
            for s in holdings
            if not np.isnan(close_mat[s].iloc[i])
        )
        port_eq[i] = eq_close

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

    return pd.Series(port_eq, index=dates), trade_rets_bps, total_tax_paid


def generate_live_signal_sheet(
    close_mat: pd.DataFrame,
    nifty_c: pd.Series,
    top_k: int = 8,
) -> tuple[dict, pd.DataFrame]:
    """Build latest-date (2026-12-24) NIFTY regime status & Top-10 ranked stocks."""
    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    last_dt = close_mat.index[-1]
    n_close = float(nifty_c.iloc[-1])
    n_e200 = float(nifty_e200.iloc[-1])
    regime_on = n_close > n_e200

    ema200_last = close_mat.ewm(span=200, adjust=False).mean().iloc[-1]
    ret126_last = close_mat.pct_change(126, fill_method=None).iloc[-1]
    vol63_last = (close_mat.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)).iloc[-1]
    close_last = close_mat.iloc[-1]
    score_last = ret126_last / vol63_last.replace(0.0, np.nan)

    table = pd.DataFrame({
        "Symbol": close_mat.columns,
        "Close": close_last.values,
        "EMA200": ema200_last.values,
        "Ret_126d_Pct": (ret126_last.values * 100.0),
        "Vol_63d_Pct": (vol63_last.values * 100.0),
        "RiskAdj_Score": score_last.values,
    }).dropna()

    table["Above_EMA200"] = table["Close"] > table["EMA200"]
    eligible = table[table["Above_EMA200"] & (table["Ret_126d_Pct"] > 0)].sort_values(
        "RiskAdj_Score", ascending=False
    ).reset_index(drop=True)
    eligible["Rank"] = np.arange(1, len(eligible) + 1)
    eligible["Signal"] = np.where(
        (eligible["Rank"] <= top_k) & regime_on,
        "BUY (12.5% Slot)",
        np.where(eligible["Rank"] <= top_k, "WATCHLIST (NIFTY<EMA200 -> CASH)", "RESERVE"),
    )
    top15 = eligible.head(15)[
        ["Rank", "Symbol", "Close", "EMA200", "Ret_126d_Pct", "Vol_63d_Pct", "RiskAdj_Score", "Signal"]
    ]
    top15.to_csv(SIGNAL_CSV, index=False)

    meta = {
        "as_of": last_dt.strftime("%Y-%m-%d"),
        "nifty_close": round(n_close, 2),
        "nifty_ema200": round(n_e200, 2),
        "regime_on": regime_on,
        "eligible_count": len(eligible),
    }
    return meta, top15


def main() -> None:
    stocks_df, nifty_df = ensure_nifty100_parquet()
    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    nifty_eq = STARTING_CAPITAL * (nifty_c / nifty_c.iloc[200])

    # 1. Pre-tax vs Post-20% STCG on full NIFTY 100
    eq_pre, tr_pre = run_nifty100_rotation(close_mat, open_mat, nifty_c, top_k=8, cash_annual_yield=0.065, use_nifty_regime=True)
    eq_tax, tr_tax, tax_paid = run_rotation_with_stcg(close_mat, open_mat, nifty_c, top_k=8, cash_annual_yield=0.065, stcg_rate=0.20)

    # 2. Anti-survivorship stress test: Drop Top-10 multi-year best performers
    valid_200 = close_mat.columns[close_mat.iloc[200].notna()]
    tot_perf = (close_mat[valid_200].iloc[-1] / close_mat[valid_200].iloc[200] - 1.0).sort_values(ascending=False)
    top10_winners = tot_perf.head(10).index.tolist()
    stress_cols = [c for c in valid_200 if c not in set(top10_winners)]

    ew_stress = STARTING_CAPITAL * (close_mat[stress_cols].div(close_mat[stress_cols].iloc[200]).mean(axis=1))
    eq_stress_pre, tr_stress_pre = run_nifty100_rotation(
        close_mat[stress_cols], open_mat[stress_cols], nifty_c, top_k=8, cash_annual_yield=0.065, use_nifty_regime=True
    )
    eq_stress_tax, tr_stress_tax, tax_stress = run_rotation_with_stcg(
        close_mat[stress_cols], open_mat[stress_cols], nifty_c, top_k=8, cash_annual_yield=0.065, stcg_rate=0.20
    )

    summaries = [
        summarize_portfolio("Benchmark: NIFTY 50 Index", nifty_eq, []),
        summarize_portfolio("Top-8 N100 Pre-Tax (CNC+LiqETF)", eq_pre, tr_pre),
        summarize_portfolio("Top-8 N100 Post-20% STCG Tax", eq_tax, tr_tax),
        summarize_portfolio("Stress Bench: Drop Top-10 EqWt", ew_stress, []),
        summarize_portfolio("Stress Top-8 (No Top10, PreTax)", eq_stress_pre, tr_stress_pre),
        summarize_portfolio("Stress Top-8 (No Top10, 20%Tax)", eq_stress_tax, tr_stress_tax),
    ]

    print("=== PHASE 3 AUDIT: 20% STCG TAX DRAG & ANTI-SURVIVORSHIP STRESS TEST ===")
    print(f"Dropped Top-10 4.2Y Winners for Stress Test: {', '.join(top10_winners)}")
    print(f"FY STCG Tax Paid (Full N100): ₹{tax_paid:,.2f} | (Stress No-Top10): ₹{tax_stress:,.2f}\n")

    hdr = f"{'Variant':<34} {'Total %':>9} {'CAGR %':>8} {'Max DD':>8} {'Sharpe':>7} {'Early %':>9} {'OOS %':>8} {'Exp(bps)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        ex_str = f"{s['exp_bps']:>+9.1f}" if s["trades"] > 0 else "       --"
        print(
            f"{s['name']:<34} "
            f"{s['tot_ret']:>+8.2f}% "
            f"{s['cagr']:>+7.2f}% "
            f"{s['max_dd']:>7.2f}% "
            f"{s['sharpe']:>7.2f} "
            f"{s['ret_e']:>+8.2f}% "
            f"{s['ret_r']:>+7.2f}% "
            f"{ex_str}"
        )

    # 3. Latest Paper-Trade Signal Sheet
    meta, top15 = generate_live_signal_sheet(close_mat, nifty_c, top_k=8)
    print("\n=== LIVE PAPER-TRADE SIGNAL SHEET ===")
    print(
        f"As Of: {meta['as_of']} | NIFTY Close: {meta['nifty_close']:,.2f} vs EMA(200): {meta['nifty_ema200']:,.2f} "
        f"-> Regime: {'RISK-ON (BUY TOP-8)' if meta['regime_on'] else 'RISK-OFF (100% LIQUIDBEES / CASH)'}"
    )
    print(f"Eligible NIFTY 100 Stocks (>EMA200 & +126d Mom): {meta['eligible_count']} | Saved -> {SIGNAL_CSV.name}\n")
    print(top15.head(10).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
