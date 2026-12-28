"""Tests Two-Stage Sector-Rotation Momentum & Calendar Month-End Rebalance.

Evaluates on cached `nifty100_daily_5y.parquet` + official NSE `Industry`
classifications (2022-10-14 -> 2026-12-24, Next-Day Open execution, full
28.2 bps NSE CNC costs + 6.5% Liquid ETF yield + FY 20% STCG tax):
1. Fixed 21-Trading-Day vs True NSE Calendar Month-End Rebalance (handles 19-23 session months).
2. Unconstrained Top-8 vs Sector-Capped (max 2/sector) vs Two-Stage Sector-Rotation
   (only stocks from LEADING/IMPROVING/UPTREND NSE sectors).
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
from backtests.nifty100_momentum_5y import NIFTY100_URL, ensure_nifty100_parquet
from backtests.swing_momentum_5y_audit import CNC_PROFILE, summarize_portfolio


def fetch_industry_map() -> dict[str, str]:
    req = urllib.request.Request(NIFTY100_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        idx_df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    return dict(zip(idx_df["Symbol"].str.strip(), idx_df["Industry"].str.strip()))


def compute_sector_indices(
    close_mat: pd.DataFrame,
    industry_map: dict[str, str],
) -> tuple[dict[str, list[str]], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build equal-weight synthetic NSE Industry Sector Indices and trend/RS stats."""
    sec_groups: dict[str, list[str]] = {}
    for sym in close_mat.columns:
        ind = industry_map.get(sym, "Other")
        sec_groups.setdefault(ind, []).append(sym)

    sec_norm_mat = pd.DataFrame(index=close_mat.index)
    for ind, syms in sec_groups.items():
        daily_r = close_mat[syms].pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        sec_norm_mat[ind] = 100.0 * (1.0 + daily_r).cumprod()

    sec_ema200 = sec_norm_mat.ewm(span=200, adjust=False).mean()
    sec_r20 = sec_norm_mat.pct_change(20, fill_method=None)
    sec_r60 = sec_norm_mat.pct_change(60, fill_method=None)
    return sec_groups, sec_norm_mat, sec_ema200, sec_r20, sec_r60


def run_calendar_sector_rotation(
    close_mat: pd.DataFrame,
    open_mat: pd.DataFrame,
    nifty_c: pd.Series,
    industry_map: dict[str, str],
    top_k: int = 8,
    use_calendar_month_end: bool = True,
    max_per_sector: int | None = None,
    require_leading_sector: bool = False,
    cash_annual_yield: float = 0.065,
    stcg_rate: float = 0.20,
    extra_leg_slippage_bps: float = 0.0,
    exec_delay_bars: int = 0,
) -> tuple[pd.Series, list[float], float]:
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

    # Build equal-weight synthetic NSE Industry Sector Indices
    sec_groups, sec_norm_mat, sec_ema200, sec_r20, sec_r60 = compute_sector_indices(close_mat, industry_map)

    extra_slip_frac = extra_leg_slippage_bps / 10_000.0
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
    rebal_countdown = -1

    for i in range(n):
        d_dt = dates[i]
        fy = d_dt.year + (1 if d_dt.month >= 4 else 0)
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

        if rebal_countdown == 0:
            for sym in list(holdings.keys()):
                if sym not in target_syms:
                    px = float(open_mat[sym].iloc[i])
                    if np.isnan(px) or px <= 0:
                        px = float(close_mat[sym].iloc[i - 1])
                    proceeds = holdings.pop(sym) * px
                    sell_cost = CNC_PROFILE.compute_leg_cost(proceeds, "sell")["total"] + proceeds * extra_slip_frac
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
                        buy_cost = CNC_PROFILE.compute_leg_cost(alloc, "buy")["total"] + alloc * extra_slip_frac
                        holdings[sym] = max(0.0, alloc - buy_cost) / px
                        basis_map[sym] = alloc
                        cash -= alloc
                    elif sym in holdings and abs(cur_val - slot_cap) > slot_cap * 0.25:
                        if cur_val > slot_cap:
                            trim_val = cur_val - slot_cap
                            sell_cost = CNC_PROFILE.compute_leg_cost(trim_val, "sell")["total"] + trim_val * extra_slip_frac
                            frac_sold = min(1.0, trim_val / cur_val) if cur_val > 0 else 0.0
                            cost_part = basis_map.get(sym, 0.0) * frac_sold
                            basis_map[sym] = max(0.0, basis_map.get(sym, 0.0) - cost_part)
                            net_trim = max(0.0, trim_val - sell_cost)
                            fy_realized_pnl += (net_trim - cost_part)
                            holdings[sym] -= trim_val / px
                            cash += net_trim
            rebal_countdown = -1
        elif rebal_countdown > 0:
            rebal_countdown -= 1

        eq_close = cash + sum(
            holdings[s] * float(close_mat[s].iloc[i])
            for s in holdings
            if not np.isnan(close_mat[s].iloc[i])
        )
        port_eq[i] = eq_close

        if i >= 200 and i + 1 < n:
            if use_calendar_month_end:
                is_rebal_day = (dates[i].month != dates[i + 1].month)
            else:
                is_rebal_day = ((i - 200) % 21 == 0)

            if is_rebal_day:
                if float(nifty_c.iloc[i]) <= float(nifty_e200.iloc[i]):
                    target_syms = set()
                else:
                    # Sector strength filter (Leading / Improving + > Sector EMA200)
                    allowed_sectors = set(sec_groups.keys())
                    if require_leading_sector:
                        nr20 = float(nifty_r20.iloc[i])
                        nr60 = float(nifty_r60.iloc[i])
                        allowed_sectors = {
                            ind
                            for ind in sec_groups
                            if (float(sec_norm_mat[ind].iloc[i]) > float(sec_ema200[ind].iloc[i]))
                            and ((float(sec_r20[ind].iloc[i]) > nr20) or (float(sec_r60[ind].iloc[i]) > nr60))
                        }

                    eligible = score_mat.iloc[i][
                        (close_mat.iloc[i] > ema200_mat.iloc[i]) & (ret126.iloc[i] > 0)
                    ].dropna().sort_values(ascending=False)

                    picks = []
                    sec_counts: dict[str, int] = {}
                    for sym in eligible.index:
                        ind = industry_map.get(sym, "Other")
                        if ind not in allowed_sectors:
                            continue
                        if max_per_sector is not None and sec_counts.get(ind, 0) >= max_per_sector:
                            continue
                        picks.append(sym)
                        sec_counts[ind] = sec_counts.get(ind, 0) + 1
                        if len(picks) >= top_k:
                            break
                    target_syms = set(picks)
                rebal_countdown = exec_delay_bars

    return pd.Series(port_eq, index=dates), trade_rets_bps, total_tax_paid


def save_sector_gated_signal_sheet(
    close_mat: pd.DataFrame,
    nifty_c: pd.Series,
    industry_map: dict[str, str],
    top_k: int = 8,
    max_per_sector: int = 2,
    min_history_days: int = 252,
) -> pd.DataFrame:
    """Save upgraded Leading-Sector + Max-2/Sector Top-8 signal sheet to CSV."""
    # Listing-age guard: require at least 252 trading days of history
    mature_cols = [c for c in close_mat.columns if close_mat[c].notna().sum() >= min_history_days]
    close_mat = close_mat[mature_cols]

    sec_groups, sec_norm_mat, sec_ema200, sec_r20, sec_r60 = compute_sector_indices(close_mat, industry_map)
    nifty_e200 = nifty_c.ewm(span=200, adjust=False).mean()
    regime_on = float(nifty_c.iloc[-1]) > float(nifty_e200.iloc[-1])
    nr20 = float(nifty_c.pct_change(20).iloc[-1])
    nr60 = float(nifty_c.pct_change(60).iloc[-1])

    leading_sectors = {
        ind
        for ind in sec_groups
        if (float(sec_norm_mat[ind].iloc[-1]) > float(sec_ema200[ind].iloc[-1]))
        and ((float(sec_r20[ind].iloc[-1]) > nr20) or (float(sec_r60[ind].iloc[-1]) > nr60))
    }

    e200 = close_mat.ewm(span=200, adjust=False).mean().iloc[-1]
    r126 = close_mat.pct_change(126, fill_method=None).iloc[-1]
    v63 = (close_mat.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)).iloc[-1]
    score = (r126 / v63.replace(0.0, np.nan)).dropna()
    eligible = score[(close_mat.iloc[-1] > e200) & (r126 > 0)].sort_values(ascending=False)

    rows = []
    sec_counts: dict[str, int] = {}
    rank = 1
    for sym, sc in eligible.items():
        ind = industry_map.get(sym, "Other")
        is_leading = ind in leading_sectors
        in_cap = sec_counts.get(ind, 0) < max_per_sector
        picked = is_leading and in_cap and (len([r for r in rows if r["Signal"].startswith("BUY")]) < top_k)
        if picked:
            sec_counts[ind] = sec_counts.get(ind, 0) + 1
            sig = "BUY (12.5% Slot)" if regime_on else "WATCHLIST (CASH)"
        elif not is_leading:
            sig = "SKIP (SECTOR LAG)"
        elif not in_cap:
            sig = "SKIP (SECTOR CAP)"
        else:
            sig = "RESERVE"
        rows.append({
            "Rank": rank,
            "Symbol": sym,
            "Industry": ind,
            "Close": float(close_mat[sym].iloc[-1]),
            "EMA200": float(e200[sym]),
            "Ret_126d_Pct": float(r126[sym] * 100.0),
            "Vol_63d_Pct": float(v63[sym] * 100.0),
            "RiskAdj_Score": float(sc),
            "Sector_Status": "LEADING" if is_leading else "LAGGING",
            "Signal": sig,
        })
        rank += 1

    out_df = pd.DataFrame(rows)
    out_path = ROOT / "backtests" / "live_signal_sheet.csv"
    out_df.head(20).to_csv(out_path, index=False)
    return out_df


def main() -> None:
    stocks_df, nifty_df = ensure_nifty100_parquet()
    industry_map = fetch_industry_map()
    close_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Close").sort_index().ffill(limit=3)
    open_mat = stocks_df.pivot(index="Datetime", columns="Symbol", values="Open").sort_index().ffill(limit=3)
    nifty_c = nifty_df.set_index("Datetime")["Close"].reindex(close_mat.index).ffill()

    nifty_eq = STARTING_CAPITAL * (nifty_c / nifty_c.iloc[200])

    variants = [
        ("1. Fixed 21-Trading-Day (Baseline)",      dict(use_calendar_month_end=False, max_per_sector=None, require_leading_sector=False)),
        ("2. True Calendar Month-End (Holidays)",   dict(use_calendar_month_end=True,  max_per_sector=None, require_leading_sector=False)),
        ("3. Calendar Month-End + Max 2/Sector",    dict(use_calendar_month_end=True,  max_per_sector=2,    require_leading_sector=False)),
        ("4. Calendar + Leading Sector + Max 2/Sec",dict(use_calendar_month_end=True,  max_per_sector=2,    require_leading_sector=True)),
        ("5. Calendar + Leading Sector (No Cap)",   dict(use_calendar_month_end=True,  max_per_sector=None, require_leading_sector=True)),
    ]

    rows = [summarize_portfolio("Benchmark: NIFTY 50 Index", nifty_eq, [])]
    taxes = [0.0]
    for label, kw in variants:
        eq, tr, tax = run_calendar_sector_rotation(close_mat, open_mat, nifty_c, industry_map, **kw)
        rows.append(summarize_portfolio(label, eq, tr))
        taxes.append(tax)

    print("=== CALENDAR MONTH-END & TWO-STAGE SECTOR ROTATION AUDIT (NIFTY 100, POST-20% STCG TAX) ===")
    hdr = f"{'Variant':<42} {'Total %':>9} {'CAGR %':>8} {'Max DD':>8} {'Sharpe':>7} {'OOS %':>8} {'Trades':>7} {'Tax(₹)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s, tx in zip(rows, taxes):
        tr_str = f"{s['trades']:>7d}" if s["trades"] > 0 else "    B&H"
        tx_str = f"{tx:>9,.0f}" if s["trades"] > 0 else "       --"
        print(
            f"{s['name']:<42} "
            f"{s['tot_ret']:>+8.2f}% "
            f"{s['cagr']:>+7.2f}% "
            f"{s['max_dd']:>7.2f}% "
            f"{s['sharpe']:>7.2f} "
            f"{s['ret_r']:>+7.2f}% "
            f"{tr_str} "
            f"{tx_str}"
        )

    sheet = save_sector_gated_signal_sheet(close_mat, nifty_c, industry_map, top_k=8, max_per_sector=2)
    print("\n--- UPGRADED SECTOR-GATED TOP-8 SIGNAL SHEET (SAVED -> live_signal_sheet.csv) ---")
    print(sheet[sheet["Signal"].str.startswith("BUY") | sheet["Signal"].str.startswith("WATCH")].to_string(
        index=False, float_format=lambda x: f"{x:,.2f}"
    ))


if __name__ == "__main__":
    main()
