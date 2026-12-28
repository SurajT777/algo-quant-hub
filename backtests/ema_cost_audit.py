"""NIFTY 1H EMA (9/21) Transaction Cost & Slippage Audit.

Extends baseline `test_strategy.py` (37 trades, +0.46% gross, -8.88% max DD)
with itemized Indian F&O and Cash Equity statutory charges, brokerage,
18% GST, and bid-ask spread / slippage to report Gross vs Net performance.
"""

from dataclasses import dataclass
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


STARTING_CAPITAL = 100_000.0
PARQUET_PATH = Path(__file__).resolve().parent.parent / "nifty_test.parquet"


@dataclass(frozen=True)
class CostProfile:
    """Itemized Indian market transaction cost & slippage schedule (decimal rates)."""

    name: str
    brokerage_flat: float       # INR per executed order (e.g. 20.0)
    brokerage_pct: float        # Percentage brokerage (e.g. 0.0003 for 0.03%)
    brokerage_capped: bool      # True -> min(notional * pct, flat); False -> flat
    stt_buy_pct: float          # STT on Buy leg
    stt_sell_pct: float         # STT on Sell leg
    exchange_txn_pct: float     # NSE Exchange Transaction Charge (each leg)
    sebi_pct: float             # SEBI Turnover Fee (each leg, 0.0001% = 1e-6)
    stamp_buy_pct: float        # Stamp Duty on Buy leg only
    gst_rate: float             # 18% GST on (Brokerage + Exchange + SEBI)
    slippage_pct: float         # Bid-ask spread + impact slippage per leg

    def compute_leg_cost(self, notional: float, side: str) -> dict[str, float]:
        """Return itemized INR costs for a single 'buy' or 'sell' leg."""
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported side: {side}")

        if self.brokerage_capped:
            brokerage = min(notional * self.brokerage_pct, self.brokerage_flat)
        else:
            brokerage = self.brokerage_flat if self.brokerage_flat > 0 else notional * self.brokerage_pct

        stt = notional * (self.stt_buy_pct if side == "buy" else self.stt_sell_pct)
        exchange_txn = notional * self.exchange_txn_pct
        sebi = notional * self.sebi_pct
        stamp_duty = notional * self.stamp_buy_pct if side == "buy" else 0.0
        gst = self.gst_rate * (brokerage + exchange_txn + sebi)
        slippage = notional * self.slippage_pct

        total = brokerage + stt + exchange_txn + sebi + stamp_duty + gst + slippage
        return {
            "brokerage": brokerage,
            "stt": stt,
            "exchange_txn": exchange_txn,
            "sebi": sebi,
            "stamp_duty": stamp_duty,
            "gst": gst,
            "slippage": slippage,
            "total": total,
        }

    def round_trip_bps_estimate(self, notional: float = STARTING_CAPITAL) -> float:
        """Approximate round-trip drag in basis points at reference notional."""
        buy_cost = self.compute_leg_cost(notional, "buy")["total"]
        sell_cost = self.compute_leg_cost(notional, "sell")["total"]
        return ((buy_cost + sell_cost) / notional) * 10_000.0


PROFILES: list[CostProfile] = [
    CostProfile(
        name="NSE F&O Futures",
        brokerage_flat=20.0,        # INR 20/order (INR 40 round-trip)
        brokerage_pct=0.0,
        brokerage_capped=False,
        stt_buy_pct=0.0,
        stt_sell_pct=0.0002,        # 0.02% on Sell side
        exchange_txn_pct=0.0000173, # 0.00173% each side
        sebi_pct=0.000001,          # 0.0001% each side
        stamp_buy_pct=0.00002,      # 0.002% on Buy side
        gst_rate=0.18,              # 18% on Brokerage + Exchange + SEBI
        slippage_pct=0.00025,       # 2.5 bps per leg (5 bps RT spread + slippage)
    ),
    CostProfile(
        name="NSE Equity Intraday (MIS)",
        brokerage_flat=20.0,        # min(0.03%, INR 20) per order
        brokerage_pct=0.0003,
        brokerage_capped=True,
        stt_buy_pct=0.0,
        stt_sell_pct=0.00025,       # 0.025% on Sell side
        exchange_txn_pct=0.0000297, # 0.00297% each side
        sebi_pct=0.000001,          # 0.0001% each side
        stamp_buy_pct=0.00003,      # 0.003% on Buy side
        gst_rate=0.18,
        slippage_pct=0.0003,        # 3 bps per leg (6 bps RT spread + slippage)
    ),
    CostProfile(
        name="NSE Equity Delivery (CNC)",
        brokerage_flat=0.0,         # Zero brokerage delivery
        brokerage_pct=0.0,
        brokerage_capped=False,
        stt_buy_pct=0.001,          # 0.10% on Buy side
        stt_sell_pct=0.001,         # 0.10% on Sell side
        exchange_txn_pct=0.0000297, # 0.00297% each side
        sebi_pct=0.000001,          # 0.0001% each side
        stamp_buy_pct=0.00015,      # 0.015% on Buy side
        gst_rate=0.18,
        slippage_pct=0.0003,        # 3 bps per leg (6 bps RT spread + slippage)
    ),
]


def _finalize_positions(df: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    """Apply shift(1) anti-lookahead and compute entry/exit flags and gross curve."""
    out = df.copy()
    out["signal"] = signal.astype(int)
    out["position"] = out["signal"].shift(1).fillna(0).astype(int)
    out["market_ret"] = out["Close"].pct_change().fillna(0.0)
    out["gross_ret"] = out["position"] * out["market_ret"]

    prev_pos = out["position"].shift(1).fillna(0).astype(int)
    out["entry"] = (out["position"] == 1) & (prev_pos == 0)
    out["exit"] = (out["position"] == 0) & (prev_pos == 1)

    out["gross_equity"] = STARTING_CAPITAL * (1.0 + out["gross_ret"]).cumprod()
    out["gross_peak"] = out["gross_equity"].cummax()
    out["gross_dd_pct"] = ((out["gross_equity"] - out["gross_peak"]) / out["gross_peak"]) * 100.0
    return out


def load_signals(parquet_path: Path) -> pd.DataFrame:
    """Load NIFTY parquet via DuckDB (4GB limit) and compute baseline EMA(9/21) signals."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB';")
    df = con.execute(
        f"SELECT * FROM '{parquet_path.as_posix()}' ORDER BY 1 ASC"
    ).fetchdf()
    con.close()

    # Exact baseline logic from test_strategy.py (shift(1) prevents lookahead bias)
    df["ema_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["ema_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    base_signal = (df["ema_9"] > df["ema_21"]).astype(int)
    return _finalize_positions(df, base_signal)


def compute_adx_14(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder ADX(14) using ATR(14) and directional movement."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def apply_adx_regime_filter(df: pd.DataFrame, adx_threshold: float = 25.0) -> pd.DataFrame:
    """Gate new long entries with ADX(14) > threshold; exit on EMA(9) <= EMA(21)."""
    adx = compute_adx_14(df)
    e9 = df["ema_9"].to_numpy()
    e21 = df["ema_21"].to_numpy()
    adx_arr = adx.to_numpy()

    sig = np.zeros(len(df), dtype=int)
    in_pos = 0
    for i in range(len(df)):
        if in_pos == 0:
            if e9[i] > e21[i] and adx_arr[i] > adx_threshold:
                in_pos = 1
        else:
            if e9[i] <= e21[i]:
                in_pos = 0
        sig[i] = in_pos

    out = _finalize_positions(df, pd.Series(sig, index=df.index))
    out["adx_14"] = adx
    return out


def run_cost_audit(df: pd.DataFrame, profile: CostProfile) -> dict:
    """Simulate net equity curve with entry/exit costs deducted on live capital."""
    equity = STARTING_CAPITAL
    net_equities = np.empty(len(df), dtype=np.float64)
    totals = {
        "brokerage": 0.0,
        "stt": 0.0,
        "exchange_txn": 0.0,
        "sebi": 0.0,
        "stamp_duty": 0.0,
        "gst": 0.0,
        "slippage": 0.0,
        "total": 0.0,
    }

    entries = df["entry"].to_numpy()
    exits = df["exit"].to_numpy()
    pos = df["position"].to_numpy()
    mkt_ret = df["market_ret"].to_numpy()
    trade_start_eq: float | None = None
    trade_net_returns_bps: list[float] = []

    for i in range(len(df)):
        if entries[i]:
            trade_start_eq = equity
            costs = profile.compute_leg_cost(equity, "buy")
            equity -= costs["total"]
            for k, v in costs.items():
                totals[k] += v

        if pos[i] == 1:
            equity *= (1.0 + mkt_ret[i])

        if exits[i]:
            costs = profile.compute_leg_cost(equity, "sell")
            equity -= costs["total"]
            for k, v in costs.items():
                totals[k] += v
            if trade_start_eq is not None and trade_start_eq > 0.0:
                trade_net_returns_bps.append(((equity / trade_start_eq) - 1.0) * 10_000.0)
                trade_start_eq = None

        net_equities[i] = equity

    net_series = pd.Series(net_equities, index=df.index)
    net_peak = net_series.cummax()
    net_dd_pct = ((net_series - net_peak) / net_peak) * 100.0

    gross_final = float(df["gross_equity"].iloc[-1])
    net_final = float(net_series.iloc[-1])

    trade_count = len(trade_net_returns_bps)
    wins = [r for r in trade_net_returns_bps if r > 0.0]
    losses = [r for r in trade_net_returns_bps if r <= 0.0]
    win_rate = (len(wins) / trade_count) * 100.0 if trade_count > 0 else 0.0
    avg_win_bps = float(np.mean(wins)) if wins else 0.0
    avg_loss_bps = float(np.mean(losses)) if losses else 0.0
    expectancy_net_bps = float(np.mean(trade_net_returns_bps)) if trade_count > 0 else 0.0

    return {
        "profile": profile.name,
        "rt_bps": round(profile.round_trip_bps_estimate(), 2),
        "gross_final": round(gross_final, 2),
        "gross_return_pct": round(((gross_final - STARTING_CAPITAL) / STARTING_CAPITAL) * 100.0, 2),
        "gross_max_dd_pct": round(float(df["gross_dd_pct"].min()), 2),
        "net_final": round(net_final, 2),
        "net_return_pct": round(((net_final - STARTING_CAPITAL) / STARTING_CAPITAL) * 100.0, 2),
        "net_max_dd_pct": round(float(net_dd_pct.min()), 2),
        "cost_drag_inr": round(gross_final - net_final, 2),
        "direct_charges_inr": round(totals["total"], 2),
        "trade_count": trade_count,
        "win_rate": round(win_rate, 2),
        "avg_win_bps": round(avg_win_bps, 2),
        "avg_loss_bps": round(avg_loss_bps, 2),
        "expectancy_net_bps": round(expectancy_net_bps, 2),
        "breakdown": {k: round(v, 2) for k, v in totals.items()},
    }


def main() -> None:
    df = load_signals(PARQUET_PATH)
    total_entries = int(df["entry"].sum())
    total_exits = int(df["exit"].sum())
    buy_hold_pct = round(float(((1.0 + df["market_ret"]).prod() - 1.0) * 100.0), 2)

    results = [run_cost_audit(df, p) for p in PROFILES]
    primary = results[0]  # NSE F&O Futures

    print("=== NIFTY 1H EMA (9/21) COST & SLIPPAGE AUDIT ===")
    print(f"Candles Analyzed : {len(df)} ({df['Datetime'].iloc[0]} -> {df['Datetime'].iloc[-1]})")
    print(f"Round-Trip Trades: {total_entries} entries / {total_exits} exits")
    print(f"Starting Capital : ₹{STARTING_CAPITAL:,.2f}")
    print(f"Buy & Hold Return: {buy_hold_pct:+.2f}%\n")

    print(f"--- PRIMARY PROFILE: {primary['profile']} (~{primary['rt_bps']:.2f} bps RT) ---")
    print(f"Gross Final Cap  : ₹{primary['gross_final']:,.2f}  ({primary['gross_return_pct']:+.2f}%)")
    print(f"Net Final Cap    : ₹{primary['net_final']:,.2f}  ({primary['net_return_pct']:+.2f}%)")
    print(f"Gross Max DD     : {primary['gross_max_dd_pct']:.2f}%")
    print(f"Net Max DD       : {primary['net_max_dd_pct']:.2f}%")
    print(f"Total Return Drag: ₹{primary['cost_drag_inr']:,.2f} (Direct charges: ₹{primary['direct_charges_inr']:,.2f})\n")

    b = primary["breakdown"]
    print("--- ITEMIZED ROUND-TRIP COST BREAKDOWN (37 TRADES) ---")
    print(f"  STT            : ₹{b['stt']:,.2f}")
    print(f"  Brokerage      : ₹{b['brokerage']:,.2f}")
    print(f"  Exchange Txn   : ₹{b['exchange_txn']:,.2f}")
    print(f"  SEBI Turnover  : ₹{b['sebi']:,.2f}")
    print(f"  Stamp Duty     : ₹{b['stamp_duty']:,.2f}")
    print(f"  GST (18%)      : ₹{b['gst']:,.2f}")
    print(f"  Spread/Slippage: ₹{b['slippage']:,.2f}")
    print(f"  TOTAL CHARGES  : ₹{b['total']:,.2f}\n")

    print("--- GROSS VS NET SUMMARY ACROSS INDIAN SEGMENTS ---")
    header = f"{'Segment':<28} {'RT bps':>7} {'Gross %':>9} {'Net %':>9} {'Gross DD':>10} {'Net DD':>10} {'Charges (₹)':>13}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['profile']:<28} "
            f"{r['rt_bps']:>7.2f} "
            f"{r['gross_return_pct']:>+8.2f}% "
            f"{r['net_return_pct']:>+8.2f}% "
            f"{r['gross_max_dd_pct']:>9.2f}% "
            f"{r['net_max_dd_pct']:>9.2f}% "
            f"{r['direct_charges_inr']:>13,.2f}"
        )

    # Regime-filtered comparison (ADX(14) > 25 entry gate) on NSE F&O Futures
    df_regime = apply_adx_regime_filter(df, adx_threshold=25.0)
    reg_entries = int(df_regime["entry"].sum())
    reg_exits = int(df_regime["exit"].sum())
    reg_fno = run_cost_audit(df_regime, PROFILES[0])

    print("\n--- REGIME FILTER COMPARISON: NSE F&O FUTURES (ADX(14) > 25 ENTRY GATE) ---")
    cmp_header = (
        f"{'Strategy Variant':<30} {'Trades':>7} {'Gross %':>9} {'Net %':>9} "
        f"{'Gross DD':>10} {'Net DD':>10} {'Charges (₹)':>13}"
    )
    print(cmp_header)
    print("-" * len(cmp_header))
    variants = [
        ("Baseline EMA(9/21)", total_entries, primary),
        ("EMA(9/21) + ADX(14)>25 Gate", reg_entries, reg_fno),
    ]
    for label, trades, r in variants:
        print(
            f"{label:<30} "
            f"{trades:>7d} "
            f"{r['gross_return_pct']:>+8.2f}% "
            f"{r['net_return_pct']:>+8.2f}% "
            f"{r['gross_max_dd_pct']:>9.2f}% "
            f"{r['net_max_dd_pct']:>9.2f}% "
            f"{r['direct_charges_inr']:>13,.2f}"
        )
    print(
        f"\nRegime Filter Delta (F&O Futures): Trades {total_entries} -> {reg_entries} "
        f"({reg_exits} exits), Net Return {primary['net_return_pct']:+.2f}% -> {reg_fno['net_return_pct']:+.2f}% "
        f"({reg_fno['net_return_pct'] - primary['net_return_pct']:+.2f}%), "
        f"Net Max DD {primary['net_max_dd_pct']:.2f}% -> {reg_fno['net_max_dd_pct']:.2f}%"
    )

    print("\n--- TRADE-LEVEL NET DIAGNOSTICS (NSE F&O FUTURES) ---")
    diag_header = (
        f"{'Strategy Variant':<30} {'trade_count':>11} {'win_rate':>10} "
        f"{'avg_win_bps':>12} {'avg_loss_bps':>13} {'expectancy_net_bps':>19}"
    )
    print(diag_header)
    print("-" * len(diag_header))
    for label, _, r in variants:
        print(
            f"{label:<30} "
            f"{r['trade_count']:>11d} "
            f"{r['win_rate']:>9.2f}% "
            f"{r['avg_win_bps']:>+12.2f} "
            f"{r['avg_loss_bps']:>+13.2f} "
            f"{r['expectancy_net_bps']:>+19.2f}"
        )


if __name__ == "__main__":
    main()
