"""24/7 Cloud Read-Only Live Terminal for Streamlit Community Cloud.

Apple 2027 floating glassmorphism design with theme customizer (5 presets),
broker-style Positions / Orders / Closed Position / Funds / Rules tabs,
and active Month-End Rebalance Alerts.
"""

from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import pandas as pd
import streamlit as st
import yfinance as yf


ROOT = Path(__file__).resolve().parent
BACKTESTS = ROOT / "backtests"
LEDGER_CSV = BACKTESTS / "paper_ledger.csv"
ORDER_BOOK_CSV = BACKTESTS / "order_book.csv"
SIGNAL_CSV = BACKTESTS / "live_signal_sheet.csv"
SECTOR_CSV = BACKTESTS / "sector_heatmap.csv"
HISTORY_CSV = BACKTESTS / "trade_history.csv"
NAV_CSV = BACKTESTS / "nav_history.csv"
META_JSON = BACKTESTS / "paper_meta.json"


st.set_page_config(
    page_title="Algo Quant Hub — FPI 150 Terminal",
    page_icon="📈",
    layout="wide",
)

THEMES = {
    "Apple Dark Glass": {
        "bg": "#0b0f19",
        "card": "rgba(24, 29, 44, 0.72)",
        "border": "rgba(255, 255, 255, 0.14)",
        "text": "#f5f5f7",
        "muted": "#a1a1aa",
        "accent": "#0a84ff",
    },
    "Apple Light Glass": {
        "bg": "#f5f5f7",
        "card": "rgba(255, 255, 255, 0.80)",
        "border": "rgba(0, 0, 0, 0.09)",
        "text": "#1d1d1f",
        "muted": "#6e6e73",
        "accent": "#0071e3",
    },
    "Cupertino Frost": {
        "bg": "#e7eef8",
        "card": "rgba(248, 251, 255, 0.75)",
        "border": "rgba(148, 163, 184, 0.35)",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#0284c7",
    },
    "Midnight OLED": {
        "bg": "#000000",
        "card": "rgba(18, 19, 24, 0.86)",
        "border": "rgba(255, 255, 255, 0.12)",
        "text": "#fafafa",
        "muted": "#8e8e93",
        "accent": "#38bdf8",
    },
    "System Auto": {
        "bg": "#0f172a",
        "card": "rgba(30, 41, 59, 0.74)",
        "border": "rgba(255, 255, 255, 0.12)",
        "text": "#f8fafc",
        "muted": "#94a3b8",
        "accent": "#3b82f6",
    },
}


def inject_apple_glass_css(theme_name: str) -> None:
    t = THEMES.get(theme_name, THEMES["Apple Dark Glass"])
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {t['bg']};
            background-image: radial-gradient(at 15% 10%, rgba(10,132,255,0.14) 0px, transparent 48%),
                              radial-gradient(at 85% 15%, rgba(48,209,88,0.10) 0px, transparent 45%);
            color: {t['text']};
        }}
        [data-testid="stMetric"] {{
            background: {t['card']};
            backdrop-filter: blur(22px) saturate(180%);
            border: 1px solid {t['border']};
            border-radius: 20px;
            padding: 14px 16px;
            box-shadow: 0 12px 30px rgba(0,0,0,0.16);
        }}
        [data-testid="stDataFrame"] {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 18px;
            padding: 6px;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 999px;
            padding: 5px;
            gap: 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 999px;
            padding: 6px 14px;
            color: {t['muted']};
        }}
        .stTabs [aria-selected="true"] {{
            background: {t['accent']} !important;
            color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_market(symbols: tuple[str, ...]) -> dict[str, tuple[str, float, float]]:
    tickers = [f"{s}.NS" for s in symbols] + ["^NSEI", "BZ=F", "^INDIAVIX"]
    raw = yf.download(tickers, period="18mo", interval="1d", progress=False, auto_adjust=True)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    nifty_s = raw["^NSEI"].dropna()
    as_of = nifty_s.index[-1].strftime("%Y-%m-%d")
    out = {}
    for sym in list(symbols) + ["^NSEI", "BZ=F", "^INDIAVIX"]:
        col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
        if col not in raw.columns or raw[col].dropna().empty:
            out[sym] = (as_of, float("nan"), float("nan"))
            continue
        ser = raw[col].dropna()
        out[sym] = (ser.index[-1].strftime("%Y-%m-%d"), float(ser.iloc[-1]), float(ser.ewm(span=200, adjust=False).mean().iloc[-1]))
    out["^NSEI"] = (as_of, out["^NSEI"][1], out["^NSEI"][2])
    return out


def next_month_end_info(as_of_str: str) -> tuple[str, int]:
    cur = datetime.strptime(as_of_str, "%Y-%m-%d").date()
    nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    me = nxt - timedelta(days=1)
    while me.weekday() >= 5:
        me -= timedelta(days=1)
    if cur >= me:
        nxt2 = (nxt.replace(day=28) + timedelta(days=4)).replace(day=1)
        me = nxt2 - timedelta(days=1)
        while me.weekday() >= 5:
            me -= timedelta(days=1)
    days_left = max(0, (me - date.today()).days)
    return me.strftime("%Y-%m-%d"), days_left


def main() -> None:
    c_title, c_theme, c_btn = st.columns([4, 2, 1.3])
    with c_title:
        st.title("📈 Algo Quant Hub — FPI 150")
        st.caption("Apple Spatial Glass Cloud View · Live MTM 24/7 (Run Month-End Rebalances on laptop & sync via git push)")
    with c_theme:
        theme_choice = st.selectbox("🎨 Theme", list(THEMES.keys()), index=0, label_visibility="collapsed")
    with c_btn:
        if st.button("🔄 Refresh LTP", use_container_width=True):
            st.cache_data.clear()

    inject_apple_glass_css(theme_choice)

    if not LEDGER_CSV.exists():
        st.error("paper_ledger.csv not found. Commit backtests/*.csv to GitHub first.")
        return

    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    ledger_df = pd.read_csv(LEDGER_CSV)
    open_df = ledger_df[ledger_df["Status"] == "OPEN"].copy()

    syms = tuple(open_df["Symbol"].tolist())
    prices = fetch_live_market(syms)
    as_of, nifty_now, nifty_e200 = prices["^NSEI"]
    _, brent_now, _ = prices["BZ=F"]
    _, vix_now, _ = prices["^INDIAVIX"]

    rebal_dt, days_left = next_month_end_info(as_of)
    if days_left == 0:
        st.error(f"🚨 **REBALANCE DUE TODAY ({rebal_dt} · 3:45 PM+ IST):** Market close ke baad laptop terminal par Month-End Rebalance execute karein aur CSVs GitHub par push karein!")
    elif days_left <= 5:
        st.warning(f"⏰ **Upcoming Month-End Rebalance Alert ({days_left} days left):** Agla rebalance **{rebal_dt} · 3:45 PM+ IST** par schedule hai.")

    nifty_entry = float(meta.get("nifty_entry", 25280.40))
    nifty_ret = ((nifty_now / nifty_entry) - 1.0) * 100.0
    start_cap = float(meta.get("starting_capital", 200000.0))
    unalloc_cash = float(meta.get("unallocated_cash_inr", 0.0))

    ob_df = pd.read_csv(ORDER_BOOK_CSV) if ORDER_BOOK_CSV.exists() else pd.DataFrame()
    reason_map = {}
    if not ob_df.empty:
        b_ob = ob_df[ob_df["Side"] == "BUY"]
        reason_map = dict(zip(b_ob["Symbol"], b_ob["Reason"]))

    rows = []
    tot_stock, tot_idle, tot_cost = 0.0, unalloc_cash, 0.0
    for _, r in open_df.iterrows():
        sym = r["Symbol"]
        _, ltp, ema200 = prices[sym]
        qty = int(r["Qty"])
        idle = float(r["Idle_Cash_INR"])
        alloc = float(r["Slot_Alloc_INR"])
        val = qty * ltp
        pnl = (val + idle) - alloc
        pnl_pct = (pnl / alloc) * 100.0 if alloc > 0 else 0.0
        dist_e200 = ((ltp / ema200) - 1.0) * 100.0 if ema200 and not math.isnan(ema200) else 0.0
        health = "BELOW EMA200" if dist_e200 < 0 else ("WATCH" if dist_e200 < 3.0 else "HEALTHY")
        tot_stock += val
        tot_idle += idle
        tot_cost += float(r["Entry_Charges_INR"])
        rows.append({
            "Symbol": sym,
            "Exchange": "NSE",
            "Buy/Sell": "BUY",
            "Product": "CNC",
            "Net Qty": qty,
            "Avg Trade Price ₹": round(float(r["Entry_Price"]), 2),
            "Last (LTP) ₹": round(ltp, 2),
            "Unrealized PnL ₹": round(pnl, 2),
            "Net %": round(pnl_pct, 2),
            "vs EMA200 %": round(dist_e200, 2),
            "Health": health,
            "Stock Value ₹": round(val, 2),
            "Selection Basis / Reason": reason_map.get(sym, f"FPI 150 | Leading ({r.get('Industry', '')})"),
        })

    nav = tot_stock + tot_idle
    port_ret = ((nav / start_cap) - 1.0) * 100.0
    alpha = port_ret - nifty_ret
    regime = "RISK-ON" if nifty_now > nifty_e200 else "RISK-OFF"

    m1, m2, m3, m4 = st.columns(4)
    m1.info(f"**NIFTY {regime}**: {nifty_now:,.2f} vs EMA200 {nifty_e200:,.2f}")
    if not math.isnan(brent_now):
        (m2.error if brent_now > 95 else m2.success)(f"**Brent Crude**: ${brent_now:.2f} ({'RISK >$95' if brent_now > 95 else 'SAFE <$95'})")
    if not math.isnan(vix_now):
        (m3.warning if vix_now > 18 else m3.success)(f"**India VIX**: {vix_now:.2f} ({'HIGH >18' if vix_now > 18 else 'CALM <18'})")
    m4.info(f"**Next Rebalance**: {rebal_dt} 3:45 PM+ ({days_left}d left)")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Portfolio NAV (₹2L Base)", f"₹{nav:,.2f}", f"{nav - start_cap:+,.2f} ({port_ret:+.2f}%)")
    k2.metric("Portfolio Alpha vs NIFTY", f"{alpha:+.2f}%", f"NIFTY {nifty_ret:+.2f}%")
    k3.metric("Deployed Equity", f"₹{tot_stock:,.2f}", f"Idle Cash ₹{tot_idle:,.2f}")
    k4.metric("CNC Entry Charges", f"₹{tot_cost:,.2f}", "28.2 bps RT NSE CNC")
    k5.metric("Active Positions", f"{len(rows)} / 8", f"As Of {as_of}")

    if NAV_CSV.exists():
        nav_df = pd.read_csv(NAV_CSV).set_index("Date")[["Port_Ret_Pct", "NIFTY_Ret_Pct"]]
        nav_df.columns = ["Portfolio %", "NIFTY 50 %"]
        st.subheader("Portfolio vs NIFTY 50 Return (%)")
        st.line_chart(nav_df)

    hist_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else pd.DataFrame()
    t1, t2, t3, t4, t5, t6, t7 = st.tabs([
        f"Positions ({len(rows)})",
        f"Orders ({len(ob_df)})",
        f"Closed Position ({len(hist_df)})",
        "Funds",
        "Portfolio & Rules",
        "Signal Radar",
        "Sectors",
    ])

    with t1:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with t2:
        if ob_df.empty:
            st.info("No orders logged yet.")
        else:
            st.dataframe(ob_df.iloc[::-1], use_container_width=True, hide_index=True)

    with t3:
        if hist_df.empty:
            st.info("No closed positions yet. Completed month-end exits appear here.")
        else:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

    with t4:
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Starting Paper Capital", f"₹{start_cap:,.2f}", "8 Slots × ₹25,000")
        f2.metric("Used Margin (CNC)", f"₹{tot_stock:,.2f}", "1.0x Delivery")
        f3.metric("Available / Idle Cash", f"₹{tot_idle:,.2f}", "Whole-share residue")
        realized = float(hist_df["Realized_PnL_INR"].sum()) if not hist_df.empty and "Realized_PnL_INR" in hist_df.columns else 0.0
        f4.metric("Realized + Unrealized", f"₹{realized + (nav - start_cap):,.2f}", f"Charges ₹{tot_cost:,.2f}")

    with t5:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
### 1. Stock Selection Basis (Why We Buy)
- **Universe:** `NIFTY INDIA FPI 150` (148 institutional stocks, `>= 252 trading days` age guard).
- **Market Regime:** `NIFTY 50 > EMA(200)` (`RISK-ON`), warna 100% Cash.
- **Leading Sector Gate:** NSE Industry `> Sector EMA(200)` aur `20D` ya `60D` return NIFTY se tez.
- **Ranking Score:** `126D Return / 63D Volatility` (sirf `Close > EMA(200)` aur `+126D Return`).
- **Diversification:** Top-8 picks, **Max 2 stocks/sector**, `₹25,000` slot whole NSE shares.
""")
        with c2:
            st.markdown("""
### 2. Square-Off & Friction Rules
- **Rebalance Timing:** NSE Calendar Month-End (`3:45 PM+ IST` CAS close ke baad) → next Open execution.
- **Hold Winners:** Continuing Top-8 holdings ko hold rakhte hain (no unnecessary brokerage churn).
- **Square-Off:** Top-8 ya Leading Sector se girne par `SELL`, ya `NIFTY <= EMA(200)` par 100% square-off.
- **Costs & Stress Proof:** 28.2 bps NSE CNC + 20% STCG modeled; 5Y post-tax **+34.88% CAGR**, **-14.70% MaxDD**, **1.70 Sharpe**, **2.37 Calmar**.
""")

    with t6:
        if SIGNAL_CSV.exists():
            st.dataframe(pd.read_csv(SIGNAL_CSV), use_container_width=True, hide_index=True)

    with t7:
        if SECTOR_CSV.exists():
            st.dataframe(pd.read_csv(SECTOR_CSV), use_container_width=True, hide_index=True)

    st.info(f"⏰ **End Checklist ({rebal_dt} 3:45 PM+ IST):** Month-End par local dashboard se Rebalance run karein aur `git push` karein.")


if __name__ == "__main__":
    main()
