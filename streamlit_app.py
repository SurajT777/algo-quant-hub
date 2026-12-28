"""Cloud Multi-Asset Finance Terminal for Streamlit Community Cloud.

Clean broker-grade navigation matching user layout:
- Primary Tabs: Home | Portfolio | Positions | Orders | Money
- Portfolio Asset Filter: All | Stocks | Options (0% Naked) | ETFs | Mutual Fund
- Strict Capital & Ledger Separation: Stocks (Cash FPI 150) vs Options (Hedged)
"""

from datetime import date, datetime, timedelta
import html
import json
import math
from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import yfinance as yf


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.option_desk import (
    FALLBACK_INDEX_LOTS,
    POPULAR_STOCK_OPTIONS,
    build_hedged_option_plan,
)

BACKTESTS = ROOT / "backtests"
LEDGER_CSV = BACKTESTS / "paper_ledger.csv"
ORDER_BOOK_CSV = BACKTESTS / "order_book.csv"
SIGNAL_CSV = BACKTESTS / "live_signal_sheet.csv"
SECTOR_CSV = BACKTESTS / "sector_heatmap.csv"
HISTORY_CSV = BACKTESTS / "trade_history.csv"
NAV_CSV = BACKTESTS / "nav_history.csv"
META_JSON = BACKTESTS / "paper_meta.json"
FUNDS_JSON = BACKTESTS / "funds_allocation.json"
OPT_LEDGER_CSV = BACKTESTS / "option_paper_ledger.csv"


st.set_page_config(
    page_title="Algo Quant Terminal — Stocks & Hedged Options",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEMES = {
    "Apple Dark": {
        "mode": "dark",
        "bg": "#0b0e14",
        "mesh": "radial-gradient(at 14% 6%, rgba(10,132,255,0.14) 0px, transparent 42%), radial-gradient(at 86% 8%, rgba(48,209,88,0.09) 0px, transparent 38%)",
        "surface": "rgba(23, 28, 39, 0.84)",
        "surface2": "rgba(31, 38, 53, 0.72)",
        "hover": "rgba(255, 255, 255, 0.04)",
        "border": "rgba(255, 255, 255, 0.10)",
        "row_border": "rgba(255, 255, 255, 0.06)",
        "shadow": "0 14px 36px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
        "text": "#f5f5f7",
        "muted": "#98a2b3",
        "accent": "#0a84ff",
        "green": "#30d158",
        "green_bg": "rgba(48, 209, 88, 0.15)",
        "red": "#ff453a",
        "red_bg": "rgba(255, 69, 58, 0.15)",
        "amber": "#ff9f0a",
        "amber_bg": "rgba(255, 159, 10, 0.15)",
    },
    "Apple Light": {
        "mode": "light",
        "bg": "#f5f5f7",
        "mesh": "radial-gradient(at 14% 6%, rgba(0,113,227,0.09) 0px, transparent 45%), radial-gradient(at 86% 8%, rgba(22,163,74,0.07) 0px, transparent 40%)",
        "surface": "rgba(255, 255, 255, 0.88)",
        "surface2": "rgba(241, 244, 249, 0.90)",
        "hover": "rgba(0, 113, 227, 0.04)",
        "border": "rgba(15, 23, 42, 0.08)",
        "row_border": "rgba(15, 23, 42, 0.055)",
        "shadow": "0 12px 32px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.95)",
        "text": "#1d1d1f",
        "muted": "#6e6e73",
        "accent": "#0071e3",
        "green": "#15803d",
        "green_bg": "rgba(22, 163, 74, 0.12)",
        "red": "#dc2626",
        "red_bg": "rgba(220, 38, 38, 0.11)",
        "amber": "#b45309",
        "amber_bg": "rgba(245, 158, 11, 0.14)",
    },
    "Slate Pro": {
        "mode": "dark",
        "bg": "#11151d",
        "mesh": "radial-gradient(at 10% 5%, rgba(59,130,246,0.10) 0px, transparent 42%)",
        "surface": "#181e29",
        "surface2": "#1d2432",
        "hover": "rgba(255, 255, 255, 0.035)",
        "border": "#263042",
        "row_border": "rgba(255, 255, 255, 0.06)",
        "shadow": "0 10px 28px rgba(0, 0, 0, 0.28)",
        "text": "#eef2f6",
        "muted": "#8b97ab",
        "accent": "#3b82f6",
        "green": "#22c55e",
        "green_bg": "rgba(34, 197, 94, 0.14)",
        "red": "#ef4444",
        "red_bg": "rgba(239, 68, 68, 0.14)",
        "amber": "#f59e0b",
        "amber_bg": "rgba(245, 158, 11, 0.14)",
    },
    "Cupertino Frost": {
        "mode": "light",
        "bg": "#e9eff7",
        "mesh": "radial-gradient(at 15% 8%, rgba(14,165,233,0.16) 0px, transparent 45%), radial-gradient(at 88% 10%, rgba(99,102,241,0.11) 0px, transparent 42%)",
        "surface": "rgba(255, 255, 255, 0.78)",
        "surface2": "rgba(238, 244, 252, 0.88)",
        "hover": "rgba(2, 132, 199, 0.05)",
        "border": "rgba(148, 163, 184, 0.28)",
        "row_border": "rgba(15, 23, 42, 0.06)",
        "shadow": "0 14px 34px rgba(30, 64, 175, 0.07), inset 0 1px 0 rgba(255, 255, 255, 0.96)",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#0284c7",
        "green": "#059669",
        "green_bg": "rgba(5, 150, 105, 0.12)",
        "red": "#dc2626",
        "red_bg": "rgba(220, 38, 38, 0.10)",
        "amber": "#b45309",
        "amber_bg": "rgba(245, 158, 11, 0.15)",
    },
    "OLED Black": {
        "mode": "dark",
        "bg": "#000000",
        "mesh": "radial-gradient(at 20% 0%, rgba(56,189,248,0.11) 0px, transparent 40%)",
        "surface": "#0e1015",
        "surface2": "#151820",
        "hover": "rgba(255, 255, 255, 0.04)",
        "border": "rgba(255, 255, 255, 0.11)",
        "row_border": "rgba(255, 255, 255, 0.06)",
        "shadow": "0 16px 40px rgba(0, 0, 0, 0.70)",
        "text": "#fafafa",
        "muted": "#8e8e93",
        "accent": "#38bdf8",
        "green": "#30d158",
        "green_bg": "rgba(48, 209, 88, 0.15)",
        "red": "#ff453a",
        "red_bg": "rgba(255, 69, 58, 0.15)",
        "amber": "#ff9f0a",
        "amber_bg": "rgba(255, 159, 10, 0.15)",
    },
}


def render_html(raw: str) -> None:
    clean = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def esc(val: object) -> str:
    return html.escape(str(val))


def inr(val: float) -> str:
    return f"₹{val:,.2f}"


def sgn_pct(val: float) -> str:
    return f"{val:+.2f}%"


def inject_theme_css(theme_name: str) -> dict[str, str]:
    t = THEMES.get(theme_name, THEMES["Apple Dark"])
    toolbar_rule = (
        "[data-testid='stToolbar'] { position: absolute !important; top: 6px !important; right: 14px !important; left: auto !important; width: auto !important; background: rgba(23, 28, 39, 0.88) !important; border-radius: 999px !important; padding: 2px 10px !important; } [data-testid='stToolbar'] button, [data-testid='stToolbar'] span, [data-testid='stToolbar'] svg { color: #f5f5f7 !important; fill: #f5f5f7 !important; }"
        if t["mode"] == "light"
        else "[data-testid='stToolbar'] { position: absolute !important; top: 6px !important; right: 14px !important; left: auto !important; width: auto !important; background: transparent !important; } [data-testid='stToolbar'] button, [data-testid='stToolbar'] span, [data-testid='stToolbar'] svg { color: #f5f5f7 !important; }"
    )
    css = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">
<style id="aq-apple-theme">
  :root {{
    color-scheme: {t['mode']};
    --aq-bg: {t['bg']};
    --aq-surface: {t['surface']};
    --aq-surface2: {t['surface2']};
    --aq-hover: {t['hover']};
    --aq-border: {t['border']};
    --aq-row-border: {t['row_border']};
    --aq-shadow: {t['shadow']};
    --aq-text: {t['text']};
    --aq-muted: {t['muted']};
    --aq-accent: {t['accent']};
    --aq-green: {t['green']};
    --aq-green-bg: {t['green_bg']};
    --aq-red: {t['red']};
    --aq-red-bg: {t['red_bg']};
    --aq-amber: {t['amber']};
    --aq-amber-bg: {t['amber_bg']};
  }}
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Segoe UI', sans-serif !important;
    background-color: {t['bg']} !important;
    background-image: {t['mesh']} !important;
    background-attachment: fixed !important;
    color: {t['text']} !important;
  }}
  [data-testid="stHeader"] {{
    position: absolute !important;
    top: 0 !important;
    background: transparent !important;
    height: 2.5rem !important;
  }}
  {toolbar_rule}
  .block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 97.5vw !important;
    width: 100% !important;
    padding: 3.1rem 1.5rem 2rem !important;
    margin: 0 auto !important;
  }}
  @media (max-width: 768px) {{
    .block-container, [data-testid="stMainBlockContainer"] {{
      padding: 2.8rem 0.65rem 1.4rem !important;
    }}
  }}
  div[data-testid="stRadio"] > div {{
    display: inline-flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    background: {t['surface2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 999px !important;
    padding: 4px !important;
    backdrop-filter: blur(18px) !important;
  }}
  div[data-testid="stRadio"] label,
  div[data-testid="stRadio"] label p,
  div[data-testid="stRadio"] label span {{
    margin: 0 !important;
    padding: 5px 12px !important;
    border-radius: 999px !important;
    cursor: pointer !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    color: {t['text']} !important;
    opacity: 0.74 !important;
    white-space: nowrap !important;
    transition: all 0.15s ease !important;
  }}
  div[data-testid="stRadio"] label p,
  div[data-testid="stRadio"] label span {{
    padding: 0 !important;
    opacity: 1 !important;
    color: inherit !important;
  }}
  div[data-testid="stRadio"] label:has(input:checked) {{
    background: {t['accent']} !important;
    color: #ffffff !important;
    opacity: 1 !important;
    box-shadow: 0 3px 10px rgba(0, 113, 227, 0.28) !important;
  }}
  div[data-testid="stRadio"] label:has(input:checked) p,
  div[data-testid="stRadio"] label:has(input:checked) span {{
    color: #ffffff !important;
    opacity: 1 !important;
  }}
  div[data-testid="stRadio"] label > div:not(:has(p)):not(:has(span)),
  div[data-testid="stRadio"] label input[type="radio"] {{
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
  }}
  div[data-testid="stRadio"] p {{
    color: inherit !important;
    font-size: 12px !important;
    margin: 0 !important;
  }}
  [data-testid="stButton"] > button {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 12.5px !important;
    padding: 0.42rem 0.95rem !important;
    box-shadow: {t['shadow']} !important;
  }}
  [data-testid="stButton"] > button:hover {{
    border-color: {t['accent']} !important;
  }}
  [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] span, [data-testid="stCheckbox"] p {{
    color: {t['text']} !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
  }}
  [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child {{
    background-color: {t['accent']} !important;
    border-color: {t['accent']} !important;
  }}
  [data-testid="stNumberInput"] input {{
    background: {t['surface']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
  }}
  [data-testid="stNumberInput"] label p {{
    color: {t['muted']} !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }}
  [data-testid="stSelectbox"] label p {{
    color: {t['muted']} !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }}
  .aq-ticker {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 16px;
    padding: 9px 14px; margin: 8px 0 12px; font-size: 12px; font-variant-numeric: tabular-nums;
    box-shadow: {t['shadow']}; backdrop-filter: blur(22px);
  }}
  .aq-chip {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-weight: 600; font-size: 11.5px;
    background: {t['surface2']}; border: 1px solid {t['border']}; color: {t['text']};
  }}
  .aq-alert {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    background: {t['amber_bg']}; border: 1px solid rgba(245,158,11,0.35);
    border-radius: 14px; padding: 10px 16px; margin-bottom: 14px; font-size: 12.5px; color: {t['text']};
  }}
  .aq-kpi-grid {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px;
  }}
  @media (max-width: 1100px) {{ .aq-kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 680px) {{ .aq-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .aq-kpi {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 18px;
    padding: 15px 18px; box-shadow: {t['shadow']}; backdrop-filter: blur(22px);
  }}
  .aq-kpi-lbl {{ font-size: 11px; color: {t['muted']}; font-weight: 600; letter-spacing: 0.02em; }}
  .aq-kpi-val {{
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; color: {t['text']};
    font-size: 22px; font-weight: 700; margin-top: 5px; letter-spacing: -0.025em; font-variant-numeric: tabular-nums;
  }}
  .aq-kpi-sub {{ font-size: 12px; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .aq-card {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 18px;
    padding: 16px 18px; color: {t['text']}; box-shadow: {t['shadow']}; backdrop-filter: blur(22px);
  }}
  .aq-card-hd {{
    font-family: 'Plus Jakarta Sans', sans-serif; font-size: 13.5px; font-weight: 700; color: {t['text']};
    margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;
  }}
  .aq-charts-row {{
    display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin-bottom: 14px;
  }}
  @media (max-width: 980px) {{ .aq-charts-row {{ grid-template-columns: 1fr; }} }}
  .aq-bar-row {{
    display: grid; grid-template-columns: 105px 1fr 78px; align-items: center; gap: 10px;
    margin-bottom: 9px; font-size: 12px; font-variant-numeric: tabular-nums;
  }}
  .aq-bar-track {{ height: 8px; background: {t['surface2']}; border-radius: 999px; overflow: hidden; }}
  .aq-bar-fill {{ height: 100%; border-radius: 999px; }}
  .aq-watch-row {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 4px; border-bottom: 1px solid {t['row_border']}; font-size: 12.2px; font-variant-numeric: tabular-nums;
  }}
  .aq-watch-row:last-child {{ border-bottom: none; }}
  .aq-tbl-wrap {{
    overflow-x: auto; background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 18px; padding: 6px 12px; box-shadow: {t['shadow']}; backdrop-filter: blur(22px);
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl {{
    width: 100% !important; border-collapse: collapse !important; border: none !important;
    font-size: 12.5px !important; font-variant-numeric: tabular-nums; color: {t['text']} !important;
    margin: 0 !important; background: transparent !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl tr,
  [data-testid="stMarkdownContainer"] table.aq-tbl thead,
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody {{
    border: none !important; background: transparent !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl th {{
    text-align: left !important; padding: 11px 10px !important; font-size: 11px !important; font-weight: 600 !important;
    color: {t['muted']} !important; text-transform: uppercase; letter-spacing: 0.04em;
    border: none !important; border-bottom: 1px solid {t['border']} !important;
    background: transparent !important; white-space: nowrap !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl td {{
    padding: 12px 10px !important; border: none !important;
    border-bottom: 1px solid {t['row_border']} !important;
    background: transparent !important; white-space: nowrap !important; color: {t['text']} !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody tr:last-child td {{ border-bottom: none !important; }}
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody tr:hover td {{ background: {t['hover']} !important; }}
  [data-testid="stMarkdownContainer"] table.aq-tbl th.num,
  [data-testid="stMarkdownContainer"] table.aq-tbl td.num {{ text-align: right !important; }}
  .pos {{ color: {t['green']} !important; font-weight: 600; }}
  .neg {{ color: {t['red']} !important; font-weight: 600; }}
  .pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 10.5px; font-weight: 700; }}
  .pill-g {{ background: {t['green_bg']}; color: {t['green']}; }}
  .pill-r {{ background: {t['red_bg']}; color: {t['red']}; }}
  .pill-a {{ background: {t['amber_bg']}; color: {t['amber']}; }}
  .pill-n {{ background: {t['surface2']}; color: {t['muted']}; border: 1px solid {t['border']}; }}
  .aq-sec-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(225px, 1fr)); gap: 11px; }}
  .aq-sec-card {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 16px;
    padding: 13px 15px; color: {t['text']}; box-shadow: {t['shadow']};
  }}
  .aq-sec-card.lead {{ border-color: rgba(48,209,88,0.42); background: {t['green_bg']}; }}
  .aq-sec-card.lag {{ border-color: rgba(255,69,58,0.28); background: {t['red_bg']}; }}
</style>
"""
    render_html(css)
    return t


def load_funds_pools() -> dict[str, float]:
    defaults = {"stocks_cash_inr": 200000.0, "options_hedged_inr": 100000.0, "etfs_inr": 0.0, "mutual_funds_inr": 0.0}
    if FUNDS_JSON.exists():
        try:
            raw = json.loads(FUNDS_JSON.read_text(encoding="utf-8"))
            defaults.update({k: float(raw.get(k, defaults[k])) for k in defaults})
        except Exception:
            pass
    if "aq_pools" not in st.session_state:
        st.session_state["aq_pools"] = defaults
    return st.session_state["aq_pools"]


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_market(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    all_syms = list(dict.fromkeys(list(symbols) + ["^NSEI", "BZ=F", "^INDIAVIX"]))
    tickers = [s if (s.startswith("^") or "=" in s) else f"{s}.NS" for s in all_syms]

    raw_d = yf.download(tickers, period="15mo", interval="1d", progress=False, auto_adjust=True)["Close"]
    if isinstance(raw_d, pd.Series):
        raw_d = raw_d.to_frame(name=tickers[0])
    raw_d.index = pd.to_datetime(raw_d.index).tz_localize(None)

    raw_1m = pd.DataFrame()
    try:
        dl_1m = yf.download(tickers, period="2d", interval="1m", progress=False, auto_adjust=True)["Close"]
        raw_1m = dl_1m.to_frame(name=tickers[0]) if isinstance(dl_1m, pd.Series) else dl_1m
        if not raw_1m.empty:
            raw_1m.index = pd.to_datetime(raw_1m.index).tz_localize(None)
    except Exception:
        raw_1m = pd.DataFrame()

    nifty_d = raw_d["^NSEI"].dropna()
    as_of_d = nifty_d.index[-1]
    as_of = as_of_d.strftime("%Y-%m-%d")
    feed_note = f"EOD {as_of}"

    if not raw_1m.empty and "^NSEI" in raw_1m.columns and not raw_1m["^NSEI"].dropna().empty:
        last_1m_ts = raw_1m["^NSEI"].dropna().index[-1]
        if last_1m_ts.date() >= as_of_d.date():
            as_of = last_1m_ts.strftime("%Y-%m-%d")
            feed_note = f"Live {last_1m_ts.strftime('%d-%b %H:%M')}"

    out: dict[str, tuple[str, float, float, float, float]] = {}
    for sym in all_syms:
        col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
        if col not in raw_d.columns or raw_d[col].dropna().empty:
            out[sym] = (as_of, float("nan"), float("nan"), float("nan"), 0.0)
            continue

        ser = raw_d[col].dropna()
        ltp = float(ser.iloc[-1])
        prev_close = float(ser.iloc[-2]) if len(ser) >= 2 else ltp
        ema200 = float(ser.ewm(span=200, adjust=False).mean().iloc[-1])

        if not raw_1m.empty and col in raw_1m.columns and not raw_1m[col].dropna().empty:
            s1m = raw_1m[col].dropna()
            if s1m.index[-1].date() >= ser.index[-1].date():
                ltp = float(s1m.iloc[-1])
                if s1m.index[-1].date() > ser.index[-1].date():
                    prev_close = float(ser.iloc[-1])
                else:
                    prev_close = float(ser.iloc[-2]) if len(ser) >= 2 else ltp

        day_chg_pct = ((ltp / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
        out[sym] = (as_of, ltp, prev_close, ema200, day_chg_pct)

    return out, feed_note


@st.cache_data(ttl=60, show_spinner=False)
def cached_opt_plan(sym: str, dte_val: int) -> dict:
    return build_hedged_option_plan(sym, dte=dte_val)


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


def build_svg_curve(nav_df: pd.DataFrame, theme: dict[str, str]) -> str:
    if nav_df.empty:
        return "<div style='color:var(--aq-muted);font-size:12px;'>No NAV history yet.</div>"
    pts_p = nav_df["Port_Ret_Pct"].astype(float).tolist()
    pts_n = nav_df["NIFTY_Ret_Pct"].astype(float).tolist()
    dates = [str(d)[5:10] for d in nav_df["Date"].tolist()]
    W, H, pL, pR, pT, pB = 720, 175, 48, 22, 16, 26
    vals = pts_p + pts_n + [0.0]
    min_y, max_y = min(vals), max(vals)
    if max_y - min_y < 0.5:
        min_y -= 0.4
        max_y += 0.4

    def xpos(i: int) -> float:
        return (pL + (W - pL - pR) / 2) if len(dates) == 1 else pL + (i / (len(dates) - 1)) * (W - pL - pR)

    def ypos(v: float) -> float:
        return pT + ((max_y - v) / (max_y - min_y)) * (H - pT - pB)

    path_p = " ".join(f"{'M' if i == 0 else 'L'}{xpos(i):.1f},{ypos(v):.1f}" for i, v in enumerate(pts_p))
    path_n = " ".join(f"{'M' if i == 0 else 'L'}{xpos(i):.1f},{ypos(v):.1f}" for i, v in enumerate(pts_n))
    base_y = H - pB
    area_p = f"{path_p} L{xpos(len(pts_p)-1):.1f},{base_y:.1f} L{xpos(0):.1f},{base_y:.1f} Z"
    dots_p = "".join(f'<circle cx="{xpos(i):.1f}" cy="{ypos(v):.1f}" r="4.2" fill="{theme["green"]}" />' for i, v in enumerate(pts_p))
    dots_n = "".join(f'<circle cx="{xpos(i):.1f}" cy="{ypos(v):.1f}" r="3.2" fill="{theme["muted"]}" />' for i, v in enumerate(pts_n))
    lbls_x = "".join(f'<text x="{xpos(i):.1f}" y="{H-6}" fill="{theme["muted"]}" font-size="11" text-anchor="middle">{esc(d)}</text>' for i, d in enumerate(dates))
    y0 = ypos(0.0)
    return (
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="175" style="display:block;">'
        f'<defs><linearGradient id="aqGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{theme["green"]}" stop-opacity="0.24"/>'
        f'<stop offset="100%" stop-color="{theme["green"]}" stop-opacity="0.01"/>'
        f'</linearGradient></defs>'
        f'<line x1="{pL}" y1="{y0:.1f}" x2="{W-pR}" y2="{y0:.1f}" stroke="{theme["border"]}" stroke-width="1" />'
        f'<text x="{pL-6}" y="{ypos(max_y)+4:.1f}" fill="{theme["muted"]}" font-size="11" text-anchor="end">{max_y:+.2f}%</text>'
        f'<text x="{pL-6}" y="{ypos(min_y)+4:.1f}" fill="{theme["muted"]}" font-size="11" text-anchor="end">{min_y:+.2f}%</text>'
        f'<path d="{area_p}" fill="url(#aqGrad)" />'
        f'<path d="{path_n}" fill="none" stroke="{theme["muted"]}" stroke-width="2" stroke-dasharray="4 3" />'
        f'<path d="{path_p}" fill="none" stroke="{theme["green"]}" stroke-width="2.6" />'
        f'{dots_n}{dots_p}{lbls_x}</svg>'
    )


def _render_positions_table(holdings: list[dict]) -> None:
    if not holdings:
        render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;">There are no open Stock (Cash) positions.</div>')
        return
    trs = []
    for h in holdings:
        p_badge = "pill-g" if h["PnL"] >= 0 else "pill-r"
        d_cls = "pos" if h["Day_Pct"] >= 0 else "neg"
        e_cls = "pos" if h["Dist_E200"] >= 0 else "neg"
        hp_cls = "pill-g" if h["Health"] == "HEALTHY" else ("pill-a" if h["Health"] == "WATCH" else "pill-r")
        trs.append(
            f'<tr>'
            f'<td><strong>{esc(h["Symbol"])}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(h["Industry"])}</div></td>'
            f'<td>NSE</td><td><span class="pill pill-g">BUY</span></td><td><span class="pill pill-n">CNC</span></td>'
            f'<td class="num"><strong>{h["Qty"]}</strong></td>'
            f'<td class="num">{inr(h["Entry"])}</td><td class="num"><strong>{inr(h["LTP"])}</strong></td>'
            f'<td class="num {d_cls}">{sgn_pct(h["Day_Pct"])}</td>'
            f'<td class="num"><span class="pill {p_badge}">{h["PnL"]:+,.2f} ({sgn_pct(h["PnL_Pct"])})</span></td>'
            f'<td class="num {e_cls}">{sgn_pct(h["Dist_E200"])}</td>'
            f'<td><span class="pill {hp_cls}">{esc(h["Health"])}</span></td>'
            f'<td class="num">{inr(h["Value"])}</td>'
            f'<td style="color:var(--aq-muted);font-size:11.5px;">{esc(h["Reason"])}</td>'
            f'</tr>'
        )
    render_html(
        f'<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
        f'<th>Symbol</th><th>Exch</th><th>Side</th><th>Prod</th><th class="num">Qty</th>'
        f'<th class="num">Avg Price</th><th class="num">LTP</th><th class="num">Day %</th>'
        f'<th class="num">Unrealized PnL</th><th class="num">vs EMA200</th>'
        f'<th>Health</th><th class="num">Value</th><th>Selection Basis</th>'
        f'</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
    )


def _render_options_desk(pools: dict[str, float]) -> None:
    opt_cap = pools["options_hedged_inr"]
    oc1, oc2, _ = st.columns([2.2, 1.3, 3.0], gap="small")
    opt_choices = list(FALLBACK_INDEX_LOTS.keys()) + POPULAR_STOCK_OPTIONS
    with oc1:
        opt_sym = st.selectbox("Underlying (Live NSE Lot Size)", opt_choices, index=0, key="aq_opt_sym")
    with oc2:
        opt_dte = st.selectbox("DTE (Days)", [3, 5, 7, 14], index=1, key="aq_opt_dte")

    op = cached_opt_plan(opt_sym, int(opt_dte))
    ind = op["indicators"]
    oi = op["oi_walls"]
    au = op["audit_6y"]
    reg_pill = "pill-g" if "BULLISH" in op["regime"] else ("pill-r" if "BEARISH" in op["regime"] else "pill-a")
    settle_pill = "pill-g" if op["is_index"] else "pill-a"
    free_opt_margin = max(0.0, opt_cap - op["est_margin_inr"])

    render_html(
        f'<div class="aq-ticker" style="margin-top:4px;">'
        f'<span class="aq-chip"><strong>{esc(op["symbol"])}</strong> Spot: <strong>{inr(op["spot"])}</strong> · VIX <strong>{op["vix"]:.2f}</strong></span>'
        f'<span class="aq-chip">Live Lot: <strong>{op["lot_size"]}</strong> · <span class="pill {settle_pill}">{esc(op["settlement"])}</span></span>'
        f'<span class="aq-chip">Regime: <span class="pill {reg_pill}">{esc(op["regime"])}</span></span>'
        f'<span class="aq-chip">Strategy: <strong>{esc(op["strategy"])}</strong> · <span class="pill pill-g">0% NAKED BAN</span></span>'
        f'</div>'
        f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(5, minmax(0, 1fr));">'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Dedicated Option Pool</div><div class="aq-kpi-val">{inr(opt_cap)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Free after 1-lot: {inr(free_opt_margin)}</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Est. Net Credit ({op["dte"]}D)</div><div class="aq-kpi-val pos">{inr(op["net_credit_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">{op["net_credit_pts"]:.2f} pts × {op["lot_size"]} qty</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Hard Max Loss Cap</div><div class="aq-kpi-val neg">{inr(op["max_loss_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">SL 1.6x Trigger: {inr(op["sl_trigger_inr"])}</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Est. Margin &amp; NSE Fees</div><div class="aq-kpi-val">{inr(op["est_margin_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">₹20/leg + STT: {inr(op["entry_costs_inr"])}</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">{op["dte"]}D Expected Move (1σ)</div><div class="aq-kpi-val">±{op["exp_move_pts"]:.0f} pts</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">{op["exp_low"]:,.0f} – {op["exp_high"]:,.0f}</div></div>'
        f'</div>'
    )

    if op["legs"]:
        l_rows = []
        for lg in op["legs"]:
            sc = "pill-r" if lg["Side"] == "SELL" else "pill-g"
            l_rows.append(
                f'<tr>'
                f'<td><strong>{esc(lg["Leg"])}</strong></td>'
                f'<td><strong>{lg["Strike"]:,.0f} {esc(lg["Kind"])}</strong></td>'
                f'<td><span class="pill {sc}">{esc(lg["Side"])}</span></td>'
                f'<td class="num">{lg["Qty"]}</td>'
                f'<td class="num">{inr(lg["Prem"])}</td>'
                f'<td class="num">{inr(lg["Value_INR"])}</td>'
                f'<td style="color:var(--aq-muted);">{esc(lg["Role"])}</td>'
                f'</tr>'
            )
        render_html(
            f'<div class="aq-tbl-wrap" style="margin-bottom:12px;"><table class="aq-tbl"><thead><tr>'
            f'<th>Option Leg</th><th>Strike</th><th>Side</th><th class="num">Qty (1 Lot)</th>'
            f'<th class="num">Est. Prem ₹</th><th class="num">Leg Value ₹</th><th>Hedge Role</th>'
            f'</tr></thead><tbody>{"".join(l_rows)}</tbody></table></div>'
        )
    else:
        render_html('<div class="aq-alert"><span>🛑 <strong>High VIX Chaos Gate Active (VIX >= 22):</strong> Option selling paused — Stay Flat.</span></div>')

    opt_df = pd.read_csv(OPT_LEDGER_CSV) if OPT_LEDGER_CSV.exists() else pd.DataFrame()
    if opt_df.empty:
        render_html('<div class="aq-card" style="margin-bottom:12px;color:var(--aq-muted);font-size:12.5px;">📋 <strong>Option Paper Ledger (option_paper_ledger.csv):</strong> Ready for your first weekly hedged paper trade (separate from Equity Cash capital).</div>')

    ema_chips = " ".join(
        f'<span class="aq-chip">EMA{p}: <strong class="{"pos" if op["spot"]>v else "neg"}">{v:,.2f}</strong></span>'
        for p, v in ind["emas"].items()
    )
    orb_txt = f'{ind["orb_low"]:,.1f} – {ind["orb_high"]:,.1f}' if ind["orb_low"] and ind["orb_high"] else "N/A (Outside Intraday)"
    oi_txt = (
        f'Call Wall: <strong>{oi["call_wall"]:,.0f}</strong> · Put Wall: <strong>{oi["put_wall"]:,.0f}</strong> · Max Pain: <strong>{oi["max_pain"]:,.0f}</strong> · PCR: <strong>{oi["pcr"]}</strong>'
        if oi["call_wall"]
        else f'{esc(oi["source"])} (Resistance ~{op["exp_high"]:,.0f} / Support ~{op["exp_low"]:,.0f})'
    )
    lot_preview = " · ".join(f"{esc(k)}: <strong>{op['all_lots'].get(k, '--')}</strong>" for k in ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX (BSE)", "LAURUSLABS"])

    render_html(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;">'
        f'<div class="aq-card"><div class="aq-card-hd"><span>Chart Indicators (VPVR · VWAP · SuperTrend · 6 EMAs)</span><span class="pill pill-n">LIVE</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{ema_chips}</div>'
        f'<div style="font-size:12px;color:var(--aq-muted);line-height:1.8;">'
        f'SuperTrend(10,1): <strong class="{"pos" if ind["supertrend"]=="BULLISH" else "neg"}">{esc(ind["supertrend"])}</strong> · ADX(14): <strong>{ind["adx14"]}</strong> · VWAP: <strong>{ind["vwap"]:,.2f}</strong><br>'
        f'VPVR (24-bin): POC <strong>{ind["vpvr_poc"]:,.2f}</strong> · Value Area <strong>{ind["vpvr_val"]:,.2f} – {ind["vpvr_vah"]:,.2f}</strong><br>'
        f'ORB (09:15–09:30): <strong>{orb_txt}</strong><br>'
        f'OI Walls: {oi_txt}</div></div>'
        f'<div class="aq-card"><div class="aq-card-hd"><span>6-Year NIFTY Hedged Backtest Audit (Lot 65)</span><span class="pill pill-g">PF {au["profit_factor"]} · {au["cagr_pct"]:+.2f}% CAGR</span></div>'
        f'<div style="font-size:12px;color:var(--aq-muted);line-height:1.75;">'
        f'Rule: <strong style="color:var(--aq-text);">{esc(au["rule"])}</strong> ({au["trades"]} weeks, {au["window"]})<br>'
        f'Win Rate: <strong>{au["win_rate_pct"]}%</strong> · MaxDD: <strong class="neg">{au["max_dd_pct"]}%</strong> · Worst Week: <strong>{inr(au["worst_week_inr"])}</strong><br>'
        f'Gross: <strong>{inr(au["gross_pnl_inr"])}</strong> · Costs: <strong>{inr(au["costs_inr"])}</strong> · Net PnL: <strong class="pos">{inr(au["net_pnl_inr"])}</strong><br>'
        f'Bullish: <strong class="pos">{inr(au["regimes"]["BULLISH"]["net"])}</strong> · Bearish: <strong class="pos">{inr(au["regimes"]["BEARISH"]["net"])}</strong> · Sideways: <strong class="pos">{inr(au["regimes"]["SIDEWAYS"]["net"])}</strong><br>'
        f'<span style="font-size:11px;">Live NSE Lots (`fo_mktlots.csv`): {lot_preview}</span></div></div>'
        '</div>'
    )


def render_dashboard_body(theme_choice: str) -> None:
    theme = THEMES.get(theme_choice, THEMES["Apple Dark"])
    pools = load_funds_pools()

    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    ledger_df = pd.read_csv(LEDGER_CSV)
    open_df = ledger_df[ledger_df["Status"] == "OPEN"].copy()
    ob_df = pd.read_csv(ORDER_BOOK_CSV) if ORDER_BOOK_CSV.exists() else pd.DataFrame()
    sig_df = pd.read_csv(SIGNAL_CSV) if SIGNAL_CSV.exists() else pd.DataFrame()
    sec_df = pd.read_csv(SECTOR_CSV) if SECTOR_CSV.exists() else pd.DataFrame()
    hist_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else pd.DataFrame()
    nav_df = pd.read_csv(NAV_CSV) if NAV_CSV.exists() else pd.DataFrame()
    opt_ledger_df = pd.read_csv(OPT_LEDGER_CSV) if OPT_LEDGER_CSV.exists() else pd.DataFrame()

    watch_syms = sig_df.head(12)["Symbol"].tolist() if not sig_df.empty else []
    fetch_syms = tuple(dict.fromkeys(open_df["Symbol"].tolist() + watch_syms))
    prices, feed_note = fetch_live_market(fetch_syms)

    as_of, nifty_now, _, nifty_e200, nifty_day_pct = prices["^NSEI"]
    _, brent_now, _, _, _ = prices["BZ=F"]
    _, vix_now, _, _, _ = prices["^INDIAVIX"]
    rebal_dt, days_left = next_month_end_info(as_of)

    last_rebal = str(meta.get("last_rebalance_date", "2026-12-24"))
    nifty_entry = float(meta.get("nifty_entry", 25280.40))
    nifty_ret = ((nifty_now / nifty_entry) - 1.0) * 100.0
    start_cap = float(pools["stocks_cash_inr"])
    unalloc_cash = float(meta.get("unallocated_cash_inr", 0.0))

    reason_map = {}
    if not ob_df.empty:
        b_ob = ob_df[ob_df["Side"] == "BUY"]
        reason_map = dict(zip(b_ob["Symbol"], b_ob["Reason"]))

    holdings = []
    tot_stock, tot_idle, tot_cost, tot_day_pnl = 0.0, unalloc_cash, 0.0, 0.0
    for _, r in open_df.iterrows():
        sym = r["Symbol"]
        _, ltp, prev_c, ema200, day_pct = prices[sym]
        qty = int(r["Qty"])
        idle = float(r["Idle_Cash_INR"])
        alloc = float(r["Slot_Alloc_INR"])
        val = qty * ltp
        pnl = (val + idle) - alloc
        pnl_pct = (pnl / alloc) * 100.0 if alloc > 0 else 0.0
        day_rs = qty * (ltp - prev_c)
        dist_e200 = ((ltp / ema200) - 1.0) * 100.0 if ema200 and not math.isnan(ema200) else 0.0
        health = "BELOW EMA200" if dist_e200 < 0 else ("WATCH" if dist_e200 < 3.0 else "HEALTHY")
        tot_stock += val
        tot_idle += idle
        tot_cost += float(r["Entry_Charges_INR"])
        tot_day_pnl += day_rs
        holdings.append({
            "Symbol": sym,
            "Industry": str(r.get("Industry", "")),
            "Qty": qty,
            "Entry": float(r["Entry_Price"]),
            "LTP": ltp,
            "Day_Pct": day_pct,
            "Day_Rs": day_rs,
            "PnL": pnl,
            "PnL_Pct": pnl_pct,
            "Dist_E200": dist_e200,
            "Health": health,
            "Value": val,
            "Reason": reason_map.get(sym, f"FPI 150 | Leading ({r.get('Industry', '')})"),
        })

    nav = tot_stock + tot_idle
    nav_pnl = nav - float(meta.get("starting_capital", 200000.0))
    port_ret = ((nav / max(1.0, float(meta.get("starting_capital", 200000.0)))) - 1.0) * 100.0
    alpha = port_ret - nifty_ret
    regime = "RISK-ON" if nifty_now > nifty_e200 else "RISK-OFF"

    total_capital = pools["stocks_cash_inr"] + pools["options_hedged_inr"] + pools["etfs_inr"] + pools["mutual_funds_inr"]

    brent_cls = "pill-r" if (not math.isnan(brent_now) and brent_now > 95) else "pill-g"
    vix_cls = "pill-a" if (not math.isnan(vix_now) and vix_now > 18) else "pill-g"
    brent_txt = f"${brent_now:.2f}" if not math.isnan(brent_now) else "--"
    vix_txt = f"{vix_now:.2f}" if not math.isnan(vix_now) else "--"
    day_nav_pct = (tot_day_pnl / max(1.0, nav - tot_day_pnl)) * 100.0

    # Top Broker Navigation Bar: Home | Portfolio | Positions | Orders | Money
    primary_tabs = ["Home", "Portfolio", f"Positions ({len(holdings)})", f"Orders ({len(ob_df)})", "Money"]
    if "aq_primary_idx" not in st.session_state:
        st.session_state["aq_primary_idx"] = 0
    sel_primary = st.radio(
        "PrimaryNav",
        primary_tabs,
        index=st.session_state["aq_primary_idx"],
        horizontal=True,
        key="aq_primary_nav",
        label_visibility="collapsed",
    )
    p_idx = primary_tabs.index(sel_primary)
    st.session_state["aq_primary_idx"] = p_idx

    # Compact Ticker Strip
    render_html(
        f'<div class="aq-ticker">'
        f'<span class="aq-chip">FEED: <strong>{esc(feed_note)}</strong> · <span class="pill {"pill-g" if regime == "RISK-ON" else "pill-r"}">NIFTY {regime}</span></span>'
        f'<span class="aq-chip">NIFTY 50: <strong>{nifty_now:,.2f}</strong> <span class="{"pos" if nifty_day_pct>=0 else "neg"}">Day {sgn_pct(nifty_day_pct)}</span></span>'
        f'<span class="aq-chip">Stocks MTM: <span class="{"pos" if tot_day_pnl>=0 else "neg"}">{tot_day_pnl:+,.2f} ({sgn_pct(day_nav_pct)})</span></span>'
        f'<span class="aq-chip">Brent: <strong>{brent_txt}</strong> <span class="pill {brent_cls}">{"RISK" if brent_cls=="pill-r" else "SAFE"}</span></span>'
        f'<span class="aq-chip">India VIX: <strong>{vix_txt}</strong> <span class="pill {vix_cls}">{"HIGH" if vix_cls=="pill-a" else "CALM"}</span></span>'
        f'<span class="aq-chip">Next Rebalance: <strong>{esc(rebal_dt)} 3:45 PM+</strong> <span class="pill pill-a">{days_left}d left</span></span>'
        f'</div>'
    )

    if days_left <= 5:
        msg = (
            f"REBALANCE DUE TODAY ({rebal_dt} 3:45 PM+ IST) — Laptop se Month-End Rebalance run karke git push karein."
            if days_left == 0
            else f"Upcoming Month-End Rebalance Alert ({days_left} days left) — {rebal_dt} 3:45 PM+ IST par rebalance due hai."
        )
        render_html(f'<div class="aq-alert"><span>⏰ <strong>{esc(msg)}</strong></span><span class="pill pill-a">REMINDER</span></div>')

    # ==================== TAB 0: HOME ====================
    if p_idx == 0:
        pnl_cls = "pos" if nav_pnl >= 0 else "neg"
        alp_cls = "pos" if alpha >= 0 else "neg"
        render_html(
            f'<div class="aq-kpi-grid">'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Total Desk Allocation</div><div class="aq-kpi-val">{inr(total_capital)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Stocks {inr(pools["stocks_cash_inr"])} · Opt {inr(pools["options_hedged_inr"])}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks (Cash) NAV</div><div class="aq-kpi-val">{inr(nav)}</div><div class="aq-kpi-sub {pnl_cls}">{nav_pnl:+,.2f} ({sgn_pct(port_ret)})</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks Alpha vs NIFTY</div><div class="aq-kpi-val {alp_cls}">{sgn_pct(alpha)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">NIFTY {sgn_pct(nifty_ret)} since {esc(last_rebal)}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Hedged Option Pool</div><div class="aq-kpi-val">{inr(pools["options_hedged_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">0% Naked · 6Y Audit +13.53% CAGR</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">ETFs / Mutual Funds</div><div class="aq-kpi-val">{inr(pools["etfs_inr"] + pools["mutual_funds_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Reserve &amp; MF Sleeve</div></div>'
            f'</div>'
        )

        svg = build_svg_curve(nav_df, theme)
        max_val = max((h["Value"] for h in holdings), default=25000.0)
        bar_rows = []
        for h in holdings:
            w = max(5, round((h["Value"] / max(1.0, max_val)) * 100))
            fill_c = theme["green"] if h["PnL"] >= 0 else theme["accent"]
            p_cls = "pos" if h["PnL_Pct"] >= 0 else "neg"
            bar_rows.append(
                f'<div class="aq-bar-row">'
                f'<div><strong>{esc(h["Symbol"])}</strong> <span style="color:var(--aq-muted)">({h["Qty"]})</span></div>'
                f'<div class="aq-bar-track"><div class="aq-bar-fill" style="width:{w}%;background:{fill_c};"></div></div>'
                f'<div class="{p_cls}" style="text-align:right;">{sgn_pct(h["PnL_Pct"])}</div>'
                f'</div>'
            )
        render_html(
            f'<div class="aq-charts-row">'
            f'<div class="aq-card"><div class="aq-card-hd"><span>Stocks (Cash) vs NIFTY 50 Curve</span><span style="font-size:11.5px;color:var(--aq-muted);"><span style="color:var(--aq-green);">● Portfolio %</span> &nbsp; -- NIFTY 50 %</span></div>{svg}</div>'
            f'<div class="aq-card"><div class="aq-card-hd"><span>Active FPI 150 Holdings</span><span class="pill pill-n">LIVE MTM</span></div>{"".join(bar_rows)}</div>'
            f'</div>'
        )

        col_watch, col_main = st.columns([1.0, 4.1], gap="small")
        with col_watch:
            watch_rows_html = []
            if not sig_df.empty:
                for _, sr in sig_df.head(12).iterrows():
                    s_sym = str(sr["Symbol"])
                    s_ind = esc(sr["Industry"])[:20]
                    _, s_ltp, _, _, s_day = prices.get(s_sym, (as_of, float(sr["Close"]), float(sr["Close"]), 0.0, 0.0))
                    s_sig = str(sr["Signal"])
                    s_cls = "pos" if s_day >= 0 else "neg"
                    pill = '<span class="pill pill-g">HOLD</span>' if s_sig.startswith("BUY") else '<span class="pill pill-n">RADAR</span>'
                    watch_rows_html.append(
                        f'<div class="aq-watch-row">'
                        f'<div><strong>{esc(s_sym)}</strong> {pill}<div style="font-size:10.5px;color:var(--aq-muted);">{s_ind}</div></div>'
                        f'<div style="text-align:right;"><div>{inr(s_ltp)}</div><div class="{s_cls}" style="font-size:11px;">Day {sgn_pct(s_day)}</div></div>'
                        f'</div>'
                    )
            render_html(f'<div class="aq-card"><div class="aq-card-hd"><span>FPI 150 Watchlist</span><span class="pill pill-n">TOP 12</span></div>{"".join(watch_rows_html)}</div>')
        with col_main:
            _render_positions_table(holdings)

    # ==================== TAB 1: PORTFOLIO (All | Stocks | Options | ETFs | Mutual Fund) ====================
    elif p_idx == 1:
        asset_opts = ["All", "Stocks (Cash)", "Options (0% Naked)", "ETFs", "Mutual Fund"]
        if "aq_asset_idx" not in st.session_state:
            st.session_state["aq_asset_idx"] = 0
        sel_asset = st.radio("AssetClass", asset_opts, index=st.session_state["aq_asset_idx"], horizontal=True, key="aq_asset_pill", label_visibility="collapsed")
        a_idx = asset_opts.index(sel_asset)
        st.session_state["aq_asset_idx"] = a_idx

        if a_idx == 0:  # All
            render_html(
                f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(4, minmax(0, 1fr));margin-top:8px;">'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks (Cash FPI 150)</div><div class="aq-kpi-val">{inr(nav)}</div><div class="aq-kpi-sub {"pos" if nav_pnl>=0 else "neg"}">Base {inr(pools["stocks_cash_inr"])} · {sgn_pct(port_ret)}</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Options (Hedged Pool)</div><div class="aq-kpi-val">{inr(pools["options_hedged_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Credit Spreads &amp; Iron Condor</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">ETFs / Liquid Sleeve</div><div class="aq-kpi-val">{inr(pools["etfs_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">NIFTYBEES / LIQUIDBEES Ready</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Mutual Fund Sleeve</div><div class="aq-kpi-val">{inr(pools["mutual_funds_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Long-Term Core Allocation</div></div>'
                f'</div>'
            )
            _render_positions_table(holdings)

        elif a_idx == 1:  # Stocks (Cash)
            sub_opts = [f"Positions ({len(holdings)})", f"Sectors ({len(sec_df)})", f"Closed Trades ({len(hist_df)})", "Rules & Costing"]
            if "aq_stk_sub" not in st.session_state:
                st.session_state["aq_stk_sub"] = 0
            s_lbl = st.radio("StocksSub", sub_opts, index=st.session_state["aq_stk_sub"], horizontal=True, key="aq_stk_pill", label_visibility="collapsed")
            s_i = sub_opts.index(s_lbl)
            st.session_state["aq_stk_sub"] = s_i
            if s_i == 0:
                _render_positions_table(holdings)
            elif s_i == 1:
                scards = []
                for _, sr in sec_df.iterrows():
                    is_lead = str(sr["Status"]) == "LEADING"
                    rs20, rs60 = float(sr["RS20_Pct"]), float(sr["RS60_Pct"])
                    scards.append(
                        f'<div class="aq-sec-card {"lead" if is_lead else "lag"}">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;font-weight:700;font-size:12px;margin-bottom:6px;"><span>{esc(sr["Sector"])}</span><span class="pill {"pill-g" if is_lead else "pill-r"}">{esc(sr["Status"])}</span></div>'
                        f'<div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--aq-muted);"><span>RS 20D: <strong class="{"pos" if rs20>=0 else "neg"}">{sgn_pct(rs20)}</strong></span><span>RS 60D: <strong class="{"pos" if rs60>=0 else "neg"}">{sgn_pct(rs60)}</strong></span></div>'
                        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:var(--aq-muted);margin-top:4px;"><span>{int(sr["Stocks"])} Stocks</span><span>{"Above EMA200" if bool(sr["Above_EMA200"]) else "Below EMA200"}</span></div>'
                        f'</div>'
                    )
                render_html(f'<div class="aq-sec-grid" style="margin-top:8px;">{"".join(scards)}</div>')
            elif s_i == 2:
                if hist_df.empty:
                    render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">No closed stock positions yet.</div>')
                else:
                    htrs = [
                        f'<tr><td><strong>{esc(t["Symbol"])}</strong></td><td>{esc(t["Industry"])}</td><td>{esc(str(t["Entry_Date"])[:10])}</td><td>{esc(str(t["Exit_Date"])[:10])}</td><td class="num">{int(t["Qty"])}</td><td class="num">{inr(float(t["Entry_Price"]))}</td><td class="num">{inr(float(t["Exit_Price"]))}</td><td class="num">{inr(float(t["Total_Charges_INR"]))}</td><td class="num"><span class="pill {"pill-g" if float(t["Realized_PnL_INR"])>=0 else "pill-r"}">{float(t["Realized_PnL_INR"]):+,.2f} ({sgn_pct(float(t["Net_Ret_Pct"]))})</span></td><td style="color:var(--aq-muted);font-size:11.5px;">{esc(t.get("Exit_Reason",""))}</td></tr>'
                        for _, t in hist_df.iterrows()
                    ]
                    render_html(f'<div class="aq-tbl-wrap" style="margin-top:8px;"><table class="aq-tbl"><thead><tr><th>Symbol</th><th>Industry</th><th>Entry</th><th>Exit</th><th class="num">Qty</th><th class="num">Entry ₹</th><th class="num">Exit ₹</th><th class="num">Charges</th><th class="num">Realized PnL</th><th>Exit Reason</th></tr></thead><tbody>{"".join(htrs)}</tbody></table></div>')
            else:
                render_html(
                    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin-top:8px;">'
                    '<div class="aq-card"><div class="aq-card-hd"><span>1. Cash Stock Selection Basis</span><span class="pill pill-g">ENTRY</span></div>'
                    '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                    '<li><strong style="color:var(--aq-text);">Universe:</strong> NIFTY INDIA FPI 150 + &ge; 252 trading days age.</li>'
                    '<li><strong style="color:var(--aq-text);">Regime:</strong> NIFTY 50 &gt; EMA(200), warna 100% Cash / Liquid ETF.</li>'
                    '<li><strong style="color:var(--aq-text);">Leading Sector + Rank:</strong> Sector &gt; EMA200 &amp; RS+, ranked by 126D Ret / 63D Vol (Max 2/sector).</li></ul></div>'
                    '<div class="aq-card"><div class="aq-card-hd"><span>2. Exit &amp; Discount Broker Costing</span><span class="pill pill-a">EXIT</span></div>'
                    '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                    '<li><strong style="color:var(--aq-text);">Cost Model:</strong> ₹0 Brokerage (CNC) + 0.10% STT B/S + 0.015% Stamp (Buy) + NSE/SEBI/18% GST + 3 bps/leg slippage (28.22 bps RT) + <strong>₹15.93 CDSL DP</strong> per SELL (~34.6 bps on ₹25k).</li>'
                    '<li><strong style="color:var(--aq-text);">5Y Stress Proof:</strong> +34.88% Post-Tax CAGR (incl. 20% STCG), MaxDD -14.70%, Sharpe 1.70.</li></ul></div></div>'
                )

        elif a_idx == 2:  # Options (0% Naked)
            _render_options_desk(pools)

        elif a_idx == 3:  # ETFs
            render_html(
                f'<div class="aq-card" style="margin-top:8px;">'
                f'<div class="aq-card-hd"><span>ETFs &amp; Liquid Reserve Sleeve</span><span class="pill pill-n">ALLOCATED: {inr(pools["etfs_inr"])}</span></div>'
                f'<div style="font-size:12.5px;color:var(--aq-muted);line-height:1.75;">'
                f'When NIFTY enters <strong>RISK-OFF</strong> (below EMA200), FPI 150 Cash capital shifts into Liquid ETFs (e.g. <code>LIQUIDBEES</code> / <code>LIQUIDCASE</code>) or index ETFs (<code>NIFTYBEES</code> / <code>GOLDBEES</code>). Adjust ETF capital pool inside the <strong>Money</strong> tab.'
                f'</div></div>'
            )

        elif a_idx == 4:  # Mutual Fund
            render_html(
                f'<div class="aq-card" style="margin-top:8px;">'
                f'<div class="aq-card-hd"><span>Mutual Fund Sleeve</span><span class="pill pill-n">ALLOCATED: {inr(pools["mutual_funds_inr"])}</span></div>'
                f'<div style="font-size:12.5px;color:var(--aq-muted);line-height:1.75;">'
                f'Long-term core mutual fund allocation bucket isolated from active Cash Equity and Hedged Option Selling margins. Update allocation inside the <strong>Money</strong> tab.'
                f'</div></div>'
            )

    # ==================== TAB 2: POSITIONS ====================
    elif p_idx == 2:
        pos_mode = st.radio("PosFilter", ["Stocks (Cash)", "Options (Hedged)"], horizontal=True, key="aq_pos_filter", label_visibility="collapsed")
        if pos_mode == "Stocks (Cash)":
            _render_positions_table(holdings)
        else:
            if opt_ledger_df.empty:
                render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">No active Option positions logged in <code>option_paper_ledger.csv</code> yet. Go to <strong>Portfolio → Options (0% Naked)</strong> to view this week\'s hedged setup.</div>')
            else:
                render_html('<div class="aq-card" style="margin-top:8px;">' + opt_ledger_df.to_html(index=False, classes="aq-tbl") + '</div>')

    # ==================== TAB 3: ORDERS ====================
    elif p_idx == 3:
        ord_mode = st.radio("OrdFilter", [f"Stocks Orders ({len(ob_df)})", f"Options Orders ({len(opt_ledger_df)})"], horizontal=True, key="aq_ord_filter", label_visibility="collapsed")
        if ord_mode.startswith("Stocks"):
            if ob_df.empty:
                render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">No stock orders logged yet.</div>')
            else:
                otrs = [
                    f'<tr><td style="color:var(--aq-muted);">{esc(o["Order_ID"])}</td><td>{esc(o["Timestamp_IST"])}</td><td><span class="pill {"pill-g" if str(o["Side"])=="BUY" else "pill-r"}">{esc(o["Side"])}</span></td><td><strong>{esc(o["Symbol"])}</strong></td><td class="num">{int(o["Qty"])}</td><td class="num">{inr(float(o["Price_INR"]))}</td><td class="num">{inr(float(o["Gross_INR"]))}</td><td class="num">{inr(float(o["CNC_Charges_INR"]))}</td><td class="num"><strong>{inr(float(o["Net_INR"]))}</strong></td><td><span class="pill pill-g">{esc(o["Status"])}</span></td><td style="color:var(--aq-muted);font-size:11.5px;">{esc(o["Reason"])}</td></tr>'
                    for _, o in ob_df.iloc[::-1].iterrows()
                ]
                render_html(f'<div class="aq-tbl-wrap" style="margin-top:8px;"><table class="aq-tbl"><thead><tr><th>Order ID</th><th>Timestamp (IST)</th><th>Side</th><th>Symbol</th><th class="num">Qty</th><th class="num">Avg Price</th><th class="num">Gross ₹</th><th class="num">Charges</th><th class="num">Net ₹</th><th>Status</th><th>Order Reason / Basis</th></tr></thead><tbody>{"".join(otrs)}</tbody></table></div>')
        else:
            render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">Option orders appear here once hedged option paper trades are recorded in <code>backtests/option_paper_ledger.csv</code>.</div>')

    # ==================== TAB 4: MONEY (SEPARATE FUNDS ALLOCATION) ====================
    elif p_idx == 4:
        render_html('<div class="aq-card" style="margin-bottom:12px;"><div class="aq-card-hd"><span>Separate Desk Capital &amp; Margin Allocation</span><span class="pill pill-g">STRICT POOL ISOLATION</span></div><div style="font-size:12.2px;color:var(--aq-muted);">Cash Stocks (FPI 150), Hedged Options, ETFs, aur Mutual Funds ke funds bilkul alag track hote hain taaki Option margin kabhi Cash Equity capital ko disturb na kare.</div></div>')

        mc1, mc2, mc3, mc4 = st.columns(4, gap="small")
        with mc1:
            new_stk = st.number_input("Stocks (Cash FPI 150) ₹", min_value=0.0, step=25000.0, value=float(pools["stocks_cash_inr"]), key="inp_stk")
        with mc2:
            new_opt = st.number_input("Options (Hedged Pool) ₹", min_value=0.0, step=25000.0, value=float(pools["options_hedged_inr"]), key="inp_opt")
        with mc3:
            new_etf = st.number_input("ETFs Reserve ₹", min_value=0.0, step=10000.0, value=float(pools["etfs_inr"]), key="inp_etf")
        with mc4:
            new_mf = st.number_input("Mutual Funds ₹", min_value=0.0, step=10000.0, value=float(pools["mutual_funds_inr"]), key="inp_mf")

        st.session_state["aq_pools"] = {
            "stocks_cash_inr": float(new_stk),
            "options_hedged_inr": float(new_opt),
            "etfs_inr": float(new_etf),
            "mutual_funds_inr": float(new_mf),
        }
        tot_alloc = float(new_stk + new_opt + new_etf + new_mf)

        render_html(
            f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(4, minmax(0, 1fr));margin-top:8px;">'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks (Cash) Deployed / Idle</div><div class="aq-kpi-val">{inr(tot_stock)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Pool {inr(new_stk)} · Idle Cash {inr(tot_idle)}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Options Margin Pool</div><div class="aq-kpi-val">{inr(new_opt)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">0% Naked · ₹45k–₹65k / spread lot</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">ETFs + Mutual Funds</div><div class="aq-kpi-val">{inr(new_etf + new_mf)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">ETFs {inr(new_etf)} · MF {inr(new_mf)}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Combined Desk Capital</div><div class="aq-kpi-val pos">{inr(tot_alloc)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Cash Friction Paid: {inr(tot_cost)}</div></div>'
            f'</div>'
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;">'
            '<div class="aq-card"><div class="aq-card-hd"><span>1. Cash Equity CNC Costing</span><span class="pill pill-n">28.22 BPS RT + ₹15.93 DP</span></div>'
            '<div style="font-size:12px;color:var(--aq-muted);line-height:1.7;">Brokerage <strong>₹0</strong> (Discount Broker CNC) · STT <strong>0.10%</strong> Buy+Sell · Stamp <strong>0.015%</strong> Buy · NSE/SEBI/18% GST · Slippage <strong>3 bps/leg</strong> · <strong>₹15.93 CDSL DP</strong> per exited SELL. Year-end <strong>20% STCG</strong>.</div></div>'
            '<div class="aq-card"><div class="aq-card-hd"><span>2. Hedged Options F&amp;O Costing</span><span class="pill pill-n">₹20/LEG + STATUTORY</span></div>'
            '<div style="font-size:12px;color:var(--aq-muted);line-height:1.7;">Brokerage <strong>₹20/leg</strong> (₹80 spread / ₹160 Condor RT if closed early; ₹0 exit brok on OTM expiry) · STT <strong>0.10%</strong> sell premium · NSE Txn <strong>0.03503%</strong> · Stamp <strong>0.003%</strong> buy · 18% GST + spread slippage.</div></div>'
            '</div>'
        )


def main() -> None:
    if not LEDGER_CSV.exists():
        st.error("paper_ledger.csv not found. Commit backtests/*.csv to GitHub first.")
        return

    if "aq_theme" not in st.session_state:
        st.session_state["aq_theme"] = "Apple Dark"

    t = inject_theme_css(st.session_state["aq_theme"])

    c_brand, c_th, c_auto, c_rf = st.columns([2.7, 5.0, 0.85, 0.85], gap="small")
    with c_brand:
        render_html(
            f'<div style="display:flex;align-items:center;gap:11px;padding:2px 0;">'
            f'<div style="width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,{t["green"]},{t["accent"]});display:flex;align-items:center;justify-content:center;color:#fff;font-weight:800;font-size:13.5px;font-family:\'Plus Jakarta Sans\',sans-serif;">AQ</div>'
            f'<div><div style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:17px;font-weight:700;letter-spacing:-0.02em;color:{t["text"]};">Algo Quant Terminal</div>'
            f'<div style="font-size:11px;color:{t["muted"]};">Stocks · Hedged Options · ETFs</div></div>'
            f'</div>'
        )
    with c_th:
        theme_choice = st.radio("Theme", list(THEMES.keys()), horizontal=True, key="aq_theme", label_visibility="collapsed")
    with c_auto:
        auto_live = st.checkbox("Live 60s", value=True)
    with c_rf:
        if st.button("🔄 Refresh", use_container_width=True):
            st.cache_data.clear()

    if auto_live and hasattr(st, "fragment"):
        @st.fragment(run_every=60)
        def _live_frag() -> None:
            render_dashboard_body(theme_choice)

        _live_frag()
    else:
        render_dashboard_body(theme_choice)


if __name__ == "__main__":
    main()
