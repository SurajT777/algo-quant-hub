"""Cloud Read-Only Finance Terminal for Streamlit Community Cloud.

Apple-inspired spatial finance UI: zero spreadsheet gridlines, floating squircle
glass cards, area-gradient performance curve, live 1m intraday NSE quotes,
24-inch widescreen + mobile responsive layout, and 5 seamless light/dark themes.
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


st.set_page_config(
    page_title="Algo Quant Terminal — FPI 150",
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
    """Strip blank lines and indentation so CommonMark never closes HTML/<style> early."""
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
  [data-testid="stToolbar"] {{
    position: absolute !important;
    top: 6px !important;
    right: 14px !important;
    left: auto !important;
    width: auto !important;
    {"background: rgba(23, 28, 39, 0.88) !important; border-radius: 999px !important; padding: 2px 10px !important;" if t["mode"] == "light" else "background: transparent !important;"}
  }}
  [data-testid="stToolbar"] button, [data-testid="stToolbar"] span, [data-testid="stToolbar"] svg {{
    color: #f5f5f7 !important;
    {"fill: #f5f5f7 !important;" if t["mode"] == "light" else ""}
  }}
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
  /* Theme Segmented Capsule */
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
    opacity: 0.72 !important;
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
  div[data-testid="stRadio"] label {{
    white-space: nowrap !important;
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
  /* Force Apple Segmented Tabs to have crisp visible text in BOTH Light and Dark themes */
  .stTabs [data-baseweb="tab-list"] {{
    display: inline-flex !important;
    flex-wrap: wrap !important;
    gap: 5px !important;
    background: {t['surface2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 16px !important;
    padding: 5px !important;
    margin-bottom: 12px !important;
    border-bottom: 1px solid {t['border']} !important;
  }}
  .stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    border-radius: 11px !important;
    padding: 7px 14px !important;
    border: none !important;
    height: auto !important;
  }}
  .stTabs [data-baseweb="tab"],
  .stTabs [data-baseweb="tab"] p,
  .stTabs [data-baseweb="tab"] span {{
    color: {t['muted']} !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 12.5px !important;
  }}
  .stTabs [aria-selected="true"] {{
    background: {t['surface']} !important;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.09) !important;
    border-bottom: none !important;
  }}
  .stTabs [aria-selected="true"],
  .stTabs [aria-selected="true"] p,
  .stTabs [aria-selected="true"] span {{
    color: {t['text']} !important;
  }}
  .stTabs [data-baseweb="tab-highlight"] {{
    display: none !important;
  }}
  /* Floating Glass Cards & Ticker Strip */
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
  .aq-bar-track {{
    height: 8px; background: {t['surface2']}; border-radius: 999px; overflow: hidden;
  }}
  .aq-bar-fill {{ height: 100%; border-radius: 999px; }}
  .aq-watch-row {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 4px; border-bottom: 1px solid {t['row_border']}; font-size: 12.2px; font-variant-numeric: tabular-nums;
  }}
  .aq-watch-row:last-child {{ border-bottom: none; }}
  /* Kill ALL Streamlit Markdown Excel-style vertical cell borders */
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
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody tr:last-child td {{
    border-bottom: none !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody tr:hover td {{
    background: {t['hover']} !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl th.num,
  [data-testid="stMarkdownContainer"] table.aq-tbl td.num {{
    text-align: right !important;
  }}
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


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_market(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    """Fetch 15mo daily closes (EMA200 + Prev Close) + 2d 1m intraday overlay."""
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


def render_dashboard_body(theme_choice: str) -> None:
    theme = THEMES.get(theme_choice, THEMES["Apple Dark"])

    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    ledger_df = pd.read_csv(LEDGER_CSV)
    open_df = ledger_df[ledger_df["Status"] == "OPEN"].copy()
    ob_df = pd.read_csv(ORDER_BOOK_CSV) if ORDER_BOOK_CSV.exists() else pd.DataFrame()
    sig_df = pd.read_csv(SIGNAL_CSV) if SIGNAL_CSV.exists() else pd.DataFrame()
    sec_df = pd.read_csv(SECTOR_CSV) if SECTOR_CSV.exists() else pd.DataFrame()
    hist_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else pd.DataFrame()
    nav_df = pd.read_csv(NAV_CSV) if NAV_CSV.exists() else pd.DataFrame()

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
    start_cap = float(meta.get("starting_capital", 200000.0))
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
    nav_pnl = nav - start_cap
    port_ret = ((nav / start_cap) - 1.0) * 100.0
    alpha = port_ret - nifty_ret
    regime = "RISK-ON" if nifty_now > nifty_e200 else "RISK-OFF"

    brent_cls = "pill-r" if (not math.isnan(brent_now) and brent_now > 95) else "pill-g"
    vix_cls = "pill-a" if (not math.isnan(vix_now) and vix_now > 18) else "pill-g"
    brent_txt = f"${brent_now:.2f}" if not math.isnan(brent_now) else "--"
    vix_txt = f"{vix_now:.2f}" if not math.isnan(vix_now) else "--"
    day_nav_pct = (tot_day_pnl / max(1.0, nav - tot_day_pnl)) * 100.0

    render_html(
        f'<div class="aq-ticker">'
        f'<span class="aq-chip">FEED: <strong>{esc(feed_note)}</strong> · <span class="pill {"pill-g" if regime == "RISK-ON" else "pill-r"}">NIFTY {regime}</span></span>'
        f'<span class="aq-chip">NIFTY 50: <strong>{nifty_now:,.2f}</strong> <span class="{"pos" if nifty_day_pct>=0 else "neg"}">Day {sgn_pct(nifty_day_pct)}</span></span>'
        f'<span class="aq-chip">Today\'s MTM: <span class="{"pos" if tot_day_pnl>=0 else "neg"}">{tot_day_pnl:+,.2f} ({sgn_pct(day_nav_pct)})</span></span>'
        f'<span class="aq-chip">Brent Crude: <strong>{brent_txt}</strong> <span class="pill {brent_cls}">{"RISK" if brent_cls=="pill-r" else "SAFE"}</span></span>'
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

    pnl_cls = "pos" if nav_pnl >= 0 else "neg"
    alp_cls = "pos" if alpha >= 0 else "neg"
    render_html(
        f'<div class="aq-kpi-grid">'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Portfolio NAV (₹2L Base)</div><div class="aq-kpi-val">{inr(nav)}</div><div class="aq-kpi-sub {pnl_cls}">{nav_pnl:+,.2f} ({sgn_pct(port_ret)})</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Portfolio Alpha vs NIFTY</div><div class="aq-kpi-val {alp_cls}">{sgn_pct(alpha)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">NIFTY {sgn_pct(nifty_ret)} since {esc(last_rebal)}</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Deployed Equity</div><div class="aq-kpi-val">{inr(tot_stock)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Idle Cash: {inr(tot_idle)}</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">CNC Friction Paid</div><div class="aq-kpi-val">{inr(tot_cost)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">28.2 bps Round-Trip NSE CNC</div></div>'
        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Active Positions</div><div class="aq-kpi-val">{len(holdings)} / 8</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Max 2 / Leading Sector</div></div>'
        f'</div>'
    )

    # Overview Charts Row: Apple Equity Curve + Allocation Bars side-by-side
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
        f'<div class="aq-card"><div class="aq-card-hd"><span>Portfolio vs NIFTY 50 Curve</span><span style="font-size:11.5px;color:var(--aq-muted);"><span style="color:var(--aq-green);">● Portfolio %</span> &nbsp; -- NIFTY 50 %</span></div>{svg}</div>'
        f'<div class="aq-card"><div class="aq-card-hd"><span>Position Allocation &amp; Return</span><span class="pill pill-n">LIVE MTM</span></div>{"".join(bar_rows)}</div>'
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
        else:
            watch_rows_html.append("<div style='color:var(--aq-muted);font-size:12px;'>No watchlist data.</div>")

        render_html(
            f'<div class="aq-card">'
            f'<div class="aq-card-hd"><span>FPI 150 Watchlist</span><span class="pill pill-n">TOP 12</span></div>'
            f'{"".join(watch_rows_html)}'
            f'</div>'
        )

    with col_main:
        nav_options = [
            f"Positions ({len(holdings)})",
            f"Orders ({len(ob_df)})",
            f"Closed Position ({len(hist_df)})",
            "Funds",
            f"Sectors ({len(sec_df)})",
            "Strategy Rules",
            "Option Desk (0% Naked)",
        ]
        if "aq_nav_idx" not in st.session_state:
            st.session_state["aq_nav_idx"] = 0
        sel_label = st.radio(
            "Section",
            nav_options,
            index=st.session_state["aq_nav_idx"],
            horizontal=True,
            key="aq_nav_pill",
            label_visibility="collapsed",
        )
        sel_idx = nav_options.index(sel_label)
        st.session_state["aq_nav_idx"] = sel_idx

        if sel_idx == 0:
            if not holdings:
                render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;">There are no open positions in your paper trading account yet.</div>')
            else:
                trs = []
                for h in holdings:
                    p_badge = "pill-g" if h["PnL"] >= 0 else "pill-r"
                    d_cls = "pos" if h["Day_Pct"] >= 0 else "neg"
                    e_cls = "pos" if h["Dist_E200"] >= 0 else "neg"
                    hp_cls = "pill-g" if h["Health"] == "HEALTHY" else ("pill-a" if h["Health"] == "WATCH" else "pill-r")
                    trs.append(
                        f'<tr>'
                        f'<td><strong>{esc(h["Symbol"])}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(h["Industry"])}</div></td>'
                        f'<td>NSE</td>'
                        f'<td><span class="pill pill-g">BUY</span></td>'
                        f'<td><span class="pill pill-n">CNC</span></td>'
                        f'<td class="num"><strong>{h["Qty"]}</strong></td>'
                        f'<td class="num">{inr(h["Entry"])}</td>'
                        f'<td class="num"><strong>{inr(h["LTP"])}</strong></td>'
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

        elif sel_idx == 1:
            if ob_df.empty:
                render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;">No orders logged yet.</div>')
            else:
                otrs = []
                for _, o in ob_df.iloc[::-1].iterrows():
                    sc = "pill-g" if str(o["Side"]) == "BUY" else "pill-r"
                    otrs.append(
                        f'<tr>'
                        f'<td style="color:var(--aq-muted);">{esc(o["Order_ID"])}</td>'
                        f'<td>{esc(o["Timestamp_IST"])}</td>'
                        f'<td><span class="pill {sc}">{esc(o["Side"])}</span></td>'
                        f'<td><strong>{esc(o["Symbol"])}</strong></td>'
                        f'<td class="num">{int(o["Qty"])}</td>'
                        f'<td class="num">{inr(float(o["Price_INR"]))}</td>'
                        f'<td class="num">{inr(float(o["Gross_INR"]))}</td>'
                        f'<td class="num">{inr(float(o["CNC_Charges_INR"]))}</td>'
                        f'<td class="num"><strong>{inr(float(o["Net_INR"]))}</strong></td>'
                        f'<td><span class="pill pill-g">{esc(o["Status"])}</span></td>'
                        f'<td style="color:var(--aq-muted);font-size:11.5px;">{esc(o["Reason"])}</td>'
                        f'</tr>'
                    )
                render_html(
                    f'<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
                    f'<th>Order ID</th><th>Timestamp (IST)</th><th>Side</th><th>Symbol</th><th class="num">Qty</th>'
                    f'<th class="num">Avg Price</th><th class="num">Gross ₹</th><th class="num">Charges</th>'
                    f'<th class="num">Net ₹</th><th>Status</th><th>Order Reason / Basis</th>'
                    f'</tr></thead><tbody>{"".join(otrs)}</tbody></table></div>'
                )

        elif sel_idx == 2:
            if hist_df.empty:
                render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;">No closed positions yet. Month-End square-offs appear here with Realized PnL &amp; Exit Reason.</div>')
            else:
                htrs = []
                for _, t in hist_df.iterrows():
                    rp = float(t["Realized_PnL_INR"])
                    rn = float(t["Net_Ret_Pct"])
                    rb = "pill-g" if rp >= 0 else "pill-r"
                    htrs.append(
                        f'<tr>'
                        f'<td><strong>{esc(t["Symbol"])}</strong></td><td>{esc(t["Industry"])}</td>'
                        f'<td>{esc(str(t["Entry_Date"])[:10])}</td><td>{esc(str(t["Exit_Date"])[:10])}</td>'
                        f'<td class="num">{int(t["Qty"])}</td><td class="num">{inr(float(t["Entry_Price"]))}</td><td class="num">{inr(float(t["Exit_Price"]))}</td>'
                        f'<td class="num">{inr(float(t["Total_Charges_INR"]))}</td>'
                        f'<td class="num"><span class="pill {rb}">{rp:+,.2f} ({sgn_pct(rn)})</span></td>'
                        f'<td style="color:var(--aq-muted);font-size:11.5px;">{esc(t.get("Exit_Reason", ""))}</td>'
                        f'</tr>'
                    )
                render_html(
                    f'<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
                    f'<th>Symbol</th><th>Industry</th><th>Entry</th><th>Exit</th><th class="num">Qty</th>'
                    f'<th class="num">Entry ₹</th><th class="num">Exit ₹</th><th class="num">Charges</th>'
                    f'<th class="num">Realized PnL</th><th>Exit Reason</th>'
                    f'</tr></thead><tbody>{"".join(htrs)}</tbody></table></div>'
                )

        elif sel_idx == 3:
            realized = float(hist_df["Realized_PnL_INR"].sum()) if not hist_df.empty and "Realized_PnL_INR" in hist_df.columns else 0.0
            tot_pnl = realized + nav_pnl
            render_html(
                f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(4, minmax(0, 1fr));">'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Starting Paper Capital</div><div class="aq-kpi-val">{inr(start_cap)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">8 Slots × ₹25,000</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Used Margin (CNC)</div><div class="aq-kpi-val">{inr(tot_stock)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">1.0x Delivery Equity</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Available / Idle Cash</div><div class="aq-kpi-val pos">{inr(tot_idle)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Whole-share residue</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Total PnL (Unr + Real)</div><div class="aq-kpi-val {"pos" if tot_pnl>=0 else "neg"}">{tot_pnl:+,.2f}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Charges: {inr(tot_cost)}</div></div>'
                f'</div>'
                '<div class="aq-card" style="margin-top:4px;">'
                '<div class="aq-card-hd"><span>Indian Discount Broker CNC Costing Model</span><span class="pill pill-n">28.22 BPS RT + ₹15.93 DP</span></div>'
                '<div style="font-size:12.2px;color:var(--aq-muted);line-height:1.7;">'
                '<strong style="color:var(--aq-text);">Per-Order Charges Applied:</strong> Brokerage <strong>₹0</strong> (Standard Discount Broker Delivery) · '
                'STT <strong>0.10%</strong> Buy + <strong>0.10%</strong> Sell · Stamp Duty <strong>0.015%</strong> Buy · '
                'NSE Txn <strong>0.00297%</strong> + SEBI <strong>0.0001%</strong> + <strong>18% GST</strong> · '
                'Spread/Slippage <strong>3 bps/leg</strong> (6 bps RT) · '
                'CDSL DP Charge <strong style="color:var(--aq-text);">₹15.93 per SELL</strong> (₹13.50 + 18% GST). '
                'Year-end <strong>20% STCG tax</strong> realized profit par alag se calculate hota hai.'
                '</div></div>'
            )

        elif sel_idx == 4:
            if sec_df.empty:
                render_html('<div class="aq-card" style="color:var(--aq-muted);">No sector heatmap data.</div>')
            else:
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
                render_html(f'<div class="aq-sec-grid">{"".join(scards)}</div>')

        elif sel_idx == 5:
            render_html(
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;">'
                '<div class="aq-card"><div class="aq-card-hd"><span>1. Stock Selection Basis (Why We Buy)</span><span class="pill pill-g">ENTRY RULE</span></div>'
                '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                '<li><strong style="color:var(--aq-text);">Smart Money Universe:</strong> Sirf <strong>NIFTY INDIA FPI 150</strong> (148 stocks) + &ge; 252 trading days listing age.</li>'
                '<li><strong style="color:var(--aq-text);">Market Regime:</strong> <strong>NIFTY 50 &gt; EMA(200)</strong> hona zaroori hai, warna 100% Cash.</li>'
                '<li><strong style="color:var(--aq-text);">Leading Sector Gate:</strong> NSE Industry apne <strong>Sector EMA(200)</strong> se upar ho aur 20D/60D NIFTY se tez ho.</li>'
                '<li><strong style="color:var(--aq-text);">Ranking Score:</strong> <code>126D Return / 63D Volatility</code> (sirf Close &gt; EMA200 &amp; +126D Return).</li>'
                '<li><strong style="color:var(--aq-text);">Diversification:</strong> Top-8 picks, Max 2/sector, ₹25,000 slot whole NSE shares.</li></ul></div>'
                '<div class="aq-card"><div class="aq-card-hd"><span>2. Square-Off &amp; Friction Rules</span><span class="pill pill-a">EXIT RULE</span></div>'
                '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                '<li><strong style="color:var(--aq-text);">Rebalance Timing:</strong> NSE Calendar Month-End (3:45 PM+ IST CAS close) &rarr; next Open execution.</li>'
                '<li><strong style="color:var(--aq-text);">Hold Winners:</strong> Continuing Top-8 stocks hold rehte hain (zero extra brokerage churn).</li>'
                '<li><strong style="color:var(--aq-text);">Square-Off:</strong> Top-8 ya Leading Sector se girne par <code>SELL</code>, ya NIFTY &le; EMA200 par 100% Cash.</li>'
                '<li><strong style="color:var(--aq-text);">Discount Broker Costing:</strong> <strong>₹0 Brokerage</strong> (CNC) + <strong>0.10% STT</strong> (Buy &amp; Sell) + <strong>0.015% Stamp</strong> (Buy) + NSE/SEBI/18% GST + <strong>3 bps/leg slippage</strong> (<strong>28.22 bps RT</strong>) + <strong>₹15.93 CDSL DP</strong> per exited SELL (~₹86.50 total / ~34.6 bps on ₹25k).</li>'
                '<li><strong style="color:var(--aq-text);">Tax &amp; 5Y Proof:</strong> Year-end <strong>20% STCG</strong>; verified 5Y post-tax <strong>+34.88% CAGR</strong>, MaxDD <strong>-14.70%</strong>, Sharpe <strong>1.70</strong>.</li></ul></div>'
                '</div>'
            )

        elif sel_idx == 6:
            oc1, oc2, _ = st.columns([2.2, 1.3, 3.0], gap="small")
            opt_choices = list(FALLBACK_INDEX_LOTS.keys()) + POPULAR_STOCK_OPTIONS
            with oc1:
                opt_sym = st.selectbox("Underlying (Live NSE Lot Size)", opt_choices, index=0, key="aq_opt_sym")
            with oc2:
                opt_dte = st.selectbox("DTE (Days)", [3, 5, 7, 14], index=1, key="aq_opt_dte")

            @st.cache_data(ttl=60, show_spinner=False)
            def _cached_opt_plan(sym: str, dte_val: int) -> dict:
                return build_hedged_option_plan(sym, dte=dte_val)

            op = _cached_opt_plan(opt_sym, int(opt_dte))
            ind = op["indicators"]
            oi = op["oi_walls"]
            au = op["audit_6y"]
            reg_pill = "pill-g" if "BULLISH" in op["regime"] else ("pill-r" if "BEARISH" in op["regime"] else ("pill-a" if "SIDEWAYS" in op["regime"] else "pill-r"))
            settle_pill = "pill-g" if op["is_index"] else "pill-a"

            render_html(
                f'<div class="aq-ticker" style="margin-top:4px;">'
                f'<span class="aq-chip"><strong>{esc(op["symbol"])}</strong> Spot: <strong>{inr(op["spot"])}</strong> · VIX <strong>{op["vix"]:.2f}</strong></span>'
                f'<span class="aq-chip">Live Lot Size: <strong>{op["lot_size"]}</strong> · <span class="pill {settle_pill}">{esc(op["settlement"])}</span></span>'
                f'<span class="aq-chip">Regime: <span class="pill {reg_pill}">{esc(op["regime"])}</span></span>'
                f'<span class="aq-chip">Strategy: <strong>{esc(op["strategy"])}</strong> · <span class="pill pill-g">0% NAKED BAN</span></span>'
                f'</div>'
                f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(5, minmax(0, 1fr));">'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Est. Net Credit ({op["dte"]}D)</div><div class="aq-kpi-val pos">{inr(op["net_credit_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">{op["net_credit_pts"]:.2f} pts × {op["lot_size"]} qty</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Hard Max Loss Cap</div><div class="aq-kpi-val neg">{inr(op["max_loss_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Defined-risk OTM Wings</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stop-Loss Rule (1.6x)</div><div class="aq-kpi-val">{inr(op["sl_trigger_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Cut loser; let winners expire</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">Est. Margin &amp; Entry Fees</div><div class="aq-kpi-val">{inr(op["est_margin_inr"])}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">NSE ₹20/leg Fees: {inr(op["entry_costs_inr"])}</div></div>'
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
                render_html('<div class="aq-alert"><span>🛑 <strong>High VIX Chaos Gate Active (VIX >= 22):</strong> Option selling paused — Stay in Cash.</span></div>')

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
            f'<div><div style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:17px;font-weight:700;letter-spacing:-0.02em;color:{t["text"]};">Algo Quant Terminal · FPI 150</div>'
            f'<div style="font-size:11px;color:{t["muted"]};">Smart Money Portfolio Desk</div></div>'
            f'</div>'
        )
    with c_th:
        theme_choice = st.radio(
            "Theme",
            list(THEMES.keys()),
            horizontal=True,
            key="aq_theme",
            label_visibility="collapsed",
        )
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
