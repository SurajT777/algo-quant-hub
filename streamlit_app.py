"""Cloud Finance Terminal — Strictly Isolated Stocks (Cash) & Options (0% Naked).

Navigation:
- Primary Tabs: Home | Portfolio | Positions | Orders | Money
- Asset Classes: ONLY Stocks (Cash FPI 150) & Options (0% Naked Hedged)
- Strict Capital & Ledger Separation: Stocks Pool (₹2L) & Options Pool (₹4L)
"""

from concurrent.futures import ThreadPoolExecutor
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

# Guard against Streamlit Cloud warm hot-reload ImportError when submodule files get new symbols
import importlib as _importlib
for _bt_mod in (
    "backtests.cloud_state",
    "backtests.nse_calendar",
    "backtests.swing_momentum_5y_audit",
    "backtests.paper_tracker",
    "backtests.angel_connector",
    "backtests.option_desk",
    "backtests.apex_fusion",
    "backtests.institutional_suite",
    "backtests.jarvis_brain",
):
    if _bt_mod in sys.modules:
        try:
            _importlib.reload(sys.modules[_bt_mod])
        except Exception:
            sys.modules.pop(_bt_mod, None)

from backtests.angel_connector import (
    fetch_angel_nse_quotes,
    fetch_angel_option_chain_safe,
    fetch_angel_option_greeks,
    is_angel_configured,
    is_telegram_configured,
    prepare_angel_cnc_orders,
    send_telegram_alert,
)
from backtests.apex_fusion import (
    analyze_option_chain_pulse,
    compute_market_compass_and_spectrum,
    compute_smc_confirmation,
    compute_stock_valuation_guard,
    run_auto_immune_audit,
    run_option_time_machine,
    scan_holdings_uoa_radar,
)
from backtests.cloud_state import get_runtime_secrets, is_github_sync_configured, save_repo_file
from backtests.institutional_suite import (
    analyze_portfolio_tax_lots,
    apply_manual_client_trade,
    build_client_audit_html,
    build_client_basket_report_html,
    build_multi_client_split_tickets,
    build_option_payoff_svg,
    compute_calls_and_average_sim,
    compute_daily_shock_metrics,
    compute_holdings_correlation_and_events,
    compute_liquid_cash_overlay,
    compute_live_risk_scorecard,
    compute_macro_tail_hedge,
    create_manual_client,
    delete_client_basket_record,
    evaluate_all_clients_and_diffs,
    evaluate_midmonth_stock_alerts,
    execute_midmonth_stock_action,
    fetch_market_wire_news,
    fetch_stock_news_alerts,
    format_clients_update_telegram,
    get_capital_basket_rules,
    load_client_baskets,
    load_daily_news_log,
    load_stress_benchmarks,
    load_tax_charges_config,
    record_client_cashflow,
    save_client_basket_record,
    save_tax_charges_config,
    simulate_client_capital,
)
from backtests.jarvis_brain import ask_jarvis, get_jarvis_capabilities
from backtests.nse_calendar import assess_option_event_risk, assess_stock_corporate_events, ist_now, is_nse_trading_day, last_trading_day_as_of_now, next_month_rebalance_info
from backtests.option_desk import (
    FALLBACK_INDEX_LOTS,
    POPULAR_STOCK_OPTIONS,
    build_hedged_option_plan,
    close_option_paper_trade,
    evaluate_open_option_positions,
    execute_option_paper_trade,
    prepare_angel_option_orders,
)
from backtests.paper_tracker import preview_rebalance, rebalance_portfolio, refresh_fpi150_live_signals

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
    initial_sidebar_state="expanded",
)

THEMES = {
    "Obsidian Dark": {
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
    "Clean Light": {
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
    "Slate Dark": {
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
    "Frost Light": {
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


def pill_selector(label: str, options: list[str], key: str, default_idx: int = 0) -> str:
    if hasattr(st, "pills"):
        sel = st.pills(label, options, default=options[default_idx], key=key, label_visibility="collapsed")
        return sel if sel in options else options[default_idx]
    return st.radio(label, options, index=default_idx, horizontal=True, key=key, label_visibility="collapsed")


def inject_theme_css(theme_name: str) -> dict[str, str]:
    t = THEMES.get(theme_name, THEMES["Obsidian Dark"])
    toolbar_rule = (
        f"[data-testid='stToolbar'] {{ position: absolute !important; top: 2px !important; right: 10px !important; left: auto !important; width: auto !important; background: transparent !important; border: none !important; box-shadow: none !important; transform: scale(0.84); transform-origin: top right; }} "
        f"[data-testid='stToolbar'] button, [data-testid='stToolbar'] span, [data-testid='stToolbar'] svg {{ color: {t['muted']} !important; fill: {t['muted']} !important; }}"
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
  [data-testid="stDecoration"] {{
    display: none !important;
  }}
  [data-testid="stHeader"] {{
    position: absolute !important;
    top: 0 !important;
    background: transparent !important;
    height: 2.5rem !important;
    pointer-events: none !important;
  }}
  [data-testid="stToolbar"] {{
    pointer-events: auto !important;
  }}
  {toolbar_rule}
  .block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 100% !important;
    width: 100% !important;
    overflow-x: hidden !important;
    box-sizing: border-box !important;
    padding: 2.35rem 1.25rem 1.45rem !important;
    margin: 0 auto !important;
  }}
  [data-testid="stSidebar"] {{
    background: {t['surface']} !important;
    border-right: 1px solid {t['border']} !important;
    color: {t['text']} !important;
  }}
  [data-testid="stSidebarHeader"] {{
    padding: 0.35rem 0.75rem 0.05rem !important;
    min-height: 1.7rem !important;
    height: auto !important;
    margin-bottom: 0 !important;
  }}
  [data-testid="stSidebarLogo"], [data-testid="stLogoSpacer"] {{
    display: none !important;
  }}
  [data-testid="stSidebar"] > div:first-child,
  [data-testid="stSidebarContent"],
  [data-testid="stSidebarUserContent"] {{
    padding: 0.15rem 0.78rem 1.2rem !important;
  }}
  [data-testid="stSidebarCollapseButton"] svg,
  [data-testid="collapsedControl"] svg {{
    color: {t['text']} !important;
    fill: {t['text']} !important;
  }}
  [data-testid="stVerticalBlock"] {{
    gap: 0.54rem !important;
  }}
  @media (max-width: 768px) {{
    .block-container, [data-testid="stMainBlockContainer"] {{
      padding: 2.75rem 0.65rem 1.2rem !important;
    }}
  }}
  /* Native Streamlit Pills Styling (Zero Radio Dots) */
  [data-testid="stButtonGroup"] button {{
    background: {t['surface2']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    padding: 5px 13px !important;
  }}
  [data-testid="stButtonGroup"] button p {{
    color: {t['text']} !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }}
  [data-testid="stButtonGroup"] button[aria-checked="true"],
  [data-testid="stButtonGroup"] button[aria-pressed="true"],
  [data-testid="stButtonGroup"] button[kind="pillsActive"] {{
    background: {t['accent']} !important;
    border-color: {t['accent']} !important;
    color: #ffffff !important;
    box-shadow: 0 3px 10px rgba(0, 113, 227, 0.28) !important;
  }}
  [data-testid="stButtonGroup"] button[aria-checked="true"] p,
  [data-testid="stButtonGroup"] button[aria-pressed="true"] p,
  [data-testid="stButtonGroup"] button[kind="pillsActive"] p {{
    color: #ffffff !important;
  }}
  /* Fallback Radio styling if older Streamlit */
  div[data-testid="stRadio"] label > div:not(:has(p)):not(:has(span)),
  div[data-testid="stRadio"] label input[type="radio"] {{
    display: none !important;
    width: 0 !important;
    height: 0 !important;
  }}
  /* Selectbox & Popover Light/Dark Contrast Fix */
  [data-testid="stSelectbox"] > div > div {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    border-radius: 12px !important;
    box-shadow: {t['shadow']} !important;
  }}
  [data-testid="stSelectbox"] > div > div * {{
    color: {t['text']} !important;
  }}
  [data-testid="stSelectbox"] svg {{
    fill: {t['text']} !important;
  }}
  [data-baseweb="popover"], ul[role="listbox"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
  }}
  li[role="option"] {{
    background: {t['surface']} !important;
    color: {t['text']} !important;
  }}
  li[role="option"]:hover {{
    background: {t['hover']} !important;
  }}
  [data-testid="stSelectbox"] label p,
  [data-testid="stNumberInput"] label p,
  [data-testid="stTextInput"] label p {{
    color: {t['muted']} !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }}
  [data-testid="stNumberInput"] input,
  [data-testid="stTextInput"] input {{
    background: {t['surface']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
  }}
  [data-testid="stTextInput"] > div > div,
  [data-testid="stNumberInput"] > div > div {{
    background: {t['surface']} !important;
    border-color: {t['border']} !important;
    border-radius: 10px !important;
  }}
  [data-testid="stNumberInput"] input::placeholder,
  [data-testid="stTextInput"] input::placeholder {{
    color: {t['muted']} !important;
    opacity: 0.9 !important;
  }}
  [data-testid="stExpander"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 14px !important;
  }}
  [data-testid="stExpander"] summary,
  [data-testid="stExpander"] details > summary {{
    background: {t['surface2']} !important;
    color: {t['text']} !important;
    border-radius: 12px !important;
  }}
  [data-testid="stExpander"] summary p,
  [data-testid="stExpander"] summary span,
  [data-testid="stExpander"] summary svg {{
    color: {t['text']} !important;
    fill: {t['text']} !important;
    font-weight: 600 !important;
  }}
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) {{
    display: flex !important;
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 12px !important;
    width: 100% !important;
  }}
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) > [data-testid="stColumn"]:nth-child(1) {{
    flex: 1 1 240px !important;
    width: auto !important;
    min-width: 240px !important;
  }}
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) > [data-testid="stColumn"]:nth-child(2),
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) > [data-testid="stColumn"]:nth-child(3),
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) > [data-testid="stColumn"]:nth-child(4) {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
  }}
  [data-testid="stHorizontalBlock"]:has(#aq-brand-hdr) [data-testid="stButton"] > button {{
    min-width: 106px !important;
    white-space: nowrap !important;
  }}
  .aq-news-tape {{
    display: flex; align-items: center; gap: 12px; overflow: hidden;
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 14px;
    padding: 9px 14px; margin: -2px 0 11px; box-shadow: {t['shadow']};
    contain: layout paint;
  }}
  .aq-tape-badge {{
    flex-shrink: 0; font-size: 11px; font-weight: 800; letter-spacing: 0.04em;
    padding: 4px 11px; border-radius: 999px; background: {t['accent']}; color: #fff;
  }}
  .aq-tape-viewport {{
    overflow: hidden; flex: 1 1 auto; min-width: 0;
  }}
  .aq-tape-track {{
    display: flex; width: max-content; gap: 42px;
    animation: aqTapeMove 190s linear infinite;
    will-change: transform;
    transform: translate3d(0, 0, 0);
    backface-visibility: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  .aq-news-tape:hover .aq-tape-track {{ animation-play-state: paused; }}
  .aq-tape-item {{
    white-space: nowrap; font-size: 13.5px; font-weight: 700; line-height: 1.45;
    color: {t['text']} !important; text-decoration: none !important; letter-spacing: -0.005em;
    display: inline-flex; align-items: center; gap: 7px;
  }}
  .aq-tape-imp {{
    font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: {t['surface2']}; border: 1px solid {t['border']}; color: {t['text']};
  }}
  .aq-tape-src {{ color: {t['muted']}; font-weight: 600; font-size: 11.5px; }}
  @keyframes aqTapeMove {{ 0% {{ transform: translate3d(0, 0, 0); }} 100% {{ transform: translate3d(-50%, 0, 0); }} }}
  [data-testid="stNumberInput"] button {{
    background: {t['surface2']} !important;
    color: {t['text']} !important;
    border-color: {t['border']} !important;
  }}
  [data-testid="stButton"] > button,
  [data-testid="stDownloadButton"] > button {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 12.5px !important;
    padding: 0.42rem 0.95rem !important;
    box-shadow: {t['shadow']} !important;
  }}
  [data-testid="stButton"] > button p,
  [data-testid="stButton"] > button span,
  [data-testid="stDownloadButton"] > button p,
  [data-testid="stDownloadButton"] > button span,
  [data-testid="stDownloadButton"] > button svg {{
    color: {t['text']} !important;
    fill: {t['text']} !important;
  }}
  [data-testid="stButton"] > button:hover,
  [data-testid="stDownloadButton"] > button:hover {{
    border-color: {t['accent']} !important;
  }}
  [data-testid="stMarkdownContainer"] code,
  [data-testid="stCaptionContainer"] code {{
    background: {t['surface2']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-size: 11px !important;
    white-space: nowrap !important;
    display: inline-block !important;
  }}
  [data-testid="stCaptionContainer"],
  [data-testid="stCaptionContainer"] p {{
    color: {t['muted']} !important;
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
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px;
  }}
  @media (max-width: 1100px) {{ .aq-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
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
    box-sizing: border-box; max-width: 100%; overflow: hidden;
  }}
  .aq-card-hd {{
    font-family: 'Plus Jakarta Sans', sans-serif; font-size: 13.5px; font-weight: 700; color: {t['text']};
    margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  }}
  .aq-charts-row {{
    display: grid; grid-template-columns: 1.42fr 1fr; gap: 14px; margin-bottom: 14px; align-items: stretch;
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
    font-size: 12px !important; font-variant-numeric: tabular-nums; color: {t['text']} !important;
    margin: 0 !important; background: transparent !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl tr,
  [data-testid="stMarkdownContainer"] table.aq-tbl thead,
  [data-testid="stMarkdownContainer"] table.aq-tbl tbody {{
    border: none !important; background: transparent !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl th {{
    text-align: left !important; padding: 9px 7px !important; font-size: 10.5px !important; font-weight: 600 !important;
    color: {t['muted']} !important; text-transform: uppercase; letter-spacing: 0.04em;
    border: none !important; border-bottom: 1px solid {t['border']} !important;
    background: transparent !important; white-space: nowrap !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl td {{
    padding: 10px 7px !important; border: none !important;
    border-bottom: 1px solid {t['row_border']} !important;
    background: transparent !important; white-space: nowrap !important; color: {t['text']} !important;
  }}
  [data-testid="stMarkdownContainer"] table.aq-tbl th.aq-wrap,
  [data-testid="stMarkdownContainer"] table.aq-tbl td.aq-wrap {{
    white-space: normal !important; min-width: 180px; max-width: 340px; line-height: 1.35;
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
  [data-testid="stChatMessage"] {{
    background: {t['surface']} !important; border: 1px solid {t['border']} !important;
    border-radius: 16px !important; padding: 12px 15px !important; box-shadow: {t['shadow']} !important;
    color: {t['text']} !important; margin-bottom: 8px !important;
  }}
  [data-testid="stChatMessage"] *, [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {{
    color: {t['text']} !important;
  }}
  [data-testid="stBottom"],
  [data-testid="stBottom"] > div,
  [data-testid="stBottomBlockContainer"] {{
    background: {t['bg']} !important;
    border-top: 1px solid {t['border']} !important;
  }}
  [data-testid="stChatInput"],
  [data-testid="stChatInput"] > div {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 16px !important;
  }}
  [data-testid="stChatInput"] textarea {{
    background: {t['surface']} !important;
    color: {t['text']} !important;
    caret-color: {t['accent']} !important;
  }}
  [data-testid="stChatInput"] textarea::placeholder {{
    color: {t['muted']} !important;
    opacity: 0.92 !important;
  }}
  [data-testid="stChatInputSubmitButton"],
  [data-testid="stChatInputSubmitButton"] svg {{
    color: {t['accent']} !important;
    fill: {t['accent']} !important;
  }}
</style>
"""
    render_html(css)
    return t


def load_funds_pools() -> dict[str, float]:
    defaults = {"stocks_cash_inr": 200000.0, "options_hedged_inr": 400000.0}
    if FUNDS_JSON.exists():
        try:
            raw = json.loads(FUNDS_JSON.read_text(encoding="utf-8"))
            defaults = {k: float(raw.get(k, defaults[k])) for k in defaults}
        except Exception:
            pass
    if "aq_pools" not in st.session_state:
        st.session_state["aq_pools"] = defaults
    return st.session_state["aq_pools"]


def _is_nse_live_now() -> bool:
    """True only during Mon-Fri NSE live trading hours (09:05-15:45 IST)."""
    now = ist_now()
    if not is_nse_trading_day(now.date()):
        return False
    hm = (now.hour, now.minute)
    return (9, 5) <= hm <= (15, 45)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_daily_baselines(all_syms: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float]], str]:
    """Fetch 15mo daily closes & EMA200 only once/hour instead of every 60s refresh."""
    tickers = [s if (s.startswith("^") or "=" in s) else f"{s}.NS" for s in all_syms]
    raw_d = yf.download(tickers, period="15mo", interval="1d", progress=False, auto_adjust=True)["Close"]
    if isinstance(raw_d, pd.Series):
        raw_d = raw_d.to_frame(name=tickers[0])
    raw_d.index = pd.to_datetime(raw_d.index).tz_localize(None)
    nifty_d = raw_d["^NSEI"].dropna()
    as_of_d = nifty_d.index[-1]
    as_of = as_of_d.strftime("%Y-%m-%d")

    base: dict[str, tuple[str, float, float, float]] = {}
    for sym in all_syms:
        col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
        if col not in raw_d.columns or raw_d[col].dropna().empty:
            base[sym] = (as_of, float("nan"), float("nan"), float("nan"))
            continue
        ser = raw_d[col].dropna()
        ltp = float(ser.iloc[-1])
        prev_c = float(ser.iloc[-2]) if len(ser) >= 2 else ltp
        ema200 = float(ser.ewm(span=200, adjust=False).mean().iloc[-1])
        base[sym] = (ser.index[-1].strftime("%Y-%m-%d"), ltp, prev_c, ema200)
    return base, as_of


def _build_live_quotes(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    all_syms = tuple(dict.fromkeys(list(symbols) + ["^NSEI", "BZ=F", "^INDIAVIX"]))
    base_map, as_of = cached_daily_baselines(all_syms)
    feed_note = f"EOD {as_of}"

    # Skip 1m Yahoo download cleanly for commodities (`BZ=F` lacks 1m) and during midnight/weekend off-hours
    live_tickers = [s if s.startswith("^") else f"{s}.NS" for s in all_syms if "=" not in s]
    raw_1m = pd.DataFrame()
    try:
        dl_1m = yf.download(live_tickers, period="2d", interval="1m", progress=False, auto_adjust=True)["Close"]
        raw_1m = dl_1m.to_frame(name=live_tickers[0]) if isinstance(dl_1m, pd.Series) else dl_1m
        if not raw_1m.empty:
            raw_1m.index = pd.to_datetime(raw_1m.index).tz_localize(None)
    except Exception:
        raw_1m = pd.DataFrame()

    if not raw_1m.empty and "^NSEI" in raw_1m.columns and not raw_1m["^NSEI"].dropna().empty:
        last_1m_ts = raw_1m["^NSEI"].dropna().index[-1]
        if last_1m_ts.strftime("%Y-%m-%d") >= as_of:
            as_of = last_1m_ts.strftime("%Y-%m-%d")
            feed_note = f"Live {last_1m_ts.strftime('%d-%b %H:%M')}"

    out: dict[str, tuple[str, float, float, float, float]] = {}
    for sym in all_syms:
        b_dt, b_ltp, b_prev, ema200 = base_map[sym]
        ltp, prev_close = b_ltp, b_prev
        col = sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS"
        if not raw_1m.empty and col in raw_1m.columns and not raw_1m[col].dropna().empty:
            s1m = raw_1m[col].dropna()
            s1m_d = s1m.index[-1].strftime("%Y-%m-%d")
            if s1m_d >= b_dt:
                ltp = float(s1m.iloc[-1])
                prev_close = b_ltp if s1m_d > b_dt else b_prev

        day_chg_pct = ((ltp / prev_close) - 1.0) * 100.0 if (not math.isnan(ltp) and prev_close > 0) else 0.0
        out[sym] = (as_of, ltp, prev_close, ema200, day_chg_pct)

    # Overlay zero-lag Angel One SmartAPI live LTP/prev_close when active
    angel_ok = False
    if is_angel_configured():
        try:
            aq = fetch_angel_nse_quotes(list(all_syms))
            if aq.get("ok"):
                angel_ok = True
                qmap = aq["quotes"]
                ft = aq.get("feed_time") or ist_now().strftime("%d-%b %H:%M")
                feed_note = f"Angel Live ({ft[:17]})"
                today_s = last_trading_day_as_of_now().strftime("%Y-%m-%d")
                for sym, qv in qmap.items():
                    if sym in out and qv["ltp"] > 0:
                        ltp_a = float(qv["ltp"])
                        prev_a = float(qv.get("prev_close") or out[sym][2] or ltp_a)
                        chg_a = ((ltp_a / prev_a) - 1.0) * 100.0 if prev_a > 0 else 0.0
                        out[sym] = (today_s, ltp_a, prev_a, out[sym][3], chg_a)
        except Exception:
            pass
    if (not angel_ok) and feed_note.startswith("Live "):
        feed_note = f"Yahoo {feed_note[5:]} (Pre-CAS)"

    return out, feed_note


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_live_60s(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    return _build_live_quotes(symbols)


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_eod_cached(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    return _build_live_quotes(symbols)


def fetch_live_market(symbols: tuple[str, ...]) -> tuple[dict[str, tuple[str, float, float, float, float]], str]:
    return _fetch_live_60s(symbols) if _is_nse_live_now() else _fetch_eod_cached(symbols)


@st.cache_data(ttl=300, show_spinner=False)
def cached_opt_plan(sym: str, dte_val: int, tail_hedge: bool = False, strat_ov: str = "AUTO") -> dict:
    return build_hedged_option_plan(sym, dte=dte_val, tail_hedge=tail_hedge, strategy_override=strat_ov)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_corr_and_events(syms: tuple[str, ...], weights_items: tuple[tuple[str, float], ...]) -> dict:
    return compute_holdings_correlation_and_events(syms, dict(weights_items))


@st.cache_data(ttl=1800, show_spinner=False)
def cached_shock_metrics(syms: tuple[str, ...]) -> dict[str, dict]:
    return compute_daily_shock_metrics(syms)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_news_alerts(syms: tuple[str, ...]) -> list[dict]:
    return fetch_stock_news_alerts(syms, max_per_sym=2)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_calls_and_average(
    rows_key: tuple[tuple[str, int, float], ...],
    cash_cap: float,
    focus_sym: str,
    dip_pct: float,
    add_pct: float,
    max_wt_pct: float,
) -> dict:
    sim_rows = [{"Symbol": s, "Qty": q, "LTP": p} for s, q, p in rows_key]
    return compute_calls_and_average_sim(
        sim_rows,
        cash_cap,
        focus_sym=focus_sym,
        dip_pct=dip_pct,
        add_tranche_pct=add_pct,
        max_stock_wt_pct=max_wt_pct,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_sidebar_corp_events(syms: tuple[str, ...]) -> list[dict]:
    """Concurrent 21-day corporate results/dividend watcher for left sidebar."""
    if not syms:
        return []
    today_d = ist_now().date()
    events: list[dict] = []

    def _one(s: str) -> list[dict]:
        rows: list[dict] = []
        try:
            res = assess_stock_corporate_events(s, start_d=today_d, cal_dte=21)
            for item in res.get("upcoming", []):
                try:
                    d_obj = datetime.strptime(item["date"], "%Y-%m-%d").date()
                    d_away = (d_obj - today_d).days
                    if 0 <= d_away <= 21:
                        rows.append({"Symbol": s, "Date": item["date"], "Days_Left": d_away, "Event": item["name"], "Impact": item.get("impact", "ELEVATED")})
                except Exception:
                    continue
        except Exception:
            pass
        return rows

    with ThreadPoolExecutor(max_workers=min(6, len(syms))) as ex:
        for res_rows in ex.map(_one, syms):
            events.extend(res_rows)
    events.sort(key=lambda x: x["Days_Left"])
    return events[:8]


@st.cache_data(ttl=1800, show_spinner=False)
def cached_smc_only(syms: tuple[str, ...]) -> dict[str, dict]:
    return compute_smc_confirmation(syms)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_uoa_only(syms: tuple[str, ...]) -> list[dict]:
    return scan_holdings_uoa_radar(syms, None)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_time_machine(sym: str, dte_val: int, tail_hedge: bool, spot_bkt: float, strat_ov: str = "AUTO") -> dict:
    plan = build_hedged_option_plan(sym, dte=int(dte_val), tail_hedge=bool(tail_hedge), strategy_override=strat_ov)
    return run_option_time_machine(sym, plan, n_sims=10000, seed=19)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_compass_only(syms: tuple[str, ...], vix_bkt: float | None, vix_chg_bkt: float | None) -> dict:
    return compute_market_compass_and_spectrum(syms, vix_now=vix_bkt, vix_chg_pct=vix_chg_bkt)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_valuation_only(syms: tuple[str, ...]) -> dict[str, dict]:
    return compute_stock_valuation_guard(syms)


@st.cache_data(ttl=300, show_spinner=False)
def cached_option_pulse(sym: str, spot_val: float, dte_val: int, lot_sz: int) -> dict:
    chain = fetch_angel_option_chain_safe(sym, spot=spot_val, dte=int(dte_val))
    greeks = fetch_angel_option_greeks(sym, chain.get("expiry", "")) if (chain.get("ok") and chain.get("expiry")) else {}
    return analyze_option_chain_pulse(sym, spot=spot_val, lot_size=int(lot_sz), oi_chain=chain, greeks=greeks)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fresh_fpi_scan() -> tuple[pd.DataFrame, dict]:
    return refresh_fpi150_live_signals(use_live_yf=True, write_csv=False)


@st.cache_data(ttl=600, show_spinner=False)
def cached_market_wire_tape(_v: int = 3) -> list[dict]:
    return fetch_market_wire_news(limit=18)


@st.cache_data(ttl=300, show_spinner=False)
def cached_custom_stock_quotes(syms: tuple[str, ...]) -> dict[str, tuple[float, str]]:
    """Fetch live LTP + sector fallback for arbitrary client NSE symbols."""
    out: dict[str, tuple[float, str]] = {}
    clean = [s.strip().upper().replace(".NS", "") for s in syms if s.strip()]
    if not clean:
        return out
    try:
        tkrs = [f"{s}.NS" for s in clean]
        raw = yf.download(tkrs, period="5d", interval="1d", progress=False, auto_adjust=True)["Close"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=tkrs[0])
        for s in clean:
            col = f"{s}.NS"
            if col in raw.columns and not raw[col].dropna().empty:
                out[s] = (round(float(raw[col].dropna().iloc[-1]), 2), "Client Custom NSE")
    except Exception:
        pass
    return out


def next_month_end_info(as_of_str: str, last_rebalance_str: str | None = None) -> dict:
    return next_month_rebalance_info(as_of_str, last_rebalance_str=last_rebalance_str)


def build_svg_curve(nav_df: pd.DataFrame, theme: dict[str, str]) -> str:
    if nav_df.empty:
        return "<div style='color:var(--aq-muted);font-size:12px;'>No NAV history yet.</div>"
    pts_p = nav_df["Port_Ret_Pct"].astype(float).tolist()
    pts_n = nav_df["NIFTY_Ret_Pct"].astype(float).tolist()
    dates = [str(d)[5:10] for d in nav_df["Date"].tolist()]
    W, H, pL, pR, pT, pB = 840, 238, 52, 20, 16, 26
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
    dots_p = "".join(f'<circle cx="{xpos(i):.1f}" cy="{ypos(v):.1f}" r="4.5" fill="{theme["green"]}" />' for i, v in enumerate(pts_p))
    dots_n = "".join(f'<circle cx="{xpos(i):.1f}" cy="{ypos(v):.1f}" r="3.4" fill="{theme["muted"]}" />' for i, v in enumerate(pts_n))
    lbls_x = "".join(f'<text x="{xpos(i):.1f}" y="{H-6}" fill="{theme["muted"]}" font-size="11" text-anchor="middle">{esc(d)}</text>' for i, d in enumerate(dates))
    y0 = ypos(0.0)
    y_top, y_bot = ypos(max_y), ypos(min_y)
    return (
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;max-height:265px;display:block;">'
        f'<defs><linearGradient id="aqGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{theme["green"]}" stop-opacity="0.24"/>'
        f'<stop offset="100%" stop-color="{theme["green"]}" stop-opacity="0.01"/>'
        f'</linearGradient></defs>'
        f'<line x1="{pL}" y1="{y_top:.1f}" x2="{W-pR}" y2="{y_top:.1f}" stroke="{theme["border"]}" stroke-width="0.9" stroke-dasharray="3 4" />'
        f'<line x1="{pL}" y1="{y0:.1f}" x2="{W-pR}" y2="{y0:.1f}" stroke="{theme["border"]}" stroke-width="1.2" />'
        f'<line x1="{pL}" y1="{y_bot:.1f}" x2="{W-pR}" y2="{y_bot:.1f}" stroke="{theme["border"]}" stroke-width="0.9" stroke-dasharray="3 4" />'
        f'<text x="{pL-6}" y="{y_top+4:.1f}" fill="{theme["muted"]}" font-size="11" text-anchor="end">{max_y:+.2f}%</text>'
        f'<text x="{pL-6}" y="{y_bot+4:.1f}" fill="{theme["muted"]}" font-size="11" text-anchor="end">{min_y:+.2f}%</text>'
        f'<path d="{area_p}" fill="url(#aqGrad)" />'
        f'<path d="{path_n}" fill="none" stroke="{theme["muted"]}" stroke-width="2" stroke-dasharray="4 3" />'
        f'<path d="{path_p}" fill="none" stroke="{theme["green"]}" stroke-width="2.8" />'
        f'{dots_n}{dots_p}{lbls_x}</svg>'
    )


def _render_positions_table(holdings: list[dict], neutral_mode: bool = False) -> None:
    if not holdings:
        render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;">There are no open Stock (Cash) positions.</div>')
        return
    side_lbl = "UPTREND" if neutral_mode else "BUY"
    trs = []
    for h in holdings:
        p_badge = "pill-g" if h["PnL"] >= 0 else "pill-r"
        d_cls = "pos" if h["Day_Pct"] >= 0 else "neg"
        e_cls = "pos" if h["Dist_E200"] >= 0 else "neg"
        hp_cls = "pill-g" if h["Health"] == "HEALTHY" else ("pill-a" if h["Health"] == "WATCH" else "pill-r")
        trs.append(
            f'<tr>'
            f'<td><strong>{esc(h["Symbol"])}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(h["Industry"])}</div></td>'
            f'<td>NSE</td><td><span class="pill pill-g">{side_lbl}</span></td><td><span class="pill pill-n">CNC</span></td>'
            f'<td class="num"><strong>{h["Qty"]}</strong></td>'
            f'<td class="num">{inr(h["Entry"])}</td><td class="num"><strong>{inr(h["LTP"])}</strong></td>'
            f'<td class="num {d_cls}">{sgn_pct(h["Day_Pct"])}</td>'
            f'<td class="num"><span class="pill {p_badge}">{h["PnL"]:+,.2f} ({sgn_pct(h["PnL_Pct"])})</span></td>'
            f'<td class="num {e_cls}">{sgn_pct(h["Dist_E200"])}</td>'
            f'<td><span class="pill {hp_cls}">{esc(h["Health"])}</span></td>'
            f'<td class="num">{inr(h["Value"])}</td>'
            f'<td style="color:var(--aq-muted);font-size:11.5px;" class="aq-wrap">{esc(h["Reason"])}</td>'
            f'</tr>'
        )
    render_html(
        f'<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
        f'<th>Symbol</th><th>Exch</th><th>Side</th><th>Prod</th><th class="num">Qty</th>'
        f'<th class="num">Avg Price</th><th class="num">LTP</th><th class="num">Day %</th>'
        f'<th class="num">Unrealized PnL</th><th class="num">vs EMA200</th>'
        f'<th>Health</th><th class="num">Value</th><th class="aq-wrap">Selection Basis</th>'
        f'</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
    )


def _render_options_desk(pools: dict[str, float], theme: dict[str, str], is_client: bool = False) -> None:
    opt_cap = pools["options_hedged_inr"]
    opt_df = pd.read_csv(OPT_LEDGER_CSV) if OPT_LEDGER_CSV.exists() else pd.DataFrame()
    open_opt_cnt = int((opt_df["Status"] == "OPEN").sum()) if (not opt_df.empty and "Status" in opt_df.columns) else 0
    closed_opt_cnt = int((opt_df["Status"] != "OPEN").sum()) if (not opt_df.empty and "Status" in opt_df.columns) else 0

    opt_sub = pill_selector(
        "OptSub",
        ["1. Trade Setup & Execution", f"2. Open & Closed Positions ({open_opt_cnt} Open / {closed_opt_cnt} Closed)", "3. Rules & Charges"],
        key="aq_opt_sub_pill",
        default_idx=0,
    )

    oc1, oc2, oc3, oc4 = st.columns([1.6, 0.9, 2.2, 0.8], gap="small")
    opt_choices = list(FALLBACK_INDEX_LOTS.keys()) + POPULAR_STOCK_OPTIONS
    with oc1:
        opt_sym = st.selectbox("Underlying (Live Lot)", opt_choices, index=0, key="aq_opt_sym")
    with oc2:
        opt_dte = st.selectbox("DTE Window", [5, 7, 14, 3], index=0, key="aq_opt_dte")
    with oc3:
        hmode_opts = [
            "Auto Hedged Spread (Regime Based)",
            "Bull Put Spread (Bullish Hedge)",
            "Bear Call Spread (Bearish Hedge)",
            "Iron Condor (Rangebound Hedge)",
            "Tail-Hedge Defense (Put Debit Spread)",
        ]
        hedge_mode = st.selectbox("Strategy Mode (0% Naked)", hmode_opts, index=0, key="aq_opt_hmode")
    with oc4:
        opt_lots = st.number_input("Lots", min_value=1, max_value=10, step=1, value=1, key="num_opt_lots") if not is_client else 1

    use_tail = hedge_mode.startswith("Tail-Hedge")
    ov_code = (
        "TAIL_HEDGE" if use_tail
        else ("BULL_PUT" if hedge_mode.startswith("Bull Put")
              else ("BEAR_CALL" if hedge_mode.startswith("Bear Call")
                    else ("IRON_CONDOR" if hedge_mode.startswith("Iron Condor") else "AUTO")))
    )
    op = cached_opt_plan(opt_sym, int(opt_dte), tail_hedge=use_tail, strat_ov=ov_code)
    ind = op["indicators"]
    oi = op["oi_walls"]
    au = op["audit_6y"]
    cb = op["cost_breakdown"]
    reg_pill = "pill-g" if "BULLISH" in op["regime"] else ("pill-r" if "BEARISH" in op["regime"] else "pill-a")
    settle_pill = "pill-g" if op["is_index"] else "pill-a"
    free_opt_margin = max(0.0, opt_cap - op["est_margin_inr"] * int(opt_lots))
    vf = op.get("verifier", {})
    vf_ok = vf.get("mode") in ("ANGEL_LIVE", "FYERS_LIVE")
    vf_pill = "pill-g" if vf_ok else "pill-a"
    ev = op.get("event_risk", {})
    ev_lvl = ev.get("level", "CLEAR")
    ev_pill = "pill-r" if ev_lvl == "HIGH_BLOCK" else ("pill-a" if ev_lvl in ("ELEVATED_CAUTION", "HOLIDAY_BRIDGE") else "pill-g")
    tdte = op.get("trading_dte", op["dte"])
    exp_date_lbl = op.get("chain_expiry") or "--"
    nxt_ev = ev.get("next_macro_event")
    nxt_ev_txt = f'{nxt_ev["name"]} ({nxt_ev["date"]}, {nxt_ev["days_away"]}d)' if nxt_ev else "None queued"

    render_html(
        f'<div class="aq-ticker" style="margin-top:2px;">'
        f'<span class="aq-chip"><strong>{esc(op["symbol"])}</strong> Spot: <strong>{inr(op["spot"])}</strong> · VIX <strong>{op["vix"]:.2f}</strong></span>'
        f'<span class="aq-chip">Lot: <strong>{op["lot_size"]}</strong> · Expiry <strong>{esc(exp_date_lbl)}</strong> ({tdte}T)</span>'
        f'<span class="aq-chip">Regime: <span class="pill {reg_pill}">{esc(op["regime"])}</span></span>'
        f'<span class="aq-chip">Setup: <strong>{esc(op["strategy"])}</strong> · <span class="pill pill-g">0% NAKED</span></span>'
        f'<span class="aq-chip">Feed: <span class="pill {vf_pill}">{esc(vf.get("mode", "FALLBACK"))}</span></span>'
        f'</div>'
    )

    if ev_lvl != "CLEAR":
        extra_tail_tip = " · Switch Strategy Mode to Tail-Hedge Defense for crash shield." if (ev_lvl == "HIGH_BLOCK" and not use_tail) else ""
        render_html(f'<div class="aq-alert"><span>🛡️ <strong>Event Guard:</strong> {esc(ev.get("action", ""))} · Next Macro: {esc(nxt_ev_txt)}{esc(extra_tail_tip)}</span><span class="pill {ev_pill}">{esc(ev_lvl)}</span></div>')

    if opt_sub.startswith("1."):
        is_tail = bool(op.get("is_tail_hedge"))
        tm = cached_time_machine(opt_sym, int(opt_dte), use_tail, round(float(op["spot"]), -1), strat_ov=ov_code) if op["legs"] else {"ok": False}
        be_list = op.get("breakevens") or []
        if len(be_list) == 2:
            be_txt = f"{be_list[0]:,.0f} se {be_list[1]:,.0f} ke beech rahe to SAFE"
        elif len(be_list) == 1:
            be_dir = "ke neeche" if ("Bear" in op["strategy"] or is_tail) else "ke upar"
            be_txt = f"{be_list[0]:,.0f} {be_dir} SAFE"
        else:
            be_txt = "--"

        sells_txt = ", ".join(f"{lg['Strike']:,.0f} {lg['Kind']} (₹{lg['Prem']})" for lg in op["legs"] if lg["Side"] == "SELL") or "--"
        buys_txt = ", ".join(f"{lg['Strike']:,.0f} {lg['Kind']} (₹{lg['Prem']})" for lg in op["legs"] if lg["Side"] == "BUY") or "--"
        rr_v = float(op.get("risk_reward_ratio") or 0.0)
        tm_win_txt = f"{tm['expiry_win_pct']}% Win (10k Replay) · 1Y Hist {tm['hist_win_pct']}%" if tm.get("ok") else "Standby"
        tm_cls = tm.get("verdict_cls", "pill-n") if tm.get("ok") else "pill-n"
        auto_guard_note = (
            f"Autonomous Weekly Algo Engine ACTIVE (Mon–Fri 30m Guardian cycle · 1Y Historical Win {tm.get('hist_win_pct', '--')}% · 0% Naked · Auto SL 1.6×)."
            if tm.get("ok")
            else "Autonomous Weekly Algo Engine ACTIVE (0% Naked · Auto SL 1.6× monitored every 30m)."
        )
        max_prof_tot = (op.get("max_profit_inr", op["net_credit_inr"]) if is_tail else op["net_credit_inr"]) * int(opt_lots)
        max_loss_tot = op["max_loss_inr"] * int(opt_lots)
        margin_tot = op["est_margin_inr"] * int(opt_lots)
        algo_badge_cls = "pill-g" if open_opt_cnt > 0 else tm_cls
        algo_badge_txt = f"ALGO ACTIVE ({open_opt_cnt} OPEN) · {tm_win_txt}" if open_opt_cnt > 0 else tm_win_txt

        render_html(
            f'<div class="aq-card" style="margin-bottom:10px;border-left:4px solid var(--aq-accent);">'
            f'<div class="aq-card-hd"><span>🤖 Autonomous Hedged Options Algo — Active Strategy Architecture</span><span class="pill {algo_badge_cls}">{esc(algo_badge_txt)}</span></div>'
            f'<div style="font-size:12.5px;line-height:1.72;color:var(--aq-text);">'
            f'<strong>1. Short Income Legs:</strong> {esc(sells_txt)} &nbsp;|&nbsp; <strong>2. Protection Hedges (0% Naked):</strong> {esc(buys_txt)}<br>'
            f'<strong>3. Risk-Reward ({int(opt_lots)} Lot):</strong> Max Profit <span class="pos">+{inr(max_prof_tot)}</span> vs Capped Max Risk <span class="neg">-{inr(max_loss_tot)}</span> (Ratio <strong>1 : {rr_v}</strong>) · Margin ~{inr(margin_tot)}<br>'
            f'<strong>4. Profit Zone ({esc(exp_date_lbl)}):</strong> {esc(be_txt)}<br>'
            f'<span style="font-size:11.8px;color:var(--aq-muted);">{auto_guard_note}</span>'
            f'</div></div>'
        )

        if op["legs"]:
            l_rows = [
                f'<tr><td><strong>{esc(lg["Leg"])}</strong></td><td><strong>{lg["Strike"]:,.0f} {esc(lg["Kind"])}</strong></td><td><span class="pill {"pill-r" if lg["Side"]=="SELL" else "pill-g"}">{esc(lg["Side"])}</span></td><td class="num">{int(lg["Qty"]) * int(opt_lots)}</td><td class="num">{inr(lg["Prem"])}</td><td class="num">{inr(float(lg["Value_INR"]) * int(opt_lots))}</td><td class="aq-wrap" style="color:var(--aq-muted);">{esc(lg["Role"])}</td></tr>'
                for lg in op["legs"]
            ]
            render_html(
                f'<div class="aq-tbl-wrap" style="margin-bottom:10px;"><table class="aq-tbl"><thead><tr>'
                f'<th>Algo Option Leg</th><th>Strike</th><th>Side</th><th class="num">Qty ({int(opt_lots)}L)</th>'
                f'<th class="num">LTP Prem ₹</th><th class="num">Value ₹</th><th class="aq-wrap">Hedge Role</th>'
                f'</tr></thead><tbody>{"".join(l_rows)}</tbody></table></div>'
            )

            if not is_client:
                with st.expander("⚙️ Algo Controls & Safety-Locked Angel SmartAPI Live Mirror (Dry-Run Default)", expanded=False):
                    sync_msg = "GitHub Sync ON" if is_github_sync_configured() else "Local Ledger + 24/7 Cloud Guardian Auto-Sync"
                    st.caption(f"Open Algo Positions: {open_opt_cnt} · Free Option Pool: {inr(free_opt_margin)} · {sync_msg}")
                    ex1, ex2 = st.columns([1.8, 2.2], gap="small")
                    with ex1:
                        if st.button("⚡ Force Weekly Algo Entry Cycle", disabled=(ev_lvl == "HIGH_BLOCK" and not use_tail), key="btn_log_opt_paper", use_container_width=True):
                            res_ex = execute_option_paper_trade(op, opt_pool_inr=opt_cap)
                            if res_ex["ok"]:
                                st.cache_data.clear()
                                st.success(f"ALGO EXECUTED: {res_ex['trade_id']} ({res_ex['sync']['status']})")
                                st.rerun()
                            else:
                                st.warning(res_ex["msg"])
                    with ex2:
                        st.caption("Cloud Guardian automatically runs this check during NSE sessions whenever 0 open position exists.")

                    ap_prev = prepare_angel_option_orders(op, lots=int(opt_lots), pin_ok=False, live_confirm=False)
                    tks = ap_prev.get("tickets") or []
                    if tks:
                        tk_trs = "".join(
                            f'<tr><td><span class="pill {"pill-g" if tk["transactiontype"]=="BUY" else "pill-r"}">{esc(tk["transactiontype"])}</span></td>'
                            f'<td><strong>{esc(tk["tradingsymbol"])}</strong></td><td class="num">{esc(tk["quantity"])}</td>'
                            f'<td class="num">₹{esc(tk["price"])}</td><td>{esc(tk["exchange"])} {esc(tk["producttype"])}</td>'
                            f'<td style="color:var(--aq-muted);font-size:11.5px;">{esc(tk.get("leg_role", ""))}</td></tr>'
                            for tk in tks
                        )
                        render_html(
                            f'<div class="aq-tbl-wrap" style="margin:8px 0;"><div class="aq-card-hd" style="padding:6px 4px;"><span>Angel F&amp;O Broker Tickets (BUY Wings FIRST -> Instant Margin Relief)</span><span class="pill pill-a">{esc(ap_prev["mode"])}</span></div>'
                            f'<table class="aq-tbl"><thead><tr><th>Side</th><th>Contract</th><th class="num">Qty</th><th class="num">Limit ₹</th><th>Exchange</th><th>Role</th></tr></thead><tbody>{tk_trs}</tbody></table></div>'
                        )
                    ao1, ao2, ao3 = st.columns([1.0, 1.4, 1.2], gap="small")
                    with ao1:
                        opt_pin = st.text_input("Safety PIN", type="password", placeholder="5180", key="inp_opt_pin")
                    with ao2:
                        opt_live_chk = st.checkbox("Confirm Real Angel F&O Orders", value=False, key="chk_opt_live")
                    with ao3:
                        st.write("")
                        if st.button("⚡ Send / Preview Angel F&O", key="btn_opt_angel_send", use_container_width=True):
                            expected_pin_o = str(get_runtime_secrets().get("REBALANCE_PIN") or "5180").strip()
                            if opt_pin.strip() != expected_pin_o:
                                st.error("Wrong Safety PIN! Blocked.")
                            else:
                                ap_res = prepare_angel_option_orders(op, lots=int(opt_lots), pin_ok=True, live_confirm=bool(opt_live_chk))
                                if ap_res.get("executed_live"):
                                    st.success(f"LIVE F&O SENT ({ap_res['mode']}): {ap_res.get('results')}")
                                else:
                                    st.info(f"DRY-RUN LOCKED ({ap_res['mode']}): {ap_res['reason']}")

            with st.expander("📈 Expiry Payoff Chart, 10,000-Session Time Machine & Live Option Flow", expanded=False):
                payoff_svg = build_option_payoff_svg(op, theme)
                p_pill_txt = (
                    f'MAX GAIN +{inr(op.get("max_profit_inr", 0.0))} · MAX LOSS -{inr(op["max_loss_inr"])}'
                    if is_tail
                    else f'CREDIT +{inr(op["net_credit_inr"])} · MAX LOSS -{inr(op["max_loss_inr"])}'
                )
                tm_html = ""
                if tm.get("ok"):
                    e_cls = "pos" if tm["expected_pnl_inr"] >= 0 else "neg"
                    m_cls = "pos" if tm["median_pnl_inr"] >= 0 else "neg"
                    tm_html = (
                        f'<div class="aq-card" style="margin-top:8px;margin-bottom:8px;border-left:3px solid var(--aq-green);">'
                        f'<div class="aq-card-hd"><span>⏱️ 10,000-Session Time Machine Monte Carlo (Expiry {esc(exp_date_lbl)} · {tm["steps"]}T)</span>'
                        f'<span class="pill {tm["verdict_cls"]}">{esc(tm["verdict"])} · {tm["expiry_win_pct"]}% WIN</span></div>'
                        f'<div style="display:flex;flex-wrap:wrap;gap:8px;font-size:12px;">'
                        f'<span class="aq-chip">10k Replay Win: <strong class="pos">{tm["expiry_win_pct"]}%</strong></span>'
                        f'<span class="aq-chip">1Y Real History ({tm["hist_trials"]} rolls): <strong>{tm["hist_win_pct"]}% Win</strong></span>'
                        f'<span class="aq-chip">SL Triggered Early: <strong class="neg">{tm["sl_hit_pct"]}%</strong></span>'
                        f'<span class="aq-chip">Expected P&amp;L: <strong class="{e_cls}">{tm["expected_pnl_inr"]:+,.2f}</strong></span>'
                        f'<span class="aq-chip">Median P&amp;L: <strong class="{m_cls}">{tm["median_pnl_inr"]:+,.2f}</strong></span>'
                        f'<span class="aq-chip">95% Tail VaR (P05): <strong class="neg">{inr(tm["p05_var_inr"])}</strong></span>'
                        f'</div></div>'
                    )
                render_html(
                    f'<div class="aq-card" style="margin-bottom:8px;">'
                    f'<div class="aq-card-hd"><span>Expiry Payoff Diagram ({esc(op["strategy"])})</span>'
                    f'<span class="pill pill-g">{p_pill_txt}</span></div>'
                    f'{payoff_svg}</div>{tm_html}'
                )
                pulse_res = cached_option_pulse(opt_sym, float(op["spot"]), int(opt_dte), int(op["lot_size"]))
                if pulse_res.get("ok") and pulse_res.get("rows"):
                    p_trs = []
                    for pr in pulse_res["rows"]:
                        sc_cls = "pill-r" if pr["Burst"] else ("pill-a" if pr["Score"] >= 65 else "pill-n")
                        pc_cls = "pos" if pr["Prem_Pct"] >= 0 else "neg"
                        iv_s = f'{pr["IV"]}%' if pr["IV"] is not None else "--"
                        dl_s = f'{pr["Delta"]}' if pr["Delta"] is not None else "--"
                        p_trs.append(
                            f'<tr><td><strong>{pr["Strike"]:,.0f} {esc(pr["Kind"])}</strong> <span style="color:var(--aq-muted);font-size:10.5px;">({esc(pr["Moneyness"])})</span></td>'
                            f'<td><span class="pill {sc_cls}">{esc(pr["Flow_Label"])}</span></td>'
                            f'<td class="num"><strong>{pr["Score"]}</strong></td>'
                            f'<td class="num">{inr(pr["LTP"])} (<span class="{pc_cls}">{pr["Prem_Pct"]:+.1f}%</span>)</td>'
                            f'<td class="num">{pr["Vol_OI"]}x ({int(pr["Vol_Lots"])}L/{int(pr["OI_Lots"])}L)</td>'
                            f'<td class="num">{iv_s} / {dl_s}</td>'
                            f'<td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(pr["Insight"])}</td></tr>'
                        )
                    render_html(
                        f'<div class="aq-tbl-wrap"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>🔥 Live Option Pulse &amp; Angel Greeks ({esc(pulse_res["expiry"])})</span><span class="pill pill-g">OI / VOL FLOW</span></div>'
                        f'<table class="aq-tbl"><thead><tr><th>Strike</th><th>Option Flow</th><th class="num">Score</th><th class="num">LTP (Day%)</th><th class="num">Vol/OI</th><th class="num">IV / Delta</th><th class="aq-wrap">Read</th></tr></thead>'
                        f'<tbody>{"".join(p_trs)}</tbody></table></div>'
                    )
        else:
            gate_msg = "🛑 High VIX Chaos Gate Active (VIX >= 22)" if op["vix"] >= 22.0 else f"🛡️ Event / Corp-Action Guard Blocked ({ev.get('action', 'Major Event')})"
            render_html(f'<div class="aq-alert"><span><strong>{esc(gate_msg)}:</strong> Option selling paused — Stay Flat.</span></div>')

        with st.expander("📐 Chart Indicators (6 EMAs · SuperTrend · VPVR · OI Walls) & 6-Year Backtest Audit", expanded=False):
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
            render_html(
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;">'
                f'<div class="aq-card"><div class="aq-card-hd"><span>Technical Inputs</span><span class="pill pill-n">LIVE</span></div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{ema_chips}</div>'
                f'<div style="font-size:12px;color:var(--aq-muted);line-height:1.8;">'
                f'SuperTrend(10,1): <strong class="{"pos" if ind["supertrend"]=="BULLISH" else "neg"}">{esc(ind["supertrend"])}</strong> · ADX(14): <strong>{ind["adx14"]}</strong> · VWAP: <strong>{ind["vwap"]:,.2f}</strong><br>'
                f'VPVR (24-bin): POC <strong>{ind["vpvr_poc"]:,.2f}</strong> · Value Area <strong>{ind["vpvr_val"]:,.2f} – {ind["vpvr_vah"]:,.2f}</strong><br>'
                f'ORB (09:15–09:30): <strong>{orb_txt}</strong><br>'
                f'OI Walls: {oi_txt}</div></div>'
                f'<div class="aq-card"><div class="aq-card-hd"><span>6-Year NIFTY Hedged Audit Summary (Lot 65)</span><span class="pill pill-g">PF {au["profit_factor"]} · {au["cagr_pct"]:+.2f}% CAGR</span></div>'
                f'<div style="font-size:12px;color:var(--aq-muted);line-height:1.75;">'
                f'Rule: <strong style="color:var(--aq-text);">{esc(au["rule"])}</strong> ({au["trades"]} weeks)<br>'
                f'Win: <strong>{au["win_rate_pct"]}%</strong> · MaxDD: <strong class="neg">{au["max_dd_pct"]}%</strong> · Net: <strong class="pos">{inr(au["net_pnl_inr"])}</strong><br>'
                f'Bullish: <strong class="pos">{inr(au["regimes"]["BULLISH"]["net"])}</strong> · Bearish: <strong class="pos">{inr(au["regimes"]["BEARISH"]["net"])}</strong> · Sideways: <strong class="pos">{inr(au["regimes"]["SIDEWAYS"]["net"])}</strong>'
                f'</div></div></div>'
            )

    elif opt_sub.startswith("2."):
        eval_res = evaluate_open_option_positions(auto_close=True)
        if eval_res["closed_now"]:
            for cl in eval_res["closed_now"]:
                st.info(f"Auto-Settled {cl['Trade_ID']} ({cl['Underlying']}): {cl['Status']} | Net PnL {cl['Net_INR']:+,.2f}")
        mtm_list = eval_res["open_rows"]
        if not mtm_list:
            render_html('<div class="aq-card" style="color:var(--aq-muted);font-size:13px;margin-bottom:10px;"><strong>0 Active Algo Option Positions.</strong> Autonomous Cloud Guardian har Mon–Fri NSE window mein automatically weekly hedged setup execute karta hai (ya Tab 1 ke <strong>⚙️ Algo Controls</strong> expander se sync check karein).</div>')
        else:
            m_rows = [
                f'<tr><td><strong>{esc(m["Trade_ID"])}</strong></td><td><strong>{esc(m["Underlying"])}</strong></td><td>{esc(m["Strategy"])}</td><td>{esc(m["Expiry"])}</td><td class="num">{m["Spot_Now"]:,.1f}</td><td class="num">{inr(m["Credit_INR"])}</td><td class="num neg">{inr(m["SL_Trigger_INR"])}</td><td class="num"><span class="pill {"pill-g" if m["Live_Net_MTM"]>=0 else "pill-r"}">{m["Live_Net_MTM"]:+,.2f}</span></td><td class="num">{inr(m["Margin_INR"])}</td></tr>'
                for m in mtm_list
            ]
            render_html(
                '<div class="aq-tbl-wrap" style="margin-bottom:10px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>Active Hedged Option Positions (Live MTM)</span><span class="pill pill-g">AUTO SL 1.6x</span></div><table class="aq-tbl"><thead><tr>'
                '<th>Trade ID</th><th>Symbol</th><th>Strategy</th><th>Expiry</th><th class="num">Spot</th>'
                '<th class="num">Credit ₹</th><th class="num">SL Trigger</th><th class="num">Live Net MTM</th><th class="num">Margin</th>'
                f'</tr></thead><tbody>{"".join(m_rows)}</tbody></table></div>'
            )
            if not is_client:
                sq1, sq2 = st.columns([2.2, 1.5], gap="small")
                with sq1:
                    sel_tid = st.selectbox("Select Open Option Trade to Square Off", [m["Trade_ID"] for m in mtm_list], key="sel_sq_tid")
                with sq2:
                    st.write("")
                    if st.button("Square Off Selected Trade", key="btn_sq_opt", use_container_width=True):
                        r_sq = close_option_paper_trade(sel_tid)
                        if r_sq["ok"]:
                            st.cache_data.clear()
                            st.success(f"Closed {sel_tid} | Realized {r_sq['realized_inr']:+,.2f} ({r_sq['sync']['status']})")
                            st.rerun()

        closed_df = opt_df[opt_df["Status"] != "OPEN"].copy() if (not opt_df.empty and "Status" in opt_df.columns) else pd.DataFrame()
        if not closed_df.empty:
            render_html('<div class="aq-tbl-wrap"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>Closed / Settled Option Trade History</span><span class="pill pill-n">REALIZED P&amp;L</span></div>' + closed_df.iloc[::-1].to_html(index=False, classes="aq-tbl") + '</div>')

    else:
        lot_preview = " · ".join(f"{esc(k)}: <strong>{op['all_lots'].get(k, '--')}</strong>" for k in ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX (BSE)", "LAURUSLABS"])
        render_html(
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;">'
            '<div class="aq-card"><div class="aq-card-hd"><span>1. Option Position Entry &amp; Exit Rules (0% Naked)</span><span class="pill pill-g">RULES</span></div>'
            '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
            '<li><strong style="color:var(--aq-text);">Bullish (Bull Put Spread):</strong> Spot &gt; EMA50 &amp; EMA200, SuperTrend(10,1) UP, ADX &ge; 18 &rarr; Sell Put at -0.7σ + Buy 300pt lower Hedge Put.</li>'
            '<li><strong style="color:var(--aq-text);">Bearish (Bear Call Spread):</strong> Spot &lt; EMA50, SuperTrend(10,1) DOWN, ADX &ge; 18 &rarr; Sell Call at +0.7σ + Buy 300pt higher Hedge Call.</li>'
            '<li><strong style="color:var(--aq-text);">Sideways Consolidation (Iron Condor):</strong> Mixed EMA/ST or ADX &lt; 18 &rarr; Sell ±1.05σ PE &amp; CE + Buy 300pt OTM wings on both sides.</li>'
            '<li><strong style="color:var(--aq-text);">Panic Filter &amp; Stop-Loss:</strong> India VIX &ge; 22 par <strong>NO TRADE</strong>. Active trades me losers par <strong>1.6× Credit SL</strong>; winners expiry par ₹0 exit brok me settle.</li>'
            f'<li><strong style="color:var(--aq-text);">Live NSE Lots (`fo_mktlots.csv`):</strong> {lot_preview}</li></ul></div>'
            f'<div class="aq-card"><div class="aq-card-hd"><span>2. Today\'s Exact NSE F&amp;O Charges ({esc(op["symbol"])} · {len(op["legs"])} Legs Entry)</span><span class="pill pill-a">TOTAL: {inr(cb["total"])}</span></div>'
            f'<div class="aq-watch-row"><span>Discount Brokerage (₹{cb.get("brok_per_leg", 20.0):g} × {len(op["legs"])} legs)</span><strong>{inr(cb["brokerage"])}</strong></div>'
            f'<div class="aq-watch-row"><span>STT ({cb.get("stt_pct", 0.15):g}% on Sell Option Premium · Finance Act 2026)</span><strong>{inr(cb["stt"])}</strong></div>'
            f'<div class="aq-watch-row"><span>NSE Exchange Txn ({cb.get("exch_txn_pct", 0.03503):g}% on Buy+Sell Prem)</span><strong>{inr(cb["exchange_txn"])}</strong></div>'
            f'<div class="aq-watch-row"><span>SEBI Turnover (0.0001%) + Stamp Duty ({cb.get("stamp_pct", 0.003):g}% Buy)</span><strong>{inr(cb["sebi"] + cb["stamp"])}</strong></div>'
            f'<div class="aq-watch-row"><span>18% GST (on Brokerage + Exchange + SEBI)</span><strong>{inr(cb["gst"])}</strong></div>'
            f'<div class="aq-watch-row"><span>Estimated Bid-Ask Spread / Slippage</span><strong>{inr(cb["slippage"])}</strong></div>'
            f'<div style="font-size:11.5px;color:var(--aq-muted);margin-top:8px;">Note: Worthless OTM expiry par <strong>₹0 exit brokerage</strong>; SL/early close par ₹20/closed leg + statutory lagta hai.</div>'
            '</div></div>'
        )


def render_dashboard_body(theme_choice: str, is_client: bool = False, is_neutral: bool = False) -> None:
    theme = THEMES.get(theme_choice, THEMES["Obsidian Dark"])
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

    entry_date = str(meta.get("entry_date", "2026-12-24"))
    last_rebal = str(meta.get("last_rebalance_date", "2026-12-24"))
    as_of, nifty_now, _, nifty_e200, nifty_day_pct = prices["^NSEI"]
    _, brent_now, _, _, _ = prices["BZ=F"]
    _, vix_now, _, _, _ = prices["^INDIAVIX"]
    rebal_info = next_month_end_info(as_of, last_rebal)
    rebal_dt = rebal_info["date"]
    days_left = rebal_info["days_left"]
    sessions_left = rebal_info["sessions_left"]
    month_sessions = rebal_info["month_sessions"]

    nifty_entry = float(meta.get("nifty_entry", 25280.40))
    nifty_ret = ((nifty_now / nifty_entry) - 1.0) * 100.0
    unalloc_cash = float(meta.get("unallocated_cash_inr", 0.0))

    reason_map = {}
    if not ob_df.empty:
        b_ob = ob_df[ob_df["Side"] == "BUY"]
        reason_map = dict(zip(b_ob["Symbol"], b_ob["Reason"]))

    holdings = []
    tot_stock, tot_idle, tot_cost, tot_day_pnl = 0.0, unalloc_cash, 0.0, 0.0
    for _, r in open_df.iterrows():
        sym = r["Symbol"]
        _, ltp, prev_c, ema200, day_pct = prices.get(sym, (as_of, float("nan"), float("nan"), float("nan"), 0.0))
        if math.isnan(ltp) or ltp <= 0:
            ltp = float(r["Entry_Price"])
        if math.isnan(prev_c) or prev_c <= 0:
            prev_c = ltp
        if math.isnan(day_pct):
            day_pct = 0.0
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

    # Primary Nav: Home | Portfolio | Positions | Orders | Money | Quant CIO (Advisor only)
    primary_tabs = ["Home", "Portfolio", f"Positions ({len(holdings)})", f"Orders ({len(ob_df)})", "Money"]
    if not is_client:
        primary_tabs.append("📊 Quant CIO")
    sel_primary = pill_selector("PrimaryNav", primary_tabs, key="aq_primary_pill", default_idx=0)
    p_idx = primary_tabs.index(sel_primary)

    # Determine sub-view BEFORE showing ticker/rebalance alert so Options view stays 100% Cash-Rebalance-free!
    a_idx = 0
    pos_mode = "Stocks (Cash)"
    ord_mode = f"Stocks Orders ({len(ob_df)})"
    if p_idx == 1:
        asset_opts = ["All", "Stocks (Cash)", "Options (0% Naked)"]
        sel_asset = pill_selector("AssetClass", asset_opts, key="aq_asset_pill", default_idx=0)
        a_idx = asset_opts.index(sel_asset)
    elif p_idx == 2:
        pos_mode = pill_selector("PosFilter", ["Stocks (Cash)", "Options (Hedged)"], key="aq_pos_pill", default_idx=0)
    elif p_idx == 3:
        ord_mode = pill_selector("OrdFilter", [f"Stocks Orders ({len(ob_df)})", f"Options Orders ({len(opt_ledger_df)})"], key="aq_ord_pill", default_idx=0)

    in_options_only = (p_idx == 1 and a_idx == 2) or (p_idx == 2 and pos_mode.startswith("Options")) or (p_idx == 3 and ord_mode.startswith("Options"))

    brent_cls = "pill-r" if (not math.isnan(brent_now) and brent_now > 95) else "pill-g"
    vix_cls = "pill-a" if (not math.isnan(vix_now) and vix_now > 18) else "pill-g"
    brent_txt = f"${brent_now:.2f}" if not math.isnan(brent_now) else "--"
    vix_txt = f"{vix_now:.2f}" if not math.isnan(vix_now) else "--"
    day_nav_pct = (tot_day_pnl / max(1.0, nav - tot_day_pnl)) * 100.0

    macro_35d = assess_option_event_risk(cal_dte=35)
    ev_win = macro_35d.get("events_in_window") or []
    nxt_m = next((e for e in ev_win if e.get("impact") == "HIGH_BLOCK"), None) or macro_35d.get("next_macro_event")
    macro_chip = ""
    if not in_options_only and nxt_m:
        m_days = nxt_m.get("days_away")
        if m_days is None:
            try:
                m_days = (datetime.strptime(nxt_m["date"], "%Y-%m-%d").date() - ist_now().date()).days
            except Exception:
                m_days = 99
        nxt_m = {**nxt_m, "days_away": m_days}
        m_cls = "pill-r" if nxt_m.get("impact") == "HIGH_BLOCK" else "pill-a"
        macro_chip = f'<span class="aq-chip">Macro Watch: <strong>{esc(nxt_m["name"])}</strong> <span class="pill {m_cls}">{esc(nxt_m["date"])} ({m_days}d)</span></span>'

    rebal_chip = "" if in_options_only else f'<span class="aq-chip">Stocks Rebalance: <strong>{esc(rebal_dt)} 3:25–3:29 PM IST (Live Close)</strong> <span class="pill pill-a">{sessions_left}T / {days_left}d left ({month_sessions} sess)</span></span>'
    render_html(
        f'<div class="aq-ticker">'
        f'<span class="aq-chip">FEED: <strong>{esc(feed_note)}</strong> · <span class="pill {"pill-g" if regime == "RISK-ON" else "pill-r"}">NIFTY {regime}</span></span>'
        f'<span class="aq-chip">NIFTY 50: <strong>{nifty_now:,.2f}</strong> <span class="{"pos" if nifty_day_pct>=0 else "neg"}">Day {sgn_pct(nifty_day_pct)}</span></span>'
        f'<span class="aq-chip">Stocks MTM: <span class="{"pos" if tot_day_pnl>=0 else "neg"}">{tot_day_pnl:+,.2f} ({sgn_pct(day_nav_pct)})</span></span>'
        f'<span class="aq-chip">Brent: <strong>{brent_txt}</strong> <span class="pill {brent_cls}">{"RISK" if brent_cls=="pill-r" else "SAFE"}</span></span>'
        f'<span class="aq-chip">India VIX: <strong>{vix_txt}</strong> <span class="pill {vix_cls}">{"HIGH" if vix_cls=="pill-a" else "CALM"}</span></span>'
        f'{rebal_chip}{macro_chip}'
        f'</div>'
    )

    wire_items = cached_market_wire_tape(3)
    if wire_items:
        t_items_list = []
        for w in wire_items:
            imp_str = esc(w.get("Impact") or "MARKET WIRE · Watch")
            pub_s = esc(w.get("Pub_IST") or "")
            t_items_list.append(
                f'<a href="{esc(w["Link"])}" target="_blank" class="aq-tape-item">'
                f'<span class="pill {esc(w["Severity"])}">{esc(w["Tag"])}</span>'
                f'<span class="aq-tape-imp">{imp_str}</span>'
                f'<span class="aq-tape-src">{pub_s} · [{esc(w["Source"])}]</span>'
                f'<span>{esc(w["Title"])}</span></a>'
            )
        t_items_html = "".join(t_items_list)
        render_html(
            f'<div class="aq-news-tape">'
            f'<span class="aq-tape-badge">LIVE WIRE · SENTIMENT &amp; IMPACT</span>'
            f'<div class="aq-tape-viewport"><div class="aq-tape-track">{t_items_html}{t_items_html}</div></div>'
            f'</div>'
        )
        if not is_client:
            n_log = load_daily_news_log()
            all_day_news = n_log.get("items") or wire_items
            upd_t = n_log.get("updated_ist") or ist_now().strftime("%H:%M IST")
            with st.expander(f"📰 Aaj Ki Full News Log ({len(all_day_news)} Unique Headlines · Updated {upd_t})", expanded=False):
                nl1, nl2, nl3 = st.columns([1.8, 1.0, 1.0], gap="small")
                with nl1:
                    nl_flt = st.selectbox("Filter Sentiment", ["All Headlines", "Negative / Risk Only", "Positive / Bullish Only", "Neutral / Watch"], key="sel_news_log_flt")
                with nl2:
                    st.write("")
                    if st.button("🔄 Fetch Fresh News Now", key="btn_force_news_now", use_container_width=True):
                        cached_market_wire_tape.clear()
                        st.rerun()
                with nl3:
                    st.write("")
                    news_csv = pd.DataFrame([
                        {"Time_IST": x.get("Pub_IST", ""), "Sentiment": x.get("Tag", ""), "Impact": x.get("Impact", ""), "Source": x.get("Source", ""), "Headline": x.get("Title", ""), "Link": x.get("Link", "")}
                        for x in all_day_news
                    ]).to_csv(index=False) if all_day_news else "Time_IST,Headline\n"
                    st.download_button("📄 Export Log (.csv)", data=news_csv.encode("utf-8"), file_name=f"News_Log_{as_of}.csv", mime="text/csv", use_container_width=True, key="btn_dl_news_csv")

                filt_news = []
                for item in all_day_news:
                    tg = str(item.get("Tag", ""))
                    if nl_flt.startswith("Negative") and "NEGATIVE" not in tg and "MIXED" not in tg:
                        continue
                    if nl_flt.startswith("Positive") and "POSITIVE" not in tg:
                        continue
                    if nl_flt.startswith("Neutral") and "NEUTRAL" not in tg:
                        continue
                    filt_news.append(item)

                nl_trs = []
                for item in filt_news[:60]:
                    p_t = esc(item.get("Pub_IST") or item.get("Logged_IST") or "--")
                    tg_s = esc(item.get("Tag") or "● NEUTRAL")
                    sev_s = esc(item.get("Severity") or "pill-n")
                    imp_s = esc(item.get("Impact") or "MARKET WIRE")
                    src_s = esc(item.get("Source") or "--")
                    ttl_s = esc(item.get("Title") or "")
                    lnk_s = esc(item.get("Link") or "#")
                    nl_trs.append(
                        f'<tr><td style="color:var(--aq-muted);font-size:11.5px;">{p_t}</td>'
                        f'<td><span class="pill {sev_s}">{tg_s}</span></td>'
                        f'<td style="font-size:11.5px;"><strong>{imp_s}</strong></td>'
                        f'<td style="color:var(--aq-muted);font-size:11.5px;">{src_s}</td>'
                        f'<td class="aq-wrap"><a href="{lnk_s}" target="_blank" style="color:var(--aq-text);font-weight:700;text-decoration:none;">{ttl_s}</a></td></tr>'
                    )
                nl_body = "".join(nl_trs) or '<tr><td colspan="5" style="text-align:center;color:var(--aq-muted);">No matching headlines in this filter today.</td></tr>'
                render_html(
                    f'<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr><th>Time (IST)</th><th>Sentiment</th><th>Market / Stock Impact</th><th>Source</th><th class="aq-wrap">Headline (Deduplicated Today)</th></tr></thead><tbody>{nl_body}</tbody></table></div>'
                )

    if (not in_options_only) and nxt_m and int(nxt_m.get("days_away", 99)) <= 7:
        render_html(f'<div class="aq-alert"><span>🛡️ <strong>Macro / Union Budget Event Shield Active:</strong> {esc(nxt_m["name"])} ({esc(nxt_m["date"])}, {nxt_m["days_away"]}d away) — Options Desk pauses/reduces short risk; see <strong>Mid-Month Guard</strong> for Beta-adjusted NIFTY Put-Spread hedge sizing.</span><span class="pill pill-r">{esc(nxt_m.get("impact", "EVENT"))}</span></div>')

    if (not in_options_only) and days_left <= 5:
        msg = (
            f"STOCKS (CASH) REBALANCE DUE TODAY ({rebal_dt} 3:25–3:29 PM IST Live Market Close) — Exact 3:26 PM par Portfolio -> Stocks mein PIN se run karein (ya Cloud Guardian 15:25+ IST par auto chalega)."
            if days_left == 0
            else f"Stocks (Cash) Month-End Rebalance Alert ({days_left} days / {sessions_left}T left) — {rebal_dt} 3:25–3:29 PM IST Live Market Close (FPI 150 only)."
        )
        render_html(f'<div class="aq-alert"><span>⏰ <strong>{esc(msg)}</strong></span><span class="pill pill-a">STOCKS CASH ONLY</span></div>')

    # ==================== TAB 0: HOME ====================
    opt_realized_all = float(opt_ledger_df["Realized_PnL_INR"].sum()) if (not opt_ledger_df.empty and "Realized_PnL_INR" in opt_ledger_df.columns) else 0.0
    opt_nav = pools["options_hedged_inr"] + opt_realized_all
    if p_idx == 0:
        pnl_cls = "pos" if nav_pnl >= 0 else "neg"
        alp_cls = "pos" if alpha >= 0 else "neg"
        opt_cls = "pos" if opt_realized_all >= 0 else "neg"
        total_cap = nav + opt_nav
        render_html(
            f'<div class="aq-kpi-grid">'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks (Cash) Ledger</div><div class="aq-kpi-val">{inr(nav)}</div><div class="aq-kpi-sub {pnl_cls}">Pool {inr(pools["stocks_cash_inr"])} · {nav_pnl:+,.2f} ({sgn_pct(port_ret)})</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Stocks Alpha vs NIFTY</div><div class="aq-kpi-val {alp_cls}">{sgn_pct(alpha)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">NIFTY {sgn_pct(nifty_ret)} since {esc(entry_date)}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Options (Hedged) Ledger</div><div class="aq-kpi-val">{inr(opt_nav)}</div><div class="aq-kpi-sub {opt_cls}">Pool {inr(pools["options_hedged_inr"])} · Realized {opt_realized_all:+,.2f}</div></div>'
            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Combined Desk Capital</div><div class="aq-kpi-val">{inr(total_cap)}</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Cash {inr(nav)} + Opt {inr(opt_nav)}</div></div>'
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

        # Institutional Risk Scorecard + Dynamic Liquid Cash Yield + Client Audit Export
        liq_info = compute_liquid_cash_overlay(nav_df, tot_idle, regime, nav)
        shock_home = cached_shock_metrics(tuple(h["Symbol"] for h in holdings))
        mm_active = [a for a in evaluate_midmonth_stock_alerts(holdings, nav, shock_metrics=shock_home) if a["Flag"] != "OK"]
        sc_card = compute_live_risk_scorecard(nav_df, hist_df)
        integrity_home = run_auto_immune_audit(holdings, nav, tot_stock, tot_idle)
        mm_badge = f'<span class="pill pill-a">{len(mm_active)} MID-MONTH FLAG</span>' if mm_active else '<span class="pill pill-g">ALL 8 CLEAR</span>'
        int_badge = f'<span class="pill {"pill-g" if integrity_home["all_ok"] else "pill-r"}">INTEGRITY {esc(integrity_home["status"])} · {esc(integrity_home["git_sha"])}</span>'
        sc_c1, sc_c2 = st.columns([3.8, 1.3], gap="small")
        with sc_c1:
            render_html(
                f'<div class="aq-card" style="margin-bottom:8px;">'
                f'<div class="aq-card-hd"><span>Institutional Risk Scorecard &amp; Dynamic LiquidBees Yield (Pro-Forma 6.5%)</span><span>{int_badge} &nbsp; {mm_badge}</span></div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:8px;font-size:12px;">'
                f'<span class="aq-chip">5Y Audited: <strong>{sc_card["audit_5y_cagr"]:+.2f}% CAGR</strong> · Sharpe <strong>{sc_card["audit_5y_sharpe"]}</strong> · Calmar <strong>{sc_card["audit_5y_calmar"]}</strong> · MaxDD <strong class="neg">{sc_card["audit_5y_maxdd"]}%</strong></span>'
                f'<span class="aq-chip">Live Desk: Realized <strong class="{"pos" if sc_card["realized_pnl_inr"]>=0 else "neg"}">{sc_card["realized_pnl_inr"]:+,.2f}</strong> · Win <strong>{sc_card["win_rate_pct"]}%</strong> · PF <strong>{sc_card["profit_factor"]}</strong> · Live DD <strong>{sc_card["live_maxdd_pct"]}%</strong></span>'
                f'<span class="aq-chip">Idle Cash Sweep ({liq_info["idle_pct"]}%): <strong>{inr(liq_info["idle_cash_inr"])}</strong> · Est. 6.5% Yield <strong class="pos">+{inr(liq_info["monthly_est_inr"])}/mo</strong> (RISK-OFF: +{inr(liq_info["riskoff_monthly_inr"])}/mo)</span>'
                f'</div></div>'
            )
        with sc_c2:
            audit_html = build_client_audit_html(
                as_of=as_of,
                nav_inr=nav,
                start_cap_inr=float(meta.get("starting_capital", 200000.0)),
                port_ret_pct=port_ret,
                nifty_now=nifty_now,
                nifty_ret_pct=nifty_ret,
                alpha_pct=alpha,
                regime=regime,
                unalloc_cash_inr=tot_idle,
                holdings=holdings,
                order_book_df=ob_df,
                hist_df=hist_df,
                scorecard=sc_card,
                liquid_info=liq_info,
                opt_cap_inr=pools["options_hedged_inr"],
                opt_realized_inr=opt_realized_all,
                integrity_audit=integrity_home,
            )
            st.download_button(
                "📄 Client Audit Statement (.html/PDF)",
                data=audit_html.encode("utf-8"),
                file_name=f"AlgoQuant_Client_Audit_{as_of}.html",
                mime="text/html",
                use_container_width=True,
                key="btn_dl_audit_html",
            )
            if not is_client:
                render_html(
                    '<div class="aq-card" style="padding:9px 14px;display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:2px;">'
                    '<span style="font-size:11.5px;color:var(--aq-muted);font-weight:600;white-space:nowrap;">Client Links</span>'
                    '<span style="display:flex;gap:6px;white-space:nowrap;">'
                    '<a href="?view=client" target="_blank" class="pill pill-n" style="text-decoration:none;">Standard ↗</a>'
                    '<a href="?view=client&neutral=1" target="_blank" class="pill pill-g" style="text-decoration:none;">SEBI-Neutral ↗</a>'
                    '</span></div>'
                )

        col_watch, col_main = st.columns([0.92, 4.35], gap="small")
        with col_watch:
            watch_rows_html = []
            if not sig_df.empty:
                for _, sr in sig_df.head(12).iterrows():
                    s_sym = str(sr["Symbol"])
                    s_ind = esc(sr["Industry"])[:24]
                    _, s_ltp, _, _, s_day = prices.get(s_sym, (as_of, float(sr["Close"]), float(sr["Close"]), 0.0, 0.0))
                    s_sig = str(sr["Signal"])
                    s_cls = "pos" if s_day >= 0 else "neg"
                    hold_txt = "UPTREND" if is_neutral else "HOLD"
                    pill = f'<span class="pill pill-g">{hold_txt}</span>' if s_sig.startswith("BUY") else '<span class="pill pill-n">RADAR</span>'
                    watch_rows_html.append(
                        f'<div class="aq-watch-row">'
                        f'<div><strong>{esc(s_sym)}</strong> {pill}<div style="font-size:10.5px;color:var(--aq-muted);">{s_ind}</div></div>'
                        f'<div style="text-align:right;"><div>{inr(s_ltp)}</div><div class="{s_cls}" style="font-size:11px;">Day {sgn_pct(s_day)}</div></div>'
                        f'</div>'
                    )
            render_html(f'<div class="aq-card"><div class="aq-card-hd"><span>FPI 150 Watchlist</span><span class="pill pill-n">TOP 12</span></div>{"".join(watch_rows_html)}</div>')
        with col_main:
            _render_positions_table(holdings, neutral_mode=is_neutral)

    # ==================== TAB 1: PORTFOLIO (All | Stocks | Options) ====================
    elif p_idx == 1:
        if a_idx == 0:  # All
            render_html(
                f'<div class="aq-kpi-grid" style="grid-template-columns:repeat(2, minmax(0, 1fr));margin-top:8px;">'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">1. Stocks (Cash FPI 150 Ledger)</div><div class="aq-kpi-val">{inr(nav)}</div><div class="aq-kpi-sub {"pos" if nav_pnl>=0 else "neg"}">Pool {inr(pools["stocks_cash_inr"])} · Deployed {inr(tot_stock)} · Idle {inr(tot_idle)} · {sgn_pct(port_ret)}</div></div>'
                f'<div class="aq-kpi"><div class="aq-kpi-lbl">2. Options (0% Naked Hedged Ledger)</div><div class="aq-kpi-val">{inr(opt_nav)}</div><div class="aq-kpi-sub {"pos" if opt_realized_all>=0 else "neg"}">Pool {inr(pools["options_hedged_inr"])} · Realized {opt_realized_all:+,.2f} · 0% Naked</div></div>'
                f'</div>'
            )
            _render_positions_table(holdings, neutral_mode=is_neutral)

        elif a_idx == 1:  # Stocks (Cash)
            sub_opts = [
                f"Positions ({len(holdings)})",
                "Mid-Month Guard",
                "Risk, Beta & Events",
                "Client Basket & Stress Test",
                f"Sectors ({len(sec_df)})",
                f"Closed Trades ({len(hist_df)})",
                "Tax Harvester & Rules",
            ]
            s_lbl = pill_selector("StocksSub", sub_opts, key="aq_stk_pill", default_idx=0)
            if s_lbl.startswith("Positions"):
                _render_positions_table(holdings, neutral_mode=is_neutral)
                if not is_client:
                    with st.expander("🔒 Month-End Rebalance Desk (Dry-Run Preview & Safety Lock PIN)", expanded=(days_left == 0)):
                        st.caption(
                            f"Now: {ist_now().strftime('%d-%b %H:%M IST')} | Client-Audit Live Timing: NSE closes at 3:30 PM -> Orders execute inside LIVE market hours "
                            "(3:25–3:29 PM IST, before closing bell) with exact live Angel IST fill timestamps. "
                            "Windows Guardian auto-runs 15:25:10 IST + Cloud Guardian backup runs 15:28+ IST (ya aap PIN dalkar yahan se 1-click execute kar sakte hain)."
                        )
                        rc1, rc2, rc3, rc4 = st.columns([1.2, 1.2, 1.2, 1.2], gap="small")
                        with rc1:
                            if st.button("👁️ Preview Basket", key="btn_preview_reb", use_container_width=True):
                                with st.spinner("Scanning FPI 150 Top-8..."):
                                    st.session_state["aq_reb_preview"] = preview_rebalance()
                        with rc2:
                            ord_win = st.selectbox("Window", ["3:25 Market", "3:31 CAS Limit", "3:50 Post-Close"], key="sel_ord_win", label_visibility="collapsed")
                        with rc3:
                            pin_in = st.text_input("Safety Lock PIN", type="password", placeholder="PIN (default 5180)", key="inp_reb_pin", label_visibility="collapsed")
                        with rc4:
                            expected_pin = str(get_runtime_secrets().get("REBALANCE_PIN") or "5180").strip()
                            if st.button("⚡ Execute Paper Rebalance", key="btn_exec_reb", use_container_width=True):
                                if pin_in.strip() != expected_pin:
                                    st.error("Wrong Safety Lock PIN! Unintentional rebalance blocked.")
                                else:
                                    with st.spinner("Executing FPI 150 rebalance + GitHub sync..."):
                                        r_exec = rebalance_portfolio(sync_github=True, force=False, require_date=(rebal_dt if days_left == 0 else None))
                                        if r_exec.get("skipped"):
                                            st.warning(r_exec.get("reason") or f"Already rebalanced for {r_exec['rebalance_date']}.")
                                        else:
                                            st.session_state.pop("aq_reb_preview", None)
                                            st.cache_data.clear()
                                            if is_telegram_configured():
                                                send_telegram_alert(f"🔄 Manual Rebalance Done ({r_exec['rebalance_date']}): Sold {r_exec['sold']} | Bought {r_exec['bought']}")
                                            st.success(f"Rebalanced ({r_exec['rebalance_date']}) | Sold: {r_exec['sold']} | Bought: {r_exec['bought']} | Sync: {r_exec.get('sync', {}).get('status', 'LOCAL')}")
                                            st.rerun()

                        tc1, tc2 = st.columns([1.4, 2.6], gap="small")
                        with tc1:
                            if st.button("📲 Test Telegram Alert", key="btn_tg_test", disabled=not is_telegram_configured(), use_container_width=True):
                                tg_res = send_telegram_alert(f"✅ Algo Quant Terminal Alert Active ({ist_now().strftime('%d-%b %H:%M IST')}) — Angel: {'ON' if is_angel_configured() else 'OFF'}")
                                st.success("Telegram sent!") if tg_res.get("ok") else st.error(tg_res.get("reason"))
                        with tc2:
                            st.caption(
                                f"Angel SmartAPI: {'CONNECTED ✅' if is_angel_configured() else 'NOT SET'} · "
                                f"Telegram Bot: {'CONNECTED ✅' if is_telegram_configured() else 'NOT SET'} · "
                                f"Real-Money Orders: {'ARMED' if get_runtime_secrets().get('ENABLE_LIVE_ORDERS')=='YES' else 'SAFETY LOCKED (Dry-Run)'}"
                            )

                        pv = st.session_state.get("aq_reb_preview")
                        if pv:
                            b_lines = " | ".join(f"{b['Side']} {b['Symbol']} x{b['Est_Qty']} @ ₹{b['Est_Px']:,.2f}" for b in pv.get("basket", [])) or "Zero orders (portfolio already aligned)"
                            w_mode = "CAS_LIMIT_336" if "3:31" in ord_win else ("POSTCLOSE_350" if "3:50" in ord_win else "MARKET_325")
                            tk_res = prepare_angel_cnc_orders(pv.get("basket", []), mode=w_mode, pin_ok=(pin_in.strip() == expected_pin), live_confirm=False) if is_angel_configured() else None
                            cas_note = f" | Angel CNC Tickets Ready: {len(tk_res['tickets'])} ({tk_res['mode']})" if tk_res else ""
                            st.info(
                                f"**Dry-Run Preview ({pv['as_of']} · {pv['regime']})**\n\n"
                                f"- **Keep (No Churn):** {', '.join(pv['keep']) or 'None'}\n"
                                f"- **SELL (Exit):** {', '.join(pv['sell']) or 'None'}\n"
                                f"- **BUY (Enter):** {', '.join(pv['buy']) or 'None'}\n"
                                f"- **Swept Idle Cash Re-investable:** ₹{pv['freed_idle_inr']:,.2f}\n"
                                f"- **Broker Basket ({ord_win}):** {b_lines}{cas_note}"
                            )
            elif s_lbl == "Mid-Month Guard":
                syms_tup = tuple(h["Symbol"] for h in holdings)
                shock_map = cached_shock_metrics(syms_tup)
                news_list = cached_news_alerts(syms_tup)
                mm_rows = evaluate_midmonth_stock_alerts(holdings, nav, shock_metrics=shock_map)
                w_items_mm = tuple((h["Symbol"], round(h["Value"] / max(1.0, tot_stock), 2)) for h in holdings)
                ce_mm = cached_corr_and_events(syms_tup, w_items_mm)
                tail_h = compute_macro_tail_hedge(nav, ce_mm["port_beta"], nifty_now, nifty_lot=65)
                vix_bkt = round(float(vix_now), 1) if not math.isnan(vix_now) else None
                comp_res = cached_compass_only(syms_tup, vix_bkt, None)
                val_map = cached_valuation_only(syms_tup)
                comp_idx = comp_res.get("indices") or {}
                ni_c, bn_c = comp_idx.get("^NSEI") or {}, comp_idx.get("^NSEBANK") or {}
                ni_st = f'{"ABV" if ni_c.get("above_e20") else "BLW"} EMA20 ({ni_c.get("chg_pct", 0):+.2f}%)' if ni_c else "--"
                bn_st = f'{"ABV" if bn_c.get("above_e20") else "BLW"} EMA20 ({bn_c.get("chg_pct", 0):+.2f}%)' if bn_c else "--"
                render_html(
                    f'<div class="aq-ticker" style="margin-bottom:10px;">'
                    f'<span class="aq-chip">🧭 Market Compass: <span class="pill {comp_res["regime_cls"]}">{esc(comp_res["regime"])}</span></span>'
                    f'<span class="aq-chip">NIFTY: <strong>{ni_st}</strong></span>'
                    f'<span class="aq-chip">BANKNIFTY: <strong>{bn_st}</strong></span>'
                    f'<span class="aq-chip">FPI Breadth: <strong>{comp_res["breadth_pct"]}% Advancing</strong></span>'
                    f'<span class="aq-chip">VIX Fear Gate: <strong class="{"neg" if comp_res["vix_fear"] else "pos"}">{"ALERT" if comp_res["vix_fear"] else "CALM"}</strong></span>'
                    f'</div>'
                )
                m_trs = [
                    f'<tr><td><strong>{esc(r["Symbol"])}</strong></td>'
                    f'<td class="num">{r["Weight_Pct"]:.1f}%</td>'
                    f'<td class="num"><span class="{"pos" if r["PnL_Pct"]>=0 else "neg"}">{r["PnL_Pct"]:+.2f}%</span></td>'
                    f'<td class="num"><span class="{"pos" if r["RVOL"]<1.8 else "neg"}">{r["RVOL"]:.2f}x</span></td>'
                    f'<td class="num"><span class="{"pos" if r["RS3_Pct"]>=0 else "neg"}">{r["RS3_Pct"]:+.2f}%</span></td>'
                    f'<td class="num"><span class="{"pos" if r["Dist_E50"]>=0 else "neg"}">{r["Dist_E50"]:+.2f}%</span></td>'
                    f'<td class="num">{r["Dist_E200"]:+.2f}%</td>'
                    f'<td><span class="pill {esc(r["Severity"])}">{esc(r["Flag"])}</span></td>'
                    f'<td style="color:var(--aq-muted);font-size:11.5px;">{esc(r["Note"])} · <strong>{esc(r["Action_Hint"])}</strong></td></tr>'
                    for r in mm_rows
                ]
                render_html(
                    '<div class="aq-card" style="margin-bottom:10px;border-left:3px solid var(--aq-amber);">'
                    '<div class="aq-card-hd"><span>🛡️ Smart Early-Shock Radar (RVOL Distribution · 3D RS · EMA50/200 · News)</span><span class="pill pill-g">EARLY DISTRIBUTION DETECTOR</span></div>'
                    '<div style="font-size:12px;color:var(--aq-muted);line-height:1.6;">'
                    'Sirf <code>-10%</code> ka wait karne ke bajay (jisme Patanjali / OFSS / Dixon jaisi news pehle footprint chhodti hai), yeh radar <strong>RVOL &ge; 1.8x Selling + 3D RS Collapse vs NIFTY + EMA50 Break + Red Exchange/News Keywords</strong> pakadta hai — jabki normal low-volume dips par false SL nahi lagta.'
                    '</div></div>'
                    '<div class="aq-tbl-wrap" style="margin-bottom:10px;"><table class="aq-tbl"><thead><tr>'
                    '<th>Symbol</th><th class="num">Slot Wt</th><th class="num">Since Entry</th><th class="num">RVOL(20)</th>'
                    '<th class="num">3D RS</th><th class="num">vs EMA50</th><th class="num">vs EMA200</th><th>Early Flag</th><th>Footprint &amp; Recommended Action</th>'
                    f'</tr></thead><tbody>{"".join(m_trs)}</tbody></table></div>'
                )
                up_evs = nxt_m
                ev_all_txt = " · ".join(f'{esc(ev["name"])} ({esc(ev["date"])})' for ev in ev_win) or "None queued"
                ev_rows_html = "".join(
                    f'<div class="aq-watch-row"><span><strong>{esc(e["Symbol"])}</strong> · <a href="{esc(e["Link"])}" target="_blank" style="color:var(--aq-text);text-decoration:none;">{esc(e["Title"][:78])}</a></span><span class="pill {esc(e["Severity"])}">{esc(e["Tag"])}</span></div>'
                    for e in news_list[:6]
                ) or '<div style="font-size:12px;color:var(--aq-muted);">No major catalyst headlines detected in last 7 days.</div>'
                bud_txt = ev_all_txt if ev_win else (f'{esc(up_evs["name"])} on {esc(up_evs["date"])} ({up_evs.get("days_away", "--")}d)' if up_evs else "No major macro shock queued")
                render_html(
                    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin-bottom:10px;">'
                    f'<div class="aq-card"><div class="aq-card-hd"><span>🏛️ Union Budget / Fed Macro Shield &amp; Put-Spread Defense</span><span class="pill pill-r">ACTIVE EVENT GUARD</span></div>'
                    f'<div class="aq-watch-row"><span>Next Macro Event</span><strong>{bud_txt}</strong></div>'
                    f'<div class="aq-watch-row"><span>Cash Beta Exposure (Beta {ce_mm["port_beta"]}×)</span><strong>{inr(tail_h["beta_exposure_inr"])}</strong></div>'
                    f'<div class="aq-watch-row"><span>NIFTY 1-Lot Tail Shield Coverage</span><strong>{tail_h["one_lot_coverage_pct"]}% ({inr(tail_h["lot_notional_inr"])})</strong></div>'
                    f'<div class="aq-watch-row"><span>If NIFTY Drops -5% on Budget</span><strong class="neg">Est. -{inr(tail_h["est_5pct_nifty_crash_impact_inr"])} unhedged</strong></div>'
                    f'<div style="font-size:11.5px;color:var(--aq-muted);margin-top:8px;"><strong>Optional Tail Hedge Blueprint:</strong> {esc(tail_h["hedge_strike_hint"])} (use Options Pool only when HIGH_BLOCK / VIX jump; short credits stay FLAT on Budget 2027-02-01).</div></div>'
                    f'<div class="aq-card"><div class="aq-card-hd"><span>📰 Holdings Red/Green Catalyst News Radar (7D)</span><span class="pill pill-n">ASM · SEBI · JV · ORDERS</span></div>{ev_rows_html}</div>'
                    '</div>'
                )
                smc_map = cached_smc_only(syms_tup)
                uoa_rows = cached_uoa_only(syms_tup)
                c_per = comp_res.get("per_stock") or {}
                uoa_tr_list = []
                for u in uoa_rows:
                    pw_s = f'{u["Put_Wall"]:,.0f}' if u["Put_Wall"] else "--"
                    cw_s = f'{u["Call_Wall"]:,.0f}' if u["Call_Wall"] else "--"
                    smc_u = smc_map.get(u["Symbol"]) or {}
                    cp_u = c_per.get(u["Symbol"]) or {}
                    vl_u = val_map.get(u["Symbol"]) or {}
                    tm_v = f'{cp_u["TM_RVOL"]:.2f}x' if cp_u.get("TM_RVOL") is not None else "--"
                    ct_v = cp_u.get("Cartel_Tag", "NORMAL")
                    ct_cls = "pill-g" if ct_v == "BULL CARTEL" else ("pill-r" if ct_v == "BEAR RAID" else ("pill-a" if ct_v == "VOL SHOCKER" else "pill-n"))
                    ext_s = f' ({cp_u["Ext_ATR"]:+.1f} ATR)' if cp_u.get("Ext_ATR") is not None else ""
                    peg_s = f'PEG {vl_u["PEG"]}' if vl_u.get("PEG") is not None else f'PE {vl_u.get("PE") or "--"}'
                    roe_s = f'ROE {vl_u["ROE_Pct"]}%' if vl_u.get("ROE_Pct") is not None else "ROE --"
                    grm_s = f'Grm ₹{vl_u["Graham"]:,.0f}' if vl_u.get("Graham") is not None else ""
                    uoa_tr_list.append(
                        f'<tr><td><strong>{esc(u["Symbol"])}</strong> <span class="pill pill-n">{esc(u["Segment"])}</span></td>'
                        f'<td><span class="pill {ct_cls}">{esc(ct_v)}</span> <span style="color:var(--aq-muted);font-size:11px;">TM {tm_v}</span></td>'
                        f'<td><strong>{esc(cp_u.get("Spectrum", "--"))}</strong><span style="color:var(--aq-muted);font-size:10.5px;">{ext_s}</span></td>'
                        f'<td class="num">{pw_s} / {cw_s} <span style="color:var(--aq-muted);font-size:10.5px;">(PCR {u["PCR"] if u["PCR"] is not None else "--"})</span></td>'
                        f'<td>{esc(smc_u.get("Stage", "--"))} · <strong>{esc(smc_u.get("Structure", "--"))}</strong> <span class="pill {esc(smc_u.get("Severity", "pill-n"))}">SMC {smc_u.get("SMC_Score", "--")}</span></td>'
                        f'<td style="font-size:11px;"><strong>{peg_s}</strong> · {roe_s} <span style="color:var(--aq-muted);">{grm_s}</span></td>'
                        f'<td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(u["Note"])}</td></tr>'
                    )
                uoa_trs = "".join(uoa_tr_list)
                render_html(
                    '<div class="aq-card" style="margin-bottom:8px;"><div class="aq-card-hd"><span>🔍 Apex v2 Quant Fusion: Time-Matched RVOL · Swing Spectrum · UOA Walls · V25 SMC · Graham/PEG Guard</span><span class="pill pill-g">5-ENGINE STACK</span></div></div>'
                    '<div class="aq-tbl-wrap" style="margin-bottom:10px;"><table class="aq-tbl"><thead><tr>'
                    '<th>Symbol &amp; Seg</th><th>Intraday Flow (5m TM)</th><th>Swing Spectrum</th>'
                    '<th class="num">Put / Call Wall</th><th>SMC V25</th><th>Valuation Guard</th><th class="aq-wrap">Derivatives Read</th>'
                    f'</tr></thead><tbody>{uoa_trs}</tbody></table></div>'
                )
                if not is_client and holdings:
                    with st.expander("⚡ PIN-Gated Mid-Month Book / Emergency Exit Desk (Individual Stock)", expanded=False):
                        mc1, mc2, mc3, mc4 = st.columns([1.2, 1.4, 1.6, 1.0], gap="small")
                        with mc1:
                            mm_sym = st.selectbox("Holding", [h["Symbol"] for h in holdings], key="sel_mm_sym")
                        with mc2:
                            mm_act = st.selectbox("Action", ["TRIM_50 (Book Half Spike)", "EXIT_100 (Emergency Full Cut)"], key="sel_mm_act")
                        with mc3:
                            mm_why = st.text_input("Audit Reason", placeholder="e.g. News Shock / +20% Profit Book", key="inp_mm_why")
                        with mc4:
                            mm_pin = st.text_input("PIN", type="password", placeholder="PIN 5180", key="inp_mm_pin")
                        expected_pin_mm = str(get_runtime_secrets().get("REBALANCE_PIN") or "5180").strip()
                        if st.button("Execute Mid-Month Order -> Cash Ledger", key="btn_exec_mm", use_container_width=True):
                            if mm_pin.strip() != expected_pin_mm:
                                st.error("Wrong Safety Lock PIN!")
                            else:
                                mode_code = "TRIM_50" if mm_act.startswith("TRIM_50") else "EXIT_100"
                                with st.spinner(f"Executing {mode_code} on {mm_sym}..."):
                                    res_mm = execute_midmonth_stock_action(mm_sym, mode=mode_code, reason_note=mm_why, sync_github=True)
                                    if not res_mm.get("ok"):
                                        st.warning(res_mm.get("msg"))
                                    else:
                                        st.cache_data.clear()
                                        if is_telegram_configured():
                                            send_telegram_alert(
                                                f"⚡ Mid-Month {mode_code}: {mm_sym} x{res_mm['qty_sold']} @ ₹{res_mm['price']:,.2f} | "
                                                f"Realized ₹{res_mm['realized_pnl']:+,.2f} ({res_mm['ret_pct']:+.2f}%)"
                                            )
                                        st.success(f"Executed {mode_code} {mm_sym} x{res_mm['qty_sold']} @ ₹{res_mm['price']:,.2f} | Realized ₹{res_mm['realized_pnl']:+,.2f} | Sync: {(res_mm.get('sync') or {}).get('status', 'LOCAL')}")
                                        st.rerun()
            elif s_lbl == "Risk, Beta & Events":
                w_items = tuple((h["Symbol"], round(h["Value"] / max(1.0, tot_stock), 2)) for h in holdings)
                ce_data = cached_corr_and_events(tuple(h["Symbol"] for h in holdings), w_items)
                liq_info = compute_liquid_cash_overlay(nav_df, tot_idle, regime, nav)
                r1, r2, r3 = st.columns(3, gap="small")
                with r1:
                    corr_cls = "pill-g" if ce_data["avg_pairwise_corr"] < 0.35 else ("pill-a" if ce_data["avg_pairwise_corr"] < 0.55 else "pill-r")
                    render_html(
                        f'<div class="aq-card"><div class="aq-card-hd"><span>Portfolio Beta &amp; Diversification</span><span class="pill {corr_cls}">AVG CORR {ce_data["avg_pairwise_corr"]}</span></div>'
                        f'<div class="aq-watch-row"><span>Weighted Portfolio Beta vs NIFTY</span><strong>{ce_data["port_beta"]}×</strong></div>'
                        f'<div class="aq-watch-row"><span>High-Corr Pairs (&ge; 0.50)</span><strong>{len(ce_data["high_pairs"])}</strong></div>'
                        + "".join(f'<div class="aq-watch-row"><span>{esc(p["pair"])}</span><span class="pill pill-a">{p["corr"]}</span></div>' for p in ce_data["high_pairs"][:3])
                        + '</div>'
                    )
                with r2:
                    render_html(
                        f'<div class="aq-card"><div class="aq-card-hd"><span>Dynamic LIQUIDBEES Yield Overlay</span><span class="pill pill-g">{liq_info["annual_rate_pct"]}% P.A.</span></div>'
                        f'<div class="aq-watch-row"><span>Idle Cash Base ({liq_info["idle_pct"]}%)</span><strong>{inr(liq_info["idle_cash_inr"])}</strong></div>'
                        f'<div class="aq-watch-row"><span>Accrued Liquid Est. ({liq_info["days_tracked"]}d)</span><strong class="pos">+{inr(liq_info["accrued_inr"])}</strong></div>'
                        f'<div class="aq-watch-row"><span>Monthly Idle Interest Est.</span><strong class="pos">+{inr(liq_info["monthly_est_inr"])}/mo</strong></div>'
                        f'<div class="aq-watch-row"><span>Full RISK-OFF Defensive Yield</span><strong class="pos">+{inr(liq_info["riskoff_monthly_inr"])}/mo</strong></div>'
                        f'</div>'
                    )
                with r3:
                    ev_list = ce_data.get("events_14d", [])
                    ev_html = "".join(
                        f'<div class="aq-watch-row"><span><strong>{esc(e["Symbol"])}</strong> · {esc(e["Event"][:28])}</span><span class="pill {"pill-r" if e["Impact"]=="HIGH_BLOCK" else "pill-a"}">{esc(e["Date"])} ({e["Days_Left"]}d)</span></div>'
                        for e in ev_list[:5]
                    ) or '<div style="font-size:12px;color:var(--aq-muted);padding-top:6px;">No held-stock quarterly results or ex-dividend dates flagged in the next 14 days.</div>'
                    render_html(f'<div class="aq-card"><div class="aq-card-hd"><span>Held-Stock Earnings &amp; Corp Calendar</span><span class="pill pill-n">14D–21D</span></div>{ev_html}</div>')

                cm_df = ce_data.get("corr_matrix")
                if cm_df is not None and not cm_df.empty:
                    c_cols = list(cm_df.columns)
                    th_c = "".join(f'<th class="num">{esc(c)}</th>' for c in c_cols)
                    tb_c = []
                    for r_s in c_cols:
                        tds = []
                        for c_s in c_cols:
                            val = float(cm_df.loc[r_s, c_s])
                            cls = "neg" if (r_s != c_s and val >= 0.60) else ("pos" if val <= 0.15 else "")
                            tds.append(f'<td class="num {cls}">{val:.2f}</td>')
                        beta_s = ce_data["betas"].get(r_s, "--")
                        tb_c.append(f'<tr><td><strong>{esc(r_s)}</strong> <span style="color:var(--aq-muted);font-size:10.5px;">(β {beta_s})</span></td>{"".join(tds)}</tr>')
                    render_html(f'<div class="aq-tbl-wrap" style="margin-top:10px;"><table class="aq-tbl"><thead><tr><th>6M Daily Correlation &amp; Beta</th>{th_c}</tr></thead><tbody>{"".join(tb_c)}</tbody></table></div>')

                smc_re = cached_smc_only(tuple(h["Symbol"] for h in holdings))
                opt_re = cached_opt_plan("NIFTY", 5)
                ia_re = run_auto_immune_audit(holdings, nav, tot_stock, tot_idle, opt_plan=opt_re, uoa_rows=None)
                ia_trs = "".join(
                    f'<tr><td><strong>{esc(c["check"])}</strong></td><td><span class="pill {"pill-g" if c["ok"] else "pill-r"}">{"PASS" if c["ok"] else "WARN"}</span></td><td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(c["detail"])}</td></tr>'
                    for c in ia_re["checks"]
                )
                smc_trs = "".join(
                    f'<tr><td><strong>{esc(sym)}</strong></td><td>{esc(d["Stage"])}</td><td><strong>{esc(d["Structure"])}</strong></td>'
                    f'<td>{esc(d["Zone"])}</td><td>{esc(d["Liquidity"])}</td><td class="num"><strong>{d["SMC_Score"]}</strong></td>'
                    f'<td><span class="pill {esc(d["Severity"])}">{esc(d["Verdict"])}</span></td></tr>'
                    for sym, d in smc_re.items()
                )
                render_html(
                    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px;margin-top:12px;">'
                    f'<div class="aq-tbl-wrap"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>🛡️ Auto-Immune Mathematical Integrity Passport</span><span class="pill {"pill-g" if ia_re["all_ok"] else "pill-r"}">{esc(ia_re["status"])} · {esc(ia_re["git_sha"])}</span></div><table class="aq-tbl"><thead><tr><th>Invariant</th><th>State</th><th>Live Audit Proof</th></tr></thead><tbody>{ia_trs}</tbody></table></div>'
                    f'<div class="aq-tbl-wrap"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>📐 ApexScreener V25 SMC Structure Breakdown</span><span class="pill pill-n">BOS · OB · FVG</span></div><table class="aq-tbl"><thead><tr><th>Symbol</th><th>Stage</th><th>Structure</th><th>Zone</th><th>Liquidity</th><th class="num">Score</th><th>Verdict</th></tr></thead><tbody>{smc_trs}</tbody></table></div>'
                    '</div>'
                )
            elif s_lbl == "Client Basket & Stress Test":
                cli_sub_opts = [
                    "1. Pitch & Proposal Simulator",
                    "2. Manual Client Portfolio (Buy / Sell / Cash)",
                    "3. All Clients Roster, Split & 5Y Proof",
                ]
                cli_mode = pill_selector("ClientMode", cli_sub_opts, key="aq_cli_sub", default_idx=0)
                roster = load_client_baskets()
                px_now_map = {s: v[1] for s, v in prices.items() if not math.isnan(v[1]) and v[1] > 0}

                if cli_mode.startswith("1."):
                    render_html(
                        '<div class="aq-card" style="margin-bottom:10px;border-left:3px solid var(--aq-accent);">'
                        '<div class="aq-card-hd"><span>💼 Client Basket Proposal Simulator (Clean Quick Sizing)</span><span class="pill pill-g">STEP 1 · CREATE / PITCH</span></div>'
                        '<div style="font-size:12px;color:var(--aq-muted);">Naye client ke liye budget daal kar exact NSE share quantities + PDF/CSV banayein (aur 1 click mein roster mein save karein). Manual Buy/Sell/Cash editing ke liye upar Tab <strong>2. Manual Client Portfolio</strong> use karein.</div>'
                        '</div>'
                    )
                    cb1, cb2, cb3, cb4 = st.columns([1.3, 1.6, 1.15, 1.15], gap="small")
                    with cb1:
                        client_label = st.text_input("Client Name / Reference", value="New Client Proposal", key="inp_cli_name")
                    with cb2:
                        basket_src = st.selectbox(
                            "Basket Selection Mode",
                            ["Replicate Active Model Top-8", "Fresh Live FPI 150 Top-8 (Today)", "Custom Client Stocks (Other Broker / Own List)"],
                            index=0,
                            key="sel_cli_src",
                        )
                    with cb3:
                        client_cash = st.number_input("Cash Basket Capital ₹", min_value=100000.0, max_value=100000000.0, step=100000.0, value=1000000.0, key="inp_sizer_cash")
                    with cb4:
                        client_opt = st.number_input("Optional Hedged Options Pool ₹", min_value=0.0, max_value=100000000.0, step=200000.0, value=float(client_cash * 2.0), key="inp_sizer_opt")

                    basket_picks = holdings
                    if basket_src.startswith("Custom"):
                        raw_cust = st.text_input(
                            "Enter Client NSE Symbols (comma-separated, up to 15 stocks — e.g. other broker call/holdings)",
                            value="RELIANCE, HDFCBANK, TCS, INFY, SUNPHARMA, TRENT",
                            key="inp_cli_custom_syms",
                        )
                        cust_list = list(dict.fromkeys(s.strip().upper().replace(".NS", "") for s in raw_cust.split(",") if s.strip()))[:15]
                        st.session_state["aq_custom_watch"] = cust_list
                        if cust_list:
                            cust_px = cached_custom_stock_quotes(tuple(cust_list))
                            cust_picks = []
                            for s_c in cust_list:
                                c_ltp, c_ind = cust_px.get(s_c, (0.0, "Custom NSE"))
                                if c_ltp > 0:
                                    cust_picks.append({"Symbol": s_c, "Industry": c_ind, "LTP": c_ltp, "Reason": "Custom Client Call / Other Broker Stock (Outside FPI 150 Model)"})
                            if cust_picks:
                                basket_picks = cust_picks
                        render_html('<div class="aq-alert"><span><strong>Custom Client Mode:</strong> FPI 150 Model untouched rahega; custom stocks ki live news Left Sidebar mein dikhengi.</span><span class="pill pill-a">ISOLATED CUSTOM BASKET</span></div>')
                    elif basket_src.startswith("Fresh"):
                        with st.spinner("Scanning live NIFTY INDIA FPI 150 rankings for fresh client basket..."):
                            fresh_sig, fresh_info = cached_fresh_fpi_scan()
                        buys_sig = fresh_sig[fresh_sig["Signal"].astype(str).str.startswith("BUY")].head(8) if not fresh_sig.empty else pd.DataFrame()
                        if not buys_sig.empty:
                            fresh_picks = []
                            for _, sr in buys_sig.iterrows():
                                sym_s = str(sr["Symbol"]).upper()
                                _, s_px, _, _, _ = prices.get(sym_s, (as_of, float(sr["Close"]), float(sr["Close"]), 0.0, 0.0))
                                sc_v = sr.get("RiskAdj_Score", "--")
                                fresh_picks.append({
                                    "Symbol": sym_s,
                                    "Industry": str(sr.get("Industry", "")),
                                    "LTP": s_px if (s_px and s_px > 0) else float(sr["Close"]),
                                    "Reason": f"Live FPI 150 ({fresh_info.get('as_of', as_of)}) | Score {sc_v} | {sr.get('Industry', '')}",
                                })
                            basket_picks = fresh_picks

                    sim_opt = cached_opt_plan("NIFTY", 5)
                    sim = simulate_client_capital(client_cash, basket_picks, client_opt, sim_opt)
                    cap_rules = get_capital_basket_rules(client_cash, len(sim["rows"]))
                    sz_trs = "".join(
                        f'<tr><td><strong>{esc(r["Symbol"])}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(r.get("Industry", ""))}</div></td>'
                        f'<td class="num">{inr(r["LTP"])}</td><td class="num"><strong>{r["Qty"]}</strong></td>'
                        f'<td class="num">{inr(r["Deployed_INR"])}</td><td class="num">{inr(r["Est_Charges_INR"])}</td>'
                        f'<td class="num">{inr(r["Idle_INR"])}</td><td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(r.get("Basis", ""))}</td></tr>'
                        for r in sim["rows"]
                    )
                    render_html(
                        f'<div class="aq-card" style="margin:6px 0 8px;border-left:3px solid var(--aq-green);">'
                        f'<div class="aq-card-hd"><span>📏 Portfolio Sizing Rulebook ({esc(cap_rules["tier"])})</span><span class="pill {cap_rules["severity"]}">{esc(cap_rules["status"])}</span></div>'
                        f'<div style="font-size:12px;color:var(--aq-muted);">{esc(cap_rules["advice"])} &nbsp;|&nbsp; <strong style="color:var(--aq-text);">1L=4–6 · 2L=8 · 5L–10L=8–10 · 25L=10–12 · 50L–1Cr=12–15 Max</strong></div>'
                        f'</div>'
                        f'<div class="aq-kpi-grid" style="margin-top:6px;">'
                        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Simulated Cash Deployment</div><div class="aq-kpi-val">{inr(sim["deployed_inr"])}</div><div class="aq-kpi-sub pos">{sim["deploy_pct"]}% deployed · Fee {inr(sim["charges_inr"])}</div></div>'
                        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Idle Cash + LiquidBees Yield</div><div class="aq-kpi-val">{inr(sim["idle_inr"])}</div><div class="aq-kpi-sub pos">Est. +{inr(sim["liquid_yr_inr"])}/yr @ 6.5%</div></div>'
                        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Scaled NIFTY Option Lots</div><div class="aq-kpi-val">{sim["opt_lots"]} Lots</div><div class="aq-kpi-sub" style="color:var(--aq-muted)">Margin {inr(sim["opt_margin_used_inr"])} · {esc(sim["opt_strategy"])}</div></div>'
                        f'<div class="aq-kpi"><div class="aq-kpi-lbl">Scaled Weekly Hedged Credit</div><div class="aq-kpi-val pos">{inr(sim["opt_weekly_credit_inr"])}</div><div class="aq-kpi-sub neg">Hard Max Loss {inr(sim["opt_max_loss_inr"])}</div></div>'
                        f'</div>'
                        '<div class="aq-tbl-wrap" style="margin-bottom:10px;"><table class="aq-tbl"><thead><tr><th>Basket Stock</th><th class="num">LTP</th><th class="num">Buy Qty</th><th class="num">Deployed ₹</th><th class="num">Discount CNC Fee</th><th class="num">Slot Idle ₹</th><th class="aq-wrap">Selection Basis</th></tr></thead>'
                        f'<tbody>{sz_trs}</tbody></table></div>'
                    )
                    with st.expander("🎯 Client Call Levels (Buy / SL / 2R–3R Target) & Mid-Month Averaging Simulator", expanded=False):
                        call_syms = [r["Symbol"] for r in sim["rows"]]
                        av1, av2, av3 = st.columns([1.4, 1.0, 1.2], gap="small")
                        with av1:
                            avg_sym = st.selectbox("Select Stock to Test Dip / Average", call_syms or ["NIFTY"], key="sel_avg_sym")
                        with av2:
                            avg_dip = st.number_input("Dip / Call Drop %", min_value=-35.0, max_value=15.0, step=1.0, value=-8.0, key="inp_avg_dip")
                        with av3:
                            avg_tranche = st.number_input("Add Capital (% of Slot)", min_value=25.0, max_value=200.0, step=25.0, value=100.0, key="inp_avg_tr")
                        rows_k = tuple((str(r["Symbol"]), int(r["Qty"]), float(r["LTP"])) for r in sim["rows"])
                        c_res = cached_calls_and_average(
                            rows_k,
                            float(client_cash),
                            str(avg_sym),
                            float(avg_dip),
                            float(avg_tranche),
                            float(cap_rules["max_stock_wt_pct"]),
                        )
                        av = c_res.get("avg_sim")
                        if av:
                            render_html(
                                f'<div class="aq-card" style="margin:6px 0 10px;border-left:3px solid var(--aq-amber);">'
                                f'<div class="aq-card-hd"><span>⚖️ Average / Buy-on-Dip Simulation ({esc(av["Symbol"])} at {avg_dip:+.0f}% Drop · ₹{av["Dip_Px"]:,.2f})</span>'
                                f'<span class="pill {av["Severity"]}">{esc(av["Verdict"])}</span></div>'
                                f'<div style="display:flex;flex-wrap:wrap;gap:8px;font-size:12px;margin-bottom:6px;">'
                                f'<span class="aq-chip">Qty: <strong>{av["Base_Qty"]} + {av["Add_Qty"]} = {av["Tot_Qty"]} sh</strong></span>'
                                f'<span class="aq-chip">Weighted Avg: <strong>₹{av["Entry0"]:,.2f} &rarr; ₹{av["New_Avg"]:,.2f}</strong> (+{av["Breakeven_Bounce_Pct"]}% bounce needed)</span>'
                                f'<span class="aq-chip">Stock Wt: <strong>{av["Old_Wt_Pct"]}% &rarr; {av["New_Wt_Pct"]}%</strong> (Tier Max {cap_rules["max_stock_wt_pct"]:.0f}%)</span>'
                                f'<span class="aq-chip">Max Loss at SL ₹{av["SL"]:,.2f}: <strong class="neg">-{inr(av["New_Loss_At_SL_INR"])}</strong></span>'
                                f'</div><div style="font-size:11.8px;color:var(--aq-muted);">{esc(av["Why"])}</div></div>'
                            )
                        c_trs = "".join(
                            f'<tr><td><strong>{esc(cl["Symbol"])}</strong></td><td class="num">{cl["Qty"]} ({cl["Wt_Pct"]}%)</td>'
                            f'<td class="num">{inr(cl["Entry"])}</td><td class="num neg"><strong>{inr(cl["SL"])}</strong> ({cl["Risk_Pct"]}%)</td>'
                            f'<td class="num pos">{inr(cl["T1_2R"])}</td><td class="num pos">{inr(cl["T2_3R"])}</td>'
                            f'<td class="num neg">-{inr(cl["Max_Port_Loss_INR"])}</td>'
                            f'<td><span class="pill {cl["Rule_Sev"]}">{esc(cl["Avg_Rule"])}</span></td></tr>'
                            for cl in c_res.get("calls", [])
                        )
                        render_html(
                            '<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
                            '<th>Stock</th><th class="num">Qty (Wt%)</th><th class="num">Entry / CMP</th>'
                            '<th class="num">ATR Hard SL</th><th class="num">Target 1 (2R)</th><th class="num">Target 2 (3R)</th>'
                            '<th class="num">SL Port Risk ₹</th><th>Dip / Avg Guardrail</th>'
                            f'</tr></thead><tbody>{c_trs}</tbody></table></div>'
                        )
                    sc_cli = compute_live_risk_scorecard(nav_df, hist_df)
                    cli_html = build_client_basket_report_html(
                        client_name=client_label,
                        basket_mode=basket_src,
                        as_of=as_of,
                        sim=sim,
                        nifty_now=nifty_now,
                        regime=regime,
                        scorecard=sc_cli,
                    )
                    cli_csv = pd.DataFrame([
                        {"Exchange": "NSE", "Symbol": r["Symbol"], "Side": "BUY", "Qty": r["Qty"], "OrderType": "CNC", "Est_LTP": r["LTP"], "Est_Value_INR": r["Deployed_INR"], "Est_Fees_INR": r["Est_Charges_INR"]}
                        for r in sim["rows"]
                    ]).to_csv(index=False)
                    dl1, dl2 = st.columns(2, gap="small")
                    with dl1:
                        st.download_button(
                            "📄 Download Client Basket Proposal (.html/PDF)",
                            data=cli_html.encode("utf-8"),
                            file_name=f"Client_Basket_{as_of}.html",
                            mime="text/html",
                            use_container_width=True,
                            key="btn_dl_cli_prop",
                        )
                    with dl2:
                        st.download_button(
                            "📊 Download Broker Execution Basket (.csv)",
                            data=cli_csv.encode("utf-8"),
                            file_name=f"Client_Basket_Orders_{as_of}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="btn_dl_cli_csv",
                        )
                    if not is_client:
                        sv1, sv2 = st.columns([2.0, 1.5], gap="small")
                        with sv1:
                            cli_tg_flag = st.checkbox("Include this client in automated Telegram Rebalance & Shock alerts", value=True, key="chk_cli_tg")
                        with sv2:
                            if st.button("💾 Save Client to Multi-Client Roster", key="btn_save_cli_roster", use_container_width=True):
                                res_sv = save_client_basket_record(
                                    client_name=client_label,
                                    mode=basket_src,
                                    cash_capital_inr=client_cash,
                                    opt_capital_inr=client_opt,
                                    sim_result=sim,
                                    as_of=as_of,
                                    telegram_alerts=cli_tg_flag,
                                    sync_github=True,
                                )
                                if res_sv.get("ok"):
                                    st.success(f"Saved {client_label} ({res_sv['count']} clients in roster | {res_sv['sync'].get('status', 'LOCAL')})")
                                    st.rerun()
                                else:
                                    st.warning(res_sv.get("msg"))

                elif cli_mode.startswith("2."):
                    render_html(
                        '<div class="aq-card" style="margin-bottom:10px;border-left:3px solid var(--aq-green);">'
                        '<div class="aq-card-hd"><span>🛠️ Manual Client Portfolio Manager (Simple Buy / Sell / Import / Cash)</span><span class="pill pill-g">STEP-BY-STEP</span></div>'
                        '<div style="font-size:12px;color:var(--aq-muted);">Confusion zero: pehle Client chunein (ya naya banayein) -> uske holdings dekhein -> seedha BUY, SELL, Existing Demat Import, ya Cash Deposit/Withdrawal karein. Sab calculation &amp; True TWRR automatic hota hai.</div>'
                        '</div>'
                    )
                    if not is_client:
                        with st.expander("➕ Naya Manual Client Add Karein (Blank Ledger with Cash)", expanded=not bool(roster)):
                            nc1, nc2, nc3 = st.columns([1.4, 1.1, 1.0], gap="small")
                            with nc1:
                                new_c_name = st.text_input("Client Full Name", placeholder="e.g. Amit Sharma 5L", key="inp_man_new_name")
                            with nc2:
                                new_c_cash = st.number_input("Starting Cash Capital ₹", min_value=10000.0, step=50000.0, value=500000.0, key="num_man_new_cash")
                            with nc3:
                                st.write("")
                                if st.button("Create Client Ledger", key="btn_man_create_cli", use_container_width=True):
                                    cr = create_manual_client(new_c_name, starting_cash_inr=float(new_c_cash), sync_github=True)
                                    if cr.get("ok"):
                                        st.success(f"Created manual client '{new_c_name}' with ₹{new_c_cash:,.0f} idle cash!")
                                        st.rerun()
                                    else:
                                        st.error(cr.get("msg", "Could not create client"))

                    if not roster:
                        st.info("Abhi koi client saved nahi hai. Upar '➕ Naya Manual Client Add Karein' ya Tab 1 se pehla client banayein.")
                    else:
                        evals_m = evaluate_all_clients_and_diffs(roster, px_now_map, holdings)
                        cli_pick_map = {f"{ev['name']} (NAV ₹{ev['live_nav_inr']:,.0f} | TWRR {ev['twrr_pct']:+.2f}%)": (ev, raw_c) for ev, raw_c in zip(evals_m, roster)}
                        sel_m_lbl = st.selectbox("Step 1 · Select Client to Manage", list(cli_pick_map.keys()), key="sel_man_client")
                        ev_m, raw_m = cli_pick_map[sel_m_lbl]
                        m_idle = float(raw_m.get("unallocated_cash_inr", 0.0))
                        m_twrr = float(ev_m.get("twrr_pct", ev_m["ret_pct"]))
                        m_pnl_cls = "pos" if ev_m["pnl_inr"] >= 0 else "neg"
                        m_tw_cls = "pos" if m_twrr >= 0 else "neg"
                        render_html(
                            f'<div class="aq-kpi-grid" style="margin:6px 0 10px;">'
                            f'<div class="aq-kpi"><div class="aq-kpi-lbl">{esc(ev_m["name"])} · Net Invested</div><div class="aq-kpi-val">{inr(ev_m["net_invested_inr"])}</div><div class="aq-kpi-sub">{len(raw_m.get("holdings", []))} Stocks · Mode: {esc(raw_m.get("mode", "Manual"))}</div></div>'
                            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Idle Available Cash</div><div class="aq-kpi-val pos">{inr(m_idle)}</div><div class="aq-kpi-sub">Ready for Manual BUY / Withdraw</div></div>'
                            f'<div class="aq-kpi"><div class="aq-kpi-lbl">Live Portfolio Value (NAV)</div><div class="aq-kpi-val">{inr(ev_m["live_nav_inr"])}</div><div class="aq-kpi-sub {m_pnl_cls}">PnL {ev_m["pnl_inr"]:+,.0f} ({ev_m["ret_pct"]:+.2f}%)</div></div>'
                            f'<div class="aq-kpi"><div class="aq-kpi-lbl">True Skill Return (TWRR)</div><div class="aq-kpi-val {m_tw_cls}">{m_twrr:+.2f}%</div><div class="aq-kpi-sub">Cashflows Logged: {ev_m.get("cf_count", 0)}</div></div>'
                            f'</div>'
                        )

                        if not is_client:
                            act_col1, act_col2 = st.columns([1.35, 1.0], gap="medium")
                            with act_col1:
                                st.markdown("**Step 2A · Buy / Sell / Import Existing Stock**")
                                tr_side = st.selectbox("Action", ["BUY (Uses Idle Cash)", "SELL (From Held Stocks)", "IMPORT_HOLD (External Demat — No Cash Debit)"], key="sel_man_side")
                                held_syms_m = [str(h["Symbol"]).upper() for h in raw_m.get("holdings", []) if int(h.get("Qty", 0)) > 0]
                                if tr_side.startswith("SELL") and held_syms_m:
                                    tr_sym = st.selectbox("Held Stock to Sell", held_syms_m, key="sel_man_sell_sym")
                                else:
                                    tr_sym = st.text_input("NSE Stock Symbol", value="HDFCBANK", key="inp_man_sym")
                                mq1, mq2 = st.columns(2, gap="small")
                                with mq1:
                                    tr_qty = st.number_input("Quantity (Shares)", min_value=1, step=1, value=10, key="num_man_qty")
                                with mq2:
                                    tr_px = st.number_input("Price ₹ (0 = Auto Live LTP)", min_value=0.0, step=10.0, value=0.0, key="num_man_px")
                                tr_note = st.text_input("Trade Note (Optional)", value="Client Manual Instruction", key="inp_man_note")
                                if st.button("✅ Apply Stock Entry to Client", key="btn_man_trade", use_container_width=True):
                                    side_code = "SELL" if tr_side.startswith("SELL") else ("IMPORT_HOLD" if tr_side.startswith("IMPORT") else "BUY")
                                    tr_res = apply_manual_client_trade(
                                        client_id=ev_m["id"],
                                        side=side_code,
                                        symbol=tr_sym,
                                        qty=int(tr_qty),
                                        price_inr=float(tr_px),
                                        note=tr_note,
                                        sync_github=True,
                                    )
                                    if tr_res.get("ok"):
                                        st.success(f"{tr_res['side']} {tr_res['symbol']} x{tr_res['qty']} @ ₹{tr_res['price_inr']:,.2f} done (Fee ₹{tr_res['fee_inr']:,.2f}). Idle Cash: ₹{tr_res['idle_cash_inr']:,.2f}")
                                        st.rerun()
                                    else:
                                        st.error(tr_res.get("msg", "Trade failed"))

                            with act_col2:
                                st.markdown("**Step 2B · Cash Deposit / Withdrawal (True TWRR)**")
                                cf_kind_m = st.selectbox("Cashflow Type", ["DEPOSIT (+ Add Capital)", "WITHDRAWAL (- Withdraw Capital)"], key="sel_cf_kind")
                                cf_amt_m = st.number_input("Amount ₹", min_value=1000.0, step=10000.0, value=50000.0, key="num_cf_amt")
                                if st.button("🔒 Lock TWRR & Update Cash", key="btn_cf_lock", use_container_width=True):
                                    cf_res = record_client_cashflow(
                                        ev_m["id"],
                                        "DEPOSIT" if cf_kind_m.startswith("DEPOSIT") else "WITHDRAWAL",
                                        float(cf_amt_m),
                                        float(ev_m["live_nav_inr"]),
                                        sync_github=True,
                                    )
                                    if cf_res.get("ok"):
                                        st.success(f"Updated Cash | True TWRR: {cf_res['twrr_pct']:+.2f}% | Idle: ₹{cf_res['new_idle_inr']:,.0f}")
                                        st.rerun()
                                    else:
                                        st.error(cf_res.get("msg", "Cashflow failed"))
                                st.write("")
                                if st.button("🗑️ Delete This Client Completely", key="btn_man_del_this", use_container_width=True):
                                    d_res = delete_client_basket_record(ev_m["id"], sync_github=True)
                                    if d_res.get("ok"):
                                        st.success(f"Deleted {ev_m['name']} from roster.")
                                        st.rerun()

                        # Show this client's live holdings cleanly
                        h_raw_list = raw_m.get("holdings", [])
                        miss_syms = tuple(str(h["Symbol"]).upper() for h in h_raw_list if str(h["Symbol"]).upper() not in px_now_map)
                        extra_px = cached_custom_stock_quotes(miss_syms) if miss_syms else {}
                        mh_rows = []
                        for h_it in h_raw_list:
                            hsym = str(h_it["Symbol"]).upper()
                            hq = int(h_it.get("Qty", 0))
                            hen = float(h_it.get("Entry_Price", 0.0))
                            hltp = float(px_now_map.get(hsym) or (extra_px.get(hsym, (0.0,))[0]) or hen)
                            hval = round(hq * hltp, 2)
                            hpnl = round(hval - (hq * hen), 2)
                            hpct = ((hltp / hen) - 1.0) * 100.0 if hen > 0 else 0.0
                            hp_cls = "pos" if hpnl >= 0 else "neg"
                            mh_rows.append(
                                f'<tr><td><strong>{esc(hsym)}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(h_it.get("Industry", "Equity"))}</div></td>'
                                f'<td class="num">{hq}</td><td class="num">{inr(hen)}</td><td class="num">{inr(hltp)}</td>'
                                f'<td class="num"><strong>{inr(hval)}</strong></td>'
                                f'<td class="num"><span class="{hp_cls}">{hpnl:+,.2f} ({hpct:+.2f}%)</span></td></tr>'
                            )
                        mh_body = "".join(mh_rows) or '<tr><td colspan="6" style="text-align:center;color:var(--aq-muted);">Abhi is client ke paas 0 shares hold hain — upar BUY ya IMPORT_HOLD karein.</td></tr>'
                        render_html(
                            f'<div class="aq-tbl-wrap" style="margin-top:10px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>📋 {esc(ev_m["name"])} · Live Holdings</span><span class="pill pill-n">Saved {esc(raw_m.get("saved_ist", ev_m["as_of"]))}</span></div>'
                            f'<table class="aq-tbl"><thead><tr><th>Symbol</th><th class="num">Qty</th><th class="num">Avg Buy ₹</th><th class="num">Live LTP ₹</th><th class="num">Current Value ₹</th><th class="num">MTM P&amp;L</th></tr></thead>'
                            f'<tbody>{mh_body}</tbody></table></div>'
                        )
                        tlog_m = raw_m.get("trade_log") or []
                        if tlog_m:
                            tl_rows = "".join(
                                f'<tr><td>{esc(tl["Timestamp_IST"])}</td><td><span class="pill {"pill-g" if tl["Side"]=="BUY" else ("pill-r" if tl["Side"]=="SELL" else "pill-n")}">{esc(tl["Side"])}</span></td>'
                                f'<td><strong>{esc(tl["Symbol"])}</strong></td><td class="num">{int(tl["Qty"])}</td><td class="num">{inr(tl["Price_INR"])}</td><td class="num">{inr(tl["Charges_INR"])}</td>'
                                f'<td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(tl.get("Note", ""))}</td></tr>'
                                for tl in reversed(tlog_m[-12:])
                            )
                            render_html(
                                f'<div class="aq-tbl-wrap" style="margin-top:10px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>🧾 {esc(ev_m["name"])} · Manual Trade Audit Log</span><span class="pill pill-g">{len(tlog_m)} ENTRIES</span></div>'
                                f'<table class="aq-tbl"><thead><tr><th>Time (IST)</th><th>Action</th><th>Symbol</th><th class="num">Qty</th><th class="num">Price ₹</th><th class="num">Fees ₹</th><th>Note</th></tr></thead><tbody>{tl_rows}</tbody></table></div>'
                            )

                else:
                    if not roster:
                        st.info("Abhi koi saved client roster mein nahi hai. Tab 1 ya Tab 2 se client add karein.")
                    else:
                        evals = evaluate_all_clients_and_diffs(roster, px_now_map, holdings)
                        r_trs_list = []
                        for ev in evals:
                            ret_cls = "pill-g" if ev["ret_pct"] >= 0 else "pill-r"
                            twrr_v = float(ev.get("twrr_pct", ev["ret_pct"]))
                            twrr_cls = "pill-g" if twrr_v >= 0 else "pill-r"
                            tg_cls = "pill-g" if ev["telegram_alerts"] else "pill-n"
                            tg_txt_badge = "TG ON" if ev["telegram_alerts"] else "OFF"
                            cf_n = int(ev.get("cf_count", 0))
                            cf_tag = f" · {cf_n} CF" if cf_n > 0 else ""
                            net_inv_v = float(ev.get("net_invested_inr", ev["cash_capital_inr"]))
                            r_trs_list.append(
                                f'<tr><td><strong>{esc(ev["name"])}</strong><div style="font-size:10.5px;color:var(--aq-muted);">{esc(ev["as_of"])} · {esc(ev["mode"][:20])}{cf_tag}</div></td>'
                                f'<td class="num">{inr(net_inv_v)}</td>'
                                f'<td class="num"><strong>{inr(ev["live_nav_inr"])}</strong></td>'
                                f'<td class="num"><span class="pill {ret_cls}">{ev["pnl_inr"]:+,.0f} ({ev["ret_pct"]:+.2f}%)</span></td>'
                                f'<td class="num"><span class="pill {twrr_cls}">{twrr_v:+.2f}%</span></td>'
                                f'<td><span class="pill {tg_cls}">{tg_txt_badge}</span></td>'
                                f'<td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(ev["diff_summary"])}</td></tr>'
                            )
                        r_trs = "".join(r_trs_list)
                        render_html(
                            f'<div class="aq-tbl-wrap" style="margin:6px 0 8px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>👥 All Saved Clients Roster, True TWRR &amp; Rebalance Diffs ({len(roster)} Clients)</span><span class="pill pill-g">DEPOSIT-PROOF TWRR</span></div>'
                            f'<table class="aq-tbl"><thead><tr><th>Client</th><th class="num">Net Invested ₹</th><th class="num">Live NAV ₹</th><th class="num">Simple PnL</th><th class="num">True TWRR</th><th>Alerts</th><th class="aq-wrap">Diff Orders vs Model Top-8</th></tr></thead>'
                            f'<tbody>{r_trs}</tbody></table></div>'
                        )
                        all_rows_export = []
                        for ev, raw_c in zip(evals, roster):
                            for d_ord in ev["diff_orders"]:
                                all_rows_export.append({"Client": ev["name"], "Action_Type": "REBALANCE_DIFF", "Side": d_ord["Side"], "Symbol": d_ord["Symbol"], "Qty": d_ord["Qty"], "Est_Px": d_ord["Est_Px"], "Value_INR": d_ord["Value_INR"]})
                            if not ev["diff_orders"]:
                                for h_c in raw_c.get("holdings", []):
                                    all_rows_export.append({"Client": ev["name"], "Action_Type": "ACTIVE_HOLD", "Side": "HOLD", "Symbol": h_c["Symbol"], "Qty": h_c["Qty"], "Est_Px": h_c.get("Entry_Price", 0.0), "Value_INR": round(int(h_c["Qty"]) * float(px_now_map.get(h_c["Symbol"], h_c.get("Entry_Price", 0.0))), 2)})
                        bulk_csv = pd.DataFrame(all_rows_export).to_csv(index=False) if all_rows_export else "Client,Message\nNone,Aligned"
                        mc1, mc2 = st.columns(2, gap="small")
                        with mc1:
                            st.download_button(
                                "📦 Download All-Clients Master CSV",
                                data=bulk_csv.encode("utf-8"),
                                file_name=f"All_Clients_Basket_Diffs_{as_of}.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="btn_dl_bulk_cli",
                            )
                        with mc2:
                            if not is_client and st.button("📲 Send Client Updates to Telegram Now", key="btn_send_cli_tg", disabled=not is_telegram_configured(), use_container_width=True):
                                tg_txt = format_clients_update_telegram(roster, holdings, px_now_map, f"Manual Client Basket Status & Diffs ({as_of})")
                                if tg_txt:
                                    tg_r = send_telegram_alert(tg_txt)
                                    st.success("Client updates sent to Telegram!") if tg_r.get("ok") else st.error(tg_r.get("reason"))
                                else:
                                    st.info("No clients have Telegram alerts enabled.")
                        if not is_client:
                            with st.expander("⚡ Safety-Locked Multi-Client Broker Split Execution", expanded=False):
                                split_preview = build_multi_client_split_tickets(evals, pin_ok=False, live_confirm=False, angel_mode="MARKET_325")
                                split_rows = split_preview.get("client_rows") or []
                                if not split_rows:
                                    st.info("Sab saved clients already Model Top-8 ke saath aligned hain — 0 split orders pending.")
                                else:
                                    sp_trs = "".join(
                                        f'<tr><td><strong>{esc(r["Client"])}</strong></td><td><span class="pill {"pill-g" if r["Side"]=="BUY" else "pill-r"}">{esc(r["Side"])}</span></td>'
                                        f'<td><strong>{esc(r["Symbol"])}</strong></td><td class="num">{int(r["Qty"])}</td>'
                                        f'<td class="num">{inr(r["Est_Px"])}</td><td class="num"><strong>{inr(r["Est_Val_INR"])}</strong></td></tr>'
                                        for r in split_rows
                                    )
                                    render_html(
                                        f'<div class="aq-tbl-wrap" style="margin-bottom:10px;"><div class="aq-card-hd" style="padding:6px 4px;"><span>Combined Client Split Preview ({len(split_rows)} Child Tickets)</span><span class="pill pill-a">{esc(split_preview["mode"])}</span></div>'
                                        f'<table class="aq-tbl"><thead><tr><th>Client</th><th>Side</th><th>Symbol</th><th class="num">Qty</th><th class="num">Est Px ₹</th><th class="num">Value ₹</th></tr></thead><tbody>{sp_trs}</tbody></table></div>'
                                    )
                                    sp1, sp2, sp3 = st.columns([1.2, 1.0, 1.2], gap="small")
                                    with sp1:
                                        sp_win = st.selectbox("Execution Window", ["3:25–3:29 PM IST Live Market", "3:31–3:40 PM IST Closing CAS", "Post-Close Queue"], key="sel_sp_win")
                                    with sp2:
                                        sp_pin = st.text_input("Safety Lock PIN", type="password", placeholder="PIN (5180)", key="inp_sp_pin")
                                    with sp3:
                                        sp_live = st.checkbox("Confirm Real Angel CNC Orders", value=False, key="chk_sp_live")
                                    sp_mode_code = "CAS_LIMIT_336" if "3:31" in sp_win else ("POSTCLOSE_350" if "Post-Close" in sp_win else "MARKET_325")
                                    expected_pin_sp = str(get_runtime_secrets().get("REBALANCE_PIN") or "5180").strip()
                                    sp_b1, sp_b2 = st.columns(2, gap="small")
                                    with sp_b1:
                                        split_csv = pd.DataFrame(split_rows).to_csv(index=False)
                                        st.download_button("📄 Download Client Split CSV", data=split_csv.encode("utf-8"), file_name=f"Multi_Client_Split_{as_of}.csv", mime="text/csv", use_container_width=True, key="btn_dl_split_csv")
                                    with sp_b2:
                                        if st.button("⚡ Execute Safety-Locked Split", key="btn_exec_split", use_container_width=True):
                                            if sp_pin.strip() != expected_pin_sp:
                                                st.error("Wrong Safety Lock PIN! Multi-client split blocked.")
                                            else:
                                                exec_sp = build_multi_client_split_tickets(evals, pin_ok=True, live_confirm=bool(sp_live), angel_mode=sp_mode_code)
                                                if exec_sp.get("executed_live"):
                                                    st.success(f"LIVE SPLIT SENT ({exec_sp['mode']}): {exec_sp['reason']}")
                                                    if is_telegram_configured():
                                                        send_telegram_alert(f"⚡ Multi-Client Split Executed ({exec_sp['mode']}): {len(split_rows)} child orders.")
                                                else:
                                                    st.info(f"DRY-RUN LOCKED ({exec_sp['mode']}): {exec_sp['reason']}")

                    bench = load_stress_benchmarks()
                    eps = bench.get("episodes", [])
                    ep_rows = "".join(
                        f'<tr><td><strong>{esc(e["episode"])}</strong></td><td>{esc(e["start"])} → {esc(e["end"])}</td>'
                        f'<td class="num"><span class="{"pos" if e["port_ret_pct"]>=0 else "neg"}">{e["port_ret_pct"]:+.2f}%</span></td>'
                        f'<td class="num"><span class="{"pos" if e["nifty_ret_pct"]>=0 else "neg"}">{e["nifty_ret_pct"]:+.2f}%</span></td>'
                        f'<td class="num neg">{e["port_maxdd_pct"]:.2f}%</td><td class="num neg">{e["nifty_maxdd_pct"]:.2f}%</td>'
                        f'<td class="num"><span class="pill {"pill-g" if e["alpha_pct"]>=0 else "pill-r"}">{e["alpha_pct"]:+.2f}%</span></td></tr>'
                        for e in eps
                    )
                    mm_ab = bench.get("midmonth_ablation", [])
                    ab_rows = "".join(
                        f'<tr><td><strong>{esc(a["rule"])}</strong></td><td class="num pos">{a["cagr_pct"]:+.2f}%</td>'
                        f'<td class="num neg">{a["max_dd_pct"]:.2f}%</td><td class="num">{a["sharpe"]:.2f}</td>'
                        f'<td class="num">{a["calmar"]:.2f}</td><td class="num">{a["worst_12m_pct"]:+.2f}%</td>'
                        f'<td class="num">{a["mid_exits"]}</td><td><span class="pill pill-n">{esc(a["verdict"])}</span></td></tr>'
                        for a in mm_ab
                    )
                    render_html(
                        '<div class="aq-card" style="margin:12px 0 10px;"><div class="aq-card-hd"><span>Verified 5Y Market Crash &amp; Mid-Month Exit Stress Backtests (FPI 150)</span><span class="pill pill-g">ACTUAL BACKTEST DATA</span></div></div>'
                        '<div class="aq-tbl-wrap" style="margin-bottom:12px;"><table class="aq-tbl"><thead><tr>'
                        '<th>Market Episode</th><th>Window</th><th class="num">FPI 150 Port %</th><th class="num">NIFTY 50 %</th>'
                        '<th class="num">Port MaxDD</th><th class="num">NIFTY MaxDD</th><th class="num">Alpha</th>'
                        f'</tr></thead><tbody>{ep_rows}</tbody></table></div>'
                        '<div class="aq-tbl-wrap"><table class="aq-tbl"><thead><tr>'
                        '<th>Mid-Month Exit / Profit Rule Backtest (2022–2026)</th><th class="num">Post-Tax CAGR</th><th class="num">MaxDD</th>'
                        '<th class="num">Sharpe</th><th class="num">Calmar</th><th class="num">Worst 12M</th><th class="num">Exits</th><th>Quant Verdict</th>'
                        f'</tr></thead><tbody>{ab_rows}</tbody></table></div>'
                    )
            elif s_lbl.startswith("Sectors"):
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
            elif s_lbl.startswith("Closed Trades"):
                if hist_df.empty:
                    render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">No closed stock positions yet.</div>')
                else:
                    htrs = [
                        f'<tr><td><strong>{esc(t["Symbol"])}</strong></td><td>{esc(t["Industry"])}</td><td>{esc(str(t["Entry_Date"])[:10])}</td><td>{esc(str(t["Exit_Date"])[:10])}</td><td class="num">{int(t["Qty"])}</td><td class="num">{inr(float(t["Entry_Price"]))}</td><td class="num">{inr(float(t["Exit_Price"]))}</td><td class="num">{inr(float(t["Total_Charges_INR"]))}</td><td class="num"><span class="pill {"pill-g" if float(t["Realized_PnL_INR"])>=0 else "pill-r"}">{float(t["Realized_PnL_INR"]):+,.2f} ({sgn_pct(float(t["Net_Ret_Pct"]))})</span></td><td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(t.get("Exit_Reason",""))}</td></tr>'
                        for _, t in hist_df.iterrows()
                    ]
                    render_html(f'<div class="aq-tbl-wrap" style="margin-top:8px;"><table class="aq-tbl"><thead><tr><th>Symbol</th><th>Industry</th><th>Entry</th><th>Exit</th><th class="num">Qty</th><th class="num">Entry ₹</th><th class="num">Exit ₹</th><th class="num">Charges</th><th class="num">Realized PnL</th><th>Exit Reason</th></tr></thead><tbody>{"".join(htrs)}</tbody></table></div>')
            else:
                px_tax_map = {s: v[1] for s, v in prices.items() if not math.isnan(v[1]) and v[1] > 0}
                tx = analyze_portfolio_tax_lots(ledger_df, hist_df, px_tax_map, as_of_str=as_of)
                st_cls = "pos" if tx["realized_stcg_inr"] >= 0 else "neg"
                unr_st_cls = "pos" if tx["unrealized_stcg_inr"] >= 0 else "neg"
                tx_lots = tx.get("lots") or []
                lot_rows = []
                for lt in tx_lots:
                    net_cls = "pos" if lt["Unrealized_Net_INR"] >= 0 else "neg"
                    cls_pill = "pill-g" if lt["Class"].startswith("LTCG") else "pill-n"
                    lot_rows.append(
                        f'<tr><td><strong>{esc(lt["Symbol"])}</strong></td><td>{esc(lt["Entry_Date"])}</td>'
                        f'<td class="num">{int(lt["Qty"])}</td><td class="num">{int(lt["Held_Days"])}d</td>'
                        f'<td><span class="pill {cls_pill}">{esc(lt["Class"])}</span></td>'
                        f'<td class="num">{int(lt["Days_To_LTCG"])}d</td>'
                        f'<td class="num"><span class="{net_cls}">{lt["Unrealized_Net_INR"]:+,.2f}</span></td>'
                        f'<td class="num">{lt["Est_Tax_Impact_INR"]:+,.2f}</td>'
                        f'<td><span class="pill {lt["Severity"]}">{esc(lt["Tax_Action"])}</span></td></tr>'
                    )
                cfg_t = tx.get("tax_config") or load_tax_charges_config()
                lot_tbl_body = "".join(lot_rows) or '<tr><td colspan="9" style="color:var(--aq-muted);text-align:center;">No open lots to harvest.</td></tr>'
                render_html(
                    f'<div class="aq-kpi-grid" style="margin-top:8px;">'
                    f'<div class="aq-kpi"><div class="aq-kpi-lbl">{esc(tx["fy_label"])} Realized Gains ({tx["days_to_fy_end"]}d to Mar 31)</div>'
                    f'<div class="aq-kpi-val {st_cls}">₹{tx["realized_stcg_inr"]:+,.0f}</div>'
                    f'<div class="aq-kpi-sub">STCG ({cfg_t["stcg_pct"]:g}%) · Realized LTCG ₹{tx["realized_ltcg_inr"]:,.0f}</div></div>'
                    f'<div class="aq-kpi"><div class="aq-kpi-lbl">LTCG ₹{float(cfg_t["ltcg_exempt_inr"])/100000.0:.2f}L 0% Exempt Left</div>'
                    f'<div class="aq-kpi-val pos">{inr(tx["ltcg_exempt_rem_inr"])}</div>'
                    f'<div class="aq-kpi-sub">{cfg_t["ltcg_pct"]:g}% applies only above ₹{float(cfg_t["ltcg_exempt_inr"])/100000.0:.2f}L/FY</div></div>'
                    f'<div class="aq-kpi"><div class="aq-kpi-lbl">Unrealized MTM STCG Lots</div>'
                    f'<div class="aq-kpi-val {unr_st_cls}">₹{tx["unrealized_stcg_inr"]:+,.0f}</div>'
                    f'<div class="aq-kpi-sub">LTCG Unrealized ₹{tx["unrealized_ltcg_inr"]:+,.0f}</div></div>'
                    f'<div class="aq-kpi"><div class="aq-kpi-lbl">{cfg_t["stcg_pct"]:g}% STCL Harvest Shield</div>'
                    f'<div class="aq-kpi-val pos">{inr(tx["potential_stcg_shield_inr"])}</div>'
                    f'<div class="aq-kpi-sub">Loss Pool ₹{tx["harvest_loss_pool_inr"]:,.0f} · Est Tax {inr(tx["est_fy_tax_inr"])}</div></div>'
                    f'</div>'
                    f'<div class="aq-tbl-wrap" style="margin:6px 0 14px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>🧾 India FY Tax-Lot Harvester ({cfg_t["stcg_pct"]:g}% STCG vs {cfg_t["ltcg_pct"]:g}% LTCG · {esc(cfg_t["fy_regime"])})</span><span class="pill pill-g">BEFORE MARCH 31</span></div>'
                    f'<table class="aq-tbl"><thead><tr><th>Symbol</th><th>Entry</th><th class="num">Qty</th><th class="num">Held</th><th>Tax Class</th><th class="num">To LTCG</th><th class="num">Net MTM ₹</th><th class="num">Tax Impact ₹</th><th>Harvester Action</th></tr></thead>'
                    f'<tbody>{lot_tbl_body}</tbody></table></div>'
                    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin-top:8px;">'
                    '<div class="aq-card"><div class="aq-card-hd"><span>1. Cash Stock Selection Basis</span><span class="pill pill-g">ENTRY</span></div>'
                    '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                    '<li><strong style="color:var(--aq-text);">Universe:</strong> NIFTY INDIA FPI 150 + &ge; 252 trading days age.</li>'
                    '<li><strong style="color:var(--aq-text);">Regime:</strong> NIFTY 50 &gt; EMA(200), warna 100% Cash.</li>'
                    '<li><strong style="color:var(--aq-text);">Leading Sector + Rank:</strong> Sector &gt; EMA200 &amp; RS+, ranked by 126D Ret / 63D Vol (Max 2/sector).</li></ul></div>'
                    '<div class="aq-card"><div class="aq-card-hd"><span>2. Exit &amp; Discount Broker Costing (Current Regime)</span><span class="pill pill-a">EXIT</span></div>'
                    '<ul style="padding-left:18px;font-size:12.5px;line-height:1.75;color:var(--aq-muted);">'
                    f'<li><strong style="color:var(--aq-text);">CNC Cash:</strong> ₹0 Brokerage + {cfg_t["cnc_stt_pct"]:g}% STT B/S + {cfg_t["cnc_stamp_buy_pct"]:g}% Stamp (Buy) + NSE/SEBI/18% GST + 3 bps slip + <strong>₹{cfg_t["cdsl_dp_inr"]:g} CDSL DP</strong>/SELL.</li>'
                    f'<li><strong style="color:var(--aq-text);">Options (Finance Act 2026):</strong> ₹{cfg_t["opt_brok_per_leg"]:g}/leg + <strong>{cfg_t["opt_stt_sell_pct"]:g}% Option Sell STT</strong> + {cfg_t["opt_exch_txn_pct"]:g}% NSE Txn · Post-Tax 5Y Proof: +34.88% CAGR.</li></ul></div></div>'
                )
                if not is_client:
                    with st.expander("⚖️ Budget 2027-28 Ready: Edit STCG / LTCG / STT Rates (Instant Recalculation)", expanded=False):
                        bc1, bc2, bc3, bc4 = st.columns(4, gap="small")
                        with bc1:
                            b_stcg = st.number_input("STCG Rate %", min_value=0.0, max_value=50.0, step=0.5, value=float(cfg_t["stcg_pct"]), key="b_cfg_stcg")
                        with bc2:
                            b_ltcg = st.number_input("LTCG Rate %", min_value=0.0, max_value=50.0, step=0.5, value=float(cfg_t["ltcg_pct"]), key="b_cfg_ltcg")
                        with bc3:
                            b_ex = st.number_input("LTCG Exempt ₹", min_value=0.0, max_value=1000000.0, step=25000.0, value=float(cfg_t["ltcg_exempt_inr"]), key="b_cfg_ex")
                        with bc4:
                            b_ostt = st.number_input("Option Sell STT %", min_value=0.0, max_value=2.0, step=0.01, value=float(cfg_t["opt_stt_sell_pct"]), key="b_cfg_ostt")
                        bc5, bc6, bc7 = st.columns([1.0, 1.8, 1.2], gap="small")
                        with bc5:
                            b_cstt = st.number_input("CNC Delivery STT %", min_value=0.0, max_value=2.0, step=0.01, value=float(cfg_t["cnc_stt_pct"]), key="b_cfg_cstt")
                        with bc6:
                            b_fyr = st.text_input("Active Regime Label", value=str(cfg_t["fy_regime"]), key="b_cfg_fyr")
                        with bc7:
                            st.write("")
                            if st.button("💾 Save Budget Tax & STT", key="btn_save_budget_tax", use_container_width=True):
                                res_txs = save_tax_charges_config({
                                    "fy_regime": b_fyr.strip() or "Custom Budget Override",
                                    "stcg_pct": float(b_stcg),
                                    "ltcg_pct": float(b_ltcg),
                                    "ltcg_exempt_inr": float(b_ex),
                                    "opt_stt_sell_pct": float(b_ostt),
                                    "cnc_stt_pct": float(b_cstt),
                                })
                                st.success(f"Saved live tax/STT config: {res_txs['status']}")
                                st.rerun()

        elif a_idx == 2:  # Options (0% Naked)
            _render_options_desk(pools, theme, is_client=is_client)

    # ==================== TAB 2: POSITIONS ====================
    elif p_idx == 2:
        if pos_mode == "Stocks (Cash)":
            _render_positions_table(holdings, neutral_mode=is_neutral)
        else:
            eval_p_opt = evaluate_open_option_positions(auto_close=False)
            open_p_rows = eval_p_opt.get("open_rows") or []
            if open_p_rows:
                m_trs_p = "".join(
                    f'<tr><td><strong>{esc(m["Trade_ID"])}</strong></td><td><strong>{esc(m["Underlying"])}</strong></td><td>{esc(m["Strategy"])}</td><td>{esc(m["Expiry"])}</td><td class="num">{m["Spot_Now"]:,.1f}</td><td class="num">{inr(m["Credit_INR"])}</td><td class="num neg">{inr(m["SL_Trigger_INR"])}</td><td class="num"><span class="pill {"pill-g" if m["Live_Net_MTM"]>=0 else "pill-r"}">{m["Live_Net_MTM"]:+,.2f}</span></td><td class="num">{inr(m["Margin_INR"])}</td></tr>'
                    for m in open_p_rows
                )
                render_html('<div class="aq-tbl-wrap" style="margin-top:8px;"><div class="aq-card-hd" style="padding:8px 6px 6px;"><span>Active Algo Hedged Option Positions (0% Naked · Autonomous)</span><span class="pill pill-g">AUTO SL 1.6x</span></div><table class="aq-tbl"><thead><tr><th>Trade ID</th><th>Symbol</th><th>Strategy</th><th>Expiry</th><th class="num">Spot</th><th class="num">Credit ₹</th><th class="num">SL Trigger</th><th class="num">Live Net MTM</th><th class="num">Margin</th></tr></thead><tbody>' + m_trs_p + '</tbody></table></div>')
            else:
                op_now = cached_opt_plan("NIFTY", 5)
                legs_p_s = " | ".join(f"{l['Side']} {int(l['Strike'])}{l['Kind']}" for l in op_now.get("legs", [])) or "--"
                render_html(
                    f'<div class="aq-card" style="margin-top:8px;border-left:4px solid var(--aq-accent);">'
                    f'<div class="aq-card-hd"><span>🤖 Autonomous Options Algo Desk — Standby Until Next Entry Cycle (0 Open)</span><span class="pill pill-g">0% NAKED</span></div>'
                    f'<div style="font-size:12.5px;color:var(--aq-muted);line-height:1.65;">'
                    f'Queued Algo Setup: <strong style="color:var(--aq-text);">{esc(op_now["strategy"])}</strong> (Expiry {esc(op_now.get("chain_expiry", "--"))}) · Legs: <strong style="color:var(--aq-text);">{esc(legs_p_s)}</strong><br>'
                    f'Est. Credit: <strong class="pos">+{inr(op_now["net_credit_inr"])}</strong> · Max Risk Cap: <strong class="neg">-{inr(op_now["max_loss_inr"])}</strong> · Risk:Reward <strong>1 : {op_now.get("risk_reward_ratio", "--")}</strong><br>'
                    f'Cloud Guardian Mon–Fri NSE market hours (09:25–15:25 IST) mein automatically entry aur 30m SL/Expiry tracking run karta hai.'
                    f'</div></div>'
                )

    # ==================== TAB 3: ORDERS ====================
    elif p_idx == 3:
        if ord_mode.startswith("Stocks"):
            if ob_df.empty:
                render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">No stock orders logged yet.</div>')
            else:
                otrs = [
                    f'<tr><td style="color:var(--aq-muted);">{esc(o["Order_ID"])}</td><td>{esc(o["Timestamp_IST"])}</td><td><span class="pill {"pill-g" if str(o["Side"])=="BUY" else "pill-r"}">{esc(o["Side"])}</span></td><td><strong>{esc(o["Symbol"])}</strong></td><td class="num">{int(o["Qty"])}</td><td class="num">{inr(float(o["Price_INR"]))}</td><td class="num">{inr(float(o["Gross_INR"]))}</td><td class="num">{inr(float(o["CNC_Charges_INR"]))}</td><td class="num"><strong>{inr(float(o["Net_INR"]))}</strong></td><td><span class="pill pill-g">{esc(o["Status"])}</span></td><td class="aq-wrap" style="color:var(--aq-muted);font-size:11.5px;">{esc(o["Reason"])}</td></tr>'
                    for _, o in ob_df.iloc[::-1].iterrows()
                ]
                render_html(f'<div class="aq-tbl-wrap" style="margin-top:8px;"><table class="aq-tbl"><thead><tr><th>Order ID</th><th>Timestamp (IST)</th><th>Side</th><th>Symbol</th><th class="num">Qty</th><th class="num">Avg Price</th><th class="num">Gross ₹</th><th class="num">Charges</th><th class="num">Net ₹</th><th>Status</th><th>Order Reason / Basis</th></tr></thead><tbody>{"".join(otrs)}</tbody></table></div>')
        else:
            if opt_ledger_df.empty:
                render_html('<div class="aq-card" style="margin-top:8px;color:var(--aq-muted);font-size:13px;">Abhi Option Algo cycle ne koi trade execute nahi ki hai — agle NSE trading window mein Cloud Guardian automatically 0% Naked Weekly Spread enter karega.</div>')
            else:
                render_html('<div class="aq-tbl-wrap" style="margin-top:8px;">' + opt_ledger_df.iloc[::-1].to_html(index=False, classes="aq-tbl") + '</div>')

    # ==================== TAB 4: MONEY (2 STRICTLY DIVIDED LEDGERS) ====================
    elif p_idx == 4:
        render_html('<div class="aq-card" style="margin-bottom:12px;"><div class="aq-card-hd"><span>Money &amp; Ledger Division — Stocks (Cash) vs Options (Hedged)</span><span class="pill pill-g">2 SEPARATE LEDGERS · ZERO MIXING</span></div><div style="font-size:12.2px;color:var(--aq-muted);">Dono strategies ke funds aur ledgers bilkul alag track hote hain: left side sirf Cash Stocks FPI 150 ka hisaab hai, right side sirf Hedged Options ka.</div></div>')

        tc_m = load_tax_charges_config()
        col_cash, col_opt = st.columns(2, gap="medium")

        with col_cash:
            new_stk = float(pools["stocks_cash_inr"]) if is_client else st.number_input("1. Stocks (Cash FPI 150) Allocated Capital ₹", min_value=0.0, step=25000.0, value=float(pools["stocks_cash_inr"]), key="inp_stk")
            realized_stk = float(hist_df["Realized_PnL_INR"].sum()) if not hist_df.empty and "Realized_PnL_INR" in hist_df.columns else 0.0
            render_html(
                f'<div class="aq-card" style="margin-top:8px;">'
                f'<div class="aq-card-hd"><span>Stocks (Cash) Ledger Breakdown</span><span class="pill pill-g">FPI 150 CNC</span></div>'
                f'<div class="aq-watch-row"><span>Allocated Capital Pool</span><strong>{inr(new_stk)}</strong></div>'
                f'<div class="aq-watch-row"><span>Deployed in {len(holdings)} Holdings</span><strong>{inr(tot_stock)}</strong></div>'
                f'<div class="aq-watch-row"><span>Idle Cash Balance</span><strong class="pos">{inr(tot_idle)}</strong></div>'
                f'<div class="aq-watch-row"><span>Unrealized + Realized P&amp;L</span><strong class="{"pos" if (nav_pnl+realized_stk)>=0 else "neg"}">{nav_pnl+realized_stk:+,.2f}</strong></div>'
                f'<div class="aq-watch-row"><span>CNC Charges Paid</span><strong>{inr(tot_cost)}</strong></div>'
                f'<div style="font-size:11.5px;color:var(--aq-muted);margin-top:10px;line-height:1.6;">'
                f'<strong>Costing ({esc(tc_m["fy_regime"])}):</strong> ₹0 Brokerage · {tc_m["cnc_stt_pct"]:g}% STT B/S · {tc_m["cnc_stamp_buy_pct"]:g}% Stamp · NSE/SEBI/18% GST · 3 bps slip · <strong>₹{tc_m["cdsl_dp_inr"]:g} CDSL DP</strong> (+ {tc_m["stcg_pct"]:g}% STCG).'
                f'</div></div>'
            )

        with col_opt:
            new_opt = float(pools["options_hedged_inr"]) if is_client else st.number_input("2. Options (0% Naked Hedged) Allocated Capital ₹", min_value=0.0, step=25000.0, value=float(pools["options_hedged_inr"]), key="inp_opt")
            opt_used = float(opt_ledger_df[opt_ledger_df["Status"] == "OPEN"]["Margin_Used_INR"].sum()) if not opt_ledger_df.empty and "Status" in opt_ledger_df.columns else 0.0
            opt_realized = float(opt_ledger_df["Realized_PnL_INR"].sum()) if not opt_ledger_df.empty and "Realized_PnL_INR" in opt_ledger_df.columns else 0.0
            opt_free = max(0.0, float(new_opt) - opt_used)
            render_html(
                f'<div class="aq-card" style="margin-top:8px;">'
                f'<div class="aq-card-hd"><span>Options (Hedged) Ledger Breakdown</span><span class="pill pill-a">0% NAKED</span></div>'
                f'<div class="aq-watch-row"><span>Allocated Option Pool</span><strong>{inr(new_opt)}</strong></div>'
                f'<div class="aq-watch-row"><span>Blocked Spread Margin</span><strong>{inr(opt_used)}</strong></div>'
                f'<div class="aq-watch-row"><span>Free Available Margin</span><strong class="pos">{inr(opt_free)}</strong></div>'
                f'<div class="aq-watch-row"><span>Options Realized P&amp;L</span><strong class="{"pos" if opt_realized>=0 else "neg"}">{opt_realized:+,.2f}</strong></div>'
                f'<div class="aq-watch-row"><span>Ledger File</span><strong>option_paper_ledger.csv</strong></div>'
                f'<div style="font-size:11.5px;color:var(--aq-muted);margin-top:10px;line-height:1.6;">'
                f'<strong>Costing ({esc(tc_m["fy_regime"])}):</strong> ₹{tc_m["opt_brok_per_leg"]:g}/leg brokerage · <strong>{tc_m["opt_stt_sell_pct"]:g}% STT sell prem</strong> · {tc_m["opt_exch_txn_pct"]:g}% NSE Txn · {tc_m["opt_stamp_buy_pct"]:g}% Stamp · 18% GST + slippage.'
                f'</div></div>'
            )

        if not is_client:
            updated_pools = {"stocks_cash_inr": float(new_stk), "options_hedged_inr": float(new_opt)}
            sync_badge = "GITHUB_SYNCED (Permanent Cloud Persistence)" if is_github_sync_configured() else "LOCAL_ONLY (Add GITHUB_TOKEN in Streamlit Secrets for Cloud Reboot Persistence)"
            if updated_pools != pools:
                st.session_state["aq_pools"] = updated_pools
                payload = json.dumps({**updated_pools, "notes": "Strict capital isolation: Stocks Cash FPI 150 and Hedged Options pools & ledgers never mix."}, indent=2)
                res_sync = save_repo_file("backtests/funds_allocation.json", payload, f"Update capital pools: Cash={int(new_stk)}, Opt={int(new_opt)}")
                st.info(f"Pool Save Status: {res_sync['status']}")
            else:
                st.caption(f"Persistence Mode: {sync_badge}")

    # ==================== TAB 5: QUANT CIO INSTITUTIONAL COPILOT ====================
    elif not is_client and p_idx == 5:
        caps = get_jarvis_capabilities()
        sess_key = st.session_state.get("jarvis_api_key", "")
        has_any_llm = bool(caps["llm_ready"] or str(sess_key).strip())
        brain_badge = f"LIVE LLM + {caps['tool_count']} QUANT TOOLS" if has_any_llm else f"{caps['tool_count']}-TOOL DETERMINISTIC QUANT ENGINE"
        brain_pill = "pill-g" if has_any_llm else "pill-a"
        render_html(
            f'<div class="aq-card" style="margin-bottom:10px;">'
            f'<div class="aq-card-hd"><span>📊 Quant CIO — Institutional Desk Copilot ({caps["tool_count"]} Live Tools Wired)</span><span class="pill {brain_pill}">{brain_badge}</span></div>'
            f'<div style="font-size:12.2px;color:var(--aq-muted);line-height:1.55;">'
            f'Zero-fluff copilot: har sawaal par real-time Cash + Options Ledgers, ATR/SMC/Valuation, Mid-Month Shocks, NSE 45D Events, Tax Harvester, True TWRR, Auto-Immune Audit aur Daily IST News Archive verify karta hai.'
            f'</div></div>'
        )

        with st.expander("🔑 Connect Optional LLM Brain (Gemini / Groq / OpenAI — Collapsed by Default)", expanded=False):
            jc1, jc2 = st.columns([1.0, 2.2], gap="small")
            with jc1:
                prov_hint = st.selectbox("LLM Provider", ["AUTO", "GEMINI", "GROQ", "OPENAI"], key="jarvis_provider")
            with jc2:
                st.text_input(
                    "Paste API Key (Session memory only — never written to Git)",
                    type="password",
                    placeholder="AIza... (Gemini) | gsk_... (Groq) | sk-... (OpenAI)",
                    key="jarvis_api_key",
                )
            st.caption(
                f"Configured Secrets -> Gemini: {'YES ✅' if caps['gemini'] else 'NO'} · "
                f"Groq: {'YES ✅' if caps['groq'] else 'NO'} · "
                f"OpenAI: {'YES ✅' if caps['openai'] else 'NO'} · "
                f"Zero-Key mode mein bhi {caps['tool_count']} live deterministic quant tools active hain."
            )

        if "jarvis_msgs" not in st.session_state:
            st.session_state["jarvis_msgs"] = []

        q_prompts = [
            ("📊 Combined Desk Brief", "Give combined desk brief (Cash NAV + Options Pool + Alpha vs NIFTY + next rebalance)."),
            ("⚠️ Shock & 45D Events", "Scan all open holdings for mid-month shocks, RVOL spikes, upcoming Budget/Fed/RBI events & Q3 results."),
            ("🛡️ Active Options & UOA", "Check active open option trade MTM, Time Machine odds, and holdings UOA Option Chain pulse."),
            ("🔄 Top-12 & Rebal Basket", "Show Top-12 FPI 150 scanner rankings and exact Month-End Keep/Sell/Buy rebalance basket."),
            ("🧾 Budget Tax & Harvester", "Audit live FY STCG/LTCG tax lots, Finance Act 2026 0.15% option STT, and March 31 harvest shield."),
            ("🧮 What-If & 5Y Stress", "Simulate adding 5 lakh cash & 2 option lots and summarize 5Y OOS stress benchmarks + ablation."),
            ("📰 Today's Risk News Log", "Show negative and high-impact headlines from today's verified news archive."),
            ("🩺 Auto-Immune Integrity", "Run Auto-Immune 5-check mathematical integrity audit across Cash and Options."),
        ]
        q_cols = st.columns(4, gap="small")
        pending_q = ""
        for idx_q, (btn_lbl, q_txt) in enumerate(q_prompts):
            with q_cols[idx_q % 4]:
                if st.button(btn_lbl, key=f"btn_jarvis_q_{idx_q}", use_container_width=True):
                    pending_q = q_txt

        if st.session_state["jarvis_msgs"]:
            qc_1, qc_2 = st.columns([3.2, 1.0], gap="small")
            with qc_2:
                if st.button("🗑️ Clear Conversation", key="btn_jarvis_clear", use_container_width=True):
                    st.session_state["jarvis_msgs"] = []
                    st.rerun()

        for msg in st.session_state["jarvis_msgs"]:
            role = msg.get("role", "assistant")
            with st.chat_message(role):
                st.markdown(msg.get("content", ""))
                if role == "assistant" and msg.get("engine"):
                    tools_str = ", ".join(msg.get("tools_used") or []) or "none"
                    st.caption(f"Engine: {msg['engine']} · Verified Tools: {tools_str}")
                    if msg.get("llm_error"):
                        st.warning(f"LLM key fallback notice ({msg['llm_error']}) — answered using verified local Quant Tools.")

        typed_q = st.chat_input("Quant CIO se poochein (e.g. 'LAURUSLABS shock & SL', 'active option MTM', 'Budget & March tax audit')", key="jarvis_chat_in")
        final_q = (typed_q or pending_q or "").strip()
        if final_q:
            st.session_state["jarvis_msgs"].append({"role": "user", "content": final_q})
            with st.spinner("Quant CIO executing live desk tools..."):
                j_res = ask_jarvis(
                    final_q,
                    history=st.session_state["jarvis_msgs"][:-1],
                    session_api_key=str(st.session_state.get("jarvis_api_key", "")),
                    provider_hint=str(st.session_state.get("jarvis_provider", "AUTO")),
                )
            st.session_state["jarvis_msgs"].append({
                "role": "assistant",
                "content": j_res["answer"],
                "tools_used": j_res.get("tools_used", []),
                "engine": j_res.get("engine", "Quant CIO"),
                "llm_error": j_res.get("llm_error", ""),
            })
            st.rerun()


def render_news_events_sidebar(open_syms: tuple[str, ...]) -> None:
    """Left sidebar rail showing Major Macro Events, Corp Results & Stock Catalyst News."""
    macro_info = assess_option_event_risk(cal_dte=45)
    ev_win = macro_info.get("events_in_window") or macro_info.get("upcoming_events") or []
    today_ev_d = ist_now().date()
    hols = macro_info.get("holidays_in_window") or []
    custom_sb = tuple(st.session_state.get("aq_custom_watch") or ())
    watch_all_sb = tuple(dict.fromkeys(list(open_syms) + list(custom_sb)))
    corp_evs = cached_sidebar_corp_events(watch_all_sb)
    news_hits = cached_news_alerts(watch_all_sb)

    with st.sidebar:
        sb_lbl = f"{len(open_syms)} HOLD + {len(custom_sb)} CUSTOM" if custom_sb else f"{len(open_syms)} TOP SLOTS"
        render_html(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<strong style="font-size:13.5px;color:var(--aq-text);">Live Events &amp; News Rail</strong>'
            f'<span class="pill pill-n">{sb_lbl}</span>'
            f'</div>'
        )

        macro_rows = []
        for ev in ev_win[:4]:
            m_cls = "pill-r" if ev.get("impact") == "HIGH_BLOCK" else "pill-a"
            d_away = ev.get("days_away")
            if d_away is None and ev.get("date"):
                try:
                    d_away = (date.fromisoformat(str(ev["date"])[:10]) - today_ev_d).days
                except Exception:
                    d_away = "--"
            macro_rows.append(
                f'<div class="aq-watch-row" style="padding:7px 2px;">'
                f'<div><strong style="font-size:11.5px;">{esc(ev["name"][:28])}</strong>'
                f'<div style="font-size:10.5px;color:var(--aq-muted);">{esc(ev["date"])}</div></div>'
                f'<span class="pill {m_cls}">{d_away}d</span></div>'
            )
        if hols:
            h0 = hols[0]
            h_dt = str(h0.get("date", ""))
            h_nm = str(h0.get("name", "Holiday"))[:24]
            macro_rows.append(
                f'<div class="aq-watch-row" style="padding:7px 2px;">'
                f'<div><strong style="font-size:11.5px;">NSE Holiday: {esc(h_nm)}</strong>'
                f'<div style="font-size:10.5px;color:var(--aq-muted);">{esc(h_dt)}</div></div>'
                f'<span class="pill pill-n">CLOSED</span></div>'
            )
        macro_body = "".join(macro_rows) or '<div style="font-size:11.5px;color:var(--aq-muted);">No major macro shocks in 45D.</div>'
        render_html(
            f'<div class="aq-card" style="padding:12px 13px;margin-bottom:10px;">'
            f'<div class="aq-card-hd" style="margin-bottom:8px;"><span>🏛️ Major Events (45D)</span><span class="pill pill-r">GUARD</span></div>'
            f'{macro_body}</div>'
        )

        corp_rows = "".join(
            f'<div class="aq-watch-row" style="padding:7px 2px;">'
            f'<div><strong style="font-size:11.5px;">{esc(c["Symbol"])}</strong>'
            f'<div style="font-size:10.5px;color:var(--aq-muted);">{esc(c["Event"][:28])}</div></div>'
            f'<span class="pill {"pill-r" if c["Impact"]=="HIGH_BLOCK" else "pill-a"}">{c["Days_Left"]}d</span></div>'
            for c in corp_evs[:5]
        ) or '<div style="font-size:11.5px;color:var(--aq-muted);">No results / ex-dates in 21D.</div>'
        render_html(
            f'<div class="aq-card" style="padding:12px 13px;margin-bottom:10px;">'
            f'<div class="aq-card-hd" style="margin-bottom:8px;"><span>📅 Stock Results (21D)</span><span class="pill pill-a">CAL</span></div>'
            f'{corp_rows}</div>'
        )

        news_rows = []
        for n in news_hits[:10]:
            headline = n["Title"].rsplit(" - ", 1)[0][:66]
            news_rows.append(
                f'<div class="aq-watch-row" style="padding:8px 2px;display:block;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
                f'<strong style="font-size:11.5px;">{esc(n["Symbol"])}</strong>'
                f'<span class="pill {esc(n["Severity"])}">{esc(n["Tag"])}</span></div>'
                f'<a href="{esc(n["Link"])}" target="_blank" style="font-size:11.5px;font-weight:700;color:var(--aq-text);text-decoration:none;line-height:1.38;display:block;">{esc(headline)}</a>'
                f'</div>'
            )
        news_body = "".join(news_rows) or '<div style="font-size:11.5px;color:var(--aq-muted);">No flagged catalyst headlines in last 7D.</div>'
        render_html(
            f'<div class="aq-card" style="padding:12px 13px;">'
            f'<div class="aq-card-hd" style="margin-bottom:8px;"><span>📰 Holdings News (7D)</span><span class="pill pill-g">LIVE RSS</span></div>'
            f'{news_body}</div>'
        )


def main() -> None:
    if not LEDGER_CSV.exists():
        st.error("paper_ledger.csv not found. Commit backtests/*.csv to GitHub first.")
        return

    try:
        view_param = str(st.query_params.get("view", "")).strip().lower()
        neut_param = str(st.query_params.get("neutral", "")).strip().lower()
    except Exception:
        view_param, neut_param = "", ""
    is_client = view_param == "client"
    is_neutral = neut_param in ("1", "true", "yes")

    active_theme = st.session_state.get("aq_theme_pill") or "Obsidian Dark"
    t = inject_theme_css(active_theme)

    try:
        ldg_sb = pd.read_csv(LEDGER_CSV)
        open_sb_syms = tuple(ldg_sb[ldg_sb["Status"] == "OPEN"]["Symbol"].astype(str).tolist())
    except Exception:
        open_sb_syms = ()
    render_news_events_sidebar(open_sb_syms)

    c_brand, c_th, c_auto, c_rf = st.columns([2.2, 4.8, 0.7, 0.9], gap="small", vertical_alignment="center")
    with c_brand:
        sub_badge = 'Read-Only Client Audit View' if is_client else 'Stocks Cash · Hedged Options'
        if is_neutral:
            sub_badge += ' · Analytical Mode'
        render_html(
            f'<div id="aq-brand-hdr" style="display:flex;align-items:center;gap:11px;padding:2px 0 8px;">'
            f'<div style="width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,{t["green"]},{t["accent"]});display:flex;align-items:center;justify-content:center;color:#fff;font-weight:800;font-size:13.5px;font-family:\'Plus Jakarta Sans\',sans-serif;">AQ</div>'
            f'<div><div style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:17px;font-weight:700;letter-spacing:-0.02em;color:{t["text"]};">Algo Quant Terminal</div>'
            f'<div style="font-size:11px;color:{t["muted"]};">{sub_badge}</div></div>'
            f'</div>'
        )
    with c_th:
        theme_choice = pill_selector("Theme", list(THEMES.keys()), key="aq_theme_pill", default_idx=0)
    with c_auto:
        auto_live = st.checkbox("Live 60s", value=True)
    with c_rf:
        if st.button("🔄 Refresh", use_container_width=False):
            st.cache_data.clear()

    if auto_live and _is_nse_live_now() and hasattr(st, "fragment"):
        @st.fragment(run_every=60)
        def _live_frag() -> None:
            render_dashboard_body(theme_choice, is_client=is_client, is_neutral=is_neutral)

        _live_frag()
    else:
        render_dashboard_body(theme_choice, is_client=is_client, is_neutral=is_neutral)


if __name__ == "__main__":
    main()
