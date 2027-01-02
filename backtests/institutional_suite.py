"""Institutional Quant Analytics, Mid-Month Risk Guard, Client Sizer & Reporting.

Provides zero-bloat backend helpers for:
1. Mid-Month Crash / Trend-Break / Parabolic Spike Watchdog + PIN-gated Trim/Exit.
2. Dynamic Idle/Defensive Cash (`LIQUIDBEES` 6.5% p.a.) Yield Overlay.
3. Live Risk Scorecard (Beta, Win Rate, Profit Factor, Sharpe/Sortino/Calmar benchmarks).
4. Holdings Pairwise Correlation Matrix + 14-Day Corporate/Earnings Calendar.
5. Client Capital Scaling Simulator (`₹2L -> ₹1Cr`) across Cash FPI 150 + Hedged Options.
6. Option Spread Expiry Payoff SVG & Printable Institutional Client Audit Statement.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import html
import json
import math
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.angel_connector import is_angel_configured, prepare_angel_cnc_orders
from backtests.cloud_state import get_runtime_secrets, save_repo_file, save_repo_files_batch
from backtests.nse_calendar import assess_stock_corporate_events, ist_now, ist_today
from backtests.paper_tracker import (
    CDSL_DP_CHARGE_INR,
    HISTORY_CSV,
    LEDGER_CSV,
    META_JSON,
    NAV_CSV,
    ORDER_BOOK_CSV,
    SIGNAL_CSV,
    SECTOR_CSV,
    _append_orders,
    _load_meta,
    _save_meta,
    fetch_latest_closes,
    get_mtm_snapshot,
)
from backtests.swing_momentum_5y_audit import CNC_PROFILE


STRESS_JSON = ROOT / "backtests" / "stress_benchmarks.json"
CLIENT_BASKETS_JSON = ROOT / "backtests" / "client_baskets.json"
DAILY_NEWS_LOG_JSON = ROOT / "backtests" / "daily_news_log.json"

_STOCK_NEWS_ALIAS = {
    "DIVISLAB": ("divi", "divis"),
    "LAURUSLABS": ("laurus",),
    "ETERNAL": ("eternal", "zomato"),
    "SONACOMS": ("sona", "sonacoms"),
    "COFORGE": ("coforge",),
    "LENSKART": ("lenskart",),
    "PERSISTENT": ("persistent",),
    "KOTAKBANK": ("kotak",),
}

_RED_NEWS_KW = (
    "asm-i", "asm action", "esm", "sebi ban", "sebi bars", "sebi notice", "sebi action",
    "sebi penalty", "sebi fine", "sebi probe", "sebi crackdown", "show cause", "gst order", "tax demand",
    "raid", "fraud", "cancel", "cancelled", "jv termination", "termination", "resign", "penalty",
    "probe", "plunge", "crash", "slump", "tumble", "downgrade", "miss", "observation",
    "form 483", "warning", "ban", "banned", "default", "recall", "fire",
)
_RED_NEWS_RE = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in _RED_NEWS_KW) + r")\b")
_WIRE_POS_RE = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in (
    "order", "orders", "contract", "win", "wins", "award", "approval", "approved",
    "cleared", "clears", "rally", "rallies", "surge", "surges", "jump", "jumps", "gain", "gains",
    "rise", "rises", "higher", "upgrade", "beat", "beats", "profit", "profits",
    "dividend", "bonus", "split", "buyback", "rebound", "record high", "new high",
    "f&o segment", "bullish", "boost", "strong", "outperform", "upside", "inflow",
    "rate cut", "expansion", "surplus", "top pick", "accumulates", "stake buy",
)) + r")\b")
_GREEN_NEWS_RE = _WIRE_POS_RE
_WIRE_NEG_RE = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in _RED_NEWS_KW + (
    "fall", "falls", "drop", "drops", "slip", "slips", "decline", "declines",
    "loss", "losses", "red", "tariff", "tariffs", "selloff", "weak", "weakness",
    "lower", "bearish", "fear", "fears", "cut", "cuts", "pulls back", "pull back",
    "drag", "drags", "worst", "deficit", "slowdown", "volatility", "sell-off",
    "outflow", "repayment risk", "warns", "stress", "slumps", "bleed", "correction",
)) + r")\b")


def compute_daily_shock_metrics(symbols: tuple[str, ...] | list[str]) -> dict[str, dict]:
    """Compute RVOL(20), EMA50 distance, 3D Relative Strength vs NIFTY & 1D %."""
    syms = [str(s).strip() for s in symbols if str(s).strip()]
    out: dict[str, dict] = {}
    if not syms:
        return out
    try:
        tkrs = [f"{s}.NS" for s in syms] + ["^NSEI"]
        raw = yf.download(tkrs, period="4mo", interval="1d", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return out
        cm = raw["Close"].ffill(limit=2)
        vm = raw["Volume"].fillna(0.0) if "Volume" in raw else pd.DataFrame(0.0, index=cm.index, columns=cm.columns)
        n_ser = cm["^NSEI"].dropna() if "^NSEI" in cm.columns else pd.Series(dtype=float)
        n_r3 = float(n_ser.pct_change(3).iloc[-1] * 100.0) if len(n_ser) >= 4 else 0.0
        for s in syms:
            col = f"{s}.NS"
            if col not in cm.columns or cm[col].dropna().empty:
                continue
            c = cm[col].dropna()
            v = vm[col].reindex(c.index).fillna(0.0) if col in vm.columns else pd.Series(0.0, index=c.index)
            last_c = float(c.iloc[-1])
            r1 = float(c.pct_change(1).iloc[-1] * 100.0) if len(c) >= 2 else 0.0
            r3 = float(c.pct_change(3).iloc[-1] * 100.0) if len(c) >= 4 else 0.0
            ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
            avg_v20 = float(v.iloc[-21:-1].mean()) if len(v) > 21 else float(v.mean())
            rvol = float(v.iloc[-1] / avg_v20) if avg_v20 > 0 else 1.0
            out[s] = {
                "close": round(last_c, 2),
                "ema50": round(ema50, 2),
                "dist_ema50_pct": round(((last_c / ema50) - 1.0) * 100.0, 2) if ema50 > 0 else 0.0,
                "r1_pct": round(r1, 2),
                "rs3_pct": round(r3 - n_r3, 2),
                "rvol": round(rvol, 2),
            }
    except Exception:
        pass
    return out


def _fetch_news_for_symbol(sym: str, max_per_sym: int = 2) -> list[dict]:
    su = str(sym).upper().strip()
    aliases = _STOCK_NEWS_ALIAS.get(su, (su.lower(),))
    q_str = f"({su} OR {aliases[0]}) NSE share OR stock OR ASM OR SEBI OR JV OR results when:7d"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q_str)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        xml_bytes = urllib.request.urlopen(req, timeout=4).read()
        root = ET.fromstring(xml_bytes)
        matched = []
        for it in root.findall("./channel/item"):
            title = (it.findtext("title") or "").strip()
            headline_only = title.rsplit(" - ", 1)[0].lower()
            if not any(a in headline_only for a in aliases):
                continue
            t_low = headline_only
            pub = (it.findtext("pubDate") or "")[:22].strip()
            link = (it.findtext("link") or "").strip()
            tag = "● NEUTRAL · WATCH"
            sev = "pill-n"
            if _RED_NEWS_RE.search(t_low):
                tag = "▼ NEGATIVE · RISK"
                sev = "pill-r"
            elif _GREEN_NEWS_RE.search(t_low):
                tag = "▲ POSITIVE · BULL"
                sev = "pill-g"
            matched.append({"Symbol": su, "Title": title, "Date": pub, "Tag": tag, "Severity": sev, "Link": link})
            if len(matched) >= max_per_sym and tag != "● NEUTRAL · WATCH":
                break
        matched.sort(key=lambda x: 0 if "NEGATIVE" in x["Tag"] else (1 if "POSITIVE" in x["Tag"] else 2))
        return matched[:max_per_sym]
    except Exception:
        return []


def fetch_stock_news_alerts(symbols: tuple[str, ...] | list[str], max_per_sym: int = 2) -> list[dict]:
    """Fetch recent Indian market headlines per held stock concurrently via Google News RSS."""
    syms = [str(s).strip() for s in symbols if str(s).strip()]
    if not syms:
        return []
    items_out: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, len(syms))) as ex:
        for res in ex.map(lambda s: _fetch_news_for_symbol(s, max_per_sym=max_per_sym), syms):
            items_out.extend(res)
    items_out.sort(key=lambda x: 0 if "NEGATIVE" in x["Tag"] else (1 if "POSITIVE" in x["Tag"] else 2))
    return items_out


_WIRE_FEEDS = (
    "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=(CNBC+OR+TradingView+OR+Investing+OR+Moneycontrol+OR+Economic+Times+OR+Mint+OR+Bloomberg+OR+Reuters)+NSE+NIFTY+stocks+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=NSE+OR+BSE+results+OR+dividend+OR+RBI+OR+SEBI+OR+Fed+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
)
_WIRE_SKIP = (
    "share market live updates",
    "latest share market news",
    "stock market highlights",
    "market live blog",
    "sensex live:",
)
_WIRE_BAD_SRC = ("digg", "msn", "bing", "aol", "reddit", "quora", "pinterest", "instagram")


def _classify_wire_impact(low: str, pos_hit: bool, neg_hit: bool) -> str:
    """Explain clear Indian market/sector/stock impact for each headline."""
    dir_txt = "Two-Sided" if (pos_hit and neg_hit) else ("Bearish Risk" if neg_hit else ("Bullish" if pos_hit else "Watch"))
    if any(k in low for k in ("rbi", "central bank", "repo", "mpc", "inflation", "lending", "credit", "rupee", "bond")):
        scope = "RBI / BANKING"
    elif any(k in low for k in ("sebi", "f&o", "expiry", "margin", "asm", "exchange")):
        scope = "SEBI / RULES"
    elif any(k in low for k in ("crude", "brent", "oil", "opec", "fed", "us ", "tariff", "dollar")):
        scope = "MACRO / GLOBAL"
    elif any(k in low for k in ("divi", "laurus", "pharma", "usfda", "fda", "drug")):
        scope = "PHARMA / STOCK"
    elif any(k in low for k in ("it ", "tech", "software", "coforge", "persistent", "infosys", "tcs", "wipro")):
        scope = "IT / STOCK"
    elif any(k in low for k in ("kotak", "hdfc", "icici", "sbi", "bank", "auto", "sona", "zomato", "eternal", "lenskart")):
        scope = "STOCK IMPACT"
    elif any(k in low for k in ("nifty", "sensex", "d-st", "dalal street", "fii", "dii", "market", "midcap")):
        scope = "NIFTY / MARKET"
    else:
        scope = "MARKET WIRE"
    return f"{scope} · {dir_txt}"


_DEDUP_STOP = {"the", "and", "for", "with", "amid", "after", "from", "into", "over", "says", "here", "news", "today", "shares", "stock", "stocks", "market", "india", "indian"}


def _news_dedup_key(head: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", head.lower()) if len(w) > 2 and w not in _DEDUP_STOP]
    return " ".join(words[:5]) if words else re.sub(r"[^a-z0-9]+", "", head.lower())[:45]


def _parse_rss_ist(pub_raw: str) -> tuple[str, str, str]:
    """Return (Sort_ISO, Short_Time_IST, Date_YYYYMMDD) from RSS pubDate string."""
    now_ist = ist_now()
    if pub_raw:
        try:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST_TZ)
            dt_ist = dt.astimezone(IST_TZ)
            return dt_ist.isoformat(), dt_ist.strftime("%d-%b %H:%M"), dt_ist.strftime("%Y-%m-%d")
        except Exception:
            pass
    return now_ist.isoformat(), now_ist.strftime("%d-%b %H:%M"), now_ist.strftime("%Y-%m-%d")


def _fetch_wire_url(url: str) -> list[dict]:
    rows: list[dict] = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        xml_bytes = urllib.request.urlopen(req, timeout=5).read()
        root = ET.fromstring(xml_bytes)
        for it in root.findall("./channel/item"):
            raw_title = (it.findtext("title") or "").strip()
            if not raw_title:
                continue
            parts = raw_title.rsplit(" - ", 1)
            head = parts[0].strip()
            src = (it.findtext("source") or (parts[1].strip() if len(parts) > 1 else "Market Wire")).strip()
            src_low = src.lower()
            if any(b in src_low for b in _WIRE_BAD_SRC):
                continue
            low = head.lower()
            if any(sk in low for sk in _WIRE_SKIP):
                continue
            link = (it.findtext("link") or "").strip()
            sort_iso, pub_short, pub_ymd = _parse_rss_ist((it.findtext("pubDate") or "").strip())
            pos_hit = bool(_WIRE_POS_RE.search(low))
            neg_hit = bool(_WIRE_NEG_RE.search(low))
            if pos_hit and neg_hit:
                tag, sev = "◆ MIXED", "pill-a"
            elif neg_hit:
                tag, sev = "▼ NEGATIVE", "pill-r"
            elif pos_hit:
                tag, sev = "▲ POSITIVE", "pill-g"
            else:
                tag, sev = "● NEUTRAL", "pill-n"
            impact = _classify_wire_impact(low, pos_hit, neg_hit)
            rows.append({
                "Title": head,
                "Source": src[:22],
                "Link": link,
                "Tag": tag,
                "Severity": sev,
                "Impact": impact,
                "Pub_IST": pub_short,
                "Pub_YMD": pub_ymd,
                "Sort_TS": sort_iso,
            })
            if len(rows) >= 12:
                break
    except Exception:
        pass
    return rows


def record_daily_news_log(items: list[dict], day_str: str | None = None) -> list[dict]:
    """Append deduplicated headlines into daily_news_log.json for the active IST date and prune older dates."""
    today_s = day_str or ist_now().strftime("%Y-%m-%d")
    now_hm = ist_now().strftime("%H:%M IST")
    existing: dict[str, dict] = {}
    if DAILY_NEWS_LOG_JSON.exists():
        try:
            raw = json.loads(DAILY_NEWS_LOG_JSON.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("date") == today_s:
                for row in raw.get("items", []):
                    k = _news_dedup_key(row.get("Title", ""))
                    if k:
                        existing[k] = row
        except Exception:
            pass

    for r in items:
        k = _news_dedup_key(r.get("Title", ""))
        if not k:
            continue
        if k not in existing:
            existing[k] = {**r, "Logged_IST": now_hm}

    merged = sorted(existing.values(), key=lambda x: str(x.get("Sort_TS", "")), reverse=True)[:120]
    try:
        DAILY_NEWS_LOG_JSON.write_text(json.dumps({"date": today_s, "updated_ist": now_hm, "items": merged}, indent=2), encoding="utf-8")
    except Exception:
        pass
    return merged


def load_daily_news_log(day_str: str | None = None) -> dict:
    """Load today's archived headlines (all unique wire items logged today in IST)."""
    today_s = day_str or ist_now().strftime("%Y-%m-%d")
    if DAILY_NEWS_LOG_JSON.exists():
        try:
            raw = json.loads(DAILY_NEWS_LOG_JSON.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("date") == today_s:
                return raw
        except Exception:
            pass
    return {"date": today_s, "updated_ist": ist_now().strftime("%H:%M IST"), "items": []}


def fetch_market_wire_news(limit: int = 18) -> list[dict]:
    """Fetch Indian business wire headlines from verified financial sources with Sentiment + Impact + IST log."""
    seen: set[str] = set()
    merged: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(_WIRE_FEEDS)) as ex:
        for chunk in ex.map(_fetch_wire_url, _WIRE_FEEDS):
            for r in chunk:
                key = _news_dedup_key(r["Title"])
                if key and key not in seen:
                    seen.add(key)
                    merged.append(r)
    merged.sort(key=lambda x: str(x.get("Sort_TS", "")), reverse=True)
    top = merged[:limit]
    if top:
        record_daily_news_log(merged)
    return top


def compute_macro_tail_hedge(cash_nav_inr: float, port_beta: float, nifty_spot: float, nifty_lot: int = 65) -> dict:
    """Size Beta-adjusted NIFTY Put-Spread defense for Budget/Fed/RBI macro weeks."""
    beta_expo = max(0.0, float(cash_nav_inr)) * max(0.2, float(port_beta))
    lot_notional = max(1.0, float(nifty_spot) * int(nifty_lot))
    cov_pct = round(min(100.0, (lot_notional / max(1.0, beta_expo)) * 100.0), 1)
    est_lots = max(1, round(beta_expo / lot_notional))
    shock_5_loss = round(beta_expo * 0.05, 2)
    return {
        "beta_exposure_inr": round(beta_expo, 2),
        "lot_notional_inr": round(lot_notional, 2),
        "suggested_put_spread_lots": est_lots,
        "one_lot_coverage_pct": cov_pct,
        "est_5pct_nifty_crash_impact_inr": shock_5_loss,
        "hedge_strike_hint": f"Buy ATM Put ({round(nifty_spot / 50) * 50:,.0f} PE) + Sell -400pt Put ({round((nifty_spot - 400) / 50) * 50:,.0f} PE)",
    }


def evaluate_midmonth_stock_alerts(
    holdings: list[dict],
    equity_inr: float,
    shock_metrics: dict[str, dict] | None = None,
) -> list[dict]:
    """Flag early News/Vol distribution, RS breakdown, EMA50/200 breaks, and Parabolic Spike zones."""
    alerts: list[dict] = []
    tot_eq = max(1.0, float(equity_inr))
    smap = shock_metrics or {}
    for h in holdings:
        sym = str(h["Symbol"])
        pnl_pct = float(h.get("PnL_Pct", 0.0))
        day_pct = float(h.get("Day_Pct", 0.0))
        dist_e200 = float(h.get("Dist_E200", 0.0))
        wt_pct = (float(h.get("Value", 0.0)) / tot_eq) * 100.0

        sm = smap.get(sym, {})
        rvol = float(sm.get("rvol", 1.0))
        rs3 = float(sm.get("rs3_pct", 0.0))
        dist_e50 = float(sm.get("dist_ema50_pct", 1.0))
        eff_day = day_pct if day_pct != 0.0 else float(sm.get("r1_pct", 0.0))

        flag = "OK"
        severity = "pill-g"
        note = f"RVOL {rvol:.1f}x · 3D RS {rs3:+.1f}% · >EMA50/200"
        action_hint = "Hold till Month-End"

        if dist_e200 < 0.0:
            flag = "TREND BREAK"
            severity = "pill-r"
            note = f"Close {dist_e200:+.1f}% below EMA200 · RVOL {rvol:.1f}x"
            action_hint = "Emergency Exit candidate (5Y EMA200 cut rule)"
        elif rvol >= 1.8 and (eff_day <= -3.5 or rs3 <= -5.0 or dist_e50 < 0.0):
            flag = "NEWS/VOL SHOCK"
            severity = "pill-r"
            note = f"Heavy Selling RVOL {rvol:.1f}x · 3D RS {rs3:+.1f}% · EMA50 {dist_e50:+.1f}%"
            action_hint = "Institutional distribution — Inspect News & Review Cut"
        elif pnl_pct <= -10.0 or eff_day <= -5.0:
            flag = "CRASH ALERT"
            severity = "pill-r"
            note = f"Entry {pnl_pct:+.1f}% | Day {eff_day:+.1f}% · RVOL {rvol:.1f}x"
            action_hint = "Check news/ASM/JV — Review Emergency Exit"
        elif rs3 <= -5.0 or dist_e50 < 0.0:
            flag = "EARLY WEAKNESS"
            severity = "pill-a"
            note = f"Lagging NIFTY 3D RS {rs3:+.1f}% · EMA50 {dist_e50:+.1f}% · RVOL {rvol:.1f}x"
            action_hint = "Watchlist — Early distribution before -10% drop"
        elif pnl_pct >= 18.0 or wt_pct >= 16.5 or (rvol >= 2.2 and eff_day >= 6.0):
            flag = "SPIKE TRIM"
            severity = "pill-a"
            note = f"Gain {pnl_pct:+.1f}% | Wt {wt_pct:.1f}% | RVOL {rvol:.1f}x"
            action_hint = "Optional 50% Profit Lock -> Cash/LiquidBees"

        alerts.append({
            "Symbol": sym,
            "Flag": flag,
            "Severity": severity,
            "Weight_Pct": round(wt_pct, 1),
            "PnL_Pct": round(pnl_pct, 2),
            "Day_Pct": round(eff_day, 2),
            "Dist_E200": round(dist_e200, 2),
            "RVOL": round(rvol, 2),
            "RS3_Pct": round(rs3, 2),
            "Dist_E50": round(dist_e50, 2),
            "Note": note,
            "Action_Hint": action_hint,
        })
    return alerts


def execute_midmonth_stock_action(
    symbol: str,
    mode: str = "TRIM_50",
    reason_note: str = "",
    sync_github: bool = True,
) -> dict:
    """PIN-gated mid-month Trim (50%) or Emergency Full Exit (100%) to Cash."""
    if not LEDGER_CSV.exists():
        return {"ok": False, "msg": "paper_ledger.csv missing."}
    ledger_df = pd.read_csv(LEDGER_CSV)
    mask = (ledger_df["Symbol"] == symbol) & (ledger_df["Status"] == "OPEN")
    if not mask.any():
        return {"ok": False, "msg": f"{symbol} is not currently OPEN."}

    idx = ledger_df.index[mask][0]
    row = ledger_df.loc[idx]
    qty_held = int(row["Qty"])
    if qty_held <= 0:
        return {"ok": False, "msg": f"{symbol} has 0 qty."}

    if mode == "TRIM_50" and qty_held < 2:
        return {"ok": False, "msg": f"{symbol} has only Qty=1 — use Emergency Full Exit (100%) instead."}

    sell_qty = max(1, qty_held // 2) if mode == "TRIM_50" else qty_held
    px_map = fetch_latest_closes([symbol])
    px = float(px_map.get(symbol, ("", float("nan"), 0.0))[1])
    if math.isnan(px) or px <= 0:
        px = float(row["Entry_Price"])

    gross_proc = sell_qty * px
    sell_cost = CNC_PROFILE.compute_leg_cost(gross_proc, "sell")["total"] + CDSL_DP_CHARGE_INR
    net_proc = max(0.0, gross_proc - sell_cost)

    frac = sell_qty / qty_held
    orig_entry_px = float(row["Entry_Price"])
    orig_entry_chg = float(row["Entry_Charges_INR"])
    orig_alloc = float(row["Slot_Alloc_INR"])
    idle_in_row = float(row.get("Idle_Cash_INR", 0.0) or 0.0)

    prop_buy_cost = round(orig_entry_chg * frac, 2)
    cost_basis = sell_qty * orig_entry_px + prop_buy_cost
    realized_pnl = net_proc - cost_basis
    ret_pct = ((net_proc / cost_basis) - 1.0) * 100.0 if cost_basis > 0 else 0.0

    default_reason = (
        "Mid-Month 50% Profit Lock / Volatility Trim -> Cash"
        if mode == "TRIM_50"
        else "Mid-Month Emergency Full Exit (News/Risk Guard) -> Cash"
    )
    final_reason = reason_note.strip() or default_reason
    ts_str = ist_now().strftime("%Y-%m-%d %H:%M:%S IST")
    today_str = ist_today().strftime("%Y-%m-%d")

    _append_orders([{
        "Timestamp_IST": ts_str,
        "Side": "SELL",
        "Symbol": symbol,
        "Industry": row.get("Industry", ""),
        "Qty": int(sell_qty),
        "Price_INR": round(px, 2),
        "Gross_INR": round(gross_proc, 2),
        "CNC_Charges_INR": round(sell_cost, 2),
        "Net_INR": round(net_proc, 2),
        "Status": "FILLED",
        "Reason": final_reason,
    }])

    hist_row = pd.DataFrame([{
        "Symbol": symbol,
        "Industry": row.get("Industry", ""),
        "Entry_Date": str(row["Entry_Date"])[:10],
        "Exit_Date": today_str,
        "Entry_Price": orig_entry_px,
        "Exit_Price": round(px, 2),
        "Qty": int(sell_qty),
        "Total_Charges_INR": round(prop_buy_cost + sell_cost, 2),
        "Realized_PnL_INR": round(realized_pnl, 2),
        "Net_Ret_Pct": round(ret_pct, 2),
        "Exit_Reason": final_reason,
    }])
    if HISTORY_CSV.exists():
        old_h = pd.read_csv(HISTORY_CSV)
        hist_row = pd.concat([old_h, hist_row], ignore_index=True)
    hist_row.to_csv(HISTORY_CSV, index=False)

    meta = _load_meta()
    freed_cash = net_proc
    if sell_qty >= qty_held:
        freed_cash += idle_in_row
        new_ledger = ledger_df.drop(index=idx).reset_index(drop=True)
    else:
        rem_qty = qty_held - sell_qty
        rem_chg = round(orig_entry_chg - prop_buy_cost, 2)
        new_ledger = ledger_df.copy()
        new_ledger.at[idx, "Qty"] = int(rem_qty)
        new_ledger.at[idx, "Slot_Alloc_INR"] = round(rem_qty * orig_entry_px + rem_chg, 2)
        new_ledger.at[idx, "Entry_Charges_INR"] = rem_chg
        new_ledger.at[idx, "Idle_Cash_INR"] = round(idle_in_row, 2)

    new_ledger.to_csv(LEDGER_CSV, index=False)
    meta["unallocated_cash_inr"] = round(float(meta.get("unallocated_cash_inr", 0.0)) + freed_cash, 2)
    meta["last_midmonth_action"] = f"{today_str} {mode} {symbol} x{sell_qty} @ {px:.2f}"
    _save_meta(meta)

    snap = get_mtm_snapshot()
    sync_res = None
    if sync_github:
        batch = {}
        for p in (LEDGER_CSV, ORDER_BOOK_CSV, HISTORY_CSV, NAV_CSV, SIGNAL_CSV, SECTOR_CSV, META_JSON):
            if p.exists():
                batch[f"backtests/{p.name}"] = p.read_text(encoding="utf-8")
        if batch:
            sync_res = save_repo_files_batch(batch, f"Mid-Month {mode} {symbol} x{sell_qty} ({today_str})")

    return {
        "ok": True,
        "symbol": symbol,
        "mode": mode,
        "qty_sold": sell_qty,
        "price": round(px, 2),
        "net_proceeds": round(net_proc, 2),
        "realized_pnl": round(realized_pnl, 2),
        "ret_pct": round(ret_pct, 2),
        "snapshot": snap,
        "sync": sync_res,
    }


def load_stress_benchmarks() -> dict:
    if STRESS_JSON.exists():
        try:
            return json.loads(STRESS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"fpi_5y": {}, "episodes": [], "midmonth_ablation": []}


def compute_liquid_cash_overlay(nav_df: pd.DataFrame, idle_cash_inr: float, regime: str, total_nav_inr: float, annual_rate: float = 0.065) -> dict:
    """Compute pro-forma LIQUIDBEES (6.5% p.a.) accrual on uninvested/defensive cash."""
    cal_days = 1
    if not nav_df.empty and len(nav_df) >= 2:
        try:
            d0 = datetime.strptime(str(nav_df["Date"].iloc[0])[:10], "%Y-%m-%d").date()
            d1 = datetime.strptime(str(nav_df["Date"].iloc[-1])[:10], "%Y-%m-%d").date()
            cal_days = max(1, (d1 - d0).days)
        except Exception:
            cal_days = max(1, len(nav_df))

    idle_parked = max(0.0, float(idle_cash_inr))
    accrued_inr = round(idle_parked * annual_rate * (cal_days / 365.0), 2)
    monthly_est_inr = round(idle_parked * annual_rate / 12.0, 2)
    riskoff_monthly_inr = round(max(0.0, float(total_nav_inr)) * annual_rate / 12.0, 2)
    effective_base = total_nav_inr if regime == "RISK-OFF" else idle_parked
    return {
        "idle_cash_inr": round(idle_parked, 2),
        "idle_pct": round((idle_parked / max(1.0, total_nav_inr)) * 100.0, 1),
        "days_tracked": cal_days,
        "accrued_inr": accrued_inr,
        "monthly_est_inr": monthly_est_inr,
        "riskoff_monthly_inr": riskoff_monthly_inr,
        "annual_rate_pct": round(annual_rate * 100.0, 2),
        "proforma_nav_inr": round(float(total_nav_inr) + accrued_inr, 2),
        "parked_target_inr": round(effective_base, 2),
    }


def compute_holdings_correlation_and_events(symbols: tuple[str, ...], holdings_weights: dict[str, float] | None = None) -> dict:
    """Compute 6M pairwise return correlation, Beta vs NIFTY, and 14-day Corporate Events."""
    syms = [s for s in symbols if s]
    corr_df = pd.DataFrame()
    betas: dict[str, float] = {}
    avg_corr = 0.0
    high_pairs: list[dict] = []
    port_beta = 1.0

    if syms:
        tickers = [f"{s}.NS" for s in syms] + ["^NSEI"]
        try:
            raw = yf.download(tickers, period="6mo", interval="1d", progress=False, auto_adjust=True)["Close"]
            if isinstance(raw, pd.Series):
                raw = raw.to_frame(name=tickers[0])
            raw = raw.ffill(limit=2)
            rets = raw.pct_change().dropna(how="all")
            if "^NSEI" in rets.columns:
                n_ret = rets["^NSEI"].dropna()
                n_var = float(n_ret.var()) if len(n_ret) > 10 else 0.0
                stock_cols = [c for c in rets.columns if c != "^NSEI"]
                clean_rets = rets[stock_cols].rename(columns=lambda c: c.replace(".NS", ""))
                if not clean_rets.empty:
                    corr_df = clean_rets.corr().round(2)
                    c_vals = []
                    cols = list(corr_df.columns)
                    for i in range(len(cols)):
                        for j in range(i + 1, len(cols)):
                            cv = float(corr_df.iloc[i, j])
                            if not math.isnan(cv):
                                c_vals.append(cv)
                                if abs(cv) >= 0.50:
                                    high_pairs.append({"pair": f"{cols[i]} ↔ {cols[j]}", "corr": round(cv, 2)})
                    avg_corr = round(float(np.mean(c_vals)), 2) if c_vals else 0.0
                    high_pairs.sort(key=lambda x: abs(x["corr"]), reverse=True)

                    if n_var > 0:
                        w_sum, bw_sum = 0.0, 0.0
                        for s in syms:
                            if s in clean_rets.columns:
                                aligned = pd.concat([clean_rets[s], n_ret], axis=1).dropna()
                                if len(aligned) > 15:
                                    b = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / aligned.iloc[:, 1].var())
                                    betas[s] = round(b, 2)
                                    w = float((holdings_weights or {}).get(s, 1.0 / len(syms)))
                                    bw_sum += w * b
                                    w_sum += w
                        if w_sum > 0:
                            port_beta = round(bw_sum / w_sum, 2)
        except Exception:
            pass

    events: list[dict] = []
    today_d = ist_today()

    def _ev_for(sym: str) -> list[dict]:
        out_ev = []
        try:
            res = assess_stock_corporate_events(sym, start_d=today_d, cal_dte=14)
            for item in res.get("upcoming", []):
                try:
                    d_obj = datetime.strptime(item["date"], "%Y-%m-%d").date()
                    d_away = (d_obj - today_d).days
                    if 0 <= d_away <= 21:
                        out_ev.append({
                            "Symbol": sym,
                            "Date": item["date"],
                            "Days_Left": d_away,
                            "Event": item["name"],
                            "Impact": item.get("impact", "ELEVATED"),
                        })
                except Exception:
                    continue
        except Exception:
            pass
        return out_ev

    if syms:
        with ThreadPoolExecutor(max_workers=min(6, len(syms))) as ex:
            for r_evs in ex.map(_ev_for, syms):
                events.extend(r_evs)
    events.sort(key=lambda x: x["Days_Left"])

    return {
        "corr_matrix": corr_df,
        "avg_pairwise_corr": avg_corr,
        "high_pairs": high_pairs[:6],
        "betas": betas,
        "port_beta": port_beta,
        "events_14d": events[:10],
    }


def compute_live_risk_scorecard(nav_df: pd.DataFrame, hist_df: pd.DataFrame, port_beta: float = 1.0) -> dict:
    """Summarize live realized/NAV risk stats alongside 5Y FPI audited metrics."""
    bench = load_stress_benchmarks().get("fpi_5y", {})
    live_dd = 0.0
    if not nav_df.empty and "NAV_INR" in nav_df.columns:
        ser = nav_df["NAV_INR"].astype(float)
        live_dd = round(float(((ser / ser.cummax()) - 1.0).min() * 100.0), 2)

    wins, losses, gross_win, gross_loss, realized_tot = 0, 0, 0.0, 0.0, 0.0
    if not hist_df.empty and "Realized_PnL_INR" in hist_df.columns:
        pnls = hist_df["Realized_PnL_INR"].astype(float).tolist()
        for p in pnls:
            realized_tot += p
            if p >= 0:
                wins += 1
                gross_win += p
            else:
                losses += 1
                gross_loss += abs(p)

    tot_tr = wins + losses
    win_rate = round((wins / tot_tr) * 100.0, 1) if tot_tr > 0 else 100.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.9 if gross_win > 0 else 1.0)
    return {
        "live_sessions": int(len(nav_df)),
        "live_maxdd_pct": live_dd,
        "port_beta": round(float(port_beta), 2),
        "closed_trades": tot_tr,
        "realized_pnl_inr": round(realized_tot, 2),
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "audit_5y_cagr": bench.get("cagr_pct", 32.46),
        "audit_5y_maxdd": bench.get("max_dd_pct", -15.58),
        "audit_5y_sharpe": bench.get("sharpe", 1.60),
        "audit_5y_sortino": bench.get("sortino", 2.08),
        "audit_5y_calmar": bench.get("calmar", 2.08),
    }


def simulate_client_capital(
    cash_capital_inr: float,
    holdings: list[dict],
    opt_capital_inr: float,
    opt_plan: dict | None = None,
) -> dict:
    """Scale active Top-8 cash slots and hedged option lots for any client ticket size."""
    picks = holdings if holdings else []
    n_slots = max(1, len(picks))
    per_slot = cash_capital_inr / n_slots
    rows = []
    tot_deploy, tot_charges = 0.0, 0.0
    for h in picks:
        sym = str(h["Symbol"])
        ltp = float(h.get("LTP") or h.get("Entry") or 0.0)
        if ltp <= 0:
            continue
        est_c = CNC_PROFILE.compute_leg_cost(per_slot, "buy")["total"]
        qty = max(0, math.floor((per_slot - est_c) / ltp))
        gross = qty * ltp
        chg = CNC_PROFILE.compute_leg_cost(gross, "buy")["total"] if qty > 0 else 0.0
        while qty > 0 and (gross + chg) > per_slot:
            qty -= 1
            gross = qty * ltp
            chg = CNC_PROFILE.compute_leg_cost(gross, "buy")["total"] if qty > 0 else 0.0
        tot_deploy += gross
        tot_charges += chg
        rows.append({
            "Symbol": sym,
            "Industry": str(h.get("Industry", "")),
            "LTP": round(ltp, 2),
            "Qty": int(qty),
            "Deployed_INR": round(gross, 2),
            "Est_Charges_INR": round(chg, 2),
            "Idle_INR": round(max(0.0, per_slot - gross - chg), 2),
            "Basis": str(h.get("Reason", "NIFTY INDIA FPI 150 Leading Top-8")),
        })

    idle_total = max(0.0, cash_capital_inr - tot_deploy - tot_charges)
    liquid_yr_inr = round(idle_total * 0.065, 2)

    opt_margin_1 = float((opt_plan or {}).get("est_margin_inr") or 45000.0)
    opt_cred_1 = float((opt_plan or {}).get("net_credit_inr") or 0.0)
    opt_maxloss_1 = float((opt_plan or {}).get("max_loss_inr") or 0.0)
    opt_lots = max(0, math.floor(opt_capital_inr / max(1.0, opt_margin_1))) if opt_margin_1 > 0 else 0

    return {
        "cash_capital_inr": round(cash_capital_inr, 2),
        "deployed_inr": round(tot_deploy, 2),
        "deploy_pct": round((tot_deploy / max(1.0, cash_capital_inr)) * 100.0, 1),
        "charges_inr": round(tot_charges, 2),
        "idle_inr": round(idle_total, 2),
        "liquid_yr_inr": liquid_yr_inr,
        "rows": rows,
        "opt_capital_inr": round(opt_capital_inr, 2),
        "opt_symbol": (opt_plan or {}).get("symbol", "NIFTY"),
        "opt_strategy": (opt_plan or {}).get("strategy", "Iron Condor"),
        "opt_lots": opt_lots,
        "opt_weekly_credit_inr": round(opt_lots * opt_cred_1, 2),
        "opt_max_loss_inr": round(opt_lots * opt_maxloss_1, 2),
        "opt_margin_used_inr": round(opt_lots * opt_margin_1, 2),
    }


def build_option_payoff_svg(plan: dict, theme: dict[str, str]) -> str:
    """Render pure SVG expiry payoff diagram with Breakevens, Spot, and Max Profit/Loss."""
    legs = plan.get("legs") or []
    spot = float(plan.get("spot") or 0.0)
    lot_sz = int(plan.get("lot_size") or 1)
    if not legs or spot <= 0:
        return "<div style='color:var(--aq-muted);font-size:12px;'>Stay Flat (No active option payoff legs).</div>"

    strikes = [float(lg["Strike"]) for lg in legs]
    span = max(spot * 0.06, (max(strikes) - min(strikes)) * 0.85, 300.0)
    x_min = min(strikes + [spot]) - span * 0.45
    x_max = max(strikes + [spot]) + span * 0.45

    xs = np.linspace(x_min, x_max, 90)
    ys = []
    for s in xs:
        pts = 0.0
        for lg in legs:
            k = float(lg["Strike"])
            p = float(lg["Prem"])
            intr = max(0.0, s - k) if lg["Kind"] == "CE" else max(0.0, k - s)
            pts += (p - intr) if lg["Side"] == "SELL" else (intr - p)
        ys.append(pts * lot_sz)

    be_points = []
    for i in range(len(xs) - 1):
        if (ys[i] <= 0 < ys[i + 1]) or (ys[i] >= 0 > ys[i + 1]):
            frac = abs(ys[i]) / max(1e-9, abs(ys[i]) + abs(ys[i + 1]))
            be_points.append(round(float(xs[i] + frac * (xs[i + 1] - xs[i])), 0))

    W, H, pL, pR, pT, pB = 840, 225, 62, 22, 18, 30
    y_lo = min(min(ys), -500.0)
    y_hi = max(max(ys), 500.0)
    pad = (y_hi - y_lo) * 0.14
    y_lo -= pad
    y_hi += pad

    def px_x(xv: float) -> float:
        return pL + ((xv - x_min) / max(1e-9, x_max - x_min)) * (W - pL - pR)

    def px_y(yv: float) -> float:
        return pT + ((y_hi - yv) / max(1e-9, y_hi - y_lo)) * (H - pT - pB)

    y0 = px_y(0.0)
    y_max_px = px_y(max(ys))
    y_min_px = px_y(min(ys))
    sx = px_x(spot)
    path_main = " ".join(f"{'M' if i == 0 else 'L'}{px_x(float(x)):.1f},{px_y(float(y)):.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
    area_pos = " ".join(f"{'M' if i == 0 else 'L'}{px_x(float(x)):.1f},{px_y(max(0.0, float(y))):.1f}" for i, (x, y) in enumerate(zip(xs, ys))) + f" L{px_x(float(xs[-1])):.1f},{y0:.1f} L{px_x(float(xs[0])):.1f},{y0:.1f} Z"
    area_neg = " ".join(f"{'M' if i == 0 else 'L'}{px_x(float(x)):.1f},{px_y(min(0.0, float(y))):.1f}" for i, (x, y) in enumerate(zip(xs, ys))) + f" L{px_x(float(xs[-1])):.1f},{y0:.1f} L{px_x(float(xs[0])):.1f},{y0:.1f} Z"

    be_marks = "".join(
        f'<circle cx="{px_x(b):.1f}" cy="{y0:.1f}" r="4.2" fill="{theme["amber"]}" />'
        f'<text x="{px_x(b):.1f}" y="{y0 - 8:.1f}" fill="{theme["amber"]}" font-size="10.5" font-weight="700" text-anchor="middle">BE {b:,.0f}</text>'
        for b in be_points[:2]
    )
    return (
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;max-height:260px;display:block;">'
        f'<line x1="{pL}" y1="{y_max_px:.1f}" x2="{W - pR}" y2="{y_max_px:.1f}" stroke="{theme["border"]}" stroke-width="0.9" stroke-dasharray="3 4" />'
        f'<line x1="{pL}" y1="{y0:.1f}" x2="{W - pR}" y2="{y0:.1f}" stroke="{theme["border"]}" stroke-width="1.2" />'
        f'<line x1="{pL}" y1="{y_min_px:.1f}" x2="{W - pR}" y2="{y_min_px:.1f}" stroke="{theme["border"]}" stroke-width="0.9" stroke-dasharray="3 4" />'
        f'<line x1="{sx:.1f}" y1="{pT}" x2="{sx:.1f}" y2="{H - pB}" stroke="{theme["accent"]}" stroke-width="1.5" stroke-dasharray="4 3" />'
        f'<text x="{sx:.1f}" y="{H - 8}" fill="{theme["accent"]}" font-size="11" font-weight="700" text-anchor="middle">Spot {spot:,.0f}</text>'
        f'<text x="{pL - 6}" y="{y_max_px + 4:.1f}" fill="{theme["green"]}" font-size="10.5" text-anchor="end">+₹{max(ys):,.0f}</text>'
        f'<text x="{pL - 6}" y="{y0 + 4:.1f}" fill="{theme["muted"]}" font-size="10.5" text-anchor="end">₹0</text>'
        f'<text x="{pL - 6}" y="{y_min_px + 4:.1f}" fill="{theme["red"]}" font-size="10.5" text-anchor="end">-₹{abs(min(ys)):,.0f}</text>'
        f'<path d="{area_pos}" fill="{theme["green"]}" fill-opacity="0.18" />'
        f'<path d="{area_neg}" fill="{theme["red"]}" fill-opacity="0.16" />'
        f'<path d="{path_main}" fill="none" stroke="{theme["text"]}" stroke-width="2.5" />'
        f'{be_marks}'
        f'</svg>'
    )


def build_client_audit_html(
    as_of: str,
    nav_inr: float,
    start_cap_inr: float,
    port_ret_pct: float,
    nifty_now: float,
    nifty_ret_pct: float,
    alpha_pct: float,
    regime: str,
    unalloc_cash_inr: float,
    holdings: list[dict],
    order_book_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    scorecard: dict,
    liquid_info: dict,
    opt_cap_inr: float,
    opt_realized_inr: float,
    integrity_audit: dict | None = None,
) -> str:
    """Create a standalone printable institutional HTML Client Audit Statement (Save as PDF via Ctrl+P)."""
    e = lambda x: html.escape(str(x))
    h_rows = "".join(
        f"<tr><td><strong>{e(h['Symbol'])}</strong><br><small>{e(h['Industry'])}</small></td>"
        f"<td class='num'>{int(h['Qty'])}</td><td class='num'>₹{float(h['Entry']):,.2f}</td>"
        f"<td class='num'>₹{float(h['LTP']):,.2f}</td><td class='num'>₹{float(h['Value']):,.2f}</td>"
        f"<td class='num'>{'+' if float(h['PnL']) >= 0 else ''}₹{float(h['PnL']):,.2f} ({float(h['PnL_Pct']):+.2f}%)</td>"
        f"<td>{e(h['Reason'])}</td></tr>"
        for h in holdings
    )
    ob_rows = ""
    if order_book_df is not None and not order_book_df.empty:
        ob_rows = "".join(
            f"<tr><td>{e(r['Order_ID'])}</td><td>{e(r['Timestamp_IST'])}</td><td>{e(r['Side'])}</td>"
            f"<td><strong>{e(r['Symbol'])}</strong></td><td class='num'>{int(r['Qty'])}</td>"
            f"<td class='num'>₹{float(r['Price_INR']):,.2f}</td><td class='num'>₹{float(r['CNC_Charges_INR']):,.2f}</td>"
            f"<td class='num'>₹{float(r['Net_INR']):,.2f}</td><td>{e(r['Reason'])}</td></tr>"
            for _, r in order_book_df.iloc[::-1].iterrows()
        )
    cl_rows = "<p>No closed stock trades yet.</p>"
    if hist_df is not None and not hist_df.empty:
        cl_rows = (
            "<table><thead><tr><th>Symbol</th><th>Entry</th><th>Exit</th><th class='num'>Qty</th>"
            "<th class='num'>Entry ₹</th><th class='num'>Exit ₹</th><th class='num'>Charges</th>"
            "<th class='num'>Realized PnL</th><th>Reason</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td><strong>{e(r['Symbol'])}</strong></td><td>{e(str(r['Entry_Date'])[:10])}</td><td>{e(str(r['Exit_Date'])[:10])}</td>"
                f"<td class='num'>{int(r['Qty'])}</td><td class='num'>₹{float(r['Entry_Price']):,.2f}</td>"
                f"<td class='num'>₹{float(r['Exit_Price']):,.2f}</td><td class='num'>₹{float(r['Total_Charges_INR']):,.2f}</td>"
                f"<td class='num'>{'+' if float(r['Realized_PnL_INR']) >= 0 else ''}₹{float(r['Realized_PnL_INR']):,.2f} ({float(r['Net_Ret_Pct']):+.2f}%)</td>"
                f"<td>{e(r.get('Exit_Reason', ''))}</td></tr>"
                for _, r in hist_df.iterrows()
            )
            + "</tbody></table>"
        )

    integrity_html = ""
    if integrity_audit:
        i_rows = "".join(
            f"<tr><td><strong>{e(c['check'])}</strong></td><td>{'PASS ✅' if c['ok'] else 'WARN ⚠️'}</td><td>{e(c['detail'])}</td></tr>"
            for c in integrity_audit.get("checks", [])
        )
        integrity_html = (
            f"<h2>4. Auto-Immune Mathematical Integrity Stamp ({e(integrity_audit.get('status', 'PASS'))} · Git {e(integrity_audit.get('git_sha', ''))})</h2>"
            f"<table><thead><tr><th>Mathematical Invariant / Data Policy</th><th>Result</th><th>Live Verification Proof</th></tr></thead><tbody>{i_rows}</tbody></table>"
        )

    gen_ts = ist_now().strftime("%Y-%m-%d %H:%M IST")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Algo Quant Terminal — Client Audit Statement ({e(as_of)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #111827; margin: 28px 34px; line-height: 1.45; }}
  .hd {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #0f172a; padding-bottom: 12px; margin-bottom: 18px; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .sub {{ font-size: 12px; color: #475569; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .kl {{ font-size: 11px; color: #475569; text-transform: uppercase; font-weight: 600; }}
  .kv {{ font-size: 17px; font-weight: 700; margin-top: 4px; }}
  h2 {{ font-size: 14px; margin: 18px 0 8px; text-transform: uppercase; color: #0f172a; border-left: 3px solid #0284c7; padding-left: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-bottom: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-size: 10.5px; text-transform: uppercase; color: #334155; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .ft {{ font-size: 11px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 10px; margin-top: 20px; }}
  @media print {{ body {{ margin: 12mm; }} .no-print {{ display: none; }} }}
</style></head>
<body>
  <div class="hd">
    <div><h1>Algo Quant Terminal — Client Portfolio &amp; Execution Audit Statement</h1>
    <div class="sub">Mandate: Cash Stocks (NIFTY INDIA FPI 150 Leading Top-8) &amp; Isolated Hedged Options (0% Naked) · Live Window: 3:25–3:29 PM IST</div></div>
    <div style="text-align:right;" class="sub">As Of: <strong>{e(as_of)}</strong><br>Generated: {e(gen_ts)}</div>
  </div>
  <div class="no-print" style="margin-bottom:14px;"><button onclick="window.print()" style="padding:7px 14px;background:#0284c7;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:600;">🖨️ Save / Print as PDF</button></div>
  <div class="kpis">
    <div class="kpi"><div class="kl">Stocks (Cash) NAV</div><div class="kv">₹{nav_inr:,.2f} ({port_ret_pct:+.2f}%)</div><div class="sub">Base Pool ₹{start_cap_inr:,.2f} · Cash ₹{unalloc_cash_inr:,.2f}</div></div>
    <div class="kpi"><div class="kl">Alpha vs NIFTY 50</div><div class="kv">{alpha_pct:+.2f}%</div><div class="sub">NIFTY {nifty_now:,.2f} ({nifty_ret_pct:+.2f}%) · {e(regime)}</div></div>
    <div class="kpi"><div class="kl">Realized / Risk Metrics</div><div class="kv">₹{scorecard['realized_pnl_inr']:+,.2f}</div><div class="sub">Win {scorecard['win_rate_pct']}% · PF {scorecard['profit_factor']} · Beta {scorecard['port_beta']}</div></div>
    <div class="kpi"><div class="kl">Isolated Options Pool</div><div class="kv">₹{opt_cap_inr + opt_realized_inr:,.2f}</div><div class="sub">Pool ₹{opt_cap_inr:,.2f} · Realized ₹{opt_realized_inr:+,.2f} · 0% Naked</div></div>
  </div>
  <h2>1. Active Stocks (Cash FPI 150) Holdings</h2>
  <table><thead><tr><th>Symbol &amp; Sector</th><th class="num">Qty</th><th class="num">Avg Entry</th><th class="num">LTP</th><th class="num">Value</th><th class="num">Unrealized P&amp;L</th><th>Selection Basis</th></tr></thead><tbody>{h_rows}</tbody></table>
  <h2>2. Realized / Closed Trades History</h2>
  {cl_rows}
  <h2>3. Immutable Execution Order Book Audit Log</h2>
  <table><thead><tr><th>Order ID</th><th>Timestamp (IST)</th><th>Side</th><th>Symbol</th><th class="num">Qty</th><th class="num">Fill ₹</th><th class="num">Charges</th><th class="num">Net ₹</th><th>Audit Reason / Rule</th></tr></thead><tbody>{ob_rows}</tbody></table>
  {integrity_html}
  <div class="ft">
    <strong>Brokerage &amp; Statutory Cost Basis:</strong> Normal discount-broker CNC delivery (₹0 brokerage + 0.10% STT Buy/Sell + 0.015% Stamp Buy + NSE/SEBI/18% GST + ₹15.93 CDSL DP per exited SELL). Options strictly 100% defined-risk credit spreads/Iron Condors (₹20/leg discount broker + statutory).<br>
    <strong>Idle Cash Parking (Pro-Forma 6.5% LIQUIDBEES Overlay):</strong> ₹{liquid_info['idle_cash_inr']:,.2f} current idle cash est. ₹{liquid_info['monthly_est_inr']:,.2f}/mo (or ₹{liquid_info['riskoff_monthly_inr']:,.2f}/mo when NIFTY &le; EMA200 RISK-OFF). Verified via GitHub immutable commit history (SurajT777/algo-quant-hub).
  </div>
</body></html>"""


def build_client_basket_report_html(
    *,
    client_name: str,
    basket_mode: str,
    as_of: str,
    sim: dict,
    nifty_now: float,
    regime: str,
    scorecard: dict,
) -> str:
    """Generate printable/shareable Client Allocation Basket Proposal (.html/PDF) anytime in month."""
    e = html.escape
    cname = client_name.strip() or "Prospective Client"
    b_rows = "".join(
        f"<tr><td><strong>{e(r['Symbol'])}</strong><br><span style='color:#64748b;font-size:10px;'>{e(r.get('Industry', ''))}</span></td>"
        f"<td class='num'>{int(r['Qty'])}</td>"
        f"<td class='num'>₹{float(r['LTP']):,.2f}</td>"
        f"<td class='num'><strong>₹{float(r['Deployed_INR']):,.2f}</strong></td>"
        f"<td class='num'>₹{float(r['Est_Charges_INR']):,.2f}</td>"
        f"<td class='num'>₹{float(r['Idle_INR']):,.2f}</td>"
        f"<td>{e(r.get('Basis', 'FPI 150 Top-8'))}</td></tr>"
        for r in sim.get("rows", [])
    )
    opt_block = ""
    if float(sim.get("opt_capital_inr", 0.0)) > 0:
        opt_block = (
            f"<h2>2. Optional Hedged Options Overlay (0% Naked · Defined Risk)</h2>"
            f"<table><thead><tr><th>Pool ₹</th><th>Underlying &amp; Setup</th><th class='num'>Margin Lots</th><th class='num'>Est. Margin Used</th><th class='num'>Est. Weekly Credit</th><th class='num'>Hard Max Loss Cap</th></tr></thead>"
            f"<tbody><tr><td>₹{sim['opt_capital_inr']:,.2f}</td><td>{e(sim['opt_symbol'])} · {e(sim['opt_strategy'])}</td>"
            f"<td class='num'><strong>{sim['opt_lots']} Lots</strong></td><td class='num'>₹{sim['opt_margin_used_inr']:,.2f}</td>"
            f"<td class='num'>+₹{sim['opt_weekly_credit_inr']:,.2f}</td><td class='num'>-₹{sim['opt_max_loss_inr']:,.2f}</td></tr></tbody></table>"
        )
    gen_ts = ist_now().strftime("%Y-%m-%d %H:%M IST")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Client Investment Basket — {e(cname)} ({e(as_of)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #111827; margin: 28px 34px; line-height: 1.45; }}
  .hd {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #0f172a; padding-bottom: 12px; margin-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .sub {{ font-size: 12px; color: #475569; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .kl {{ font-size: 11px; color: #475569; text-transform: uppercase; font-weight: 600; }}
  .kv {{ font-size: 17px; font-weight: 700; margin-top: 4px; }}
  h2 {{ font-size: 14px; margin: 16px 0 8px; text-transform: uppercase; color: #0f172a; border-left: 3px solid #0284c7; padding-left: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-bottom: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-size: 10.5px; text-transform: uppercase; color: #334155; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .ft {{ font-size: 11px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 10px; margin-top: 18px; }}
  @media print {{ body {{ margin: 12mm; }} .no-print {{ display: none; }} }}
</style></head>
<body>
  <div class="hd">
    <div><h1>Algo Quant Terminal — Client Execution Basket ({e(cname)})</h1>
    <div class="sub">Mode: {e(basket_mode)} · Market Regime: {e(regime)} (NIFTY {nifty_now:,.2f}) · Equal-Weight Top-8</div></div>
    <div style="text-align:right;" class="sub">Quote Date: <strong>{e(as_of)}</strong><br>Prepared: {e(gen_ts)}</div>
  </div>
  <div class="no-print" style="margin-bottom:14px;"><button onclick="window.print()" style="padding:7px 14px;background:#0284c7;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:600;">🖨️ Save / Print PDF for Client</button></div>
  <div class="kpis">
    <div class="kpi"><div class="kl">Cash Basket Budget</div><div class="kv">₹{sim['cash_capital_inr']:,.2f}</div><div class="sub">8 Equal Slots · CNC Delivery</div></div>
    <div class="kpi"><div class="kl">Projected Deployment</div><div class="kv">₹{sim['deployed_inr']:,.2f} ({sim['deploy_pct']}%)</div><div class="sub">Brokerage/STT/GST: ₹{sim['charges_inr']:,.2f}</div></div>
    <div class="kpi"><div class="kl">Uninvested / LiquidBees</div><div class="kv">₹{sim['idle_inr']:,.2f}</div><div class="sub">Est. 6.5% Sweep +₹{sim['liquid_yr_inr']:,.2f}/yr</div></div>
    <div class="kpi"><div class="kl">5Y Audited Strategy Proof</div><div class="kv">{scorecard['audit_5y_cagr']:+.2f}% CAGR</div><div class="sub">Sharpe {scorecard['audit_5y_sharpe']} · MaxDD {scorecard['audit_5y_maxdd']}%</div></div>
  </div>
  <h2>1. Exact NSE Cash Delivery Execution Basket (As-Of {e(as_of)})</h2>
  <table><thead><tr><th>Stock &amp; Sector</th><th class="num">Buy Qty</th><th class="num">Est. LTP</th><th class="num">Deployed ₹</th><th class="num">Est. CNC Fees</th><th class="num">Slot Idle ₹</th><th>Selection Basis</th></tr></thead><tbody>{b_rows}</tbody></table>
  {opt_block}
  <div class="ft">
    <strong>Execution Notes:</strong> Quantities assume whole NSE CNC delivery shares at current market prices including STT (0.10%), Stamp Duty (0.015%), NSE/SEBI/GST statutory charges &amp; ₹0 discount brokerage. Educational quantitative model &amp; analytical simulation — verify client suitability before live order transmission.
  </div>
</body></html>"""


def load_client_baskets() -> list[dict]:
    """Load saved multi-client basket roster from backtests/client_baskets.json."""
    if CLIENT_BASKETS_JSON.exists():
        try:
            data = json.loads(CLIENT_BASKETS_JSON.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def save_client_basket_record(
    client_name: str,
    mode: str,
    cash_capital_inr: float,
    opt_capital_inr: float,
    sim_result: dict,
    as_of: str,
    telegram_alerts: bool = True,
    sync_github: bool = True,
) -> dict:
    """Save or update a client's live basket into backtests/client_baskets.json (reboot-proof)."""
    cname = client_name.strip()
    if not cname:
        return {"ok": False, "msg": "Enter a valid Client Name first."}
    cid = re.sub(r"[^a-z0-9]+", "-", cname.lower()).strip("-") or f"client-{len(load_client_baskets()) + 1}"
    roster = load_client_baskets()
    updated_existing = next((c for c in roster if c.get("id") == cid), None)
    cap_f = round(float(cash_capital_inr), 2)
    record = {
        "id": cid,
        "name": cname,
        "mode": mode,
        "cash_capital_inr": cap_f,
        "net_invested_inr": round(float(updated_existing.get("net_invested_inr", cap_f)) if updated_existing else cap_f, 2),
        "twrr_locked_factor": float(updated_existing.get("twrr_locked_factor", 1.0)) if updated_existing else 1.0,
        "last_cf_nav_inr": round(float(updated_existing.get("last_cf_nav_inr", cap_f)) if updated_existing else cap_f, 2),
        "cashflows": updated_existing.get("cashflows") if (updated_existing and updated_existing.get("cashflows")) else [{"date": as_of, "type": "INIT", "amount_inr": cap_f}],
        "opt_capital_inr": round(float(opt_capital_inr), 2),
        "unallocated_cash_inr": round(float(sim_result.get("idle_inr", 0.0)), 2),
        "charges_inr": round(float(sim_result.get("charges_inr", 0.0)), 2),
        "as_of": as_of,
        "saved_ist": ist_now().strftime("%Y-%m-%d %H:%M IST"),
        "telegram_alerts": bool(telegram_alerts),
        "holdings": [
            {
                "Symbol": str(r["Symbol"]).upper(),
                "Industry": str(r.get("Industry", "")),
                "Qty": int(r["Qty"]),
                "Entry_Price": float(r["LTP"]),
            }
            for r in sim_result.get("rows", [])
            if int(r["Qty"]) > 0
        ],
    }
    updated = [c for c in roster if c.get("id") != cid]
    updated.append(record)
    raw_txt = json.dumps(updated, indent=2)
    CLIENT_BASKETS_JSON.write_text(raw_txt, encoding="utf-8")
    sync = save_repo_file("backtests/client_baskets.json", raw_txt, f"Save client basket: {cname} ({as_of})") if sync_github else {"status": "LOCAL"}
    return {"ok": True, "record": record, "count": len(updated), "sync": sync}


def delete_client_basket_record(client_id: str, sync_github: bool = True) -> dict:
    roster = load_client_baskets()
    filtered = [c for c in roster if c.get("id") != client_id]
    if len(filtered) == len(roster):
        return {"ok": False, "msg": "Client ID not found."}
    raw_txt = json.dumps(filtered, indent=2)
    CLIENT_BASKETS_JSON.write_text(raw_txt, encoding="utf-8")
    sync = save_repo_file("backtests/client_baskets.json", raw_txt, f"Remove client basket: {client_id}") if sync_github else {"status": "LOCAL"}
    return {"ok": True, "count": len(filtered), "sync": sync}


def record_client_cashflow(
    client_id: str,
    cf_type: str,
    amount_inr: float,
    live_nav_before_inr: float,
    sync_github: bool = True,
) -> dict:
    """Record mid-month client DEPOSIT or WITHDRAWAL cleanly and lock prior sub-period for true TWRR."""
    amt = abs(float(amount_inr))
    if amt <= 0:
        return {"ok": False, "msg": "Amount must be > 0."}
    kind = str(cf_type).upper().strip()
    if kind not in ("DEPOSIT", "WITHDRAWAL"):
        return {"ok": False, "msg": "cf_type must be DEPOSIT or WITHDRAWAL."}

    roster = load_client_baskets()
    target = next((c for c in roster if c.get("id") == client_id), None)
    if not target:
        return {"ok": False, "msg": "Client not found in roster."}

    idle_now = float(target.get("unallocated_cash_inr", 0.0))
    if kind == "WITHDRAWAL" and amt > live_nav_before_inr:
        return {"ok": False, "msg": f"Withdrawal ₹{amt:,.0f} exceeds live NAV ₹{live_nav_before_inr:,.0f}."}

    prev_factor = float(target.get("twrr_locked_factor", 1.0))
    prev_base_nav = max(1.0, float(target.get("last_cf_nav_inr", target.get("cash_capital_inr", live_nav_before_inr))))
    sub_factor = max(0.01, float(live_nav_before_inr) / prev_base_nav)
    new_locked_factor = round(prev_factor * sub_factor, 8)

    signed_amt = amt if kind == "DEPOSIT" else -amt
    new_idle = round(idle_now + signed_amt, 2)
    new_net_inv = round(max(1.0, float(target.get("net_invested_inr", target.get("cash_capital_inr", 0.0))) + signed_amt), 2)
    new_post_nav = round(max(1.0, float(live_nav_before_inr) + signed_amt), 2)

    cfs = list(target.get("cashflows") or [])
    today_s = ist_today().strftime("%Y-%m-%d")
    cfs.append({
        "date": today_s,
        "type": kind,
        "amount_inr": round(amt, 2),
        "nav_before_inr": round(float(live_nav_before_inr), 2),
        "sub_ret_pct": round((sub_factor - 1.0) * 100.0, 2),
    })

    target["twrr_locked_factor"] = new_locked_factor
    target["last_cf_nav_inr"] = new_post_nav
    target["net_invested_inr"] = new_net_inv
    target["unallocated_cash_inr"] = new_idle
    target["cash_capital_inr"] = new_net_inv
    target["cashflows"] = cfs
    target["saved_ist"] = ist_now().strftime("%Y-%m-%d %H:%M IST")

    raw_txt = json.dumps(roster, indent=2)
    CLIENT_BASKETS_JSON.write_text(raw_txt, encoding="utf-8")
    sync = save_repo_file("backtests/client_baskets.json", raw_txt, f"Client cashflow {kind} {client_id}: ₹{amt:,.0f}") if sync_github else {"status": "LOCAL"}
    return {
        "ok": True,
        "client": target["name"],
        "twrr_pct": round((new_locked_factor - 1.0) * 100.0, 2),
        "net_invested_inr": new_net_inv,
        "new_idle_inr": new_idle,
        "sync": sync,
    }


def create_manual_client(
    client_name: str,
    starting_cash_inr: float = 500000.0,
    opt_capital_inr: float = 0.0,
    telegram_alerts: bool = True,
    sync_github: bool = True,
) -> dict:
    """Create a fresh client manual ledger with idle cash ready for Buy/Sell/Import."""
    cname = client_name.strip()
    if not cname:
        return {"ok": False, "msg": "Client Name likhein."}
    cid = re.sub(r"[^a-z0-9]+", "-", cname.lower()).strip("-") or f"client-{len(load_client_baskets()) + 1}"
    roster = load_client_baskets()
    if any(c.get("id") == cid for c in roster):
        return {"ok": False, "msg": f"Client '{cname}' pehle se saved hai. Upar dropdown se select karein."}
    cap_f = round(max(1000.0, float(starting_cash_inr)), 2)
    today_s = ist_today().strftime("%Y-%m-%d")
    rec = {
        "id": cid,
        "name": cname,
        "mode": "Manual Desk",
        "cash_capital_inr": cap_f,
        "net_invested_inr": cap_f,
        "twrr_locked_factor": 1.0,
        "last_cf_nav_inr": cap_f,
        "cashflows": [{"date": today_s, "type": "INIT", "amount_inr": cap_f}],
        "opt_capital_inr": round(max(0.0, float(opt_capital_inr)), 2),
        "unallocated_cash_inr": cap_f,
        "charges_inr": 0.0,
        "as_of": today_s,
        "saved_ist": ist_now().strftime("%Y-%m-%d %H:%M IST"),
        "telegram_alerts": bool(telegram_alerts),
        "holdings": [],
        "trade_log": [],
    }
    roster.append(rec)
    raw_txt = json.dumps(roster, indent=2)
    CLIENT_BASKETS_JSON.write_text(raw_txt, encoding="utf-8")
    sync = save_repo_file("backtests/client_baskets.json", raw_txt, f"Create manual client: {cname}") if sync_github else {"status": "LOCAL"}
    return {"ok": True, "record": rec, "sync": sync}


def apply_manual_client_trade(
    client_id: str,
    side: str,
    symbol: str,
    qty: int,
    price_inr: float = 0.0,
    note: str = "Manual Advisor Entry",
    sync_github: bool = True,
) -> dict:
    """Execute a clean manual BUY / SELL / IMPORT_HOLD on a saved client ledger with discount CNC fees."""
    sym = str(symbol or "").strip().upper().replace(".NS", "")
    q = int(qty)
    act = str(side).upper().strip()
    if not sym:
        return {"ok": False, "msg": "Valid NSE stock symbol dalein (e.g. HDFCBANK)."}
    if q <= 0:
        return {"ok": False, "msg": "Quantity 0 se zyada honi chahiye."}
    if act not in ("BUY", "SELL", "IMPORT_HOLD"):
        return {"ok": False, "msg": f"Unsupported action: {act}"}

    roster = load_client_baskets()
    target = next((c for c in roster if c.get("id") == client_id), None)
    if not target:
        return {"ok": False, "msg": "Selected client roster mein nahi mila."}

    px = float(price_inr or 0.0)
    if px <= 0.0:
        try:
            q_df = fetch_latest_closes([sym])
            if sym in q_df and not q_df[sym].dropna().empty:
                px = float(q_df[sym].dropna().iloc[-1])
        except Exception:
            px = 0.0
    if px <= 0.0 or math.isnan(px):
        return {"ok": False, "msg": f"{sym} ka live LTP nahi mila — exact Trade Price ₹ enter karein."}
    px = round(px, 2)

    gross = round(q * px, 2)
    held_list = list(target.get("holdings") or [])
    h_idx = next((i for i, h in enumerate(held_list) if str(h.get("Symbol", "")).upper() == sym), None)
    idle_cash = float(target.get("unallocated_cash_inr", 0.0))
    fee = 0.0
    realized = 0.0

    if act == "BUY":
        fee = round(float(CNC_PROFILE.compute_leg_cost(gross, "buy")["total"]), 2)
        total_out = round(gross + fee, 2)
        if total_out > idle_cash + 1.0:
            return {
                "ok": False,
                "msg": f"Idle Cash ₹{idle_cash:,.2f} kam hai (Order + Fee = ₹{total_out:,.2f}). Pehle Cash Deposit add karein ya Qty kam karein.",
            }
        idle_cash = round(idle_cash - total_out, 2)
        if h_idx is not None:
            old_q = int(held_list[h_idx]["Qty"])
            old_px = float(held_list[h_idx]["Entry_Price"])
            new_q = old_q + q
            new_avg = round(((old_q * old_px) + (q * px)) / new_q, 2)
            held_list[h_idx]["Qty"] = new_q
            held_list[h_idx]["Entry_Price"] = new_avg
        else:
            held_list.append({"Symbol": sym, "Industry": "Manual / Equity", "Qty": q, "Entry_Price": px})

    elif act == "SELL":
        if h_idx is None:
            return {"ok": False, "msg": f"{sym} client holdings mein nahi hai."}
        old_q = int(held_list[h_idx]["Qty"])
        if q > old_q:
            return {"ok": False, "msg": f"Sirf {old_q} shares hold hain — {q} sell nahi ho sakte."}
        old_px = float(held_list[h_idx]["Entry_Price"])
        fee = round(float(CNC_PROFILE.compute_leg_cost(gross, "sell")["total"]) + CDSL_DP_CHARGE_INR, 2)
        net_in = round(gross - fee, 2)
        realized = round(net_in - (q * old_px), 2)
        idle_cash = round(idle_cash + net_in, 2)
        rem_q = old_q - q
        if rem_q <= 0:
            held_list.pop(h_idx)
        else:
            held_list[h_idx]["Qty"] = rem_q

    else:  # IMPORT_HOLD (existing external holding imported without debiting idle cash)
        if h_idx is not None:
            old_q = int(held_list[h_idx]["Qty"])
            old_px = float(held_list[h_idx]["Entry_Price"])
            new_q = old_q + q
            held_list[h_idx]["Qty"] = new_q
            held_list[h_idx]["Entry_Price"] = round(((old_q * old_px) + (q * px)) / new_q, 2)
        else:
            held_list.append({"Symbol": sym, "Industry": "Imported Holding", "Qty": q, "Entry_Price": px})
        target["net_invested_inr"] = round(float(target.get("net_invested_inr", target.get("cash_capital_inr", 0.0))) + gross, 2)
        target["cash_capital_inr"] = target["net_invested_inr"]
        target["last_cf_nav_inr"] = round(float(target.get("last_cf_nav_inr", 0.0)) + gross, 2)

    tlog = list(target.get("trade_log") or [])
    tlog.append({
        "Timestamp_IST": ist_now().strftime("%Y-%m-%d %H:%M IST"),
        "Side": act,
        "Symbol": sym,
        "Qty": q,
        "Price_INR": px,
        "Charges_INR": fee,
        "Gross_INR": gross,
        "Realized_INR": realized,
        "Note": note,
    })

    target["holdings"] = held_list
    target["unallocated_cash_inr"] = idle_cash
    target["charges_inr"] = round(float(target.get("charges_inr", 0.0)) + fee, 2)
    target["trade_log"] = tlog[-100:]
    target["saved_ist"] = ist_now().strftime("%Y-%m-%d %H:%M IST")

    raw_txt = json.dumps(roster, indent=2)
    CLIENT_BASKETS_JSON.write_text(raw_txt, encoding="utf-8")
    sync = save_repo_file("backtests/client_baskets.json", raw_txt, f"Manual client trade {act} {sym} x{q} ({target['name']})") if sync_github else {"status": "LOCAL"}
    return {
        "ok": True,
        "client": target["name"],
        "side": act,
        "symbol": sym,
        "qty": q,
        "price_inr": px,
        "fee_inr": fee,
        "idle_cash_inr": idle_cash,
        "sync": sync,
    }


def evaluate_all_clients_and_diffs(
    clients: list[dict],
    price_map: dict[str, float],
    target_picks: list[dict],
) -> list[dict]:
    """Evaluate every saved client's MTM NAV, Return %, and exact BUY/SELL rebalance diff vs target Top-8."""
    target_syms = {str(h["Symbol"]).upper(): h for h in target_picks}
    out: list[dict] = []
    for c in clients:
        cash_cap = max(1.0, float(c.get("cash_capital_inr", 200000.0)))
        net_inv = max(1.0, float(c.get("net_invested_inr", cash_cap)))
        locked_factor = float(c.get("twrr_locked_factor", 1.0))
        last_cf_nav = max(1.0, float(c.get("last_cf_nav_inr", net_inv)))
        idle_c = float(c.get("unallocated_cash_inr", 0.0))
        held_list = c.get("holdings", [])
        held_map = {str(h["Symbol"]).upper(): int(h.get("Qty", 0)) for h in held_list}

        cur_val = idle_c
        held_syms_in_tgt = 0
        diff_orders: list[dict] = []
        freed_cash = idle_c

        for h in held_list:
            sym = str(h["Symbol"]).upper()
            q = int(h.get("Qty", 0))
            px = float(price_map.get(sym) or h.get("Entry_Price") or 0.0)
            cur_val += q * px
            if sym in target_syms:
                held_syms_in_tgt += 1
            else:
                freed_cash += max(0.0, q * px - 35.0)
                if q > 0 and px > 0:
                    diff_orders.append({"Side": "SELL", "Symbol": sym, "Qty": q, "Est_Px": round(px, 2), "Value_INR": round(q * px, 2)})

        new_picks = [s for s in target_syms if s not in held_map]
        if new_picks and freed_cash > 0:
            per_slot = freed_cash / len(new_picks)
            for s in new_picks:
                t_info = target_syms[s]
                px = float(price_map.get(s) or t_info.get("LTP") or t_info.get("Entry") or 0.0)
                if px > 0:
                    q_buy = max(0, math.floor((per_slot * 0.996) / px))
                    if q_buy > 0:
                        diff_orders.append({"Side": "BUY", "Symbol": s, "Qty": q_buy, "Est_Px": round(px, 2), "Value_INR": round(q_buy * px, 2)})

        ret_pct = ((cur_val / net_inv) - 1.0) * 100.0
        cur_sub_factor = max(0.01, cur_val / last_cf_nav)
        twrr_pct = round(((locked_factor * cur_sub_factor) - 1.0) * 100.0, 2)
        diff_txt = " | ".join(f"{d['Side']} {d['Symbol']} x{d['Qty']}" for d in diff_orders) or "Aligned (0 trades)"
        out.append({
            "id": c.get("id", ""),
            "name": c.get("name", "Client"),
            "mode": c.get("mode", "Model"),
            "as_of": c.get("as_of", "--"),
            "cash_capital_inr": cash_cap,
            "net_invested_inr": net_inv,
            "opt_capital_inr": float(c.get("opt_capital_inr", 0.0)),
            "live_nav_inr": round(cur_val, 2),
            "pnl_inr": round(cur_val - net_inv, 2),
            "ret_pct": round(ret_pct, 2),
            "twrr_pct": twrr_pct,
            "cf_count": len(c.get("cashflows") or []),
            "telegram_alerts": bool(c.get("telegram_alerts", True)),
            "aligned": len(diff_orders) == 0,
            "diff_orders": diff_orders,
            "diff_summary": diff_txt,
        })
    return out


def format_clients_update_telegram(
    clients: list[dict],
    target_picks: list[dict],
    price_map: dict[str, float],
    headline: str,
    alert_symbols: list[str] | None = None,
) -> str:
    """Build concise multi-client Telegram alert text when Rebalance or Shock Alert triggers."""
    active = [c for c in clients if c.get("telegram_alerts", True)]
    if not active:
        return ""
    evals = evaluate_all_clients_and_diffs(active, price_map, target_picks)
    alert_set = {str(s).upper() for s in (alert_symbols or [])}

    lines = [f"📣 {headline}"]
    for ev, raw in zip(evals, active):
        held_map = {str(h["Symbol"]).upper(): int(h.get("Qty", 0)) for h in raw.get("holdings", [])}
        if alert_set:
            hits = [f"{s} x{held_map[s]}" for s in alert_set if s in held_map]
            if not hits:
                continue
            lines.append(f"• {ev['name']} (NAV ₹{ev['live_nav_inr']:,.0f}, {ev['ret_pct']:+.2f}%): Watch {', '.join(hits)}")
        else:
            lines.append(f"• {ev['name']} (NAV ₹{ev['live_nav_inr']:,.0f}, {ev['ret_pct']:+.2f}%): {ev['diff_summary']}")
    return "\n".join(lines)[:3800] if len(lines) > 1 else ""


def get_capital_basket_rules(cash_capital_inr: float, selected_count: int) -> dict:
    """Institutional NSE CNC stock-count, slot-size & DP-fee rules from ₹1 Lakh to ₹1 Crore+."""
    cap = max(100000.0, float(cash_capital_inr))
    cnt = max(1, int(selected_count))
    if cap < 150000.0:
        tier, rec, min_n, max_n, min_slot, max_wt, max_sec = "₹1L – ₹1.5L (Micro Concentrated)", 5, 4, 6, 16500.0, 25.0, 40.0
    elif cap < 350000.0:
        tier, rec, min_n, max_n, min_slot, max_wt, max_sec = "₹1.5L – ₹3.5L (Core Model Tier)", 8, 6, 9, 22000.0, 18.0, 35.0
    elif cap < 1500000.0:
        tier, rec, min_n, max_n, min_slot, max_wt, max_sec = "₹3.5L – ₹15L (Growth Basket)", 8, 7, 10, 40000.0, 15.0, 30.0
    elif cap < 3500000.0:
        tier, rec, min_n, max_n, min_slot, max_wt, max_sec = "₹15L – ₹35L (HNI Diversified)", 10, 8, 12, 125000.0, 12.0, 25.0
    else:
        tier, rec, min_n, max_n, min_slot, max_wt, max_sec = "₹35L – ₹1Cr+ (Institutional Caps)", 12, 10, 15, 300000.0, 10.0, 25.0

    per_slot = cap / cnt
    dp_drag_pct = round(((15.93 + 18.0) / max(1.0, per_slot)) * 100.0, 2)
    if cnt > max_n:
        status, sev = f"OVER-FRAGMENTED ({cnt} > max {max_n})", "pill-r"
        advice = f"₹{cap:,.0f} par {cnt} stocks se per-slot ₹{per_slot:,.0f} chhota ho raha hai (exit cost drag ~{dp_drag_pct}%). Ideal: {rec} stocks (max {max_n})."
    elif cnt < min_n:
        status, sev = f"CONCENTRATED ({cnt} < min {min_n})", "pill-a"
        advice = f"Sirf {cnt} stocks par single-stock crash risk high hai. Ideal: {rec} stocks (min {min_n})."
    elif per_slot < min_slot:
        status, sev = "SMALL SLOT WARNING", "pill-a"
        advice = f"Slot ₹{per_slot:,.0f} minimum ₹{min_slot:,.0f} se thoda kam hai; expensive stocks mein 0-1 qty issue aa sakta hai."
    else:
        status, sev = f"OPTIMAL FIT ({cnt} STOCKS)", "pill-g"
        advice = f"Recommended {min_n}–{max_n} stocks | Max {max_wt:.0f}% per stock & {max_sec:.0f}% per sector | Min ₹{min_slot:,.0f}/slot (DP drag ~{dp_drag_pct}%)."

    return {
        "tier": tier,
        "recommended": rec,
        "min_stocks": min_n,
        "max_stocks": max_n,
        "min_slot_inr": min_slot,
        "actual_slot_inr": round(per_slot, 2),
        "max_stock_wt_pct": max_wt,
        "max_sector_wt_pct": max_sec,
        "dp_drag_pct": dp_drag_pct,
        "status": status,
        "severity": sev,
        "advice": advice,
    }


def compute_calls_and_average_sim(
    sim_rows: list[dict],
    cash_capital_inr: float,
    focus_sym: str | None = None,
    dip_pct: float = -8.0,
    add_tranche_pct: float = 100.0,
    max_stock_wt_pct: float = 15.0,
) -> dict:
    """Compute Buy / ATR-SL / 2R-3R Targets & Mid-Month Averaging / Buy-on-Dip risk analysis."""
    syms = [str(r["Symbol"]).upper() for r in sim_rows if r.get("Symbol")]
    if not syms:
        return {"calls": [], "avg_sim": None}

    tech: dict[str, dict] = {}
    try:
        tkrs = [f"{s}.NS" for s in syms]
        raw = yf.download(tkrs, period="10mo", interval="1d", progress=False, auto_adjust=True, threads=True)
        is_multi = isinstance(raw.columns, pd.MultiIndex)
        for s in syms:
            col = f"{s}.NS"
            try:
                c = raw["Close"][col].dropna() if is_multi else raw["Close"].dropna()
                h = (raw["High"][col] if is_multi else raw["High"]).reindex(c.index).ffill()
                l = (raw["Low"][col] if is_multi else raw["Low"]).reindex(c.index).ffill()
                v = (raw["Volume"][col] if is_multi else raw["Volume"]).reindex(c.index).fillna(0.0)
                if len(c) < 20:
                    continue
                px = float(c.iloc[-1])
                e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
                e200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1]) if len(c) >= 180 else e50
                tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
                atr14 = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
                v_avg = float(v.iloc[-21:-1].mean()) if len(v) > 21 else float(v.mean())
                rvol = float(v.iloc[-1] / v_avg) if v_avg > 0 else 1.0
                tech[s] = {"atr14": atr14, "e50": e50, "e200": e200, "rvol": rvol, "close": px}
            except Exception:
                continue
    except Exception:
        pass

    cap = max(1.0, float(cash_capital_inr))
    calls: list[dict] = []
    for r in sim_rows:
        s = str(r["Symbol"]).upper()
        ltp = float(r.get("LTP") or 0.0)
        qty = int(r.get("Qty") or 0)
        if ltp <= 0:
            continue
        t = tech.get(s, {})
        atr14 = float(t.get("atr14") or (ltp * 0.025))
        e50 = float(t.get("e50") or ltp)
        e200 = float(t.get("e200") or ltp)
        rvol = float(t.get("rvol") or 1.0)

        risk_pts = min(max(1.5 * atr14, ltp * 0.045), ltp * 0.11)
        sl_px = round(max(1.0, ltp - risk_pts), 2)
        t1_px = round(ltp + 2.0 * risk_pts, 2)
        t2_px = round(ltp + 3.0 * risk_pts, 2)
        risk_pct = round((risk_pts / ltp) * 100.0, 1)
        max_loss_inr = round(qty * risk_pts, 2)
        wt_pct = round((qty * ltp / cap) * 100.0, 1)

        if ltp < e200:
            avg_rule, rule_sev = "NO AVG (<EMA200 EXIT)", "pill-r"
        elif ltp < e50 or rvol >= 1.8:
            avg_rule, rule_sev = "WAIT (BELOW EMA50 / VOL)", "pill-a"
        elif wt_pct >= max_stock_wt_pct:
            avg_rule, rule_sev = "MAX WT REACHED", "pill-a"
        else:
            avg_rule, rule_sev = "1 DIP ADD ALLOWED", "pill-g"

        calls.append({
            "Symbol": s,
            "Qty": qty,
            "Wt_Pct": wt_pct,
            "Entry": round(ltp, 2),
            "SL": sl_px,
            "Risk_Pct": risk_pct,
            "T1_2R": t1_px,
            "T2_3R": t2_px,
            "Max_Port_Loss_INR": max_loss_inr,
            "Avg_Rule": avg_rule,
            "Rule_Sev": rule_sev,
            "Above_E50": ltp >= e50,
            "Above_E200": ltp >= e200,
            "RVOL": round(rvol, 2),
        })

    avg_sim = None
    if calls:
        target_call = next((c for c in calls if c["Symbol"] == (focus_sym or "").upper()), calls[0])
        base_qty = max(1, int(target_call["Qty"]))
        entry0 = float(target_call["Entry"])
        dip_px = round(max(1.0, entry0 * (1.0 + float(dip_pct) / 100.0)), 2)
        add_budget = (base_qty * entry0) * (max(0.0, float(add_tranche_pct)) / 100.0)
        add_qty = max(0, math.floor(add_budget / dip_px)) if dip_px > 0 else 0
        tot_qty = base_qty + add_qty
        new_avg = round(((base_qty * entry0) + (add_qty * dip_px)) / max(1, tot_qty), 2)
        tot_cost = (base_qty * entry0) + (add_qty * dip_px)
        new_cap = cap + (add_qty * dip_px) if tot_cost > cap else cap
        new_wt_pct = round(((tot_qty * dip_px) / max(1.0, new_cap)) * 100.0, 1)
        new_loss_at_sl = round(tot_qty * max(0.0, new_avg - float(target_call["SL"])), 2)
        be_move_pct = round(((new_avg / dip_px) - 1.0) * 100.0, 1) if dip_px > 0 else 0.0

        if not target_call["Above_E200"]:
            verdict, v_sev = "BLOCK AVERAGE — BELOW EMA200 TREND BREAK", "pill-r"
            why = "Averaging a falling stock below 200 EMA turns a -5% dip into a major portfolio drawdown; cut at SL instead."
        elif new_wt_pct > max(18.0, max_stock_wt_pct + 2.0):
            verdict, v_sev = f"OVERWEIGHT WARNING ({new_wt_pct}% IN ONE STOCK)", "pill-r"
            why = f"Single-stock weight jumps from {target_call['Wt_Pct']}% -> {new_wt_pct}% (cap {max_stock_wt_pct:.0f}%). Cut SL risk jumps to ₹{new_loss_at_sl:,.0f}."
        elif not target_call["Above_E50"] or target_call["RVOL"] >= 1.8:
            verdict, v_sev = "CAUTION — WAIT FOR BASE / EMA50 RECLAIM", "pill-a"
            why = f"RVOL {target_call['RVOL']}x or below EMA50 — let distribution cool down before adding dip tranche."
        else:
            verdict, v_sev = f"CONTROLLED DIP ADD ALLOWED ({new_wt_pct}% WT)", "pill-g"
            why = f"Trend intact (>EMA50/200). Breakeven improves from {entry0:,.2f} -> {new_avg:,.2f} (+{be_move_pct}% bounce needed). Keep hard SL at ₹{target_call['SL']:,.2f}."

        avg_sim = {
            "Symbol": target_call["Symbol"],
            "Entry0": entry0,
            "Base_Qty": base_qty,
            "Dip_Px": dip_px,
            "Add_Qty": add_qty,
            "Tot_Qty": tot_qty,
            "New_Avg": new_avg,
            "Old_Wt_Pct": target_call["Wt_Pct"],
            "New_Wt_Pct": new_wt_pct,
            "SL": target_call["SL"],
            "New_Loss_At_SL_INR": new_loss_at_sl,
            "Breakeven_Bounce_Pct": be_move_pct,
            "Verdict": verdict,
            "Severity": v_sev,
            "Why": why,
        }

    return {
        "Symbol": target_call["Symbol"],
        "Entry0": entry0,
        "Base_Qty": base_qty,
        "Dip_Px": dip_px,
        "Add_Qty": add_qty,
        "Tot_Qty": tot_qty,
        "New_Avg": new_avg,
        "Old_Wt_Pct": target_call["Wt_Pct"],
        "New_Wt_Pct": new_wt_pct,
        "SL": target_call["SL"],
        "New_Loss_At_SL_INR": new_loss_at_sl,
        "Breakeven_Bounce_Pct": be_move_pct,
        "Verdict": verdict,
        "Severity": v_sev,
        "Why": why,
    } if False else {"calls": calls, "avg_sim": avg_sim}


TAX_CHARGES_JSON = ROOT / "backtests" / "tax_charges_config.json"
DEFAULT_TAX_CHARGES = {
    "fy_regime": "FY 2026-27 (Finance Act 2026)",
    "stcg_pct": 20.0,
    "ltcg_pct": 12.5,
    "ltcg_exempt_inr": 125000.0,
    "ltcg_days": 365,
    "opt_stt_sell_pct": 0.15,
    "opt_exch_txn_pct": 0.03503,
    "opt_stamp_buy_pct": 0.003,
    "opt_brok_per_leg": 20.0,
    "cnc_stt_pct": 0.10,
    "cnc_stamp_buy_pct": 0.015,
    "cdsl_dp_inr": 15.93,
    "budget_watch": "Union Budget 2027-28 (Feb 1, 2027) — editable post-Budget override",
}


def load_tax_charges_config() -> dict:
    """Load editable current/post-Budget India tax & STT charges config safely."""
    out = dict(DEFAULT_TAX_CHARGES)
    if TAX_CHARGES_JSON.exists():
        try:
            raw = json.loads(TAX_CHARGES_JSON.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k in out and v is not None:
                        out[k] = type(out[k])(v) if not isinstance(out[k], str) else str(v)
        except Exception:
            pass
    return out


def save_tax_charges_config(cfg: dict) -> dict:
    """Persist updated post-Budget tax & STT rates locally + sync to GitHub if enabled."""
    merged = load_tax_charges_config()
    for k, dv in DEFAULT_TAX_CHARGES.items():
        if k in cfg and cfg[k] is not None:
            merged[k] = type(dv)(cfg[k]) if not isinstance(dv, str) else str(cfg[k])
    return save_repo_file(
        "backtests/tax_charges_config.json",
        json.dumps(merged, indent=2),
        f"Update India Tax & STT config ({merged['fy_regime']})",
    )


def analyze_portfolio_tax_lots(
    open_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    price_map: dict[str, float],
    as_of_str: str | None = None,
) -> dict:
    """Budget-configurable India FY STCG vs LTCG Tax-Lot Harvester before March 31."""
    cfg = load_tax_charges_config()
    stcg_r = float(cfg["stcg_pct"]) / 100.0
    ltcg_r = float(cfg["ltcg_pct"]) / 100.0
    ltcg_ex = float(cfg["ltcg_exempt_inr"])
    ltcg_d = max(1, int(cfg["ltcg_days"]))
    dp_chg = float(cfg["cdsl_dp_inr"])
    cnc_stt_r = float(cfg["cnc_stt_pct"]) / 100.0

    as_of_d = ist_today()
    if as_of_str:
        try:
            as_of_d = datetime.strptime(str(as_of_str)[:10], "%Y-%m-%d").date()
        except Exception:
            pass
    fy_start = date(as_of_d.year if as_of_d.month >= 4 else as_of_d.year - 1, 4, 1)
    fy_end = date(fy_start.year + 1, 3, 31)
    fy_lbl = f"FY {fy_start.year}-{str(fy_end.year)[2:]}"
    days_to_fy_end = max(0, (fy_end - as_of_d).days)

    real_stcg, real_ltcg = 0.0, 0.0
    if hist_df is not None and not hist_df.empty:
        for _, tr in hist_df.iterrows():
            try:
                ex_d = datetime.strptime(str(tr["Exit_Date"])[:10], "%Y-%m-%d").date()
                en_d = datetime.strptime(str(tr["Entry_Date"])[:10], "%Y-%m-%d").date()
            except Exception:
                continue
            if fy_start <= ex_d <= fy_end:
                pnl = float(tr.get("Realized_PnL_INR") or 0.0)
                if (ex_d - en_d).days >= ltcg_d:
                    real_ltcg += pnl
                else:
                    real_stcg += pnl

    ltcg_exempt_rem = max(0.0, ltcg_ex - max(0.0, real_ltcg))
    lots: list[dict] = []
    tot_unr_stcg, tot_unr_ltcg, harvest_loss_avail = 0.0, 0.0, 0.0

    if open_df is not None and not open_df.empty:
        for _, r in open_df.iterrows():
            if str(r.get("Status", "OPEN")) != "OPEN":
                continue
            sym = str(r["Symbol"]).upper()
            qty = int(r["Qty"])
            entry_px = float(r["Entry_Price"])
            ltp = float(price_map.get(sym) or entry_px)
            en_s = str(r.get("Entry_Date", as_of_d.strftime("%Y-%m-%d")))[:10]
            try:
                en_d = datetime.strptime(en_s, "%Y-%m-%d").date()
            except Exception:
                en_d = as_of_d
            held_days = max(0, (as_of_d - en_d).days)
            is_ltcg = held_days >= ltcg_d
            days_to_ltcg = max(0, ltcg_d - held_days)
            gross_val = qty * ltp
            est_exit_base = CNC_PROFILE.compute_leg_cost(gross_val, "sell")["total"]
            est_exit_c = (est_exit_base + gross_val * (cnc_stt_r - 0.001) + dp_chg) if qty > 0 else 0.0
            cost_basis = qty * entry_px + float(r.get("Entry_Charges_INR") or 0.0)
            net_pnl = round(gross_val - est_exit_c - cost_basis, 2)

            if is_ltcg:
                tot_unr_ltcg += net_pnl
                if net_pnl > 0 and ltcg_exempt_rem > 0:
                    action, sev = "LTCG 0% EXEMPT STEP-UP", "pill-g"
                    tax_est = 0.0
                elif net_pnl < -1500.0 and real_ltcg > ltcg_ex:
                    action, sev = f"LTCG LOSS HARVEST ({cfg['ltcg_pct']}%)", "pill-a"
                    tax_est = round(net_pnl * ltcg_r, 2)
                else:
                    action, sev = "LONG-TERM HOLD", "pill-n"
                    tax_est = round(max(0.0, net_pnl) * ltcg_r, 2)
            else:
                tot_unr_stcg += net_pnl
                if days_to_ltcg <= 45 and net_pnl >= 3000.0:
                    save_inr = round(net_pnl * max(0.0, stcg_r - (0.0 if ltcg_exempt_rem >= net_pnl else ltcg_r)), 2)
                    action, sev = f"HOLD {days_to_ltcg}D -> SAVE ₹{save_inr:,.0f} TAX", "pill-g"
                    tax_est = round(net_pnl * stcg_r, 2)
                elif net_pnl <= -1500.0 and (real_stcg > 0 or days_to_fy_end <= 95):
                    shield = round(abs(net_pnl) * stcg_r, 2)
                    harvest_loss_avail += abs(net_pnl)
                    action, sev = f"TAX-LOSS HARVEST ({cfg['stcg_pct']:g}% = ₹{shield:,.0f})", "pill-a"
                    tax_est = -shield
                else:
                    action, sev = f"STCG LOT ({cfg['stcg_pct']:g}% IF SOLD)", "pill-n"
                    tax_est = round(max(0.0, net_pnl) * stcg_r, 2)

            lots.append({
                "Symbol": sym,
                "Entry_Date": en_s,
                "Qty": qty,
                "Held_Days": held_days,
                "Class": f"LTCG ({cfg['ltcg_pct']:g}%)" if is_ltcg else f"STCG ({cfg['stcg_pct']:g}%)",
                "Days_To_LTCG": days_to_ltcg,
                "Unrealized_Net_INR": net_pnl,
                "Est_Tax_Impact_INR": tax_est,
                "Tax_Action": action,
                "Severity": sev,
            })

    est_real_stcg_tax = round(max(0.0, real_stcg) * stcg_r, 2)
    est_real_ltcg_tax = round(max(0.0, real_ltcg - ltcg_ex) * ltcg_r, 2)
    potential_shield = round(min(max(0.0, real_stcg), harvest_loss_avail) * stcg_r, 2)

    return {
        "fy_label": fy_lbl,
        "days_to_fy_end": days_to_fy_end,
        "realized_stcg_inr": round(real_stcg, 2),
        "realized_ltcg_inr": round(real_ltcg, 2),
        "ltcg_exempt_rem_inr": round(ltcg_exempt_rem, 2),
        "unrealized_stcg_inr": round(tot_unr_stcg, 2),
        "unrealized_ltcg_inr": round(tot_unr_ltcg, 2),
        "harvest_loss_pool_inr": round(harvest_loss_avail, 2),
        "potential_stcg_shield_inr": potential_shield,
        "est_fy_tax_inr": round(est_real_stcg_tax + est_real_ltcg_tax, 2),
        "tax_config": cfg,
        "lots": lots,
    }


def build_multi_client_split_tickets(
    evals: list[dict],
    pin_ok: bool = False,
    live_confirm: bool = False,
    angel_mode: str = "MARKET_325",
) -> dict:
    """Build multi-client proportional execution tickets with Triple Safety Lock for Angel SmartAPI."""
    per_client_rows: list[dict] = []
    agg_basket: dict[tuple[str, str], dict] = {}
    for ev in evals:
        cname = ev.get("name", "Client")
        for ord_d in ev.get("diff_orders", []):
            side = str(ord_d["Side"]).upper()
            sym = str(ord_d["Symbol"]).upper()
            qty = int(ord_d["Qty"])
            px = float(ord_d["Est_Px"])
            if qty <= 0:
                continue
            per_client_rows.append({
                "Client": cname,
                "Side": side,
                "Symbol": sym,
                "Qty": qty,
                "Est_Px": px,
                "Est_Val_INR": round(qty * px, 2),
            })
            k = (side, sym)
            if k not in agg_basket:
                agg_basket[k] = {"Side": side, "Symbol": sym, "Est_Qty": qty, "Est_Px": px}
            else:
                agg_basket[k]["Est_Qty"] += qty

    if not per_client_rows:
        return {"ok": True, "mode": "ALIGNED_ZERO_TRADES", "executed_live": False, "reason": "All clients aligned — 0 diff orders needed.", "client_rows": [], "tickets": []}

    combined_list = list(agg_basket.values())
    sec = get_runtime_secrets()
    live_armed = (sec.get("ENABLE_LIVE_ORDERS") or "NO").strip().upper() == "YES"
    angel_on = is_angel_configured()

    if angel_on:
        broker_res = prepare_angel_cnc_orders(combined_list, mode=angel_mode, pin_ok=pin_ok, live_confirm=live_confirm)
        return {
            "ok": True,
            "mode": broker_res.get("mode", "DRY_RUN_TICKETS"),
            "executed_live": bool(broker_res.get("executed_live")),
            "reason": broker_res.get("reason", "Broker split prepared"),
            "client_rows": per_client_rows,
            "tickets": broker_res.get("tickets", []),
            "results": broker_res.get("results", []),
            "live_armed": live_armed,
        }

    return {
        "ok": True,
        "mode": "DRY_RUN_OFFLINE_SPLIT",
        "executed_live": False,
        "reason": "Angel secrets not active in this session — generated exact Dry-Run Client Split Table & CSV.",
        "client_rows": per_client_rows,
        "tickets": combined_list,
        "live_armed": live_armed,
    }
