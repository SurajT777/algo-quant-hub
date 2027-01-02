"""Quant CIO Copilot — 14-Tool Live Institutional Finance Brain.

Architecture (Anti-Hallucination & Zero-Guessing):
1. Exposes 14 deterministic live quantitative tools reading Cash FPI 150 ledger & Top-12 Scanner,
   Hedged Options Desk + UOA OI Radar + Auto-SL MTM, What-If Capital/Hedge Allocator, 5Y Stress
   & Ablation Benchmarks, Mid-Month Shock Watchdog, NSE Event/Holiday Calendar (incl. Weekend
   Special Sessions), Budget-Editable Tax-Lot Harvester, Client True TWRR, Auto-Immune Audit,
   SMC V25, Valuation, and Daily IST News Archive.
2. When `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY` is provided (via Secrets, `.env`,
   or session key), runs a stateless multi-step function-calling loop (`gemini-4-hydrogen` /
   `gemini-3.8-flash` Interactions API with `gemini-3.8-flash` / `3.5-flash-lite` generateContent
   & Groq/OpenAI fallback) and surfaces real API errors clearly if a key fails.
3. Without any LLM API key, falls back transparently to a Deterministic Quant Tool Router grounded
   100% in live desk data.
"""

from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.apex_fusion import (
    analyze_option_chain_pulse,
    compute_market_compass_and_spectrum,
    compute_smc_confirmation,
    compute_stock_valuation_guard,
    run_auto_immune_audit,
    run_option_time_machine,
    scan_holdings_uoa_radar,
)
from backtests.cloud_state import get_runtime_secrets
from backtests.institutional_suite import (
    analyze_portfolio_tax_lots,
    compute_calls_and_average_sim,
    compute_daily_shock_metrics,
    evaluate_all_clients_and_diffs,
    evaluate_midmonth_stock_alerts,
    fetch_market_wire_news,
    fetch_stock_news_alerts,
    get_capital_basket_rules,
    load_client_baskets,
    load_daily_news_log,
    load_tax_charges_config,
)
from backtests.nse_calendar import assess_option_event_risk, assess_stock_corporate_events
from backtests.option_desk import OPT_LEDGER_CSV, build_hedged_option_plan, evaluate_open_option_positions
from backtests.paper_tracker import HISTORY_CSV, LEDGER_CSV, META_JSON, NAV_CSV, SIGNAL_CSV, get_mtm_snapshot, preview_rebalance

GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_GENERATE_MODELS = ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")
GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
FUNDS_JSON = ROOT / "backtests" / "funds_allocation.json"

SYSTEM_PROMPT = (
    "You are Quant CIO, a ruthless institutional Indian Equity & Hedged Options Desk Copilot "
    "(SEBI-aware, zero-hype, mathematically strict). ALWAYS inspect live numbers using your function tools "
    "before answering portfolio, stock, tax, client, news, or options questions. Never fabricate prices, "
    "P&L, lots, or probabilities. Reject naked option selling strictly (0% naked rule). Clearly cite INR (₹), "
    "percentages, and risks. Match user language (concise English or Hinglish). Never give personalized "
    "investment advice guarantees; add a brief analytical disclaimer when suggesting trade parameters."
)


# -------------------- LIVE TOOL IMPLEMENTATIONS --------------------

def tool_portfolio_snapshot() -> dict:
    """Live Cash FPI 150 holdings, Combined Desk Capital (Cash + Options), Alpha vs NIFTY, and Rebalance."""
    snap = get_mtm_snapshot()
    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    pools = {"stocks_cash_inr": 200000.0, "options_hedged_inr": 400000.0}
    if FUNDS_JSON.exists():
        try:
            raw_p = json.loads(FUNDS_JSON.read_text(encoding="utf-8"))
            pools = {k: float(raw_p.get(k, pools[k])) for k in pools}
        except Exception:
            pass
    opt_df = pd.read_csv(OPT_LEDGER_CSV) if OPT_LEDGER_CSV.exists() else pd.DataFrame()
    opt_open = int((opt_df["Status"] == "OPEN").sum()) if (not opt_df.empty and "Status" in opt_df.columns) else 0
    opt_used = float(opt_df[opt_df["Status"] == "OPEN"]["Margin_Used_INR"].sum()) if opt_open > 0 else 0.0
    opt_real = float(opt_df["Realized_PnL_INR"].sum()) if (not opt_df.empty and "Realized_PnL_INR" in opt_df.columns) else 0.0
    opt_nav = pools["options_hedged_inr"] + opt_real
    cash_nav = float(snap.get("nav_inr") or 0.0)
    return {
        "as_of": snap.get("as_of"),
        "regime": snap.get("regime"),
        "nav_inr": cash_nav,
        "options_pool_inr": opt_nav,
        "options_open_count": opt_open,
        "options_margin_used_inr": round(opt_used, 2),
        "combined_desk_capital_inr": round(cash_nav + opt_nav, 2),
        "port_ret_pct": snap.get("port_ret_pct"),
        "nifty_close": snap.get("nifty_now", snap.get("nifty_close")),
        "alpha_pct": snap.get("alpha_pct"),
        "unallocated_cash_inr": snap.get("idle_cash_inr", snap.get("unallocated_cash_inr", 0.0)),
        "entry_date": meta.get("entry_date"),
        "last_rebalance_date": meta.get("last_rebalance_date"),
        "next_rebalance": snap.get("next_rebalance"),
        "holdings": [
            {
                "Symbol": h["Symbol"],
                "Qty": h["Qty"],
                "Entry": h.get("Entry", h.get("Entry_Price", 0.0)),
                "LTP": h.get("LTP", h.get("Price_INR", 0.0)),
                "Net_PnL_INR": h.get("Net_PnL_INR", 0.0),
                "Net_PnL_Pct": h.get("Net_PnL_Pct", 0.0),
                "Dist_EMA200_Pct": h.get("Dist_EMA200_Pct", 0.0),
                "Stock_INR": h.get("Stock_INR", 0.0),
            }
            for h in snap.get("holdings", [])
        ],
    }


def tool_stock_deep_dive(symbol: str) -> dict:
    """Complete quant scan for any NSE symbol: ATR SL/Targets, SMC V25, Swing Spectrum, PEG/ROE/Graham, News."""
    sym = str(symbol or "NIFTY").strip().upper().replace(".NS", "")
    snap = get_mtm_snapshot()
    held = next((h for h in snap.get("holdings", []) if h["Symbol"] == sym), None)
    shock = compute_daily_shock_metrics([sym]).get(sym, {})
    ltp = float((held or {}).get("LTP") or (held or {}).get("Price_INR") or shock.get("close") or 0.0)
    qty = int((held or {}).get("Qty") or max(1, int(25000.0 / max(1.0, ltp)))) if ltp > 0 else 1

    calls = compute_calls_and_average_sim(
        [{"Symbol": sym, "Qty": qty, "LTP": ltp}],
        cash_capital_inr=float(snap.get("nav_inr") or 200000.0),
        focus_sym=sym,
        dip_pct=-8.0,
        add_tranche_pct=100.0,
    )
    smc = compute_smc_confirmation([sym]).get(sym, {})
    comp = compute_market_compass_and_spectrum([sym])
    spec = (comp.get("per_stock") or {}).get(sym, {})
    val = compute_stock_valuation_guard([sym]).get(sym, {})
    news = fetch_stock_news_alerts([sym], max_per_sym=3)
    return {
        "symbol": sym,
        "held_in_model": bool(held),
        "held_info": held,
        "ltp": ltp,
        "shock_metrics": shock,
        "atr_call_plan": (calls.get("calls") or [None])[0],
        "dip_8pct_sim": calls.get("avg_sim"),
        "smc_v25": smc,
        "swing_spectrum_and_tm_rvol": spec,
        "valuation": val,
        "recent_news_7d": news,
    }


def tool_tax_lot_audit() -> dict:
    """FY 2026-27 STCG (20%) vs LTCG (12.5% > ₹1.25L exempt) Tax-Lot Harvester & March FY-end plan."""
    open_df = pd.read_csv(LEDGER_CSV) if LEDGER_CSV.exists() else pd.DataFrame()
    hist_df = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else pd.DataFrame()
    snap = get_mtm_snapshot()
    px_map = {h["Symbol"]: float(h.get("LTP") or h.get("Price_INR") or h.get("Entry") or 0.0) for h in snap.get("holdings", [])}
    return analyze_portfolio_tax_lots(open_df, hist_df, px_map, as_of_str=snap.get("as_of"))


def tool_options_desk_and_timemachine(symbol: str = "NIFTY", dte: int = 5, tail_hedge: bool = False) -> dict:
    """0% Naked active option positions + MTM, hedged weekly setup & 10k Monte Carlo Time Machine odds."""
    sym = str(symbol or "NIFTY").strip().upper()
    plan = build_hedged_option_plan(sym, dte=int(dte), tail_hedge=bool(tail_hedge))
    tm = run_option_time_machine(sym, plan, n_sims=10000, seed=19)
    opt_eval = evaluate_open_option_positions(auto_close=False)
    return {
        "symbol": plan.get("symbol"),
        "chain_expiry": plan.get("chain_expiry"),
        "spot": plan.get("spot"),
        "vix": plan.get("vix"),
        "lot_size": plan.get("lot_size"),
        "regime": plan.get("regime"),
        "strategy": plan.get("strategy"),
        "event_risk": plan.get("event_risk"),
        "net_credit_inr": plan.get("net_credit_inr"),
        "max_profit_inr": plan.get("max_profit_inr"),
        "max_loss_inr": plan.get("max_loss_inr"),
        "risk_reward_ratio": plan.get("risk_reward_ratio"),
        "breakevens": plan.get("breakevens"),
        "sl_trigger_inr": plan.get("sl_trigger_inr"),
        "est_margin_inr": plan.get("est_margin_inr"),
        "legs": plan.get("legs"),
        "open_positions": opt_eval.get("open_rows") or [],
        "time_machine_10k": tm,
    }


def tool_clients_and_twrr() -> dict:
    """Multi-Client Saved Baskets, Live NAV, True Deposit/Withdrawal TWRR %, and Rebalance Diff Orders."""
    clients = load_client_baskets()
    snap = get_mtm_snapshot()
    px_map = {h["Symbol"]: float(h.get("LTP") or h.get("Price_INR") or h.get("Entry") or 0.0) for h in snap.get("holdings", [])}
    picks = [{"Symbol": h["Symbol"], "LTP": px_map[h["Symbol"]]} for h in snap.get("holdings", [])]
    evals = evaluate_all_clients_and_diffs(clients, px_map, picks) if clients else []
    return {"client_count": len(clients), "clients": evals}


def tool_market_compass_and_wire() -> dict:
    """Market Compass regime (NIFTY/BANKNIFTY vs EMA20, Breadth%) + Top Verified Wire Headlines."""
    snap = get_mtm_snapshot()
    syms = [h["Symbol"] for h in snap.get("holdings", [])]
    comp = compute_market_compass_and_spectrum(syms)
    wire = fetch_market_wire_news(limit=8)
    return {
        "compass_regime": comp.get("regime"),
        "breadth_pct": comp.get("breadth_pct"),
        "vix_fear": comp.get("vix_fear"),
        "indices": comp.get("indices"),
        "wire_headlines": wire,
    }


def tool_midmonth_shock_audit() -> dict:
    """Mid-Month Stock Risk Watchdog: RVOL(20), 3D RS vs NIFTY, EMA50/200 breaks, and Profit/Crash flags."""
    snap = get_mtm_snapshot()
    h_fmt = [
        {
            "Symbol": h["Symbol"],
            "PnL_Pct": h.get("Net_PnL_Pct", 0.0),
            "Dist_E200": h.get("Dist_EMA200_Pct", 0.0),
            "Value": h.get("Stock_INR", 0.0),
            "Day_Pct": 0.0,
        }
        for h in snap.get("holdings", [])
    ]
    shock_map = compute_daily_shock_metrics([x["Symbol"] for x in h_fmt])
    alerts = evaluate_midmonth_stock_alerts(h_fmt, float(snap.get("nav_inr") or 200000.0), shock_metrics=shock_map)
    flagged = [a for a in alerts if a.get("Flag") != "OK"]
    return {"total_holdings": len(alerts), "flagged_count": len(flagged), "flagged": flagged, "all_alerts": alerts}


def tool_event_calendar_and_holidays() -> dict:
    """Upcoming Macro Events (Budget, RBI MPC, US Fed), NSE Holidays (45D) & Held-Stock Q3 Results (21D)."""
    macro = assess_option_event_risk(cal_dte=45)
    base_d = datetime.strptime(str(macro.get("start_date") or datetime.now().strftime("%Y-%m-%d"))[:10], "%Y-%m-%d").date()
    ev_list = []
    for ev in (macro.get("events_in_window") or macro.get("upcoming_events") or []):
        row = dict(ev)
        if row.get("days_away") is None and row.get("date"):
            try:
                row["days_away"] = (datetime.strptime(str(row["date"])[:10], "%Y-%m-%d").date() - base_d).days
            except Exception:
                row["days_away"] = "--"
        ev_list.append(row)
    snap = get_mtm_snapshot()
    corp = []
    for h in snap.get("holdings", []):
        res = assess_stock_corporate_events(h["Symbol"], cal_dte=21)
        for ev in res.get("upcoming", []):
            corp.append({"Symbol": h["Symbol"], "Event": ev.get("name"), "Date": ev.get("date"), "Impact": ev.get("impact")})
    return {
        "macro_level": macro.get("level"),
        "macro_events": ev_list,
        "nse_holidays": macro.get("holidays_in_window") or [],
        "stock_corp_events_21d": corp,
    }


def tool_daily_news_archive(sentiment_filter: str = "ALL") -> dict:
    """Read today's deduplicated IST News Log archive filtered by ALL / NEGATIVE / POSITIVE / NEUTRAL."""
    log = load_daily_news_log()
    items = log.get("items") or fetch_market_wire_news(limit=18)
    flt = str(sentiment_filter or "ALL").upper()
    out = []
    for it in items:
        tg = str(it.get("Tag", ""))
        if flt == "NEGATIVE" and "NEGATIVE" not in tg and "MIXED" not in tg:
            continue
        if flt == "POSITIVE" and "POSITIVE" not in tg:
            continue
        if flt == "NEUTRAL" and "NEUTRAL" not in tg:
            continue
        out.append(it)
    return {"date": log.get("date"), "updated_ist": log.get("updated_ist"), "total_logged": len(items), "returned": len(out[:15]), "items": out[:15]}


def tool_auto_immune_integrity() -> dict:
    """Run live 5-check Auto-Immune Mathematical Integrity Passport across Cash & Options."""
    snap = get_mtm_snapshot()
    holdings = [
        {"Symbol": h["Symbol"], "Qty": h["Qty"], "Entry": h.get("Entry", 0.0), "LTP": h.get("LTP", 0.0), "Value": h.get("Stock_INR", 0.0)}
        for h in snap.get("holdings", [])
    ]
    opt_plan = build_hedged_option_plan("NIFTY", dte=5)
    ia = run_auto_immune_audit(holdings, float(snap.get("nav_inr") or 0.0), float(snap.get("deployed_inr") or 0.0), float(snap.get("idle_cash_inr") or 0.0), opt_plan=opt_plan, uoa_rows=None)
    return ia


def tool_fpi150_scanner_and_rebalance_preview() -> dict:
    """Live Top-12 FPI 150 momentum rankings + exact upcoming Month-End Keep/Sell/Buy Rebalance Basket."""
    top12 = []
    if SIGNAL_CSV.exists():
        try:
            sdf = pd.read_csv(SIGNAL_CSV).head(12)
            for _, r in sdf.iterrows():
                top12.append({
                    "Symbol": r.get("Symbol"),
                    "Industry": r.get("Industry"),
                    "Signal": r.get("Signal"),
                    "Close": r.get("Close"),
                    "Score": r.get("RiskAdj_Score"),
                })
        except Exception:
            pass
    pv = preview_rebalance()
    return {"top12_rankings": top12, "rebalance_preview": pv}


def tool_whatif_capital_and_hedge_allocator(cash_add_inr: float = 0.0, opt_lots: int = 1) -> dict:
    """Simulate scaling new cash capital (`₹1L->₹1Cr` rules) + multi-lot hedged NIFTY Option margin/credit."""
    pools = {"stocks_cash_inr": 200000.0, "options_hedged_inr": 400000.0}
    if FUNDS_JSON.exists():
        try:
            raw_p = json.loads(FUNDS_JSON.read_text(encoding="utf-8"))
            pools = {k: float(raw_p.get(k, pools[k])) for k in pools}
        except Exception:
            pass
    new_cash_tot = pools["stocks_cash_inr"] + max(0.0, float(cash_add_inr))
    rules = get_capital_basket_rules(new_cash_tot, 8)
    op = build_hedged_option_plan("NIFTY", dte=5, tail_hedge=False)
    lots_n = max(1, int(opt_lots))
    tcfg = load_tax_charges_config()
    return {
        "base_cash_inr": pools["stocks_cash_inr"],
        "projected_cash_inr": round(new_cash_tot, 2),
        "stock_sizing_rule": rules,
        "option_pool_inr": pools["options_hedged_inr"],
        "opt_lots": lots_n,
        "option_strategy": op.get("strategy"),
        "est_credit_inr": round(float(op.get("net_credit_inr") or 0.0) * lots_n, 2),
        "est_max_loss_inr": round(float(op.get("max_loss_inr") or 0.0) * lots_n, 2),
        "est_margin_req_inr": round(float(op.get("est_margin_inr") or 0.0) * lots_n, 2),
        "active_tax_stt": {"fy": tcfg["fy_regime"], "stcg_pct": tcfg["stcg_pct"], "ltcg_pct": tcfg["ltcg_pct"], "opt_stt_sell_pct": tcfg["opt_stt_sell_pct"]},
    }


def tool_option_chain_uoa_and_pulse() -> dict:
    """Scan held F&O stocks for Unusual Options Activity + NIFTY Option Chain OI Walls/Pulse."""
    snap = get_mtm_snapshot()
    syms = [h["Symbol"] for h in snap.get("holdings", [])]
    uoa = scan_holdings_uoa_radar(syms, None)
    op = build_hedged_option_plan("NIFTY", dte=5, tail_hedge=False)
    pulse = {"ok": False, "rows": [], "reason": "Offline proxy"}
    try:
        pulse = analyze_option_chain_pulse("NIFTY", float(op.get("spot") or 0.0), int(op.get("lot_size") or 65), oi_chain=None)
    except Exception:
        pass
    return {"holdings_uoa": uoa, "nifty_oi_walls": op.get("oi_walls") or {}, "pulse": pulse}


def tool_5y_stress_and_ablation_proof() -> dict:
    """Load verified 5Y Out-of-Sample Stress Test & Mid-Month Stop-Loss Ablation benchmarks."""
    sb_path = ROOT / "backtests" / "stress_benchmarks.json"
    if not sb_path.exists():
        return {"error": "stress_benchmarks.json not found"}
    return json.loads(sb_path.read_text(encoding="utf-8"))


TOOL_MAP = {
    "tool_portfolio_snapshot": tool_portfolio_snapshot,
    "tool_stock_deep_dive": tool_stock_deep_dive,
    "tool_tax_lot_audit": tool_tax_lot_audit,
    "tool_options_desk_and_timemachine": tool_options_desk_and_timemachine,
    "tool_clients_and_twrr": tool_clients_and_twrr,
    "tool_market_compass_and_wire": tool_market_compass_and_wire,
    "tool_midmonth_shock_audit": tool_midmonth_shock_audit,
    "tool_event_calendar_and_holidays": tool_event_calendar_and_holidays,
    "tool_daily_news_archive": tool_daily_news_archive,
    "tool_auto_immune_integrity": tool_auto_immune_integrity,
    "tool_fpi150_scanner_and_rebalance_preview": tool_fpi150_scanner_and_rebalance_preview,
    "tool_whatif_capital_and_hedge_allocator": tool_whatif_capital_and_hedge_allocator,
    "tool_option_chain_uoa_and_pulse": tool_option_chain_uoa_and_pulse,
    "tool_5y_stress_and_ablation_proof": tool_5y_stress_and_ablation_proof,
}

GEMINI_TOOL_DECLS = [
    {
        "type": "function",
        "name": "tool_portfolio_snapshot",
        "description": "Get live FPI 150 Cash holdings, Combined Desk Capital (Cash + Options), Alpha vs NIFTY, idle cash, and next rebalance countdown.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_stock_deep_dive",
        "description": "Inspect any NSE stock symbol (e.g. LAURUSLABS, RELIANCE, DIVISLAB): LTP, ATR SL/2R-3R Targets, 8% dip average simulator, SMC V25, Time-Matched RVOL, Valuation PEG/ROE/Graham, and 7D news.",
        "parameters": {"type": "object", "properties": {"symbol": {"type": "string", "description": "NSE symbol without .NS"}}, "required": ["symbol"]},
    },
    {
        "type": "function",
        "name": "tool_tax_lot_audit",
        "description": "Audit India FY STCG (20%) vs LTCG (12.5% above 1.25L exempt) lots and March FY-end Tax-Loss Harvesting savings.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_options_desk_and_timemachine",
        "description": "Get active Open Hedged Option Positions + Live Net MTM + weekly hedged spread plan + Event Guard + 10,000-Session Monte Carlo Time Machine odds.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Underlying e.g. NIFTY or BANKNIFTY"},
                "dte": {"type": "integer", "description": "Calendar DTE (default 5)"},
                "tail_hedge": {"type": "boolean", "description": "True for Crash Put Debit Spread"},
            },
        },
    },
    {
        "type": "function",
        "name": "tool_clients_and_twrr",
        "description": "Inspect saved multi-client baskets, deposit/withdrawal adjusted True TWRR%, and pending Rebalance Diff orders.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_market_compass_and_wire",
        "description": "Get Market Compass regime (NIFTY/BANKNIFTY vs EMA20, Breadth%) and latest Good/Bad sentiment headlines from verified financial wires.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_midmonth_shock_audit",
        "description": "Scan open holdings for RVOL spikes, 3D Relative Strength breakdowns, EMA50/200 breaks, crash warnings, or spike trim candidates.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_event_calendar_and_holidays",
        "description": "Get upcoming Macro Events (Union Budget, RBI MPC, US Fed), NSE market holidays (45D), and held-stock corporate results/ex-dates (21D).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_daily_news_archive",
        "description": "Inspect today's deduplicated IST News Log archive filtered by ALL, NEGATIVE, POSITIVE, or NEUTRAL.",
        "parameters": {
            "type": "object",
            "properties": {"sentiment_filter": {"type": "string", "description": "ALL, NEGATIVE, POSITIVE, or NEUTRAL"}},
        },
    },
    {
        "type": "function",
        "name": "tool_auto_immune_integrity",
        "description": "Run the 5 live mathematical integrity checks (NAV Conservation Law, Zero-NaN prices, 0% Naked symmetry, PCR bounds, NSE F&O master validation).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_fpi150_scanner_and_rebalance_preview",
        "description": "Inspect live Top-12 FPI 150 momentum rankings and the upcoming Month-End Keep/Sell/Buy Rebalance Basket & exact quantities.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_whatif_capital_and_hedge_allocator",
        "description": "Simulate scaling new cash capital (slot rules from 1L to 1Cr) and multi-lot hedged NIFTY Option margin/credit with current FY 2026-27 tax/STT rates.",
        "parameters": {
            "type": "object",
            "properties": {
                "cash_add_inr": {"type": "number", "description": "Extra INR cash to add to Stock Cash pool (default 0)"},
                "opt_lots": {"type": "integer", "description": "NIFTY hedged spread lots (default 1)"},
            },
        },
    },
    {
        "type": "function",
        "name": "tool_option_chain_uoa_and_pulse",
        "description": "Check Unusual Options Activity (UOA) PCR/Walls across held F&O stocks and NIFTY Option Chain OI Pulse.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "tool_5y_stress_and_ablation_proof",
        "description": "Get verified 5-year out-of-sample CAGR/Sharpe/MaxDD crisis benchmarks and Mid-Month SL vs EMA200 ablation audit results.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def _run_tool(name: str, args: dict | None = None) -> dict:
    fn = TOOL_MAP.get(name)
    if not fn:
        return {"error": f"Unknown tool {name}"}
    try:
        return fn(**(args or {}))
    except Exception as exc:
        return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}


def _extract_gemini_text(data: dict) -> str:
    """Extract text cleanly across both May-2026 `steps` (`model_output.content[].text`) and legacy `outputs`."""
    chunks: list[str] = []
    for item in (data.get("steps") or []) + (data.get("outputs") or []):
        if not isinstance(item, dict):
            continue
        tp = item.get("type")
        if tp == "text" and item.get("text"):
            chunks.append(str(item["text"]))
        elif tp == "model_output":
            for blk in item.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                    chunks.append(str(blk["text"]))
        elif item.get("text") and tp not in ("thought", "function_call"):
            chunks.append(str(item["text"]))
    return "\n".join(c for c in chunks if c.strip()).strip() or str(data.get("output_text") or "").strip()


def _call_gemini_generate_content(prompt: str, history: list[dict], api_key: str) -> tuple[str, list[str], str] | None:
    """Standard Gemini generateContent fallback (gemini-3.8-flash / 3.6-flash / 3.5-flash-lite) with tool calling."""
    fc_decls = [{"name": t["name"], "description": t["description"], "parameters": t["parameters"]} for t in GEMINI_TOOL_DECLS]
    for gm_id in GEMINI_GENERATE_MODELS:
        contents: list[dict] = []
        for m in history[-4:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                contents.append({"role": "user" if m["role"] == "user" else "model", "parts": [{"text": str(m["content"])[:700]}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        tools_called: list[str] = []
        gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{gm_id}:generateContent?key={api_key}"
        try:
            for _ in range(4):
                body = {
                    "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": fc_decls}],
                }
                req = urllib.request.Request(
                    gen_url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=28) as resp:
                    data = json.loads(resp.read().decode("utf-8", "ignore"))
                cand = ((data.get("candidates") or [{}])[0]).get("content") or {}
                parts = cand.get("parts") or []
                fcs = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
                if not fcs:
                    txt = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
                    if txt:
                        return txt, tools_called, f"Gemini ({gm_id})"
                    break
                contents.append({"role": "model", "parts": parts})
                resp_parts = []
                for fc in fcs:
                    fn_name = str(fc.get("name") or "")
                    fn_args = fc.get("args") or {}
                    tools_called.append(f"{fn_name}({json.dumps(fn_args)})" if fn_args else fn_name)
                    res_obj = _run_tool(fn_name, fn_args)
                    resp_parts.append({"functionResponse": {"name": fn_name, "response": {"output": json.dumps(res_obj, default=str)[:14000]}}})
                contents.append({"role": "user", "parts": resp_parts})
        except Exception:
            continue
    return None


def _call_gemini_interactions(prompt: str, history: list[dict], api_key: str) -> tuple[str | None, list[str], str, str]:
    """Stateless Gemini v1beta/interactions loop with generateContent fallback & clear error status."""
    prior_ctx = "\n".join(f"{m.get('role', 'user').upper()}: {str(m.get('content', ''))[:400]}" for m in history[-4:] if m.get("content"))
    full_user_text = f"Prior conversation:\n{prior_ctx}\n\nCurrent Request: {prompt}" if prior_ctx else prompt

    tools_called: list[str] = []
    last_err = ""
    for model_id in GEMINI_MODELS:
        conv: list[dict] = [{"type": "user_input", "content": [{"type": "text", "text": full_user_text}]}]
        try:
            for _ in range(4):
                payload = {
                    "model": model_id,
                    "store": False,
                    "system_instruction": SYSTEM_PROMPT,
                    "input": conv,
                    "tools": GEMINI_TOOL_DECLS,
                }
                req = urllib.request.Request(
                    GEMINI_INTERACTIONS_URL,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8", "ignore"))
                steps = data.get("steps") or []
                conv.extend(steps)
                fc_steps = [s for s in steps if s.get("type") == "function_call"]
                if not fc_steps:
                    out_txt = _extract_gemini_text(data)
                    if out_txt:
                        return out_txt, tools_called, f"Gemini ({model_id})", ""
                    break
                for fc in fc_steps:
                    fn_name = str(fc.get("name") or "")
                    fn_args = fc.get("arguments") or {}
                    tools_called.append(f"{fn_name}({json.dumps(fn_args)})" if fn_args else fn_name)
                    res_obj = _run_tool(fn_name, fn_args)
                    conv.append({
                        "type": "function_result",
                        "name": fn_name,
                        "call_id": fc.get("id", ""),
                        "result": [{"type": "text", "text": json.dumps(res_obj, default=str)[:14000]}],
                    })
        except urllib.error.HTTPError as he:
            last_err = f"Gemini HTTP {he.code} on {model_id}"
            continue
        except Exception as exc:
            last_err = f"Gemini {type(exc).__name__}"
            continue

    gc = _call_gemini_generate_content(prompt, history, api_key)
    if gc:
        return gc[0], gc[1], gc[2], ""
    return None, tools_called, "", last_err or "Gemini API call failed"


def _call_groq_or_openai(prompt: str, history: list[dict], api_key: str, url: str, model_id: str, label: str) -> tuple[str, list[str], str] | None:
    """OpenAI-compatible tool-calling loop for Groq / OpenAI fallback."""
    oai_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in GEMINI_TOOL_DECLS]
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-4:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])[:800]})
    msgs.append({"role": "user", "content": prompt})

    tools_called: list[str] = []
    try:
        for _ in range(4):
            body = {"model": model_id, "messages": msgs, "tools": oai_tools, "temperature": 0.25, "max_tokens": 900}
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=28) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                txt = str(msg.get("content") or "").strip()
                if txt:
                    return txt, tools_called, f"{label} ({model_id})"
                return None
            msgs.append(msg)
            for tc in tcalls:
                fn_info = tc.get("function") or {}
                fn_name = str(fn_info.get("name") or "")
                try:
                    fn_args = json.loads(fn_info.get("arguments") or "{}")
                except Exception:
                    fn_args = {}
                tools_called.append(f"{fn_name}({json.dumps(fn_args)})" if fn_args else fn_name)
                res_obj = _run_tool(fn_name, fn_args)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res_obj, default=str)[:14000]})
    except Exception:
        return None
    return None


def _deterministic_jarvis(prompt: str) -> tuple[str, list[str], str]:
    """Zero-API deterministic institutional Quant Brain: picks exact tools & synthesizes factual brief."""
    q = str(prompt or "").strip()
    ql = q.lower()
    tools_used: list[str] = []
    sections: list[str] = []

    # Extract explicit UPPERCASE NSE symbol (preserving original casing so prose like 'Show'/'Deep' isn't treated as tickers)
    stop_w = {
        "NIFTY", "BANKNIFTY", "FINNIFTY", "SENSEX", "INDIAVIX", "BUY", "SELL", "HOLD", "SL", "TGT", "TARGET",
        "STCG", "LTCG", "TWRR", "XIRR", "CAGR", "FPI", "INR", "USD", "SIP", "ETF", "API", "AI", "RSI", "EMA",
        "ATR", "SMC", "VIX", "PCR", "OI", "UOA", "RVOL", "VAR", "P05", "MTM", "PNL", "NAV", "AUM", "ROE", "ROCE",
        "PE", "PB", "PEG", "DE", "FOMC", "RBI", "FED", "NSE", "BSE", "SEBI", "GDP", "CPI", "WPI", "IPO", "FNO",
        "DTE", "ATM", "OTM", "ITM", "NCLT", "MCP", "LLM", "SDK", "REST", "HTML", "CSV", "JSON", "PDF", "VWAP",
        "OBV", "MACD", "BOLL", "BUDGET", "ANGEL", "FYERS", "TELEGRAM", "ALL", "AND", "FOR", "THE", "HOW", "WHY",
        "WHAT", "KYA", "HAI", "KAR", "BATAO", "DIKHAO", "JARVIS", "TAX", "NEWS", "RISK", "MARCH", "CASH", "CALL",
        "PUT", "CE", "PE", "HEDGED", "HEDGE", "CLIENT", "BASKET", "SHOW", "GIVE", "CHECK", "DEEP", "DIVE", "FULL",
        "BRIEF", "SUMMARY", "STATUS", "ODDS", "QUANT", "CIO", "POSITIVE", "NEGATIVE", "NEUTRAL", "COPILOT",
        "LIVE", "OPEN", "CLOSE", "TRADE", "TRADES", "ACTIVE", "WEEKLY", "DAILY", "MONTHLY", "COMBINED", "DESK",
        "OPTIONS", "STOCKS", "SYSTEM", "AUTO", "IMMUNE", "BROKER", "TOKEN", "TODAY", "SCAN", "EVENTS", "EVENT",
        "STRESS", "BACKTEST", "ABLATION", "SCANNER", "WHATIF", "ALLOCATE", "ALLOCATOR", "PULSE", "REBAL", "TOP",
    }
    raw_caps = re.findall(r"\b[A-Z][A-Z0-9&-]{2,14}\b", q)
    cand_syms = [t for t in raw_caps if t not in stop_w]

    # Also match known held + FPI 150 symbols case-insensitively (handles lowercase queries cleanly)
    held_snap = tool_portfolio_snapshot()
    known_syms = {str(h["Symbol"]).upper() for h in held_snap.get("holdings", [])}
    if SIGNAL_CSV.exists():
        try:
            sig_df = pd.read_csv(SIGNAL_CSV, usecols=["Symbol"])
            known_syms.update(str(s).upper() for s in sig_df["Symbol"].dropna().tolist())
        except Exception:
            pass
    for hs in sorted(known_syms):
        if re.search(rf"\b{re.escape(hs.lower())}\b", ql) and hs not in cand_syms:
            cand_syms.insert(0, hs)

    if any(w in ql for w in ("tax", "stcg", "ltcg", "harvest", "march", "fy", "stt")):
        tx = tool_tax_lot_audit()
        tcfg = tx.get("tax_config") or load_tax_charges_config()
        tools_used.append("tool_tax_lot_audit")
        lot_lines = "\n".join(
            f"- **{l['Symbol']}** ({l['Class']}, {l['Held_Days']}d): Net ₹{l['Unrealized_Net_INR']:+,.0f} -> **{l['Tax_Action']}**"
            for l in tx.get("lots", [])
        )
        sections.append(
            f"### 🧾 Tax-Lot Harvester ({tx['fy_label']} · {tcfg['fy_regime']} · {tx['days_to_fy_end']}d left till Mar 31)\n"
            f"- Active Rates: STCG **{tcfg['stcg_pct']:g}%** · LTCG **{tcfg['ltcg_pct']:g}%** above ₹{tcfg['ltcg_exempt_inr']:,.0f} · Option Sell STT **{tcfg['opt_stt_sell_pct']:g}%** (Finance Act 2026) · CNC STT **{tcfg['cnc_stt_pct']:g}%**\n"
            f"- Realized STCG: **₹{tx['realized_stcg_inr']:+,.2f}** · Realized LTCG: **₹{tx['realized_ltcg_inr']:+,.2f}** (Exempt Left: **₹{tx['ltcg_exempt_rem_inr']:,.0f}**)\n"
            f"- Tax-Loss Harvest Pool: **₹{tx['harvest_loss_pool_inr']:,.2f}** (Max Shield: **₹{tx['potential_stcg_shield_inr']:,.2f}**)\n"
            f"{lot_lines}"
        )

    if any(w in ql for w in ("option", "spread", "condor", "nifty", "banknifty", "time machine", "hedge", "vix", "expiry")):
        sym_o = "BANKNIFTY" if "banknifty" in ql else "NIFTY"
        tail_f = any(w in ql for w in ("tail", "crash", "budget", "put spread", "defense"))
        op = tool_options_desk_and_timemachine(sym_o, dte=5, tail_hedge=tail_f)
        tools_used.append(f"tool_options_desk_and_timemachine({sym_o})")
        tm = op.get("time_machine_10k") or {}
        open_pos = op.get("open_positions") or []
        open_lines = "\n".join(
            f"- **ACTIVE ALGO `{p['Trade_ID']}`** ({p['Strategy']} · Exp {p['Expiry']}): Credit ₹{p['Credit_INR']:,.2f} | **Live Net MTM ₹{p['Live_Net_MTM']:+,.2f}** | Auto SL `₹{p['SL_Trigger_INR']:,.0f}` | Margin ₹{p['Margin_INR']:,.0f}"
            for p in open_pos
        )
        tm_s = (
            f"10k Time Machine: **{tm.get('verdict')}** (`{tm.get('expiry_win_pct')}%` MC win, **`{tm.get('hist_win_pct')}%` 1Y real win**, SL `{tm.get('sl_hit_pct')}%`, P05 VaR ₹{(tm.get('p05_var_inr') or 0.0):,.0f})"
            if tm.get("ok") else "Time Machine: Flat / Standby"
        )
        sections.append(
            f"### 🛡️ Hedged Options Desk ({op['symbol']} · Exp {op.get('chain_expiry', '--')} · 0% Naked)\n"
            + (f"{open_lines}\n" if open_lines else "- Active Open Trades: 0 (Standby until next Auto Cycle)\n")
            + f"- Spot ₹{op['spot']:,.2f} · VIX **{op['vix']}** · Setup **{op['strategy']}** (R:R `1:{op.get('risk_reward_ratio', '--')}` · Credit `₹{op['net_credit_inr']:+,.2f}` vs Max Risk `-₹{op['max_loss_inr']:,.2f}`)\n"
            + f"- {tm_s}"
        )

    if any(w in ql for w in ("shock", "alert", "weak", "crash", "rvol", "trim", "guard", "watchdog")):
        sh = tool_midmonth_shock_audit()
        tools_used.append("tool_midmonth_shock_audit")
        if sh["flagged_count"] == 0:
            sections.append(f"### ⚡ Mid-Month Stock Watchdog ({sh['total_holdings']} Holdings)\n- Sabhi {sh['total_holdings']} holdings **OK** hain (koi EMA200 break ya -10%/RVOL shock flag nahi).")
        else:
            s_lines = "\n".join(f"- **{f['Symbol']} [{f['Flag']}]**: {f['Note']} -> *{f['Action_Hint']}*" for f in sh["flagged"])
            sections.append(f"### ⚡ Mid-Month Stock Watchdog ({sh['flagged_count']} Flagged)\n{s_lines}")

    if any(w in ql for w in ("event", "budget", "holiday", "holidays", "rbi", "fed", "fomc", "result", "earnings", "calendar")):
        ev = tool_event_calendar_and_holidays()
        tools_used.append("tool_event_calendar_and_holidays")
        m_lines = "\n".join(f"- Macro: **{m['name']}** ({m['date']}, {m['days_away']}d · `{m.get('impact')}`)" for m in ev.get("macro_events", [])[:4]) or "- No major macro events in 45D"
        h_lines = "\n".join(f"- NSE Holiday: **{h.get('name')}** ({h.get('date')})" for h in ev.get("nse_holidays", [])[:2])
        c_lines = "\n".join(f"- Corp Result/Action: **{c['Symbol']}** {c['Event']} ({c['Date']})" for c in ev.get("stock_corp_events_21d", [])[:4])
        sections.append("\n".join(x for x in ("### 📅 Macro Events, NSE Holidays & Stock Results", m_lines, h_lines, c_lines) if x))

    if any(w in ql for w in ("audit", "immune", "integrity", "invariant", "verify", "math")):
        ia = tool_auto_immune_integrity()
        tools_used.append("tool_auto_immune_integrity")
        c_lines = "\n".join(f"- **{'PASS ✅' if c['ok'] else 'WARN ⚠️'} {c['check']}**: {c['detail']}" for c in ia.get("checks", []))
        sections.append(f"### 🩺 Auto-Immune Mathematical Audit ({ia.get('status')} · Git `{ia.get('git_sha')}`)\n{c_lines}")

    if any(w in ql for w in ("archive", "news log", "aaj", "risk news", "negative news", "wire")):
        flt = "NEGATIVE" if any(w in ql for w in ("negative", "bad", "risk", "crash", "bearish")) else ("POSITIVE" if "positive" in ql else "ALL")
        nw = tool_daily_news_archive(flt)
        tools_used.append(f"tool_daily_news_archive({flt})")
        n_lines = "\n".join(f"- `{it.get('Pub_IST', '--')}` **{it['Tag']}** ({it.get('Impact', '')}) [{it['Source']}]: {it['Title'][:95]}" for it in nw.get("items", [])[:6])
        sections.append(f"### 📰 Today's Verified News Archive ({nw.get('date')} · {nw.get('total_logged')} Unique Today)\n{n_lines}")

    if any(w in ql for w in ("client", "twrr", "roster", "deposit", "withdraw", "split")):
        cl = tool_clients_and_twrr()
        tools_used.append("tool_clients_and_twrr")
        if cl["client_count"] == 0:
            sections.append("### 👥 Multi-Client TWRR & Split Roster\n- Abhi koi client saved nahi hai. `Portfolio -> Stocks -> Client Basket & Stress Test` mein save karein.")
        else:
            c_lines = "\n".join(
                f"- **{c['name']}** (Net Inv ₹{c['net_invested_inr']:,.0f}): Live NAV **₹{c['live_nav_inr']:,.0f}** | Simple `{c['ret_pct']:+.2f}%` | **True TWRR `{c['twrr_pct']:+.2f}%`** | Diff: `{c['diff_summary']}`"
                for c in cl["clients"]
            )
            sections.append(f"### 👥 Multi-Client True TWRR & Rebalance Diffs ({cl['client_count']})\n{c_lines}")

    if cand_syms:
        sym_s = cand_syms[0]
        sd = tool_stock_deep_dive(sym_s)
        tools_used.append(f"tool_stock_deep_dive({sym_s})")
        cp = sd.get("atr_call_plan") or {}
        smc = sd.get("smc_v25") or {}
        sp = sd.get("swing_spectrum_and_tm_rvol") or {}
        vl = sd.get("valuation") or {}
        nw = sd.get("recent_news_7d") or []
        n_txt = "; ".join(f"[{x['Tag']}] {x['Title'].rsplit(' - ', 1)[0][:75]}" for x in nw[:2]) or "No major 7D headline"
        sections.append(
            f"### 🔍 Institutional Stock Deep Dive: {sym_s}\n"
            f"- Price: **₹{sd['ltp']:,.2f}** | ATR Plan: Entry ₹{cp.get('Entry', '--')} · **SL ₹{cp.get('SL', '--')} (-{cp.get('Risk_Pct', '--')}%)** · T1(2R) ₹{cp.get('T1_2R', '--')} · T2(3R) ₹{cp.get('T2_3R', '--')} | Dip Rule: **{cp.get('Avg_Rule', '--')}**\n"
            f"- Structure: SMC V25 **{smc.get('Structure', '--')}** (Score `{smc.get('SMC_Score', '--')}`, Zone `{smc.get('Zone', '--')}`) · Swing Spectrum: **{sp.get('Spectrum', '--')}** (TM-RVOL `{sp.get('TM_RVOL', '--')}x`, `{sp.get('Cartel_Tag', '--')}`)\n"
            f"- Valuation: P/E `{vl.get('PE', '--')}` · PEG `{vl.get('PEG', '--')}` · ROE `{vl.get('ROE_Pct', '--')}%` · Graham ₹{vl.get('Graham', '--')}\n"
            f"- Catalyst News: {n_txt}"
        )

    if any(w in ql for w in ("top-12", "top 12", "scanner", "fpi", "rank", "rebalance basket", "preview", "keep", "sell")):
        fp = tool_fpi150_scanner_and_rebalance_preview()
        tools_used.append("tool_fpi150_scanner_and_rebalance_preview")
        pv = fp.get("rebalance_preview") or {}
        rk_lines = "\n".join(
            f"- #{i + 1} **{r['Symbol']}** ({r['Industry']}): Close ₹{float(r.get('Close') or 0):,.2f} · Score `{float(r.get('Score') or 0):.2f}` ({r['Signal']})"
            for i, r in enumerate((fp.get("top12_rankings") or [])[:8])
        )
        bk_lines = ", ".join(f"{b['Side']} {b['Symbol']} x{b['Est_Qty']}" for b in (pv.get("basket") or [])) or "Zero churn right now"
        sections.append(
            f"### 🔄 Top-12 FPI 150 Scanner & Next Rebalance Preview ({pv.get('regime', '--')})\n"
            f"- Keep: `{', '.join(pv.get('keep') or []) or 'None'}` · Scheduled Orders: `{bk_lines}`\n"
            f"{rk_lines}"
        )

    if any(w in ql for w in ("what-if", "what if", "whatif", "allocate", "add cash", "scale", "lots", "lakh", "crore")):
        m_cash = re.search(r"(\d+(?:\.\d+)?)\s*(?:l|lac|lakh|lakhs)\b", ql)
        add_c = float(m_cash.group(1)) * 100000.0 if m_cash else 200000.0
        m_lots = re.search(r"(\d+)\s*lot", ql)
        n_lots = int(m_lots.group(1)) if m_lots else 1
        wi = tool_whatif_capital_and_hedge_allocator(cash_add_inr=add_c, opt_lots=n_lots)
        tools_used.append("tool_whatif_capital_and_hedge_allocator")
        sr = wi.get("stock_sizing_rule") or {}
        txs = wi.get("active_tax_stt") or {}
        sections.append(
            f"### 🧮 What-If Capital & Option Hedge Scaler (+₹{add_c:,.0f} Cash · {n_lots} Lot(s))\n"
            f"- Cash Tier **{sr.get('tier')}**: Projected ₹{wi['projected_cash_inr']:,.0f} -> **{sr.get('status')}** ({sr.get('advice')})\n"
            f"- {n_lots}-Lot **{wi.get('option_strategy')}**: Credit `₹{wi['est_credit_inr']:+,.0f}` vs Max Risk `-₹{wi['est_max_loss_inr']:,.0f}` | Margin ₹{wi['est_margin_req_inr']:,.0f}\n"
            f"- Active Tax Basis ({txs.get('fy')}): STCG `{txs.get('stcg_pct')}%` · LTCG `{txs.get('ltcg_pct')}%` · Option Sell STT `{txs.get('opt_stt_sell_pct')}%`"
        )

    if any(w in ql for w in ("uoa", "oi wall", "call wall", "put wall", "pulse", "option chain")):
        uo = tool_option_chain_uoa_and_pulse()
        tools_used.append("tool_option_chain_uoa_and_pulse")
        u_lines = "\n".join(
            f"- **{u['Symbol']}** (Lot {u['Lot']} · Exp {u['Expiry']} · PCR `{u['PCR']}`): **{u['Flow_Bias']}** — {u['Note']}"
            for u in (uo.get("holdings_uoa") or [])[:6]
        )
        ow = uo.get("nifty_oi_walls") or {}
        sections.append(
            f"### 📡 Pre-News UOA & NIFTY OI Walls\n"
            f"- NIFTY Put Support: `{ow.get('put_wall', '--')}` · Call Resistance: `{ow.get('call_wall', '--')}` · PCR: `{ow.get('pcr', '--')}` ({ow.get('source', 'Proxy')})\n"
            f"{u_lines}"
        )

    if any(w in ql for w in ("stress", "5y", "ablation", "cagr", "drawdown", "sharpe", "backtest")):
        sb = tool_5y_stress_and_ablation_proof()
        tools_used.append("tool_5y_stress_and_ablation_proof")
        f5 = sb.get("fpi_5y") or {}
        ab_lines = "\n".join(
            f"- **{a['rule']}**: CAGR `{a['cagr_pct']}%` · MaxDD `{a['max_dd_pct']}%` · Sharpe `{a['sharpe']}` -> *{a['verdict']}*"
            for a in (sb.get("midmonth_ablation") or [])[:4]
        )
        sections.append(
            f"### 📈 5Y Out-of-Sample Stress & Ablation Proof ({sb.get('period')})\n"
            f"- FPI 150 Post-Tax: **`{f5.get('cagr_pct')}%` CAGR** | MaxDD `{f5.get('max_dd_pct')}%` | Sharpe `{f5.get('sharpe')}` | Calmar `{f5.get('calmar')}` (vs NIFTY `{f5.get('nifty_cagr_pct')}%`)\n"
            f"{ab_lines}"
        )

    if any(w in ql for w in ("compass", "market", "sentiment", "cnbc", "breadth")):
        mw = tool_market_compass_and_wire()
        tools_used.append("tool_market_compass_and_wire")
        w_lines = "\n".join(f"- **{x['Tag']}** [{x['Source']}]: {x['Title'][:90]}" for x in mw.get("wire_headlines", [])[:4])
        sections.append(
            f"### 🧭 Market Compass & Live Wire ({mw['compass_regime']} · Breadth {mw['breadth_pct']}%)\n{w_lines}"
        )

    if (not sections) or any(w in ql for w in ("portfolio", "summary", "brief", "holdings", "nav", "alpha", "rebalance")):
        tools_used.insert(0, "tool_portfolio_snapshot")
        h_lines = "\n".join(
            f"- **{h['Symbol']}** x{h['Qty']} @ ₹{h['Entry']:,.2f} -> LTP ₹{h['LTP']:,.2f} (`{h['Net_PnL_Pct']:+.2f}%` | vs EMA200 `{h['Dist_EMA200_Pct']:+.1f}%`)"
            for h in held_snap.get("holdings", [])
        )
        reb = held_snap.get("next_rebalance") or {}
        sections.insert(
            0,
            f"### 📊 Combined Desk Brief ({held_snap['as_of']} · NIFTY {held_snap['regime']})\n"
            f"- **Combined Desk Capital: ₹{held_snap['combined_desk_capital_inr']:,.2f}** (Cash NAV ₹{held_snap['nav_inr']:,.2f} `{held_snap['port_ret_pct']:+.2f}%` vs NIFTY Alpha **`{held_snap['alpha_pct']:+.2f}%`** · Options Pool ₹{held_snap['options_pool_inr']:,.0f} `{held_snap['options_open_count']} Open`, Margin Used ₹{held_snap['options_margin_used_inr']:,.0f})\n"
            f"- Next Cash Rebalance: **{reb.get('date')}** (`{reb.get('sessions_left')}T` sessions left)\n"
            f"{h_lines}",
        )

    footer = f"\n\n*Mode: {len(TOOL_MAP)}-Tool Deterministic Quant CIO Brain (Optional Gemini / Groq key adds conversational synthesis). Analytical desk metrics only.*"
    return "\n\n".join(sections) + footer, tools_used, f"Quant CIO {len(TOOL_MAP)}-Tool Engine (Zero-Key)"


def get_jarvis_capabilities() -> dict:
    sec = get_runtime_secrets()
    has_gem = bool((sec.get("GEMINI_API_KEY") or "").strip())
    has_groq = bool((sec.get("GROQ_API_KEY") or "").strip())
    has_oai = bool((sec.get("OPENAI_API_KEY") or "").strip())
    return {
        "gemini": has_gem,
        "groq": has_groq,
        "openai": has_oai,
        "llm_ready": has_gem or has_groq or has_oai,
        "tool_count": len(TOOL_MAP),
    }


def ask_jarvis(prompt: str, history: list[dict] | None = None, session_api_key: str = "", provider_hint: str = "AUTO") -> dict:
    """Ask Quant CIO with 14 live function-calling tools (Gemini -> Groq -> OpenAI -> Zero-Key Quant Engine)."""
    sec = get_runtime_secrets()
    hist = list(history or [])
    key_ovr = (session_api_key or "").strip()

    gem_key = key_ovr if (key_ovr.startswith("AIza") or provider_hint == "GEMINI") else (sec.get("GEMINI_API_KEY") or "").strip()
    groq_key = key_ovr if (key_ovr.startswith("gsk_") or provider_hint == "GROQ") else (sec.get("GROQ_API_KEY") or "").strip()
    oai_key = key_ovr if (key_ovr.startswith("sk-") or provider_hint == "OPENAI") else (sec.get("OPENAI_API_KEY") or "").strip()

    res = None
    llm_error = ""
    if gem_key and provider_hint in ("AUTO", "GEMINI"):
        g_txt, g_tools, g_eng, g_err = _call_gemini_interactions(prompt, hist, gem_key)
        if g_txt:
            res = (g_txt, g_tools, g_eng)
        elif g_err:
            llm_error = g_err
    if res is None and groq_key and provider_hint in ("AUTO", "GROQ"):
        res = _call_groq_or_openai(prompt, hist, groq_key, GROQ_URL, "llama-3.3-70b-versatile", "Groq")
        if res is None and not llm_error:
            llm_error = "Groq API error (check key/rate limit)"
    if res is None and oai_key and provider_hint in ("AUTO", "OPENAI"):
        res = _call_groq_or_openai(prompt, hist, oai_key, "https://api.openai.com/v1/chat/completions", "gpt-4o-mini", "OpenAI")
        if res is None and not llm_error:
            llm_error = "OpenAI API error (check key/billing)"

    if res is None:
        ans, tools_used, engine = _deterministic_jarvis(prompt)
        return {"answer": ans, "tools_used": tools_used, "engine": engine, "llm_used": False, "llm_error": llm_error}

    ans, tools_used, engine = res
    return {"answer": ans, "tools_used": tools_used, "engine": engine, "llm_used": True, "llm_error": ""}
