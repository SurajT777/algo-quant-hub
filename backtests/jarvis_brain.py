"""Quant CIO Copilot — Live Tool-Calling Institutional Finance Brain.

Architecture (Anti-Hallucination & Zero-Guessing):
1. Exposes 6 deterministic live quantitative tools reading `paper_ledger`, `trade_history`,
   `client_baskets`, Angel SmartAPI, SMC V25, Swing Spectrum, Tax-Lot Harvester,
   10,000-Session Option Time Machine, and multi-source Market Wire News.
2. When `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY` is provided (via Secrets, `.env`,
   or session key), runs a stateless multi-step function-calling loop (`gemini-4-hydrogen` /
   `gemini-3.6-flash` / `llama-3.3-70b-versatile`) grounded strictly in live tool outputs.
3. Without any LLM API key, falls back transparently to a Deterministic Quant Tool Router that
   executes the exact tools matching the user's question and reports raw live metrics honestly.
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
    compute_market_compass_and_spectrum,
    compute_smc_confirmation,
    compute_stock_valuation_guard,
    run_auto_immune_audit,
    run_option_time_machine,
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
    load_client_baskets,
)
from backtests.option_desk import build_hedged_option_plan
from backtests.paper_tracker import HISTORY_CSV, LEDGER_CSV, META_JSON, NAV_CSV, SIGNAL_CSV, get_mtm_snapshot

GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.6-flash")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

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
    """Live Cash FPI 150 holdings, MTM NAV, Alpha vs NIFTY, idle cash, and next rebalance."""
    snap = get_mtm_snapshot()
    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    return {
        "as_of": snap.get("as_of"),
        "regime": snap.get("regime"),
        "nav_inr": snap.get("nav_inr"),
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
    """0% Naked hedged option plan, event guardrails & 10,000-Session Monte Carlo Time Machine odds."""
    sym = str(symbol or "NIFTY").strip().upper()
    plan = build_hedged_option_plan(sym, dte=int(dte), tail_hedge=bool(tail_hedge))
    tm = run_option_time_machine(sym, plan, n_sims=10000, seed=19)
    return {
        "symbol": plan.get("symbol"),
        "spot": plan.get("spot"),
        "vix": plan.get("vix"),
        "lot_size": plan.get("lot_size"),
        "regime": plan.get("regime"),
        "strategy": plan.get("strategy"),
        "event_risk": plan.get("event_risk"),
        "net_credit_inr": plan.get("net_credit_inr"),
        "max_profit_inr": plan.get("max_profit_inr"),
        "max_loss_inr": plan.get("max_loss_inr"),
        "sl_trigger_inr": plan.get("sl_trigger_inr"),
        "est_margin_inr": plan.get("est_margin_inr"),
        "legs": plan.get("legs"),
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


TOOL_MAP = {
    "tool_portfolio_snapshot": tool_portfolio_snapshot,
    "tool_stock_deep_dive": tool_stock_deep_dive,
    "tool_tax_lot_audit": tool_tax_lot_audit,
    "tool_options_desk_and_timemachine": tool_options_desk_and_timemachine,
    "tool_clients_and_twrr": tool_clients_and_twrr,
    "tool_market_compass_and_wire": tool_market_compass_and_wire,
}

GEMINI_TOOL_DECLS = [
    {
        "type": "function",
        "name": "tool_portfolio_snapshot",
        "description": "Get live FPI 150 Cash portfolio holdings, MTM NAV, Alpha vs NIFTY, idle cash, and next rebalance countdown.",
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
        "description": "Get 0% Naked hedged option spread (NIFTY/BANKNIFTY/stock) + Event Guard + 10,000-Session Monte Carlo Time Machine odds.",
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
]


def _run_tool(name: str, args: dict | None = None) -> dict:
    fn = TOOL_MAP.get(name)
    if not fn:
        return {"error": f"Unknown tool {name}"}
    try:
        return fn(**(args or {}))
    except Exception as exc:
        return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}


def _call_gemini_interactions(prompt: str, history: list[dict], api_key: str) -> tuple[str, list[str], str] | None:
    """Stateless Gemini v1beta/interactions loop with native function calling."""
    hist_input: list[dict] = []
    for msg in history[-6:]:
        role = "user_input" if msg.get("role") == "user" else "model_output"
        txt = str(msg.get("content") or "").strip()
        if txt:
            if msg.get("role") == "user":
                hist_input.append({"type": "user_input", "content": [{"type": "text", "text": txt}]})
            else:
                hist_input.append({"type": "text", "text": txt})
    # Start fresh stateless interaction with context summary + current query cleanly formatted
    prior_ctx = "\n".join(f"{m.get('role', 'user').upper()}: {str(m.get('content', ''))[:400]}" for m in history[-4:] if m.get("content"))
    full_user_text = f"Prior conversation:\n{prior_ctx}\n\nCurrent Request: {prompt}" if prior_ctx else prompt

    tools_called: list[str] = []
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
                    txt_parts = [str(s.get("text") or "") for s in steps if s.get("type") == "text"]
                    out_txt = "\n".join(p for p in txt_parts if p.strip()).strip() or str(data.get("output_text") or "").strip()
                    if out_txt:
                        return out_txt, tools_called, f"Gemini ({model_id})"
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
        except Exception:
            continue
    return None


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
        "NIFTY", "BANKNIFTY", "FINNIFTY", "BUY", "SELL", "HOLD", "SL", "TGT", "TARGET", "STCG", "LTCG",
        "TWRR", "FPI", "INR", "SIP", "ETF", "API", "AI", "RSI", "EMA", "ATR", "SMC", "VIX", "PCR", "OI",
        "ALL", "AND", "FOR", "THE", "HOW", "WHY", "WHAT", "KYA", "HAI", "KAR", "BATAO", "DIKHAO", "JARVIS",
        "TAX", "NEWS", "RISK", "MARCH", "CASH", "CALL", "PUT", "CE", "PE", "HEDGED", "CLIENT", "BASKET",
        "SHOW", "GIVE", "CHECK", "DEEP", "DIVE", "RISK", "FULL", "BRIEF", "SUMMARY", "STATUS", "ODDS",
        "QUANT", "CIO", "POSITIVE", "NEGATIVE", "NEUTRAL", "COPILOT",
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

    if any(w in ql for w in ("tax", "stcg", "ltcg", "harvest", "march", "fy")):
        tx = tool_tax_lot_audit()
        tools_used.append("tool_tax_lot_audit")
        lot_lines = "\n".join(
            f"- **{l['Symbol']}** ({l['Class']}, {l['Held_Days']}d): Net ₹{l['Unrealized_Net_INR']:+,.0f} -> **{l['Tax_Action']}**"
            for l in tx.get("lots", [])
        )
        sections.append(
            f"### 🧾 Tax-Lot Harvester ({tx['fy_label']} · {tx['days_to_fy_end']}d left till Mar 31)\n"
            f"- Realized STCG (20%): **₹{tx['realized_stcg_inr']:+,.2f}** · Realized LTCG (12.5%): **₹{tx['realized_ltcg_inr']:+,.2f}** (Exempt Left: **₹{tx['ltcg_exempt_rem_inr']:,.0f}**)\n"
            f"- Tax-Loss Harvest Pool (Losses to offset 20% STCG): **₹{tx['harvest_loss_pool_inr']:,.2f}** (Max Tax Shield: **₹{tx['potential_stcg_shield_inr']:,.2f}**)\n"
            f"{lot_lines}"
        )

    if any(w in ql for w in ("option", "spread", "condor", "nifty", "banknifty", "time machine", "hedge", "vix", "expiry")):
        sym_o = "BANKNIFTY" if "banknifty" in ql else "NIFTY"
        tail_f = any(w in ql for w in ("tail", "crash", "budget", "put spread", "defense"))
        op = tool_options_desk_and_timemachine(sym_o, dte=5, tail_hedge=tail_f)
        tools_used.append(f"tool_options_desk_and_timemachine({sym_o})")
        tm = op.get("time_machine_10k") or {}
        tm_s = (
            f"10,000-Session Time Machine: **{tm.get('verdict')}** (`{tm.get('expiry_win_pct')}%` expiry win, `{tm.get('hist_win_pct')}%` 1Y history win, SL hit `{tm.get('sl_hit_pct')}%`, E[PnL] ₹{tm.get('expected_pnl_inr'):+,.0f}, P05 Tail ₹{tm.get('p05_var_inr'):,.0f})"
            if tm.get("ok") else "Time Machine: Flat / Standby"
        )
        sections.append(
            f"### 🛡️ Hedged Options Desk ({op['symbol']} · 0% Naked Enforced)\n"
            f"- Spot ₹{op['spot']:,.2f} · VIX **{op['vix']}** · Lot **{op['lot_size']}** · Setup **{op['strategy']}** ({op['regime']})\n"
            f"- Net Credit/Debit: **₹{op['net_credit_inr']:+,.2f}** · Max Loss Cap: **-₹{op['max_loss_inr']:,.2f}** · Est Margin: **₹{op['est_margin_inr']:,.2f}**\n"
            f"- {tm_s}"
        )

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

    if any(w in ql for w in ("news", "compass", "market", "wire", "sentiment", "cnbc", "macro")):
        mw = tool_market_compass_and_wire()
        tools_used.append("tool_market_compass_and_wire")
        w_lines = "\n".join(f"- **{x['Tag']}** [{x['Source']}]: {x['Title'][:90]}" for x in mw.get("wire_headlines", [])[:4])
        sections.append(
            f"### 🧭 Market Compass & Live Wire ({mw['compass_regime']} · Breadth {mw['breadth_pct']}%)\n{w_lines}"
        )

    if (not sections) or any(w in ql for w in ("portfolio", "summary", "brief", "holdings", "nav", "alpha", "risk", "rebalance")):
        tools_used.insert(0, "tool_portfolio_snapshot")
        h_lines = "\n".join(
            f"- **{h['Symbol']}** x{h['Qty']} @ ₹{h['Entry']:,.2f} -> LTP ₹{h['LTP']:,.2f} (`{h['Net_PnL_Pct']:+.2f}%` | vs EMA200 `{h['Dist_EMA200_Pct']:+.1f}%`)"
            for h in held_snap.get("holdings", [])
        )
        reb = held_snap.get("next_rebalance") or {}
        sections.insert(
            0,
            f"### 📊 Live Desk Brief ({held_snap['as_of']} · NIFTY {held_snap['regime']})\n"
            f"- Stocks Cash NAV: **₹{held_snap['nav_inr']:,.2f}** (`{held_snap['port_ret_pct']:+.2f}%` vs NIFTY Alpha **`{held_snap['alpha_pct']:+.2f}%`**) · Idle Cash: ₹{held_snap['unallocated_cash_inr']:,.2f}\n"
            f"- Next Month-End Rebalance: **{reb.get('date')}** (`{reb.get('sessions_left')}T` sessions left)\n"
            f"{h_lines}",
        )

    footer = "\n\n*Mode: Deterministic Quant CIO Brain (Add `GEMINI_API_KEY` or `GROQ_API_KEY` for conversational LLM synthesis). Analytical desk metrics only — not investment advice.*"
    return "\n\n".join(sections) + footer, tools_used, "Local Quant Tool Brain (Zero-Key)"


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
    """Ask J.A.R.V.I.S. with live function-calling tools (Gemini -> Groq -> OpenAI -> Deterministic Quant)."""
    sec = get_runtime_secrets()
    hist = list(history or [])
    key_ovr = (session_api_key or "").strip()

    gem_key = key_ovr if (key_ovr.startswith("AIza") or provider_hint == "GEMINI") else (sec.get("GEMINI_API_KEY") or "").strip()
    groq_key = key_ovr if (key_ovr.startswith("gsk_") or provider_hint == "GROQ") else (sec.get("GROQ_API_KEY") or "").strip()
    oai_key = key_ovr if (key_ovr.startswith("sk-") or provider_hint == "OPENAI") else (sec.get("OPENAI_API_KEY") or "").strip()

    res = None
    if gem_key and provider_hint in ("AUTO", "GEMINI"):
        res = _call_gemini_interactions(prompt, hist, gem_key)
    if res is None and groq_key and provider_hint in ("AUTO", "GROQ"):
        res = _call_groq_or_openai(prompt, hist, groq_key, GROQ_URL, "llama-3.3-70b-versatile", "Groq")
    if res is None and oai_key and provider_hint in ("AUTO", "OPENAI"):
        res = _call_groq_or_openai(prompt, hist, oai_key, "https://api.openai.com/v1/chat/completions", "gpt-4o-mini", "OpenAI")

    if res is None:
        ans, tools_used, engine = _deterministic_jarvis(prompt)
        return {"answer": ans, "tools_used": tools_used, "engine": engine, "llm_used": False}

    ans, tools_used, engine = res
    return {"answer": ans, "tools_used": tools_used, "engine": engine, "llm_used": True}
