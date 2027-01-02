"""24/7 Cloud Guardian — Laptop-Free SL Watcher, Holiday Sync & NAV Updater.

Designed to run on GitHub Actions during NSE market hours + Windows Task Scheduler:
1. Syncs latest NSE `holiday-master` closures into `backtests/nse_holidays.json`.
2. Re-prices every OPEN hedged option spread in `backtests/option_paper_ledger.csv`
   and auto-closes any trade hitting `SL 1.6x` or `Expiry_Date`.
3. Updates daily Cash Stocks NAV (`backtests/nav_history.csv`) against live market.
4. Sends 1-time Pre-Close Telegram Basket alert (14:40–15:24 IST) on Month-End day
   and auto-executes Month-End FPI 150 rebalance (`--rebalance-on-due`) at `15:25+ IST`.
   With `--wait-live-close` (cloud mode), pre-positioned off-peak runners arriving
   15:00–15:25 IST wait inside the VM until `15:25:45 IST` (bypassing GitHub's
   free cron queue rush at `:00/:30` without any external webhook).
"""

from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.angel_connector import (
    is_angel_configured,
    is_telegram_configured,
    prepare_angel_cnc_orders,
    prepare_angel_option_orders,
    send_telegram_alert,
)
from backtests.cloud_state import get_runtime_secrets
from backtests.institutional_suite import (
    compute_daily_shock_metrics,
    evaluate_midmonth_stock_alerts,
    fetch_stock_news_alerts,
    format_clients_update_telegram,
    load_client_baskets,
)
from backtests.nse_calendar import is_nse_trading_day, ist_now, ist_today, sync_nse_holidays_from_live
from backtests.option_desk import ensure_weekly_option_trade, evaluate_open_option_positions
from backtests.paper_tracker import _load_meta, _save_meta, get_mtm_snapshot, preview_rebalance, rebalance_portfolio


def _send_and_log(tag: str, message: str) -> bool:
    """Send Telegram alert and always print exact API outcome so failures never hide."""
    if not is_telegram_configured():
        print(f"   -> Telegram [{tag}]: SKIPPED (Secrets not configured)")
        if os.getenv("GITHUB_ACTIONS") == "true":
            print("::warning::Telegram secrets missing in GitHub Actions Secrets.")
        return False
    res = send_telegram_alert(message)
    ok = bool(res.get("ok"))
    print(f"   -> Telegram [{tag}]: ok={ok} | reason={res.get('reason')}")
    if not ok:
        if os.getenv("GITHUB_ACTIONS") == "true":
            print(f"::warning::Telegram [{tag}] failed: {res.get('reason')}")
        if "chat not found" in str(res.get("reason", "")).lower():
            cid = (get_runtime_secrets().get("TELEGRAM_CHAT_ID") or "").strip()
            print(f"   -> HINT: TELEGRAM_CHAT_ID='{cid[:6]}...' rejected. Verify numeric -100... channel ID in Secrets.")
    return ok


def _git_pull_latest() -> None:
    try:
        subprocess.run(["git", "stash", "push", "--", "backtests/"], cwd=str(ROOT), capture_output=True, timeout=15, check=False)
        r = subprocess.run(
            ["git", "pull", "--rebase", "origin", "main"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        print(f"   -> Post-wait git pull (exit={r.returncode}): {(r.stdout or r.stderr).strip()[:160]}")
        if r.returncode != 0:
            subprocess.run(["git", "rebase", "--abort"], cwd=str(ROOT), capture_output=True, check=False)
        subprocess.run(["git", "stash", "drop"], cwd=str(ROOT), capture_output=True, timeout=10, check=False)
    except Exception as exc:
        print(f"   -> Post-wait git pull skipped: {type(exc).__name__}")


def main() -> None:
    now_ist = ist_now()
    today_str = ist_today().strftime("%Y-%m-%d")
    print(f"=== CLOUD GUARDIAN START ({now_ist.strftime('%Y-%m-%d %H:%M IST')}) ===")
    sec = get_runtime_secrets()
    cid_raw = (sec.get("TELEGRAM_CHAT_ID") or "").strip()
    cid_hint = "numeric(-100)" if cid_raw.startswith("-100") else ("username(@)" if cid_raw.startswith("@") else ("unset" if not cid_raw else "other"))
    angel_ok = is_angel_configured()
    auto_live = (
        "--auto-live-angel" in sys.argv
        or (
            (sec.get("ENABLE_LIVE_ORDERS") or "NO").strip().upper() == "YES"
            and (sec.get("AUTO_LIVE_ANGEL") or "NO").strip().upper() == "YES"
        )
    )
    print(f"0. Secrets Check: Angel={'ON' if angel_ok else 'OFF'} | Telegram={'ON' if is_telegram_configured() else 'OFF'} ({cid_hint}) | AutoLiveBroker={'ARMED' if auto_live else 'PAPER_ONLY'}")
    if os.getenv("GITHUB_ACTIONS") == "true" and not angel_ok:
        print("::warning::ANGEL_API_KEY/secrets missing in GitHub Actions Secrets — falling back to yfinance.")

    hol_sync = sync_nse_holidays_from_live()
    print("1. NSE Holiday Sync:", hol_sync)

    opt_eval = evaluate_open_option_positions(auto_close=True)
    print(
        f"2. Options Monitor: {len(opt_eval['open_rows'])} open | "
        f"{len(opt_eval['closed_now'])} auto-closed -> {opt_eval['closed_now']}"
    )
    if opt_eval["closed_now"]:
        lines = [f"• {c['Underlying']} ({c['Trade_ID']}): {c['Status']} | Net ₹{c['Net_INR']:+,.2f}" for c in opt_eval["closed_now"]]
        _send_and_log("OPTION_SL_EXPIRY", "🛡️ Algo Quant Option SL / Expiry Alert\n" + "\n".join(lines))

    # Weekly Hedged Options Auto-Entry (0% Naked): enters 1-lot weekly NIFTY spread when 0 OPEN & Edge > 55%
    if "--no-auto-options" not in sys.argv and is_nse_trading_day(ist_today()) and (9, 25) <= (now_ist.hour, now_ist.minute) <= (15, 25):
        auto_opt = ensure_weekly_option_trade("NIFTY", dte=5)
        print("2b. Auto Weekly Option Desk:", auto_opt.get("reason", auto_opt.get("trade_id")))
        if auto_opt.get("executed"):
            pl_a = auto_opt.get("plan") or {}
            legs_s = " | ".join(f"{l['Side']} {int(l['Strike'])}{l['Kind']}" for l in pl_a.get("legs", []))
            _send_and_log(
                "OPTION_AUTO_ENTRY",
                f"🛡️ Weekly Hedged Option Paper Entry ({auto_opt['trade_id']} · 0% Naked)\n"
                f"Strategy: {pl_a.get('strategy')} ({pl_a.get('chain_expiry')})\n"
                f"Legs: {legs_s}\nCredit: ₹{pl_a.get('net_credit_inr', 0):,.0f} | Max Loss: -₹{pl_a.get('max_loss_inr', 0):,.0f} | Odds: {auto_opt.get('win_pct', '--')}%",
            )
            if auto_live and angel_ok:
                opt_disp = prepare_angel_option_orders(pl_a, lots=1, pin_ok=True, live_confirm=True)
                if opt_disp.get("executed_live"):
                    o_lines = [f"• {r['side']} {r['symbol']} x{r['qty']} -> {'OK' if r['ok'] else 'FAIL'} ({r.get('orderid') or r.get('msg')})" for r in opt_disp.get("results", [])]
                    _send_and_log("OPTION_ANGEL_LIVE", "⚡ Auto-Live Angel Option Orders Dispatched (BUY Wings First)\n" + "\n".join(o_lines))
                else:
                    _send_and_log("OPTION_ANGEL_BLOCKED", f"⚠️ Auto-Live Angel Option Dispatch blocked: {opt_disp.get('reason', opt_disp.get('mode'))}")

    snap = get_mtm_snapshot()
    print(
        f"3. Stocks MTM Sync: as_of={snap['as_of']} | NAV=Rs{snap['nav_inr']:,.2f} | "
        f"Alpha={snap['alpha_pct']:+.2f}% | NextRebal={snap['next_rebalance']['date']} "
        f"({snap['next_rebalance']['sessions_left']}T left)"
    )

    # Intra-month risk watchdog: alert once/day if any held stock breaks EMA200, drops <= -10%, or spikes >= +18%
    h_fmt = [
        {
            "Symbol": h["Symbol"],
            "PnL_Pct": h["Net_PnL_Pct"],
            "Dist_E200": h["Dist_EMA200_Pct"],
            "Value": h["Stock_INR"],
            "Day_Pct": 0.0,
        }
        for h in snap.get("holdings", [])
    ]
    shock_map = compute_daily_shock_metrics([h["Symbol"] for h in h_fmt])
    mm_alerts = [a for a in evaluate_midmonth_stock_alerts(h_fmt, snap["nav_inr"], shock_metrics=shock_map) if a["Flag"] != "OK"]
    if mm_alerts:
        meta_mm = _load_meta()
        sent_map = {k: v for k, v in (meta_mm.get("midmonth_alerts") or {}).items() if str(k).startswith(today_str)}
        fresh_alerts = []
        for a in mm_alerts:
            key = f"{today_str}:{a['Symbol']}:{a['Flag']}"
            if key not in sent_map:
                fresh_alerts.append(a)
                sent_map[key] = True
        if fresh_alerts:
            news_hits = fetch_stock_news_alerts([a["Symbol"] for a in fresh_alerts], max_per_sym=1)
            red_map = {n["Symbol"]: n["Title"] for n in news_hits if n["Tag"] == "RED CATALYST"}
            fresh_lines = []
            for a in fresh_alerts:
                n_txt = f"\n  News: {red_map[a['Symbol']][:110]}" if a["Symbol"] in red_map else ""
                fresh_lines.append(f"• {a['Symbol']} [{a['Flag']}]: {a['Note']} -> {a['Action_Hint']}{n_txt}")
            if _send_and_log("MIDMONTH_GUARD", f"⚠️ Mid-Month Stock Watchdog ({today_str})\n" + "\n".join(fresh_lines)):
                meta_mm["midmonth_alerts"] = sent_map
                _save_meta(meta_mm)
            clients = load_client_baskets()
            if clients:
                px_map = {h["Symbol"]: h["Price_INR"] for h in snap.get("holdings", [])}
                c_msg = format_clients_update_telegram(
                    clients,
                    [{"Symbol": h["Symbol"], "LTP": h["Price_INR"]} for h in snap.get("holdings", [])],
                    px_map,
                    f"Client Mid-Month Shock Watch ({today_str})",
                    alert_symbols=[a["Symbol"] for a in fresh_alerts],
                )
                if c_msg:
                    _send_and_log("CLIENT_MIDMONTH_ALERT", c_msg)
    print(f"3b. Mid-Month Guard: {len(mm_alerts)} active flag(s) -> {[a['Symbol'] + ':' + a['Flag'] for a in mm_alerts]}")

    if "--rebalance-on-due" in sys.argv:
        reb_dt = snap["next_rebalance"]["date"]
        meta = _load_meta()
        meta_last = str(meta.get("last_rebalance_date", ""))
        pre_sent_now = False

        # Pre-close Telegram heads-up on Month-End day (14:40–15:24 IST)
        if today_str == reb_dt and meta_last != today_str and (14, 40) <= (now_ist.hour, now_ist.minute) < (15, 25):
            if str(meta.get("pre_alert_date", "")) != today_str:
                pv = preview_rebalance()
                b_txt = "\n".join(f"• {b['Side']} {b['Symbol']} x{b['Est_Qty']} @ ₹{b['Est_Px']:,.2f}" for b in pv.get("basket", [])) or "• Zero churn today"
                if _send_and_log(
                    "PRE_CLOSE_BASKET",
                    f"⏰ 3:25 PM Live Rebalance Basket Ready ({today_str} | {pv['regime']})\n"
                    f"Window: 3:25–3:29 PM IST (Pre-3:30 Market Close)\n{b_txt}",
                ):
                    meta["pre_alert_date"] = today_str
                    _save_meta(meta)
                    pre_sent_now = True
                    clients = load_client_baskets()
                    if clients:
                        tgt_syms = sorted(set(pv.get("keep", [])) | set(pv.get("buy", [])))
                        px_map = {h["Symbol"]: h["Price_INR"] for h in snap.get("holdings", [])}
                        for b in pv.get("basket", []):
                            px_map[b["Symbol"]] = b["Est_Px"]
                        c_msg = format_clients_update_telegram(
                            clients,
                            [{"Symbol": s, "LTP": px_map.get(s, 0.0)} for s in tgt_syms],
                            px_map,
                            f"Pre-Close Client Basket Rebalance Diff ({today_str})",
                        )
                        if c_msg:
                            _send_and_log("CLIENT_PRE_CLOSE", c_msg)

        # Warm pre-positioned Cloud Precision Waiter (for off-peak GitHub Actions runs arriving 14:58–15:25 IST)
        if (
            "--wait-live-close" in sys.argv
            and today_str == reb_dt
            and meta_last != today_str
            and (14, 58) <= (now_ist.hour, now_ist.minute) < (15, 26)
        ):
            target_dt = datetime.combine(now_ist.date(), datetime.strptime("15:25:45", "%H:%M:%S").time())
            wait_sec = (target_dt - now_ist).total_seconds()
            if 0 < wait_sec <= 1900:
                print(f"   -> Warm Live-Close Waiter active: sleeping {wait_sec:.0f}s until 15:25:45 IST (pre-3:30 close)...")
                time.sleep(wait_sec)
                _git_pull_latest()
                meta = _load_meta()
                if pre_sent_now and str(meta.get("pre_alert_date", "")) != today_str:
                    meta["pre_alert_date"] = today_str
                    _save_meta(meta)
                meta_last = str(meta.get("last_rebalance_date", ""))
                now_ist = ist_now()

        # Execute during live close window & onward (>= 15:25 IST)
        if today_str == reb_dt and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 25)):
            if meta_last != today_str:
                res_reb = rebalance_portfolio(sync_github=False, require_date=today_str)
                if res_reb.get("skipped"):
                    print("4. Month-End Rebalance skipped:", res_reb.get("reason", res_reb["rebalance_date"]))
                else:
                    msg = (
                        f"🔄 Algo Quant FPI 150 Rebalanced LIVE ({res_reb['rebalance_date']} | {res_reb['regime']})\n"
                        f"Keep: {', '.join(res_reb['kept']) or 'None'}\n"
                        f"SELL: {', '.join(res_reb['sold']) or 'None'}\n"
                        f"BUY: {', '.join(res_reb['bought']) or 'None'}\n"
                        f"NAV: ₹{res_reb['snapshot']['nav_inr']:,.2f} (Alpha {res_reb['snapshot']['alpha_pct']:+.2f}%)"
                    )
                    print("4. Month-End Rebalance EXECUTED:", res_reb["rebalance_date"], "| Sold:", res_reb["sold"], "| Bought:", res_reb["bought"])
                    _send_and_log("REBALANCE_LIVE", msg)
                    if auto_live and angel_ok and res_reb.get("orders"):
                        cnc_basket = [
                            {"Side": o["Side"], "Symbol": o["Symbol"], "Est_Qty": o["Qty"], "Est_Px": o["Price_INR"]}
                            for o in sorted(res_reb["orders"], key=lambda x: 0 if str(x.get("Side")).upper() == "SELL" else 1)
                        ]
                        eq_disp = prepare_angel_cnc_orders(cnc_basket, mode="MARKET_325", pin_ok=True, live_confirm=True)
                        if eq_disp.get("executed_live"):
                            c_lines = [f"• {r['side']} {r['symbol']} x{r['qty']} -> {'OK' if r['ok'] else 'FAIL'} ({r.get('orderid') or r.get('msg')})" for r in eq_disp.get("results", [])]
                            _send_and_log("REBALANCE_ANGEL_LIVE", "⚡ Auto-Live Angel CNC Rebalance Orders Sent (SELL First)\n" + "\n".join(c_lines))
                        else:
                            _send_and_log("REBALANCE_ANGEL_BLOCKED", f"⚠️ Auto-Live Angel CNC blocked: {eq_disp.get('reason', eq_disp.get('mode'))}")
                    clients = load_client_baskets()
                    if clients:
                        snap_new = res_reb["snapshot"]
                        px_map = {h["Symbol"]: h["Price_INR"] for h in snap_new.get("holdings", [])}
                        c_msg = format_clients_update_telegram(
                            clients,
                            [{"Symbol": h["Symbol"], "LTP": h["Price_INR"]} for h in snap_new.get("holdings", [])],
                            px_map,
                            f"Client Basket LIVE Rebalance Orders ({res_reb['rebalance_date']})",
                        )
                        if c_msg:
                            _send_and_log("CLIENT_REBALANCE_LIVE", c_msg)
            else:
                print("4. Month-End Rebalance already executed today.")
        else:
            print(f"4. Month-End Rebalance waiting for {reb_dt} >= 15:25 IST (Live Market Close Window).")

    # 5. Automated Daily Closing Quant CIO Brief (15:35+ IST on Trading Days OR 15:35+ Weekend Risk & Mon Prep)
    is_trd_today = is_nse_trading_day(ist_today())
    if is_trd_today and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35)):
        meta_cio = _load_meta()
        if str(meta_cio.get("cio_brief_date", "")) != today_str:
            try:
                from backtests.jarvis_brain import ask_jarvis
                cio_res = ask_jarvis(
                    "Give concise closing summary: Combined Desk Brief, Mid-Month Shocks, Active Option MTM & 45D Events."
                )
                ans_clean = str(cio_res.get("answer") or "").replace("**", "").replace("### ", "").strip()
                if ans_clean:
                    head = f"🧠 Daily Closing Quant CIO Brief ({today_str} · {cio_res.get('engine', 'Quant CIO')})\n"
                    if _send_and_log("POST_CLOSE_CIO_BRIEF", (head + ans_clean)[:3900]):
                        meta_cio["cio_brief_date"] = today_str
                        _save_meta(meta_cio)
                        print(f"5. Closing Quant CIO Brief sent ({cio_res.get('engine')}).")
            except Exception as exc:
                print(f"5. Closing Quant CIO Brief skipped: {type(exc).__name__}")
    elif (not is_trd_today) and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35)):
        meta_wk = _load_meta()
        if str(meta_wk.get("weekend_brief_date", "")) != today_str:
            try:
                from backtests.jarvis_brain import ask_jarvis
                wk_res = ask_jarvis(
                    "Market closed today: give concise Weekend News Risk Archive (negative hits), 45D Macro/Budget/Holiday Guard & active open positions prep."
                )
                wk_clean = str(wk_res.get("answer") or "").replace("**", "").replace("### ", "").strip()
                if wk_clean:
                    head_w = f"🗓️ Weekend Risk & Next-Session Prep ({today_str})\n"
                    if _send_and_log("WEEKEND_NEWS_PREP", (head_w + wk_clean)[:3900]):
                        meta_wk["weekend_brief_date"] = today_str
                        _save_meta(meta_wk)
                        print(f"5b. Weekend Prep Brief sent ({wk_res.get('engine')}).")
            except Exception as exc:
                print(f"5b. Weekend Prep Brief skipped: {type(exc).__name__}")


if __name__ == "__main__":
    main()
