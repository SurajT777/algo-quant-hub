"""24/7 Cloud Guardian — Laptop-Free SL Watcher, Holiday Sync & NAV Updater.

Designed to run on GitHub Actions every 30 minutes during NSE market hours
(`09:15–15:45 IST`, Mon–Fri) so even when the user's laptop is OFF:
1. Syncs latest NSE `holiday-master` closures into `backtests/nse_holidays.json`.
2. Re-prices every OPEN hedged option spread in `backtests/option_paper_ledger.csv`
   and auto-closes any trade hitting `SL 1.6x` or `Expiry_Date`.
3. Updates daily Cash Stocks NAV (`backtests/nav_history.csv`) against live market.
4. Optionally runs Month-End FPI 150 rebalance (`--rebalance-on-due` flag) when
   today is the true NSE Month-End trading day and time >= 15:30 IST.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.angel_connector import is_telegram_configured, send_telegram_alert
from backtests.nse_calendar import ist_now, ist_today, next_month_rebalance_info, sync_nse_holidays_from_live
from backtests.option_desk import evaluate_open_option_positions
from backtests.paper_tracker import get_mtm_snapshot, rebalance_portfolio


def main() -> None:
    now_ist = ist_now()
    today_str = ist_today().strftime("%Y-%m-%d")
    print(f"=== CLOUD GUARDIAN START ({now_ist.strftime('%Y-%m-%d %H:%M IST')}) ===")

    hol_sync = sync_nse_holidays_from_live()
    print("1. NSE Holiday Sync:", hol_sync)

    opt_eval = evaluate_open_option_positions(auto_close=True)
    print(
        f"2. Options Monitor: {len(opt_eval['open_rows'])} open | "
        f"{len(opt_eval['closed_now'])} auto-closed -> {opt_eval['closed_now']}"
    )
    if opt_eval["closed_now"] and is_telegram_configured():
        lines = [f"• {c['Underlying']} ({c['Trade_ID']}): {c['Status']} | Net ₹{c['Net_INR']:+,.2f}" for c in opt_eval["closed_now"]]
        send_telegram_alert("🛡️ Algo Quant Option SL / Expiry Alert\n" + "\n".join(lines))

    snap = get_mtm_snapshot()
    print(
        f"3. Stocks MTM Sync: as_of={snap['as_of']} | NAV=Rs{snap['nav_inr']:,.2f} | "
        f"Alpha={snap['alpha_pct']:+.2f}% | NextRebal={snap['next_rebalance']['date']} "
        f"({snap['next_rebalance']['sessions_left']}T left)"
    )

    if "--rebalance-on-due" in sys.argv:
        reb_dt = snap["next_rebalance"]["date"]
        # Execute after 15:45 IST (once NSE 3:30-3:45 CAS Closing Price settles)
        if today_str == reb_dt and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 45)):
            meta_last = snap.get("last_rebalance_date", "")
            if meta_last != today_str:
                res_reb = rebalance_portfolio(sync_github=False, require_date=today_str)
                if res_reb.get("skipped"):
                    print("4. Month-End Rebalance skipped:", res_reb.get("reason", res_reb["rebalance_date"]))
                else:
                    msg = (
                        f"🔄 Algo Quant FPI 150 Rebalanced ({res_reb['rebalance_date']} | {res_reb['regime']})\n"
                        f"Keep: {', '.join(res_reb['kept']) or 'None'}\n"
                        f"SELL: {', '.join(res_reb['sold']) or 'None'}\n"
                        f"BUY: {', '.join(res_reb['bought']) or 'None'}\n"
                        f"NAV: ₹{res_reb['snapshot']['nav_inr']:,.2f} (Alpha {res_reb['snapshot']['alpha_pct']:+.2f}%)"
                    )
                    print("4. Month-End Rebalance EXECUTED:", res_reb["rebalance_date"], "| Sold:", res_reb["sold"], "| Bought:", res_reb["bought"])
                    if is_telegram_configured():
                        send_telegram_alert(msg)
            else:
                print("4. Month-End Rebalance already executed today.")
        else:
            print(f"4. Month-End Rebalance waiting for {reb_dt} >= 15:45 IST (Post-CAS Close).")


if __name__ == "__main__":
    main()
