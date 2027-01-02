"""Verified NSE Trading Holiday Calendar, Month Session Counter & Macro Event Guard.

Handles:
- True IST (`Asia/Kolkata`) clock so cloud UTC hosts never drift dates.
- Cached NSE `FO` holidays (2026 live API + 2027 official NSE Circular 173/2026)
  plus automatic local NSE `holiday-master` refresh when reachable.
- True monthly trading-session counts (`19-23` days) & last trading day rebalance dates.
- Holiday-adjusted trading DTE (for accurate Black-Scholes pricing & expected move).
- Macro Event Spike Guard (Union Budget, RBI MPC, US Fed FOMC, Diwali Muhurat,
  plus multi-day NSE holiday gap bridges).
"""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo


IST = ZoneInfo("Asia/Kolkata")
CAL_JSON = Path(__file__).resolve().parent / "nse_holidays.json"

# Minimal in-memory safety mirror if JSON is ever missing
DEFAULT_HOLIDAYS: dict[str, str] = {
    "2026-01-15": "Municipal Corporation Election - Maharashtra",
    "2026-01-26": "Republic Day",
    "2026-03-03": "Holi",
    "2026-03-26": "Shri Ram Navami",
    "2026-03-31": "Shri Mahavir Jayanti",
    "2026-04-03": "Good Friday",
    "2026-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2026-05-01": "Maharashtra Day",
    "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram",
    "2026-09-14": "Ganesh Chaturthi",
    "2026-10-02": "Mahatma Gandhi Jayanti",
    "2026-10-20": "Dussehra",
    "2026-11-10": "Diwali-Balipratipada",
    "2026-11-24": "Prakash Gurpurb Sri Guru Nanak Dev",
    "2026-12-25": "Christmas",
    "2027-01-26": "Republic Day",
    "2027-03-10": "Id-Ul-Fitr (Ramadan Eid)",
    "2027-03-22": "Holi",
    "2027-03-26": "Good Friday",
    "2027-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2027-04-15": "Shri Ram Navami",
    "2027-04-19": "Shri Mahavir Jayanti",
    "2027-05-17": "Bakri Id",
    "2027-06-16": "Muharram",
    "2027-10-29": "Diwali Laxmi Pujan (Muhurat Session Only)",
}


def ist_now() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)


def ist_today() -> date:
    return datetime.now(IST).date()


def _load_calendar_data() -> dict:
    if CAL_JSON.exists():
        try:
            data = json.loads(CAL_JSON.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "holidays" in data:
                return data
        except Exception:
            pass
    return {"holidays": dict(DEFAULT_HOLIDAYS), "special_sessions": {}, "macro_events": [], "last_synced_ist": "builtin"}


def sync_nse_holidays_from_live(timeout: float = 4.0) -> dict:
    """Attempt live NSE holiday-master sync (works on residential/Indian IPs)."""
    data = _load_calendar_data()
    try:
        import http.cookiejar

        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
        opener.addheaders = [
            ("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"),
            ("Accept", "application/json,text/plain,*/*"),
            ("Accept-Language", "en-US,en;q=0.9"),
        ]
        opener.open("https://www.nseindia.com", timeout=timeout).read()
        raw = opener.open("https://www.nseindia.com/api/holiday-master?type=trading", timeout=timeout).read().decode("utf-8", "ignore")
        payload = json.loads(raw)
        fo_rows = payload.get("FO") or payload.get("CM") or []
        merged = dict(data.get("holidays", {}))
        added = 0
        for row in fo_rows:
            td = str(row.get("tradingDate", "")).strip()
            desc = str(row.get("description", "")).strip()
            if not td:
                continue
            dt_iso = datetime.strptime(td, "%d-%b-%Y").strftime("%Y-%m-%d")
            if dt_iso not in merged:
                added += 1
            merged[dt_iso] = desc
        if fo_rows:
            data["holidays"] = dict(sorted(merged.items()))
            data["last_synced_ist"] = ist_today().strftime("%Y-%m-%d")
            try:
                CAL_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                pass
        return {"ok": True, "added": added, "total": len(merged), "source": "NSE Live API"}
    except Exception as exc:
        return {"ok": False, "added": 0, "total": len(data.get("holidays", {})), "source": f"Cached JSON ({type(exc).__name__})"}


def get_nse_holidays() -> dict[str, str]:
    return dict(_load_calendar_data().get("holidays", DEFAULT_HOLIDAYS))


def get_nse_special_sessions() -> dict[str, str]:
    return dict(_load_calendar_data().get("special_sessions") or {})


def is_nse_trading_day(d: date, holidays: dict[str, str] | None = None, special_sessions: dict[str, str] | None = None) -> bool:
    d_str = d.strftime("%Y-%m-%d")
    spec = special_sessions if special_sessions is not None else get_nse_special_sessions()
    if d_str in spec:
        return True
    if d.weekday() >= 5:
        return False
    hol = holidays if holidays is not None else get_nse_holidays()
    return d_str not in hol


def get_month_trading_days(year: int, month: int) -> list[date]:
    hol = get_nse_holidays()
    spec = get_nse_special_sessions()
    cur = date(year, month, 1)
    nxt = date(year + (month // 12), (month % 12) + 1, 1)
    days = []
    while cur < nxt:
        if is_nse_trading_day(cur, hol, spec):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def get_month_holidays(year: int, month: int) -> list[tuple[str, str]]:
    hol = get_nse_holidays()
    prefix = f"{year:04d}-{month:02d}-"
    out = []
    for k, v in sorted(hol.items()):
        if k.startswith(prefix):
            d_obj = datetime.strptime(k, "%Y-%m-%d").date()
            if d_obj.weekday() < 5:  # Only weekday closures affect sessions
                out.append((k, v))
    return out


def get_last_trading_day(year: int, month: int) -> date:
    days = get_month_trading_days(year, month)
    if days:
        return days[-1]
    # Fallback safeguard
    nxt = date(year + (month // 12), (month % 12) + 1, 1)
    me = nxt - timedelta(days=1)
    while me.weekday() >= 5:
        me -= timedelta(days=1)
    return me


def last_trading_day_as_of_now() -> date:
    """Return today IST once 09:15 open passes on a trading day, else last closed NSE day."""
    now_ist = ist_now()
    d = now_ist.date()
    hol = get_nse_holidays()
    if is_nse_trading_day(d, hol) and (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15)):
        return d
    probe = d - timedelta(days=1)
    for _ in range(15):
        if is_nse_trading_day(probe, hol):
            return probe
        probe -= timedelta(days=1)
    return d


def next_month_rebalance_info(as_of_str: str | None = None, last_rebalance_str: str | None = None) -> dict:
    """Return true NSE-holiday-aware Month-End rebalance date, days left, and session counts."""
    hol = get_nse_holidays()
    today_d = ist_today()
    cur = datetime.strptime(as_of_str, "%Y-%m-%d").date() if as_of_str else today_d
    last_reb_d = None
    if last_rebalance_str:
        try:
            last_reb_d = datetime.strptime(str(last_rebalance_str)[:10], "%Y-%m-%d").date()
        except Exception:
            last_reb_d = None

    target_y, target_m = cur.year, cur.month
    me = get_last_trading_day(target_y, target_m)
    already_done_this_month = last_reb_d is not None and last_reb_d >= me
    past_window = cur > me or (cur == me and last_reb_d is None and ist_now().hour >= 16)
    if already_done_this_month or past_window:
        target_m += 1
        if target_m > 12:
            target_m = 1
            target_y += 1
        me = get_last_trading_day(target_y, target_m)

    cal_days_left = max(0, (me - today_d).days)
    sessions_left = 0
    probe = today_d + timedelta(days=1)
    while probe <= me:
        if is_nse_trading_day(probe, hol):
            sessions_left += 1
        probe += timedelta(days=1)

    month_days = get_month_trading_days(target_y, target_m)
    month_hols = get_month_holidays(target_y, target_m)
    return {
        "date": me.strftime("%Y-%m-%d"),
        "days_left": cal_days_left,
        "sessions_left": sessions_left,
        "month_label": me.strftime("%b %Y"),
        "month_sessions": len(month_days),
        "month_holidays": month_hols,
    }


def count_trading_days_between(start_d: date, end_d: date) -> int:
    """Count NSE trading days strictly in (start_d, end_d]."""
    if end_d <= start_d:
        return 0
    hol = get_nse_holidays()
    cnt = 0
    cur = start_d + timedelta(days=1)
    while cur <= end_d:
        if is_nse_trading_day(cur, hol):
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def assess_option_event_risk(start_d: date | None = None, cal_dte: int = 5) -> dict:
    """Evaluate NSE Holidays, Union Budget, RBI MPC, US Fed FOMC within option window."""
    data = _load_calendar_data()
    hol = data.get("holidays", DEFAULT_HOLIDAYS)
    events = data.get("macro_events", [])

    s_d = start_d or ist_today()
    e_d = s_d + timedelta(days=max(1, cal_dte))
    trading_dte = max(1, count_trading_days_between(s_d, e_d))

    # Detect weekday NSE holidays inside trade window
    hols_in_window: list[dict] = []
    cur = s_d + timedelta(days=1)
    while cur <= e_d:
        iso = cur.strftime("%Y-%m-%d")
        if cur.weekday() < 5 and iso in hol:
            hols_in_window.append({"date": iso, "name": hol[iso]})
        cur += timedelta(days=1)

    # Detect macro events overlapping [s_d, e_d] (note: US Fed night impact spills into s_d..e_d+1)
    matched_events: list[dict] = []
    has_block = False
    has_elevated = False
    for ev in events:
        try:
            ev_d = datetime.strptime(ev["date"], "%Y-%m-%d").date()
        except Exception:
            continue
        impact_end = ev_d + timedelta(days=1) if ev.get("india_open_impact_next_day") else ev_d
        # Overlap check between [s_d, e_d] and [ev_d, impact_end]
        if ev_d <= e_d and impact_end >= s_d:
            matched_events.append(ev)
            if ev.get("impact") == "HIGH_BLOCK":
                has_block = True
            else:
                has_elevated = True

    if has_block:
        level = "HIGH_BLOCK"
        action = "NO SHORT CREDIT / STAY FLAT (Major Event Spike Risk)"
        size_mult = 0.0
    elif has_elevated:
        level = "ELEVATED_CAUTION"
        action = "EVENT CAUTION: Max 50% Size OR Widen Strikes (+0.25σ)"
        size_mult = 0.5
    elif hols_in_window:
        level = "HOLIDAY_BRIDGE"
        action = f"NSE Holiday Inside Window ({len(hols_in_window)} closed day) — Overnight Gap Caution"
        size_mult = 1.0
    else:
        level = "CLEAR"
        action = "CLEAR — No Budget / RBI / FOMC / Holiday shock in window"
        size_mult = 1.0

    # Find next upcoming major macro event for visibility even when current window is clear
    next_ev = None
    for ev in sorted(events, key=lambda x: x.get("date", "9999")):
        try:
            ev_d = datetime.strptime(ev["date"], "%Y-%m-%d").date()
        except Exception:
            continue
        if ev_d >= s_d:
            next_ev = {
                "date": ev["date"],
                "name": ev["name"],
                "impact": ev["impact"],
                "days_away": (ev_d - s_d).days,
            }
            break

    # Also surface advisory reminder for Apr-Dec 2027 RBI MPC dates (released by RBI ~Mar 2027)
    rbi_advisory = "RBI FY27-28 MPC calendar (Apr–Dec 2027) RBI dwara March 2027 mein release hoga." if s_d >= date(2027, 2, 6) else ""

    return {
        "level": level,
        "action": action,
        "size_mult": size_mult,
        "start_date": s_d.strftime("%Y-%m-%d"),
        "end_date": e_d.strftime("%Y-%m-%d"),
        "cal_dte": cal_dte,
        "trading_dte": trading_dte,
        "holidays_in_window": hols_in_window,
        "events_in_window": matched_events,
        "next_macro_event": next_ev,
        "rbi_advisory": rbi_advisory,
        "last_synced_ist": data.get("last_synced_ist", "builtin"),
    }


def _parse_any_date(val: object) -> date | None:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s[:11], fmt).date()
        except Exception:
            continue
    return None


def assess_stock_corporate_events(symbol: str, start_d: date | None = None, cal_dte: int = 5) -> dict:
    """Check Quarterly Earnings, Dividends, Splits, Bonus, Buybacks & NSE Board Meetings.

    Combines cloud-safe Yahoo Finance (`calendar`) with live NSE corporate-action
    and board-meeting feeds when reachable.
    """
    sym = symbol.upper().replace(".NS", "").strip()
    s_d = start_d or ist_today()
    e_d = s_d + timedelta(days=max(1, cal_dte))
    high_blocks: list[dict] = []
    cautions: list[dict] = []
    upcoming: list[dict] = []
    sources: list[str] = []

    # 1. Yahoo Finance Calendar (Cloud-safe worldwide: Earnings Date & Ex-Dividend Date)
    try:
        import yfinance as yf

        cal = yf.Ticker(f"{sym}.NS").calendar or {}
        sources.append("Yahoo Finance Calendar")
        for ed_raw in cal.get("Earnings Date", []) or []:
            ed = _parse_any_date(ed_raw)
            if not ed:
                continue
            item = {"date": ed.strftime("%Y-%m-%d"), "name": f"{sym} Quarterly Results / Earnings", "impact": "HIGH_BLOCK", "source": "yfinance"}
            if ed >= s_d:
                upcoming.append(item)
            if (s_d - timedelta(days=1)) <= ed <= (e_d + timedelta(days=2)):
                high_blocks.append(item)

        ex_div = _parse_any_date(cal.get("Ex-Dividend Date"))
        if ex_div:
            item = {"date": ex_div.strftime("%Y-%m-%d"), "name": f"{sym} Ex-Dividend Date", "impact": "ELEVATED", "source": "yfinance"}
            if ex_div >= s_d:
                upcoming.append(item)
            if s_d <= ex_div <= (e_d + timedelta(days=1)):
                cautions.append(item)
    except Exception:
        pass

    # 2. NSE Live Board Meetings & Corporate Actions (Split / Bonus / Buyback / Results)
    try:
        import http.cookiejar

        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
        opener.addheaders = [
            ("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"),
            ("Accept", "application/json,text/plain,*/*"),
            ("Accept-Language", "en-US,en;q=0.9"),
        ]
        opener.open("https://www.nseindia.com", timeout=3.5).read()
        ev_raw = opener.open("https://www.nseindia.com/api/event-calendar", timeout=4.0).read().decode("utf-8", "ignore")
        ev_rows = json.loads(ev_raw)
        if isinstance(ev_rows, list):
            sources.append("NSE Board Events")
            for row in ev_rows:
                if str(row.get("symbol", "")).upper() != sym:
                    continue
                ed = _parse_any_date(row.get("date"))
                if not ed:
                    continue
                purp = str(row.get("purpose", "Board Meeting")).strip()
                is_heavy = any(k in purp.lower() for k in ("result", "financial", "bonus", "split", "buyback", "dividend", "merger", "fund"))
                imp = "HIGH_BLOCK" if any(k in purp.lower() for k in ("result", "financial", "bonus", "split", "buyback", "merger")) else "ELEVATED"
                item = {"date": ed.strftime("%Y-%m-%d"), "name": f"{sym} NSE Board: {purp}", "impact": imp, "source": "NSE"}
                if ed >= s_d:
                    upcoming.append(item)
                if s_d <= ed <= (e_d + timedelta(days=2)):
                    (high_blocks if is_heavy and imp == "HIGH_BLOCK" else cautions).append(item)

        ca_raw = opener.open(f"https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol={sym}", timeout=4.0).read().decode("utf-8", "ignore")
        ca_rows = json.loads(ca_raw)
        if isinstance(ca_rows, list):
            sources.append("NSE Corp Actions")
            for row in ca_rows[:12]:
                ed = _parse_any_date(row.get("exDate"))
                if not ed:
                    continue
                subj = str(row.get("subject", "Corporate Action")).strip()
                imp = "HIGH_BLOCK" if any(k in subj.lower() for k in ("bonus", "split", "buyback", "rights", "demerger")) else "ELEVATED"
                item = {"date": ed.strftime("%Y-%m-%d"), "name": f"{sym} Corp Action: {subj}", "impact": imp, "source": "NSE"}
                if ed >= s_d:
                    upcoming.append(item)
                if s_d <= ed <= (e_d + timedelta(days=1)):
                    (high_blocks if imp == "HIGH_BLOCK" else cautions).append(item)
    except Exception:
        pass

    # Deduplicate by (date, name)
    seen = set()
    uniq_up = []
    for x in sorted(upcoming, key=lambda r: r["date"]):
        key = (x["date"], x["name"][:35])
        if key not in seen:
            seen.add(key)
            uniq_up.append(x)

    return {
        "high_blocks": high_blocks,
        "cautions": cautions,
        "upcoming": uniq_up[:5],
        "sources": sources or ["Fallback"],
    }
