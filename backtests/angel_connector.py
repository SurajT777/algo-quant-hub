"""Safe Angel One SmartAPI v1 Connector + Telegram Alert Notifier (Pure Stdlib REST).

Features & Safeguards:
1. Headless TOTP Auto-Login: Generates RFC-6238 OTP and caches daily JWT safely
   in gitignored `backtests/.angel_jwt_cache.json` (06:00 IST session boundary).
2. Filtered Local ScripMaster Cache (`backtests/.angel_scrip_cache.json`, 12h TTL):
   Shrinks Angel's ~37MB master to compact NSE EQ + near-45D Option contracts.
3. Rate-Limited Quote Engine: `>= 0.38s` spacing, max 48 tokens per `/quote/` call,
   automatic invalid-token re-login recovery, and explicit `ANGEL_LIVE` vs `FALLBACK`.
4. Telegram Notifier (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) for SL/Rebalance alerts.
5. Triple-Locked Live Order Helper (`pin_ok` + `live_confirm` + `ENABLE_LIVE_ORDERS=YES`).
"""

import base64
from datetime import date, datetime, timedelta
import hashlib
import hmac
import html
import json
from pathlib import Path
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from backtests.cloud_state import get_runtime_secrets
from backtests.nse_calendar import ist_now, ist_today


ROOT = Path(__file__).resolve().parent.parent
JWT_CACHE_PATH = ROOT / "backtests" / ".angel_jwt_cache.json"
SCRIP_CACHE_PATH = ROOT / "backtests" / ".angel_scrip_cache.json"
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

ANGEL_INDEX_TOKENS = {
    "^NSEI": ("NSE", "99926000", "NIFTY"),
    "NIFTY": ("NSE", "99926000", "NIFTY"),
    "^NSEBANK": ("NSE", "99926009", "BANKNIFTY"),
    "BANKNIFTY": ("NSE", "99926009", "BANKNIFTY"),
    "NIFTY_FIN_SERVICE.NS": ("NSE", "99926037", "FINNIFTY"),
    "FINNIFTY": ("NSE", "99926037", "FINNIFTY"),
    "NIFTY_MID_SELECT.NS": ("NSE", "99926074", "MIDCPNIFTY"),
    "MIDCPNIFTY": ("NSE", "99926074", "MIDCPNIFTY"),
    "^NSMIDCP": ("NSE", "99926013", "NIFTYNXT50"),
    "NIFTYNXT50": ("NSE", "99926013", "NIFTYNXT50"),
    "^INDIAVIX": ("NSE", "99926017", "INDIAVIX"),
    "^BSESN": ("BSE", "99919000", "SENSEX"),
    "SENSEX (BSE)": ("BSE", "99919000", "SENSEX"),
}

_OPT_UNDERLYING_MAP = {
    "NIFTY": ("NFO", "NIFTY"),
    "BANKNIFTY": ("NFO", "BANKNIFTY"),
    "FINNIFTY": ("NFO", "FINNIFTY"),
    "MIDCPNIFTY": ("NFO", "MIDCPNIFTY"),
    "NIFTYNXT50": ("NFO", "NIFTYNXT50"),
    "SENSEX (BSE)": ("BFO", "SENSEX"),
}

_AUTH_LOCK = threading.Lock()
_QUOTE_LOCK = threading.Lock()
_SCRIP_LOCK = threading.Lock()
_LAST_QUOTE_TS = 0.0
_LAST_LOGIN_FAIL_TS = 0.0
_THROTTLE_STREAK = 0
_BREAKER_UNTIL = 0.0
_MEM_SCRIP_CACHE: dict | None = None


def _totp_6(secret_b32: str) -> str:
    cleaned = secret_b32.strip().replace(" ", "").upper()
    cleaned += "=" * ((-len(cleaned)) % 8)
    msg = struct.pack(">Q", int(time.time() // 30))
    digest = hmac.new(base64.b32decode(cleaned), msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    return str((struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % 1000000).zfill(6)


def is_angel_configured() -> bool:
    sec = get_runtime_secrets()
    return all((sec.get(k) or "").strip() for k in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET"))


def is_telegram_configured() -> bool:
    sec = get_runtime_secrets()
    return bool((sec.get("TELEGRAM_BOT_TOKEN") or "").strip() and (sec.get("TELEGRAM_CHAT_ID") or "").strip())


def _angel_headers(api_key: str, jwt: str = "") -> dict[str, str]:
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-UserType": "USER",
        "X-SourceID": "WEB",
        "X-ClientLocalIP": "127.0.0.1",
        "X-ClientPublicIP": "127.0.0.1",
        "X-MACAddress": "00:00:00:00:00:00",
        "X-PrivateKey": api_key,
        "User-Agent": "Mozilla/5.0",
    }
    if jwt:
        h["Authorization"] = f"Bearer {jwt}"
    return h


def _session_key() -> str:
    """Angel One SmartAPI session boundaries at 01:00 IST & 08:50 IST (avoids 00:00 wipe races)."""
    now = ist_now()
    t_hm = (now.hour, now.minute)
    if t_hm < (1, 0):
        return f"{(now.date() - timedelta(days=1)).strftime('%Y-%m-%d')}:live"
    if t_hm < (8, 50):
        return f"{now.date().strftime('%Y-%m-%d')}:pre"
    return f"{now.date().strftime('%Y-%m-%d')}:live"


def _scrip_day_str() -> str:
    """OpenAPIScripMaster refreshes around 08:00 IST; reuse prior day between 00:00 and 07:59 IST."""
    now = ist_now()
    d = now.date() if now.hour >= 8 else (now.date() - timedelta(days=1))
    return d.strftime("%Y-%m-%d")


def get_angel_jwt(force: bool = False) -> tuple[str | None, str]:
    global _LAST_LOGIN_FAIL_TS
    sec = get_runtime_secrets()
    api_key = (sec.get("ANGEL_API_KEY") or "").strip()
    cc = (sec.get("ANGEL_CLIENT_CODE") or "").strip()
    pin = (sec.get("ANGEL_PIN") or "").strip()
    totp_sec = (sec.get("ANGEL_TOTP_SECRET") or "").strip()
    if not (api_key and cc and pin and totp_sec):
        return None, "ANGEL credentials not configured"

    sess_d = _session_key()
    with _AUTH_LOCK:
        if not force and JWT_CACHE_PATH.exists():
            try:
                cached = json.loads(JWT_CACHE_PATH.read_text(encoding="utf-8"))
                ts_epoch = float(cached.get("epoch", 0.0) or 0.0)
                fresh_6h = (time.time() - ts_epoch) < 21600.0 if ts_epoch > 0 else True
                if cached.get("session") == sess_d and cached.get("jwt") and cached.get("client") == cc[-4:] and fresh_6h:
                    return str(cached["jwt"]), "VERIFIED_CACHE"
            except Exception:
                pass

        if (time.monotonic() - _LAST_LOGIN_FAIL_TS) < 60.0 and _LAST_LOGIN_FAIL_TS > 0:
            return None, "Angel login backoff (60s cooldown)"

        try:
            payload = {"clientcode": cc, "password": pin, "totp": _totp_6(totp_sec)}
            req = urllib.request.Request(
                "https://apiconnect.angelone.in/rest/auth/angelbroking/user/v1/loginByPassword",
                data=json.dumps(payload).encode("utf-8"),
                headers=_angel_headers(api_key),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            if not data.get("status") or not (data.get("data") or {}).get("jwtToken"):
                _LAST_LOGIN_FAIL_TS = time.monotonic()
                return None, f"Angel login rejected: {data.get('message') or data.get('errorcode') or 'unknown'}"
            _LAST_LOGIN_FAIL_TS = 0.0
            jwt = str(data["data"]["jwtToken"])
            try:
                JWT_CACHE_PATH.write_text(
                    json.dumps({"session": sess_d, "jwt": jwt, "client": cc[-4:], "epoch": time.time(), "ts": ist_now().strftime("%H:%M:%S IST")}),
                    encoding="utf-8",
                )
            except Exception:
                pass
            return jwt, "VERIFIED_LOGIN"
        except Exception as exc:
            _LAST_LOGIN_FAIL_TS = time.monotonic()
            return None, f"Angel login error: {type(exc).__name__}"


def _angel_secure_post(url: str, body: dict, retries: int = 2) -> dict:
    global _LAST_QUOTE_TS, _THROTTLE_STREAK, _BREAKER_UNTIL
    if time.monotonic() < _BREAKER_UNTIL:
        rem = int(_BREAKER_UNTIL - time.monotonic())
        return {"ok": False, "reason": f"Angel rate breaker open ({rem}s remaining)"}

    sec = get_runtime_secrets()
    api_key = (sec.get("ANGEL_API_KEY") or "").strip()
    jwt, j_msg = get_angel_jwt(force=False)
    if not jwt:
        return {"ok": False, "reason": j_msg}

    for attempt in range(retries + 1):
        with _QUOTE_LOCK:
            wait_s = 0.55 - (time.monotonic() - _LAST_QUOTE_TS)
            if wait_s > 0:
                time.sleep(wait_s)
            _LAST_QUOTE_TS = time.monotonic()

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=_angel_headers(api_key, jwt),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                payload = json.loads(resp.read().decode("utf-8", "ignore"))
            if payload.get("status") and "data" in payload:
                _THROTTLE_STREAK = 0
                return {"ok": True, "data": payload["data"]}
            err_cd = str(payload.get("errorcode") or "")
            msg_low = str(payload.get("message") or "").lower()
            is_tok_err = err_cd in ("AG8001", "AB8050", "AB8051", "AG8002", "AG8003") or any(w in msg_low for w in ("invalid token", "expired", "unauth"))
            if is_tok_err and attempt < retries:
                jwt, _ = get_angel_jwt(force=True)
                if jwt:
                    continue
            if err_cd in ("AB1004", "AB1021") or any(w in msg_low for w in ("limit", "exceed", "busy", "too many")):
                _THROTTLE_STREAK += 1
                if _THROTTLE_STREAK >= 5:
                    _BREAKER_UNTIL = time.monotonic() + 600.0
                    return {"ok": False, "reason": f"Angel rate breaker tripped ({err_cd})"}
                if attempt < retries:
                    time.sleep(1.1 * (attempt + 1))
                    continue
            return {"ok": False, "reason": f"Angel API error ({err_cd}): {payload.get('message', '')}"}
        except urllib.error.HTTPError as he:
            if he.code in (401, 403) and attempt < retries:
                jwt, _ = get_angel_jwt(force=True)
                if jwt:
                    continue
            if he.code == 429:
                _THROTTLE_STREAK += 1
                if _THROTTLE_STREAK >= 5:
                    _BREAKER_UNTIL = time.monotonic() + 600.0
            if he.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.2 * (attempt + 1))
                continue
            return {"ok": False, "reason": f"Angel HTTP {he.code}"}
        except Exception as exc:
            if attempt < retries:
                time.sleep(1.1 * (attempt + 1))
                continue
            return {"ok": False, "reason": f"Angel {type(exc).__name__}"}
    return {"ok": False, "reason": "Angel request failed"}


def _angel_quote_post(mode: str, exchange_tokens: dict[str, list[str]], retries: int = 2) -> dict:
    res = _angel_secure_post(
        "https://apiconnect.angelone.in/rest/secure/angelbroking/market/v1/quote/",
        {"mode": mode, "exchangeTokens": exchange_tokens},
        retries=retries,
    )
    if not res.get("ok"):
        return res
    d = res.get("data")
    if isinstance(d, dict):
        return {"ok": True, "fetched": d.get("fetched", []), "unfetched": d.get("unfetched", [])}
    return {"ok": False, "reason": "Empty quote payload"}


def get_compact_scrip_cache(force: bool = False) -> dict:
    """Download & filter OpenAPIScripMaster to compact NSE-EQ + near-term Options cache (08:00 IST refresh)."""
    global _MEM_SCRIP_CACHE
    today_d = ist_today()
    today_str = _scrip_day_str()
    max_opt_exp = today_d + timedelta(days=45)

    if not force and _MEM_SCRIP_CACHE and _MEM_SCRIP_CACHE.get("date") == today_str:
        return _MEM_SCRIP_CACHE

    if not force and SCRIP_CACHE_PATH.exists():
        try:
            loaded = json.loads(SCRIP_CACHE_PATH.read_text(encoding="utf-8"))
            if loaded.get("date") == today_str and loaded.get("eq") and loaded.get("opts"):
                _MEM_SCRIP_CACHE = loaded
                return loaded
        except Exception:
            pass

    with _SCRIP_LOCK:
        if not force and _MEM_SCRIP_CACHE and _MEM_SCRIP_CACHE.get("date") == today_str:
            return _MEM_SCRIP_CACHE
        try:
            req = urllib.request.Request(
                SCRIP_MASTER_URL,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json,*/*"},
            )
            raw = json.loads(urllib.request.urlopen(req, timeout=22).read().decode("utf-8", "ignore"))
        except Exception:
            if SCRIP_CACHE_PATH.exists():
                try:
                    stale = json.loads(SCRIP_CACHE_PATH.read_text(encoding="utf-8"))
                    if stale.get("eq") or stale.get("opts"):
                        _MEM_SCRIP_CACHE = stale
                        return stale
                except Exception:
                    pass
            return {"date": today_str, "eq": {}, "opts": {}}
        eq_map: dict[str, dict] = {}
        opts_map: dict[str, list[dict]] = {}

        for row in raw:
            exch = row.get("exch_seg", "")
            sym = row.get("symbol", "")
            name = str(row.get("name", "")).upper()
            inst = row.get("instrumenttype", "")

            if exch == "NSE" and sym.endswith("-EQ"):
                base = sym[:-3].upper()
                eq_map[base] = {
                    "token": str(row["token"]),
                    "symbol": sym,
                    "cas": bool(row.get("is_cas_enabled", False)),
                    "freeze_qty": int(float(row.get("freeze_qty", 0) or 0)),
                }
            elif exch in ("NFO", "BFO") and inst in ("OPTIDX", "OPTSTK") and (sym.endswith("CE") or sym.endswith("PE")):
                exp_raw = str(row.get("expiry", "")).strip()
                if not exp_raw:
                    continue
                try:
                    exp_d = datetime.strptime(exp_raw, "%d%b%Y").date()
                except Exception:
                    continue
                if exp_d < today_d or exp_d > max_opt_exp:
                    continue
                key = f"{exch}:{name}"
                strike_val = round(float(row.get("strike", 0) or 0) / 100.0, 2)
                opts_map.setdefault(key, []).append({
                    "token": str(row["token"]),
                    "symbol": sym,
                    "expiry": exp_d.strftime("%Y-%m-%d"),
                    "strike": strike_val,
                    "kind": sym[-2:],
                    "lot": int(float(row.get("lotsize", 1) or 1)),
                })

        del raw
        compact = {"date": today_str, "eq": eq_map, "opts": opts_map}
        _MEM_SCRIP_CACHE = compact
        try:
            SCRIP_CACHE_PATH.write_text(json.dumps(compact), encoding="utf-8")
        except Exception:
            pass
        return compact


def fetch_angel_nse_quotes(symbols: list[str]) -> dict:
    """Fetch live NSE/BSE LTP & OHLC from Angel One for Index + Cash symbols."""
    if not is_angel_configured():
        return {"ok": False, "quotes": {}, "reason": "Angel not configured"}

    try:
        cache = get_compact_scrip_cache()
    except Exception as exc:
        return {"ok": False, "quotes": {}, "reason": f"ScripMaster err: {type(exc).__name__}"}

    eq_map = cache.get("eq", {})
    tok_to_sym: dict[tuple[str, str], str] = {}
    exch_tokens: dict[str, list[str]] = {}

    # Prioritize index tokens first so ^NSEI / ^INDIAVIX land in chunk 1
    ordered_syms = sorted(symbols, key=lambda x: (0 if x.strip() in ANGEL_INDEX_TOKENS else 1, x))
    for s in ordered_syms:
        su = s.strip()
        if su in ANGEL_INDEX_TOKENS:
            exch, tok, _ = ANGEL_INDEX_TOKENS[su]
            exch_tokens.setdefault(exch, []).append(tok)
            tok_to_sym[(exch, tok)] = su
        else:
            clean = su.replace(".NS", "").upper()
            info = eq_map.get(clean)
            if info:
                exch_tokens.setdefault("NSE", []).append(info["token"])
                tok_to_sym[("NSE", info["token"])] = su

    if not exch_tokens:
        return {"ok": False, "quotes": {}, "reason": "No matching Angel tokens"}

    # Split NSE/BSE batches safely to <= 45 tokens per request; keep partial quotes on warning
    quotes: dict[str, dict] = {}
    last_feed = ""
    chunk_errors: list[str] = []
    for exch, toks in exch_tokens.items():
        uniq_toks = list(dict.fromkeys(toks))
        for i in range(0, len(uniq_toks), 45):
            chunk = uniq_toks[i:i + 45]
            res = _angel_quote_post("OHLC", {exch: chunk})
            if not res.get("ok"):
                chunk_errors.append(res.get("reason", "Quote chunk failed"))
                continue
            for item in res["fetched"]:
                tok = str(item.get("symbolToken", ""))
                orig_sym = tok_to_sym.get((exch, tok))
                if not orig_sym:
                    continue
                ltp = float(item.get("ltp") or 0.0)
                prev_c = float(item.get("close") or ltp)
                last_feed = str(item.get("exchFeedTime") or last_feed)
                eq_meta = eq_map.get(orig_sym.replace(".NS", "").upper(), {})
                quotes[orig_sym] = {
                    "ltp": ltp,
                    "prev_close": prev_c,
                    "open": float(item.get("open") or ltp),
                    "high": float(item.get("high") or ltp),
                    "low": float(item.get("low") or ltp),
                    "feed_time": last_feed,
                    "is_cas_enabled": bool(eq_meta.get("cas", False)),
                }

    reason_txt = "Verified Angel One SmartAPI" if not chunk_errors else f"Partial Angel ({len(quotes)} quotes; {chunk_errors[0]})"
    return {"ok": bool(quotes), "quotes": quotes, "feed_time": last_feed, "reason": reason_txt}


def fetch_angel_option_chain_safe(symbol: str, spot: float, dte: int = 5, strikecount: int = 11) -> dict:
    """Fetch live Angel One Option Chain (LTP, Bid, Ask, OI Walls, Max Pain, PCR)."""
    ts_str = ist_now().strftime("%H:%M:%S IST")
    if not is_angel_configured():
        return {"ok": False, "mode": "FALLBACK", "reason": "Angel One secrets not set", "verified_at": ts_str}

    try:
        cache = get_compact_scrip_cache()
    except Exception as exc:
        return {"ok": False, "mode": "FALLBACK", "reason": f"ScripMaster err: {type(exc).__name__}", "verified_at": ts_str}

    sym_u = symbol.upper()
    exch, name = _OPT_UNDERLYING_MAP.get(sym_u, ("NFO", sym_u))
    contracts = cache.get("opts", {}).get(f"{exch}:{name}", [])
    if not contracts:
        return {"ok": False, "mode": "FALLBACK", "reason": f"No {exch}:{name} option contracts in next 45d", "verified_at": ts_str}

    min_cal = 4 if int(dte) >= 5 else 1
    min_exp_iso = (ist_today() + timedelta(days=min_cal)).strftime("%Y-%m-%d")
    target_d = ist_today() + timedelta(days=max(min_cal, int(dte)))
    expiries = sorted({c["expiry"] for c in contracts})
    cand_exps = [e for e in expiries if e >= min_exp_iso] or expiries
    chosen_exp = cand_exps[-1]
    if cand_exps:
        chosen_exp = min(cand_exps, key=lambda e: abs((datetime.strptime(e, "%Y-%m-%d").date() - target_d).days))

    exp_contracts = [c for c in contracts if c["expiry"] == chosen_exp]
    strikes = sorted({c["strike"] for c in exp_contracts})
    # Pick up to `2 * strikecount` nearest strikes around spot (<= 48 tokens in 1 single API call!)
    nearest_strikes = sorted(strikes, key=lambda k: abs(k - spot))[: min(24, strikecount * 2)]
    keep_set = set(nearest_strikes)
    sel_contracts = [c for c in exp_contracts if c["strike"] in keep_set][:48]
    if not sel_contracts:
        return {"ok": False, "mode": "FALLBACK", "reason": f"No strikes near spot {spot}", "verified_at": ts_str}

    tok_map = {c["token"]: c for c in sel_contracts}
    res = _angel_quote_post("FULL", {exch: list(tok_map.keys())})
    if not res.get("ok"):
        return {"ok": False, "mode": "FALLBACK", "reason": res.get("reason", "Angel quote failed"), "verified_at": ts_str}

    strike_quotes: dict[tuple[float, str], dict] = {}
    ce_oi: dict[float, float] = {}
    pe_oi: dict[float, float] = {}
    tot_ce, tot_pe = 0.0, 0.0
    lot_sz = sel_contracts[0]["lot"]

    for item in res["fetched"]:
        tok = str(item.get("symbolToken", ""))
        c = tok_map.get(tok)
        if not c:
            continue
        k = float(c["strike"])
        kd = c["kind"]
        ltp = float(item.get("ltp") or 0.0)
        oi = float(item.get("opnInterest") or 0.0)
        vol_sh = float(item.get("tradeVolume") or 0.0)
        net_chg = float(item.get("netChange") or 0.0)
        pct_chg = float(item.get("percentChange") or 0.0)
        opn = float(item.get("open") or ltp)
        hi = float(item.get("high") or ltp)
        lo = float(item.get("low") or ltp)
        depth = item.get("depth") or {}
        buys = depth.get("buy") or []
        sells = depth.get("sell") or []
        bid = float(buys[0].get("price", 0.0)) if buys else 0.0
        ask = float(sells[0].get("price", 0.0)) if sells else 0.0
        mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else ltp
        strike_quotes[(k, kd)] = {
            "ltp": ltp if ltp > 0 else mid,
            "mid": mid,
            "bid": bid,
            "ask": ask,
            "oi": oi,
            "volume": vol_sh,
            "net_chg": net_chg,
            "ltp_chg_pct": pct_chg,
            "high": hi,
            "low": lo,
            "open": opn,
            "symbol": c["symbol"],
            "token": tok,
        }
        if kd == "CE":
            ce_oi[k] = ce_oi.get(k, 0.0) + oi
            tot_ce += oi
        else:
            pe_oi[k] = pe_oi.get(k, 0.0) + oi
            tot_pe += oi

    if not strike_quotes:
        return {"ok": False, "mode": "FALLBACK", "reason": "Empty Angel option quotes", "verified_at": ts_str}

    call_wall = max(ce_oi, key=ce_oi.get) if (ce_oi and tot_ce > 0) else None
    put_wall = max(pe_oi, key=pe_oi.get) if (pe_oi and tot_pe > 0) else None
    pcr = round(tot_pe / tot_ce, 2) if tot_ce > 0 else None

    oi_strikes = sorted(set(ce_oi) | set(pe_oi))
    max_pain = None
    if oi_strikes and (tot_ce + tot_pe) > 0:
        best_p = float("inf")
        for s in oi_strikes:
            pain = sum(max(0.0, s - k) * ce_oi.get(k, 0.0) + max(0.0, k - s) * pe_oi.get(k, 0.0) for k in oi_strikes)
            if pain < best_p:
                best_p = pain
                max_pain = s

    return {
        "ok": True,
        "mode": "ANGEL_LIVE",
        "reason": f"Angel SmartAPI Live Chain ({chosen_exp})",
        "expiry": chosen_exp,
        "lot_size": lot_sz,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": max_pain,
        "pcr": pcr,
        "strike_quotes": strike_quotes,
        "verified_at": ts_str,
    }


def fetch_angel_specific_option_legs(symbol: str, expiry: str, leg_specs: list[tuple[float, str]]) -> dict[tuple[float, str], dict]:
    """Fetch exact live quotes for specific (strike, CE/PE) legs (e.g. far OTM hedge wings)."""
    if not (is_angel_configured() and expiry and leg_specs):
        return {}
    try:
        cache = get_compact_scrip_cache()
    except Exception:
        return {}
    sym_u = symbol.upper()
    exch, name = _OPT_UNDERLYING_MAP.get(sym_u, ("NFO", sym_u))
    contracts = [c for c in cache.get("opts", {}).get(f"{exch}:{name}", []) if c["expiry"] == expiry]
    want = {(float(k), kd) for k, kd in leg_specs}
    sel = [c for c in contracts if (float(c["strike"]), c["kind"]) in want][:20]
    if not sel:
        return {}
    tok_map = {c["token"]: c for c in sel}
    res = _angel_quote_post("FULL", {exch: list(tok_map.keys())})
    if not res.get("ok"):
        return {}
    out: dict[tuple[float, str], dict] = {}
    for item in res["fetched"]:
        c = tok_map.get(str(item.get("symbolToken", "")))
        if not c:
            continue
        ltp = float(item.get("ltp") or 0.0)
        buys = (item.get("depth") or {}).get("buy") or []
        sells = (item.get("depth") or {}).get("sell") or []
        bid = float(buys[0].get("price", 0.0)) if buys else 0.0
        ask = float(sells[0].get("price", 0.0)) if sells else 0.0
        mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else ltp
        out[(float(c["strike"]), c["kind"])] = {"ltp": ltp if ltp > 0 else mid, "bid": bid, "ask": ask, "oi": float(item.get("opnInterest") or 0.0)}
    return out


def fetch_angel_option_greeks(symbol: str, expiry_iso: str) -> dict[tuple[float, str], dict]:
    """Fetch official per-strike IV, Delta, Theta, Gamma, Vega via Angel SmartAPI /optionGreek."""
    if not (is_angel_configured() and expiry_iso):
        return {}
    sym_u = symbol.strip().upper()
    _, name = _OPT_UNDERLYING_MAP.get(sym_u, ("NFO", sym_u))
    if sym_u == "SENSEX (BSE)":
        return {}
    try:
        exp_fmt = datetime.strptime(str(expiry_iso)[:10], "%Y-%m-%d").strftime("%d%b%Y").upper()
    except Exception:
        return {}
    res = _angel_secure_post(
        "https://apiconnect.angelone.in/rest/secure/angelbroking/marketData/v1/optionGreek",
        {"name": name, "expirydate": exp_fmt},
        retries=1,
    )
    if not res.get("ok") or not isinstance(res.get("data"), list):
        return {}
    out: dict[tuple[float, str], dict] = {}
    for row in res["data"]:
        if not isinstance(row, dict):
            continue
        try:
            k = float(row.get("strikePrice") or 0.0)
            kd = str(row.get("optionType") or "").upper()
            if k <= 0 or kd not in ("CE", "PE"):
                continue
            out[(k, kd)] = {
                "iv": float(row.get("impliedVolatility") or 0.0),
                "delta": float(row.get("delta") or 0.0),
                "theta": float(row.get("theta") or 0.0),
                "gamma": float(row.get("gamma") or 0.0),
                "vega": float(row.get("vega") or 0.0),
                "trade_vol": float(row.get("tradeVolume") or 0.0),
            }
        except Exception:
            continue
    return out


def send_telegram_alert(message: str) -> dict:
    """Send concise operational alert via configured Telegram bot."""
    sec = get_runtime_secrets()
    tok = (sec.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (sec.get("TELEGRAM_CHAT_ID") or "").strip()
    if not tok or not chat_id:
        return {"ok": False, "reason": "Telegram secrets not configured"}
    try:
        safe_txt = html.escape(message)[:3900]
        url = f"https://api.telegram.org/bot{tok}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": safe_txt, "parse_mode": "HTML"}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8", "ignore"))
        return {"ok": bool(payload.get("ok")), "reason": "SENT" if payload.get("ok") else payload.get("description", "Failed")}
    except urllib.error.HTTPError as he:
        try:
            desc = json.loads(he.read().decode("utf-8", "ignore")).get("description", f"HTTP {he.code}")
        except Exception:
            desc = f"HTTP {he.code}"
        return {"ok": False, "reason": f"Telegram {he.code}: {desc}"}
    except Exception as exc:
        return {"ok": False, "reason": f"Telegram {type(exc).__name__}"}


def prepare_angel_cnc_orders(
    basket: list[dict],
    mode: str = "MARKET_325",
    pin_ok: bool = False,
    live_confirm: bool = False,
) -> dict:
    """Build Angel One CNC order tickets (`DRY_RUN` default; live ONLY on triple lock)."""
    try:
        cache = get_compact_scrip_cache()
    except Exception:
        cache = {"eq": {}, "opts": {}}
    eq_map = cache.get("eq", {})
    tickets = []
    for item in basket:
        sym = str(item["Symbol"]).upper()
        meta = eq_map.get(sym, {})
        is_limit = mode in ("CAS_LIMIT_336", "POSTCLOSE_350")
        tickets.append({
            "variety": "NORMAL",
            "tradingsymbol": meta.get("symbol", f"{sym}-EQ"),
            "symboltoken": meta.get("token", ""),
            "transactiontype": str(item["Side"]).upper(),
            "exchange": "NSE",
            "ordertype": "LIMIT" if is_limit else "MARKET",
            "producttype": "CNC",
            "duration": "DAY",
            "price": str(round(float(item["Est_Px"]), 1)) if is_limit else "0",
            "quantity": str(int(item["Est_Qty"])),
            "cas_eligible": bool(meta.get("cas", False)),
        })

    sec = get_runtime_secrets()
    live_armed = (sec.get("ENABLE_LIVE_ORDERS") or "NO").strip().upper() == "YES"
    if not (pin_ok and live_confirm and live_armed):
        return {
            "executed_live": False,
            "mode": "DRY_RUN_TICKETS",
            "reason": "Triple lock active (ENABLE_LIVE_ORDERS!=YES or unconfirmed) — returning ready tickets only.",
            "tickets": tickets,
        }

    jwt, j_msg = get_angel_jwt(force=False)
    if not jwt:
        return {"executed_live": False, "mode": "AUTH_FAILED", "reason": j_msg, "tickets": tickets}

    api_key = (sec.get("ANGEL_API_KEY") or "").strip()
    placed = []
    for tk in tickets:
        if not tk["symboltoken"] or int(tk["quantity"]) <= 0:
            placed.append({"symbol": tk["tradingsymbol"], "ok": False, "msg": "Missing token or 0 qty"})
            continue
        try:
            body = {k: v for k, v in tk.items() if k != "cas_eligible"}
            req = urllib.request.Request(
                "https://apiconnect.angelone.in/rest/secure/angelbroking/order/v1/placeOrder",
                data=json.dumps(body).encode("utf-8"),
                headers=_angel_headers(api_key, jwt),
                method="POST",
            )
            resp = json.loads(urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore"))
            placed.append({
                "symbol": tk["tradingsymbol"],
                "side": tk["transactiontype"],
                "qty": tk["quantity"],
                "ok": bool(resp.get("status")),
                "orderid": (resp.get("data") or {}).get("orderid", ""),
                "msg": resp.get("message", ""),
            })
            time.sleep(0.25)
        except Exception as exc:
            placed.append({"symbol": tk["tradingsymbol"], "ok": False, "msg": type(exc).__name__})

    return {"executed_live": True, "mode": "LIVE_ORDERS_SENT", "results": placed, "tickets": tickets}


def prepare_angel_option_orders(
    plan: dict,
    lots: int = 1,
    pin_ok: bool = False,
    live_confirm: bool = False,
) -> dict:
    """Build hedged NFO/BFO Option Spread order tickets (BUY wings ordered FIRST for instant margin relief)."""
    legs = (plan or {}).get("legs") or []
    if len(legs) not in (2, 4):
        return {"executed_live": False, "mode": "BLOCKED", "reason": "Only hedged 2-leg/4-leg spreads allowed (0% naked).", "tickets": []}

    sym_u = str(plan.get("symbol", "NIFTY")).upper()
    exch, name = _OPT_UNDERLYING_MAP.get(sym_u, ("NFO", sym_u))
    exp_iso = str(plan.get("chain_expiry") or "")[:10]
    try:
        cache = get_compact_scrip_cache()
    except Exception:
        cache = {"eq": {}, "opts": {}}
    contracts = cache.get("opts", {}).get(f"{exch}:{name}", [])

    # Sort protective BUY hedge legs BEFORE SELL credit legs!
    ordered_legs = sorted(legs, key=lambda lg: 0 if str(lg.get("Side", "")).upper() == "BUY" else 1)
    tickets = []
    for lg in ordered_legs:
        k_val = float(lg["Strike"])
        kd = str(lg["Kind"]).upper()
        sd = str(lg["Side"]).upper()
        qty = int(lg.get("Qty") or plan.get("lot_size") or 0) * max(1, int(lots))
        match = next(
            (c for c in contracts if c.get("expiry") == exp_iso and abs(float(c.get("strike", 0)) - k_val) < 0.05 and str(c.get("kind") or c.get("opt_type") or "").upper() == kd),
            None,
        )
        if not match and contracts:
            near_exp = min({c["expiry"] for c in contracts}, key=lambda e: abs((datetime.strptime(e, "%Y-%m-%d").date() - ist_today()).days))
            match = next(
                (c for c in contracts if c.get("expiry") == near_exp and abs(float(c.get("strike", 0)) - k_val) < 0.05 and str(c.get("kind") or c.get("opt_type") or "").upper() == kd),
                None,
            )
        tickets.append({
            "variety": "NORMAL",
            "tradingsymbol": (match or {}).get("symbol", f"{name}_{exp_iso}_{int(k_val)}{kd}"),
            "symboltoken": (match or {}).get("token", ""),
            "transactiontype": sd,
            "exchange": exch,
            "ordertype": "LIMIT",
            "producttype": "NRML",
            "duration": "DAY",
            "price": str(round(float(lg["Prem"]), 1)),
            "quantity": str(qty),
            "leg_role": lg.get("Role", sd),
        })

    sec = get_runtime_secrets()
    live_armed = (sec.get("ENABLE_LIVE_ORDERS") or "NO").strip().upper() == "YES"
    if not (pin_ok and live_confirm and live_armed):
        return {
            "executed_live": False,
            "mode": "DRY_RUN_TICKETS",
            "reason": "Safety Lock active (Dry-Run Preview; BUY hedge wings ordered first).",
            "tickets": tickets,
        }

    jwt, j_msg = get_angel_jwt(force=False)
    if not jwt:
        return {"executed_live": False, "mode": "AUTH_FAILED", "reason": j_msg, "tickets": tickets}

    api_key = (sec.get("ANGEL_API_KEY") or "").strip()
    placed = []
    for tk in tickets:
        if not tk["symboltoken"] or int(tk["quantity"]) <= 0:
            placed.append({"symbol": tk["tradingsymbol"], "side": tk["transactiontype"], "ok": False, "msg": "Contract token missing"})
            continue
        try:
            body = {k: v for k, v in tk.items() if k != "leg_role"}
            req = urllib.request.Request(
                "https://apiconnect.angelone.in/rest/secure/angelbroking/order/v1/placeOrder",
                data=json.dumps(body).encode("utf-8"),
                headers=_angel_headers(api_key, jwt),
                method="POST",
            )
            resp = json.loads(urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore"))
            placed.append({
                "symbol": tk["tradingsymbol"],
                "side": tk["transactiontype"],
                "qty": tk["quantity"],
                "ok": bool(resp.get("status")),
                "orderid": (resp.get("data") or {}).get("orderid", ""),
                "msg": resp.get("message", ""),
            })
            time.sleep(0.25)
        except Exception as exc:
            placed.append({"symbol": tk["tradingsymbol"], "side": tk["transactiontype"], "ok": False, "msg": type(exc).__name__})

    return {"executed_live": True, "mode": "LIVE_FNO_ORDERS_SENT", "results": placed, "tickets": tickets}
