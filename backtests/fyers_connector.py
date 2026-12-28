"""Safe FYERS API v3 Connector for Options Desk & Expired Historical Backtests.

Protections built in:
1. Sliding-window throttle: max 3 req/sec, 38 req/min (below FYERS 50/min block
   threshold), and 4,500 req/day persistent cap (`backtests/.fyers_quota_state.json`).
2. Timeout & silent-failure verifier: explicit 8s timeout, HTTP 429 Retry-After
   backoff, 401/-16 expired-token detection, and non-empty payload validation.
3. Automatic transparent fallback: never hides stale or timed-out responses;
   returns exact `feed_status` + `fallback_reason` for the UI verifier badge.
4. Built-in RFC-6238 TOTP generator (`generate_totp`) for headless daily refresh.

Note: Stocks (Cash FPI 150) uses free yfinance (0 FYERS quota). 100% of FYERS
quota is reserved exclusively for Options.
"""

import base64
from collections import deque
from datetime import date, datetime
import hashlib
import hmac
import json
import os
from pathlib import Path
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
QUOTA_STATE_PATH = ROOT / "backtests" / ".fyers_quota_state.json"

FYERS_UNDERLYING_MAP = {
    "NIFTY": "NSE:NIFTY50-INDEX",
    "BANKNIFTY": "NSE:NIFTYBANK-INDEX",
    "FINNIFTY": "NSE:FINNIFTY-INDEX",
    "MIDCPNIFTY": "NSE:MIDCPNIFTY-INDEX",
    "NIFTYNXT50": "NSE:NIFTYNXT50-INDEX",
    "SENSEX (BSE)": "BSE:SENSEX-INDEX",
}


def load_local_env() -> dict[str, str]:
    """Read local `.env` cleanly without mutating global repo state."""
    env = dict(os.environ)
    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


def generate_totp(secret_b32: str, interval: int = 30, digits: int = 6) -> str:
    """RFC 6238 TOTP generator using Python stdlib (matches FYERS TOTP setup)."""
    cleaned = secret_b32.strip().replace(" ", "").upper()
    pad = (-len(cleaned)) % 8
    key = base64.b32decode(cleaned + ("=" * pad))
    counter = int(time.time() // interval)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF
    return str(code % (10 ** digits)).zfill(digits)


class FyersRateLimiter:
    """Thread-safe sliding-window rate limiter (<= 3/sec, <= 38/min, <= 4500/day)."""

    def __init__(self, max_per_sec: int = 3, max_per_min: int = 38, max_per_day: int = 4500) -> None:
        self.max_per_sec = max_per_sec
        self.max_per_min = max_per_min
        self.max_per_day = max_per_day
        self._lock = threading.Lock()
        self._sec_ts: deque[float] = deque()
        self._min_ts: deque[float] = deque()

    def _load_daily_count(self) -> int:
        today = date.today().strftime("%Y-%m-%d")
        if QUOTA_STATE_PATH.exists():
            try:
                st = json.loads(QUOTA_STATE_PATH.read_text(encoding="utf-8"))
                if st.get("date") == today:
                    return int(st.get("count", 0))
            except Exception:
                pass
        return 0

    def _save_daily_count(self, count: int) -> None:
        today = date.today().strftime("%Y-%m-%d")
        try:
            QUOTA_STATE_PATH.write_text(
                json.dumps({"date": today, "count": count, "updated_ist": datetime.now().strftime("%H:%M:%S")}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def quota_snapshot(self) -> dict[str, int]:
        used = self._load_daily_count()
        return {"used_today": used, "daily_cap": self.max_per_day, "rpm_cap": self.max_per_min}

    def acquire(self) -> tuple[bool, str]:
        with self._lock:
            used = self._load_daily_count()
            if used >= self.max_per_day:
                return False, f"Daily safety quota reached ({used}/{self.max_per_day}) — protected against 5,000 limit"

            now = time.monotonic()
            while self._sec_ts and now - self._sec_ts[0] >= 1.0:
                self._sec_ts.popleft()
            while self._min_ts and now - self._min_ts[0] >= 60.0:
                self._min_ts.popleft()

            sleep_for = 0.0
            if len(self._sec_ts) >= self.max_per_sec:
                sleep_for = max(sleep_for, 1.02 - (now - self._sec_ts[0]))
            if len(self._min_ts) >= self.max_per_min:
                sleep_for = max(sleep_for, 60.2 - (now - self._min_ts[0]))

            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.monotonic()
                while self._sec_ts and now - self._sec_ts[0] >= 1.0:
                    self._sec_ts.popleft()
                while self._min_ts and now - self._min_ts[0] >= 60.0:
                    self._min_ts.popleft()

            self._sec_ts.append(now)
            self._min_ts.append(now)
            self._save_daily_count(used + 1)
            return True, "OK"


LIMITER = FyersRateLimiter()


def verify_fyers_payload(payload: dict, expected_key: str = "optionsChain") -> tuple[bool, str]:
    """Catch silent empty/expired/error FYERS responses before trusting any price."""
    if not isinstance(payload, dict):
        return False, "Non-JSON response from FYERS"
    s = str(payload.get("s", "")).lower()
    code = payload.get("code")
    msg = str(payload.get("message", ""))
    if s == "error" or code in (-16, -15, -17, 401, 403):
        return False, f"FYERS Auth/API Error ({code}): {msg or 'Token expired or invalid'}"
    if s != "ok" and code != 200:
        return False, f"FYERS Unexpected Status ({s}/{code}): {msg}"
    data = payload.get("data")
    if not isinstance(data, dict) or not data.get(expected_key):
        return False, f"Silent Empty Payload: missing `{expected_key}`"
    return True, "VERIFIED"


def fyers_get_verified(url: str, params: dict, expected_key: str = "optionsChain", timeout: float = 8.0, retries: int = 2) -> dict:
    """Execute throttled, timeout-guarded FYERS GET with automatic 429 & retry verification."""
    env = load_local_env()
    app_id = env.get("FYERS_APP_ID", "").strip()
    token = env.get("FYERS_ACCESS_TOKEN", "").strip()
    if not app_id or not token:
        return {
            "ok": False,
            "mode": "FALLBACK",
            "reason": "FYERS credentials not set in local .env (using VPVR + VIX Proxy)",
            "quota": LIMITER.quota_snapshot(),
            "verified_at": datetime.now().strftime("%H:%M:%S IST"),
        }

    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    headers = {"Authorization": f"{app_id}:{token}", "Accept": "application/json"}

    last_err = "Unknown error"
    for attempt in range(retries + 1):
        allowed, q_msg = LIMITER.acquire()
        if not allowed:
            return {
                "ok": False,
                "mode": "FALLBACK",
                "reason": q_msg,
                "quota": LIMITER.quota_snapshot(),
                "verified_at": datetime.now().strftime("%H:%M:%S IST"),
            }
        try:
            req = urllib.request.Request(full_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "ignore")
                payload = json.loads(raw)
            valid, v_msg = verify_fyers_payload(payload, expected_key=expected_key)
            if valid:
                return {
                    "ok": True,
                    "mode": "FYERS_LIVE",
                    "reason": "Verified FYERS v3 Data",
                    "payload": payload,
                    "quota": LIMITER.quota_snapshot(),
                    "verified_at": datetime.now().strftime("%H:%M:%S IST"),
                }
            last_err = v_msg
            if "Auth" in v_msg or "Token" in v_msg:
                break
        except urllib.error.HTTPError as he:
            if he.code == 429:
                retry_sec = float(he.headers.get("Retry-After", "3") or 3)
                last_err = f"FYERS HTTP 429 Rate Limit (cooldown {retry_sec}s)"
                if attempt < retries:
                    time.sleep(min(retry_sec, 10.0))
                    continue
                break
            if he.code in (401, 403):
                last_err = f"FYERS Token Expired/Unauthorized (HTTP {he.code})"
                break
            last_err = f"FYERS HTTP {he.code}"
        except TimeoutError:
            last_err = f"FYERS Timeout (>{timeout}s)"
        except Exception as exc:
            last_err = f"FYERS Network Error: {exc}"

        if attempt < retries:
            time.sleep(1.0 * (attempt + 1))

    return {
        "ok": False,
        "mode": "FALLBACK",
        "reason": last_err,
        "quota": LIMITER.quota_snapshot(),
        "verified_at": datetime.now().strftime("%H:%M:%S IST"),
    }


def fetch_fyers_option_chain_safe(symbol: str, strikecount: int = 12) -> dict:
    """Fetch live FYERS v3 Option Chain + Greeks + Max Pain with strict fallback."""
    sym_upper = symbol.upper()
    fyers_sym = FYERS_UNDERLYING_MAP.get(sym_upper, f"NSE:{sym_upper}-EQ")
    res = fyers_get_verified(
        "https://api-t1.fyers.in/data/options-chain-v3",
        {"symbol": fyers_sym, "strikecount": strikecount, "greeks": 1},
        expected_key="optionsChain",
    )
    if not res["ok"]:
        return res

    chain = res["payload"]["data"].get("optionsChain", [])
    ce_oi, pe_oi, strike_quotes = {}, {}, {}
    tot_ce, tot_pe = 0.0, 0.0
    for item in chain:
        k = float(item.get("strike_price", 0) or 0)
        opt_type = str(item.get("option_type", ""))
        if k <= 0 or opt_type not in ("CE", "PE"):
            continue
        oi = float(item.get("oi", 0) or 0)
        ltp = float(item.get("ltp", 0) or 0)
        iv = float(item.get("iv", 0) or 0)
        delta = float(item.get("delta", 0) or 0)
        strike_quotes[(k, opt_type)] = {"ltp": ltp, "oi": oi, "iv": iv, "delta": delta}
        if opt_type == "CE":
            ce_oi[k] = ce_oi.get(k, 0.0) + oi
            tot_ce += oi
        else:
            pe_oi[k] = pe_oi.get(k, 0.0) + oi
            tot_pe += oi

    if not strike_quotes:
        return {
            "ok": False,
            "mode": "FALLBACK",
            "reason": "Silent Failure Caught: FYERS optionsChain contained 0 CE/PE strikes",
            "quota": res["quota"],
            "verified_at": res["verified_at"],
        }

    call_wall = max(ce_oi, key=ce_oi.get) if ce_oi else None
    put_wall = max(pe_oi, key=pe_oi.get) if pe_oi else None
    pcr = round(tot_pe / tot_ce, 2) if tot_ce > 0 else None
    strikes = sorted(set(ce_oi) | set(pe_oi))
    max_pain = None
    if strikes:
        best_p = float("inf")
        for s in strikes:
            pain = sum(max(0.0, s - k) * ce_oi.get(k, 0.0) + max(0.0, k - s) * pe_oi.get(k, 0.0) for k in strikes)
            if pain < best_p:
                best_p = pain
                max_pain = s

    return {
        "ok": True,
        "mode": "FYERS_LIVE",
        "reason": "FYERS v3 Live Option Chain Verified",
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": max_pain,
        "pcr": pcr,
        "strike_quotes": strike_quotes,
        "quota": res["quota"],
        "verified_at": res["verified_at"],
    }
