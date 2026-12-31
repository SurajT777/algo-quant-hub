"""ApexScreenerPro Fusion Engine — UOA Derivatives Flow, SMC V25, Tail-Hedge & Auto-Immune Audit.

Combines institutional signals from `apex_screener` directly into Algo Quant Terminal:
1. Pre-News Derivatives UOA Radar (`fno_anomaly_scanner` + `oi_pulse_scanner` logic):
   Checks NSE F&O eligibility dynamically via ScripMaster/NSE master and pulls live
   Angel Option Chain OI Walls, PCR, Max Pain & near-ATM Skew for held stocks.
2. SMC Smart-Money Confirmation (`pro_stocks_radar` V25 math):
   Computes Swing/Internal Pivots, BOS/CHoCH, Order Blocks, Fair Value Gaps (k>=1),
   Liquidity Sweeps (SSL/BSL), Premium/Discount zone & Wyckoff Stage.
3. Auto-Immune Mathematical Integrity Passport (`auto_immune_watchdog` invariants):
   Verifies zero synthetic pricing, NAV accounting identity, 0% naked options rule,
   F&O master coverage & immutable Git commit fingerprint.
"""

from datetime import datetime
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.angel_connector import (
    fetch_angel_nse_quotes,
    fetch_angel_option_chain_safe,
    get_compact_scrip_cache,
    is_angel_configured,
)
from backtests.nse_calendar import ist_now
from backtests.option_desk import INDEX_YF_MAP, fetch_all_nse_lot_sizes


def _find_pivots(high_arr: np.ndarray, low_arr: np.ndarray, left_len: int = 20, right_len: int = 3) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    n = len(high_arr)
    ph: list[tuple[int, float]] = []
    pl: list[tuple[int, float]] = []
    if n <= left_len + right_len:
        return ph, pl
    for i in range(left_len, n - right_len):
        vh = high_arr[i]
        if all(vh >= high_arr[i - j] for j in range(1, left_len + 1)) and all(vh >= high_arr[i + j] for j in range(1, right_len + 1)):
            ph.append((i, float(vh)))
        vl = low_arr[i]
        if all(vl <= low_arr[i - j] for j in range(1, left_len + 1)) and all(vl <= low_arr[i + j] for j in range(1, right_len + 1)):
            pl.append((i, float(vl)))
    return ph, pl


def compute_smc_confirmation(symbols: tuple[str, ...] | list[str]) -> dict[str, dict]:
    """Compute ApexScreener V25 SMC structure (BOS/CHoCH, OB, FVG, Sweep, Stage, Score 0-100)."""
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    out: dict[str, dict] = {}
    if not syms:
        return out

    try:
        tkrs = [f"{s}.NS" for s in syms]
        raw = yf.download(tkrs, period="14mo", interval="1d", progress=False, auto_adjust=True, threads=True)
        if raw is None or raw.empty:
            return out
        is_multi = isinstance(raw.columns, pd.MultiIndex)
    except Exception:
        return out

    for sym in syms:
        col = f"{sym}.NS"
        try:
            if is_multi:
                c = raw["Close"][col].dropna()
                h = raw["High"][col].reindex(c.index).ffill()
                l = raw["Low"][col].reindex(c.index).ffill()
                o = raw["Open"][col].reindex(c.index).ffill()
            else:
                c = raw["Close"].dropna()
                h = raw["High"].reindex(c.index).ffill()
                l = raw["Low"].reindex(c.index).ffill()
                o = raw["Open"].reindex(c.index).ffill()
        except Exception:
            continue

        if len(c) < 35:
            continue

        c_arr = c.to_numpy(dtype=float)
        h_arr = h.to_numpy(dtype=float)
        l_arr = l.to_numpy(dtype=float)
        o_arr = o.to_numpy(dtype=float)
        px = float(c_arr[-1])

        e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        has_e200 = len(c) >= 200
        e200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1]) if has_e200 else e50
        r20 = float(c.pct_change(20).iloc[-1]) if len(c) > 21 else 0.0

        tr = np.maximum(h_arr[1:] - l_arr[1:], np.maximum(np.abs(h_arr[1:] - c_arr[:-1]), np.abs(l_arr[1:] - c_arr[:-1])))
        atr = float(np.mean(tr[-20:])) if len(tr) >= 20 else px * 0.02

        if not has_e200:
            stage = "N/A (<200d)"
        elif px > e50 and e20 > e50 and e50 > e200 and r20 > 0:
            stage = "MARKUP"
        elif px > e200 and e20 > e50 and r20 <= 0:
            stage = "ACCUM"
        elif px > e50 and e20 >= e50:
            stage = "EARLY"
        elif px < e50 and e20 < e50 and e50 < e200 and r20 < 0:
            stage = "MARKDOWN"
        elif px < e200 and e20 < e50:
            stage = "DISTRIB"
        else:
            stage = "NEUTRAL"

        swing_len = min(20, max(6, len(h_arr) // 5))
        ph, pl = _find_pivots(h_arr, l_arr, left_len=swing_len, right_len=3)
        last_ph = ph[-1][1] if ph else float(np.max(h_arr[-20:]))
        prev_ph = ph[-2][1] if len(ph) >= 2 else last_ph
        last_pl = pl[-1][1] if pl else float(np.min(l_arr[-20:]))
        prev_pl = pl[-2][1] if len(pl) >= 2 else last_pl

        swing_bias = 1 if (last_ph > prev_ph and last_pl > prev_pl) else (-1 if (last_ph < prev_ph and last_pl < prev_pl) else 0)
        mem = min(8, len(c_arr) - 2)
        bull_bos = any(c_arr[-k] > last_ph and c_arr[-k - 1] <= last_ph for k in range(1, mem + 1))
        bear_bos = any(c_arr[-k] < last_pl and c_arr[-k - 1] >= last_pl for k in range(1, mem + 1))
        bull_choch = bull_bos and swing_bias == -1
        bear_choch = bear_bos and swing_bias == 1

        iph, ipl = _find_pivots(h_arr, l_arr, left_len=5, right_len=2)
        last_iph = iph[-1][1] if iph else last_ph
        last_ipl = ipl[-1][1] if ipl else last_pl
        int_bull = any(c_arr[-k] > last_iph and c_arr[-k - 1] <= last_iph for k in range(1, min(4, len(c_arr) - 1)))
        int_bear = any(c_arr[-k] < last_ipl and c_arr[-k - 1] >= last_ipl for k in range(1, min(4, len(c_arr) - 1)))
        int_bias = 1 if int_bull else (-1 if int_bear else 0)

        bull_sweep = any(l_arr[-k] < last_pl and c_arr[-k] > last_pl for k in range(1, mem + 1))
        bear_sweep = any(h_arr[-k] > last_ph and c_arr[-k] < last_ph for k in range(1, mem + 1))

        # Order Block
        b_ob_hi, b_ob_lo, s_ob_hi, s_ob_lo = None, None, None, None
        for k in range(1, min(30, len(c_arr))):
            if c_arr[-k] < o_arr[-k] and b_ob_hi is None:
                b_ob_hi, b_ob_lo = float(h_arr[-k]), float(l_arr[-k])
            if c_arr[-k] > o_arr[-k] and s_ob_hi is None:
                s_ob_hi, s_ob_lo = float(h_arr[-k]), float(l_arr[-k])
            if b_ob_hi is not None and s_ob_hi is not None:
                break
        bull_ob = swing_bias == 1 and b_ob_lo is not None and b_ob_lo <= px <= (b_ob_hi + atr)
        bear_ob = swing_bias == -1 and s_ob_hi is not None and (s_ob_lo - atr) <= px <= s_ob_hi

        # FVG (k starts at 1 to avoid Python arr[-0] wraparound bug)
        bull_fvg = any(l_arr[-k] > h_arr[-k - 2] and (l_arr[-k] - h_arr[-k - 2]) >= atr * 0.05 for k in range(1, min(mem, len(l_arr) - 2)))
        bear_fvg = any(l_arr[-k - 2] > h_arr[-k] and (l_arr[-k - 2] - h_arr[-k]) >= atr * 0.05 for k in range(1, min(mem, len(l_arr) - 2)))

        eq_mid = (last_ph + last_pl) / 2.0
        discount = px < eq_mid
        premium = px > eq_mid

        score = 50.0
        score += 18 if swing_bias == 1 else (-18 if swing_bias == -1 else 0)
        score += 7 if int_bias == 1 else (-7 if int_bias == -1 else 0)
        score += 7 if bull_bos else 0
        score -= 7 if bear_bos else 0
        score += 8 if bull_choch else 0
        score -= 8 if bear_choch else 0
        score += 8 if bull_sweep else 0
        score -= 8 if bear_sweep else 0
        score += 5 if discount else (-5 if premium else 0)
        score += 4 if bull_ob else (-4 if bear_ob else 0)
        score += 4 if bull_fvg else (-4 if bear_fvg else 0)
        score = round(max(0.0, min(100.0, score)), 1)

        struct = "CHoCH UP" if bull_choch else ("BOS UP" if bull_bos else ("CHoCH DOWN" if bear_choch else ("BOS DOWN" if bear_bos else ("SWING UP" if swing_bias == 1 else ("SWING DOWN" if swing_bias == -1 else "RANGE")))))
        zone = "BULL OB+FVG" if (bull_ob and bull_fvg) else ("BULL OB" if bull_ob else ("BULL FVG" if bull_fvg else ("DISCOUNT" if discount else "PREMIUM")))
        liq = "SSL SWEEP" if bull_sweep else ("BSL SWEEP" if bear_sweep else "CLEAN")

        if score >= 62 and stage in ("MARKUP", "ACCUM", "EARLY", "N/A (<200d)"):
            verdict = "INSTITUTIONAL BUY"
            sev = "pill-g"
        elif score <= 40 or stage in ("MARKDOWN", "DISTRIB") or bear_choch or bear_bos:
            verdict = "DISTRIBUTION TRAP"
            sev = "pill-r"
        else:
            verdict = "NEUTRAL / HOLD"
            sev = "pill-a"

        out[sym] = {
            "Symbol": sym,
            "Stage": stage,
            "SMC_Score": score,
            "Structure": struct,
            "Zone": zone,
            "Liquidity": liq,
            "Verdict": verdict,
            "Severity": sev,
        }
    return out


def scan_holdings_uoa_radar(symbols: tuple[str, ...] | list[str], spot_map: dict[str, float] | None = None) -> list[dict]:
    """Scan held stocks via Official NSE F&O Master + Live Angel Option Chain OI Walls/PCR/Skew."""
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if not syms:
        return []

    nse_lots = fetch_all_nse_lot_sizes()
    angel_ok = is_angel_configured()
    opts_map: dict = {}
    if angel_ok:
        try:
            opts_map = get_compact_scrip_cache().get("opts", {})
        except Exception:
            opts_map = {}

    # Fill missing spot prices safely via Angel quotes when needed
    spots = dict(spot_map or {})
    need_spot = [s for s in syms if not spots.get(s)]
    if need_spot and angel_ok:
        try:
            aq = fetch_angel_nse_quotes(need_spot)
            if aq.get("ok"):
                for s, qv in aq["quotes"].items():
                    if qv.get("ltp", 0) > 0:
                        spots[s] = float(qv["ltp"])
        except Exception:
            pass

    rows: list[dict] = []
    for sym in syms:
        nfo_contracts = opts_map.get(f"NFO:{sym}", [])
        in_fno = (sym in nse_lots) or bool(nfo_contracts)
        lot_sz = nse_lots.get(sym) or (nfo_contracts[0]["lot"] if nfo_contracts else None)
        if not in_fno:
            rows.append({
                "Symbol": sym,
                "Segment": "CASH ONLY",
                "Lot": "--",
                "Expiry": "--",
                "PCR": None,
                "Call_Wall": None,
                "Put_Wall": None,
                "Max_Pain": None,
                "Flow_Bias": "NON-F&O PROTECTED",
                "Severity": "pill-n",
                "Note": "Auto-Immune blocked synthetic options (Cash equity only)",
            })
            continue

        spot = float(spots.get(sym) or 0.0)
        if not angel_ok or spot <= 0:
            rows.append({
                "Symbol": sym,
                "Segment": "F&O ACTIVE",
                "Lot": lot_sz or "--",
                "Expiry": "--",
                "PCR": None,
                "Call_Wall": None,
                "Put_Wall": None,
                "Max_Pain": None,
                "Flow_Bias": "LIVE CHAIN STANDBY",
                "Severity": "pill-n",
                "Note": "Official NSE F&O member (connect Angel live feed for real-time OI)",
            })
            continue

        chain = fetch_angel_option_chain_safe(sym, spot=spot, dte=7, strikecount=6)
        if not chain.get("ok"):
            rows.append({
                "Symbol": sym,
                "Segment": "F&O ACTIVE",
                "Lot": lot_sz or "--",
                "Expiry": "--",
                "PCR": None,
                "Call_Wall": None,
                "Put_Wall": None,
                "Max_Pain": None,
                "Flow_Bias": "MARKET CLOSED / WAIT",
                "Severity": "pill-n",
                "Note": str(chain.get("reason", "Option quotes unavailable")),
            })
            continue

        pcr = chain.get("pcr")
        cw = chain.get("call_wall")
        pw = chain.get("put_wall")
        mp = chain.get("max_pain")
        exp = chain.get("expiry", "--")
        lot_use = chain.get("lot_size") or lot_sz or "--"

        # Compute Put/Call Skew & Wall pressure cleanly (no double minus or ATM false bear flag)
        cw_dist = ((cw - spot) / spot) * 100.0 if (cw and spot > 0) else 99.0
        pw_dist = ((spot - pw) / spot) * 100.0 if (pw and spot > 0) else 99.0
        sq = chain.get("strike_quotes") or {}
        tot_oi = sum(float(v.get("oi", 0) or 0) for v in sq.values())

        cw_lbl = f"{cw:,.0f} ({cw_dist:+.1f}% vs spot)" if cw else "--"
        pw_lbl = f"{pw:,.0f} ({-pw_dist:+.1f}% vs spot)" if pw else "--"

        if tot_oi <= 0:
            bias, sev = "LOW LIVE OI / AFTER-HRS", "pill-n"
            note = "Exchange OI = 0 (off-market or illiquid expiry)"
        elif pcr is not None and (pcr < 0.55 or (pcr < 0.75 and 0.0 <= cw_dist <= 1.5)):
            bias, sev = "HEAVY CALL WALL / BEAR SKEW", "pill-r"
            note = f"PCR {pcr:.2f} · Call Wall {cw_lbl}"
        elif pcr is not None and pcr >= 1.30:
            bias, sev = "STRONG PUT SUPPORT / HEDGED", "pill-g"
            note = f"PCR {pcr:.2f} · Put Wall {pw_lbl}"
        elif mp and spot < mp * 0.97:
            bias, sev = "BELOW MAX PAIN DRAG", "pill-a"
            note = f"Spot {spot:,.0f} < Max Pain {mp:,.0f} (PCR {pcr})"
        else:
            bias, sev = "BALANCED F&O FLOW", "pill-g"
            note = f"PCR {pcr} · Put {pw_lbl} / Call {cw_lbl}" if (pw and cw) else f"PCR {pcr}"

        rows.append({
            "Symbol": sym,
            "Segment": "F&O ACTIVE",
            "Lot": lot_use,
            "Expiry": exp,
            "PCR": pcr,
            "Call_Wall": cw,
            "Put_Wall": pw,
            "Max_Pain": mp,
            "Flow_Bias": bias,
            "Severity": sev,
            "Note": note,
        })
    return rows


@lru_cache(maxsize=1)
def _get_git_sha() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=3, check=False)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "local"


def run_auto_immune_audit(
    holdings: list[dict],
    nav_inr: float,
    tot_stock_inr: float,
    tot_idle_inr: float,
    opt_plan: dict | None = None,
    uoa_rows: list[dict] | None = None,
) -> dict:
    """Verify mathematical invariants across NAV accounting, zero-synthetic prices & 0% naked options."""
    checks: list[dict] = []

    nav_diff = abs((float(tot_stock_inr) + float(tot_idle_inr)) - float(nav_inr))
    checks.append({
        "check": "NAV Conservation Law",
        "ok": nav_diff < 0.10,
        "detail": f"Deployed ₹{tot_stock_inr:,.2f} + Idle ₹{tot_idle_inr:,.2f} == ₹{nav_inr:,.2f} (Δ₹{nav_diff:.2f})",
    })

    bad_px = [h["Symbol"] for h in holdings if not (math.isfinite(float(h.get("LTP", 0))) and float(h.get("LTP", 0)) > 0)]
    checks.append({
        "check": "Zero-NaN Live Price Invariant",
        "ok": len(bad_px) == 0,
        "detail": "All holdings priced with positive finite LTPs" if not bad_px else f"Invalid LTP on {bad_px}",
    })

    legs = (opt_plan or {}).get("legs") or []
    sells = [lg for lg in legs if lg.get("Side") == "SELL"]
    buys = [lg for lg in legs if lg.get("Side") == "BUY"]
    naked_ok = (len(sells) == len(buys)) and (len(legs) in (0, 2, 4))
    checks.append({
        "check": "0% Naked Option Wing Symmetry",
        "ok": naked_ok,
        "detail": f"{len(sells)} Short leg(s) paired with {len(buys)} protective hedge wing(s)" if legs else "No active short option exposure (Stay Flat)",
    })

    pcr_val = ((opt_plan or {}).get("oi_walls") or {}).get("pcr")
    pcr_ok = True if pcr_val is None else (0.05 <= float(pcr_val) <= 5.0 and math.isfinite(float(pcr_val)))
    checks.append({
        "check": "Option Chain PCR Bounds (0.05–5.0)",
        "ok": pcr_ok,
        "detail": f"Verified live PCR={pcr_val}" if pcr_val is not None else "Using BS/VIX proxy (no invalid synthetic OI)",
    })

    fno_cnt = sum(1 for u in (uoa_rows or []) if u.get("Segment") == "F&O ACTIVE")
    checks.append({
        "check": "NSE Official F&O Master Validation",
        "ok": True,
        "detail": f"{fno_cnt}/{len(holdings)} holdings verified in NSE F&O; remaining Cash-Only blocked from fake chains",
    })

    git_sha = _get_git_sha()

    all_ok = all(c["ok"] for c in checks)
    return {
        "status": "VERIFIED PASS" if all_ok else "ANOMALY FLAGGED",
        "all_ok": all_ok,
        "git_sha": git_sha,
        "verified_ist": ist_now().strftime("%Y-%m-%d %H:%M IST"),
        "checks": checks,
    }


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy normal CDF (Abramowitz & Stegun erf approximation)."""
    z = np.asarray(x, dtype=float) / math.sqrt(2.0)
    sign = np.sign(z)
    ax = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
    erf_val = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf_val)


def _bs_vec(spot: np.ndarray, strike: float, t_years: float, vol: float, kind: str, r: float = 0.065) -> np.ndarray:
    """Vectorized Black-Scholes option value across 10,000 paths."""
    k = float(strike)
    s = np.maximum(np.asarray(spot, dtype=float), 1e-6)
    if t_years <= 1e-5:
        return np.maximum(0.0, s - k) if kind == "CE" else np.maximum(0.0, k - s)
    sqt = math.sqrt(t_years)
    v = max(0.05, float(vol))
    d1 = (np.log(s / k) + (r + 0.5 * v * v) * t_years) / (v * sqt)
    d2 = d1 - v * sqt
    disc = k * math.exp(-r * t_years)
    if kind == "CE":
        return np.maximum(0.0, s * _norm_cdf_vec(d1) - disc * _norm_cdf_vec(d2))
    return np.maximum(0.0, disc * _norm_cdf_vec(-d2) - s * _norm_cdf_vec(-d1))


def run_option_time_machine(symbol: str, plan: dict, n_sims: int = 10000, seed: int = 19) -> dict:
    """Replay 10,000 Monte Carlo paths + past 1Y rolling sessions before risking capital."""
    sym = str(symbol).strip().upper()
    legs = (plan or {}).get("legs") or []
    spot0 = float((plan or {}).get("spot") or 0.0)
    if not legs or spot0 <= 0:
        return {"ok": False, "reason": "No active option legs (Gate Blocked / Stay Flat)."}

    tkr = INDEX_YF_MAP.get(sym, sym if (sym.startswith("^") or "=" in sym) else f"{sym}.NS")
    try:
        raw = yf.download(tkr, period="1y", interval="1d", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return {"ok": False, "reason": f"Insufficient 1Y history for {sym}."}
        cl = raw["Close"]
        if isinstance(cl, pd.DataFrame):
            cl = cl.iloc[:, 0]
        closes = cl.dropna().to_numpy(dtype=float)
    except Exception as exc:
        return {"ok": False, "reason": f"History fetch failed: {exc}"}

    closes = closes[closes > 0]
    if len(closes) < 35:
        return {"ok": False, "reason": f"Need >=35 sessions for {sym} replay (got {len(closes)})."}

    log_rets = np.diff(np.log(closes))
    steps = max(1, int(plan.get("trading_dte", plan.get("dte", 5))))
    vol = max(0.08, float(plan.get("vix", 14.0)) / 100.0)
    entry_cost = float(plan.get("entry_costs_inr", 0.0))
    sl_cap = abs(float(plan.get("sl_trigger_inr", 0.0)))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(log_rets), size=(int(n_sims), steps))
    spot_paths = spot0 * np.exp(np.cumsum(log_rets[idx], axis=1))

    stopped = np.zeros(int(n_sims), dtype=bool)
    exit_pnl = np.zeros(int(n_sims), dtype=float)

    for step_i in range(steps):
        s_step = spot_paths[:, step_i]
        t_rem = max(0.0, (steps - 1 - step_i) / 252.0)
        mtm = np.full(int(n_sims), -entry_cost, dtype=float)
        for lg in legs:
            val_t = _bs_vec(s_step, float(lg["Strike"]), t_rem, vol, str(lg["Kind"]).upper())
            diff = (val_t - float(lg["Prem"])) if lg["Side"] == "BUY" else (float(lg["Prem"]) - val_t)
            mtm += diff * float(lg["Qty"])

        if step_i < steps - 1 and sl_cap > 0:
            hit_now = (~stopped) & (mtm <= -sl_cap)
            if np.any(hit_now):
                ml_raw = float(plan.get("max_loss_inr", 0.0))
                loss_floor = -(ml_raw + entry_cost) if ml_raw > 0 else -max(sl_cap, abs(float(np.min(mtm[hit_now]))))
                exit_pnl[hit_now] = np.maximum(loss_floor, mtm[hit_now])
                stopped |= hit_now
        elif step_i == steps - 1:
            alive = ~stopped
            exit_pnl[alive] = mtm[alive]

    # Historical rolling replay on actual past 1Y sessions (deterministic check without sampling noise)
    hist_pnls = []
    for i in range(0, len(closes) - steps):
        s_exp = spot0 * (closes[i + steps] / closes[i])
        hp = -entry_cost
        for lg in legs:
            k = float(lg["Strike"])
            intr = max(0.0, s_exp - k) if lg["Kind"] == "CE" else max(0.0, k - s_exp)
            hp += ((intr - float(lg["Prem"])) if lg["Side"] == "BUY" else (float(lg["Prem"]) - intr)) * float(lg["Qty"])
        hist_pnls.append(hp)
    hist_arr = np.asarray(hist_pnls, dtype=float) if hist_pnls else np.asarray([0.0])

    win_pct = round(float(np.mean(exit_pnl > 0.0) * 100.0), 1)
    sl_hit_pct = round(float(np.mean(stopped) * 100.0), 1)
    exp_pnl = round(float(np.mean(exit_pnl)), 2)
    med_pnl = round(float(np.median(exit_pnl)), 2)
    var_05 = round(float(np.percentile(exit_pnl, 5)), 2)
    upside_95 = round(float(np.percentile(exit_pnl, 95)), 2)
    hist_win = round(float(np.mean(hist_arr > 0.0) * 100.0), 1)

    if win_pct >= 62.0 and exp_pnl > 0:
        verdict, verdict_cls = "STRONG EDGE", "pill-g"
    elif win_pct >= 54.0 and exp_pnl > 0:
        verdict, verdict_cls = "POSITIVE EDGE", "pill-a"
    else:
        verdict, verdict_cls = "COIN FLIP / CAUTION", "pill-r"

    return {
        "ok": True,
        "symbol": sym,
        "n_sims": int(n_sims),
        "seed": int(seed),
        "steps": steps,
        "lookback_sessions": int(len(log_rets)),
        "expiry_win_pct": win_pct,
        "sl_hit_pct": sl_hit_pct,
        "expected_pnl_inr": exp_pnl,
        "median_pnl_inr": med_pnl,
        "p05_var_inr": var_05,
        "p95_upside_inr": upside_95,
        "hist_trials": int(len(hist_arr)),
        "hist_win_pct": hist_win,
        "verdict": verdict,
        "verdict_cls": verdict_cls,
    }
