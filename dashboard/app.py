"""Local Web UI Server for Algo Quant Hub (Smart Money FPI 150 Paper Terminal).

Zero external web dependencies: uses Python's built-in `http.server` on
http://127.0.0.1:8501 to serve the interactive dashboard and expose:
- GET  /api/snapshot   -> Live Yahoo Finance MTM & holdings/signals/history
- POST /api/rebalance  -> Executes live FPI 150 Month-End rebalance (PIN-locked)
- POST /api/set_pin    -> Updates local Rebalance Safety Lock PIN
"""

import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import traceback
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.option_desk import build_hedged_option_plan
from backtests.paper_tracker import get_mtm_snapshot, rebalance_portfolio


HTML_PATH = Path(__file__).resolve().parent / "index.html"
LOCK_PATH = ROOT / "backtests" / ".rebalance_lock.json"
DEFAULT_PIN = "7770"
HOST = "0.0.0.0"  # Accessible locally (127.0.0.1) and on Home/Office Wi-Fi LAN
PORT = 8501


def _hash_pin(pin: str) -> str:
    return hashlib.sha256(pin.strip().encode("utf-8")).hexdigest()


def _get_pin_hash() -> str:
    if LOCK_PATH.exists():
        try:
            data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
            if data.get("pin_hash"):
                return str(data["pin_hash"])
        except Exception:
            pass
    return _hash_pin(DEFAULT_PIN)


def verify_rebalance_pin(pin: str) -> bool:
    return bool(pin) and hmac.compare_digest(_hash_pin(pin), _get_pin_hash())


def update_rebalance_pin(current_pin: str, new_pin: str) -> tuple[bool, str]:
    if not verify_rebalance_pin(current_pin):
        return False, "Current PIN galat hai."
    cleaned = new_pin.strip()
    if len(cleaned) < 4 or len(cleaned) > 12:
        return False, "Naya PIN 4 se 12 characters ke beech hona chahiye."
    LOCK_PATH.write_text(json.dumps({"pin_hash": _hash_pin(cleaned)}, indent=2), encoding="utf-8")
    return True, "Rebalance Safety Lock PIN updated successfully."


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/snapshot":
            try:
                self._send_json({"ok": True, "data": get_mtm_snapshot()})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "trace": traceback.format_exc()}, 500)
        elif self.path.startswith("/api/option_desk"):
            try:
                qs = parse_qs(urlparse(self.path).query)
                sym = qs.get("symbol", ["NIFTY"])[0]
                dte = int(qs.get("dte", ["5"])[0])
                self._send_json({"ok": True, "data": build_hedged_option_plan(sym, dte=dte)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "trace": traceback.format_exc()}, 500)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/rebalance":
            try:
                body = self._read_json_body()
                if not verify_rebalance_pin(str(body.get("pin", ""))):
                    self._send_json(
                        {"ok": False, "error": "🔒 Safety Lock Active: Valid Rebalance PIN dalein tabhi execution hoga."},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
                res = rebalance_portfolio()
                self._send_json({"ok": True, "rebalance": res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "trace": traceback.format_exc()}, 500)
        elif self.path == "/api/set_pin":
            try:
                body = self._read_json_body()
                ok, msg = update_rebalance_pin(str(body.get("current_pin", "")), str(body.get("new_pin", "")))
                self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.FORBIDDEN)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def log_message(self, format: str, *args) -> None:
        sys.stdout.write(f"[UI] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    lan_ip = _get_lan_ip()
    print(f"Algo Quant Hub Local UI running at http://127.0.0.1:{PORT}/ (LAN Wi-Fi: http://{lan_ip}:{PORT}/)")
    sys.stdout.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
