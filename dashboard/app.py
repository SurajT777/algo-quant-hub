"""Local Web UI Server for Algo Quant Hub (Smart Money FPI 150 Paper Terminal).

Zero external web dependencies: uses Python's built-in `http.server` on
http://127.0.0.1:8501 to serve the interactive dashboard and expose:
- GET  /api/snapshot   -> Live Yahoo Finance MTM & holdings/signals/history
- POST /api/rebalance  -> Executes live FPI 150 Month-End rebalance
"""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import traceback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests.paper_tracker import get_mtm_snapshot, rebalance_portfolio


HTML_PATH = Path(__file__).resolve().parent / "index.html"
HOST = "0.0.0.0"  # Accessible locally (127.0.0.1) and on Home/Office Wi-Fi LAN
PORT = 8501


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/rebalance":
            try:
                res = rebalance_portfolio()
                self._send_json({"ok": True, "rebalance": res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "trace": traceback.format_exc()}, 500)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def log_message(self, format: str, *args) -> None:
        # Quiet clean request log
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
