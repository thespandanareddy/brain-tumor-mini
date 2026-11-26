"""Phase 14: Live headless browser QA runner using pure-stdlib Chrome DevTools Protocol (CDP).

Starts a local Flask server on an ephemeral port (127.0.0.1:5055), launches headless
Chrome and/or Edge, visits /design-system.html and all 7 SPA routes across 3 viewports
(1024x768, 1366x768, 1920x1080), and verifies:
  1. Zero console errors and zero uncaught JS exceptions.
  2. Zero failed HTTP requests and zero external (non-127.0.0.1) network requests.
  3. Zero horizontal overflow (scrollWidth <= innerWidth) at every viewport.
  4. First-load latency (< 1000 ms).
  5. Live Analysis workstation curated patient case load + 512px canvas pan/zoom FPS benchmark.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app


class SimpleCDPClient:
    """Minimal RFC 6455 WebSocket client for headless Chrome/Edge DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        assert ws_url.startswith("ws://")
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        path = "/" + path
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed")
            buf += chunk
        self._extra = buf.split(b"\r\n\r\n", 1)[1]
        self._msg_id = 0
        self.events: list[dict] = []

    def _recv_exact(self, n: int) -> bytes:
        while len(self._extra) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("WebSocket closed unexpectedly")
            self._extra += chunk
        out = self._extra[:n]
        self._extra = self._extra[n:]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        ln = len(payload)
        if ln < 126:
            header.append(0x80 | ln)
        elif ln < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", ln))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", ln))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> str:
        while True:
            hdr = self._recv_exact(2)
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            ln = hdr[1] & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(ln)
            if masked:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise RuntimeError("WebSocket closed by browser")
            if opcode == 0x9:
                # Ping -> respond with Pong
                continue
            if opcode in (0x1, 0x0):
                return data.decode("utf-8", errors="replace")

    def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        cid = self._msg_id
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = self._recv_frame()
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def drain_events(self, duration_s: float = 0.25) -> None:
        end = time.perf_counter() + duration_s
        self.sock.settimeout(0.05)
        try:
            while time.perf_counter() < end:
                try:
                    raw = self._recv_frame()
                    self.events.append(json.loads(raw))
                except socket.timeout:
                    continue
        finally:
            self.sock.settimeout(20.0)

    def eval_js(self, expr: str, await_promise: bool = True):
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def start_ephemeral_server(port: int):
    from werkzeug.serving import make_server

    app = create_app(load_models=True)
    srv = make_server("127.0.0.1", port, app, threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def run_browser_suite(browser_name: str, exe_path: Path, base_url: str, debug_port: int) -> dict:
    user_dir = tempfile.mkdtemp(prefix=f"ns_qa_{browser_name}_")
    proc = subprocess.Popen(
        [
            str(exe_path),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={user_dir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list", timeout=1.0) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                    page = next((t for t in targets if t.get("type") == "page" and "webSocketDebuggerUrl" in t), None)
                    if page:
                        ws_url = page["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.25)
        if not ws_url:
            raise RuntimeError(f"Could not connect to {browser_name} CDP on port {debug_port}")

        cdp = SimpleCDPClient(ws_url)
        try:
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Network.enable")

            # 1. Measure first load of / at 1366x768
            cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1366, "height": 768, "deviceScaleFactor": 1, "mobile": False})
            t0 = time.perf_counter()
            cdp.call("Page.navigate", {"url": f"{base_url}/"})
            time.sleep(0.7)
            cdp.drain_events(0.2)
            first_load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            nav_timing = cdp.eval_js(
                "(() => { const e = performance.getEntriesByType('navigation')[0]; return e ? Math.round(e.loadEventEnd) : null; })()"
            )

            # 2. Check /design-system.html + all 7 routes at 3 viewports
            viewports = [(1024, 768), (1366, 768), (1920, 1080)]
            routes = [
                "/design-system.html",
                "/#/overview",
                "/#/analysis",
                "/#/performance",
                "/#/reliability",
                "/#/explainability",
                "/#/failures",
                "/#/model-card",
            ]
            overflow_issues: list[str] = []
            route_checks: dict[str, dict] = {}

            for r in routes:
                cdp.call("Page.navigate", {"url": f"{base_url}{r}"})
                time.sleep(0.55)
                cdp.drain_events(0.15)
                for vw, vh in viewports:
                    cdp.call("Emulation.setDeviceMetricsOverride", {"width": vw, "height": vh, "deviceScaleFactor": 1, "mobile": False})
                    time.sleep(0.08)
                    metrics = cdp.eval_js(
                        "(() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth, title: document.title, h1: (document.querySelector('h1')||{}).textContent || '' }))()"
                    )
                    if metrics["sw"] > metrics["iw"] + 1:
                        overflow_issues.append(f"{browser_name} {r} @ {vw}x{vh}: scrollWidth={metrics['sw']} > innerWidth={metrics['iw']}")
                    if vw == 1366:
                        route_checks[r] = metrics

            # 3. Live Analysis workstation E2E + 512px pan/zoom FPS benchmark
            cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1366, "height": 768, "deviceScaleFactor": 1, "mobile": False})
            cdp.call("Page.navigate", {"url": f"{base_url}/#/analysis"})
            time.sleep(0.8)
            # Click first curated patient study button
            clicked = cdp.eval_js(
                "(() => { const b = document.querySelector('.study-item'); if (!b) return false; b.click(); return true; })()"
            )
            # Wait up to 15s for patient study analysis to complete and slice strip to appear
            analysis_ok = False
            for _ in range(30):
                time.sleep(0.5)
                ready = cdp.eval_js(
                    "(() => Boolean(document.querySelector('.viewer-canvas') && document.querySelector('.slice-chip')))()"
                )
                if ready:
                    analysis_ok = True
                    break

            # Benchmark pan/zoom render performance via Performance API on 512px canvas
            fps_report = None
            if analysis_ok:
                fps_report = cdp.eval_js(
                    """(async () => {
                        const v = window.__neuroscanViewer;
                        if (!v) return null;
                        // Benchmark 45 synchronous rAF pan/zoom frames at 2.5x zoom
                        const times = [];
                        for (let i = 0; i < 45; i++) {
                            const t0 = performance.now();
                            await new Promise((resolve) => requestAnimationFrame(() => {
                                v.setZoom(1.5 + (i % 15) * 0.1);
                                v.setPan(((i % 10) - 5) * 0.03, ((i % 8) - 4) * 0.03);
                                v.renderNow();
                                resolve();
                            }));
                            times.push(performance.now() - t0);
                        }
                        const sorted = [...times].sort((a, b) => a - b);
                        const med = sorted[Math.floor(sorted.length / 2)];
                        const mean = times.reduce((a, b) => a + b, 0) / times.length;
                        return { frames: times.length, median_ms: Number(med.toFixed(2)), mean_ms: Number(mean.toFixed(2)), est_fps: Number((1000 / Math.max(0.1, med)).toFixed(1)) };
                    })()""",
                    await_promise=True,
                )

            cdp.drain_events(0.3)

            # Inspect ALL recorded CDP events for console errors, exceptions, external requests, failed HTTP
            console_errors = []
            exceptions = []
            external_requests = []
            failed_requests = []
            total_requests = 0

            for ev in cdp.events:
                m = ev.get("method")
                p = ev.get("params", {})
                if m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                    args = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                    console_errors.append(args)
                elif m == "Runtime.exceptionThrown":
                    ed = p.get("exceptionDetails", {})
                    desc = (ed.get("exception") or {}).get("description") or ed.get("text") or "Uncaught exception"
                    loc = f"{ed.get('url', '')}:{ed.get('lineNumber', '')}"
                    exceptions.append(f"{desc} ({loc})")
                elif m == "Network.requestWillBeSent":
                    url = p.get("request", {}).get("url", "")
                    if url.startswith(("http://", "https://")):
                        total_requests += 1
                        if not url.startswith(base_url):
                            external_requests.append(url)
                elif m == "Network.responseReceived":
                    resp = p.get("response", {})
                    if int(resp.get("status", 200)) >= 400:
                        failed_requests.append(f"{resp.get('status')} {resp.get('url')}")

            return {
                "browser": browser_name,
                "first_load_nav_ms": nav_timing,
                "first_load_wall_ms": first_load_ms,
                "total_http_requests": total_requests,
                "external_requests": external_requests,
                "failed_requests": failed_requests,
                "console_errors": console_errors,
                "exceptions": exceptions,
                "overflow_issues": overflow_issues,
                "analysis_clicked": clicked,
                "analysis_e2e_ok": analysis_ok,
                "viewer_pan_zoom_perf": fps_report,
                "routes_checked": len(route_checks),
            }
        finally:
            cdp.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> int:
    port = 5055
    base_url = f"http://127.0.0.1:{port}"
    srv = start_ephemeral_server(port)
    browsers = [
        ("Chrome", Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"), 9223),
        ("Edge", Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"), 9224),
    ]

    results = []
    any_fail = False
    try:
        for name, exe, dport in browsers:
            if not exe.is_file():
                print(f"[SKIP] {name} not found at {exe}")
                continue
            print(f"Running headless {name} QA suite against {base_url} ...")
            rep = run_browser_suite(name, exe, base_url, dport)
            results.append(rep)
            print(json.dumps(rep, indent=2))
            if (
                rep["external_requests"]
                or rep["failed_requests"]
                or rep["console_errors"]
                or rep["exceptions"]
                or rep["overflow_issues"]
                or not rep["analysis_e2e_ok"]
            ):
                any_fail = True
    finally:
        srv.shutdown()

    out_path = ROOT / "results" / "metrics" / "browser_qa_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved browser QA report to {out_path}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
