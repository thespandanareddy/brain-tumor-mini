"""Lightweight stdlib helper for Start_NeuroScan_AI.bat.

Checks whether the local NeuroScan AI server is already running or waits until
/api/health responds 200, then opens the workstation in the default browser.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
import webbrowser


def is_server_ready(health_url: str, timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(health_url, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Wait for NeuroScan AI server and open browser.")
    parser.add_argument("--url", default="http://127.0.0.1:5000", help="Base URL of NeuroScan AI web app")
    parser.add_argument("--check", action="store_true", help="Exit 0 immediately if already running, else 1")
    parser.add_argument("--wait-seconds", type=float, default=45.0, help="Max seconds to wait for server startup")
    parser.add_argument("--no-open", action="store_true", help="Do not launch browser (for automated tests)")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    health_url = f"{base_url}/api/health"

    if args.check:
        if is_server_ready(health_url, timeout=0.6):
            if not args.no_open:
                webbrowser.open(base_url)
            return 0
        return 1

    deadline = time.monotonic() + max(1.0, args.wait_seconds)
    while time.monotonic() < deadline:
        if is_server_ready(health_url, timeout=0.6):
            if not args.no_open:
                webbrowser.open(base_url)
            return 0
        time.sleep(0.3)

    return 1


if __name__ == "__main__":
    sys.exit(main())
