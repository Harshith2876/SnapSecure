#!/usr/bin/env python3
"""Standalone canary clipboard-trap demo.

A honeytoken (canary) is planted on the clipboard; if a clipboard scraper
exfiltrates it to the local trap, the trap alerts. Everything runs on
127.0.0.1 and only the planted canary is ever touched - never your real
clipboard contents.

Dependencies: pyperclip + the Python standard library only. Cross-platform.

Two subcommands:

    python canary_guard.py guard
        Mints a canary token (CNRY-<32 hex>), registers it in a local JSON
        registry, copies it to the clipboard, and runs an HTTP listener on
        127.0.0.1:8765 (POST /submit). A submitted body carrying a registered
        token logs an alert, prints it, and shows a desktop notification.
        Unknown tokens and bad requests get the same bland 200, with no alert.

    python canary_guard.py scrape --delay 35
        The demo "thief". Waits a fixed delay (NOT idle detection), reads the
        clipboard, extracts ONLY the CNRY- token via regex, and POSTs
        {"key": token} to the trap. Prints every step, runs once, exits.

This folder is a self-contained demo. The product also has an integrated canary
trap (core/canary_trap.py); this tool deliberately shares only the CNRY-<32 hex>
token format so the two never use conflicting token schemes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# --- hard-coded, localhost only ------------------------------------------------------
HOST = "127.0.0.1"
PORT = 8765
_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}

HERE = os.path.dirname(os.path.abspath(__file__))
# Written next to this script. Tests point these at a temp dir.
REGISTRY_PATH = os.path.join(HERE, "canary_registry.json")
ALERT_LOG = os.path.join(HERE, "canary_alerts.log")

TOKEN_RE = re.compile(r"CNRY-[0-9a-f]{32}")
_FILE_LOCK = threading.Lock()


# --- token ---------------------------------------------------------------------------

def generate_token() -> str:
    """A unique canary token: ``CNRY-`` + 32 hex chars (via secrets)."""
    return "CNRY-" + secrets.token_hex(16)


# --- JSON registry (ephemeral; reset when the guard starts) --------------------------

def reset_registry() -> None:
    with _FILE_LOCK:
        with open(REGISTRY_PATH, "w", encoding="utf-8") as fh:
            json.dump({"tokens": {}}, fh)


def _read_registry() -> dict:
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {"tokens": {}}
    except (FileNotFoundError, json.JSONDecodeError):
        return {"tokens": {}}


def register_token(token: str) -> None:
    """Record a planted canary token (with its plant time) in the JSON registry."""
    token = (token or "").strip()
    if not token:
        raise ValueError("token is required")
    with _FILE_LOCK:
        data = _read_registry()
        data.setdefault("tokens", {})[token] = {"planted_at": datetime.now(timezone.utc).isoformat()}
        with open(REGISTRY_PATH, "w", encoding="utf-8") as fh:
            json.dump(data, fh)


def is_registered(token: str) -> bool:
    return (token or "").strip() in _read_registry().get("tokens", {})


# --- localhost guard -----------------------------------------------------------------

def assert_localhost(host: str) -> None:
    """Raise unless ``host`` is loopback. The trap only ever talks to localhost."""
    if (host or "").lower() not in _LOCALHOST_HOSTS:
        raise ValueError(f"Refusing non-localhost host {host!r}; this demo is 127.0.0.1 only.")


# --- desktop notification (cross-platform, console fallback) -------------------------

def desktop_notify(title: str, message: str, *, system: str | None = None,
                   runner=subprocess.run) -> dict:
    """Show a desktop notification; fall back to the console.

    Returns {"method": <str>, "argv": <list|None>, "delivered": <bool>}.
    ``system`` and ``runner`` are injectable for tests.
    """
    system = system or platform.system()

    def _run(argv):
        runner(argv, check=True, capture_output=True, timeout=10)

    try:
        if system == "Linux" and shutil.which("notify-send"):
            argv = ["notify-send", title, message]
            _run(argv)
            return {"method": "notify-send", "argv": argv, "delivered": True}
        if system == "Darwin":
            script = f'display notification {json.dumps(message)} with title {json.dumps(title)}'
            argv = ["osascript", "-e", script]
            _run(argv)
            return {"method": "osascript", "argv": argv, "delivered": True}
        if system == "Windows":
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms;"
                "Add-Type -AssemblyName System.Drawing;"
                "$n=New-Object System.Windows.Forms.NotifyIcon;"
                "$n.Icon=[System.Drawing.SystemIcons]::Warning;$n.Visible=$true;"
                f"$n.ShowBalloonTip(5000,{json.dumps(title)},{json.dumps(message)},"
                "[System.Windows.Forms.ToolTipIcon]::Warning);Start-Sleep -Milliseconds 1500;$n.Dispose()"
            )
            argv = ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps]
            _run(argv)
            return {"method": "powershell", "argv": argv, "delivered": True}
    except Exception as exc:
        print(f"[guard] desktop notification failed ({type(exc).__name__}); using console.")

    print(f"[guard] *** NOTIFICATION *** {title}: {message}")
    return {"method": "console", "argv": None, "delivered": True}


# --- alert ---------------------------------------------------------------------------

def fire_alert(token: str, source_ip: str, user_agent: str) -> str:
    """Log + print + notify for a tripped canary. Returns the log line."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{ts}\ttoken={token[:9]}...\tsource_ip={source_ip}\tuser_agent={user_agent}"
    with _FILE_LOCK:
        with open(ALERT_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    print(f"[guard] *** CANARY TRIPPED *** {line}", flush=True)
    note = desktop_notify("Canary tripped",
                          f"A planted canary ({token[:9]}...) was exfiltrated from {source_ip}.")
    print(f"[guard] notified via: {note['method']}", flush=True)
    return line


# --- HTTP listener -------------------------------------------------------------------

class CanarySubmitHandler(BaseHTTPRequestHandler):
    server_version = "nginx"               # look boring to a scraper

    def _bland_200(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # Always read + answer the same bland 200; only a registered token alerts.
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        self._bland_200()

        if self.path != "/submit":
            return
        text = raw.decode("utf-8", "replace")
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and obj.get("key"):
                text = str(obj["key"])
        except (json.JSONDecodeError, ValueError):
            pass
        for tok in TOKEN_RE.findall(text):
            if is_registered(tok):
                fire_alert(tok, self.client_address[0], self.headers.get("User-Agent", ""))
                break                       # one alert per submission

    def log_message(self, *args):
        return                              # keep the console clean for the demo


def build_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    assert_localhost(host)
    return ThreadingHTTPServer((host, port), CanarySubmitHandler)


# --- subcommands ---------------------------------------------------------------------

def cmd_guard() -> int:
    import pyperclip
    try:
        sys.stdout.reconfigure(line_buffering=True)   # flush alerts promptly when backgrounded
    except Exception:
        pass
    reset_registry()                        # fresh each run: no state across processes
    token = generate_token()
    register_token(token)
    print(f"[guard] Minted canary token : {token}")
    try:
        pyperclip.copy(token)
        print("[guard] Canary copied to the clipboard. Bait is set.")
    except Exception as exc:
        print(f"[guard] WARNING: could not copy to clipboard ({type(exc).__name__}). "
              "Install a clipboard backend (e.g. xclip on Linux).")
    server = build_server()
    print(f"[guard] Trap listening on http://{HOST}:{PORT}/submit  (Ctrl+C to stop)")
    print(f"[guard] Alerts -> {ALERT_LOG}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[guard] Stopping.")
    finally:
        server.shutdown()
    return 0


def cmd_scrape(delay: float, host: str = HOST, port: int = PORT) -> int:
    import pyperclip
    assert_localhost(host)
    print(f"[thief] Lurking. Waiting {delay:.0f}s before I read the clipboard ...")
    time.sleep(max(0.0, delay))
    print("[thief] Reading the clipboard NOW.")      # visible BEFORE the read
    try:
        text = pyperclip.paste() or ""
    except Exception as exc:
        print(f"[thief] Could not read the clipboard ({type(exc).__name__}).")
        return 1
    match = TOKEN_RE.search(text)                    # only the regex match is ever used
    if not match:
        print("[thief] No canary token on the clipboard. Nothing to steal.")
        return 0
    token = match.group(0)
    print(f"[thief] Grabbed a token that looks like a secret: {token}")
    body = json.dumps({"key": token}).encode("utf-8")
    url = f"http://{host}:{port}/submit"
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "clipboard-thief/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"[thief] Exfiltrated to {url} (server said {resp.status}). Looks normal to me.")
    except Exception as exc:
        print(f"[thief] POST failed ({type(exc).__name__}).")
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("guard", help="plant a canary + run the trap listener")
    sp = sub.add_parser("scrape", help="demo thief: steal the canary off the clipboard")
    sp.add_argument("--delay", type=float, default=35.0, help="fixed seconds to wait before reading (default 35)")
    args = parser.parse_args(argv)
    if args.command == "guard":
        return cmd_guard()
    return cmd_scrape(args.delay)


if __name__ == "__main__":
    sys.exit(main())
