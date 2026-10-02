"""Single entrypoint runner for SnapSecure.

Boots the Flask server, event-driven ScreenshotWatcher, and ClipboardGuard
concurrently in warm idle mode (~0% idle CPU, zero disk writes).
"""

import signal
import sys
import threading
import time

from app import app
from modules.screenshot_watcher import ScreenshotWatcher
from core.clipboard import ClipboardGuard

def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 60)
    print("      [+] SnapSecure Zero-Disk Surveillance Engine")
    print("=" * 60)
    print(" [*] In-memory zero-disk RAM store active")
    print(" [*] Event-driven Windows screenshot watcher initialized")
    print(" [*] Listening for PrtScn / Win+Shift+S / Snipping Tool events")
    print(" [*] Lazy analysis on notification click (0% idle CPU)")
    print(" [*] Web UI: http://127.0.0.1:5000")
    print("=" * 60)
    print(" Press Ctrl+C to safely exit.\n")

    watcher = ScreenshotWatcher(host="127.0.0.1", port=5000)
    watcher.start()

    # --- Added: Initialize and start ClipboardGuard ---
    clipboard_guard = ClipboardGuard(
        on_toast_callback=lambda msg, lvl: print(f"[*] [CLIPBOARD {lvl.upper()}]: {msg}"),
        on_status_change=lambda status: print(f"[*] [CLIPBOARD STATUS]: {status}")
    )
    clipboard_guard.start()
    print(" [*] Clipboard Guard active and listening for sensitive data")
    # --------------------------------------------------

    def handle_shutdown(signum=None, frame=None):
        print("\n[SnapSecure] Shutting down surveillance watcher and clipboard guard...")
        watcher.stop()
        clipboard_guard.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    try:
        # Start Flask with use_reloader=False to prevent duplicate watcher threads
        app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
    except (KeyboardInterrupt, SystemExit):
        handle_shutdown()


if __name__ == "__main__":
    main()