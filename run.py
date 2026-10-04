"""Single entrypoint for SnapSecure.

    python run.py

Boots the Flask web UI (scanner, batch, Live Privacy) and, on Windows, the
event-driven ScreenshotWatcher and the ClipboardGuard (secure paste). Each
background component is started best-effort: if one is unavailable on this
machine, the web UI still comes up.

No need to activate the virtual environment first: if this is started with a
Python that is not the project's .venv, it re-runs itself with .venv's Python.
"""

import os
import signal
import subprocess
import sys
import threading
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _venv_python():
    for rel in (os.path.join(".venv", "Scripts", "python.exe"), os.path.join(".venv", "bin", "python")):
        path = os.path.join(_ROOT, rel)
        if os.path.exists(path):
            return path
    return None


def _relaunch_in_venv():
    """Run this script with the project's .venv Python if we are not in it.

    `python run.py` from a plain Command Prompt (or after running the
    PowerShell-only Activate.ps1 in cmd, which does nothing there) uses the
    system Python, which lacks the project's packages (cv2, flask, ...).
    """
    venv_python = _venv_python()
    if not venv_python or os.environ.get("SNAPSECURE_NO_VENV_RELAUNCH"):
        return
    venv_dir = os.path.normcase(os.path.dirname(os.path.dirname(venv_python)))
    if os.path.normcase(os.path.abspath(sys.prefix)) == venv_dir:
        return  # already running inside .venv
    print(f" [*] Using the project's virtual environment: {venv_python}")
    env = dict(os.environ, SNAPSECURE_NO_VENV_RELAUNCH="1")
    child = subprocess.Popen([venv_python, os.path.abspath(__file__), *sys.argv[1:]], env=env)
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:
            # Ctrl+C reaches the child too (same console); wait for it to shut down.
            continue


if __name__ == "__main__":
    _relaunch_in_venv()

from app import app  # noqa: E402  (after the venv check on purpose)


def _safe_start(label, factory):
    """Construct and start a background component; never abort the app on failure."""
    try:
        component = factory()
        component.start()
        print(f" [*] {label} active")
        return component
    except Exception as exc:  # pragma: no cover - platform/deps dependent
        print(f" [!] {label} not started ({type(exc).__name__}: {exc})")
        return None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 60)
    print("      [+] SnapSecure")
    print("=" * 60)
    print(" [*] Web UI:        http://127.0.0.1:5000")
    print(" [*] Live Privacy:  http://127.0.0.1:5000/live")
    print(" [*] In-memory zero-disk RAM store active")

    components = []
    watcher_component = None

    def _make_watcher():
        nonlocal watcher_component
        from modules.screenshot_watcher import ScreenshotWatcher
        watcher = ScreenshotWatcher(host="127.0.0.1", port=5000)
        # Avoid duplicate clipboard listener lock contention with ClipboardGuard;
        # ClipboardGuard handles clipboard updates cleanly and forwards detected images.
        watcher._create_clipboard_listener_window = lambda: None
        watcher_component = watcher
        return watcher

    def _make_clipboard():
        from core.clipboard import ClipboardGuard
        on_img = (
            (lambda img: watcher_component._handle_detected_image(img, source="clipboard"))
            if watcher_component
            else None
        )
        return ClipboardGuard(
            on_toast_callback=lambda msg, lvl: print(f" [*] [CLIPBOARD {lvl.upper()}]: {msg}"),
            on_status_change=lambda status: print(f" [*] [CLIPBOARD STATUS]: {status}"),
            on_secret_intercepted=lambda dtype, text: print(
                f" [*] [CLIPBOARD INTERCEPT]: {dtype} protected in RAM buffer. Press Ctrl+Alt+V to paste."
            ),
            on_image_detected=on_img,
        )

    components.append(_safe_start("Screenshot watcher (PrtScn / Win+Shift+S / Snipping Tool)", _make_watcher))
    components.append(_safe_start("Clipboard Guard (secure paste)", _make_clipboard))

    # Load OCR/NLP models once in the background so the first scan or batch
    # does not wait for them. One-off work at startup; nothing runs afterwards.
    def _warm_models():
        from app import _ensure_models_warm
        started = time.perf_counter()
        _ensure_models_warm()
        print(f" [*] Models ready ({time.perf_counter() - started:.1f}s)")

    threading.Thread(target=_warm_models, name="SnapSecureWarmup", daemon=True).start()
    print("=" * 60)
    print(" Press Ctrl+C to exit.\n")

    def handle_shutdown(signum=None, frame=None):
        print("\n[SnapSecure] Shutting down...")
        for component in components:
            if component is not None:
                try:
                    component.stop()
                except Exception:
                    pass
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    try:
        signal.signal(signal.SIGTERM, handle_shutdown)
    except (ValueError, AttributeError):
        pass

    try:
        # use_reloader=False so background threads are not duplicated.
        app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
    except (KeyboardInterrupt, SystemExit):
        handle_shutdown()


if __name__ == "__main__":
    main()
