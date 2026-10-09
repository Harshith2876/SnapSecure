"""Plant a unique clipboard canary and register it with the trap.

A canary token is ``CNRY-<uuid4 hex>``. The thing actually written to the
clipboard is a decoy that *looks like a real API key* (so a scraper believes it
is worth stealing) with the canary id embedded in it:

    sk-ant-live-CNRY-ab12...ef-9f3c1d7b22aa

The scraper later extracts the ``CNRY-...`` part and submits it to the trap.

Run:
    python -m demo.canary_clipboard.plant --user-id alice [--server http://127.0.0.1:5000]
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, Optional
from urllib.parse import urlparse

# Token helpers live in core (shared with the clipboard honeypot engine).
from core.canary_trap import build_decoy_secret, generate_canary_token

DEFAULT_SERVER = "http://127.0.0.1:5000"
_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _assert_localhost(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if host not in _LOCALHOST_HOSTS:
        raise ValueError(
            f"Refusing to talk to {host!r}: this demo only ever contacts localhost."
        )


def _default_register(server: str, token: str, user_id: str) -> None:
    """Register the token with the trap service over localhost HTTP."""
    import requests
    _assert_localhost(server)
    resp = requests.post(
        f"{server.rstrip('/')}/internal/trap/register",
        json={"token": token, "user_id": user_id}, timeout=5,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"trap registration failed ({resp.status_code})")


def _default_clipboard_write(text: str) -> bool:
    """Write to the OS clipboard using SnapSecure's existing clipboard helper."""
    from core.clipboard import set_clipboard_text
    return bool(set_clipboard_text(text))


def plant_clipboard_canary(
    user_id: str,
    *,
    server: str = DEFAULT_SERVER,
    register_fn: Optional[Callable[[str, str], None]] = None,
    clipboard_write: Optional[Callable[[str], object]] = None,
) -> dict:
    """Generate a canary, register it with the trap, and put the decoy on the clipboard.

    ``register_fn(token, user_id)`` and ``clipboard_write(text)`` are injectable
    so tests never need a live server or a real clipboard.
    """
    token = generate_canary_token()
    decoy = build_decoy_secret(token)
    (register_fn or (lambda t, u: _default_register(server, t, u)))(token, user_id)
    (clipboard_write or _default_clipboard_write)(decoy)
    return {"token": token, "user_id": str(user_id), "decoy_secret": decoy, "created_at": time.time()}


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plant a clipboard canary and register it with the trap.")
    parser.add_argument("--user-id", required=True, help="who this canary is planted for")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="trap service base URL (localhost only)")
    args = parser.parse_args(argv)

    print(f"[plant] Generating a unique canary for user_id={args.user_id!r} ...")
    try:
        result = plant_clipboard_canary(args.user_id, server=args.server)
    except Exception as exc:
        print(f"[plant] FAILED: {exc}")
        return 1
    print(f"[plant] Canary token : {result['token']}")
    print(f"[plant] Decoy secret : {result['decoy_secret']}  (looks like a real API key)")
    print(f"[plant] Registered with the trap at {args.server}")
    print("[plant] Decoy written to the clipboard. Bait is set.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
