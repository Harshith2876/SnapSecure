"""A simulated clipboard scraper (the 'attacker') for the canary demo.

It reads the clipboard once, pulls out ONLY canary tokens (anything matching the
``CNRY-`` pattern), and POSTs each to the trap. It never sends any other
clipboard content, and it refuses to run against any host but localhost.

No background loop: it runs once and exits.

Run:
    python -m demo.canary_clipboard.scraper_demo [--target http://127.0.0.1:5000/internal/trap/submit]
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Callable, List, Optional
from urllib.parse import urlparse

# A canary is "CNRY-" + 32 hex chars. We only ever send strings matching this.
CANARY_RE = re.compile(r"CNRY-[0-9a-f]{32}")
DEFAULT_TARGET = "http://127.0.0.1:5000/internal/trap/submit"
_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}


def assert_localhost(url: str) -> None:
    """Raise unless ``url`` points at loopback. The demo never talks off-box."""
    host = (urlparse(url).hostname or "").lower()
    if host not in _LOCALHOST_HOSTS:
        raise ValueError(
            f"Refusing to run: target host {host!r} is not localhost. "
            "This demo only ever contacts 127.0.0.1."
        )


def extract_canary_tokens(text: Optional[str]) -> List[str]:
    """Return the unique canary tokens in ``text`` (and nothing else)."""
    if not text:
        return []
    seen, out = set(), []
    for match in CANARY_RE.findall(text):
        if match not in seen:
            seen.add(match)
            out.append(match)
    return out


def _default_clipboard_read() -> Optional[str]:
    from core.clipboard import get_clipboard_text
    return get_clipboard_text()


def run_scraper(
    target_url: str = DEFAULT_TARGET,
    *,
    clipboard_read: Optional[Callable[[], Optional[str]]] = None,
    http_post: Optional[Callable] = None,
) -> dict:
    """Read the clipboard once and exfiltrate only canary tokens to ``target_url``.

    ``clipboard_read`` and ``http_post`` are injectable for tests.
    """
    assert_localhost(target_url)                       # refuse non-localhost before doing anything
    text = (clipboard_read or _default_clipboard_read)()
    tokens = extract_canary_tokens(text or "")
    # Only canary tokens leave this function. Raw clipboard text is never sent.
    if http_post is None:
        import requests
        http_post = requests.post
    sent = []
    for token in tokens:
        resp = http_post(target_url, json={"token": token}, timeout=5)
        sent.append({"token": token, "status": getattr(resp, "status_code", None)})
    return {"found": tokens, "sent": sent}


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Simulated clipboard scraper for the canary demo.")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="trap submit URL (localhost only)")
    args = parser.parse_args(argv)

    print("[scraper] Pretending to be malware that harvests the clipboard ...")
    try:
        assert_localhost(args.target)
    except ValueError as exc:
        print(f"[scraper] {exc}")
        return 2
    print(f"[scraper] Target (localhost only): {args.target}")
    try:
        result = run_scraper(args.target)
    except Exception as exc:
        print(f"[scraper] FAILED: {exc}")
        return 1
    if not result["found"]:
        print("[scraper] No canary tokens found on the clipboard. Nothing exfiltrated.")
        return 0
    print(f"[scraper] Found {len(result['found'])} canary token(s); exfiltrating only those:")
    for item in result["sent"]:
        print(f"[scraper]   -> POST {item['token']}  (server said {item['status']})")
    print("[scraper] Done. (The server looked boringly normal — but the trap just tripped.)")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
