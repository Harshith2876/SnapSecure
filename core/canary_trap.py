"""Canary honeytoken trap: registry + alert + token helpers.

This is the trap's brain and lives in the SnapSecure process. Two sides use it:

* the clipboard honeypot engine (``core/clipboard.py``) registers a fresh canary
  here every time it plants one on the clipboard, and
* the trap HTTP endpoints (``/internal/trap/*`` in ``app.py``) look tokens up
  here when something submits one.

Under ``python run.py`` the Flask app and the ClipboardGuard run in the same
process, so both share the one ``default_registry`` directly - no HTTP hop
needed between the planter and the detector.

Design notes
------------
* In memory only. No persistence (by requirement): restart and it is empty.
  Keeps canary tokens off disk.
* A *known* token submitted to the trap logs an incident and fires the alert.
  An *unknown* token is a silent no-op, so probing random tokens reveals nothing
  and cannot flood the log.
* The alert follows the project's logging convention (a CRITICAL line, as a real
  security incident would). ``on_alert`` lets a caller plug in the existing
  SnapSecure toast/notification UI; by default the incident is logged + recorded.

Lightweight on purpose (stdlib only) so ``app.py`` can import it without pulling
in the Windows-only clipboard stack.
"""

from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger("SnapSecure.CanaryTrap")

CANARY_PREFIX = "CNRY-"
# A canary token is "CNRY-" + 32 hex chars.
CANARY_RE = re.compile(r"CNRY-[0-9a-f]{32}")


# --- token helpers ------------------------------------------------------------------

def generate_canary_token() -> str:
    """A unique canary token: ``CNRY-`` + 32 hex chars."""
    return CANARY_PREFIX + uuid4().hex


def build_decoy_secret(token: str) -> str:
    """Wrap a canary id in a believable Anthropic-style API key (the bait)."""
    return f"sk-ant-live-{token}-{secrets.token_hex(6)}"


# --- records ------------------------------------------------------------------------

@dataclass
class CanaryRecord:
    """A planted canary token and who/when it was planted for."""
    token: str
    user_id: str
    created_at: float


@dataclass
class TrapIncident:
    """A recorded exfiltration: a known canary was submitted to the trap."""
    token: str
    user_id: str
    planted_at: float
    triggered_at: float
    source_ip: str
    user_agent: str


# --- registry -----------------------------------------------------------------------

class CanaryTrapRegistry:
    def __init__(self, on_alert: Optional[Callable[[TrapIncident], None]] = None):
        self._lock = threading.RLock()
        self._tokens: Dict[str, CanaryRecord] = {}
        self._incidents: List[TrapIncident] = []
        self.on_alert = on_alert

    # planting side
    def register(self, token: str, user_id: str) -> CanaryRecord:
        """Record a freshly planted canary token, tagged with user_id + time."""
        token = (token or "").strip()
        if not token:
            raise ValueError("token is required")
        record = CanaryRecord(token=token, user_id=str(user_id), created_at=time.time())
        with self._lock:
            self._tokens[token] = record
        logger.info("Canary planted: token=%s user_id=%s", token, user_id)
        return record

    def is_registered(self, token: str) -> bool:
        with self._lock:
            return (token or "").strip() in self._tokens

    # detection side
    def submit(self, token: str, source_ip: str = "", user_agent: str = "") -> Optional[TrapIncident]:
        """Handle a submitted token.

        Returns the recorded ``TrapIncident`` when the token is a known canary
        (and fires the alert). Returns ``None`` for an unknown token, with no
        logging or other side effects.
        """
        token = (token or "").strip()
        with self._lock:
            record = self._tokens.get(token)
            if record is None:
                return None                                  # unknown: silent, no side effects
            incident = TrapIncident(
                token=token, user_id=record.user_id, planted_at=record.created_at,
                triggered_at=time.time(), source_ip=source_ip, user_agent=user_agent,
            )
            self._incidents.append(incident)
        self._fire_alert(incident)
        return incident

    def _fire_alert(self, incident: TrapIncident) -> None:
        logger.critical(
            "CANARY TRIPPED: a planted honeytoken was exfiltrated | token=%s user_id=%s "
            "source_ip=%s user_agent=%s planted_at=%s triggered_at=%s",
            incident.token, incident.user_id, incident.source_ip, incident.user_agent,
            int(incident.planted_at), int(incident.triggered_at),
        )
        if self.on_alert is not None:
            try:
                self.on_alert(incident)
            except Exception:                                # an alert sink must never break the trap
                logger.exception("Canary trap on_alert callback failed")

    # inspection
    def incidents(self) -> List[dict]:
        with self._lock:
            return [asdict(i) for i in self._incidents]

    def reset(self) -> None:
        """Clear all tokens and incidents (demo re-runs / tests)."""
        with self._lock:
            self._tokens.clear()
            self._incidents.clear()


# The single registry the SnapSecure process uses.
default_registry = CanaryTrapRegistry()


def is_known_canary_text(text: str, registry: Optional[CanaryTrapRegistry] = None) -> bool:
    """True if ``text`` carries a canary token this process planted.

    The clipboard guard uses this so it never treats its own planted decoy as a
    user secret to isolate - if it replaced the decoy, a scraper could not grab
    it and the trap would never trip.
    """
    if not text:
        return False
    registry = registry or default_registry
    return any(registry.is_registered(tok) for tok in CANARY_RE.findall(text))
