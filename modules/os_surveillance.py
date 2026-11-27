"""OS-level surveillance hooks for SnapSecure (Win32 display affinity, Ghost HUD, privacy shield).

All functions are safe on non-Windows platforms, headless CI environments, and
invalid/stale window handles. Notifications use cooldown deduplication to avoid
spamming the user on repeated triggers.
"""

import ctypes
import logging
import sys
import threading
import time
from typing import Dict, Optional, Tuple

logger = logging.getLogger("snapsecure.os_surveillance")

GA_ROOT = 2
WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

_NOTIFY_LOCK = threading.Lock()
_LAST_NOTIFICATIONS: Dict[Tuple[str, str], float] = {}


def _is_windows() -> bool:
    return sys.platform == "win32"


def get_root_hwnd(hwnd: Optional[int]) -> Optional[int]:
    """Validate a Win32 HWND and resolve it to its top-level root window handle."""
    if not _is_windows() or not hwnd:
        return None
    try:
        hwnd_int = int(hwnd)
    except (TypeError, ValueError):
        return None
    if hwnd_int <= 0:
        return None

    try:
        user32 = ctypes.windll.user32
        if not user32.IsWindow(hwnd_int):
            return None
        root = int(user32.GetAncestor(hwnd_int, GA_ROOT) or 0)
        if root > 0 and user32.IsWindow(root):
            return root
        return hwnd_int
    except Exception as exc:
        logger.debug("get_root_hwnd failed for %r: %s", hwnd, exc)
        return None


def set_window_display_affinity(hwnd: Optional[int], exclude_from_capture: bool = True) -> bool:
    """Apply WDA_EXCLUDEFROMCAPTURE (or WDA_NONE) safely to a validated root HWND."""
    root_hwnd = get_root_hwnd(hwnd)
    if root_hwnd is None:
        return False

    affinity = WDA_EXCLUDEFROMCAPTURE if exclude_from_capture else WDA_NONE
    try:
        user32 = ctypes.windll.user32
        return bool(user32.SetWindowDisplayAffinity(root_hwnd, affinity))
    except Exception as exc:
        logger.debug("SetWindowDisplayAffinity failed for hwnd=%s: %s", root_hwnd, exc)
        return False


def _should_emit_notification(kind: str, title: str, message: str, cooldown_seconds: float) -> bool:
    """Rate-limit identical notifications within cooldown_seconds."""
    now = time.monotonic()
    key = (kind, f"{title}|{message}")
    with _NOTIFY_LOCK:
        last = _LAST_NOTIFICATIONS.get(key)
        if last is not None and (now - last) < max(0.0, float(cooldown_seconds)):
            return False
        _LAST_NOTIFICATIONS[key] = now
        return True


def show_ghost_hud(title: str, message: str, cooldown_seconds: float = 3.0) -> bool:
    """Emit a non-spammy Ghost HUD status notification."""
    if not _should_emit_notification("ghost_hud", title, message, cooldown_seconds):
        return False
    logger.info("[Ghost HUD] %s: %s", title, message)
    return True


def show_privacy_shield(
    title: str,
    message: str,
    alpha: float = 0.80,
    cooldown_seconds: float = 2.0,
) -> bool:
    """Trigger a non-spammy privacy shield warning."""
    if not _should_emit_notification("privacy_shield", title, message, cooldown_seconds):
        return False
    logger.warning("[Privacy Shield alpha=%.2f] %s: %s", float(alpha), title, message)
    return True


def reset_notification_cooldowns() -> None:
    """Clear notification rate-limit state (intended for unit tests)."""
    with _NOTIFY_LOCK:
        _LAST_NOTIFICATIONS.clear()
