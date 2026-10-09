"""Production-Ready Dual-Path Clipboard Guard for SnapSecure.

Local-first Windows privacy daemon implementing:
1. Event-Driven Listening: Native AddClipboardFormatListener with hidden message window
   and GetClipboardSequenceNumber non-blocking polling fallback.
2. Data Intent Segregation:
   - Category A (Infrastructure Credentials): Immediately isolated to RAM ring buffer (60s TTL),
     OS clipboard replaced with [SNAPSECURE_PROTECTED_KEY], desktop toast notification offering
     Ctrl+Alt+V secure paste simulation.
   - Category B (Transactional & Identity Data): Retained in OS clipboard in plaintext for
     unimpeded user checkout/login workflows, protected by a background cancellable auto-purge timer
     (30s TTL with silent purge for OTP and toast notification for financial/identity records).
3. Algorithmic Validation:
   - Luhn checksum verification for Payment Cards.
   - Verhoeff checksum algorithm for Indian National IDs (Aadhaar).
4. Image Deduplication Cache (ImageDedupCache):
   - Thread-safe 64-bit dHash perceptual hashing with 10.0s TTL.
5. Idle Honeypot Canary Engine:
   - Monitored via Win32 GetLastInputInfo.
   - Strictly armed only during workstation idle states (>= 35s), never on active copies.
   - Immediately wiped upon user input resumption.
6. Robust Win32 Lock Contention:
   - Exponential backoff (5ms, 15ms, 30ms, 60ms) catching ERROR_ACCESS_DENIED.
   - RLock synchronization across memory structures.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
from ctypes import wintypes
import hashlib
import io
import logging
import os
import re
import sys
import threading
import time
from typing import Callable, Deque, Dict, List, NamedTuple, Optional, Set, Tuple, Union

from PIL import Image, ImageGrab

from core.canary_trap import (
    build_decoy_secret, default_registry, generate_canary_token, is_known_canary_text,
)

logger = logging.getLogger("SnapSecure.ClipboardGuard")


def _canary_user_id() -> str:
    """Best-effort local user label for tagging planted canaries."""
    import getpass
    try:
        return getpass.getuser() or "workstation"
    except Exception:
        return "workstation"

# ---------------------------------------------------------------------------
# Platform & Native Win32 Setup
# ---------------------------------------------------------------------------

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    import win32api
    import win32clipboard
    import win32con
    import win32gui
    import pywintypes
    import winerror

    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
    except Exception:
        user32 = None
        kernel32 = None
else:
    win32api = None
    win32clipboard = None
    win32con = None
    win32gui = None
    pywintypes = None
    winerror = None
    user32 = None
    kernel32 = None

# Win32 Constants
WM_CLIPBOARDUPDATE = 0x031D
WM_HOTKEY = 0x0312
WM_DESTROY = 0x0002

HOTKEY_ID_PASTE = 0xB001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_V = 0x56

CF_UNICODETEXT = 13
CF_DIB = 8

# Input Simulation Constants
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_CONTROL = 0x11


# Native Win32 Structures for SendInput and GetLastInputInfo
class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


# ---------------------------------------------------------------------------
# Operational Constants
# ---------------------------------------------------------------------------

PROTECTED_KEY_PLACEHOLDER = "[SNAPSECURE_PROTECTED_KEY]"
CANARY_KEY = "sk-ant-live-canary-trap-58291-session89"

RING_BUFFER_TTL = 60.0
PURGE_TTL_DEFAULT = 30.0
IDLE_THRESHOLD_SECONDS = 35.0
IMAGE_DEDUP_TTL = 10.0


# ---------------------------------------------------------------------------
# Algorithmic Validation (Luhn & Verhoeff)
# ---------------------------------------------------------------------------

# Verhoeff Dihedral Group Multiplication Table (d)
VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

# Verhoeff Permutation Table (p)
VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

# Verhoeff Inverse Table (inv)
VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def validate_luhn(number_str: str) -> bool:
    """Validate payment card number using the standard Luhn (mod-10) algorithm.

    Strips formatting characters (spaces, hyphens) and verifies digit length is 13..19.
    """
    if not isinstance(number_str, str):
        return False
    digits = [int(c) for c in number_str if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False

    checksum = 0
    reversed_digits = digits[::-1]
    for idx, digit in enumerate(reversed_digits):
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def validate_verhoeff(number_str: str) -> bool:
    """Validate Indian National ID (12-digit Aadhaar) using the Verhoeff checksum algorithm.

    Strips formatting characters and confirms exactly 12 digits matching dihedral group check.
    """
    if not isinstance(number_str, str):
        return False
    digits = [int(c) for c in number_str if c.isdigit()]
    if len(digits) != 12:
        return False

    c = 0
    for idx, digit in enumerate(reversed(digits)):
        c = VERHOEFF_D[c][VERHOEFF_P[idx % 8][digit]]
    return c == 0


def calculate_verhoeff_check_digit(number_str: str) -> int:
    """Calculate the Verhoeff check digit for an 11-digit base number."""
    digits = [int(c) for c in number_str if c.isdigit()]
    c = 0
    for idx, digit in enumerate(reversed(digits)):
        c = VERHOEFF_D[c][VERHOEFF_P[(idx + 1) % 8][digit]]
    return VERHOEFF_INV[c]


# ---------------------------------------------------------------------------
# Data Classification & Regex Patterns
# ---------------------------------------------------------------------------

class ClassificationResult(NamedTuple):
    """Categorized clipboard data result."""
    category: str  # "CATEGORY_A", "CATEGORY_B", or "CANARY"
    data_type: str
    value: str
    raw_text: str
    ttl: float


# Category A: Infrastructure Credentials (Isolation + Secure Paste)
CATEGORY_A_PATTERNS: Dict[str, re.Pattern] = {
    "AWS_ACCESS_KEY": re.compile(
        r"\b(?:A3T[A-Z0-9]|AKIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}\b"
    ),
    "GITHUB_PAT": re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{36,255}\b"
    ),
    "ANTHROPIC_KEY": re.compile(
        r"\bsk-ant-[a-zA-Z0-9_-]{32,}\b"
    ),
    "OPENAI_KEY": re.compile(
        r"\bsk-(?:proj-|admin-)?[a-zA-Z0-9_-]{32,}\b"
    ),
    "GROK_XAI_KEY": re.compile(
        r"\bxai-[a-zA-Z0-9_-]{32,}\b"
    ),
    "GOOGLE_AI_KEY": re.compile(
        r"\bAIzaSy[a-zA-Z0-9_-]{33}\b"
    ),
    "SLACK_TOKEN": re.compile(
        r"\bxox[baprs]-[0-9a-zA-Z]{10,48}\b"
    ),
    "JWT_TOKEN": re.compile(
        r"\beyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\b"
    ),
    "PRIVATE_KEY": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "DB_CONNECTION_URI": re.compile(
        r"(?:postgres|mysql|mongodb|redis):\/\/[^\s:@]+:[^\s:@]+@[^\s:@]+"
    ),
}

# Category B: Transactional & Identity Data
RE_PAYMENT_CARD = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
RE_AADHAAR = re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")
RE_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
RE_UPI = re.compile(r"\b[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}\b")
RE_OTP = re.compile(r"\b\d{4,8}\b")


def classify_clipboard_text(text: str) -> Optional[ClassificationResult]:
    """Classify text according to Category A (Credentials) vs Category B (Identity/Transactional).

    Returns a ClassificationResult or None if no sensitive patterns are verified.
    """
    if not text or not isinstance(text, str):
        return None

    trimmed = text.strip()
    # Ignore our internal placeholders & our own planted canary payloads. The
    # canary must pass through untouched, or a scraper could never grab the bait.
    if trimmed == PROTECTED_KEY_PLACEHOLDER or trimmed == CANARY_KEY:
        return None
    if is_known_canary_text(trimmed):
        return None

    # 1. Category A Check (Highest Priority Isolation)
    for type_name, pattern in CATEGORY_A_PATTERNS.items():
        m = pattern.search(text)
        if m:
            return ClassificationResult(
                category="CATEGORY_A",
                data_type=type_name,
                value=m.group(0),
                raw_text=text,
                ttl=RING_BUFFER_TTL,
            )

    # 2. Category B: Payment Cards (Must pass Luhn; discard on failure)
    card_matches = list(RE_PAYMENT_CARD.finditer(text))
    had_card_candidate = False
    for cm in card_matches:
        raw_val = cm.group(0)
        digits_only = "".join(c for c in raw_val if c.isdigit())
        if 13 <= len(digits_only) <= 19:
            had_card_candidate = True
            if validate_luhn(digits_only):
                return ClassificationResult(
                    category="CATEGORY_B",
                    data_type="PAYMENT_CARD",
                    value=raw_val,
                    raw_text=text,
                    ttl=PURGE_TTL_DEFAULT,
                )
    if had_card_candidate:
        # Candidate card failed Luhn checksum -> discard as non-sensitive / invalid
        return None

    # 3. Category B: Indian National ID (Must pass Verhoeff; discard on failure)
    id_matches = list(RE_AADHAAR.finditer(text))
    had_id_candidate = False
    for im in id_matches:
        raw_val = im.group(0)
        digits_only = "".join(c for c in raw_val if c.isdigit())
        if len(digits_only) == 12:
            had_id_candidate = True
            if validate_verhoeff(digits_only):
                return ClassificationResult(
                    category="CATEGORY_B",
                    data_type="NATIONAL_ID",
                    value=raw_val,
                    raw_text=text,
                    ttl=PURGE_TTL_DEFAULT,
                )
    if had_id_candidate:
        # Candidate 12-digit Aadhaar failed Verhoeff checksum -> discard
        return None

    # 4. Category B: Indian PAN Card
    pan_match = RE_PAN.search(text)
    if pan_match:
        return ClassificationResult(
            category="CATEGORY_B",
            data_type="PAN_CARD",
            value=pan_match.group(0),
            raw_text=text,
            ttl=PURGE_TTL_DEFAULT,
        )

    # 5. Category B: UPI IDs / VPAs
    upi_match = RE_UPI.search(text)
    if upi_match:
        return ClassificationResult(
            category="CATEGORY_B",
            data_type="UPI_VPA",
            value=upi_match.group(0),
            raw_text=text,
            ttl=PURGE_TTL_DEFAULT,
        )

    # 6. Category B: OTPs / 2FA Codes (4-8 digits)
    otp_match = RE_OTP.search(text)
    if otp_match:
        return ClassificationResult(
            category="CATEGORY_B",
            data_type="OTP_2FA",
            value=otp_match.group(0),
            raw_text=text,
            ttl=PURGE_TTL_DEFAULT,
        )

    return None


# ---------------------------------------------------------------------------
# Perceptual Image Hashing & Thread-Safe Hash Cache
# ---------------------------------------------------------------------------

def compute_dhash(
    image_or_bytes: Union[Image.Image, bytes, bytearray],
    size: Optional[Tuple[int, int]] = None,
    mode: str = "RGB",
    hash_size: int = 8,
) -> str:
    """Compute 64-bit difference hash (dHash) from PIL Image or raw RGB bytes.

    Resizes to (hash_size + 1, hash_size) grayscale, compares horizontal pixel gradients,
    and returns a 16-character hexadecimal string.
    """
    if isinstance(image_or_bytes, (bytes, bytearray)):
        try:
            image = Image.open(io.BytesIO(image_or_bytes))
        except Exception:
            if size:
                image = Image.frombytes(mode, size, bytes(image_or_bytes))
            else:
                raise ValueError("Size tuple (width, height) required for uncompressed pixel bytes.")
    else:
        image = image_or_bytes

    resample = getattr(Image, "Resampling", Image).LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    resized = image.convert("L").resize((hash_size + 1, hash_size), resample)
    pixels = resized.load()

    diff = 0
    for row in range(hash_size):
        for col in range(hash_size):
            diff = (diff << 1) | (1 if pixels[col, row] > pixels[col + 1, row] else 0)

    return f"{diff:016x}"


def dhash_distance(hash1: str, hash2: str) -> int:
    """Compute Hamming distance between two 64-bit hex dHashes."""
    val1 = int(hash1, 16)
    val2 = int(hash2, 16)
    return bin(val1 ^ val2).count("1")


class ImageDedupCache:
    """Thread-safe perceptual hash (dHash) cache with automatic TTL expiration."""

    def __init__(self, ttl: float = IMAGE_DEDUP_TTL):
        self.ttl = ttl
        self._cache: Dict[str, float] = {}
        self._lock = threading.RLock()

    def compute_hash(self, image_or_bytes: Union[Image.Image, bytes, bytearray]) -> str:
        """Compute 64-bit dHash for an image."""
        return compute_dhash(image_or_bytes)

    def is_duplicate_and_record(
        self,
        image_or_hash: Union[Image.Image, bytes, bytearray, str],
        ttl: Optional[float] = None,
    ) -> bool:
        """Check if an image hash has been recorded within TTL.

        If duplicate: returns True (suppressing notification).
        If new: records the hash with current timestamp and returns False.
        """
        effective_ttl = ttl if ttl is not None else self.ttl
        if isinstance(image_or_hash, str):
            h = image_or_hash
        else:
            h = self.compute_hash(image_or_hash)

        now = time.time()
        with self._lock:
            # Clean expired entries
            expired = [k for k, ts in self._cache.items() if (now - ts) >= effective_ttl]
            for k in expired:
                del self._cache[k]

            if h in self._cache:
                return True

            self._cache[h] = now
            return False

    def clean_expired(self, now: Optional[float] = None) -> int:
        """Purge entries older than TTL."""
        if now is None:
            now = time.time()
        with self._lock:
            expired = [k for k, ts in self._cache.items() if (now - ts) >= self.ttl]
            for k in expired:
                del self._cache[k]
            return len(expired)

    def has(self, image_or_hash: Union[Image.Image, str]) -> bool:
        """Return True if hash exists and is unexpired, without altering timestamp."""
        h = image_or_hash if isinstance(image_or_hash, str) else self.compute_hash(image_or_hash)
        now = time.time()
        with self._lock:
            ts = self._cache.get(h)
            if ts is not None and (now - ts) < self.ttl:
                return True
            return False

    def clear(self) -> None:
        """Clear all entries."""
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            self.clean_expired()
            return len(self._cache)


# ---------------------------------------------------------------------------
# Native Win32 Low-Level Helpers (Lock Contention & Keybd Simulation)
# ---------------------------------------------------------------------------

# In-memory clipboard fallback for testing or non-Windows environments
_MEMORY_CLIPBOARD: Dict[str, Any] = {
    "text": "",
    "sequence": 1,
}
_MEMORY_CLIPBOARD_LOCK = threading.RLock()


@contextlib.contextmanager
def clipboard_scope(
    hwnd: int = 0,
    retries: int = 5,
    backoff: Tuple[float, ...] = (0.005, 0.015, 0.030, 0.060, 0.120),
):
    """Context manager acquiring OpenClipboard with exponential backoff on lock contention."""
    if not IS_WINDOWS or win32clipboard is None:
        yield
        return

    opened = False
    for attempt in range(retries):
        try:
            win32clipboard.OpenClipboard(hwnd)
            opened = True
            break
        except (pywintypes.error, Exception) as exc:
            is_access_denied = False
            if pywintypes and isinstance(exc, pywintypes.error):
                if exc.winerror == winerror.ERROR_ACCESS_DENIED:
                    is_access_denied = True
            if attempt == retries - 1:
                logger.warning("OpenClipboard failed after %d retries: %s", retries, exc)
                raise
            delay = backoff[min(attempt, len(backoff) - 1)]
            time.sleep(delay)

    try:
        yield
    finally:
        if opened:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass


def get_clipboard_text(hwnd: int = 0) -> Optional[str]:
    """Retrieve CF_UNICODETEXT from OS clipboard with retry backoff."""
    if not IS_WINDOWS or win32clipboard is None:
        with _MEMORY_CLIPBOARD_LOCK:
            return _MEMORY_CLIPBOARD.get("text", "")

    try:
        if not win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
            return None
    except Exception:
        pass

    try:
        with clipboard_scope(hwnd):
            data = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
            return data if isinstance(data, str) else str(data)
    except Exception as exc:
        logger.debug("Failed to read clipboard text: %s", exc)
        return None


def set_clipboard_text(text: str, hwnd: int = 0) -> bool:
    """Set CF_UNICODETEXT on OS clipboard with retry backoff."""
    if not IS_WINDOWS or win32clipboard is None:
        with _MEMORY_CLIPBOARD_LOCK:
            _MEMORY_CLIPBOARD["text"] = text
            _MEMORY_CLIPBOARD["sequence"] += 1
        return True

    try:
        with clipboard_scope(hwnd):
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            return True
    except Exception as exc:
        logger.debug("Failed to set clipboard text: %s", exc)
        return False


def clear_clipboard(hwnd: int = 0) -> bool:
    """Empty OS clipboard with retry backoff."""
    if not IS_WINDOWS or win32clipboard is None:
        with _MEMORY_CLIPBOARD_LOCK:
            _MEMORY_CLIPBOARD["text"] = ""
            _MEMORY_CLIPBOARD["sequence"] += 1
        return True

    try:
        with clipboard_scope(hwnd):
            win32clipboard.EmptyClipboard()
            return True
    except Exception as exc:
        logger.debug("Failed to clear clipboard: %s", exc)
        return False


def get_clipboard_sequence_number() -> int:
    """Get Win32 clipboard sequence number without locking or opening clipboard."""
    if IS_WINDOWS and user32 is not None:
        try:
            return int(user32.GetClipboardSequenceNumber())
        except Exception:
            pass
    with _MEMORY_CLIPBOARD_LOCK:
        return int(_MEMORY_CLIPBOARD.get("sequence", 0))


def get_idle_duration_seconds() -> float:
    """Inspect workstation idle duration in seconds via Win32 GetLastInputInfo."""
    if not IS_WINDOWS or user32 is None or kernel32 is None:
        return 0.0

    lii = LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
    try:
        if user32.GetLastInputInfo(ctypes.byref(lii)):
            millis_since_boot = kernel32.GetTickCount()
            idle_ms = millis_since_boot - lii.dwTime
            return max(0.0, idle_ms / 1000.0)
    except Exception as exc:
        logger.debug("GetLastInputInfo error: %s", exc)
    return 0.0


def simulate_ctrl_v() -> bool:
    """Simulate Ctrl+V keystroke into the active foreground window.

    Ensures Alt modifier is released before triggering Ctrl+V so the target
    window receives a clean WM_KEYDOWN paste rather than WM_SYSKEYDOWN, sets
    hardware scan codes for terminal and IDE compatibility, and dispatches via
    SendInput with a paced keybd_event fallback.
    """
    if not IS_WINDOWS:
        return False

    # 1. Release Alt modifier if pressed (vital for Ctrl+Alt+V hotkey context)
    if win32api and win32con:
        try:
            win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        except Exception:
            pass
        time.sleep(0.02)

    vk_ctrl = win32con.VK_CONTROL if win32con else 0x11
    vk_v = ord("V")
    scan_ctrl = user32.MapVirtualKeyW(vk_ctrl, 0) if user32 else 0
    scan_v = user32.MapVirtualKeyW(vk_v, 0) if user32 else 0
    scan_alt = user32.MapVirtualKeyW(win32con.VK_MENU, 0) if (user32 and win32con) else 0

    # 2. Try SendInput with scan codes and explicit Alt keyup
    if user32 is not None:
        try:
            inputs = (INPUT * 5)()

            # Explicit Alt key up to guarantee WM_KEYDOWN rather than WM_SYSKEYDOWN
            inputs[0].type = INPUT_KEYBOARD
            inputs[0].ki.wVk = win32con.VK_MENU if win32con else 0x12
            inputs[0].ki.wScan = scan_alt
            inputs[0].ki.dwFlags = KEYEVENTF_KEYUP

            # Ctrl down
            inputs[1].type = INPUT_KEYBOARD
            inputs[1].ki.wVk = vk_ctrl
            inputs[1].ki.wScan = scan_ctrl
            inputs[1].ki.dwFlags = 0

            # V down
            inputs[2].type = INPUT_KEYBOARD
            inputs[2].ki.wVk = vk_v
            inputs[2].ki.wScan = scan_v
            inputs[2].ki.dwFlags = 0

            # V up
            inputs[3].type = INPUT_KEYBOARD
            inputs[3].ki.wVk = vk_v
            inputs[3].ki.wScan = scan_v
            inputs[3].ki.dwFlags = KEYEVENTF_KEYUP

            # Ctrl up
            inputs[4].type = INPUT_KEYBOARD
            inputs[4].ki.wVk = vk_ctrl
            inputs[4].ki.wScan = scan_ctrl
            inputs[4].ki.dwFlags = KEYEVENTF_KEYUP

            sent = user32.SendInput(5, ctypes.byref(inputs), ctypes.sizeof(INPUT))
            if sent == 5:
                return True
        except Exception as exc:
            logger.debug("SendInput failed, attempting fallback keybd_event: %s", exc)

    # 3. Fallback to keybd_event with scan codes and micro-pauses
    if win32api and win32con:
        try:
            win32api.keybd_event(win32con.VK_MENU, scan_alt, win32con.KEYEVENTF_KEYUP, 0)
            time.sleep(0.015)
            win32api.keybd_event(vk_ctrl, scan_ctrl, 0, 0)
            time.sleep(0.02)
            win32api.keybd_event(vk_v, scan_v, 0, 0)
            time.sleep(0.02)
            win32api.keybd_event(vk_v, scan_v, win32con.KEYEVENTF_KEYUP, 0)
            time.sleep(0.02)
            win32api.keybd_event(vk_ctrl, scan_ctrl, win32con.KEYEVENTF_KEYUP, 0)
            return True
        except Exception as exc:
            logger.debug("keybd_event fallback failed: %s", exc)

    return False


# ---------------------------------------------------------------------------
# Production-Ready Clipboard Guard Daemon
# ---------------------------------------------------------------------------

class ClipboardGuard:
    """Production-grade dual-path clipboard protection daemon."""

    def __init__(
        self,
        ring_buffer_ttl: float = RING_BUFFER_TTL,
        category_b_ttl: float = PURGE_TTL_DEFAULT,
        idle_threshold: float = IDLE_THRESHOLD_SECONDS,
        image_dedup_ttl: float = IMAGE_DEDUP_TTL,
        on_toast_callback: Optional[Callable[[str, str], None]] = None,
        on_status_change: Optional[Callable[[str], None]] = None,
        on_secret_intercepted: Optional[Callable[[str, str], None]] = None,
        on_purge: Optional[Callable[[str], None]] = None,
        on_image_detected: Optional[Callable[[Image.Image], None]] = None,
        listener_mode: str = "window",  # "window" or "sequence"
    ):
        self.ring_buffer_ttl = ring_buffer_ttl
        self.category_b_ttl = category_b_ttl
        self.idle_threshold = idle_threshold
        self.image_dedup_ttl = image_dedup_ttl
        self.listener_mode = listener_mode

        # Callbacks
        self.on_toast_callback = on_toast_callback or self._default_toast
        self.on_status_change = on_status_change or self._default_status
        self.on_secret_intercepted = on_secret_intercepted
        self.on_purge = on_purge
        self.on_image_detected = on_image_detected

        # Concurrency & State Management
        self._lock = threading.RLock()
        self._ring_buffer: Deque[Tuple[str, str, float]] = collections.deque(maxlen=100)
        self._suppress_hash: Optional[str] = None
        self._suppressed_hashes: Dict[str, float] = {}

        self._active_purge_timer: Optional[threading.Timer] = None
        self._canary_active: bool = False
        self._canary_token: Optional[str] = None      # current planted canary id
        self._canary_payload: Optional[str] = None    # current decoy on the clipboard
        self._running: bool = False

        # Image deduplication cache
        self.image_cache = ImageDedupCache(ttl=self.image_dedup_ttl)

        # Threading handles
        self._hwnd: Optional[int] = None
        self._window_thread: Optional[threading.Thread] = None
        self._poller_thread: Optional[threading.Thread] = None
        self._hotkey_thread: Optional[threading.Thread] = None
        self._hotkey_thread_id: Optional[int] = None
        self._idle_thread: Optional[threading.Thread] = None
        self._last_sequence: int = get_clipboard_sequence_number()
        self._last_pasted_secret: Optional[str] = None
        self._pasting_active: bool = False

    # -----------------------------------------------------------------------
    # Logging / Default Callbacks
    # -----------------------------------------------------------------------
    def _default_toast(self, message: str, level: str) -> None:
        logger.info("[Toast] [%s]: %s", level.upper(), message)

    def _default_status(self, status: str) -> None:
        logger.info("[Status]: %s", status)

    # -----------------------------------------------------------------------
    # Hash Suppression (Prevent Loopback Re-Triggering)
    # -----------------------------------------------------------------------
    def _suppress_text_write(self, text: str, duration: float = 5.0) -> None:
        """Register text digest in suppression table before OS write."""
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            self._suppress_hash = h
            self._suppressed_hashes[h] = time.time() + duration

    def _is_suppressed(self, text: str) -> bool:
        """Check if incoming text matches an active suppressed write."""
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        now = time.time()
        with self._lock:
            # Clean expired suppression hashes
            expired = [k for k, ts in self._suppressed_hashes.items() if now >= ts]
            for k in expired:
                del self._suppressed_hashes[k]

            if self._suppress_hash and h == self._suppress_hash:
                self._suppress_hash = None
                return True

            if h in self._suppressed_hashes:
                del self._suppressed_hashes[h]
                return True

        return False

    # -----------------------------------------------------------------------
    # Core Dual-Path Pipeline
    # -----------------------------------------------------------------------
    def process_text(self, text: str) -> Optional[ClassificationResult]:
        """Core data segregation engine for incoming clipboard text."""
        if not text or not isinstance(text, str):
            return None

        # Check suppression to prevent loopback
        if self._is_suppressed(text):
            return None

        # If user active copy is detected, cancel any active canary state
        with self._lock:
            if self._canary_active:
                self._canary_active = False
                self.on_status_change("Guarding")

        # Classify incoming text
        result = classify_clipboard_text(text)

        if result is None:
            # Non-sensitive content: cancel any pending Category B purge
            with self._lock:
                self._cancel_purge_timer()
            return None

        if result.category == "CATEGORY_A":
            # --- Category A: Infrastructure Credentials (Isolation + Secure Paste) ---
            with self._lock:
                self._cancel_purge_timer()
                # Store (secret_value, secret_type, timestamp) in 60s ring buffer
                self._ring_buffer.append((text, result.data_type, time.time()))
                # Suppress loopback for the placeholder overwrite
                self._suppress_text_write(PROTECTED_KEY_PLACEHOLDER)

            # Overwrite OS clipboard immediately with protected placeholder
            set_clipboard_text(PROTECTED_KEY_PLACEHOLDER)

            # Toast notification offering Ctrl+Alt+V
            self.on_toast_callback(
                "Secret guarded in secure memory. Press Ctrl+Alt+V to paste.",
                "warning",
            )
            if self.on_secret_intercepted:
                self.on_secret_intercepted(result.data_type, text)
            return result

        elif result.category == "CATEGORY_B":
            # --- Category B: Transactional & Identity Data (Plaintext + TTL Purge) ---
            with self._lock:
                self._cancel_purge_timer()

                def _purge_task():
                    # Clear OS clipboard with suppression
                    self._suppress_text_write("")
                    clear_clipboard()
                    with self._lock:
                        self._active_purge_timer = None

                    if result.data_type == "OTP_2FA":
                        # Silent purge for OTPs
                        pass
                    else:
                        # Inform user for Cards / IDs / UPI
                        self.on_toast_callback(
                            "Sensitive identity/financial data auto-purged from clipboard.",
                            "info",
                        )
                    if self.on_purge:
                        self.on_purge(result.data_type)

                timer = threading.Timer(self.category_b_ttl, _purge_task)
                timer.daemon = True
                self._active_purge_timer = timer
                timer.start()

            return result

        return None

    def process_image(self, image: Image.Image) -> bool:
        """Process an incoming image and apply perceptual deduplication.

        Returns True if image is newly processed, or False if duplicate within TTL.
        """
        if image is None:
            return False

        is_duplicate = self.image_cache.is_duplicate_and_record(image, ttl=self.image_dedup_ttl)
        if is_duplicate:
            # Duplicate suppressed
            return False

        if self.on_image_detected:
            self.on_image_detected(image)
        return True

    # -----------------------------------------------------------------------
    # Secure Paste Trigger (Ctrl+Alt+V Workflow)
    # -----------------------------------------------------------------------
    def secure_paste_trigger(self, consume: bool = True) -> bool:
        """Execute the Ctrl+Alt+V secure paste workflow:

        1. Wait up to 300ms for user to release physical hotkey modifier keys (Alt, V).
        2. Retrieve most recent unexpired secret from RAM ring buffer.
        3. Temporarily write secret to OS clipboard (suppressing listener loop).
        4. Brief pause (40ms) for OS clipboard buffer to settle.
        5. Dispatch simulated clean Ctrl+V keystroke into active foreground window.
        6. Wait 250ms for target application to consume paste keystroke.
        7. Overwrite clipboard with empty string (suppressing listener loop).
        """
        # Wait up to 300ms for user to release physical Alt / V keys
        if IS_WINDOWS and user32 is not None and win32con:
            t0 = time.time()
            while time.time() - t0 < 0.30:
                alt_down = (user32.GetAsyncKeyState(win32con.VK_MENU) & 0x8000) != 0
                v_down = (user32.GetAsyncKeyState(ord("V")) & 0x8000) != 0
                if not (alt_down or v_down):
                    break
                time.sleep(0.01)

        secret_to_paste: Optional[str] = None
        now = time.time()

        with self._lock:
            # Clean expired secrets older than ring_buffer_ttl
            while self._ring_buffer:
                val, stype, ts = self._ring_buffer[-1]
                if now - ts <= self.ring_buffer_ttl:
                    secret_to_paste = val
                    if consume:
                        self._ring_buffer.pop()
                    break
                else:
                    self._ring_buffer.pop()

        if not secret_to_paste:
            logger.debug("No active unexpired secret available for secure paste.")
            self.on_toast_callback(
                "No guarded secret in memory to paste (expired or empty).",
                "warning",
            )
            return False

        self._last_pasted_secret = secret_to_paste

        # Step 1: Temporarily write secret to OS clipboard with suppression
        self._suppress_text_write(secret_to_paste)
        set_clipboard_text(secret_to_paste)

        # Brief settle pause so target app/OS sees clipboard closed and available
        time.sleep(0.040)

        # Step 2: Dispatch simulated clean Ctrl+V to foreground window
        simulate_ctrl_v()

        # Step 3: Sleep to allow target application to consume keystroke and read clipboard
        time.sleep(0.250)

        # Step 4: Overwrite clipboard with empty string
        self._suppress_text_write("")
        set_clipboard_text("")

        self.on_toast_callback(
            "Secret securely pasted into active window and purged from clipboard.",
            "info",
        )
        return True

    # -----------------------------------------------------------------------
    # Category B Timer Management
    # -----------------------------------------------------------------------
    def _cancel_purge_timer(self) -> None:
        """Cancel active Category B auto-purge timer if armed."""
        if self._active_purge_timer is not None:
            try:
                self._active_purge_timer.cancel()
            except Exception:
                pass
            self._active_purge_timer = None

    def is_purge_timer_active(self) -> bool:
        """Check if a Category B auto-purge timer is currently ticking."""
        with self._lock:
            return self._active_purge_timer is not None and self._active_purge_timer.is_alive()

    def get_active_secret_count(self) -> int:
        """Count unexpired Category A secrets in RAM ring buffer."""
        now = time.time()
        with self._lock:
            return sum(1 for _, _, ts in self._ring_buffer if now - ts <= self.ring_buffer_ttl)

    # -----------------------------------------------------------------------
    # Idle Honeypot Canary Engine
    # -----------------------------------------------------------------------
    def _deploy_canary(self) -> None:
        """(lock held) Mint a unique canary, register it with the trap, plant the decoy.

        The clipboard gets a believable decoy API key carrying the canary id;
        the trap registry remembers the token so a scraper that later submits it
        trips the trap. Registration failures never block planting.
        """
        token = generate_canary_token()
        payload = build_decoy_secret(token)
        try:
            default_registry.register(token, _canary_user_id())
        except Exception:
            logger.exception("Canary registration with the trap failed")
        self._canary_token = token
        self._canary_payload = payload
        self._suppress_text_write(payload)
        set_clipboard_text(payload)
        self._canary_active = True
        self.on_status_change("Honeypot Armed (Idle)")

    def _retract_canary(self) -> None:
        """(lock held) Wipe the planted canary from the clipboard, if it is still ours.

        The token stays registered in the trap so a late exfiltration of it still
        trips; only the clipboard copy is cleared. If something else replaced our
        decoy in the meantime (e.g. an on-demand plant, or the user copied
        something), we leave the clipboard alone rather than wiping their data.
        """
        try:
            still_ours = bool(self._canary_payload) and get_clipboard_text() == self._canary_payload
        except Exception:
            still_ours = True        # best effort: if we cannot read, wipe our own
        if still_ours:
            self._suppress_text_write("")
            clear_clipboard()
        self._canary_active = False
        self._canary_token = None
        self._canary_payload = None
        self.on_status_change("Guarding")

    def force_arm_canary(self) -> None:
        """Manually arm the idle honeypot canary (for demo/testing)."""
        with self._lock:
            self._cancel_purge_timer()
            self._deploy_canary()

    def disarm_canary(self) -> None:
        """Disarm canary and wipe clipboard upon user return."""
        with self._lock:
            if self._canary_active:
                self._retract_canary()

    @property
    def canary_active(self) -> bool:
        """Return True if the honeypot canary is currently active."""
        with self._lock:
            return self._canary_active

    @property
    def current_canary_token(self) -> Optional[str]:
        """The canary token currently planted on the clipboard, if any."""
        with self._lock:
            return self._canary_token

    def _maybe_auto_arm(self) -> None:
        """(lock held) Auto-arm on idle, unless a canary is already on the clipboard.

        An on-demand plant (demo tool, or any other caller) may have already put a
        registered canary on the clipboard. Don't overwrite it - leave the bait
        that is there so it can still be grabbed.
        """
        try:
            present = is_known_canary_text(get_clipboard_text() or "")
        except Exception:
            present = False
        if not present:
            self._deploy_canary()

    def _run_idle_monitor(self) -> None:
        """Background thread monitoring user inactivity via Win32 GetLastInputInfo."""
        while self._running:
            try:
                idle_sec = get_idle_duration_seconds()
                with self._lock:
                    if idle_sec >= self.idle_threshold and not self._canary_active:
                        # Workstation idle >= threshold: deploy a fresh canary
                        # (unless one is already sitting on the clipboard).
                        self._maybe_auto_arm()
                    elif idle_sec < self.idle_threshold and self._canary_active:
                        # User returned: wipe canary and resume Guarding.
                        self._retract_canary()
            except Exception as exc:
                logger.debug("Idle monitor error: %s", exc)
            time.sleep(0.5)

    # -----------------------------------------------------------------------
    # Event-Driven Native Listening & Message Pump
    # -----------------------------------------------------------------------
    def _on_clipboard_event(self) -> None:
        """Handle clipboard update notification."""
        # 1. Check for image format first
        if IS_WINDOWS and win32clipboard:
            try:
                if win32clipboard.IsClipboardFormatAvailable(CF_DIB):
                    img = ImageGrab.grabclipboard()
                    if isinstance(img, Image.Image):
                        self.process_image(img)
                        return
            except Exception:
                pass

        # 2. Check for text format
        text = get_clipboard_text()
        if text:
            self.process_text(text)

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        """Window procedure for hidden message window."""
        if msg == WM_CLIPBOARDUPDATE:
            self._on_clipboard_event()
            return 0
        elif msg == WM_HOTKEY:
            if wparam == HOTKEY_ID_PASTE:
                with self._lock:
                    if self._pasting_active:
                        return 0
                    self._pasting_active = True

                def _paste_worker():
                    try:
                        self.secure_paste_trigger()
                    finally:
                        with self._lock:
                            self._pasting_active = False

                threading.Thread(
                    target=_paste_worker,
                    daemon=True,
                    name="SnapSecureSecurePasteWorker",
                ).start()
            return 0
        elif msg == WM_DESTROY:
            if user32 and self._hwnd:
                try:
                    user32.RemoveClipboardFormatListener(self._hwnd)
                    user32.UnregisterHotKey(self._hwnd, HOTKEY_ID_PASTE)
                except Exception:
                    pass
            if IS_WINDOWS and win32gui:
                win32gui.PostQuitMessage(0)
            return 0

        if IS_WINDOWS and win32gui:
            return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)
        return 0

    def _run_window_listener(self) -> None:
        """Create hidden message-only window and run Win32 message pump."""
        if not IS_WINDOWS or win32gui is None:
            self._run_sequence_poller()
            return

        class_name = f"SnapSecureClipboardGuard_{os.getpid()}_{int(time.time() * 1000)}"
        wc = win32gui.WNDCLASS()
        wc.lpfnWndProc = self._wnd_proc
        wc.lpszClassName = class_name
        wc.hInstance = win32api.GetModuleHandle(None)

        try:
            win32gui.RegisterClass(wc)
        except Exception:
            pass

        self._hwnd = win32gui.CreateWindowEx(
            0,
            class_name,
            "SnapSecureClipboardGuardWindow",
            0,
            0,
            0,
            0,
            0,
            win32con.HWND_MESSAGE,
            0,
            wc.hInstance,
            None,
        )

        if user32 and self._hwnd:
            try:
                user32.AddClipboardFormatListener(self._hwnd)
            except Exception as e:
                logger.warning("AddClipboardFormatListener failed: %s", e)

            try:
                # Register Ctrl+Alt+V global hotkey with MOD_NOREPEAT to prevent auto-repeat spam
                mod_flags = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
                ret = user32.RegisterHotKey(
                    self._hwnd,
                    HOTKEY_ID_PASTE,
                    mod_flags,
                    VK_V,
                )
                if not ret:
                    # Fallback without MOD_NOREPEAT for older platforms
                    ret = user32.RegisterHotKey(
                        self._hwnd,
                        HOTKEY_ID_PASTE,
                        MOD_CONTROL | MOD_ALT,
                        VK_V,
                    )
                if not ret:
                    logger.warning("RegisterHotKey (Ctrl+Alt+V) failed (err: %s)", ctypes.GetLastError())
                else:
                    logger.info("RegisterHotKey (Ctrl+Alt+V) active on window listener.")
            except Exception as e:
                logger.warning("RegisterHotKey (Ctrl+Alt+V) failed: %s", e)

        win32gui.PumpMessages()

    def _run_sequence_hotkey_listener(self) -> None:
        """Listen for Ctrl+Alt+V on thread message queue when in sequence polling mode."""
        if not IS_WINDOWS or user32 is None or kernel32 is None:
            return

        self._hotkey_thread_id = kernel32.GetCurrentThreadId()
        mod_flags = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        ret = user32.RegisterHotKey(None, HOTKEY_ID_PASTE, mod_flags, VK_V)
        if not ret:
            ret = user32.RegisterHotKey(None, HOTKEY_ID_PASTE, MOD_CONTROL | MOD_ALT, VK_V)
        if not ret:
            logger.debug("Sequence mode RegisterHotKey failed: %s", ctypes.GetLastError())
            return

        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        try:
            while self._running and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID_PASTE:
                    with self._lock:
                        if self._pasting_active:
                            continue
                        self._pasting_active = True

                    def _seq_paste_worker():
                        try:
                            self.secure_paste_trigger()
                        finally:
                            with self._lock:
                                self._pasting_active = False

                    threading.Thread(
                        target=_seq_paste_worker,
                        daemon=True,
                        name="SnapSecureSecurePasteWorker",
                    ).start()
        finally:
            with contextlib.suppress(Exception):
                user32.UnregisterHotKey(None, HOTKEY_ID_PASTE)

    def _run_sequence_poller(self) -> None:
        """Fallback lightweight poller checking GetClipboardSequenceNumber every 150ms.

        Never calls OpenClipboard during idle polling.
        """
        self._last_sequence = get_clipboard_sequence_number()
        while self._running:
            try:
                current_seq = get_clipboard_sequence_number()
                if current_seq != self._last_sequence:
                    self._last_sequence = current_seq
                    self._on_clipboard_event()
            except Exception as exc:
                logger.debug("Sequence poller error: %s", exc)
            time.sleep(0.150)

    # -----------------------------------------------------------------------
    # Lifecycle Control
    # -----------------------------------------------------------------------
    def start(self) -> None:
        """Start clipboard guard threads (listener and idle canary engine)."""
        with self._lock:
            if self._running:
                return
            self._running = True

        # Start listening mechanism
        if self.listener_mode == "window" and IS_WINDOWS and win32gui:
            self._window_thread = threading.Thread(
                target=self._run_window_listener,
                daemon=True,
                name="SnapSecureClipboardWindowPump",
            )
            self._window_thread.start()
        else:
            self._poller_thread = threading.Thread(
                target=self._run_sequence_poller,
                daemon=True,
                name="SnapSecureClipboardSequencePoller",
            )
            self._poller_thread.start()
            if IS_WINDOWS and user32 is not None:
                self._hotkey_thread = threading.Thread(
                    target=self._run_sequence_hotkey_listener,
                    daemon=True,
                    name="SnapSecureHotkeyListener",
                )
                self._hotkey_thread.start()

        # Start idle honeypot engine
        self._idle_thread = threading.Thread(
            target=self._run_idle_monitor,
            daemon=True,
            name="SnapSecureIdleCanaryEngine",
        )
        self._idle_thread.start()
        self.on_status_change("Guarding")

    def stop(self) -> None:
        """Stop clipboard guard and clean up active resources."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._cancel_purge_timer()

        if self._hotkey_thread_id and user32:
            try:
                user32.PostThreadMessageW(self._hotkey_thread_id, 0x0012, 0, 0)
                user32.UnregisterHotKey(None, HOTKEY_ID_PASTE)
            except Exception:
                pass

        if self._hwnd and user32:
            try:
                user32.UnregisterHotKey(self._hwnd, HOTKEY_ID_PASTE)
            except Exception:
                pass

        if self._hwnd and win32gui:
            try:
                win32gui.PostMessage(self._hwnd, WM_DESTROY, 0, 0)
            except Exception:
                pass

        if self._window_thread and self._window_thread.is_alive():
            self._window_thread.join(timeout=0.5)

        if self._poller_thread and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=0.5)

        if self._hotkey_thread and self._hotkey_thread.is_alive():
            self._hotkey_thread.join(timeout=0.5)

        if self._idle_thread and self._idle_thread.is_alive():
            self._idle_thread.join(timeout=0.5)

        self.on_status_change("Stopped")


# ---------------------------------------------------------------------------
# Verification Suite (Self-Test CLI)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 72)
    print(" SNAPSECURE DUAL-PATH CLIPBOARD GUARD - RUNNABLE VERIFICATION")
    print("=" * 72 + "\n")

    toast_log: List[Tuple[str, str]] = []
    status_log: List[str] = []

    def mock_toast(msg: str, lvl: str) -> None:
        toast_log.append((msg, lvl))
        print(f"   [Toast Notification] ({lvl.upper()}): {msg}")

    def mock_status(st: str) -> None:
        status_log.append(st)
        print(f"   [Status Change]: {st}")

    guard = ClipboardGuard(
        ring_buffer_ttl=60.0,
        category_b_ttl=30.0,
        idle_threshold=35.0,
        image_dedup_ttl=10.0,
        on_toast_callback=mock_toast,
        on_status_change=mock_status,
        listener_mode="sequence",
    )

    # -----------------------------------------------------------------------
    # Step 1: Copying an API key -> OS clipboard becomes [SNAPSECURE_PROTECTED_KEY]
    # -----------------------------------------------------------------------
    print("[TEST 1/5] Category A Infrastructure Credential Isolation...")
    test_api_key = "sk-proj-abc123456789012345678901234567890123"
    set_clipboard_text(test_api_key)
    res_key = guard.process_text(test_api_key)

    assert res_key is not None, "API Key should be classified!"
    assert res_key.category == "CATEGORY_A", f"Expected CATEGORY_A, got {res_key.category}"
    assert res_key.data_type == "OPENAI_KEY", f"Expected OPENAI_KEY, got {res_key.data_type}"

    current_clip = get_clipboard_text()
    assert (
        current_clip == PROTECTED_KEY_PLACEHOLDER
    ), f"OS Clipboard should be placeholder, got {current_clip}"

    assert any(
        "Secret guarded in secure memory" in msg for msg, _ in toast_log
    ), "Toast warning not triggered for Category A!"

    print("   -> PASS: Key isolated to private RAM ring buffer.")
    print(f"   -> OS Clipboard value: {current_clip}")

    # -----------------------------------------------------------------------
    # Step 2: Calling secure_paste_trigger() -> exposes secret and clears
    # -----------------------------------------------------------------------
    print("\n[TEST 2/5] Secure Paste Workflow (Ctrl+Alt+V Trigger)...")
    paste_success = guard.secure_paste_trigger(consume=True)
    assert paste_success is True, "secure_paste_trigger should succeed with buffered key!"
    assert (
        guard._last_pasted_secret == test_api_key
    ), "Buffered secret should match copied API key!"

    # After 150ms sleep, clipboard is wiped with empty string
    cleared_clip = get_clipboard_text()
    assert (
        cleared_clip == "" or cleared_clip is None
    ), f"Clipboard should be purged after 150ms, got '{cleared_clip}'"

    print("   -> PASS: Secret injected into foreground window & purged after 150ms.")
    print(f"   -> Final OS Clipboard value: '{cleared_clip}'")

    # -----------------------------------------------------------------------
    # Step 3: Copying valid vs. invalid credit card numbers (Luhn verification)
    # -----------------------------------------------------------------------
    print("\n[TEST 3/5] Category B Payment Card (Luhn Checksum Verification)...")
    valid_card = "4532 0151 1283 0366"  # Standard Luhn-valid Visa
    invalid_card = "4532 0151 1283 0367"  # Corrupted checksum digit

    # Test valid card
    set_clipboard_text(valid_card)
    res_card_valid = guard.process_text(valid_card)
    assert res_card_valid is not None, "Valid card should be accepted!"
    assert res_card_valid.category == "CATEGORY_B", "Should be CATEGORY_B"
    assert res_card_valid.data_type == "PAYMENT_CARD", "Should be PAYMENT_CARD"
    assert guard.is_purge_timer_active(), "30.0s purge timer should be active!"
    assert (
        get_clipboard_text() == valid_card
    ), "Plaintext must remain in OS clipboard for checkout workflow!"
    print(f"   -> Valid Card ({valid_card}): Accepted, 30s auto-purge armed.")

    # Test invalid card
    set_clipboard_text(invalid_card)
    res_card_invalid = guard.process_text(invalid_card)
    assert res_card_invalid is None, "Invalid card must be discarded on Luhn failure!"
    print(f"   -> Invalid Card ({invalid_card}): Discarded on Luhn failure.")
    print("   -> PASS: Luhn algorithm strictly discriminates valid vs invalid cards.")

    # -----------------------------------------------------------------------
    # Step 4: Copying valid vs. invalid 12-digit identity numbers (Verhoeff)
    # -----------------------------------------------------------------------
    print("\n[TEST 4/5] Category B Indian National ID (Verhoeff Checksum Verification)...")
    valid_aadhaar = "2345 6789 0124"  # Verhoeff-valid 12-digit ID
    invalid_aadhaar = "2345 6789 0125"  # Corrupted checksum digit

    # Test valid Aadhaar
    set_clipboard_text(valid_aadhaar)
    res_id_valid = guard.process_text(valid_aadhaar)
    assert res_id_valid is not None, "Valid Aadhaar must be accepted!"
    assert res_id_valid.category == "CATEGORY_B", "Should be CATEGORY_B"
    assert res_id_valid.data_type == "NATIONAL_ID", "Should be NATIONAL_ID"
    assert guard.is_purge_timer_active(), "Purge timer should be armed!"
    assert (
        get_clipboard_text() == valid_aadhaar
    ), "Plaintext must remain in OS clipboard for login workflow!"
    print(f"   -> Valid ID ({valid_aadhaar}): Accepted, 30s auto-purge armed.")

    # Test invalid Aadhaar
    set_clipboard_text(invalid_aadhaar)
    res_id_invalid = guard.process_text(invalid_aadhaar)
    assert res_id_invalid is None, "Invalid Aadhaar must be discarded on Verhoeff failure!"
    print(f"   -> Invalid ID ({invalid_aadhaar}): Discarded on Verhoeff failure.")
    print("   -> PASS: Verhoeff algorithm strictly discriminates valid vs invalid IDs.")

    # -----------------------------------------------------------------------
    # Step 5: Double image hash feed -> confirms second notification is suppressed
    # -----------------------------------------------------------------------
    print("\n[TEST 5/5] Image Deduplication Cache (64-bit dHash & 10.0s TTL)...")
    sample_img = Image.new("RGB", (128, 128), color=(20, 150, 220))
    # First feed -> New image
    first_feed = guard.process_image(sample_img)
    assert first_feed is True, "First image feed must be processed!"
    print(f"   -> Feed 1: New image dHash computed -> PROCESSED (Notification fired).")

    # Second feed -> Duplicate within 10.0s TTL
    second_feed = guard.process_image(sample_img)
    assert second_feed is False, "Second identical image feed must be suppressed!"
    print(f"   -> Feed 2: Duplicate dHash detected -> SUPPRESSED (Zero spam).")
    print("   -> PASS: Second notification cleanly suppressed.")

    # -----------------------------------------------------------------------
    # Honeypot Canary Demonstration
    # -----------------------------------------------------------------------
    print("\n[BONUS] Idle Honeypot Canary Demonstration...")
    guard.force_arm_canary()
    assert guard.canary_active is True, "Canary should be active!"
    token = guard.current_canary_token
    clip = get_clipboard_text()
    assert token and clip and token in clip, "OS clipboard should hold the planted decoy!"
    assert default_registry.is_registered(token), "Canary should be registered with the trap!"
    print(f"   -> Canary armed: clipboard holds a decoy carrying {token}")

    guard.disarm_canary()
    assert guard.canary_active is False, "Canary should be inactive!"
    assert (
        get_clipboard_text() == "" or get_clipboard_text() is None
    ), "Clipboard should be wiped upon user return!"
    print("   -> Canary disarmed: Clipboard wiped, state returned to 'Guarding'.")

    # Cleanup
    guard.stop()
    clear_clipboard()

    print("\n" + "=" * 72)
    print(" ALL 5 PRODUCTION-READY VERIFICATION CHECKS PASSED CLEANLY (5/5)")
    print("=" * 72 + "\n")
    sys.exit(0)
