"""SnapSecure Core Module.

Local-first Windows privacy daemon components:
- Clipboard Guard (core/clipboard.py)
- Screenshot Watchdog & RAM Store integration
"""

from core.clipboard import (
    CANARY_KEY,
    PROTECTED_KEY_PLACEHOLDER,
    ClipboardGuard,
    ClassificationResult,
    ImageDedupCache,
    classify_clipboard_text,
    compute_dhash,
    dhash_distance,
    validate_luhn,
    validate_verhoeff,
)

__all__ = [
    "ClipboardGuard",
    "ImageDedupCache",
    "ClassificationResult",
    "compute_dhash",
    "dhash_distance",
    "validate_luhn",
    "validate_verhoeff",
    "classify_clipboard_text",
    "PROTECTED_KEY_PLACEHOLDER",
    "CANARY_KEY",
]
