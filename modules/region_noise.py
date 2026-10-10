"""Region geometry + fast noise for Invisible Protection.

This is the "just add noise" protection: each detected sensitive region is
overwritten with a strongly noised, low-contrast version of itself so that OCR
and vision models cannot read the text, while a person who knows what they are
looking at can still make it out. Pixels OUTSIDE every region are left
byte-for-byte unchanged.

It deliberately does NOT load any OCR engine, does NOT optimise against a
recogniser, and does NOT re-read the result to test it. That machinery was the
slow part; this is a few vectorised NumPy operations per region (milliseconds).

There is ONE fixed strength. A gentle amount of noise was not enough — a strong
vision model (e.g. ChatGPT) still read the text — so this is tuned aggressively:
the contrast is cut, heavy random noise is added, and a high-frequency
checkerboard pattern is laid over the top to break the clean glyph edges that
recognisers depend on. The stronger this is, the harder it also is for a human,
so it sits at the point where machine reading breaks down.

The original pixels are always sealed in the encrypted recovery manifest (see
``stego_manifest``), so the noise can be this strong safely: anyone with the
passphrase restores the exact original. Only pixels inside the given boxes
change, which is what keeps the recovery fingerprint and the restore valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


# --- region geometry ----------------------------------------------------------------

@dataclass
class Region:
    bbox: Tuple[int, int, int, int]                     # x1, y1, x2, y2 (exclusive)
    kind: str = ""
    values: List[str] = field(default_factory=list)     # in memory only, never logged


def expand(bbox, pad, w, h):
    x1, y1, x2, y2 = bbox
    return (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))


def merge_boxes(regions: List[Region], gap: int = 2) -> List[Region]:
    """Union overlapping/touching boxes so no detected text is split or skipped."""
    items = [Region(tuple(map(int, r.bbox)), r.kind, list(r.values)) for r in regions]
    changed = True
    while changed:
        changed = False
        out: List[Region] = []
        for r in items:
            for o in out:
                a, b = r.bbox, o.bbox
                if a[0] <= b[2] + gap and b[0] <= a[2] + gap and a[1] <= b[3] + gap and b[1] <= a[3] + gap:
                    o.bbox = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    o.values = list(dict.fromkeys(o.values + r.values))
                    if r.kind and r.kind not in o.kind.split(" + "):
                        o.kind = (o.kind + " + " + r.kind) if o.kind else r.kind
                    changed = True
                    break
            else:
                out.append(r)
        items = out
    return items


# --- the noise ----------------------------------------------------------------------

# One fixed profile (no user-facing options), tuned so a person who knows the
# format can still read the characters while OCR / vision tools cannot. The two
# abilities overlap, so the three knobs are split by what each one costs:
#   * CHECKER carries the anti-machine load -- a 1px alternating overlay wrecks
#     the clean glyph edges recognisers rely on, yet the eye averages it out, so
#     it is kept strong.
#   * FLATTEN (contrast wash-out) and SIGMA (random speckle) are what a human
#     fights hardest, so they are eased from the original 0.72 / 84 / 52: the
#     glyph shape and contrast come back for the reader while the broken edges
#     keep machines out. Push CHECKER down (or FLATTEN/SIGMA back up) only if a
#     tool starts reading it; for data that must never be read by anyone, use a
#     solid mask (redact) instead.
_FLATTEN = 0.58          # pull each pixel this far toward the region's mean colour
_SIGMA = 68.0            # std-dev of the additive random noise, in grey levels
_CHECKER = 50.0          # amplitude of the high-frequency +/- checkerboard overlay


def add_noise(bgr: np.ndarray, regions, seed=None) -> np.ndarray:
    """Return a copy of ``bgr`` with strong noise applied inside every region.

    ``regions`` is any iterable of objects exposing ``.bbox`` as
    ``(x1, y1, x2, y2)`` (exclusive) in image coordinates. Pixels outside the
    boxes are copied unchanged.
    """
    rng = np.random.default_rng(seed)
    out = bgr.copy()
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    checker = np.where(((yy + xx) & 1) == 0, _CHECKER, -_CHECKER).astype(np.float32)
    for region in regions:
        x1, y1, x2, y2 = (int(v) for v in region.bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        patch = out[y1:y2, x1:x2].astype(np.float32)
        mean = patch.mean(axis=(0, 1), keepdims=True)
        patch += (mean - patch) * _FLATTEN                          # wash out the contrast
        patch += rng.normal(0.0, _SIGMA, patch.shape)               # scatter it
        patch += checker[y1:y2, x1:x2, None]                        # break the glyph edges
        out[y1:y2, x1:x2] = np.clip(patch, 0, 255).astype(np.uint8)
    return out
