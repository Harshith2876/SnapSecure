"""Live Privacy Mode: produce a privacy-protected video source for screen sharing.

Why a separate video source (and not an overlay)
------------------------------------------------
The goal is: the user keeps seeing the ORIGINAL screen while meeting viewers see
a MASKED screen. On Windows that cannot be done by drawing on top of the desktop:
the Desktop Window Manager composites one framebuffer that both the monitor and
every capture API (DXGI Desktop Duplication, Windows Graphics Capture) read. An
opaque overlay that hides data from viewers also hides it from the user, and
``WDA_EXCLUDEFROMCAPTURE`` only works on windows the calling process owns (it
raises ERROR_ACCESS_DENIED on Chrome, Explorer or the desktop) and merely drops
a window from capture rather than masking it.

The only architecture that delivers "user sees original, viewers see masked" for
arbitrary apps is a second video source: SnapSecure captures the screen, masks
sensitive regions, and publishes the masked frames to a virtual camera the user
selects in Meet/Zoom/Teams. The real monitor is never touched.

    REAL SCREEN ──► USER'S MONITOR            (original, untouched)
        │
        └► capture ─► detect ─► mask ─► VIRTUAL CAMERA ─► meeting (masked)

This module is the processing core plus thin, swappable screen-source and
virtual-camera adapters. The detection pipeline is reused verbatim from the
existing modules; no detection logic is duplicated here.

Security
--------
Frames stay in memory; nothing is written to disk and nothing leaves the machine
(the virtual camera is a local device). Detected VALUES are never logged, stored
on the session, or returned in status - only bounding boxes, types and counts.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from modules.custom_rules import detect_custom_rules
from modules.detector import detect_sensitive_data
from modules.finding_resolver import resolve_findings
from modules.layout_detector import detect_layout_sensitive_data, group_ocr_lines
from modules.masker import (
    _bbox_coords, _combine_bbox, _group_by_line, _normalize_value, match_findings_to_regions,
)
# Live mode uses the latency-tuned OCR engine (see modules.ocr.extract_text_live);
# it is bound to this name so analyze()/analyze_bands() call sites and the tests
# that patch ``live_privacy.extract_text_from_image`` both stay unchanged.
from modules.ocr import extract_text_live as extract_text_from_image
from modules.ocr import warm_live_ocr


# --- Category model ----------------------------------------------------------
# UI category key -> finding types it covers. A finding whose type is not mapped
# to any category is treated as "always protect" (safer default for a privacy
# tool): it is masked unless its (unknown) category is explicitly unchecked,
# which cannot happen, so unknown sensitive types are always hidden.
CATEGORY_TYPES: Dict[str, set] = {
    "financial": {
        "Credit Card", "Bank Account Number", "Masked Account Number", "IFSC Code",
        "UPI ID", "Transaction ID", "Transaction Amount", "Available Balance",
        "Order ID", "Order/Booking ID", "PNR", "GST Number",
    },
    "identity": {
        "Aadhaar Number", "PAN Number", "Passport Number", "Passport",
        "Date of Birth", "roll no", "CV Signature",
    },
    "credentials": {"Password", "OTP"},
    "secrets": {"API Key"},
    "contact": {"Email", "Phone Number"},
    "personal": {
        "NLP Person Name", "ADDRESS", "NLP Address", "NLP Organization",
        "NLP Location", "NLP Date", "ML Sensitive Context",
    },
}
ALL_CATEGORIES = tuple(CATEGORY_TYPES.keys())
_TYPE_TO_CATEGORY: Dict[str, str] = {
    t: cat for cat, types in CATEGORY_TYPES.items() for t in types
}


def default_categories() -> Dict[str, bool]:
    return {name: True for name in ALL_CATEGORIES}


# --- Change detection --------------------------------------------------------

def _average_hash(frame: np.ndarray, size: int = 16) -> np.ndarray:
    """Cheap perceptual hash of a downscaled grayscale frame.

    Used by ``LivePrivacyProcessor.process`` (single-frame API). The live session
    uses the finer tile diff below instead: a 16x16 whole-frame hash can miss a
    small new value in one corner of the screen.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return (small > small.mean()).astype(np.uint8)


def _hash_distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> int:
    if a is None or b is None or a.shape != b.shape:
        return 10 ** 9
    return int(np.count_nonzero(a != b))


TILE = 32            # change-detection grid (px)
DIFF_THRESHOLD = 40  # grey-level spread inside a tile that counts as changed content
                     # (readable text differs from its background by far more;
                     # Windows tint shifts measured at < 40 on this machine)


def _to_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def _dirty_tiles(a: np.ndarray, b: np.ndarray, tile: int = TILE,
                 thresh: int = DIFF_THRESHOLD) -> np.ndarray:
    """Bool grid (rows x cols): True where the tile's CONTENT changed.

    Measured as the spread (max - min) of the signed pixel difference inside
    each tile, not the mean, so a single changed digit in a corner flags its
    tile. A uniform shift (Windows re-tinting translucent window backgrounds
    and the taskbar when focus moves) moves every pixel in a tile by about the
    same amount, so it is ignored; new or moved text never is.
    """
    d = cv2.subtract(a, b, dtype=cv2.CV_16S)
    h, w = d.shape[:2]
    rows, cols = -(-h // tile), -(-w // tile)
    if rows * tile != h or cols * tile != w:
        # Replicate so the padding adds no artificial spread.
        d = cv2.copyMakeBorder(d, 0, rows * tile - h, 0, cols * tile - w, cv2.BORDER_REPLICATE)
    t = d.reshape(rows, tile, cols, tile)
    spread = t.max(axis=(1, 3)).astype(np.int32) - t.min(axis=(1, 3))
    return spread > thresh


def _tile_grid(h: int, w: int, tile: int = TILE) -> tuple:
    return -(-h // tile), -(-w // tile)


def _tile_rects(mask: np.ndarray, h: int, w: int, tile: int = TILE, pad: int = 6) -> List[tuple]:
    """Rectangles (px) that exactly cover the flagged tiles: horizontal runs per
    tile row, stacked when consecutive rows have the same run. (A bounding box
    per connected group would also blur clean content inside an L-shape.)"""
    if mask is None or not mask.any():
        return []
    open_runs: Dict[tuple, list] = {}   # (c0, c1) -> [r0, r1]
    done = []
    for r in range(mask.shape[0]):
        row = mask[r]
        runs = set()
        if row.any():
            edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
            runs = {(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])}
        for key in list(open_runs):
            if key in runs and open_runs[key][1] == r:
                open_runs[key][1] = r + 1
                runs.discard(key)
            else:
                done.append((key, open_runs.pop(key)))
        for key in runs:
            open_runs[key] = [r, r + 1]
    done.extend(open_runs.items())
    return [(max(0, c0 * tile - pad), max(0, r0 * tile - pad),
             min(w, c1 * tile + pad), min(h, r1 * tile + pad))
            for (c0, c1), (r0, r1) in done]


def _row_ranges(mask: np.ndarray, h: int, tile: int = TILE) -> List[tuple]:
    """Pixel row ranges [(y0, y1)] covering every tile row that has a flagged tile."""
    rows = np.flatnonzero(mask.any(axis=1))
    ranges: List[tuple] = []
    for r in rows:
        y0, y1 = int(r) * tile, min(h, (int(r) + 1) * tile)
        if ranges and ranges[-1][1] >= y0:
            ranges[-1] = (ranges[-1][0], y1)
        else:
            ranges.append((y0, y1))
    return ranges


def _bands(core: List[tuple], h: int, margin: int, gap: int, full_frac: float) -> List[tuple]:
    """Grow changed row ranges by ``margin`` (so labels/lines cut at the edge are
    read whole) and merge close ones. Very large areas collapse to the full frame."""
    merged: List[tuple] = []
    for a, b in sorted((max(0, a - margin), min(h, b + margin)) for a, b in core):
        if merged and a <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    if sum(b - a for a, b in merged) >= full_frac * h:
        return [(0, h)]
    return merged


# RapidOCR (this install) skips text DETECTION when an image is <= 30 px tall
# or wider than 8:1, and upscales anything whose short side is < 736 px. Pad
# composites so detection always runs, at native scale.
_OCR_MIN_SIDE = 736
_OCR_MAX_RATIO = 6


def _composite(frame: np.ndarray, bands: List[tuple], sep: int = 24):
    """Stack full-width row bands into one image for a single OCR call.

    Returns (image, offsets) where offsets = [(canvas_y0, screen_y0, height)].
    """
    h, w = frame.shape[:2]
    if bands == [(0, h)]:
        canvas, offsets = frame, [(0, 0, h)]
    else:
        fill = np.median(frame[::16, ::16].reshape(-1, frame.shape[2]), axis=0).astype(frame.dtype)
        parts, offsets, y = [], [], 0
        for a, b in bands:
            if parts:
                parts.append(np.broadcast_to(fill, (sep, w, frame.shape[2])))
                y += sep
            parts.append(frame[a:b])
            offsets.append((y, a, b - a))
            y += b - a
        canvas = np.ascontiguousarray(np.vstack(parts))
    ch = canvas.shape[0]
    target = ch
    if w >= _OCR_MIN_SIDE and ch < _OCR_MIN_SIDE:
        target = _OCR_MIN_SIDE
    target = max(target, 40, -(-w // _OCR_MAX_RATIO))
    if target > ch:
        fill = np.median(frame[::16, ::16].reshape(-1, frame.shape[2]), axis=0).astype(frame.dtype)
        canvas = np.vstack([canvas, np.broadcast_to(fill, (target - ch, w, frame.shape[2]))])
    return canvas, offsets


def _map_tokens(tokens: List[dict], offsets: List[tuple]) -> List[dict]:
    """Move OCR tokens from composite coordinates back to screen coordinates."""
    if offsets == [(0, 0, offsets[0][2])]:
        # Single full-frame band: coordinates already match; drop padding hits.
        limit = offsets[0][2]
        return [t for t in tokens if min(p[1] for p in t["bbox"]) < limit]
    out = []
    for tok in tokens:
        ys = [p[1] for p in tok["bbox"]]
        cy = (min(ys) + max(ys)) / 2.0
        for cy0, sy0, height in offsets:
            if cy0 <= cy < cy0 + height:
                delta = sy0 - cy0
                moved = dict(tok)
                moved["bbox"] = [[p[0], p[1] + delta] for p in tok["bbox"]]
                out.append(moved)
                break
    return out


def _region_inside_rows(bbox, ranges: List[tuple], tol: int = 4) -> bool:
    return any(a - tol <= bbox[1] and bbox[3] <= b + tol for a, b in ranges)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if not inter:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, area)


def _merge_regions(keep: List[dict], new: List[dict]) -> List[dict]:
    merged = list(keep)
    for region in new:
        if not any(_iou(region["bbox"], k["bbox"]) > 0.8 for k in merged):
            merged.append(region)
    return merged


def _all_occurrences(extracted: List[dict], finding: dict) -> List[tuple]:
    """Best-matching token span for ``finding`` on EVERY OCR line containing it
    (the masker's own matcher returns only the single best line)."""
    value = _normalize_value(finding.get("value"), finding.get("type"))
    if len(value) < 4:
        return []   # too short to search for without masking unrelated text
    boxes = []
    for line_items in _group_by_line(extracted).values():
        best = None
        for start in range(len(line_items)):
            for end in range(start, min(len(line_items), start + 9)):
                span = line_items[start:end + 1]
                text = _normalize_value(" ".join(t.get("text", "") for t in span), finding.get("type"))
                if value not in text:
                    continue
                key = (len(text) - len(value), len(span))
                if best is None or key < best[0]:
                    best = (key, _combine_bbox(span))
                break   # longer spans from this start only add noise
        if best:
            boxes.append(tuple(int(v) for v in best[1]))
    return boxes


_EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_DIGIT_RUN_RE = re.compile(r"\d(?:[\d\-./ ]*\d)?")


def _safety_net(extracted: List[dict]) -> List[dict]:
    """Context-free backstop for the detectors.

    Seen live: the detectors missed a full card/account number when OCR merged
    its line with unrelated text beside it (another window at the same height),
    and OCR glued the outer digit groups to neighbouring words ("Account:1234",
    "3456real"). So in live mode the characters of every line are scanned: any
    run of 8+ digits, and anything shaped like an email address, is masked no
    matter what the detectors decided.
    """
    regions = []
    for line_items in _group_by_line(extracted).values():
        text, spans, ys = "", [], []
        for tok in line_items:
            t = tok.get("text") or ""
            if not t:
                continue
            x1, y1, x2, y2 = _bbox_coords(tok["bbox"])
            if text:
                text += " "
                spans.append((spans[-1][1], x1))
            n = len(t)
            for i in range(n):   # approximate each character's x-range
                spans.append((x1 + (x2 - x1) * i / n, x1 + (x2 - x1) * (i + 1) / n))
            text += t
            ys.append((y1, y2))
        if not text:
            continue
        y1 = min(a for a, _ in ys)
        y2 = max(b for _, b in ys)
        char_w = max(4.0, (spans[-1][1] - spans[0][0]) / max(1, len(text)))
        hits = [("Bank Account Number", m) for m in _DIGIT_RUN_RE.finditer(text)
                if sum(c.isdigit() for c in m.group()) >= 8]
        hits += [("Email", m) for m in _EMAIL_RE.finditer(text)]
        for kind, m in hits:
            x_start = spans[m.start()][0] - char_w      # one character of slack:
            x_end = spans[m.end() - 1][1] + char_w      # proportional fonts vary
            regions.append({"type": kind, "bbox": (int(x_start), int(y1), int(x_end), int(y2))})
    return regions


def _shift_regions(regions: List[dict], dy: int, x0: int, x1: int, y0: int, y1: int) -> List[dict]:
    """Move mask boxes with content that scrolled by dy inside [x0,x1)x[y0,y1)."""
    shifted = []
    for region in regions:
        bx1, by1, bx2, by2 = region["bbox"]
        if by2 <= y0 or by1 >= y1 or bx2 <= x0 or bx1 >= x1:
            shifted.append(region)          # outside the scrolled area
            continue
        inside = bx1 >= x0 and bx2 <= x1 and by1 >= y0 and by2 <= y1
        if not inside:
            shifted.append(region)          # keep the old box too (safe side)
        ny1, ny2 = max(y0, by1 + dy), min(y1, by2 + dy)
        if ny2 - ny1 >= 4:
            shifted.append({"type": region["type"], "bbox": (bx1, ny1, bx2, ny2)})
    return shifted


def _tiles_to_pixels(tiles: np.ndarray, h: int, w: int, tile: int = TILE) -> np.ndarray:
    return np.repeat(np.repeat(tiles, tile, axis=0), tile, axis=1)[:h, :w]


def _shift_regions_keeping(regions: List[dict], dy: int, x0: int, x1: int, y0: int, y1: int,
                           keep: np.ndarray) -> List[dict]:
    """``_shift_regions``, but boxes over tiles that did not move (``keep``)
    also stay where they are."""
    out = _shift_regions(regions, dy, x0, x1, y0, y1)
    if keep is not None and keep.any():
        for r in regions:
            bx1, by1, bx2, by2 = r["bbox"]
            if keep[max(0, by1) // TILE:max(0, by2 - 1) // TILE + 1,
                    max(0, bx1) // TILE:max(0, bx2 - 1) // TILE + 1].any():
                out.append(r)
    return out


def _full_tiles(pixel_mask: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Tile grid: True only where EVERY pixel of the tile is set."""
    h, w = pixel_mask.shape
    rows, cols = -(-h // tile), -(-w // tile)
    m = cv2.copyMakeBorder(pixel_mask, 0, rows * tile - h, 0, cols * tile - w,
                           cv2.BORDER_CONSTANT, value=0)
    return m.reshape(rows, tile, cols, tile).min(axis=(1, 3)) > 0


def _estimate_dy(ref: np.ndarray, cur: np.ndarray, scale: int = 4) -> int:
    """Vertical scroll offset (px) that maps ``ref`` content onto ``cur``; 0 if unsure."""
    h, w = ref.shape[:2]
    if h < 8 * scale or w < 8 * scale:
        return 0
    size = (w // scale, h // scale)
    rs = cv2.resize(ref, size, interpolation=cv2.INTER_AREA)
    cs = cv2.resize(cur, size, interpolation=cv2.INTER_AREA)
    sh = cs.shape[0]
    th = max(6, sh // 5)
    best = None
    for ty in (sh // 2 - th // 2, sh // 8, sh - sh // 8 - th):
        tmpl = cs[ty:ty + th]
        if tmpl.shape[0] < 4 or float(tmpl.std()) < 4.0:
            continue  # blank strip: any match would be a guess
        res = cv2.matchTemplate(rs, tmpl, cv2.TM_SQDIFF_NORMED)
        min_v, _max_v, min_loc, _ = cv2.minMaxLoc(res)
        if best is None or min_v < best[0]:
            best = (min_v, (ty - min_loc[1]) * scale)
    # Loose on purpose: a shift that is not a multiple of ``scale`` matches
    # imperfectly at low resolution. The full-resolution check below decides.
    if best is None or best[0] > 0.35:
        return 0
    coarse = best[1]

    def err_at(d):
        if d > 0:
            a, b = ref[0:h - d:2], cur[d:h:2]
        elif d < 0:
            a, b = ref[-d:h:2], cur[0:h + d:2]
        else:
            a, b = ref[::2], cur[::2]
        return float(cv2.absdiff(a, b).mean())

    # Refine at full resolution around the coarse estimate. A coarse 0 can
    # still hide a 1-3 px shift (the tail of Windows smooth scrolling).
    best_d, best_err = 0, None
    for d in range(coarse - scale, coarse + scale + 1):
        if d == 0 or abs(d) >= h - 16:
            continue
        err = err_at(d)
        if best_err is None or err < best_err:
            best_d, best_err = d, err
    # Only a candidate: parts of the area that did not scroll (headers, a side
    # window) keep the average error up, so no absolute threshold here. The
    # caller verifies the shift tile by tile before using it.
    if best_err is None or best_err >= 0.5 * err_at(0):
        return 0
    return best_d


# --- Processor (pure, testable) ----------------------------------------------

@dataclass
class LivePrivacyConfig:
    categories: Dict[str, bool] = field(default_factory=default_categories)
    mask_style: str = "blur"          # "blur" | "solid" | "pixelate"
    change_threshold: int = 8         # hash bits that must differ to re-run OCR (process())
    blur_kernel: int = 45             # odd; strength of the blur mask
    pixelate_blocks: int = 12         # coarseness of the pixelate mask
    use_nlp: bool = False             # GLiNER/ML per frame is too slow for live
    pad: int = 6                      # extra pixels around each masked region
    # Off by default: blur every changed area until it has been re-checked.
    # Safest (nothing new is ever shown unchecked) but the view is blurry
    # while the screen changes; without it masks appear once detection runs.
    failsafe_blur: bool = False


class LivePrivacyProcessor:
    """Turns a raw screen frame into a privacy-protected frame.

    ``analyze`` and ``render`` are pure (no shared state, input frame never
    mutated) so they are straightforward to test. ``process`` adds frame-to-frame
    change detection so OCR only runs when the screen actually changes.
    """

    def __init__(self, config: Optional[LivePrivacyConfig] = None):
        self.config = config or LivePrivacyConfig()
        self._last_hash: Optional[np.ndarray] = None
        self._regions: List[dict] = []   # cached bbox+type only; never values
        # Stats are counts/bboxes only - safe to expose to the UI.
        self.frames_processed = 0
        self.detections_run = 0
        self.regions_hidden = 0
        self.last_detect_ms = 0.0

    # -- detection -------------------------------------------------------------
    def _category_enabled(self, finding_type: str) -> bool:
        category = _TYPE_TO_CATEGORY.get(finding_type)
        if category is None:
            return True  # unknown sensitive type -> protect by default
        return bool(self.config.categories.get(category, True))

    @staticmethod
    def _full_text(extracted: List[dict]) -> str:
        return "\n".join(line["text"] for line in group_ocr_lines(extracted))

    def analyze(self, frame: np.ndarray) -> List[dict]:
        """Run the existing detection pipeline on one frame.

        Returns a list of ``{"type", "bbox": (x1, y1, x2, y2)}`` for enabled
        categories only. Values are intentionally dropped from the result.
        """
        return self._regions_from_tokens(extract_text_from_image(frame))

    def analyze_bands(self, frame: np.ndarray, bands: List[tuple],
                      stop: Optional[threading.Event] = None) -> Optional[List[dict]]:
        """Like ``analyze`` but OCRs only the given full-width row bands.

        Bands are stacked into one image so a single OCR call covers them all;
        boxes come back in full-frame screen coordinates. Returns None if
        ``stop`` was set while OCR ran.
        """
        canvas, offsets = _composite(frame, bands)
        tokens = extract_text_from_image(canvas)
        if stop is not None and stop.is_set():
            return None
        return self._regions_from_tokens(_map_tokens(tokens, offsets))

    def _regions_from_tokens(self, extracted: List[dict]) -> List[dict]:
        if not extracted:
            return []
        full_text = self._full_text(extracted)

        findings = detect_sensitive_data(full_text, extracted)
        findings.extend(detect_layout_sensitive_data(extracted))
        findings.extend(detect_custom_rules(full_text, extracted))
        if self.config.use_nlp:
            # Optional and off by default: GLiNER/spaCy are too slow per frame.
            from modules.hybrid_analyzer import enrich_with_hybrid_analysis
            findings, _ = enrich_with_hybrid_analysis(full_text, extracted, findings, {})
        raw = [dict(f) for f in findings]
        findings = resolve_findings(findings, extracted)
        # Live masking covers what ANY detector flagged, not only the resolver's
        # pick. Measured on a real screen: the resolver kept "Bank Account
        # Number = 1234 5678" and dropped the full 16-digit match, which left
        # "9012 3456" readable. For a screen share, over-masking beats that.
        # Raw name/address guesses are noisy (live they blurred words like
        # "team"), so only the resolver's picks are used for that category.
        raw = [f for f in raw if _TYPE_TO_CATEGORY.get(f.get("type")) != "personal"]
        findings = [f for f in findings + raw if self._category_enabled(f.get("type"))]

        regions = []
        for region in match_findings_to_regions(extracted, findings):
            x1, y1, x2, y2 = region["bbox"]
            regions.append({"type": region["type"], "bbox": (int(x1), int(y1), int(x2), int(y2))})
        # The detector reports a repeated value once and the masker places it
        # once, so a value shown twice on screen would stay visible at the other
        # spot. Mask every line where it occurs.
        extra = []
        for finding in findings:
            for bbox in _all_occurrences(extracted, finding):
                extra.append({"type": finding.get("type"), "bbox": bbox})
        net = [r for r in _safety_net(extracted) if self._category_enabled(r["type"])]
        return _merge_regions([], regions + extra + net)

    # -- masking ---------------------------------------------------------------
    def _mask_region(self, canvas: np.ndarray, bbox) -> None:
        h, w = canvas.shape[:2]
        pad = self.config.pad
        x1 = max(0, int(bbox[0]) - pad)
        y1 = max(0, int(bbox[1]) - pad)
        x2 = min(w, int(bbox[2]) + pad)
        y2 = min(h, int(bbox[3]) + pad)
        if x2 <= x1 or y2 <= y1:
            return
        roi = canvas[y1:y2, x1:x2]
        style = self.config.mask_style
        if style == "solid":
            canvas[y1:y2, x1:x2] = 0
        elif style == "pixelate":
            blocks = max(1, self.config.pixelate_blocks)
            small = cv2.resize(roi, (max(1, (x2 - x1) // blocks), max(1, (y2 - y1) // blocks)),
                               interpolation=cv2.INTER_LINEAR)
            canvas[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        else:  # blur (default)
            k = self.config.blur_kernel | 1  # force odd
            canvas[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)

    def obscure(self, canvas: np.ndarray, rect) -> None:
        """Fail-safe cover for an area that changed and has not been re-checked.

        Much stronger than the normal mask (any text inside is unreadable) and
        cheap on large areas: a 16x downscale/upscale instead of a big kernel.
        """
        x1, y1, x2, y2 = (int(v) for v in rect)
        if x2 <= x1 or y2 <= y1:
            return
        if self.config.mask_style == "solid":
            canvas[y1:y2, x1:x2] = 0
            return
        roi = canvas[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 16), max(1, (y2 - y1) // 16)),
                           interpolation=cv2.INTER_AREA)
        canvas[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)

    def render(self, frame: np.ndarray, regions: List[dict]) -> np.ndarray:
        """Return a masked COPY of ``frame``; the input is never modified."""
        protected = frame.copy()
        for region in regions:
            self._mask_region(protected, region["bbox"])
        return protected

    # -- full per-frame step ---------------------------------------------------
    def process(self, frame: np.ndarray) -> np.ndarray:
        """Change-detect, (re)analyze only when needed, then mask the frame."""
        self.frames_processed += 1
        frame_hash = _average_hash(frame)
        if _hash_distance(frame_hash, self._last_hash) >= self.config.change_threshold:
            start = time.perf_counter()
            try:
                self._regions = self.analyze(frame)
            except Exception:
                # Keep the previous region map rather than dropping protection;
                # the exception type is intentionally not logged (OCR text/paths).
                pass
            else:
                self.detections_run += 1
                self.last_detect_ms = round((time.perf_counter() - start) * 1000, 1)
            self._last_hash = frame_hash
        self.regions_hidden = len(self._regions)
        return self.render(frame, self._regions)

    def set_regions(self, regions: List[dict]) -> None:
        self._regions = regions
        self.regions_hidden = len(regions)


# --- Screen source + output sink --------------------------------------------

class LiveDependencyError(RuntimeError):
    """Raised when an OS component for live mode is missing. Carries setup help."""

    def __init__(self, message: str, setup: Optional[List[str]] = None):
        super().__init__(message)
        self.setup = setup or []


class MSSSource:
    """Full-screen capture via the ``mss`` library (BGR frames).

    IMPORTANT: an ``mss`` instance is bound to the thread that created it, so it
    must be created on the SAME thread that calls grab(). The session grabs on
    its pump thread, so we only read geometry here (request thread) and create
    the real capture handle lazily inside grab(). Creating it in __init__ caused
    every grab() to fail on the pump thread (Frames processed stuck at 0).
    The pump thread also closes it (see LiveSession._pump_loop).
    """

    def __init__(self, monitor: int = 1):
        try:
            import mss
        except Exception as exc:  # pragma: no cover - depends on OS install
            raise LiveDependencyError(
                "Screen capture needs the 'mss' package.",
                ["pip install mss"],
            ) from exc
        self._monitor_index = int(monitor)
        with mss.mss() as sct:  # temporary, same thread: just read geometry
            mons = sct.monitors
            mon = mons[self._monitor_index] if self._monitor_index < len(mons) else mons[0]
            self._mon = {"left": int(mon["left"]), "top": int(mon["top"]),
                         "width": int(mon["width"]), "height": int(mon["height"])}
        self.width = self._mon["width"]
        self.height = self._mon["height"]
        self._sct = None
        self._last_raw = None
        self._last_frame: Optional[np.ndarray] = None

    def grab(self) -> np.ndarray:
        """Return the screen as BGR. If the screen is byte-identical to the last
        grab, the SAME array object is returned (no colour conversion), which
        lets the session skip all work on a static screen."""
        if self._sct is None:
            import mss
            self._sct = mss.mss()  # created on THIS (pump) thread
        shot = self._sct.grab(self._mon)
        raw = getattr(shot, "raw", None)
        if raw is not None and self._last_frame is not None and raw == self._last_raw:
            return self._last_frame
        frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        self._last_raw, self._last_frame = raw, frame
        return frame

    def close(self) -> None:
        self._last_raw = self._last_frame = None
        sct, self._sct = self._sct, None
        if sct is None:
            return
        try:
            sct.close()
        except Exception:
            pass


WINDOW_TITLE = "SnapSecure Protected View"


# --- Presenter blackout hotkey -----------------------------------------------

BLACKOUT_HOTKEY_LABEL = "Ctrl+Alt+B"


class BlackoutHotkey:
    """Global Ctrl+Alt+B (Windows) that calls ``on_press``.

    Lives only while a live session runs. Its thread blocks in GetMessage, so
    it costs no CPU between presses. Same RegisterHotKey approach as the
    clipboard guard's Ctrl+Alt+V.
    """

    _ID = 0x5B0B
    _MOD_ALT, _MOD_CONTROL, _MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
    _VK_B = 0x42
    _WM_HOTKEY, _WM_QUIT = 0x0312, 0x0012

    def __init__(self, on_press: Callable[[], object]):
        self.on_press = on_press
        self.registered = False
        self._thread: Optional[threading.Thread] = None
        self._thread_id = None
        self._ready = threading.Event()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="LiveBlackoutHotkey", daemon=True)
        self._thread.start()
        self._ready.wait(2.0)

    def _run(self) -> None:
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()
        self.registered = bool(user32.RegisterHotKey(
            None, self._ID, self._MOD_CONTROL | self._MOD_ALT | self._MOD_NOREPEAT, self._VK_B))
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)   # make sure the queue exists
        self._ready.set()
        if not self.registered:
            return      # e.g. another app owns Ctrl+Alt+B; the on-page button still works
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == self._WM_HOTKEY and msg.wParam == self._ID:
                    try:
                        self.on_press()
                    except Exception:
                        pass
        finally:
            user32.UnregisterHotKey(None, self._ID)

    def stop(self) -> None:
        if self._thread_id and self._thread and self._thread.is_alive():
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, self._WM_QUIT, 0, 0)
            self._thread.join(timeout=2.0)


def _build_hotkey(on_press):
    """Builder kept module-level so tests can swap it out."""
    import sys
    if sys.platform != "win32":
        return None
    return BlackoutHotkey(on_press)


# --- Browser-tab stream output (Google Meet, driver-free) --------------------

class BrowserStreamSink:
    """Serve masked frames as MJPEG for a Chrome tab the user shares in Meet.

    This is the driver-free Google Meet path: the user opens /live/view in a
    Chrome tab and shares it with Present now -> Chrome Tab. The tab renders the
    live masked desktop, so meeting participants see the masked copy while the
    user keeps their real screen. Works on a single monitor; no virtual display.

    The session only calls send() when the masked output changed, so a static
    screen costs no JPEG encoding. Stream readers block in wait_for() instead of
    polling.
    """

    def __init__(self, width: int, height: int, fps: int = 20):
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.kind = "browser"
        self.device = WINDOW_TITLE
        self.share_target = WINDOW_TITLE + " (Chrome tab)"
        self.share_hint = (
            "In Google Meet: Present now -> Chrome Tab -> '" + WINDOW_TITLE + "'. "
            "Open the protected view tab first and keep it in the background; "
            "participants see the masked desktop, you keep your real screen."
        )
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._closed = False
        self.encode_ms = 0.0

    def send(self, frame: np.ndarray) -> None:
        if self._closed:
            return
        start = time.perf_counter()
        # Keep the stream light for a meeting tab.
        if frame.shape[1] > 1600:
            scale = 1600.0 / frame.shape[1]
            frame = cv2.resize(frame, (1600, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()
        self.encode_ms = round((time.perf_counter() - start) * 1000, 1)

    def latest(self):
        with self._cond:
            return self._jpeg, self._seq

    @property
    def closed(self) -> bool:
        return self._closed

    def wait_for(self, last_seq: int, timeout: float):
        """Block until a frame newer than ``last_seq`` exists, the sink closes,
        or ``timeout`` passes. Returns (jpeg, seq)."""
        with self._cond:
            self._cond.wait_for(lambda: self._closed or (self._jpeg is not None and self._seq != last_seq),
                                timeout=timeout)
            return self._jpeg, self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# --- Session (two threads: capture/pump + detector) --------------------------

class LiveSession:
    """Runs the live pipeline in the background.

    Pump thread (owns capture, output and all mask state):
      grab -> tile-diff against ``_ref_gray`` (the pixels the current region map
      was computed for) -> any tile that differs is DIRTY and is fail-safe
      obscured in the output until the detector has re-checked it. Regions are
      therefore never applied to content they were not computed for; a change
      shows as a brief blur, never as unmasked text.
      It only renders/encodes when the screen or the mask state changed, and
      drops to ``idle_fps`` when the screen is static.

    Detector thread (event-driven, no polling):
      waits for a job from the pump, OCRs only the full-width row bands that
      changed (plus a margin), posts the regions back. No change -> no OCR.

    Scrolling: if a large dirty area is a vertical shift of the old content,
    the reference image and regions are shifted with it, so only the newly
    exposed strip needs OCR. The shift is only kept if the pixels verify it.
    """

    def __init__(self, source, sink, processor: LivePrivacyProcessor,
                 target_fps: int = 20, detect_interval: float = 0.4,
                 idle_fps: float = 8.0):
        self.source = source
        self.sink = sink
        self.processor = processor
        self.target_fps = max(1, target_fps)
        self.idle_fps = max(0.5, min(float(idle_fps), float(self.target_fps)))
        # Longest the detector waits for a changing screen to settle before it
        # analyzes anyway (it normally starts as soon as changes pause).
        self.detect_interval = detect_interval
        self.settle_s = 0.08            # pause that counts as "changes stopped"
        self.active_window_s = 1.0      # stay at full fps this long after a change
        self.band_margin = 64           # px of context above/below changed rows
        self.sweep_after_s = 5.0        # safety re-scan after this long without changes (0 = off)
        self.sweep_chunk = 420          # px rows per re-scan chunk ...
        self.sweep_overlap = 100        # ... overlapping so no line is cut
        self._sweep_wanted = False
        self._sweep_queue: List[tuple] = []
        self.scroll_compensation = True
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._latest: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self.active = False
        self.started_at: Optional[float] = None
        self.last_error: Optional[str] = None
        # Display identities for status/overlay (set by start_live_session).
        self.capture_display = None
        self.protected_display_label = "browser tab"

        # Pump-owned mask state.
        self._ref_gray: Optional[np.ndarray] = None
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._fresh_burst = True
        self._dirty: Optional[np.ndarray] = None   # tiles pending re-check
        self._force: Optional[np.ndarray] = None   # tiles dirty regardless of pixels
        self._epoch = 0                            # bumps when geometry shifts
        self._shift_log: List[tuple] = []          # (epoch_after, dy, x0, x1, y0, y1)
        self._job: Optional[dict] = None           # in-flight detector job
        self._retry_at = 0.0
        self._last_change = 0.0
        self._dirty_since: Optional[float] = None
        self._needs_emit = True
        # Detector <-> pump hand-off.
        self._job_event = threading.Event()
        self._wake = threading.Event()
        self._result: Optional[tuple] = None

        # Metrics: counts and timings only.
        self.frames_sent = 0
        self.frames_skipped = 0
        self.jobs_discarded = 0
        self.jobs_replayed = 0
        self.scrolls_compensated = 0
        self.sweeps_run = 0
        self.dirty_tiles = 0
        self.last_clear_ms = 0.0       # change seen -> fully re-checked mask
        self.last_frame_ms = 0.0       # grab -> frame handed to the sink
        self.last_band_rows = 0        # px rows OCR'd in the last pass
        self.mode = "idle"
        # Presenter blackout: hides the whole view; detection keeps running.
        self.blackout = False
        self._blackout_shown = False
        self._rescan_requested = False
        self.hotkey = None             # global hotkey listener (set by start_live_session)

    def start(self) -> None:
        if self.active:
            return
        self._stop.clear()
        self.active = True
        self.started_at = time.time()
        pump = threading.Thread(target=self._pump_loop, name="LivePump", daemon=True)
        detect = threading.Thread(target=self._detect_loop, name="LiveDetect", daemon=True)
        self._threads = [pump, detect]
        for t in self._threads:
            t.start()

    # -- pump ------------------------------------------------------------------
    def _pump_loop(self) -> None:
        # This thread OWNS the output sink and the capture handle: it creates
        # them lazily, uses them every frame, and tears them down here on exit
        # (mss handles are thread-bound).
        try:
            while not self._stop.is_set():
                tick = time.perf_counter()
                try:
                    frame = self.source.grab()
                except Exception as exc:
                    self.last_error = type(exc).__name__  # never the message (may leak)
                    self._stop.wait(0.1)
                    continue
                self.processor.frames_processed += 1
                with self._lock:
                    self._latest = frame
                try:
                    self._step(frame, tick)
                except Exception as exc:
                    # Do NOT swallow silently into a dead loop: record it and keep
                    # going so a transient error can't stall the stream.
                    self.last_error = type(exc).__name__
                recent = (tick - self._last_change) < self.active_window_s
                self.mode = "active" if recent else "idle"
                frame_time = 1.0 / (self.target_fps if recent else self.idle_fps)
                remaining = frame_time - (time.perf_counter() - tick)
                if remaining > 0:
                    self._wake.wait(remaining)   # a detector result wakes us early
                self._wake.clear()
        finally:
            for closable in (self.sink, self.source):
                try:
                    closable.close()
                except Exception:
                    pass

    def _step(self, frame: np.ndarray, tick: float) -> None:
        if self._rescan_requested:
            # Settings that change WHAT is detected: re-read everything.
            self._rescan_requested = False
            self._ref_gray = None
            self._dirty = None
            self._fresh_burst = True
        if frame is self._prev_frame:
            # MSSSource hands back the same object for a byte-identical screen.
            changed, gray = False, self._prev_gray
        else:
            gray = _to_gray(frame)
            changed = (self._prev_gray is None or self._prev_gray.shape != gray.shape
                       or not np.array_equal(self._prev_gray, gray))
            self._prev_frame, self._prev_gray = frame, gray
        if changed:
            if tick - self._last_change >= self.active_window_s:
                self._fresh_burst = True     # first change after a quiet spell
            self._last_change = tick
        applied = self._apply_result(gray)
        if changed or applied or self._dirty is None:
            self._update_dirty(gray, changed or applied, tick)
            self._needs_emit = True
        self._maybe_schedule(frame, gray, tick)
        if self.blackout:
            # Detection above keeps running; viewers only get one black frame
            # (no re-encoding while the screen changes underneath).
            if not self._blackout_shown:
                self._emit_blackout(frame, tick)
            else:
                self.frames_skipped += 1
            self._needs_emit = False
            return
        if self._needs_emit or self._blackout_shown:
            self._emit(frame, tick)
            self._needs_emit = False
            self._blackout_shown = False
        else:
            self.frames_skipped += 1

    # -- presenter controls (called from Flask / hotkey threads) -----------------
    def set_blackout(self, on: bool) -> bool:
        self.blackout = bool(on)
        self._wake.set()               # show/hide on the next tick, not after idle sleep
        return self.blackout

    def toggle_blackout(self) -> bool:
        return self.set_blackout(not self.blackout)

    def update_settings(self, mask_style: Optional[str] = None,
                        categories: Optional[Dict[str, bool]] = None) -> None:
        cfg = self.processor.config
        if mask_style in {"blur", "solid", "pixelate"} and mask_style != cfg.mask_style:
            cfg.mask_style = mask_style
            self._needs_emit = True
        if categories is not None and categories != cfg.categories:
            cfg.categories = dict(categories)
            self._rescan_requested = True
        self._wake.set()

    def _update_dirty(self, gray: np.ndarray, changed: bool, now: float) -> None:
        h, w = gray.shape[:2]
        grid = _tile_grid(h, w)
        if self._ref_gray is None or self._ref_gray.shape != gray.shape:
            self._ref_gray = None
            self._force = None
            self._dirty = np.ones(grid, dtype=bool)
        else:
            self._dirty = _dirty_tiles(self._ref_gray, gray)
            if changed and self.scroll_compensation and self._dirty.sum() >= 24:
                self._try_scroll(gray)
            if self._force is not None:
                self._dirty |= self._force
        count = int(self._dirty.sum())
        self.dirty_tiles = count
        if count and self._dirty_since is None:
            self._dirty_since = now
        elif not count and self._dirty_since is not None:
            self.last_clear_ms = round((now - self._dirty_since) * 1000, 1)
            self._dirty_since = None

    def _try_scroll(self, gray: np.ndarray) -> None:
        h, w = gray.shape[:2]
        mask = self._dirty
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        y0, y1 = int(rows[0]) * TILE, min(h, (int(rows[-1]) + 1) * TILE)
        x0, x1 = int(cols[0]) * TILE, min(w, (int(cols[-1]) + 1) * TILE)
        if y1 - y0 < 160 or x1 - x0 < 160:
            return
        ref = self._ref_gray
        found = self._find_scroll(ref, gray, mask, x0, x1, y0, y1)
        if found is None:
            return  # the pixels do not support a pure scroll; keep the blur
        dy, x0, x1, cand, new_mask, keep = found
        exposed = (y0, y0 + dy) if dy > 0 else (y1 + dy, y1)
        # Newly exposed rows keep stale reference pixels that no region describes:
        # force them dirty so they stay covered until the detector reads them.
        force = np.zeros_like(mask) if self._force is None else self._shift_tiles(self._force, dy, x0, x1)
        r0, r1 = exposed[0] // TILE, -(-exposed[1] // TILE)
        c0, c1 = x0 // TILE, -(-x1 // TILE)
        force[r0:r1, c0:c1] = True
        force &= ~keep
        self._ref_gray = cand
        self._force = force
        self.processor.set_regions(_shift_regions_keeping(self.processor._regions, dy, x0, x1, y0, y1, keep))
        self._dirty = new_mask | force
        self._epoch += 1                        # in-flight results must replay this
        self._shift_log.append((self._epoch, dy, x0, x1, y0, y1, keep))
        del self._shift_log[:-64]
        self.scrolls_compensated += 1

    @staticmethod
    def _shifted(ref: np.ndarray, dy: int, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
        cand = ref.copy()
        if dy > 0:
            cand[y0 + dy:y1, x0:x1] = ref[y0:y1 - dy, x0:x1]
        else:
            cand[y0:y1 + dy, x0:x1] = ref[y0 - dy:y1, x0:x1]
        return cand

    def _find_scroll(self, ref, gray, mask, x0, x1, y0, y1):
        """Find a vertical shift and the column span it applies to.

        Only part of the changed area may have scrolled (e.g. a document next
        to a window that changed on its own), so the shift is estimated on the
        whole area and on its thirds, and then applied only to the tile columns
        where it verifiably explains the change. Returns
        (dy, x0, x1, shifted_ref, new_dirty_mask, kept_tiles) or None, where
        kept_tiles did not move (something static on top of the document).
        """
        width = x1 - x0
        windows = [(x0, x1)]
        if width >= 3 * 160:
            step = width // 3
            windows += [(x0 + i * step, x0 + (i + 1) * step) for i in range(3)]
        # Narrow sliding strips too: a static panel or another window can cover
        # every wide strip, while the document still shows between them.
        if width >= 2 * 320:
            windows += [(sx, sx + 320) for sx in range(x0, x1 - 320 + 1, 240)]
        tried = set()
        best = None
        for wx0, wx1 in windows:
            dy = _estimate_dy(ref[y0:y1, wx0:wx1], gray[y0:y1, wx0:wx1])
            if not dy or dy in tried or abs(dy) >= (y1 - y0) - TILE:
                continue
            tried.add(dy)
            # A tile counts as explained if it matches the shifted content OR
            # still matches the old content (a window floating on top of the
            # scrolled document, e.g. the clipboard panel, does not move).
            shifted_mask = _dirty_tiles(self._shifted(ref, dy, x0, x1, y0, y1), gray) & mask
            c0, c1 = x0 // TILE, -(-x1 // TILE)
            before = mask[:, c0:c1].sum(axis=0)
            after = shifted_mask[:, c0:c1].sum(axis=0)
            # Loose on purpose: next to a static panel the scroll also reveals
            # text that was hidden under it, which no shift can explain. Every
            # tile is still verified by its pixels below; this only picks the
            # columns the shift is applied to.
            good = (after <= 0.75 * before) | (before == 0)
            # Bridge short gaps (<= 3 columns) so a few columns full of
            # revealed text do not split the document into two spans.
            n_cols = len(good)
            good = np.array([good[i] or (good[max(0, i - 3):i].any() and good[i + 1:i + 4].any())
                             for i in range(n_cols)], dtype=bool)
            # Longest run of columns the shift explains (needs real evidence).
            run, start, best_run = 0, 0, (0, 0, 0)
            for i, ok in enumerate(good):
                if ok:
                    if run == 0:
                        start = i
                    run += 1
                    if run > best_run[0]:
                        best_run = (run, start, i + 1)
                else:
                    run = 0
            _, s, e = best_run
            if e - s < 5 or int((before[s:e] > 0).sum()) < 3:
                continue
            sx0, sx1 = (c0 + s) * TILE, min(gray.shape[1], (c0 + e) * TILE)
            cand = self._shifted(ref, dy, sx0, sx1, y0, y1)
            cand_dirty = _dirty_tiles(cand, gray)
            keep = cand_dirty & ~mask          # unchanged tiles the shift would break
            new_mask = cand_dirty & mask       # explained by neither: stays dirty
            if new_mask.sum() > 0.7 * mask.sum():
                continue
            if best is None or new_mask.sum() < best[4].sum():
                if keep.any():
                    pix = _tiles_to_pixels(keep, *gray.shape)
                    cand[pix] = ref[pix]
                best = (dy, sx0, sx1, cand, new_mask, keep)
        return best

    @staticmethod
    def _shift_tiles(mask: np.ndarray, dy: int, x0: int, x1: int) -> np.ndarray:
        """Move flagged tiles in columns [x0, x1) by dy px, flagging both tiles
        a non-aligned shift straddles. The old positions now hold content that
        came from elsewhere, so they are only flagged if that content was."""
        out = mask.copy()
        c0, c1 = x0 // TILE, -(-x1 // TILE)
        src = mask[:, c0:c1]
        out[:, c0:c1] = False
        lo, hi = dy // TILE, -(-dy // TILE)
        for k in {lo, hi}:
            moved = np.zeros_like(src)
            if k > 0:
                moved[k:] = src[:-k]
            elif k < 0:
                moved[:k] = src[-k:]
            else:
                moved = src.copy()
            out[:, c0:c1] |= moved
        return out

    def _maybe_schedule(self, frame: np.ndarray, gray: np.ndarray, now: float) -> None:
        if self._job is not None or self._dirty is None or now < self._retry_at:
            return
        if not self._dirty.any():
            self._maybe_sweep(frame, gray, now)
            return
        # Isolated change -> analyze at once. During a burst (typing, scrolling)
        # wait for a short pause, but never longer than detect_interval.
        quiet = (now - self._last_change) >= self.settle_s
        overdue = self._dirty_since is not None and (now - self._dirty_since) >= self.detect_interval
        if not (quiet or overdue or self._fresh_burst):
            return
        self._fresh_burst = False
        h = gray.shape[0]
        core = _row_ranges(self._dirty, h)
        bands = _bands(core, h, margin=self.band_margin, gap=self.band_margin, full_frac=0.6)
        if bands == [(0, h)]:
            core = [(0, h)]
        self._job = {"kind": "dirty", "frame": frame, "gray": gray, "core": core, "bands": bands,
                     "epoch": self._epoch, "full": self._ref_gray is None}
        self.last_band_rows = sum(b - a for a, b in bands)
        if bands != [(0, h)]:
            self._sweep_wanted = True    # band passes lack far-away context
        else:
            self._sweep_wanted, self._sweep_queue = False, []
        self._job_event.set()

    def _maybe_sweep(self, frame: np.ndarray, gray: np.ndarray, now: float) -> None:
        """Safety re-scan with more vertical context than a band pass gets.

        Runs only after the screen has been still for ``sweep_after_s`` and only
        if band passes happened since the last full look. It is split into
        chunks so a new change never waits behind a whole-screen OCR, and it
        only ADDS masks (for content that has not changed since).
        """
        if self.sweep_after_s <= 0 or (now - self._last_change) < self.sweep_after_s:
            return
        if not self._sweep_queue:
            if not self._sweep_wanted:
                return
            h = gray.shape[0]
            step = self.sweep_chunk - self.sweep_overlap
            self._sweep_queue = [(y, min(h, y + self.sweep_chunk)) for y in range(0, max(1, h - self.sweep_overlap), step)]
            self._sweep_wanted = False
        band = self._sweep_queue.pop(0)
        self._job = {"kind": "sweep", "frame": frame, "gray": gray, "core": [], "bands": [band],
                     "epoch": self._epoch, "full": False}
        self.last_band_rows = band[1] - band[0]
        self._job_event.set()

    def _apply_result(self, gray: np.ndarray) -> bool:
        with self._lock:
            result, self._result = self._result, None
        if result is None:
            return False
        job, regions, ms = result
        self._job = None
        if regions is None:
            self._retry_at = time.perf_counter() + 0.5   # error: back off, stay obscured
            return True
        if job["gray"].shape != gray.shape:
            self.jobs_discarded += 1
            return True
        if job["epoch"] != self._epoch:
            # The screen scrolled while OCR ran (on a slow machine a read can
            # take tens of seconds). Replay those scrolls on the result instead
            # of throwing it away.
            shifts = [sh for sh in self._shift_log if sh[0] > job["epoch"]]
            if (job["kind"] != "dirty" or job["full"] or self._ref_gray is None
                    or len(shifts) != self._epoch - job["epoch"]):
                self.jobs_discarded += 1
                return True
            self._apply_replayed(job, regions, shifts)
            self.processor.detections_run += 1
            self.processor.last_detect_ms = ms
            self.jobs_replayed += 1
            return True
        bands = job["bands"]
        if job["kind"] == "sweep":
            if self._ref_gray is None:
                return True
            # Only add masks where the content is still what the sweep read.
            moved = _dirty_tiles(job["gray"], self._ref_gray)
            fresh = []
            for r in regions:
                x1, y1, x2, y2 = r["bbox"]
                if not moved[max(0, y1) // TILE:y2 // TILE + 1, max(0, x1) // TILE:x2 // TILE + 1].any():
                    fresh.append(r)
            self.processor.set_regions(_merge_regions(self.processor._regions, fresh))
            self.sweeps_run += 1
            return True
        if job["full"] or self._ref_gray is None:
            if bands != [(0, gray.shape[0])]:
                return True              # need a full pass first
            self._ref_gray = job["gray"].copy()
            self._force = None
            keep: List[dict] = []
        else:
            # Drop only masks whose content changed (fully inside changed rows).
            # Masks in the unchanged margin stay even if this narrower pass
            # missed them (e.g. their label is outside the band): over-masking
            # is acceptable, unmasking unchanged content is not.
            keep = [r for r in self.processor._regions if not _region_inside_rows(r["bbox"], job["core"])]
            for a, b in job["core"]:
                self._ref_gray[a:b] = job["gray"][a:b]
                if self._force is not None:
                    self._force[a // TILE:-(-b // TILE)] = False
        self.processor.set_regions(_merge_regions(keep, regions))
        self.processor.detections_run += 1
        self.processor.last_detect_ms = ms
        return True

    def _apply_replayed(self, job: dict, regions: List[dict], shifts: List[tuple]) -> None:
        """Apply a result computed before ``shifts`` happened.

        The snapshot, the rows it checked and its mask boxes are all moved
        exactly as the reference was moved. Only tiles that are still fully
        covered by checked rows afterwards count as checked; rows that scrolled
        in from outside stay unchecked (and obscured).
        """
        snap = job["gray"]
        h, w = snap.shape
        cov = np.zeros((h, w), dtype=np.uint8)
        for a, b in job["core"]:
            cov[a:b] = 1
        moved = regions
        for _epoch, dy, x0, x1, y0, y1, keep in shifts:
            new_snap = self._shifted(snap, dy, x0, x1, y0, y1)
            new_cov = self._shifted(cov, dy, x0, x1, y0, y1)
            if dy > 0:
                new_cov[y0:y0 + dy, x0:x1] = 0      # rows that scrolled in: not checked
            else:
                new_cov[y1 + dy:y1, x0:x1] = 0
            if keep.any():                          # tiles that did not move
                pix = _tiles_to_pixels(keep, h, w)
                new_snap[pix] = snap[pix]
                new_cov[pix] = cov[pix]
            snap, cov = new_snap, new_cov
            moved = _shift_regions_keeping(moved, dy, x0, x1, y0, y1, keep)
        valid = _full_tiles(cov)
        if not valid.any():
            return
        pix = _tiles_to_pixels(valid, h, w)
        self._ref_gray[pix] = snap[pix]
        if self._force is not None:
            self._force &= ~valid

        def tiles_of(bbox):
            x1_, y1_, x2_, y2_ = bbox
            return valid[max(0, y1_) // TILE:max(0, y2_ - 1) // TILE + 1,
                         max(0, x1_) // TILE:max(0, x2_ - 1) // TILE + 1]

        # Same rule as a normal pass: drop old boxes only where everything
        # under them was re-checked; add the replayed boxes that touch it.
        keep = [r for r in self.processor._regions if not tiles_of(r["bbox"]).all()]
        fresh = [r for r in moved if tiles_of(r["bbox"]).any()]
        self.processor.set_regions(_merge_regions(keep, fresh))

    def _emit(self, frame: np.ndarray, tick: float) -> None:
        h, w = frame.shape[:2]
        out = self.processor.render(frame, self.processor._regions)
        if self.processor.config.failsafe_blur:
            for rect in _tile_rects(self._dirty, h, w):
                self.processor.obscure(out, rect)
        if getattr(self.sink, "kind", None) in ("window", "browser"):
            self._annotate(out)
        self.sink.send(out)
        self.frames_sent += 1
        self.last_frame_ms = round((time.perf_counter() - tick) * 1000, 1)

    def _emit_blackout(self, frame: np.ndarray, tick: float) -> None:
        h, w = frame.shape[:2]
        out = np.zeros_like(frame)
        text = "Screen hidden by the presenter"
        scale = max(0.6, w / 1600.0)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(out, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (150, 150, 150), 2, cv2.LINE_AA)
        self.sink.send(out)
        self.frames_sent += 1
        self._blackout_shown = True
        self.last_frame_ms = round((time.perf_counter() - tick) * 1000, 1)

    def _annotate(self, frame):
        """Small, unobtrusive status banner, drawn in place on the output copy."""
        try:
            label = "SNAPSECURE PROTECTED VIEW"
            info = f"Regions hidden: {self.processor.regions_hidden}   (masked for Google Meet)"
            if self.dirty_tiles:
                info = f"Regions hidden: {self.processor.regions_hidden}   (checking changes...)"
            w = min(560, frame.shape[1])          # compact banner, top-left only
            cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
            cv2.putText(frame, label, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (105, 240, 199), 2)
            cv2.putText(frame, info, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 240, 255), 1)
        except Exception:
            pass
        return frame

    def processor_regions_lock(self):
        return self._lock

    # -- detector ----------------------------------------------------------------
    def _detect_loop(self) -> None:
        while not self._stop.is_set():
            self._job_event.wait()          # no timeout: zero wakeups while idle
            self._job_event.clear()
            if self._stop.is_set():
                break
            job = self._job
            if job is None:
                continue
            start = time.perf_counter()
            try:
                regions = self.processor.analyze_bands(job["frame"], job["bands"], self._stop)
            except Exception as exc:
                self.last_error = type(exc).__name__
                regions = None
            if self._stop.is_set():
                break
            ms = round((time.perf_counter() - start) * 1000, 1)
            with self._lock:
                self._result = (job, regions, ms)
            self._wake.set()

    def stop(self, timeout: float = 15.0) -> None:
        if self.hotkey is not None:
            try:
                self.hotkey.stop()
            except Exception:
                pass
            self.hotkey = None
        self._stop.set()
        self._job_event.set()
        self._wake.set()
        deadline = time.perf_counter() + timeout
        for t in self._threads:
            t.join(timeout=max(0.1, deadline - time.perf_counter()))
        self.active = False
        # The pump thread already closed sink + source on its own thread; these
        # calls are idempotent and only matter if the pump never started.
        for closable in (self.sink, self.source):
            if hasattr(closable, "close"):
                try:
                    closable.close()
                except Exception:
                    pass

    def threads_alive(self) -> int:
        return sum(1 for t in self._threads if t.is_alive())

    def stats(self) -> dict:
        return {
            "active": self.active,
            "mode": self.mode,
            "frames_processed": self.processor.frames_processed,
            "frames_sent": self.frames_sent,
            "frames_skipped": self.frames_skipped,
            "detections_run": self.processor.detections_run,
            "jobs_discarded": self.jobs_discarded,
            "jobs_replayed": self.jobs_replayed,
            "scrolls_compensated": self.scrolls_compensated,
            "sweeps_run": self.sweeps_run,
            "regions_hidden": self.processor.regions_hidden,
            "pending_tiles": self.dirty_tiles,
            "last_detect_ms": self.processor.last_detect_ms,
            "last_clear_ms": self.last_clear_ms,
            "last_frame_ms": self.last_frame_ms,
            "last_band_rows": self.last_band_rows,
            "mask_style": self.processor.config.mask_style,
            "failsafe_blur": self.processor.config.failsafe_blur,
            "blackout": self.blackout,
            "hotkey": BLACKOUT_HOTKEY_LABEL if (self.hotkey and self.hotkey.registered) else None,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0,
            "device": getattr(self.sink, "device", None),
            "output_kind": getattr(self.sink, "kind", "camera"),
            "share_target": getattr(self.sink, "share_target", None),
            "share_hint": getattr(self.sink, "share_hint", None),
            "capture_display": self.capture_display,
            "last_error": self.last_error,
        }




# --- Availability + Flask-facing singleton -----------------------------------

def availability() -> dict:
    """Report readiness for the browser-tab output (no side effects)."""
    def _importable(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False
    screen = _importable("mss")
    return {
        "screen_capture": screen,
        "browser_share": True,
        "browser_ready": screen,
        "ready": screen,
        "setup": [] if screen else ["pip install mss"],
        "notes": [
            "Protected Browser Tab works on a single monitor with no driver: share "
            "the 'SnapSecure Protected View' tab in Google Meet (Present now -> "
            "Chrome Tab). You keep your real screen; viewers see the masked copy.",
        ],
    }


# Builders are module-level so tests can replace them with fakes.
def _build_source(config: dict):
    return MSSSource(monitor=int(config.get("monitor", 1)))


def _build_sink(output_kind: str, width: int, height: int, config: dict):
    """Build the output sink. Only the driver-free browser-tab output exists."""
    return BrowserStreamSink(width, height, fps=int(config.get("fps", 20)))


_SESSION: Optional[LiveSession] = None


def current_stream_sink():
    """Return the active browser-stream sink, or None. Used by /live/stream."""
    with _SESSION_LOCK:
        session = _SESSION
    if session and session.active and getattr(session.sink, "kind", None) == "browser":
        return session.sink
    return None
_SESSION_LOCK = threading.Lock()


def _config_from_request(data: dict) -> LivePrivacyConfig:
    cats = default_categories()
    requested = data.get("categories")
    if isinstance(requested, dict):
        for name in ALL_CATEGORIES:
            cats[name] = bool(requested.get(name, False))
    style = data.get("mask_style", "blur")
    if style not in {"blur", "solid", "pixelate"}:
        style = "blur"
    return LivePrivacyConfig(categories=cats, mask_style=style,
                             failsafe_blur=bool(data.get("failsafe_blur", False)))


def start_live_session(data: Optional[dict] = None) -> dict:
    """Start the singleton live session (browser-tab output). JSON-safe result."""
    global _SESSION
    data = data or {}
    capture_monitor = int(data.get("monitor", 1))
    with _SESSION_LOCK:
        if _SESSION and _SESSION.active:
            return {"ok": False, "error": "Live Privacy Mode is already running."}
        try:
            source = _build_source(data)            # captures the primary monitor
        except LiveDependencyError as exc:
            return {"ok": False, "error": str(exc), "setup": exc.setup}
        try:
            sink = _build_sink("browser", source.width, source.height, data)
        except LiveDependencyError as exc:
            source.close()
            return {"ok": False, "error": str(exc), "setup": exc.setup}

        processor = LivePrivacyProcessor(_config_from_request(data))
        # Build + initialise the OCR engine off the request thread so the first
        # screen change is masked without a one-off model-load stall (~1-2 s).
        threading.Thread(target=warm_live_ocr, name="LiveOCRWarmup", daemon=True).start()
        session = LiveSession(source, sink, processor, target_fps=int(data.get("fps", 20)))
        session.capture_display = {"index": capture_monitor,
                                   "width": source.width, "height": source.height}
        session.protected_display_label = "browser tab"
        print(f"[LivePrivacy] start: capture monitor index={capture_monitor} "
              f"size={source.width}x{source.height} output=browser-tab")
        session.start()
        try:
            hotkey = _build_hotkey(session.toggle_blackout)
            if hotkey is not None:
                hotkey.start()
            session.hotkey = hotkey
        except Exception:
            session.hotkey = None          # the on-page button still works
        _SESSION = session
        stats = session.stats()
        return {
            "ok": True,
            "output": "browser",
            "device": stats.get("device"),
            "share_target": stats.get("share_target"),
            "share_hint": stats.get("share_hint"),
        }


def stop_live_session() -> dict:
    global _SESSION
    with _SESSION_LOCK:
        if not _SESSION or not _SESSION.active:
            return {"ok": True, "active": False}
        _SESSION.stop()
        result = {"ok": True, "active": False}
        _SESSION = None
        return result


def set_live_blackout(on: Optional[bool] = None) -> dict:
    """Hide (on=True) / show (False) the whole shared view; None toggles.
    Sensitive-data detection keeps running either way."""
    with _SESSION_LOCK:
        session = _SESSION if (_SESSION and _SESSION.active) else None
    if session is None:
        return {"ok": False, "error": "Live Privacy Mode is not running.", "blackout": False}
    state = session.toggle_blackout() if on is None else session.set_blackout(on)
    return {"ok": True, "blackout": state}


def update_live_settings(data: Optional[dict] = None) -> dict:
    """Change mask style / categories of the running session without restarting."""
    data = data or {}
    with _SESSION_LOCK:
        session = _SESSION if (_SESSION and _SESSION.active) else None
    if session is None:
        return {"ok": False, "error": "Live Privacy Mode is not running."}
    categories = None
    if isinstance(data.get("categories"), dict):
        categories = {name: bool(data["categories"].get(name, False)) for name in ALL_CATEGORIES}
    session.update_settings(mask_style=data.get("mask_style"), categories=categories)
    return {"ok": True, "mask_style": session.processor.config.mask_style}


def live_status() -> dict:
    with _SESSION_LOCK:
        if not _SESSION:
            status = {"active": False}
        else:
            status = _SESSION.stats()
    status["availability"] = availability()
    return status
