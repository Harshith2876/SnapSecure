"""Invisible Protection: noisy screenshots that a passphrase holder can restore.

Flow (protect)
  1. The sensitive regions are taken from SnapSecure's normal scan (the same
     findings the results page already shows) — no second detection pass. Every
     occurrence of every value is boxed, detectors' raw hits are kept even when
     the resolver keeps a shorter match, and the live-mode safety net (8+ digit
     runs, emails) adds anything the detectors missed. Overlapping boxes merge.
  2. region_noise overwrites only those boxes with a noisy, low-contrast version
     of themselves (fast, no OCR engine involved).
  3. The ORIGINAL pixels of every box go into an AES-256-GCM sealed manifest
     (stego_manifest), keyed by the recovery passphrase, hidden in the PNG.
  4. The final PNG is re-read and its manifest re-authenticated on exactly the
     bytes the user downloads, proving the file is restorable.

Flow (restore)
  Read the manifest from the pixels (or the PNG chunk), check it belongs to
  this exact image, decrypt it with the passphrase, paste the original pixels
  back into the protected boxes.

This module never loads an OCR engine, never optimises against a recogniser and
never re-reads the result to test it against OCR. Protection is "add noise";
confidentiality and recovery come from the encrypted manifest, not from hiding.

Never logged or returned: detected values, recovered pixels' text, passphrases.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from typing import Callable, List, Optional

import numpy as np

from modules import region_noise
from modules import stego_manifest as sm

TECHNIQUE = "region-noise-v1"
JOB_TTL_SECONDS = 1800
MAX_JOBS = 10
REGION_PAD = 4            # px around each detected value (covers the headroom ramp)

_JOBS: "OrderedDict[str, dict]" = OrderedDict()
_RESTORED: "OrderedDict[str, dict]" = OrderedDict()
_LOCK = threading.Lock()


# --- region selection (reuses the existing detection results) -----------------------

def _tokens_text_in(extracted, bbox) -> str:
    x1, y1, x2, y2 = bbox
    words = []
    for t in extracted or []:
        xs = [p[0] for p in t["bbox"]]
        ys = [p[1] for p in t["bbox"]]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            words.append(t.get("text", ""))
    return " ".join(words)


def _value_boxes(extracted, value: str) -> List[tuple]:
    """Character-level boxes of ``value`` on every OCR line that contains it.

    OCR sometimes returns a whole line ("Aadhaar No: 2345 6789 0123") as one
    word box; the detector's box for the value is then the whole line, label
    included. Here each character gets an x-range (interpolated across its
    token, as the live-mode safety net does) so only the value is covered,
    with one character of slack on each side. Empty if the value is not found
    (the caller then keeps the detector's own, wider box: never skip)."""
    import re
    from modules.masker import _bbox_coords, _group_by_line
    target = re.sub(r"[^a-z0-9@]", "", (value or "").lower())
    if len(target) < 4:
        return []
    boxes = []
    for line_items in _group_by_line(extracted).values():
        norm, spans, ys = [], [], []
        for tok in line_items:
            text = tok.get("text") or ""
            if not text:
                continue
            x1, y1, x2, y2 = _bbox_coords(tok["bbox"])
            ys.append((y1, y2))
            for i, ch in enumerate(text):
                c = ch.lower()
                if re.match(r"[a-z0-9@]", c):
                    norm.append(c)
                    spans.append((x1 + (x2 - x1) * i / len(text), x1 + (x2 - x1) * (i + 1) / len(text)))
        line = "".join(norm)
        start = line.find(target)
        while start != -1:
            end = start + len(target) - 1
            char_w = max(4.0, (spans[end][1] - spans[start][0]) / len(target))
            boxes.append((int(spans[start][0] - char_w), min(y for y, _ in ys),
                          int(spans[end][1] + char_w), max(y for _, y in ys)))
            start = line.find(target, start + 1)
    return boxes


def find_regions(bgr: np.ndarray, analyze: Optional[Callable] = None, *,
                 extracted: Optional[list] = None, findings: Optional[list] = None):
    """Merged, padded sensitive-value boxes for ``bgr``.

    If ``extracted`` and ``findings`` are given (the results page already has
    them), they are used directly and no detection runs. Otherwise ``analyze``
    (or the app's pipeline) is called to produce them. Returns (regions, info).
    """
    from modules.live_privacy import _all_occurrences, _safety_net
    from modules.masker import match_findings_to_regions
    if extracted is None or findings is None:
        if analyze is None:
            from app import analyze_image as analyze
        extracted, findings, _risk, _context = analyze(bgr)
    h, w = bgr.shape[:2]
    raw: List[region_noise.Region] = []
    for f in findings:
        value = str(f.get("value", ""))
        precise = _value_boxes(extracted, value)
        if precise:
            # Exact character spans of every occurrence (label left untouched).
            raw.extend(region_noise.Region(b, f.get("type", ""), [value]) for b in precise)
            continue
        # Value not locatable in the OCR text: keep the detectors' (wider) boxes.
        for region in match_findings_to_regions(extracted, [f]):
            raw.append(region_noise.Region(tuple(int(v) for v in region["bbox"]), region["type"], [value]))
        for bbox in _all_occurrences(extracted, f):
            raw.append(region_noise.Region(bbox, f.get("type", ""), [value]))
    for net in _safety_net(extracted):
        raw.append(region_noise.Region(net["bbox"], net["type"], [_tokens_text_in(extracted, net["bbox"])]))
    padded = []
    for r in raw:
        x1, y1, x2, y2 = region_noise.expand(r.bbox, REGION_PAD, w, h)
        if x2 - x1 >= 6 and y2 - y1 >= 6:
            padded.append(region_noise.Region((x1, y1, x2, y2), r.kind, [v for v in r.values if v]))
    regions = region_noise.merge_boxes(padded)
    types = sorted({k for r in regions for k in r.kind.split(" + ") if k})
    info = {"ocr_tokens": len(extracted or []), "findings": len(findings or []), "types": types}
    return regions, info


# --- protect -------------------------------------------------------------------------

def protect_image(source, passphrase: str,
                  progress: Optional[Callable[[str], None]] = None,
                  analyze: Optional[Callable] = None, seed: Optional[int] = None,
                  extracted: Optional[list] = None, findings: Optional[list] = None) -> dict:
    """Protect one screenshot. Returns a result dict with PNG bytes and stats.

    ``source`` may be PNG/image bytes or an already-decoded RGB uint8 array (the
    results page passes the scan's pixels directly). ``extracted`` + ``findings``
    skip detection entirely by reusing the scan's existing results.
    """
    report = progress or (lambda stage: None)
    sm.check_passphrase(passphrase)
    if isinstance(source, np.ndarray):
        rgb = np.ascontiguousarray(source[:, :, :3])
    else:
        rgb, _fmt, _chunk = sm.load_image(source)
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    original_png = sm.png_bytes(rgb)

    report("Finding sensitive information")
    regions, info = find_regions(bgr, analyze, extracted=extracted, findings=findings)
    result = {
        "original_png": original_png, "protected_png": None,
        "regions_detected": len(regions), "regions_protected": 0,
        "types": info["types"], "technique": TECHNIQUE,
        "embedded_in_pixels": False, "embedded_in_png_chunk": False, "recoverable": False,
        "warnings": [], "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
    }
    if info["ocr_tokens"] == 0 and not findings:
        result["warnings"].append("No text could be read from this screenshot, so nothing could be protected.")
        return result
    if not regions:
        result["warnings"].append("No sensitive information was detected; the image was not changed.")
        return result

    report("Adding protective noise")
    protected_bgr = region_noise.add_noise(bgr, regions, seed=seed)
    protected_rgb = np.ascontiguousarray(protected_bgr[:, :, ::-1])

    report("Encrypting recovery data")
    records = [sm.RegionRecord(r.bbox, r.kind, sm.encode_region_png(rgb[r.bbox[1]:r.bbox[3], r.bbox[0]:r.bbox[2]]))
               for r in regions]
    manifest = {"v": 1, "technique": TECHNIQUE, "created": int(time.time())}
    container = sm.seal(protected_rgb, manifest, records, passphrase)
    final_rgb = protected_rgb
    if len(container) <= sm.lsb_capacity_bytes(*protected_rgb.shape[:2]):
        final_rgb = sm.embed_lsb(protected_rgb, container)
        result["embedded_in_pixels"] = True
    else:
        result["warnings"].append("The image is too small to hide the recovery data in its pixels; "
                                  "it is stored in the PNG file only (keep the file unedited).")
    png = sm.png_bytes(final_rgb, container)
    result["embedded_in_png_chunk"] = True

    report("Verifying the downloadable file")
    reread, fmt, chunk = sm.load_image(png)
    found = sm.extract_lsb(reread) if result["embedded_in_pixels"] else chunk
    _m, back = sm.unseal(found, reread, passphrase)            # proves the file is restorable
    result["recoverable"] = len(back) == len(regions) and fmt == "PNG"
    result["regions_protected"] = len(regions)
    result["protected_png"] = png
    result["outside_unchanged_except_lsb"] = True
    return result


# --- restore -------------------------------------------------------------------------

def restore_image(data: bytes, passphrase: str) -> dict:
    """Restore a protected PNG. Raises ManifestError with a user-safe message."""
    rgb, fmt, chunk = sm.load_image(data)
    if fmt not in ("PNG", "BMP", "TIFF", "WEBP"):
        raise sm.ManifestError(f"{fmt or 'This'} files are compressed lossily, so protection data cannot "
                               "survive in them. Use the original protected PNG.")
    candidates = [c for c in (sm.extract_lsb(rgb), chunk) if c]
    if not candidates:
        raise sm.ManifestError("No SnapSecure protection data was found in this image.")
    last_error = None
    for container in candidates:
        try:
            manifest, records = sm.unseal(container, rgb, passphrase)
            break
        except sm.ManifestError as exc:
            last_error = exc
    else:
        raise last_error
    out = rgb.copy()
    for rec in records:
        x1, y1, x2, y2 = rec.bbox
        out[y1:y2, x1:x2] = sm.decode_region_png(rec.original_png, x2 - x1, y2 - y1)
    return {
        "restored_png": sm.png_bytes(out),
        "regions_restored": len(records),
        "types": sorted({k for r in records for k in r.kind.split(" + ") if k}),
        "technique": manifest.get("technique"),
        "strength": manifest.get("strength"),
        "protected_at": manifest.get("created"),
    }


# --- result store (in memory only) --------------------------------------------------
#
# Protection now runs in milliseconds, so it happens synchronously inside the
# request. The finished result is parked here only so the protected / original
# PNG bytes can be served back by a short-lived URL and then expire.

def _prune(store: OrderedDict) -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    for key in [k for k, v in store.items() if v["created"] < cutoff]:
        store.pop(key, None)
    while len(store) > MAX_JOBS:
        store.popitem(last=False)


def run_protect(source, passphrase: str,
                extracted: Optional[list] = None, findings: Optional[list] = None,
                seed: Optional[int] = None) -> tuple:
    """Protect now (synchronously) and park the result. Returns (job_id, result).

    Raises stego_manifest.ManifestError on a bad passphrase or image.
    """
    started = time.perf_counter()
    result = protect_image(source, passphrase, extracted=extracted,
                           findings=findings, seed=seed)
    job_id = secrets.token_urlsafe(16)
    job = {"created": time.time(), "status": "done", "stage": "Finished",
           "result": result, "error": None, "elapsed": round(time.perf_counter() - started, 2)}
    with _LOCK:
        _JOBS[job_id] = job
        _prune(_JOBS)
    return job_id, result


def get_job(job_id: str) -> Optional[dict]:
    with _LOCK:
        _prune(_JOBS)
        return _JOBS.get(job_id)


def public_status(job: dict) -> dict:
    """JSON-safe status: counts and flags only (never values or PNG bytes)."""
    out = {"status": job["status"], "stage": job["stage"], "error": job["error"], "elapsed": job.get("elapsed")}
    r = job.get("result")
    if r:
        out["result"] = {k: v for k, v in r.items() if not k.endswith("_png")}
        out["result"]["has_protected"] = r.get("protected_png") is not None
    return out


def store_restored(result: dict) -> str:
    token = secrets.token_urlsafe(16)
    with _LOCK:
        _RESTORED[token] = {"created": time.time(), "png": result["restored_png"]}
        _prune(_RESTORED)
    return token


def get_restored(token: str) -> Optional[bytes]:
    with _LOCK:
        _prune(_RESTORED)
        item = _RESTORED.get(token)
        return item["png"] if item else None
