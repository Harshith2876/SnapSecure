"""Hybrid Tesseract + EasyOCR extraction using only in-memory image arrays."""

import os
import re
import shutil
import threading
import time
from difflib import SequenceMatcher

import pytesseract
from pytesseract import Output


_EASYOCR_READER = None
_EASYOCR_ERROR = None
_EASYOCR_LOCK = threading.Lock()
# The single shared EasyOCR/PyTorch reader is not documented as safe for
# simultaneous readtext() calls. Batch scans run in worker threads, so EasyOCR
# inference is serialized here while Tesseract calls (separate processes)
# still run concurrently.
_EASYOCR_INFER_LOCK = threading.Lock()

# Confidence (0-100, same scale pytesseract reports) below which Lite Scan
# falls back to EasyOCR. Configurable without a code change; tune this
# against real scans rather than guessing.
LITE_FALLBACK_CONFIDENCE_THRESHOLD = float(
    os.environ.get("SNAPSECURE_LITE_OCR_THRESHOLD", "65")
)

# The EasyOCR-eligible variant Lite Scan tries first. "original" needs no
# denoise/threshold work before the OCR call itself, so it's the cheapest of
# the three variants Deep Scan runs EasyOCR on (original, grayscale_contrast,
# adaptive) — see modules/preprocessor.py for how those variants are built.
LITE_FALLBACK_VARIANT_NAME = "original"


def _configure_tesseract():
    configured = os.environ.get("TESSERACT_CMD")
    candidates = [
        configured,
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return path
    return None


def _get_easyocr_reader():
    """Load EasyOCR once. Import/model failures are a non-fatal fallback."""
    global _EASYOCR_READER, _EASYOCR_ERROR
    if _EASYOCR_READER is not None or _EASYOCR_ERROR is not None:
        return _EASYOCR_READER

    with _EASYOCR_LOCK:
        if _EASYOCR_READER is not None or _EASYOCR_ERROR is not None:
            return _EASYOCR_READER
        try:
            import easyocr

            use_gpu = os.environ.get("EASYOCR_GPU", "0").lower() in {"1", "true", "yes"}
            _EASYOCR_READER = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        except Exception as exc:  # EasyOCR/PyTorch is intentionally optional.
            _EASYOCR_ERROR = str(exc)
    return _EASYOCR_READER


def _scale_bbox(bbox, scale):
    scale = float(scale or 1.0)
    return [[float(x) / scale, float(y) / scale] for x, y in bbox]


def _rect(bbox):
    return (
        min(point[0] for point in bbox),
        min(point[1] for point in bbox),
        max(point[0] for point in bbox),
        max(point[1] for point in bbox),
    )


def _normalized(text):
    text = " ".join((text or "").lower().split())
    text = re.sub(r"\s*([@.,])\s*", r"\1", text)
    return re.sub(r"[^a-z0-9@.,%₹]", "", text)


def _bbox_overlap(first, second):
    ax1, ay1, ax2, ay2 = _rect(first)
    bx1, by1, bx2, by2 = _rect(second)
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    return intersection / max(1, union), intersection / max(1, min(area_a, area_b))


def _remove_close_duplicates(items):
    """Remove almost-identical text returned from the same image region."""
    ordered = sorted(
        items,
        key=lambda item: (float(item.get("confidence", 0)), len(_normalized(item.get("text", "")))),
        reverse=True,
    )
    kept = []
    for candidate in ordered:
        candidate_text = _normalized(candidate.get("text", ""))
        duplicate = False
        for existing in kept:
            existing_text = _normalized(existing.get("text", ""))
            iou, containment = _bbox_overlap(candidate["bbox"], existing["bbox"])
            similarity = SequenceMatcher(None, candidate_text, existing_text).ratio()
            candidate_has_currency = bool(re.match(r"\s*[₹%]", candidate.get("text", "")))
            existing_has_currency = bool(re.match(r"\s*[₹%]", existing.get("text", "")))
            if (
                candidate_has_currency == existing_has_currency
                and (iou >= 0.45 or containment >= 0.80)
                and similarity >= 0.90
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _tesseract_words(variant, confidence_floor=0.25, confidence_samples=None):
    """Extract words via Tesseract.

    ``confidence_samples``, when given a list, is appended with the raw
    per-word confidence (0-1, before ``confidence_floor`` is applied) for
    every word Tesseract actually read. This reuses the single
    ``image_to_data`` call already made here — Lite Scan's fallback decision
    is built from these samples instead of issuing a second Tesseract pass.
    """
    image = variant["image"]
    scale = variant.get("scale", 1.0)
    name = variant.get("name", "variant")
    config = "--oem 3 --psm 11" if name in {"original", "inverted"} else "--oem 3 --psm 6"
    data = pytesseract.image_to_data(image, output_type=Output.DICT, config=config)
    results = []
    for index, raw_text in enumerate(data.get("text", [])):
        text = " ".join((raw_text or "").split())
        try:
            confidence = float(data["conf"][index]) / 100.0
        except (TypeError, ValueError):
            confidence = -1.0
        if confidence_samples is not None and text and confidence >= 0:
            confidence_samples.append(confidence)
        if not text or confidence < confidence_floor:
            continue
        left = data["left"][index]
        top = data["top"][index]
        right = left + data["width"][index]
        bottom = top + data["height"][index]
        results.append(
            {
                "text": text,
                "bbox": _scale_bbox(
                    [[left, top], [right, top], [right, bottom], [left, bottom]], scale
                ),
                "confidence": max(0.0, min(1.0, confidence)),
                "engine": "tesseract",
                "line_key": (
                    "tesseract",
                    name,
                    data["block_num"][index],
                    data["par_num"][index],
                    data["line_num"][index],
                ),
                "word_index": int(data["word_num"][index]),
            }
        )
    return results


def _easyocr_items(reader, variant, confidence_floor=0.32):
    image = variant["image"]
    scale = variant.get("scale", 1.0)
    results = []
    with _EASYOCR_INFER_LOCK:
        raw_results = reader.readtext(image, detail=1, paragraph=False)
    for index, result in enumerate(raw_results):
        if len(result) != 3:
            continue
        bbox, raw_text, confidence = result
        text = " ".join((raw_text or "").split())
        confidence = float(confidence or 0.0)
        if not text or confidence < confidence_floor:
            continue
        results.append(
            {
                "text": text,
                "bbox": _scale_bbox(bbox, scale),
                "confidence": max(0.0, min(1.0, confidence)),
                "engine": "easyocr",
                "line_key": ("easyocr", variant.get("name"), index),
                "word_index": index,
            }
        )
    return results


def _complete_pattern_bonus(text):
    """Give complete useful values a small advantage over partial fragments."""
    compact = re.sub(r"\s+", "", text or "")
    if re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,5}", compact):
        return 8
    patterns = (
        r"(?:\d[\s-]?){12,19}",
        r"[A-Z]{5}\d{4}[A-Z]",
        r"(?:₹|rs\.?|inr|%)?\s*\d{1,3}(?:,\d{2})*,\d{3}(?:\.\d{1,2})?",
    )
    return 3 if any(re.search(pattern, compact, flags=re.IGNORECASE) for pattern in patterns) else 0


def _useful_score(item):
    """Score one OCR choice using confidence and useful text length."""
    text = item.get("text", "")
    useful_length = min(40, max(1, len(_normalized(text))))
    score = float(item.get("confidence", 0.0)) * useful_length
    score += _complete_pattern_bonus(text)
    if re.match(r"\s*[₹%]", text):
        # Tesseract often reads the rupee symbol as %. Keep that useful clue.
        score += 4
    return score


def _select_best_line_items(items):
    """Choose one non-overlapping OCR reading for a visual text line.

    Different image variants often place several alternative readings on the
    same pixels. This small dynamic-programming pass chooses the combination
    with the best total confidence instead of joining every alternative.
    """
    ordered = sorted(items, key=lambda item: (_rect(item["bbox"])[2], _rect(item["bbox"])[0]))
    best_scores = [0.0]
    best_paths = [[]]

    for index, item in enumerate(ordered):
        item_left = _rect(item["bbox"])[0]
        previous_index = -1
        for check_index in range(index - 1, -1, -1):
            previous_right = _rect(ordered[check_index]["bbox"])[2]
            if previous_right <= item_left + 4:
                previous_index = check_index
                break

        take_base = previous_index + 1
        take_score = best_scores[take_base] + _useful_score(item)
        skip_score = best_scores[index]
        if take_score > skip_score:
            best_scores.append(take_score)
            best_paths.append(best_paths[take_base] + [item])
        else:
            best_scores.append(skip_score)
            best_paths.append(list(best_paths[index]))

    return best_paths[-1]


def _average_confidence_percentage(confidence_samples):
    """Existing Tesseract per-word confidence, averaged to a 0-100 score.

    Uses every word Tesseract read (including ones later dropped by
    ``confidence_floor``), so a page with lots of low-confidence noise scores
    low even if a handful of words happened to be crisp.
    """
    if not confidence_samples:
        return 0.0
    return round(sum(confidence_samples) / len(confidence_samples) * 100, 1)


def merge_ocr_results(ocr_results, debug=False):
    """Merge overlapping OCR variants before sensitive-data detection."""
    useful_results = [item for item in ocr_results if _normalized(item.get("text", ""))]
    close_duplicates_removed = _remove_close_duplicates(useful_results)
    line_assigned = _assign_spatial_lines(close_duplicates_removed)
    grouped = {}
    for item in line_assigned:
        grouped.setdefault(item["line_key"], []).append(item)

    merged = []
    for line_items in grouped.values():
        merged.extend(_select_best_line_items(line_items))

    merged = _assign_spatial_lines(merged)
    if debug:
        print(f"OCR candidates: {len(ocr_results)}")
        print(f"OCR results after merge: {len(merged)}")
        print(f"OCR duplicates removed: {len(ocr_results) - len(merged)}")
    return merged


def _assign_spatial_lines(items):
    """Give merged engines a shared, stable line ordering."""
    lines = []
    for item in sorted(items, key=lambda value: (_rect(value["bbox"])[1], _rect(value["bbox"])[0])):
        x1, y1, x2, y2 = _rect(item["bbox"])
        center_y = (y1 + y2) / 2
        height = max(1, y2 - y1)
        best = None
        best_distance = None
        for line in lines:
            distance = abs(center_y - line["center_y"])
            tolerance = max(10, min(height, line["height"]) * 0.7)
            if distance <= tolerance and (best_distance is None or distance < best_distance):
                best = line
                best_distance = distance
        if best is None:
            lines.append({"center_y": center_y, "height": height, "items": [item]})
        else:
            best["items"].append(item)
            count = len(best["items"])
            best["center_y"] = ((best["center_y"] * (count - 1)) + center_y) / count
            best["height"] = max(best["height"], height)

    lines.sort(key=lambda line: line["center_y"])
    output = []
    for line_number, line in enumerate(lines):
        line["items"].sort(key=lambda item: _rect(item["bbox"])[0])
        for word_index, item in enumerate(line["items"]):
            item["line_key"] = (0, 0, line_number)
            item["word_index"] = word_index
            output.append(item)
    return output


def extract_text(image_variants, mode="lite", return_status=False, debug=False):
    """Run the OCR pipeline and return the common OCR item format.

    ``mode="lite"`` (default): Tesseract runs across every preprocessing
    variant first (unchanged from Deep). If the resulting confidence is at
    or above ``LITE_FALLBACK_CONFIDENCE_THRESHOLD``, EasyOCR is skipped
    entirely. Otherwise EasyOCR runs once, on the cheapest EasyOCR-eligible
    variant only (see ``LITE_FALLBACK_VARIANT_NAME``).

    ``mode="deep"``: the original full hybrid pipeline, unchanged — Tesseract
    across every preprocessing variant plus EasyOCR across every
    EasyOCR-eligible variant (original, grayscale_contrast, adaptive). Any
    other/legacy mode value (e.g. the removed "auto" and "handwriting"
    modes) is treated as "deep" so nothing silently loses OCR coverage.
    """
    if isinstance(image_variants, dict):
        image_variants = [image_variants]
    image_variants = list(image_variants or [])
    if not image_variants:
        raise ValueError("No preprocessed image variants were supplied to OCR.")

    lite_mode = mode == "lite"
    easy_names = {"original", "grayscale_contrast", "adaptive"}

    all_items = []
    tesseract_path = _configure_tesseract()
    tesseract_error = None
    tesseract_calls = 0
    tesseract_time = 0.0
    confidence_samples = []
    if tesseract_path:
        for variant in image_variants:
            try:
                start = time.perf_counter()
                all_items.extend(
                    _tesseract_words(variant, confidence_samples=confidence_samples)
                )
                tesseract_time += time.perf_counter() - start
                tesseract_calls += 1
            except Exception as exc:
                tesseract_error = str(exc)
    else:
        tesseract_error = "Tesseract executable was not found"

    tesseract_confidence = _average_confidence_percentage(confidence_samples)

    easy_error = _EASYOCR_ERROR
    easyocr_calls = 0
    easyocr_time = 0.0
    fallback_triggered = None
    reader = None

    if lite_mode:
        fallback_triggered = tesseract_confidence < LITE_FALLBACK_CONFIDENCE_THRESHOLD
        if fallback_triggered:
            reader = _get_easyocr_reader()
            easy_error = _EASYOCR_ERROR
            fallback_variant = next(
                (v for v in image_variants if v.get("name") == LITE_FALLBACK_VARIANT_NAME),
                None,
            )
            if reader and fallback_variant is not None:
                try:
                    start = time.perf_counter()
                    all_items.extend(_easyocr_items(reader, fallback_variant, 0.30))
                    easyocr_time += time.perf_counter() - start
                    easyocr_calls += 1
                except Exception as exc:
                    easy_error = str(exc)
            print(
                "Lite Scan:\n"
                f"Tesseract confidence = {tesseract_confidence}\n"
                "EasyOCR fallback triggered"
            )
        else:
            reader = _EASYOCR_READER  # reflect availability without forcing a load
            print(
                "Lite Scan:\n"
                f"Tesseract confidence = {tesseract_confidence}\n"
                "EasyOCR fallback skipped"
            )
    else:
        reader = _get_easyocr_reader()
        easy_error = _EASYOCR_ERROR
        if reader:
            for variant in image_variants:
                if variant.get("name") not in easy_names:
                    continue
                try:
                    start = time.perf_counter()
                    all_items.extend(_easyocr_items(reader, variant, 0.30))
                    easyocr_time += time.perf_counter() - start
                    easyocr_calls += 1
                except Exception as exc:
                    easy_error = str(exc)

    if not all_items:
        details = "; ".join(value for value in (tesseract_error, easy_error) if value)
        raise RuntimeError(
            "No OCR engine could extract text. Install Tesseract or EasyOCR. " + details
        )

    raw_count = len(all_items)
    extracted = merge_ocr_results(all_items, debug=debug)
    engines = sorted({item["engine"] for item in extracted})
    if engines == ["easyocr", "tesseract"]:
        label = "Tesseract + EasyOCR"
    elif engines == ["easyocr"]:
        label = "EasyOCR only (Tesseract unavailable)"
    else:
        label = "Tesseract fallback only"

    status = {
        "label": label,
        "engines": engines,
        "easyocr_available": reader is not None,
        "message": (
            "Hybrid OCR active."
            if reader is not None and tesseract_path
            else "EasyOCR is optional; continuing with the available OCR engine."
        ),
        "raw_count": raw_count,
        "merged_count": len(extracted),
        "mode": "lite" if lite_mode else "deep",
        "tesseract_confidence": tesseract_confidence,
        "tesseract_calls": tesseract_calls,
        "tesseract_time": round(tesseract_time, 3),
        "easyocr_calls": easyocr_calls,
        "easyocr_time": round(easyocr_time, 3),
        "easyocr_fallback_triggered": fallback_triggered,
        "fallback_threshold": LITE_FALLBACK_CONFIDENCE_THRESHOLD if lite_mode else None,
        "total_ocr_time": round(tesseract_time + easyocr_time, 3),
    }
    return (extracted, status) if return_status else extracted
