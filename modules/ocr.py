"""High-performance RapidOCR extraction using raw RGB full-frame matrix scanning and boundary padding."""

import os
import re
import threading
import time
from difflib import SequenceMatcher

import cv2
import numpy as np


_RAPIDOCR_ENGINE = None
_RAPIDOCR_LOCK = threading.Lock()


def _get_rapidocr_engine():
    """Thread-safe singleton for RapidOCR ONNX model initialization."""
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is not None:
        return _RAPIDOCR_ENGINE
    with _RAPIDOCR_LOCK:
        if _RAPIDOCR_ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR
            _RAPIDOCR_ENGINE = RapidOCR(use_angle_cls=False)
    return _RAPIDOCR_ENGINE


def _configure_tesseract():
    """Legacy stub kept for backwards compatibility."""
    return None


def _prepare_image(image_source):
    """Normalize various image inputs into an uncompressed raw RGB numpy array."""
    if isinstance(image_source, np.ndarray):
        if len(image_source.shape) == 3 and image_source.shape[2] == 3:
            # OpenCV loads as BGR by default; RapidOCR expects RGB
            return cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)
        return image_source
    if isinstance(image_source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(image_source, dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if isinstance(image_source, (str, os.PathLike)):
        bgr = cv2.imread(os.fspath(image_source), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read image from path: {image_source}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if hasattr(image_source, "convert"):  # PIL Image
        return np.array(image_source.convert("RGB"))
    if isinstance(image_source, dict) and "image" in image_source:
        return _prepare_image(image_source["image"])
    if isinstance(image_source, (list, tuple)) and len(image_source) > 0:
        return _prepare_image(image_source[0])
    raise ValueError(f"Unsupported image source type: {type(image_source)}")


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
        score += 4
    return score


def _select_best_line_items(items):
    """Choose non-overlapping OCR readings for a visual text line."""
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


def _assign_spatial_lines(items):
    """Give extracted tokens a shared, stable spatial line ordering."""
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
    return merged


def _convert_rapidocr_result(raw_result, img_w=10000.0, img_h=10000.0):
    """Convert RapidOCR native polygon outputs [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], text, conf]
    into standard token dictionaries with character-slice offset interpolation and protective boundary padding:
        x_padded = max(0, x - 6)
        y_padded = max(0, y - 3)
        w_padded = min(image_width - x_padded, w + 12)
        h_padded = min(image_height - y_padded, h + 6)
    """
    if not raw_result:
        return []

    items = []
    for entry in raw_result:
        if not entry or len(entry) < 3:
            continue
        polygon, raw_text, raw_conf = entry[0], entry[1], entry[2]
        text = " ".join((raw_text or "").split())
        if not text:
            continue
        try:
            confidence = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            confidence = 0.0

        xs = [float(p[0]) for p in polygon]
        ys = [float(p[1]) for p in polygon]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        token_matches = list(re.finditer(r"\S+", text))
        total_len = len(text)

        if len(token_matches) <= 1:
            # Full line protective padding
            x_pad = max(0.0, x1 - 6.0)
            y_pad = max(0.0, y1 - 3.0)
            w_pad = min(img_w - x_pad, w + 12.0)
            h_pad = min(img_h - y_pad, h + 6.0)

            items.append({
                "text": text,
                "bbox": [
                    [x_pad, y_pad],
                    [x_pad + w_pad, y_pad],
                    [x_pad + w_pad, y_pad + h_pad],
                    [x_pad, y_pad + h_pad],
                ],
                "confidence": confidence,
                "engine": "rapidocr",
            })
        else:
            # Character-slice offset interpolation for granular substring boundaries
            for match in token_matches:
                tok_text = match.group()
                start_char = match.start()
                end_char = match.end()

                tok_x1 = x1 + (w * (start_char / max(1, total_len)))
                tok_x2 = x1 + (w * (end_char / max(1, total_len)))
                tok_w = max(1.0, tok_x2 - tok_x1)

                # Protective boundary padding per token
                tx_pad = max(0.0, tok_x1 - 6.0)
                ty_pad = max(0.0, y1 - 3.0)
                tw_pad = min(img_w - tx_pad, tok_w + 12.0)
                th_pad = min(img_h - ty_pad, h + 6.0)

                items.append({
                    "text": tok_text,
                    "bbox": [
                        [tx_pad, ty_pad],
                        [tx_pad + tw_pad, ty_pad],
                        [tx_pad + tw_pad, ty_pad + th_pad],
                        [tx_pad, ty_pad + th_pad],
                    ],
                    "confidence": confidence,
                    "engine": "rapidocr",
                })

    return _assign_spatial_lines(items)


def extract_text_from_image(image_cv_or_path, return_status=False, debug=False):
    """Run RapidOCR directly on an uncompressed raw RGB NumPy image in a single full-frame matrix pass.

    Parameters:
        image_cv_or_path: BGR/RGB numpy array, image bytes, file path, or PIL Image.
        return_status (bool): If True, returns a tuple of (extracted_items, status_dict).
        debug (bool): If True, prints extraction diagnostic logs.

    Returns:
        list[dict] or tuple[list[dict], dict]: Standardized token objects with
        keys 'text', 'bbox', 'confidence', 'engine', 'line_key', 'word_index'.
    """
    start_time = time.perf_counter()
    image_rgb = _prepare_image(image_cv_or_path)
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Invalid image supplied for OCR extraction.")

    img_h, img_w = image_rgb.shape[:2]

    engine = _get_rapidocr_engine()
    raw_result, _elapse = engine(image_rgb)
    ocr_time = round(time.perf_counter() - start_time, 4)

    extracted = _convert_rapidocr_result(raw_result, img_w=float(img_w), img_h=float(img_h))

    if debug:
        print(f"[RapidOCR Full-Frame] Extracted {len(extracted)} tokens in {ocr_time*1000:.1f}ms")

    status = {
        "label": "RapidOCR (Raw RGB)",
        "engines": ["rapidocr"],
        "mode": "rapidocr_full",
        "raw_count": len(raw_result) if raw_result else 0,
        "merged_count": len(extracted),
        "total_ocr_time": ocr_time,
        "rapidocr_time": ocr_time,
        "tesseract_time": 0.0,
        "easyocr_time": 0.0,
        "tesseract_calls": 0,
        "easyocr_calls": 0,
        "tesseract_confidence": 100.0,
        "easyocr_fallback_triggered": False,
        "message": "RapidOCR raw RGB full-frame active.",
    }
    return (extracted, status) if return_status else extracted


def scan_with_patch_optimization(image_cv_or_path, return_status=False, debug=False):
    """Direct single-pass full-frame RapidOCR scanner (eliminates sequential patch crop overhead)."""
    return extract_text_from_image(image_cv_or_path, return_status=return_status, debug=debug)


def extract_text(image_variants, mode="lite", return_status=False, debug=False):
    """Unified entry point routing to raw RGB full-frame RapidOCR."""
    return extract_text_from_image(image_variants, return_status=return_status, debug=debug)
