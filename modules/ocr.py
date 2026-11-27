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
# RapidOCR rebuilds per-call resize state on the engine object, so one engine
# must never run two images at once. Instead of one engine behind a lock, keep
# a small POOL of engines, each with its own share of the CPU threads: two
# screenshots then OCR in parallel. Measured on 4 real 1920x1200 screenshots:
# 1 engine (all threads) 54 s, 2 engines x 8 threads 34 s, 3-4 engines no better.
_OCR_ENGINE_COUNT = max(1, int(os.environ.get("SNAPSECURE_OCR_ENGINES", "2")))
_OCR_POOL = None              # queue.Queue of idle engines
_OCR_POOL_LOCK = threading.Lock()


def _build_rapidocr_engine(threads, **rapid_kwargs):
    """One RapidOCR engine whose ONNX sessions use ``threads`` threads and do
    not spin-wait (spinning threads from two engines fight over the cores).

    ``rapid_kwargs`` are forwarded to ``RapidOCR`` (e.g. ``det_limit_type`` /
    ``det_limit_side_len`` / ``rec_batch_num``). RapidOCR's option updater needs
    a ``det_model_path`` / ``rec_model_path`` key present before it will accept
    any other det/rec override, so callers pass those as ``None`` (which keeps
    the bundled model) when they tune det/rec parameters."""
    import onnxruntime as ort
    import rapidocr_onnxruntime.utils as rapid_utils
    from rapidocr_onnxruntime import RapidOCR

    base = rapid_utils.SessionOptions

    class _PoolSessionOptions(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.intra_op_num_threads = threads
            self.add_session_config_entry("session.intra_op.allow_spinning", "0")

    rapid_utils.SessionOptions = _PoolSessionOptions
    try:
        return RapidOCR(use_angle_cls=False, **rapid_kwargs)
    finally:
        rapid_utils.SessionOptions = base


def _get_ocr_pool():
    """Thread-safe lazy creation of the engine pool."""
    global _OCR_POOL, _RAPIDOCR_ENGINE
    if _OCR_POOL is not None:
        return _OCR_POOL
    with _OCR_POOL_LOCK:
        if _OCR_POOL is None:
            import queue
            usable = max(1, ((os.cpu_count() or 4) * 3) // 4)   # leave room for the UI/other work
            threads = max(1, usable // _OCR_ENGINE_COUNT)
            pool = queue.Queue()
            engines = [_build_rapidocr_engine(threads) for _ in range(_OCR_ENGINE_COUNT)]
            for engine in engines:
                pool.put(engine)
            _RAPIDOCR_ENGINE = engines[0]
            _OCR_POOL = pool
    return _OCR_POOL


def _get_rapidocr_engine():
    """Thread-safe singleton accessor kept for callers that warm the OCR up.

    Builds the whole engine pool; returns its first engine."""
    _get_ocr_pool()
    return _RAPIDOCR_ENGINE


# --- Live Privacy Mode engine ------------------------------------------------
# Live mode OCRs the screen (or a changed band of it) many times a second, so it
# is tuned for latency, not for the one-shot accuracy of an uploaded screenshot:
#
#  * det_limit_type="max": detection runs on a copy whose LONGEST side is capped
#    at _LIVE_DET_SIDE. The batch pool keeps RapidOCR's default (limit_type="min",
#    side 736), which UPSCALES a wide screen band to a 736px short side before
#    detection -- e.g. a 1920x320 band is blown up to ~4416x736, which was the
#    bulk of a band's OCR cost. Capping the long side instead DOWNSCALES, so a
#    1920-wide frame/band is detected at <=1280 across. Recognition still crops
#    from the native-resolution image (RapidOCR crops the original, not the
#    resized detection copy), so what the model reads is unchanged -- only where
#    it looks for boxes is cheaper. Measured ~20-36% faster on changed bands
#    (the common typing/scrolling case) with equal-or-better token recall.
#  * rec_batch_num higher: more line-crops per recognition inference call.
#
# This is a SEPARATE engine from the batch pool so the accuracy-critical upload
# path is completely unaffected.
_LIVE_ENGINE = None
_LIVE_ENGINE_LOCK = threading.Lock()
_LIVE_DET_SIDE = max(320, int(os.environ.get("SNAPSECURE_LIVE_DET_SIDE", "1280")))
_LIVE_REC_BATCH = max(1, int(os.environ.get("SNAPSECURE_LIVE_REC_BATCH", "16")))


def _get_live_engine():
    """Thread-safe lazy creation of the single live-mode RapidOCR engine."""
    global _LIVE_ENGINE
    if _LIVE_ENGINE is not None:
        return _LIVE_ENGINE
    with _LIVE_ENGINE_LOCK:
        if _LIVE_ENGINE is None:
            usable = max(1, ((os.cpu_count() or 4) * 3) // 4)
            threads = max(1, usable // _OCR_ENGINE_COUNT)
            _LIVE_ENGINE = _build_rapidocr_engine(
                threads,
                det_model_path=None, rec_model_path=None,
                det_limit_type="max", det_limit_side_len=_LIVE_DET_SIDE,
                rec_batch_num=_LIVE_REC_BATCH,
            )
    return _LIVE_ENGINE


def extract_text_live(image_cv_or_path):
    """OCR one live frame or band. Latency-tuned (see ``_get_live_engine``);
    returns the same token dicts as ``extract_text_from_image``."""
    image_rgb = _prepare_image(image_cv_or_path)
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Invalid image supplied for OCR extraction.")
    img_h, img_w = image_rgb.shape[:2]
    engine = _get_live_engine()
    raw_result, _elapse = engine(image_rgb)
    return _convert_rapidocr_result(raw_result, img_w=float(img_w), img_h=float(img_h))


def warm_live_ocr():
    """Build + initialise the live engine so the first real frame is not stalled
    by model load. Safe to call repeatedly and from a background thread."""
    engine = _get_live_engine()
    try:
        engine(np.zeros((64, 160, 3), dtype=np.uint8))
    except Exception:
        pass
    return engine


def _configure_tesseract():
    """Legacy stub kept for backwards compatibility."""
    return None


def _prepare_image(image_source):
    """Normalize various image inputs into an uncompressed raw RGB numpy array."""
    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            return cv2.cvtColor(image_source, cv2.COLOR_GRAY2RGB)
        if image_source.ndim == 3 and image_source.shape[2] == 4:
            return cv2.cvtColor(image_source, cv2.COLOR_BGRA2RGB)
        if image_source.ndim == 3 and image_source.shape[2] == 3:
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
            # Full line protective padding (clamped symmetrically to image bounds)
            x_pad = max(0.0, x1 - 6.0)
            y_pad = max(0.0, y1 - 3.0)
            x2_pad = min(img_w, x2 + 6.0)
            y2_pad = min(img_h, y2 + 3.0)

            items.append({
                "text": text,
                "bbox": [
                    [x_pad, y_pad],
                    [x2_pad, y_pad],
                    [x2_pad, y2_pad],
                    [x_pad, y2_pad],
                ],
                "confidence": confidence,
                "engine": "rapidocr",
            })
        else:
            # Character-slice offset interpolation for granular substring boundaries
            raw_bounds = []
            for match in token_matches:
                tok_x1 = x1 + (w * (match.start() / max(1, total_len)))
                tok_x2 = x1 + (w * (match.end() / max(1, total_len)))
                raw_bounds.append((match.group(), tok_x1, tok_x2))

            for idx, (tok_text, tok_x1, tok_x2) in enumerate(raw_bounds):
                left_pad = 6.0 if idx == 0 else min(6.0, max(0.0, (tok_x1 - raw_bounds[idx - 1][2]) * 0.45))
                right_pad = 6.0 if idx == len(raw_bounds) - 1 else min(6.0, max(0.0, (raw_bounds[idx + 1][1] - tok_x2) * 0.45))

                tx_pad = max(0.0, tok_x1 - left_pad)
                ty_pad = max(0.0, y1 - 3.0)
                tx2_pad = min(img_w, max(tx_pad + 1.0, tok_x2 + right_pad))
                ty2_pad = min(img_h, max(ty_pad + 1.0, y2 + 3.0))

                items.append({
                    "text": tok_text,
                    "bbox": [
                        [tx_pad, ty_pad],
                        [tx2_pad, ty_pad],
                        [tx2_pad, ty2_pad],
                        [tx_pad, ty2_pad],
                    ],
                    "confidence": confidence,
                    "engine": "rapidocr",
                })

    return _assign_spatial_lines(items)


def extract_text_from_image(image_cv_or_path, return_status=False, debug=False, mode="lite"):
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

    pool = _get_ocr_pool()
    engine = pool.get()          # waits only if every engine is busy
    try:
        raw_result, _elapse = engine(image_rgb)
    finally:
        pool.put(engine)
    ocr_time = round(time.perf_counter() - start_time, 4)

    extracted = _convert_rapidocr_result(raw_result, img_w=float(img_w), img_h=float(img_h))

    if debug:
        print(f"[RapidOCR Full-Frame] Extracted {len(extracted)} tokens in {ocr_time*1000:.1f}ms")

    status = {
        "label": "RapidOCR (Raw RGB)",
        "engines": ["rapidocr"],
        # The requested scan mode is preserved for metadata/UI; the actual
        # engine path is recorded separately so nothing is lost.
        "mode": mode,
        "engine_mode": "rapidocr_full",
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


def scan_with_patch_optimization(image_cv_or_path, return_status=False, debug=False, mode="lite"):
    """Direct single-pass full-frame RapidOCR scanner (eliminates sequential patch crop overhead)."""
    return extract_text_from_image(image_cv_or_path, return_status=return_status, debug=debug, mode=mode)


def extract_text(image_variants, mode="lite", return_status=False, debug=False):
    """Unified entry point routing to raw RGB full-frame RapidOCR."""
    return extract_text_from_image(image_variants, return_status=return_status, debug=debug, mode=mode)
