"""In-memory image preprocessing and morphological region extraction for SnapSecure.

Sensitive screenshots must not be copied into ``uploads/``. Every variant in
this module is a NumPy array and exists only for the lifetime of the scan cache.
"""

import os

import cv2
import numpy as np


def decode_image(image_source):
    """Decode bytes/arrays (and legacy file paths) into a BGR image array."""
    if isinstance(image_source, np.ndarray):
        image = image_source.copy()
    elif isinstance(image_source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(image_source, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    elif isinstance(image_source, (str, os.PathLike)):
        image = cv2.imread(os.fspath(image_source), cv2.IMREAD_COLOR)
    elif hasattr(image_source, "convert"):  # PIL Image
        rgb = np.array(image_source.convert("RGB"))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    elif isinstance(image_source, dict) and "image" in image_source:
        return decode_image(image_source["image"])
    elif isinstance(image_source, (list, tuple)) and len(image_source) > 0:
        return decode_image(image_source[0])
    else:
        image = None

    if image is None or image.size == 0:
        raise ValueError("Unable to read the uploaded image.")
    return image


def _variant(name, image, scale=1.0):
    return {"name": name, "image": image, "scale": float(scale)}


def preprocess_image(image_source, upscale=True):
    """Return OCR-friendly variants without writing any processed files."""
    original = decode_image(image_source)
    height, width = original.shape[:2]

    scale = 1.0
    if upscale and max(width, height) < 1600:
        scale = min(2.0, 1600.0 / max(width, height, 1))

    working = original
    if scale > 1.0:
        working = cv2.resize(
            original,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(denoised)
    _, otsu = cv2.threshold(
        contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    adaptive = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    variants = [
        _variant("original", original, 1.0),
        _variant("grayscale_contrast", contrast, scale),
        _variant("adaptive", adaptive, scale),
        _variant("otsu", otsu, scale),
    ]

    if float(np.mean(gray)) < 145:
        variants.append(_variant("inverted", cv2.bitwise_not(adaptive), scale))

    if scale > 1.0:
        variants.append(_variant("upscaled", working, scale))

    return variants


def _merge_regions(boxes, padding=4):
    """Merge overlapping or closely adjacent bounding boxes."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged = []
    for b in boxes:
        x1, y1, x2, y2 = b
        merged_with_existing = False
        for i, existing in enumerate(merged):
            ex1, ey1, ex2, ey2 = existing
            if not (x1 > ex2 + padding or x2 < ex1 - padding or y1 > ey2 + padding or y2 < ey1 - padding):
                merged[i] = (
                    min(x1, ex1),
                    min(y1, ey1),
                    max(x2, ex2),
                    max(y2, ey2),
                )
                merged_with_existing = True
                break
        if not merged_with_existing:
            merged.append((x1, y1, x2, y2))
    return merged


def extract_text_regions(image_source, target_height=720, padding=10):
    """Extract candidate text bounding boxes using morphological contour detection.

    Downsamples a copy to standard height (720px) to keep morphological calculations
    under 15ms. Candidate boxes are scaled back to the original canvas dimensions
    with safety padding (8-12px).

    Returns:
        tuple[list[tuple[int, int, int, int]], bool]:
            - Candidate bounding boxes as (x1, y1, x2, y2) in original image space.
            - fallback_full_scan (bool): True if density > 65% or 0 contours found,
              bypassing patch cropping for a full raw frame scan.
    """
    original = decode_image(image_source)
    orig_h, orig_w = original.shape[:2]
    if orig_h == 0 or orig_w == 0:
        return [], True

    # 1. Downsample copy to standard 720px height (<15ms execution)
    if orig_h <= target_height:
        scale = 1.0
        resized = original
    else:
        scale = float(target_height) / float(orig_h)
        resized_w = max(1, int(round(orig_w * scale)))
        resized = cv2.resize(original, (resized_w, target_height), interpolation=cv2.INTER_AREA)

    res_h, res_w = resized.shape[:2]

    # 2. Convert to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized

    # 3. Horizontal gradient filtering (Sobel x-derivative)
    sobel = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)

    # 4. Otsu thresholding
    _, thresh = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. Rectangular morphological closing kernel to bridge characters into lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 6. Find contours and discard trivial noise (w < 15px, h < 8px on 720p)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], True

    valid_boxes = []
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        if cw < 15 or ch < 8:
            continue
        valid_boxes.append((cx, cy, cx + cw, cy + ch))

    if not valid_boxes:
        return [], True

    # 7. Scale candidate boxes back to original canvas dimensions with safety padding
    scaled_boxes = []
    inv_scale = 1.0 / scale
    for cx1, cy1, cx2, cy2 in valid_boxes:
        orig_x1 = max(0, int(round(cx1 * inv_scale)) - padding)
        orig_y1 = max(0, int(round(cy1 * inv_scale)) - padding)
        orig_x2 = min(orig_w, int(round(cx2 * inv_scale)) + padding)
        orig_y2 = min(orig_h, int(round(cy2 * inv_scale)) + padding)
        if (orig_x2 - orig_x1) >= 15 and (orig_y2 - orig_y1) >= 8:
            scaled_boxes.append((orig_x1, orig_y1, orig_x2, orig_y2))

    # Merge overlapping/adjacent candidate boxes
    merged_boxes = _merge_regions(scaled_boxes, padding=4)
    if not merged_boxes:
        return [], True

    # 8. Automated density check: candidate boxes covering >65% of screen area
    # (indicates overcrowded layout such as a full terminal, editor, or IDE dump)
    coverage_mask = np.zeros((res_h, res_w), dtype=np.uint8)
    for ox1, oy1, ox2, oy2 in merged_boxes:
        rx1 = max(0, min(res_w, int(round(ox1 * scale))))
        ry1 = max(0, min(res_h, int(round(oy1 * scale))))
        rx2 = max(0, min(res_w, int(round(ox2 * scale))))
        ry2 = max(0, min(res_h, int(round(oy2 * scale))))
        cv2.rectangle(coverage_mask, (rx1, ry1), (rx2, ry2), 255, -1)

    density = float(np.count_nonzero(coverage_mask)) / float(res_h * res_w)
    if density > 0.65:
        return [], True

    return merged_boxes, False
