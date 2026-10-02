"""Visual signature detector using anchor detection and contour/stroke analysis."""

try:
    import regex as re
except ImportError:
    import re
import cv2
import numpy as np


SIGNATURE_ANCHOR_REGEX = re.compile(
    r"(?i)\b(?:signature|sign|signed\s+by|authorized\s+signatory|applicant['’]?s\s+signature)\b"
)


def detect_signatures(image, extracted):
    """Scan OCR words for signature anchors and verify cursive pen strokes in ROI above."""
    if image is None or not extracted:
        return []

    h_img, w_img = image.shape[:2]
    findings = []
    seen_boxes = set()

    for item in extracted:
        text = (item.get("text") or "").strip()
        if not SIGNATURE_ANCHOR_REGEX.search(text):
            continue

        bbox = item.get("bbox")
        if not bbox:
            continue

        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        anchor_x = min(xs)
        anchor_y = min(ys)
        anchor_w = max(xs) - anchor_x
        anchor_h = max(ys) - anchor_y

        # Candidate ROI directly above anchor: [x - 25, y - 70, w + 120, 65]
        cand_x = anchor_x - 25
        cand_y = anchor_y - 70
        cand_w = anchor_w + 120
        cand_h = 65

        # Clip to image bounds
        roi_x = max(0, int(round(cand_x)))
        roi_y = max(0, int(round(cand_y)))
        roi_x2 = min(w_img, int(round(cand_x + cand_w)))
        roi_y2 = min(h_img, int(round(cand_y + cand_h)))
        roi_w = roi_x2 - roi_x
        roi_h = roi_y2 - roi_y

        if roi_w < 10 or roi_h < 10:
            continue

        box_key = (roi_x, roi_y, roi_w, roi_h)
        if box_key in seen_boxes:
            continue

        roi = image[roi_y:roi_y2, roi_x:roi_x2]

        # 3. Preprocess ROI
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
        )

        # Remove printed horizontal underline/guide rules using a horizontal morphological filter
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        detected_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
        cleaned = cv2.subtract(binary, detected_lines)

        # 4. Stroke Verification
        total_pixels = roi_w * roi_h
        if total_pixels == 0:
            continue

        foreground_pixels = cv2.countNonZero(cleaned)
        ink_density = foreground_pixels / float(total_pixels)

        # Ink density must be between 1.5% and 28%
        if not (0.015 <= ink_density <= 0.28):
            continue

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Contour aspect ratio/connectivity indicates cursive pen strokes rather than block text
        has_cursive_stroke = False
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 8:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = bw / float(bh) if bh > 0 else 0
            arc_len = cv2.arcLength(cnt, False)
            if bw >= 15 or aspect_ratio >= 1.0 or arc_len >= 25:
                has_cursive_stroke = True
                break

        if has_cursive_stroke:
            seen_boxes.add(box_key)
            finding = {
                "category": "BIOMETRIC_OR_ID",
                "label": "SIGNATURE",
                "type": "CV Signature",
                "value": "SIGNATURE",
                "confidence": 0.88,
                "box": [roi_x, roi_y, roi_w, roi_h],
                "bbox": [
                    [roi_x, roi_y],
                    [roi_x + roi_w, roi_y],
                    [roi_x + roi_w, roi_y + roi_h],
                    [roi_x, roi_y + roi_h],
                ],
                "source": "cv_signature",
            }
            findings.append(finding)

    return findings
