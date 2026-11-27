"""Map canonical findings to image regions and render in memory."""

import re

import cv2
import numpy as np


NUMERIC_TYPES = {
    "Aadhaar Number", "Phone Number", "Credit Card", "IP Address",
    "Date of Birth", "OTP", "Transaction Amount", "Available Balance",
    "Bank Account Number", "PNR", "Passport Number", "Passport",
    "Order ID", "Order/Booking ID",
}


def _normalize_value(text, finding_type=""):
    value = (text or "").lower().strip()
    if finding_type in NUMERIC_TYPES:
        return re.sub(r"[^0-9]", "", value)
    if finding_type == "Masked Account Number":
        return re.sub(r"[^a-z0-9*]", "", value)
    if finding_type == "Email":
        value = value.replace("gmaii", "gmail").replace("gmai1", "gmail")
        value = re.sub(r"\.comm\b", ".com", value)
        return re.sub(r"[^a-z0-9@._+\-]", "", value)
    if finding_type.startswith("Custom:"):
        return re.sub(r"[^a-z0-9]", "", value)
    return re.sub(r"[^a-z0-9@]", "", value)


def _bbox_coords(bbox):
    return (
        int(round(min(point[0] for point in bbox))),
        int(round(min(point[1] for point in bbox))),
        int(round(max(point[0] for point in bbox))),
        int(round(max(point[1] for point in bbox))),
    )


def _combine_bbox(items):
    coords = [_bbox_coords(item["bbox"]) for item in items]
    return (
        min(box[0] for box in coords), min(box[1] for box in coords),
        max(box[2] for box in coords), max(box[3] for box in coords),
    )


def _group_by_line(extracted):
    grouped = {}
    for item in extracted or []:
        grouped.setdefault(item.get("line_key", ("single", id(item))), []).append(item)
    for items in grouped.values():
        items.sort(key=lambda item: (_bbox_coords(item["bbox"])[0], item.get("word_index", 0)))
    return grouped


def _slice_single_token_bbox(token, raw_value):
    """Proportionally slice horizontal bounds when raw_value is a strict substring of token['text']."""
    token_text = token.get("text", "")
    val = (raw_value or "").strip()
    box = _bbox_coords(token["bbox"])
    if not token_text or not val or len(val) >= len(token_text):
        return box
    pos = token_text.lower().find(val.lower())
    if pos < 0:
        return box
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    total = len(token_text)
    sub_x1 = int(round(x1 + width * (pos / total)))
    sub_x2 = int(round(x1 + width * ((pos + len(val)) / total)))
    if sub_x2 <= sub_x1:
        return box
    return (sub_x1, y1, sub_x2, y2)


def _best_region_for_finding(extracted, finding):
    if finding.get("bbox"):
        return _bbox_coords(finding["bbox"])

    raw_value = finding.get("value")
    normalized_value = _normalize_value(raw_value, finding.get("type"))
    if not normalized_value:
        return None
    candidates = []
    for line_items in _group_by_line(extracted).values():
        for start in range(len(line_items)):
            for end in range(start, min(len(line_items), start + 9)):
                span_items = line_items[start : end + 1]
                span_text = " ".join(item.get("text", "") for item in span_items)
                normalized_span = _normalize_value(span_text, finding.get("type"))
                if normalized_value not in normalized_span:
                    continue
                bbox = (
                    _slice_single_token_bbox(span_items[0], raw_value)
                    if len(span_items) == 1
                    else _combine_bbox(span_items)
                )
                candidates.append(
                    (
                        max(0, len(normalized_span) - len(normalized_value)),
                        len(span_items),
                        bbox,
                    )
                )
    return min(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2] if candidates else None


def match_findings_to_regions(extracted, findings):
    regions = []
    for index, finding in enumerate(findings or []):
        bbox = _best_region_for_finding(extracted, finding)
        if bbox:
            regions.append(
                {"index": index, "type": finding["type"], "value": finding["value"], "bbox": bbox}
            )
    return regions


def _style(finding):
    colors = {
        "OTP": (255, 0, 255), "Password": (255, 0, 255), "API Key": (255, 0, 255),
        "Credit Card": (0, 0, 255), "Aadhaar Number": (0, 0, 255),
        "PAN Number": (0, 0, 255), "Passport Number": (0, 0, 255),
        "GST Number": (0, 0, 255), "Bank Account Number": (0, 0, 255),
        "Masked Account Number": (0, 0, 255), "CV Signature": (0, 0, 255),
        "Phone Number": (0, 165, 255), "UPI ID": (0, 165, 255),
        "Email": (0, 255, 255), "IFSC Code": (0, 165, 255),
        "Transaction ID": (255, 140, 0), "Transaction Amount": (255, 140, 0),
        "Order ID": (255, 140, 0), "Order/Booking ID": (255, 140, 0), "PNR": (255, 140, 0),
        "Passport": (0, 0, 255),
        "Available Balance": (255, 140, 0), "NLP Person Name": (116, 180, 255),
        "NLP Address": (116, 180, 255), "ADDRESS": (116, 180, 255), "NLP Organization": (116, 180, 255),
        "ML Sensitive Context": (105, 240, 199),
    }
    if finding.get("color") == "red":
        return (0, 0, 255)
    if finding.get("color") == "orange":
        return (0, 165, 255)
    if finding.get("color") == "yellow":
        return (0, 255, 255)
    return colors.get(finding.get("type"), (0, 255, 255))


def _clip_padded(bbox, image, padding=3):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    return (
        max(0, x1 - padding), max(0, y1 - padding),
        min(width - 1, x2 + padding), min(height - 1, y2 + padding),
    )


def _draw_highlights(image, extracted, findings, excluded_indices=None):
    excluded = set(excluded_indices or [])
    for region in match_findings_to_regions(extracted, findings):
        if region["index"] in excluded:
            continue
        finding = findings[region["index"]]
        x1, y1, x2, y2 = _clip_padded(region["bbox"], image, 2)
        color = _style(finding)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image, finding["type"], (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )


def highlight_sensitive(image, extracted, findings):
    """Return a highlighted copy; no sensitive image is written to disk."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Highlighting requires an in-memory image array.")
    highlighted = image.copy()
    _draw_highlights(highlighted, extracted, findings)
    return highlighted


def redact_sensitive(image, extracted, findings, selected_indices):
    """Return (review preview, clean export) as in-memory arrays."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Redaction requires an in-memory image array.")
    selected = {int(index) for index in selected_indices or []}
    preview = image.copy()
    export = image.copy()
    for region in match_findings_to_regions(extracted, findings):
        if region["index"] not in selected:
            continue
        bbox = _clip_padded(region["bbox"], image, 4)
        x1, y1, x2, y2 = bbox
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
        cv2.rectangle(export, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
    _draw_highlights(preview, extracted, findings, excluded_indices=selected)
    return preview, export


def encode_png(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Unable to encode the generated image.")
    return encoded.tobytes()
