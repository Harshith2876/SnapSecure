"""Layout-aware key/value detection for labels above or beside values."""

import re


LABEL_RULES = [
    ("Aadhaar Number", r"\b(?:aadhaar(?:\s*(?:no|number))?|uid)\b"),
    ("PAN Number", r"\bpan(?:\s*(?:no|number))?\b"),
    ("Email", r"\b(?:e-?mail(?:\s*id)?)\b"),
    ("Phone Number", r"\b(?:phone|mobile)(?:\s*(?:no|number))?\b"),
    ("Credit Card", r"\b(?:card\s*number|credit\s*card|debit\s*card)\b"),
    ("UPI ID", r"\bupi(?:\s*id)?\b"),
    ("Transaction ID", r"\b(?:transaction\s*(?:id|no|number)|txn\s*(?:id|no)?|utr|reference\s*(?:no|id|number))\b"),
    ("OTP", r"\b(?:otp|verification\s*code|security\s*code|one[\s-]*time\s*password)\b"),
    ("Bank Account Number", r"\b(?:bank\s*account|account\s*(?:no|number)|a\s*/?\s*c\s*(?:no|number)?)\b"),
    ("Available Balance", r"\b(?:available\s*balance|available\s*bal|avail\s*bal|bank\s*balance|current\s*balance|account\s*balance|balance)\b"),
    ("NLP Person Name", r"\b(?:full\s*name|card\s*holder|account\s*holder|name)\b"),
    ("Date of Birth", r"\b(?:dob|date\s*of\s*birth|birth\s*date)\b"),
    ("IFSC Code", r"\bifsc(?:\s*code)?\b"),
]


def _rect(bbox):
    return (
        min(point[0] for point in bbox),
        min(point[1] for point in bbox),
        max(point[0] for point in bbox),
        max(point[1] for point in bbox),
    )


def _combine_bbox(items):
    boxes = [item["bbox"] for item in items]
    x1 = min(_rect(box)[0] for box in boxes)
    y1 = min(_rect(box)[1] for box in boxes)
    x2 = max(_rect(box)[2] for box in boxes)
    y2 = max(_rect(box)[3] for box in boxes)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def group_ocr_lines(extracted):
    grouped = {}
    for item in extracted or []:
        grouped.setdefault(item.get("line_key", ("single", id(item))), []).append(item)

    lines = []
    for key, items in grouped.items():
        items = sorted(items, key=lambda item: (_rect(item["bbox"])[0], item.get("word_index", 0)))
        text = " ".join(item.get("text", "") for item in items).strip()
        if text:
            lines.append({"key": key, "items": items, "text": text, "bbox": _combine_bbox(items)})
    lines.sort(key=lambda line: (_rect(line["bbox"])[1], _rect(line["bbox"])[0]))
    return lines


def _normalize_email(value):
    value = re.sub(r"\s*@\s*", "@", value)
    value = re.sub(r"\s*\.\s*", ".", value)
    value = re.sub(r"(?i)gmai[1i]", "gmail", value)
    value = re.sub(r"(?i)\.comm\b", ".com", value)
    match = re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,5}", value)
    return match.group(0) if match else None


def _extract_money_value(text):
    """Return one normalized money value, including Indian comma grouping."""
    cleaned = " ".join((text or "").replace("â‚¹", "₹").split())
    cleaned = re.sub(r"\s*([,.])\s*", r"\1", cleaned)
    pattern = re.compile(
        r"(?i)(₹|%|rs\.?|inr)?\s*"
        r"(\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d{1,2})?"
        r"|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?"
        r"|\d{3,}(?:\.\d{1,2})?)"
    )
    matches = []
    for match in pattern.finditer(cleaned):
        prefix = match.group(1) or ""
        number = match.group(2)
        if prefix == "%":
            prefix = "₹"  # Common Tesseract reading of the rupee symbol.
        elif prefix.lower().startswith("rs"):
            prefix = "Rs."
        elif prefix.lower() == "inr":
            prefix = "INR "
        matches.append(f"{prefix}{number}")
    return max(matches, key=len) if matches else None


def _validate(finding_type, text):
    compact_digits = re.sub(r"\D", "", text)
    compact = re.sub(r"\s+", "", text).strip(" :=")
    patterns = {
        "PAN Number": r"[A-Z]{5}[0-9O]{4}[A-Z]",
        "IFSC Code": r"[A-Z]{4}0[A-Z0-9]{6}",
        "Date of Birth": r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
        "UPI ID": r"[A-Za-z0-9.\-_]{2,}@[A-Za-z]{2,20}",
    }
    if finding_type == "Email":
        return _normalize_email(text)
    if finding_type == "Available Balance":
        return _extract_money_value(text)
    if finding_type == "Aadhaar Number" and len(compact_digits) == 12:
        return " ".join(compact_digits[index : index + 4] for index in range(0, 12, 4))
    if finding_type == "Phone Number" and re.fullmatch(r"[6-9]\d{9}", compact_digits):
        return compact_digits
    if finding_type == "Credit Card" and 13 <= len(compact_digits) <= 19:
        return compact_digits
    if finding_type == "OTP" and re.fullmatch(r"\d{4,8}", compact_digits):
        return compact_digits
    if finding_type == "Bank Account Number" and re.fullmatch(r"\d{8,18}", compact_digits):
        return compact_digits
    if finding_type == "Transaction ID":
        candidate = re.sub(r"[^A-Za-z0-9-]", "", compact)
        if 8 <= len(candidate) <= 24 and any(char.isdigit() for char in candidate):
            return candidate
    if finding_type == "NLP Person Name":
        candidate = " ".join(text.strip(" :=-").split())
        blocked = {"name", "full name", "card holder", "account holder"}
        if candidate.lower() not in blocked and re.fullmatch(
            r"[A-Za-z][A-Za-z.'-]{1,30}(?:\s+[A-Za-z][A-Za-z.'-]{1,30}){0,3}", candidate
        ):
            return candidate
    pattern = patterns.get(finding_type)
    if pattern:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _best_value_span(line, finding_type, minimum_x=None):
    candidates = []
    items = line["items"]
    for start in range(len(items)):
        if minimum_x is not None and _rect(items[start]["bbox"])[2] < minimum_x:
            continue
        for end in range(start, min(len(items), start + 6)):
            span = items[start : end + 1]
            value = _validate(finding_type, " ".join(item["text"] for item in span))
            if value:
                candidates.append((len(span), len(value), value, _combine_bbox(span)))
    if not candidates:
        return None
    if finding_type == "Available Balance":
        candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
    else:
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1]))
    _, _, value, bbox = candidates[0]
    return value, bbox


def detect_layout_sensitive_data(extracted, max_lines_below=3, max_vertical_distance=300):
    """Find validated values to the right of, or up to three lines below, labels."""
    lines = group_ocr_lines(extracted)
    findings = []
    seen = set()
    for label_index, label_line in enumerate(lines):
        for finding_type, label_pattern in LABEL_RULES:
            label_match = re.search(label_pattern, label_line["text"], flags=re.IGNORECASE)
            if not label_match:
                continue

            label_right = _rect(label_line["bbox"])[0]
            # Estimate where the label ends using the tokens participating in it.
            matching_items = [
                item
                for item in label_line["items"]
                if any(word in item["text"].lower() for word in re.findall(r"[a-z]+", label_match.group(0).lower()))
            ]
            if matching_items:
                label_right = max(_rect(item["bbox"])[2] for item in matching_items)

            candidate_lines = [(label_line, label_right)]
            label_bottom = _rect(label_line["bbox"])[3]
            for offset in range(1, max_lines_below + 1):
                if label_index + offset >= len(lines):
                    break
                below = lines[label_index + offset]
                vertical_gap = _rect(below["bbox"])[1] - label_bottom
                if vertical_gap > max_vertical_distance:
                    break
                label_x1, _, label_x2, _ = _rect(label_line["bbox"])
                value_x1, _, value_x2, _ = _rect(below["bbox"])
                overlap = min(label_x2, value_x2) - max(label_x1, value_x1)
                if overlap >= -120:
                    candidate_lines.append((below, None))

            for candidate_line, minimum_x in candidate_lines:
                result = _best_value_span(candidate_line, finding_type, minimum_x)
                if not result:
                    continue
                value, bbox = result
                key = (finding_type, re.sub(r"\W", "", value).lower())
                if key not in seen:
                    finding = {
                        "type": finding_type,
                        "value": value,
                        "bbox": bbox,
                        "source": "layout_detector",
                        "confidence": 0.84,
                    }
                    if finding_type == "Available Balance":
                        finding["weight"] = 3
                    findings.append(finding)
                    seen.add(key)
                break
    return findings
