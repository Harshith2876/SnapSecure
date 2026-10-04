try:
    import regex as re
except ImportError:
    import re
import math

from modules.nlp_analyzer import DENYLIST
from modules.signature_detector import detect_signatures


def shannon_entropy(s):
    """Calculate Shannon entropy for a string."""
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    length = float(len(s))
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in freq.values())


EMAIL_LABEL_WORDS = {"email", "e-mail", "mail", "id", "contact"}


def _append_unique(findings, finding_type, matches, bbox=None, confidence=0.80, source=None):
    seen = {}
    for idx, f in enumerate(findings):
        seen[(f["type"], f["value"])] = idx
    for match in matches:
        if isinstance(match, tuple) and len(match) == 2:
            val, m_bbox = match
        else:
            val, m_bbox = match, bbox
        if not val:
            continue
        key = (finding_type, val)
        if key in seen:
            existing_idx = seen[key]
            if not findings[existing_idx].get("bbox") and m_bbox:
                findings[existing_idx]["bbox"] = m_bbox
        else:
            item = {"type": finding_type, "value": val}
            if m_bbox:
                item["bbox"] = m_bbox
            if confidence:
                item["confidence"] = confidence
            if source:
                item["source"] = source
            seen[key] = len(findings)
            findings.append(item)


def map_match_to_tokens(match_start, match_end, token_spans):
    """Identify every OCR token whose character boundaries intersect [match_start, match_end].
    Calculate the master union bounding box encompassing all involved tokens:
    X = min(x_i), Y = min(y_i), W = max(x_i + w_i) - X, H = max(y_i + h_i) - Y.
    """
    if not token_spans:
        return None

    intersecting = []
    for item in token_spans:
        if "char_start" in item and "char_end" in item:
            t_start = item["char_start"]
            t_end = item["char_end"]
            if t_start < match_end and t_end > match_start:
                intersecting.append(item)

    if not intersecting:
        return None

    boxes = [item["bbox"] for item in intersecting if item.get("bbox")]
    if not boxes:
        return None

    min_x = min(min(pt[0] for pt in b) for b in boxes)
    min_y = min(min(pt[1] for pt in b) for b in boxes)
    max_x = max(max(pt[0] for pt in b) for b in boxes)
    max_y = max(max(pt[1] for pt in b) for b in boxes)
    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)

    return [[min_x, min_y], [min_x + w, min_y], [min_x + w, min_y + h], [min_x, min_y + h]]


def build_token_char_spans(extracted):
    """Assign continuous character indices to tokens in extracted OCR items.
    Returns (full_text, token_spans).
    """
    if not extracted:
        return "", []

    grouped = {}
    for item in extracted:
        line_key = item.get("line_key")
        if not line_key:
            bbox = item.get("bbox", [])
            cy = int(round((min(pt[1] for pt in bbox) + max(pt[1] for pt in bbox)) / 2)) if bbox else 0
            line_key = (0, 0, cy // 18)
        grouped.setdefault(line_key, []).append(item)

    lines_ordered = []
    for line_key in sorted(grouped.keys()):
        items = sorted(
            grouped[line_key],
            key=lambda it: (min(pt[0] for pt in it.get("bbox", [[0, 0]])), it.get("word_index", 0)),
        )
        lines_ordered.append(items)

    full_text_parts = []
    all_spans = []
    current_char_offset = 0

    for line_items in lines_ordered:
        line_text_parts = []
        line_char_offset = current_char_offset

        for item in line_items:
            tok_text = (item.get("text") or "").strip()
            if not tok_text:
                continue
            if line_text_parts:
                line_char_offset += 1  # space separator

            start = line_char_offset
            end = start + len(tok_text)
            line_text_parts.append(tok_text)
            line_char_offset = end

            span_item = dict(item)
            span_item["char_start"] = start
            span_item["char_end"] = end
            all_spans.append(span_item)

        line_str = " ".join(line_text_parts)
        full_text_parts.append(line_str)
        current_char_offset = line_char_offset + 1  # newline separator

    full_text = "\n".join(full_text_parts)
    return full_text, all_spans


def _group_ocr_lines(extracted):
    grouped = {}
    for item in extracted or []:
        line_key = item.get("line_key")
        if not line_key:
            continue
        grouped.setdefault(line_key, []).append(item)

    ordered_lines = []
    for line_key in sorted(grouped.keys()):
        items = sorted(grouped[line_key], key=lambda item: item.get("word_index", 0))
        line_text = " ".join(item["text"] for item in items).strip()
        if line_text:
            ordered_lines.append(line_text)

    return ordered_lines


def _normalize_email_domain(domain, suffix):
    domain = domain.lower().replace("gmaii", "gmail").replace("gmai1", "gmail")
    suffix = suffix.lower()
    if suffix == "comm":
        suffix = "com"
    return domain, suffix


def _combine_item_bbox(items):
    boxes = [item["bbox"] for item in items]
    x1 = min(min(point[0] for point in box) for box in boxes)
    y1 = min(min(point[1] for point in box) for box in boxes)
    x2 = max(max(point[0] for point in box) for box in boxes)
    y2 = max(max(point[1] for point in box) for box in boxes)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _clean_email_span(span_text):
    """Convert a short OCR span into one email, or return None."""
    text = " ".join((span_text or "").split())
    text = re.sub(r"(?i)gmai[1i]", "gmail", text)
    text = re.sub(r"(?i)\.comm\b", ".com", text)
    text = re.sub(r"(?i)\b(gmail|yahoo|outlook|hotmail)\s+(com|in|org|net)\b", r"\1.\2", text)
    # A dot in a large screenshot is sometimes read as a separate I or |.
    text = re.sub(r"(?i)([a-z])\s+[i|]\s*(?=[a-z][a-z0-9._-]*@)", r"\1.", text)
    text = re.sub(r"\s*@\s*", "@", text)
    text = re.sub(r"\s*\.\s*", ".", text)
    if "@" not in text:
        return None

    local_text, domain_text = text.rsplit("@", 1)
    local_tokens = re.findall(r"[A-Za-z0-9._%+\-]+", local_text)
    while local_tokens and local_tokens[0].lower() in EMAIL_LABEL_WORDS:
        local_tokens.pop(0)
    if not local_tokens or (local_tokens[0].lower() == "com" and len(local_tokens) > 1):
        return None

    local = "".join(local_tokens[-3:]).strip(".")
    domain_text = re.sub(r"\s+", "", domain_text)
    domain_match = re.search(r"([A-Za-z0-9-]+)\.([A-Za-z]{2,5})\b", domain_text)
    if not domain_match:
        return None
    domain, suffix = _normalize_email_domain(domain_match.group(1), domain_match.group(2))
    candidate = f"{local}@{domain}.{suffix}"
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9-]+\.[A-Za-z]{2,4}", candidate
    ):
        return None
    return candidate


def _email_quality(value, confidence):
    local = value.split("@", 1)[0]
    score = float(confidence) * 5 + min(len(local), 30) / 10
    if "." in local:
        score += 2
    if re.search(r"(?i)z[e3]0z|zeoz", local):
        score -= 3
    return score


def _extract_email_findings(text, extracted=None):
    """Build email candidates from complete OCR lines and keep one per line."""
    grouped = {}
    for item in extracted or []:
        grouped.setdefault(item.get("line_key", ("single", id(item))), []).append(item)

    if not grouped:
        for line_number, line_text in enumerate((text or "").splitlines() or [text or ""]):
            grouped[("text", line_number)] = [
                {"text": line_text, "confidence": 0.5, "bbox": [[0, 0], [1, 0], [1, 1], [0, 1]]}
            ]

    findings = []
    for items in grouped.values():
        items.sort(key=lambda item: min(point[0] for point in item["bbox"]))
        candidates = []
        for start in range(len(items)):
            for end in range(start, min(len(items), start + 6)):
                span = items[start : end + 1]
                span_text = " ".join(item.get("text", "") for item in span)
                if "@" not in span_text:
                    continue
                value = _clean_email_span(span_text)
                if not value:
                    continue
                confidence = sum(float(item.get("confidence", 0.5)) for item in span) / len(span)
                candidates.append(
                    {
                        "type": "Email",
                        "value": value,
                        "bbox": _combine_item_bbox(span),
                        "source": "email_line_detector",
                        "confidence": round(confidence, 3),
                        "quality": _email_quality(value, confidence),
                    }
                )
        if candidates:
            candidates.sort(key=lambda item: (item["quality"], len(item["value"])), reverse=True)
            best = candidates[0]
            best.pop("quality", None)
            findings.append(best)
    return findings


def extract_email_candidates(text, extracted=None):
    """Public helper used by tests and simple scripts."""
    return [finding["value"] for finding in _extract_email_findings(text, extracted)]


def _normalize_token(token):
    return re.sub(r"[^A-Z0-9\-]", "", token.upper())


def _is_phone_like(token):
    digits = re.sub(r"\D", "", token)
    return len(digits) == 10 and digits[:1] in {"6", "7", "8", "9"}


def _is_transaction_like(token):
    cleaned = _normalize_token(token)
    if len(cleaned) < 12:
        return False
    if _is_phone_like(cleaned):
        return False

    has_letter = any(char.isalpha() for char in cleaned)
    digit_count = sum(char.isdigit() for char in cleaned)
    length = len(cleaned)

    if length == 12 and digit_count == 12:
        return True
    if 12 <= length <= 16 and has_letter and digit_count >= 4:
        return True
    if cleaned.startswith("UTR") and length >= 12 and digit_count >= 6:
        return True
    return False


def _extract_transaction_candidates(lines):
    findings = []
    label_pattern = re.compile(
        r"\b(?:transaction\s*(?:id|number|no)?|txn\s*(?:id|number|no)?|utr|reference\s*(?:id|number|no)?)\b",
        flags=re.IGNORECASE,
    )
    blocked_tail_pattern = re.compile(
        r"\b(?:name|email|phone|mobile|amount|date|time|status|bank|account)\b",
        flags=re.IGNORECASE,
    )

    for index, line in enumerate(lines):
        if not label_pattern.search(line):
            continue

        candidate_lines = [line]
        if index + 1 < len(lines):
            candidate_lines.append(lines[index + 1])
        if index + 2 < len(lines):
            candidate_lines.append(lines[index + 2])

        best_candidate = None
        best_score = None

        for candidate_line_index, candidate_line in enumerate(candidate_lines):
            search_area = candidate_line
            if candidate_line_index == 0:
                split_match = label_pattern.search(candidate_line)
                if split_match:
                    search_area = candidate_line[split_match.end() :]
                if blocked_tail_pattern.search(search_area):
                    continue

            for raw_token in re.findall(r"[A-Za-z0-9\-]{6,}", search_area):
                if not _is_transaction_like(raw_token):
                    continue

                normalized = _normalize_token(raw_token)
                digit_count = sum(char.isdigit() for char in normalized)
                has_letter = any(char.isalpha() for char in normalized)
                score = (
                    candidate_line_index,
                    0 if has_letter else 1,
                    -digit_count,
                    len(normalized),
                )

                if best_score is None or score < best_score:
                    best_score = score
                    best_candidate = raw_token

        if best_candidate:
            findings.append(best_candidate)

    return findings


def _extract_transaction_from_text(text, token_spans=None):
    findings = []
    patterns = (
        r'\b(?:transaction\s*(?:id|number|no)?|txn\s*(?:id|number|no)?|utr|reference\s*(?:id|number|no)?)\b'
        r'[\s:=\-]{0,8}(?:is[\s:=\-]{0,4})?([A-Za-z0-9\-]{8,20})\b',
        r'\b(?:transaction\s*(?:id|number|no)?|txn\s*(?:id|number|no)?|utr|reference)\b'
        r'[\w\s:=\-]{0,40}?\b([A-Za-z0-9\-]{8,20})\b',
    )

    for pattern in patterns:
        for match in re.finditer(pattern, text or "", flags=re.IGNORECASE):
            value = match.group(1).strip()
            if _is_transaction_like(value):
                bbox = None
                if token_spans:
                    bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans)
                findings.append((value, bbox))

    return findings


def _extract_transaction_from_layout(extracted):
    if not extracted:
        return []

    findings = []
    label_pattern = re.compile(
        r'(?:transaction|txn|utr|reference)',
        flags=re.IGNORECASE,
    )

    for item in extracted:
        item_text = item.get('text', '')
        if not label_pattern.search(item_text):
            continue

        bbox = item.get('bbox') or []
        if not bbox:
            continue

        item_left = min(point[0] for point in bbox)
        item_right = max(point[0] for point in bbox)
        item_bottom = max(point[1] for point in bbox)

        candidates = []
        for other in extracted:
            other_text = (other.get('text') or '').strip()
            if not _is_transaction_like(other_text):
                continue

            other_bbox = other.get('bbox') or []
            if not other_bbox:
                continue

            other_left = min(point[0] for point in other_bbox)
            other_right = max(point[0] for point in other_bbox)
            other_top = min(point[1] for point in other_bbox)

            horizontal_overlap = min(item_right, other_right) - max(item_left, other_left)
            horizontal_gap = min(abs(other_left - item_left), abs(other_right - item_right))
            vertical_gap = other_top - item_bottom

            if vertical_gap < -10 or vertical_gap > 260:
                continue
            if horizontal_overlap < -60 and horizontal_gap > 180:
                continue

            normalized = _normalize_token(other_text)
            digit_count = sum(char.isdigit() for char in normalized)
            has_letter = any(char.isalpha() for char in normalized)
            candidates.append((
                max(vertical_gap, 0),
                horizontal_gap,
                0 if has_letter else 1,
                -digit_count,
                other_text,
            ))

        if candidates:
            candidates.sort()
            findings.append(candidates[0][4])

    return findings


def _is_otp_like(token):
    digits = re.sub(r"\D", "", token)
    return len(digits) in {4, 5, 6, 7, 8}


def _extract_otp_candidates(lines):
    findings = []
    label_pattern = re.compile(
        r"\b(?:otp|one[\s-]*time\s+password|verification\s+code|auth(?:entication)?\s+code|security\s+code)\b",
        flags=re.IGNORECASE,
    )
    ignore_pattern = re.compile(
        r"\b(?:transaction|reference|utr|amount|balance|account|a/c|phone|mobile|email|date|time)\b",
        flags=re.IGNORECASE,
    )

    for index, line in enumerate(lines):
        if not label_pattern.search(line):
            continue

        candidate_lines = [line]
        if index + 1 < len(lines):
            candidate_lines.append(lines[index + 1])

        best_candidate = None
        best_score = None

        for candidate_line_index, candidate_line in enumerate(candidate_lines):
            if candidate_line_index > 0 and ignore_pattern.search(candidate_line):
                continue

            search_area = candidate_line
            if candidate_line_index == 0:
                split_match = label_pattern.search(candidate_line)
                if split_match:
                    search_area = candidate_line[split_match.end() :]

            for raw_token in re.findall(r"\b\d+(?:\s+\d+)*\b", search_area):
                if not _is_otp_like(raw_token):
                    continue

                score = (
                    candidate_line_index,
                    abs(len(re.sub(r"\D", "", raw_token)) - 6),
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_candidate = raw_token

        if best_candidate:
            findings.append(best_candidate)

    return findings


def _extract_otp_from_text(text, token_spans=None):
    findings = []
    # High-confidence rule for VERIFICATION_CODE / OTP
    otp_rule_pattern = (
        r"(?i)(?:email\s+)?(?:verification\s*code|security\s*code|otp|"
        r"one[-\s]time\s*(?:pass(?:word|code)|pin)|code)\s*[:=–-]?\s*([0-9]{4,8}|[A-Z0-9]{6,8})"
    )
    for match in re.finditer(otp_rule_pattern, text or "", flags=re.IGNORECASE):
        value = match.group(1).strip()
        bbox = None
        if token_spans:
            bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans)
        findings.append((value, bbox))

    patterns = (
        r'(?i)\b(?:otp|one[\s-]*time\s+password|verification\s+code|auth(?:entication)?\s+code|security\s+code)\b'
        r'[\s:=\-]{0,8}(?:is[\s:=\-]{0,4})?\s*([0-9]+(?:\s+[0-9]+)*)\b',
        r'(?i)\b(?:your\s+)?(?:otp|verification\s+code|authentication\s+code)\b'
        r'[\w\s:=\-]{0,30}?\b([0-9]+(?:\s+[0-9]+)*)\b',
    )

    for pattern in patterns:
        for match in re.finditer(pattern, text or "", flags=re.IGNORECASE):
            value = match.group(1).strip()
            if _is_otp_like(value):
                bbox = None
                if token_spans:
                    bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans)
                findings.append((value, bbox))

    return findings


def _extract_otp_from_layout(extracted):
    if not extracted:
        return []

    findings = []
    label_pattern = re.compile(
        r'(?:otp|verification|auth(?:entication)?|security\s+code)',
        flags=re.IGNORECASE,
    )

    for item in extracted:
        item_text = item.get('text', '')
        if not label_pattern.search(item_text):
            continue

        bbox = item.get('bbox') or []
        if not bbox:
            continue

        item_left = min(point[0] for point in bbox)
        item_right = max(point[0] for point in bbox)
        item_top = min(point[1] for point in bbox)
        item_bottom = max(point[1] for point in bbox)

        candidates = []
        for other in extracted:
            other_text = (other.get('text') or '').strip()
            if not re.fullmatch(r'\d{4,8}', other_text):
                continue

            other_bbox = other.get('bbox') or []
            if not other_bbox:
                continue

            other_left = min(point[0] for point in other_bbox)
            other_right = max(point[0] for point in other_bbox)
            other_top = min(point[1] for point in other_bbox)

            horizontal_overlap = min(item_right, other_right) - max(item_left, other_left)
            horizontal_gap = min(abs(other_left - item_left), abs(other_right - item_right))
            vertical_gap = other_top - item_bottom

            if vertical_gap < -10 or vertical_gap > 220:
                continue
            if horizontal_overlap < -40 and horizontal_gap > 140:
                continue

            candidates.append((max(vertical_gap, 0), horizontal_gap, other_text))

        if candidates:
            candidates.sort(key=lambda value: (value[0], value[1], abs(len(value[2]) - 6)))
            findings.append(candidates[0][2])

    return findings


def _append_contextual_matches(findings, finding_type, pattern, text, group_index=0):
    matches = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        value = match.group(group_index).strip()
        if value:
            matches.append(value)
    _append_unique(findings, finding_type, matches)


def _extract_banking_amounts(lines, text):
    """Detect labelled money on the same line or up to three lines below."""
    amount_pattern = re.compile(
        r"(?<![/\\A-Za-z0-9])(?P<sign>[+\-–—])?\s*(?P<bracket>\()?\s*(?P<prefix>₹|%|rs\.?|inr|F|R|\$|EUR|€)\s*"
        r"(?P<number>[\d,]+(?:\.\d{1,2})?)(?P<close_bracket>\))?(?![/\\A-Za-z0-9])|"
        r"\bpaid\s*[:=]?\s*(?P<paid_sign>[+\-–—])?\s*(?P<paid_number>[\d,]+(?:\.\d{1,2})?)\b",
        flags=re.IGNORECASE,
    )
    transaction_label = re.compile(
        r"\b(?:debited|credited|debit|credit|paid|received|transferred|withdrawn|deposited|amount)\b",
        flags=re.IGNORECASE,
    )
    balance_label = re.compile(
        r"\b(?:available\s+balance|available\s+bal|avail\s+bal|bank\s+balance|current\s+balance|account\s+balance|closing\s+balance|balance)\b",
        flags=re.IGNORECASE,
    )
    source_lines = list(lines) if lines else (text or "").splitlines()
    transaction_amounts = []
    balance_amounts = []

    def normalized_amount(match):
        prefix = match.group("prefix") or ""
        sign = match.group("sign") or ""
        number = match.group("number")
        if not number:
            number = match.group("paid_number") or ""
            sign = match.group("paid_sign") or ""
        if prefix in {"%", "F", "R"}:
            prefix = "₹"
        elif prefix.lower().startswith("rs"):
            prefix = "Rs."
        elif prefix.lower() == "inr":
            prefix = "INR "
        has_open = bool(match.group("bracket"))
        has_close = bool(match.group("close_bracket"))
        b_open = "(" if (has_open and has_close) else ""
        b_close = ")" if (has_open and has_close) else ""
        return f"{b_open}{sign}{prefix}{number}{b_close}".strip()

    for line_index, line in enumerate(source_lines):
        is_balance_line = bool(balance_label.search(line))
        is_transaction_line = bool(transaction_label.search(line))
        if not is_balance_line and not is_transaction_line:
            continue

        for nearby in source_lines[line_index : line_index + 4]:
            matches = list(amount_pattern.finditer(nearby))
            if not matches:
                continue
            value = max((normalized_amount(match) for match in matches), key=len)
            if is_balance_line:
                balance_amounts.append(value)
            else:
                transaction_amounts.append(value)
            break

    return transaction_amounts, balance_amounts


ADDRESS_ANCHOR_REGEX = re.compile(
    r"(?i)\b(?:Address|Shipping\s*Details|Billing\s*Details|Delivery\s*Address|Billing\s*Address|Delivery\s*Details|Ship\s*To|Bill\s*To|C/O|S/O|D/O|H\.?\s*No\.?|House\s*No\.?|Flat\s*No\.?|Plot\s*No\.?|Plot|Floor|Building|Apt|Apartment|Street|Road|Rd\.?|Cross|Main\s*Road|Nagar|Colony|Sector|Block|Lane|Avenue|Layout|Enclave|Society|Towers?|Marg)\b"
)
PURE_ANCHOR_LABEL_REGEX = re.compile(
    r"(?i)^\s*(?:Address|Shipping\s*Details|Billing\s*Details|Delivery\s*Address|Billing\s*Address|Delivery\s*Details|Ship\s*To|Bill\s*To)\s*[:=\-]?\s*$"
)
ADDRESS_KEYWORDS_REGEX = re.compile(
    r"(?i)\b(?:ROAD|STREET|NAGAR|COLONY|POST\s*OFFICE|NEAR|OPP|OPPOSITE|SECTOR|DIST|DISTRICT|LUCKNOW|TELANGANA|HYDERABAD|DELHI|MUMBAI|BANGALORE|BENGALURU|CHENNAI|KOLKATA|PUNE|NOIDA|GURGAON|GHAZIABAD|PRADESH|KARNATAKA|MAHARASHTRA|TAMIL\s*NADU|GUJARAT|RAJASTHAN|UTTAR\s*PRADESH|ANDHRA|INDIA|FLAT|HOUSE|PLOT|BUILDING|FLOOR|APARTMENT|LANE|AVENUE|LAYOUT|ENCLAVE|SOCIETY|TOWERS?|MARG|BLOCK)\b"
)
PIN_CODE_REGEX = re.compile(r"\b[1-9][0-9]{5}\b")


def extract_vertical_address_blocks(extracted, text=None):
    """Detect multi-line address blocks and merge them into a single spatial bounding box."""
    findings = []

    if extracted:
        line_groups = {}
        for item in extracted:
            bbox = item.get("bbox")
            if not bbox:
                continue
            line_key = item.get("line_key")
            if line_key is None:
                cy = int(round((min(pt[1] for pt in bbox) + max(pt[1] for pt in bbox)) / 2))
                line_key = (0, 0, cy // 18)
            line_groups.setdefault(line_key, []).append(item)

        lines = []
        for line_key, items in line_groups.items():
            items.sort(key=lambda it: min(pt[0] for pt in it["bbox"]))
            min_x = min(min(pt[0] for pt in it["bbox"]) for it in items)
            max_x = max(max(pt[0] for pt in it["bbox"]) for it in items)
            min_y = min(min(pt[1] for pt in it["bbox"]) for it in items)
            max_y = max(max(pt[1] for pt in it["bbox"]) for it in items)
            line_text = " ".join((it.get("text") or "").strip() for it in items).strip()
            conf = sum(float(it.get("confidence", 0.5)) for it in items) / max(1, len(items))
            if line_text:
                lines.append({
                    "text": line_text,
                    "min_x": min_x,
                    "min_y": min_y,
                    "max_x": max_x,
                    "max_y": max_y,
                    "conf": conf,
                    "items": items,
                })

        lines.sort(key=lambda l: (l["min_y"], l["min_x"]))

        used_indices = set()
        negative_prefix = re.compile(
            r"^(?:Total|Subtotal|Amount|Paid|Tax|Invoice|Date|Phone|Mobile|Contact|Email|OTP|Password|PIN\s*Code\s*:|Signature|Authorized\s*Signatory)\b",
            re.IGNORECASE,
        )

        for i, line in enumerate(lines):
            if i in used_indices:
                continue
            if not ADDRESS_ANCHOR_REGEX.search(line["text"]):
                continue

            is_pure_anchor = bool(PURE_ANCHOR_LABEL_REGEX.search(line["text"]))

            block = []
            if not is_pure_anchor:
                block.append(i)
                ref_min_x = line["min_x"]
                ref_max_y = line["max_y"]
                ref_lh = max(18.0, line["max_y"] - line["min_y"])
            else:
                ref_min_x = line["min_x"]
                ref_max_y = line["max_y"]
                ref_lh = max(18.0, line["max_y"] - line["min_y"])
                used_indices.add(i)

            curr_y = ref_max_y
            ref_x = ref_min_x
            first_child_x = None

            # Iteratively merge vertically adjacent lines if vertical gap <= 1.8 * line_height
            for next_idx in range(i + 1, len(lines)):
                if next_idx in used_indices:
                    continue
                next_line = lines[next_idx]
                v_gap = next_line["min_y"] - curr_y
                next_lh = max(18.0, next_line["max_y"] - next_line["min_y"])
                max_v_gap = 1.8 * max(ref_lh, next_lh)

                if -5 <= v_gap <= max_v_gap:
                    if negative_prefix.search(next_line["text"]):
                        break

                    left_diff_anchor = abs(next_line["min_x"] - ref_x)
                    left_diff_child = abs(next_line["min_x"] - first_child_x) if first_child_x is not None else 999
                    prev_line = lines[block[-1]] if block else line
                    h_overlap = min(next_line["max_x"], prev_line["max_x"]) - max(next_line["min_x"], prev_line["min_x"])

                    has_keyword = bool(ADDRESS_KEYWORDS_REGEX.search(next_line["text"]))
                    has_pin = bool(PIN_CODE_REGEX.search(next_line["text"]))
                    is_aligned = (
                        left_diff_anchor <= 45
                        or left_diff_child <= 45
                        or (h_overlap > 0 and abs(next_line["min_x"] - prev_line["min_x"]) <= 50)
                    )

                    if has_keyword or has_pin or is_aligned:
                        if first_child_x is None:
                            first_child_x = next_line["min_x"]
                        block.append(next_idx)
                        curr_y = next_line["max_y"]
                        ref_lh = next_lh
                        used_indices.add(next_idx)
                        # Halt expansion once the PIN code line is captured
                        if has_pin:
                            break
                    else:
                        break
                elif v_gap > max_v_gap:
                    break

            if not block:
                continue

            for idx in block:
                used_indices.add(idx)

            block_lines = [lines[idx] for idx in block]
            full_text = ", ".join(l["text"] for l in block_lines)
            box_x1 = min(l["min_x"] for l in block_lines)
            box_y1 = min(l["min_y"] for l in block_lines)
            box_x2 = max(l["max_x"] for l in block_lines)
            box_y2 = max(l["max_y"] for l in block_lines)
            avg_conf = sum(l["conf"] for l in block_lines) / len(block_lines)

            findings.append({
                "type": "ADDRESS",
                "value": full_text,
                "bbox": [[box_x1, box_y1], [box_x2, box_y1], [box_x2, box_y2], [box_x1, box_y2]],
                "confidence": round(avg_conf, 2),
                "source": "heuristic_address",
            })

    elif text:
        for line in text.splitlines():
            clean = line.strip()
            if ADDRESS_ANCHOR_REGEX.search(clean) and len(clean) >= 10:
                if not PURE_ANCHOR_LABEL_REGEX.search(clean):
                    findings.append({
                        "type": "ADDRESS",
                        "value": clean,
                        "confidence": 0.75,
                        "source": "heuristic_address",
                    })

    return findings


def detect_sensitive_data(text, extracted=None, image=None):
    findings = []
    ocr_lines = _group_ocr_lines(extracted)
    detection_lines = ocr_lines or (text or "").splitlines()
    full_text_indexed, token_spans = build_token_char_spans(extracted)
    search_text = text or full_text_indexed

    # Hook visual signature detector if image is provided
    if image is not None and extracted:
        findings.extend(detect_signatures(image, extracted))

    def _find_matches_with_bbox(pattern_str, target_text, spans=None, flags=0):
        matches = []
        try:
            compiled = re.compile(pattern_str, flags=flags)
        except re.error:
            return matches
        for m in compiled.finditer(target_text or ""):
            val = m.group(0).strip()
            if not val:
                continue
            bbox = map_match_to_tokens(m.start(), m.end(), spans) if spans else None
            matches.append((val, bbox))
        return matches

    # Aadhaar number pattern (xxxx xxxx xxxx)
    aadhaar_pattern = re.compile(
        r"(?<![/\\A-Za-z0-9])\d{4}[\s-]?\d{4}[\s-]?\d{4}(?![/\\A-Za-z0-9])"
    )
    aadhaar = []
    for line in detection_lines:
        aadhaar.extend(match.group(0) for match in aadhaar_pattern.finditer(line))
    _append_unique(findings, 'Aadhaar Number', aadhaar)

    # PAN Card (OCR Typo Fix: Allow O in place of 0 for the 4 digits)
    pan_matches = _find_matches_with_bbox(r'\b[A-Z]{5}[0-9O]{4}[A-Z]\b', search_text, token_spans)
    _append_unique(findings, 'PAN Number', pan_matches)

    # Recover PANs that OCR split across tokens on a SINGLE visual line
    # (e.g. RapidOCR emitting "UVWXY" and "9753M" as two boxes -> "UVWXY 9753M").
    # Despacing is scoped to one line and the PAN shape is strict with alnum
    # boundaries, so this adds no cross-line/substring false positives. The
    # region matcher re-locates the box by spanning the contributing tokens.
    pan_shape_re = re.compile(r'(?<![A-Z0-9])[A-Z]{5}[0-9O]{4}[A-Z](?![A-Z0-9])')
    existing_pans = {f['value'] for f in findings if f.get('type') == 'PAN Number'}
    for line in detection_lines:
        despaced = re.sub(r'\s+', '', line or '')
        for pm in pan_shape_re.finditer(despaced):
            value = pm.group(0)
            if value not in existing_pans:
                _append_unique(findings, 'PAN Number', [value])
                existing_pans.add(value)

    # Phone number pattern (Indian mobile numbers)
    phone_matches = _find_matches_with_bbox(r'\b[6-9]\d{9}\b', search_text, token_spans)
    _append_unique(findings, 'Phone Number', phone_matches)

    # Email detection works on complete OCR lines and returns its exact region.
    findings.extend(_extract_email_findings(text, extracted))

    # Vertical address block merging
    if extracted:
        findings.extend(extract_vertical_address_blocks(extracted, text))
    elif text:
        findings.extend(extract_vertical_address_blocks(None, text))

    # Credit cards. The previous pattern used a variable-width lookbehind, which
    # Python's built-in `re` cannot compile; the error was swallowed and card
    # detection silently produced nothing wherever the `regex` package was
    # absent. This fixed-width guard plus a code-side label check compiles under
    # both engines and still rejects Order/Txn/Ref prefixes.
    card_candidate_re = re.compile(r"(?<![A-Za-z0-9])(?:\d[ -]*?){13,16}(?![A-Za-z0-9])")
    card_label_re = re.compile(r"(?:TXN|ORD|REF|QM|BK|PZP)[-\s]?$", re.IGNORECASE)
    card_matches = []
    for m in card_candidate_re.finditer(search_text or ""):
        val = m.group(0).strip()
        if not val:
            continue
        preceding = (search_text or "")[max(0, m.start() - 6):m.start()]
        if card_label_re.search(preceding):
            continue
        bbox = map_match_to_tokens(m.start(), m.end(), token_spans) if token_spans else None
        card_matches.append((val, bbox))
    _append_unique(findings, 'Credit Card', card_matches)

    # UPI ID pattern
    upi_matches = _find_matches_with_bbox(
        r'\b[\w.\-]{2,}@(?![\w.\-]*\.[A-Za-z]{2,}\b)(?:paytm|upi|okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|axl|waicici|apl)\b',
        search_text,
        token_spans,
        flags=re.IGNORECASE,
    )
    _append_unique(findings, 'UPI ID', upi_matches)

    # IP Address pattern
    ip_matches = _find_matches_with_bbox(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', search_text, token_spans)
    _append_unique(findings, 'IP Address', ip_matches)

    # GST number pattern (22AAAAA0000A1Z5)
    gst_matches = _find_matches_with_bbox(r'\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}\b', search_text, token_spans)
    _append_unique(findings, 'GST Number', gst_matches)

    # Passport number pattern (Allow optional space in middle)
    passport_matches = _find_matches_with_bbox(r'\b[A-PR-WYa-pr-wy][1-9]\d\s?\d{4}[1-9]\b', search_text, token_spans)
    _append_unique(findings, 'Passport Number', passport_matches)

    # PNR pattern
    pnr_matches = _find_matches_with_bbox(r'(?i)\bPNR[-\s:]*[A-Z0-9]{6,10}\b', search_text, token_spans, flags=re.IGNORECASE)
    _append_unique(findings, 'PNR', pnr_matches)

    # Order/Booking/Ticket IDs pattern
    # 1. Structured contextual identifiers: (?i)\b(?:order|booking|ticket|txn|invoice)\s*(?:id|no|#|num)?\s*[:#\-]?\s*([A-Z0-9]{2,}[-_][A-Z0-9\-]{3,}|\b\d{6,14}\b|[A-Z]{2,}\d{4,})
    structured_order_re = re.compile(
        r"(?i)\b(?:order|booking|ticket|txn|invoice)\s*(?:id|no|#|num)?\s*[:#\-]?\s*"
        r"([A-Z0-9]{2,}[-_][A-Z0-9\-]{3,}|\b\d{6,14}\b|[A-Z]{2,}\d{4,})"
    )
    for match in structured_order_re.finditer(search_text):
        val = match.group(1).strip()
        bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans) if token_spans else None
        _append_unique(findings, 'Order ID', [(val, bbox)], confidence=0.92, source="regex")

    # 2. Strict uppercase prefixes for free-standing structured IDs (BK, ORD, QM, TXN, REF, PZP)
    order_matches = _find_matches_with_bbox(r'\b(?:BK|ORD|QM|TXN|REF|PZP)[-\s]*[A-Z0-9]{6,15}\b', search_text, token_spans)
    _append_unique(findings, 'Order ID', order_matches)

    # Masked Account Number pattern (allow * and x without word boundary failure on *)
    masked_acc_matches = _find_matches_with_bbox(r'(?<![A-Za-z0-9])[xX*]{4,8}\s*\d{3,4}\b', search_text, token_spans)
    _append_unique(findings, 'Masked Account Number', masked_acc_matches)

    # Date of birth pattern (DD/MM/YYYY or DD-MM-YYYY)
    dob_matches = _find_matches_with_bbox(r'\b\d{2}[/-]\d{2}[/-]\d{4}\b', search_text, token_spans)
    _append_unique(findings, 'Date of Birth', dob_matches)

    # IFSC code pattern (SBIN0001234)
    ifsc_matches = _find_matches_with_bbox(r'\b[A-Z]{4}0[A-Z0-9]{6}\b', search_text, token_spans)
    _append_unique(findings, 'IFSC Code', ifsc_matches)

    # Transaction reference detection uses OCR line context to avoid grabbing unrelated values.
    _append_unique(findings, 'Transaction ID', _extract_transaction_candidates(ocr_lines))
    _append_unique(findings, 'Transaction ID', _extract_transaction_from_text(search_text, token_spans))
    _append_unique(findings, 'Transaction ID', _extract_transaction_from_layout(extracted))

    # OTP / verification-code detection based on high-confidence regex, nearby labels and next-line context.
    otp_rule_pattern = (
        r"(?i)(?:email\s+)?(?:verification\s*code|security\s*code|otp|"
        r"one[-\s]time\s*(?:pass(?:word|code)|pin)|code)\s*[:=–-]?\s*([0-9]{4,8}|[A-Z0-9]{6,8})"
    )
    for match in re.finditer(otp_rule_pattern, search_text, flags=re.IGNORECASE):
        val = match.group(1).strip()
        bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans) if token_spans else None
        _append_unique(findings, 'OTP', [(val, bbox)], confidence=0.95, source="regex")

    _append_unique(findings, 'OTP', _extract_otp_from_text(search_text, token_spans))
    _append_unique(findings, 'OTP', _extract_otp_candidates(ocr_lines))
    _append_unique(findings, 'OTP', _extract_otp_from_layout(extracted))

    # API Key & High-Entropy Secrets
    # 1. Contextual API Key
    api_key_pattern = r"(?i)(?:api[_-]?key|secret|token|auth[_-]?token|client[_-]?secret)\s*[:=]?\s*([A-Za-z0-9_\-\.]{24,128})"
    for match in re.finditer(api_key_pattern, search_text, flags=re.IGNORECASE):
        val = match.group(1).strip()
        bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans) if token_spans else None
        _append_unique(findings, 'API Key', [(val, bbox)], confidence=0.95, source="regex")

    # 2. Free-standing token scanner: tokens matching ^[A-Za-z0-9_\-\.]{32,100}$ with Shannon entropy H >= 4.2
    for match in re.finditer(r"\b[A-Za-z0-9_\-\.]{32,100}\b", search_text):
        token_candidate = match.group(0).strip(".-")
        if len(token_candidate) >= 32 and shannon_entropy(token_candidate) >= 4.2:
            bbox = map_match_to_tokens(match.start(), match.end(), token_spans) if token_spans else None
            _append_unique(findings, 'API Key', [(token_candidate, bbox)], confidence=0.90, source="entropy_scanner")

    # 3. Layout-based API Key scanner: anchor line with API Key / Secret and key token on next line
    if extracted:
        api_label_re = re.compile(r"(?i)\b(?:api[_-]?key|client[_-]?secret|auth[_-]?token)\b")
        for line_idx, line in enumerate(ocr_lines):
            if api_label_re.search(line):
                if line_idx + 1 < len(ocr_lines):
                    next_l = ocr_lines[line_idx + 1]
                    for raw_t in re.findall(r"[A-Za-z0-9_\-\.]{24,128}", next_l):
                        if shannon_entropy(raw_t) >= 3.8 or len(raw_t) >= 32:
                            t_pos = search_text.find(raw_t)
                            bbox = map_match_to_tokens(t_pos, t_pos + len(raw_t), token_spans) if (token_spans and t_pos >= 0) else None
                            _append_unique(findings, 'API Key', [(raw_t, bbox)], confidence=0.92, source="layout")

    # Password-like fields based on nearby labels
    _append_contextual_matches(
        findings,
        'Password',
        r'\b(?:password|passcode|passwd|pwd|pass|mpin|pin)\b\s*[:=\-]?\s*([^\s,;]{3,})',
        search_text,
        1,
    )

    transaction_amounts, balance_amounts = _extract_banking_amounts(ocr_lines, search_text)
    _append_unique(findings, 'Transaction Amount', transaction_amounts)
    _append_unique(findings, 'Available Balance', balance_amounts)

    # Robust transaction amount regex (requires currency symbols/prefixes)
    amt_matches = _find_matches_with_bbox(
        r'(?:[+\-–—]\s*)?\(?(?:₹|Rs\.?|INR|\$|EUR|€|F|R)\s*[\d,]+(?:\.\d{1,2})?\)?',
        search_text,
        token_spans,
    )
    if amt_matches:
        balance_vals = {
            re.sub(r'[^0-9]', '', b if isinstance(b, str) else b[0])
            for b in balance_amounts
        }
        filtered_amt = [
            m for m in amt_matches
            if re.sub(r'[^0-9]', '', m if isinstance(m, str) else m[0]) not in balance_vals
        ]
        _append_unique(findings, 'Transaction Amount', filtered_amt)

    # Regex Name Anchors (Greetings & Forms)
    for match in re.finditer(r"(?i)\b(?:Hi|Dear|Hello)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", search_text):
        name_cand = match.group(1).strip()
        if name_cand.upper() not in DENYLIST:
            _append_unique(findings, "NLP Person Name", [name_cand])

    # Expanded Name Anchors: (Name|Full Name|Father Name|A/c Holder Name|Customer|Student Name)[\s:]*([A-Z][a-zA-Z ]+)
    for match in re.finditer(
        r"(?i)\b(?:Name|Full\s*Name|Father\s*Name|A/c\s*Holder\s*Name|Customer|Student\s*Name)[\s:]+([A-Z][a-zA-Z ,.'-]+)",
        search_text,
    ):
        raw_name = match.group(1).strip(" ,;:-")
        # Strip trailing UI pronouns or punctuation (e.g., trim ", You" from "Harshith Reddy, You")
        raw_name = re.sub(r"(?i)(?:,\s*|\s*-\s*|\s*\(\s*|\s+)\b(you|me|us|self)\b\)?$", "", raw_name).strip(" ,;:-")
        if not re.search(r"\d", raw_name) and len(raw_name.split()) <= 4:
            clean_name = " ".join(raw_name.split())
            name_words = clean_name.upper().split()
            # Discard any candidate matching words in DENYLIST
            if clean_name.upper() not in DENYLIST and not (len(name_words) == 1 and name_words[0] in DENYLIST) and not any(w in {"API", "SDK", "UIDAI", "VID", "ID"} for w in name_words):
                if clean_name.lower() not in {"null", "undefined", "true", "false", "name", "full name", "customer", "student name"}:
                    bbox = map_match_to_tokens(match.start(1), match.end(1), token_spans) if token_spans else None
                    _append_unique(findings, "NLP Person Name", [(clean_name, bbox)])
    return findings

