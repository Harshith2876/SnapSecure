"""Turn raw detections into one clean finding per sensitive value."""

import re
from difflib import SequenceMatcher

from modules.masker import match_findings_to_regions


PRIORITY_ORDER = [
    "Password", "OTP", "Credit Card", "Aadhaar Number", "PAN Number",
    "Passport Number", "GST Number", "UPI ID", "Email", "Phone Number",
    "Bank Account Number", "IFSC Code", "Transaction ID", "Available Balance",
    "Transaction Amount", "Custom Rule", "NLP Person Name", "NLP Address",
    "NLP Organization", "ML Sensitive Context",
]
PRIORITIES = {
    finding_type: len(PRIORITY_ORDER) - index
    for index, finding_type in enumerate(PRIORITY_ORDER)
}


def normalize_finding_value(value):
    normalized = (value or "").lower()
    normalized = normalized.replace("gmaii", "gmail").replace("gmai1", "gmail")
    normalized = re.sub(r"\.comm\b", ".com", normalized)
    return re.sub(r"[^a-z0-9@]", "", normalized)


def _canonical_type(finding_type):
    if finding_type in {"Sensitive Info Name", "Person Name", "Name", "NLP Person Name"}:
        return "NLP Person Name"
    if finding_type in {"Account Number", "Bank Account", "Bank Account Number"}:
        return "Bank Account Number"
    return finding_type


def _priority(finding):
    finding_type = finding.get("type", "")
    if finding_type.startswith("Custom:"):
        return PRIORITIES["Custom Rule"]
    return PRIORITIES.get(finding_type, 1)


def _rect(bbox):
    return (
        min(point[0] for point in bbox), min(point[1] for point in bbox),
        max(point[0] for point in bbox), max(point[1] for point in bbox),
    )


def _overlap(first, second):
    ax1, ay1, ax2, ay2 = _rect(first)
    bx1, by1, bx2, by2 = _rect(second)
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    return intersection / max(1, union), intersection / max(1, min(area_a, area_b))


def _is_layout_finding(finding):
    return "layout" in str(finding.get("source", "")).lower()


def _email_parts(value):
    normalized = (value or "").lower()
    if "@" not in normalized:
        return "", ""
    return normalized.rsplit("@", 1)


def _same_email_family(first, second):
    first_local, first_domain = _email_parts(first)
    second_local, second_domain = _email_parts(second)
    if not first_domain or first_domain != second_domain:
        return False
    first_stem = re.sub(r"[^a-z]", "", first_local)
    second_stem = re.sub(r"[^a-z]", "", second_local)
    if (
        len(first_stem) >= 5
        and len(second_stem) >= 5
        and (first_stem in second_stem or second_stem in first_stem)
    ):
        return True
    return SequenceMatcher(None, first_local, second_local).ratio() >= 0.68


def _email_quality(finding):
    local, domain = _email_parts(finding.get("value", ""))
    score = float(finding.get("confidence", 0) or 0) * 5
    score += min(len(local), 30) / 10
    if "." in local:
        score += 2
    if local.startswith(("com", "email", "mail")):
        score -= 4
    if re.search(r"z[e3]0z|zeoz", local):
        score -= 3
    if domain == "gmail.com":
        score += 0.5
    return score


def _choose_preferred(first, second):
    """Choose the best category/value when two findings describe one region."""
    types = {first["type"], second["type"]}

    if types == {"Credit Card", "Aadhaar Number"}:
        # A heading-based 12-digit Aadhaar beats an accidental card assembled
        # from overlapping OCR alternatives. Otherwise a real 13-19 digit card wins.
        aadhaar = first if first["type"] == "Aadhaar Number" else second
        card = second if aadhaar is first else first
        if _is_layout_finding(aadhaar) and not _is_layout_finding(card):
            return aadhaar
        return card

    if types == {"Credit Card", "Bank Account Number"}:
        account = first if first["type"] == "Bank Account Number" else second
        card = second if account is first else first
        if _is_layout_finding(account) and not _is_layout_finding(card):
            return account

    if first["type"] == second["type"] == "Email":
        return first if _email_quality(first) >= _email_quality(second) else second

    first_priority = _priority(first)
    second_priority = _priority(second)
    if first_priority != second_priority:
        return first if first_priority > second_priority else second

    first_confidence = float(first.get("confidence", 0) or 0)
    second_confidence = float(second.get("confidence", 0) or 0)
    if first_confidence != second_confidence:
        return first if first_confidence > second_confidence else second

    first_length = len(normalize_finding_value(first.get("value")))
    second_length = len(normalize_finding_value(second.get("value")))
    return first if first_length >= second_length else second


def _attach_regions(findings, extracted):
    attached = [dict(finding) for finding in findings]
    for region in match_findings_to_regions(extracted, attached):
        index = region["index"]
        if attached[index].get("bbox"):
            continue
        x1, y1, x2, y2 = region["bbox"]
        attached[index]["bbox"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return attached


def _are_duplicates(first, second):
    first_value = normalize_finding_value(first.get("value"))
    second_value = normalize_finding_value(second.get("value"))
    if not first_value or not second_value:
        return False
    if first_value == second_value:
        return True

    type_pair = {first["type"], second["type"]}
    if type_pair == {"Credit Card", "Aadhaar Number"}:
        aadhaar = first if first["type"] == "Aadhaar Number" else second
        card = second if aadhaar is first else first
        aadhaar_digits = re.sub(r"\D", "", aadhaar.get("value", ""))
        card_digits = re.sub(r"\D", "", card.get("value", ""))
        if len(aadhaar_digits) == 12 and aadhaar_digits in card_digits:
            return True

    boxes_overlap = False
    if first.get("bbox") and second.get("bbox"):
        iou, containment = _overlap(first["bbox"], second["bbox"])
        boxes_overlap = iou >= 0.45 or containment >= 0.78

    if first["type"] == second["type"] == "Email":
        return _same_email_family(first["value"], second["value"]) and (
            boxes_overlap or not first.get("bbox") or not second.get("bbox")
        )
    if boxes_overlap and first["type"] == second["type"]:
        return True
    if boxes_overlap and (first_value in second_value or second_value in first_value):
        return True
    if boxes_overlap and type_pair in (
        {"Credit Card", "Aadhaar Number"},
        {"Credit Card", "Bank Account Number"},
    ):
        return True
    if boxes_overlap and "ML Sensitive Context" in {first["type"], second["type"]}:
        return True
    return False


def resolve_findings(findings, extracted=None, debug=False):
    """Return only canonical findings for UI, masking, and risk scoring."""
    prepared = []
    for finding in findings or []:
        if not finding.get("type") or not finding.get("value"):
            continue
        item = dict(finding)
        item["type"] = _canonical_type(item["type"])
        item.pop("bboxes", None)
        item["sources"] = list(
            dict.fromkeys(item.get("sources", []) + [item.get("source", "rules")])
        )
        prepared.append(item)
    if extracted:
        prepared = _attach_regions(prepared, extracted)

    resolved = []
    removed = []
    for candidate in prepared:
        duplicate_index = None
        for index, existing in enumerate(resolved):
            if _are_duplicates(existing, candidate):
                duplicate_index = index
                break

        if duplicate_index is None:
            resolved.append(candidate)
            continue

        existing = resolved[duplicate_index]
        preferred = dict(_choose_preferred(existing, candidate))
        preferred["sources"] = list(
            dict.fromkeys(existing.get("sources", []) + candidate.get("sources", []))
        )
        preferred["confidence"] = max(
            float(existing.get("confidence", 0) or 0),
            float(candidate.get("confidence", 0) or 0),
        )
        resolved[duplicate_index] = preferred
        removed.append(candidate if preferred.get("value") == existing.get("value") else existing)

    if debug:
        print(f"Raw findings: {len(findings or [])}")
        print(f"Final findings: {len(resolved)}")
        for finding in removed:
            print(f"Removed duplicate: {finding.get('type')} = {finding.get('value')}")
    return resolved
