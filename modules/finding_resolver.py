"""Turn raw detections into one clean finding per sensitive value."""

import re
from difflib import SequenceMatcher

from modules.masker import match_findings_to_regions


PRIORITY_ORDER = [
    "Password", "OTP", "Credit Card", "Aadhaar Number", "PAN Number",
    "Passport Number", "Passport", "PNR", "GST Number", "UPI ID", "Email", "Phone Number",
    "Bank Account Number", "Masked Account Number", "IFSC Code", "Transaction ID", "Order ID", "Order/Booking ID",
    "Available Balance", "Transaction Amount", "Date of Birth", "Custom Rule", "CV Signature",
    "NLP Person Name", "ADDRESS", "NLP Address", "NLP Organization", "ML Sensitive Context",
]
PRIORITIES = {
    finding_type: len(PRIORITY_ORDER) - index
    for index, finding_type in enumerate(PRIORITY_ORDER)
}

SOURCE_PRIORITY = {
    "rules": 50,
    "regex": 50,
    "custom": 50,
    "layout": 50,
    "layout_detector": 50,
    "cv_signature": 40,
    "signature": 40,
    "cv": 40,
    "heuristic_address": 30,
    "address_heuristic": 30,
    "nlp": 20,
    "spacy": 20,
    "nlp-greeting": 20,
    "nlp-fallback": 15,
    "ml": 10,
    "ml_context": 10,
    "ml_classifier": 10,
}

GRANULAR_TYPES = {
    "Password", "OTP", "Credit Card", "Aadhaar Number", "PAN Number",
    "Passport Number", "Passport", "PNR", "GST Number", "UPI ID", "Email", "Phone Number",
    "Bank Account Number", "Masked Account Number", "IFSC Code", "Transaction ID", "Order ID", "Order/Booking ID",
    "Available Balance", "Transaction Amount", "Date of Birth", "CV Signature",
}


def normalize_finding_value(value):
    normalized = (value or "").lower()
    normalized = normalized.replace("gmaii", "gmail").replace("gmai1", "gmail")
    normalized = re.sub(r"\.comm\b", ".com", normalized)
    return re.sub(r"[^a-z0-9@*]", "", normalized)


def _canonical_type(finding_type):
    if finding_type in {"Sensitive Info Name", "Person Name", "Name", "NLP Person Name", "PERSON"}:
        return "NLP Person Name"
    if finding_type in {"Account Number", "Bank Account", "Bank Account Number"}:
        return "Bank Account Number"
    if finding_type in {"ADDRESS", "Address", "NLP Address"}:
        return "ADDRESS"
    if finding_type in {"Passport", "Passport Number"}:
        return "Passport Number"
    return finding_type


def _priority(finding):
    finding_type = finding.get("type", "")
    if finding_type.startswith("Custom:"):
        return PRIORITIES["Custom Rule"]
    return PRIORITIES.get(finding_type, 1)


def _source_priority(finding):
    sources = finding.get("sources", [])
    if not sources and finding.get("source"):
        sources = [finding["source"]]
    if not sources:
        return SOURCE_PRIORITY.get("rules", 50)
    return max(SOURCE_PRIORITY.get(str(s).lower(), 25) for s in sources)


def _rect(bbox):
    return (
        min(point[0] for point in bbox), min(point[1] for point in bbox),
        max(point[0] for point in bbox), max(point[1] for point in bbox),
    )


def _calculate_spatial_metrics(bbox_a, bbox_b):
    ax1, ay1, ax2, ay2 = _rect(bbox_a)
    bx1, by1, bx2, by2 = _rect(bbox_b)

    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection

    iou = intersection / max(1, union)
    ioa_a = intersection / area_a
    ioa_b = intersection / area_b
    return iou, ioa_a, ioa_b, area_a, area_b


def _overlap(first, second):
    iou, ioa_a, ioa_b, _, _ = _calculate_spatial_metrics(first, second)
    return iou, max(ioa_a, ioa_b)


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

    # Source Priority: REGEX > CV_SIGNATURE > HEURISTIC_ADDRESS > NER > ML
    first_src = _source_priority(first)
    second_src = _source_priority(second)
    if first_src != second_src:
        return first if first_src > second_src else second

    first_priority = _priority(first)
    second_priority = _priority(second)
    if first_priority != second_priority:
        return first if first_priority > second_priority else second

    first_confidence = float(first.get("confidence", 0) or 0)
    second_confidence = float(second.get("confidence", 0) or 0)
    if first_confidence != second_confidence:
        return first if first_confidence > second_confidence else second

    first_raw_len = len(str(first.get("value", "")).strip())
    second_raw_len = len(str(second.get("value", "")).strip())
    if first_raw_len != second_raw_len:
        return first if first_raw_len > second_raw_len else second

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
        iou, ioa_a, ioa_b, _, _ = _calculate_spatial_metrics(first["bbox"], second["bbox"])
        boxes_overlap = iou >= 0.50 or ioa_a >= 0.85 or ioa_b >= 0.85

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


def _suppress_macro_containment(findings):
    """Suppress broad macro containers (IoA >= 0.75) that swallow granular micro boxes."""
    if len(findings) <= 1:
        return findings

    suppressed_indices = set()
    for i, a in enumerate(findings):
        if not a.get("bbox") or i in suppressed_indices:
            continue
        for j, b in enumerate(findings):
            if i == j or not b.get("bbox") or j in suppressed_indices:
                continue

            iou, ioa_a, ioa_b, area_a, area_b = _calculate_spatial_metrics(a["bbox"], b["bbox"])

            # If B is inside A (IoA_B >= 0.75) and A is larger
            if ioa_b >= 0.75 and area_a >= 1.30 * area_b:
                b_is_granular = b["type"] in GRANULAR_TYPES
                a_is_macro = (
                    a["type"] in {"ML Sensitive Context", "Transaction ID"}
                    or _source_priority(a) < _source_priority(b)
                    or len(normalize_finding_value(a.get("value", ""))) > len(normalize_finding_value(b.get("value", ""))) * 1.5
                )
                if b_is_granular or a_is_macro:
                    suppressed_indices.add(i)
                    break

            # Symmetrically if A is inside B (IoA_A >= 0.75) and B is larger
            elif ioa_a >= 0.75 and area_b >= 1.30 * area_a:
                a_is_granular = a["type"] in GRANULAR_TYPES
                b_is_macro = (
                    b["type"] in {"ML Sensitive Context", "Transaction ID"}
                    or _source_priority(b) < _source_priority(a)
                    or len(normalize_finding_value(b.get("value", ""))) > len(normalize_finding_value(a.get("value", ""))) * 1.5
                )
                if a_is_granular or b_is_macro:
                    suppressed_indices.add(j)

    return [f for idx, f in enumerate(findings) if idx not in suppressed_indices]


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

    resolved = _suppress_macro_containment(resolved)

    if debug:
        print(f"Raw findings: {len(findings or [])}")
        print(f"Final findings: {len(resolved)}")
        for finding in removed:
            print(f"Removed duplicate: {finding.get('type')} = {finding.get('value')}")
    return resolved
