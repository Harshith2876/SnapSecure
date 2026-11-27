"""Turn raw detections into one clean finding per sensitive value."""

import re
from difflib import SequenceMatcher

from modules.masker import match_findings_to_regions


PRIORITY_ORDER = [
    "Password", "API Key", "OTP", "Credit Card", "Aadhaar Number", "PAN Number",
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
    "address_merge": 35,
    "heuristic_address": 30,
    "address_heuristic": 30,
    "gliner": 25,
    "nlp": 20,
    "spacy": 20,
    "nlp-greeting": 20,
    "nlp-fallback": 15,
    "ml": 10,
    "ml_context": 10,
    "ml_classifier": 10,
}

GRANULAR_TYPES = {
    "Password", "API Key", "OTP", "Credit Card", "Aadhaar Number", "PAN Number",
    "Passport Number", "Passport", "PNR", "GST Number", "UPI ID", "Email", "Phone Number",
    "Bank Account Number", "Masked Account Number", "IFSC Code", "Transaction ID", "Order ID", "Order/Booking ID",
    "Available Balance", "Transaction Amount", "Date of Birth", "CV Signature",
}


ADDRESS_ANCHOR_PAT = re.compile(
    r"(?i)\b(?:Address|Shipping\s*Details|Billing\s*Details|Delivery\s*Address|Billing\s*Address|"
    r"Delivery\s*Details|Ship\s*To|Bill\s*To|C/O|S/O|D/O|H\.?\s*No\.?|House\s*No\.?|Flat\s*No\.?|"
    r"Plot\s*No\.?|Plot|Floor|Building|Apt|Apartment|Street|Road|Rd\.?|Cross|Main\s*Road|Nagar|"
    r"Colony|Sector|Block|Lane|Avenue|Layout|Enclave|Society|Towers?|Marg)\b"
)
PURE_ANCHOR_PAT = re.compile(
    r"(?i)^\s*(?:Address|Shipping\s*Details|Billing\s*Details|Delivery\s*Address|Billing\s*Address|"
    r"Delivery\s*Details|Ship\s*To|Bill\s*To)\s*[:=\-]?\s*$"
)
ADDRESS_KW_PAT = re.compile(
    r"(?i)\b(?:ROAD|STREET|NAGAR|COLONY|POST\s*OFFICE|NEAR|OPP|OPPOSITE|SECTOR|DIST|DISTRICT|"
    r"LUCKNOW|TELANGANA|HYDERABAD|DELHI|MUMBAI|BANGALORE|BENGALURU|CHENNAI|KOLKATA|PUNE|NOIDA|"
    r"GURGAON|GHAZIABAD|PRADESH|KARNATAKA|MAHARASHTRA|TAMIL\s*NADU|GUJARAT|RAJASTHAN|UTTAR\s*PRADESH|"
    r"ANDHRA|INDIA|FLAT|HOUSE|PLOT|BUILDING|FLOOR|APARTMENT|LANE|AVENUE|LAYOUT|ENCLAVE|SOCIETY|"
    r"TOWERS?|MARG|BLOCK)\b"
)
POSTAL_PIN_PAT = re.compile(r"\b[1-9][0-9]{5}\b")
DISTINCT_SEC_PAT = re.compile(
    r"(?i)^\s*(?:Total|Subtotal|Amount|Paid|Tax|Invoice|Date|Phone|Mobile|Contact|Email|OTP|"
    r"Password|PIN\s*Code\s*:|Signature|Authorized\s*Signatory)\b"
)


def normalize_finding_value(value):
    normalized = (value or "").lower()
    normalized = normalized.replace("gmaii", "gmail").replace("gmai1", "gmail")
    normalized = re.sub(r"\.comm\b", ".com", normalized)
    return re.sub(r"[^a-z0-9@*]", "", normalized)


def _canonical_type(finding_type):
    if finding_type in {"Sensitive Info Name", "Person Name", "Name", "NLP Person Name", "PERSON", "person"}:
        return "NLP Person Name"
    if finding_type in {"Account Number", "Bank Account", "Bank Account Number"}:
        return "Bank Account Number"
    if finding_type in {"ADDRESS", "Address", "NLP Address", "street address"}:
        return "ADDRESS"
    if finding_type in {"Passport", "Passport Number"}:
        return "Passport Number"
    if finding_type in {"CV Signature", "SIGNATURE", "Signature"}:
        return "CV Signature"
    if finding_type in {"API Key", "API_KEY_SECRET", "api_key_secret", "API_KEY", "credentials"}:
        return "API Key"
    if finding_type in {"VERIFICATION_CODE", "Verification Code", "OTP", "verification_code"}:
        return "OTP"
    if finding_type in {"Order ID", "order identifier", "Order/Booking/Ticket ID", "Order/Booking ID", "order_booking_ticket_id"}:
        return "Order ID"
    if finding_type in {"organization", "NLP Organization"}:
        return "NLP Organization"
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


def calculate_iou(bbox_a, bbox_b):
    """Return Intersection-over-Union (IoU) in [0.0, 1.0] for two bounding boxes."""
    iou, _, _, _, _ = _calculate_spatial_metrics(bbox_a, bbox_b)
    return iou


def calculate_ioa(inner_bbox, outer_bbox):
    """Return Intersection-over-Area (IoA) of inner_bbox contained inside outer_bbox."""
    _, ioa_inner, _, _, _ = _calculate_spatial_metrics(inner_bbox, outer_bbox)
    return ioa_inner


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


def _group_ocr_lines_with_boxes(extracted):
    if not extracted:
        return []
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
                "line_height": max(18.0, max_y - min_y),
                "conf": conf,
                "items": items,
            })
    lines.sort(key=lambda l: (l["min_y"], l["min_x"]))
    return lines


def _merge_address_blocks_spatially(prepared, extracted):
    """Multiline ADDRESS spatial merge:
    When an address anchor or GLiNER street address is detected:
      - Iteratively merge vertically adjacent lines if vertical gap <= 1.8 * line_height.
      - Continue merging if line contains address keywords or terminates in a postal PIN code.
      - Halt expansion once the PIN code line is captured or a completely distinct semantic section starts.
      - Exclude anchor label headers ('Shipping Details' or 'Address:') from the bounding rect.
      - Assign ADDRESS as the dominant classification tag for the entire merged union box.
    """
    lines = _group_ocr_lines_with_boxes(extracted)
    if not lines:
        return prepared

    used_line_indices = set()
    merged_blocks = []

    for i, line in enumerate(lines):
        if i in used_line_indices:
            continue

        has_anchor = bool(ADDRESS_ANCHOR_PAT.search(line["text"]))
        has_existing_addr = False
        for f in prepared:
            if f.get("type") in {"ADDRESS", "NLP Address", "street address"} and f.get("bbox"):
                fy1 = min(pt[1] for pt in f["bbox"])
                fy2 = max(pt[1] for pt in f["bbox"])
                if fy1 <= line["max_y"] and fy2 >= line["min_y"]:
                    has_existing_addr = True
                    break

        if not has_anchor and not has_existing_addr:
            continue

        is_pure_anchor = bool(PURE_ANCHOR_PAT.search(line["text"]))

        payload_lines = []
        if is_pure_anchor:
            ref_min_x = line["min_x"]
            curr_y = line["max_y"]
            ref_lh = line["line_height"]
            used_line_indices.add(i)
        else:
            anchor_match = re.match(
                r"(?i)^\s*(?:Address|Shipping\s*Details|Billing\s*Details|Delivery\s*Address)\s*[:=\-]\s*",
                line["text"],
            )
            if anchor_match and len(line["items"]) > 1:
                payload_items = [
                    it for it in line["items"]
                    if (it.get("text") or "").strip().lower() not in {"address:", "address", "shipping", "details", "details:"}
                ]
                if payload_items:
                    p_min_x = min(min(pt[0] for pt in it["bbox"]) for it in payload_items)
                    p_max_x = max(max(pt[0] for pt in it["bbox"]) for it in payload_items)
                    p_min_y = min(min(pt[1] for pt in it["bbox"]) for it in payload_items)
                    p_max_y = max(max(pt[1] for pt in it["bbox"]) for it in payload_items)
                    p_text = " ".join((it.get("text") or "").strip() for it in payload_items).strip()
                    payload_lines.append({
                        "text": p_text,
                        "min_x": p_min_x,
                        "min_y": p_min_y,
                        "max_x": p_max_x,
                        "max_y": p_max_y,
                        "line_height": max(18.0, p_max_y - p_min_y),
                        "items": payload_items,
                    })
                    ref_min_x = p_min_x
                    curr_y = p_max_y
                    ref_lh = max(18.0, p_max_y - p_min_y)
                else:
                    ref_min_x = line["min_x"]
                    curr_y = line["max_y"]
                    ref_lh = line["line_height"]
            else:
                payload_lines.append(line)
                ref_min_x = line["min_x"]
                curr_y = line["max_y"]
                ref_lh = line["line_height"]
            used_line_indices.add(i)

        first_child_x = None

        # Iteratively merge vertically adjacent lines if vertical gap <= 1.8 * line_height
        for next_idx in range(i + 1, len(lines)):
            if next_idx in used_line_indices:
                continue
            next_line = lines[next_idx]
            v_gap = next_line["min_y"] - curr_y
            next_lh = next_line["line_height"]
            max_v_gap = 1.8 * max(ref_lh, next_lh)

            if -5 <= v_gap <= max_v_gap:
                if DISTINCT_SEC_PAT.search(next_line["text"]):
                    break

                left_diff_anchor = abs(next_line["min_x"] - ref_min_x)
                left_diff_child = abs(next_line["min_x"] - first_child_x) if first_child_x is not None else 999
                prev_line = payload_lines[-1] if payload_lines else line
                h_overlap = min(next_line["max_x"], prev_line["max_x"]) - max(next_line["min_x"], prev_line["min_x"])

                has_kw = bool(ADDRESS_KW_PAT.search(next_line["text"]))
                has_pin = bool(POSTAL_PIN_PAT.search(next_line["text"]))
                is_aligned = (
                    left_diff_anchor <= 45
                    or left_diff_child <= 45
                    or (h_overlap > 0 and abs(next_line["min_x"] - prev_line["min_x"]) <= 50)
                )

                if has_kw or has_pin or is_aligned:
                    if first_child_x is None:
                        first_child_x = next_line["min_x"]
                    payload_lines.append(next_line)
                    curr_y = next_line["max_y"]
                    ref_lh = next_lh
                    used_line_indices.add(next_idx)
                    # Halt expansion once the PIN code line is captured
                    if has_pin:
                        break
                else:
                    break
            elif v_gap > max_v_gap:
                break

        if payload_lines:
            u_x1 = min(l["min_x"] for l in payload_lines)
            u_y1 = min(l["min_y"] for l in payload_lines)
            u_x2 = max(l["max_x"] for l in payload_lines)
            u_y2 = max(l["max_y"] for l in payload_lines)
            u_val = ", ".join(l["text"] for l in payload_lines)
            u_bbox = [[u_x1, u_y1], [u_x2, u_y1], [u_x2, u_y2], [u_x1, u_y2]]
            merged_blocks.append({
                "type": "ADDRESS",
                "value": u_val,
                "bbox": u_bbox,
                "confidence": 0.95,
                "source": "address_merge",
                "payload_lines": payload_lines,
            })

    if not merged_blocks:
        return prepared

    # Suppress micro-findings inside merged address blocks and set ADDRESS as dominant
    filtered_prepared = []
    for f in prepared:
        if not f.get("bbox"):
            if f.get("type") in {"ADDRESS", "NLP Address", "street address"}:
                continue
            filtered_prepared.append(f)
            continue

        f_bbox = f["bbox"]
        suppressed = False
        for mb in merged_blocks:
            iou, ioa_f, ioa_m, _, _ = _calculate_spatial_metrics(f_bbox, mb["bbox"])
            if ioa_f >= 0.65 or iou >= 0.50:
                if f.get("type") in {"ADDRESS", "NLP Address", "street address"}:
                    suppressed = True
                    break
                if f.get("type") in {"Transaction Amount", "Available Balance"}:
                    suppressed = True
                    break
                if f.get("type") in {"Date of Birth", "NLP Date", "NLP Person Name"} and f.get("value", "") in mb["value"]:
                    suppressed = True
                    break
        if not suppressed:
            filtered_prepared.append(f)

    for mb in merged_blocks:
        item = {
            "type": "ADDRESS",
            "value": mb["value"],
            "bbox": mb["bbox"],
            "confidence": mb["confidence"],
            "source": mb["source"],
            "sources": ["address_merge"],
        }
        filtered_prepared.append(item)

    return filtered_prepared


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
                if a["type"] == b["type"] and a["type"] in {"NLP Person Name", "ADDRESS", "NLP Organization"}:
                    suppressed_indices.add(j)
                    continue
                if a["type"] == "ADDRESS":
                    if b["type"] in {"Transaction Amount", "Available Balance", "Date of Birth", "NLP Date", "NLP Person Name"}:
                        suppressed_indices.add(j)
                        continue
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
                if a["type"] == b["type"] and b["type"] in {"NLP Person Name", "ADDRESS", "NLP Organization"}:
                    suppressed_indices.add(i)
                    break
                if b["type"] == "ADDRESS":
                    if a["type"] in {"Transaction Amount", "Available Balance", "Date of Birth", "NLP Date", "NLP Person Name"}:
                        suppressed_indices.add(i)
                        break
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
        # 1. Project character offsets onto OCR token bounding boxes if present
        from modules.detector import build_token_char_spans, map_match_to_tokens
        _, token_spans = build_token_char_spans(extracted)
        if token_spans:
            for item in prepared:
                if not item.get("bbox") and "start_char" in item and "end_char" in item:
                    item["bbox"] = map_match_to_tokens(item["start_char"], item["end_char"], token_spans)

        # 2. Attach bounding boxes for any finding with region matches
        prepared = _attach_regions(prepared, extracted)

        # 3. Spatial multiline address merging & anchor header exclusion
        prepared = _merge_address_blocks_spatially(prepared, extracted)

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
            print(f"Removed duplicate: {finding.get('type')}")
    return resolved
