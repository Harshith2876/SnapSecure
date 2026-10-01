try:
    import regex as re
except ImportError:
    import re
import threading
from functools import lru_cache


IGNORED_NLP_HEADINGS = {
    "bank account", "account number", "available balance", "bank balance",
    "current balance", "account balance", "aadhaar", "aadhaar number",
    "pan", "pan number", "email", "email id", "credit card",
    "debit card", "card number", "nlp organization", "nlp person name",
    "name", "full name", "father name", "customer", "customer name",
}


def _normalize_title_case_for_ner(text):
    """Convert ALL CAPS words (>=2 chars) to Title Case to drastically improve NER surname recall."""
    def _capitalize(match):
        word = match.group(0)
        if len(word) >= 2 and word.isupper():
            return word.capitalize()
        return word

    return re.sub(r"\b[A-Z]{2,}\b", _capitalize, text or "")


def _is_ignored_heading(value):
    """Headings help layout detection but should not become NLP findings."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()
    if normalized in IGNORED_NLP_HEADINGS:
        return True
    return any(
        phrase in normalized
        for phrase in ("nlp organization", "nlp person name", "pan number", "credit card")
    )


def _append_unique(findings, finding_type, value, source="nlp", confidence=0.72, bbox=None):
    value = " ".join((value or "").split()).strip(" ,;:-")
    value = re.split(
        r"\b(?:and|you\s+can|contact|phone|mobile|email|transaction|upi|pass|password|mail)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,;:-")
    if not value:
        return
    if finding_type in {"NLP Person Name", "NLP Organization"} and _is_ignored_heading(value):
        return
    if finding_type == "NLP Location" and _looks_like_bank_or_financial_org(value):
        return

    normalized_value = value.lower()
    duplicate = False
    for finding in findings:
        if finding["type"] != finding_type:
            continue
        existing = finding["value"].lower()
        if normalized_value == existing or normalized_value in existing or existing in normalized_value:
            duplicate = True
            break

    if not duplicate:
        item = {
            "type": finding_type,
            "value": value,
            "source": source,
            "confidence": confidence,
        }
        if bbox:
            item["bbox"] = bbox
        findings.append(item)


_SPACY_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_spacy_model():
    try:
        import spacy
    except Exception as exc:
        return None, f"spaCy could not be imported; using local NLP fallback patterns. Details: {exc}"

    for model_name in ("en_core_web_sm", "en_core_web_md"):
        try:
            return spacy.load(model_name), f"spaCy model loaded: {model_name}"
        except OSError:
            continue
        except Exception as exc:
            return None, f"spaCy model could not be loaded; using fallback NLP patterns. Details: {exc}"

    return None, "spaCy is installed, but no English NER model was found; using fallback patterns."


def _looks_like_bank_or_financial_org(value):
    normalized = " ".join((value or "").lower().split())
    return any(
        keyword in normalized
        for keyword in (
            "bank",
            "state bank",
            "bank of india",
            "hdfc",
            "icici",
            "sbi",
            "axis",
            "kotak",
            "canara",
            "union bank",
            "punjab national",
        )
    )


def _spacy_entities(text):
    nlp, status = _load_spacy_model()
    findings = []

    if not nlp:
        return findings, status

    entity_type_map = {
        "PERSON": "NLP Person Name",
        "ORG": "NLP Organization",
        "GPE": "NLP Location",
        "LOC": "NLP Location",
        "DATE": "NLP Date",
    }

    # Normalize ALL CAPS to Title Case for high NER surname recall
    normalized_text = _normalize_title_case_for_ner(text)

    try:
        with _SPACY_LOCK:
            doc = nlp(normalized_text)
        for entity in doc.ents:
            finding_type = entity_type_map.get(entity.label_)
            if not finding_type:
                continue
            if _looks_like_bank_or_financial_org(entity.text):
                finding_type = "NLP Organization"
            elif finding_type == "NLP Location":
                window_start = max(0, entity.start_char - 24)
                window_end = min(len(normalized_text), entity.end_char + 24)
                nearby_text = normalized_text[window_start:window_end]
                if _looks_like_bank_or_financial_org(nearby_text):
                    continue
            if len(entity.text.strip()) < 3:
                continue
            _append_unique(findings, finding_type, entity.text, source="spacy", confidence=0.82)
    except Exception:
        pass

    return findings, status


def _fallback_entities(text):
    findings = []

    # Greeting patterns: "Hi Rahul Kumar", "Dear Priya Sharma", "Hello Amit"
    for match in re.finditer(r"(?i)\b(?:Hi|Dear|Hello)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", text):
        _append_unique(findings, "NLP Person Name", match.group(1), source="nlp-greeting", confidence=0.85)

    label_patterns = (
        (
            "NLP Person Name",
            r"\b(?:my\s+name\s+is|name|full name|father name|a/c holder name|account holder|customer name|card holder)\b"
            r"\s*[:=\-]?\s*("
            r"(?!(?:and|you|can|contact|phone|mobile|email)\b)[A-Za-z][A-Za-z.'-]{1,30}"
            r"(?:\s+(?!(?:and|you|can|contact|phone|mobile|email)\b)[A-Za-z][A-Za-z.'-]{1,30}){0,3}"
            r")",
        ),
        (
            "NLP Person Name",
            r"\b(?:submitted by|student name|employee name|patient name|customer)\b"
            r"\s*[:=\-]?\s*([A-Za-z][A-Za-z.'-]{1,30}(?:\s+[A-Za-z][A-Za-z.'-]{1,30}){0,3})",
        ),
        (
            "NLP Address",
            r"\b(?:address|addr|billing address|shipping address|location)\b"
            r"\s*[:=\-]?\s*([A-Za-z0-9][A-Za-z0-9\s,./#-]{8,90})",
        ),
        (
            "NLP Organization",
            r"\b([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,3}\s+(?:Bank|University|College|Hospital|Company|Ltd|Limited|Pvt)(?:\s+of\s+[A-Z][A-Za-z]+)?)\b",
        ),
        (
            "NLP Organization",
            r"\b((?:State\s+Bank\s+of\s+India|Bank\s+of\s+India|Punjab\s+National\s+Bank|Union\s+Bank\s+of\s+India|Canara\s+Bank|Axis\s+Bank|HDFC\s+Bank|ICICI\s+Bank|Kotak\s+Bank|SBI))\b",
        ),
        (
            "NLP Location",
            r"\b(?:city|state(?!\s+bank\b)|place|location)\b\s*[:=\-]?\s*([A-Za-z][A-Za-z\s.'-]{2,40})",
        ),
        (
            "NLP Date",
            r"\b(?:date|dob|date of birth|birth date|issued on)\b\s*[:=\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        ),
    )

    for finding_type, pattern in label_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            _append_unique(findings, finding_type, match.group(1), source="nlp-fallback", confidence=0.75)

    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z.'-]{1,20}\s+(?:Reddy|Kumar|Sharma|Rao|Naidu|Singh|Patel|Gupta|Charan|Verma|Mishra|Yadav))\b",
        text,
        flags=re.IGNORECASE,
    ):
        _append_unique(findings, "NLP Person Name", match.group(1), source="nlp-fallback", confidence=0.78)

    return findings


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


def expand_person_surnames(findings, extracted):
    """Greedy Right-Ward Surname Expansion:
    For any entity tagged as PERSON (NLP Person Name):
    Check the OCR token immediately to the right of the PERSON box.
    Merge Condition:
      - Same horizontal baseline (Delta Y <= 15px)
      - Horizontally adjacent (Delta X <= 35px)
      - Consists strictly of alphabetical characters (first letter capitalized or ALL CAPS)
      - Not an ignored heading / sensitive keyword
    Forcefully merge it into the PERSON bounding box.
    Repeat for a maximum of 2 merges to catch 3-part names.
    """
    if not extracted or not findings:
        return findings

    all_tokens = []
    for tok in extracted:
        bbox = tok.get("bbox")
        if not bbox:
            continue
        t_text = (tok.get("text") or "").strip(" ,;:-")
        if not t_text:
            continue
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        all_tokens.append({
            "text": t_text,
            "min_x": min(xs),
            "min_y": min(ys),
            "max_x": max(xs),
            "max_y": max(ys),
            "cy": (min(ys) + max(ys)) / 2.0,
            "raw": tok,
        })

    expanded_findings = []
    for finding in findings:
        if finding.get("type") not in {"NLP Person Name", "PERSON", "Person Name"}:
            expanded_findings.append(finding)
            continue

        curr_finding = dict(finding)
        curr_val = curr_finding.get("value", "").strip()

        # Determine current bounding box
        if curr_finding.get("bbox"):
            fb = curr_finding["bbox"]
            xs = [pt[0] for pt in fb]
            ys = [pt[1] for pt in fb]
            cur_min_x, cur_min_y, cur_max_x, cur_max_y = min(xs), min(ys), max(xs), max(ys)
        else:
            val_tokens = curr_val.split()
            matched_toks = []
            if val_tokens:
                for tok in all_tokens:
                    if tok["text"].lower() in [vt.lower() for vt in val_tokens]:
                        matched_toks.append(tok)
            if matched_toks:
                cur_min_x = min(t["min_x"] for t in matched_toks)
                cur_min_y = min(t["min_y"] for t in matched_toks)
                cur_max_x = max(t["max_x"] for t in matched_toks)
                cur_max_y = max(t["max_y"] for t in matched_toks)
            else:
                expanded_findings.append(curr_finding)
                continue

        # Repeat up to 2 merges for 3-part names
        for _ in range(2):
            cur_cy = (cur_min_y + cur_max_y) / 2.0

            candidates = []
            for tok in all_tokens:
                delta_x = tok["min_x"] - cur_max_x
                delta_y = abs(tok["cy"] - cur_cy)

                # Check horizontally adjacent (Delta X <= 35px, allow slight overlap >= -5px)
                # and same horizontal baseline (Delta Y <= 15px)
                if -5 <= delta_x <= 35 and delta_y <= 15:
                    next_text = tok["text"]
                    if not re.fullmatch(r"[A-Za-z]+[.'-]?", next_text):
                        continue
                    if not (next_text[0].isupper() or next_text.isupper()):
                        continue
                    if _is_ignored_heading(next_text):
                        continue
                    if any(ch.isdigit() for ch in next_text):
                        continue
                    candidates.append((delta_x, tok))

            if not candidates:
                break

            candidates.sort(key=lambda c: c[0])
            _, best_tok = candidates[0]

            # Merge into PERSON
            cur_min_x = min(cur_min_x, best_tok["min_x"])
            cur_min_y = min(cur_min_y, best_tok["min_y"])
            cur_max_x = max(cur_max_x, best_tok["max_x"])
            cur_max_y = max(cur_max_y, best_tok["max_y"])
            curr_val = f"{curr_val} {best_tok['text']}"
            curr_finding["value"] = curr_val
            curr_finding["bbox"] = [
                [cur_min_x, cur_min_y],
                [cur_max_x, cur_min_y],
                [cur_max_x, cur_max_y],
                [cur_min_x, cur_max_y],
            ]

        expanded_findings.append(curr_finding)

    return expanded_findings


def _expand_name_siblings(findings, extracted):
    return expand_person_surnames(findings, extracted)


def analyze_nlp(text, extracted=None):
    spacy_findings, status = _spacy_entities(text)
    fallback_findings = _fallback_entities(text)

    findings = []
    for finding in spacy_findings + fallback_findings:
        _append_unique(
            findings,
            finding["type"],
            finding["value"],
            source=finding.get("source", "nlp"),
            confidence=finding.get("confidence", 0.7),
            bbox=finding.get("bbox"),
        )

    if extracted:
        findings = expand_person_surnames(findings, extracted)

    return {
        "findings": findings,
        "entity_count": len(findings),
        "status": status,
    }
