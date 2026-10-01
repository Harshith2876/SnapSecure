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


def _expand_name_siblings(findings, extracted):
    """Sibling expansion: if a PERSON entity is detected, check adjacent capitalized tokens on the same horizontal baseline."""
    if not extracted or not findings:
        return findings

    tokens_by_line = {}
    for tok in extracted:
        key = tok.get("line_key", (0, 0, 0))
        tokens_by_line.setdefault(key, []).append(tok)
    for key in tokens_by_line:
        tokens_by_line[key].sort(key=lambda item: min(p[0] for p in item["bbox"]))

    expanded_findings = []
    for finding in findings:
        if finding["type"] != "NLP Person Name":
            expanded_findings.append(finding)
            continue

        val = finding["value"].strip()
        val_tokens = val.split()
        if not val_tokens:
            expanded_findings.append(finding)
            continue

        expanded = False
        for key, line_tokens in tokens_by_line.items():
            for idx, tok in enumerate(line_tokens):
                if tok["text"].lower().strip(" ,;:-") == val_tokens[-1].lower().strip(" ,;:-"):
                    if idx + 1 < len(line_tokens):
                        next_tok = line_tokens[idx + 1]
                        next_text = next_tok["text"].strip(" ,;:-")
                        cy1 = (min(p[1] for p in tok["bbox"]) + max(p[1] for p in tok["bbox"])) / 2.0
                        cy2 = (min(p[1] for p in next_tok["bbox"]) + max(p[1] for p in next_tok["bbox"])) / 2.0
                        if (
                            abs(cy1 - cy2) < 10.0
                            and len(next_text) >= 2
                            and (next_text[0].isupper() or next_text.isupper())
                            and not _is_ignored_heading(next_text)
                            and not any(ch.isdigit() for ch in next_text)
                        ):
                            finding = dict(finding)
                            finding["value"] = f"{val} {next_text}"
                            if "bbox" in finding and "bbox" in next_tok:
                                fb = finding["bbox"]
                                nb = next_tok["bbox"]
                                nx1 = min(min(p[0] for p in fb), min(p[0] for p in nb))
                                ny1 = min(min(p[1] for p in fb), min(p[1] for p in nb))
                                nx2 = max(max(p[0] for p in fb), max(p[0] for p in nb))
                                ny2 = max(max(p[1] for p in fb), max(p[1] for p in nb))
                                finding["bbox"] = [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]]
                            expanded = True
                            break
            if expanded:
                break

        expanded_findings.append(finding)

    return expanded_findings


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
        findings = _expand_name_siblings(findings, extracted)

    return {
        "findings": findings,
        "entity_count": len(findings),
        "status": status,
    }
