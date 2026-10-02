"""No-code custom sensitive-data rules stored in a small JSON config file."""

import json
import os
try:
    import regex as re
except ImportError:
    import re
import threading
from pathlib import Path

from modules.layout_detector import group_ocr_lines


BASE_DIR = Path(__file__).resolve().parent.parent
RULES_PATH = BASE_DIR / "config" / "sensitive_rules.json"
_RULE_LOCK = threading.Lock()

LEVEL_SETTINGS = {
    "low": {"weight": 1, "priority": 35, "color": "yellow"},
    "medium": {"weight": 2, "priority": 60, "color": "orange"},
    "high": {"weight": 4, "priority": 85, "color": "red"},
}


def _examples(values):
    if isinstance(values, str):
        values = re.split(r"[,\n]+", values)
    return [" ".join(str(value).split()).strip() for value in values or [] if str(value).strip()]


def _quantified(char_class, count):
    return char_class if count == 1 else f"{char_class}{{{count}}}"


def _shape_pattern(example, fixed_prefix="", fixed_suffix=""):
    middle = example[len(fixed_prefix) :]
    if fixed_suffix:
        middle = middle[: -len(fixed_suffix)]
    pieces = [re.escape(fixed_prefix)] if fixed_prefix else []
    index = 0
    while index < len(middle):
        char = middle[index]
        if char.isdigit():
            char_class = "[0-9]"
            predicate = str.isdigit
        elif char.isalpha() and char.isupper():
            char_class = "[A-Z]"
            predicate = lambda value: value.isalpha() and value.isupper()
        elif char.isalpha():
            char_class = "[A-Za-z]"
            predicate = str.isalpha
        elif char in "-/":
            pieces.append(char)
            index += 1
            continue
        else:
            pieces.append(re.escape(char))
            index += 1
            continue
        end = index + 1
        while end < len(middle) and predicate(middle[end]):
            end += 1
        pieces.append(_quantified(char_class, end - index))
        index = end
    if fixed_suffix:
        pieces.append(re.escape(fixed_suffix))
    return "".join(pieces)


def _common_alpha_prefix(examples):
    prefix = os.path.commonprefix(examples)
    match = re.match(r"[A-Za-z]{2,}", prefix)
    return match.group(0) if match else ""


def infer_regex_from_examples(examples, pattern_type=None, fixed_value="", fixed_length=None):
    """Infer a beginner-friendly, bounded regex from representative values."""
    examples = _examples(examples)
    if not examples:
        raise ValueError("Add at least one example value.")
    pattern_type = (pattern_type or "infer").strip().lower().replace(" ", "_")

    lengths = {len(value) for value in examples}
    length = int(fixed_length) if str(fixed_length or "").isdigit() else None
    if pattern_type == "only_numbers":
        size = length or (lengths.pop() if len(lengths) == 1 else None)
        body = rf"[0-9]{{{size}}}" if size else r"[0-9]+"
    elif pattern_type == "only_letters":
        size = length or (lengths.pop() if len(lengths) == 1 else None)
        body = rf"[A-Za-z]{{{size}}}" if size else r"[A-Za-z]+"
    elif pattern_type == "letters_numbers":
        size = length or (lengths.pop() if len(lengths) == 1 else None)
        body = rf"[A-Za-z0-9]{{{size}}}" if size else r"[A-Za-z0-9]+"
    elif pattern_type == "fixed_length":
        size = length or (lengths.pop() if len(lengths) == 1 else None)
        if not size:
            raise ValueError("Fixed length rules need one shared example length or a length value.")
        body = rf"[A-Za-z0-9\-/]{{{size}}}"
    elif pattern_type == "starts_prefix":
        prefix = fixed_value.strip() or _common_alpha_prefix(examples)
        if not prefix:
            raise ValueError("Enter the fixed prefix.")
        body = _shape_pattern(examples[0], fixed_prefix=prefix)
    elif pattern_type == "ends_suffix":
        suffix = fixed_value.strip()
        if not suffix:
            raise ValueError("Enter the fixed suffix.")
        body = _shape_pattern(examples[0], fixed_suffix=suffix)
    else:
        prefix = _common_alpha_prefix(examples)
        body = _shape_pattern(examples[0], fixed_prefix=prefix)

    regex = rf"\b{body}\b"
    re.compile(regex)
    return regex


def load_rules(include_disabled=False):
    if not RULES_PATH.exists():
        return []
    try:
        data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = data.get("rules", [])
    rules = [rule for rule in data if isinstance(rule, dict)]
    return rules if include_disabled else [rule for rule in rules if rule.get("enabled", True)]


def save_rules(rules):
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rules, indent=2, ensure_ascii=False)
    temporary = RULES_PATH.with_suffix(".tmp")
    with _RULE_LOCK:
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(RULES_PATH)


def slugify(label):
    value = re.sub(r"[^a-z0-9]+", "_", (label or "").strip().lower()).strip("_")
    return value or "custom_rule"


def build_rule(label, aliases, examples, pattern_type="infer", sensitivity="medium",
               enabled=True, advanced_regex="", fixed_value="", fixed_length=None):
    if not (label or "").strip():
        raise ValueError("Sensitive data name is required.")
    keywords = [value.lower() for value in _examples(aliases)]
    example_values = _examples(examples)
    regex = (advanced_regex or "").strip() or infer_regex_from_examples(
        example_values, pattern_type, fixed_value, fixed_length
    )
    try:
        re.compile(regex)
    except re.error as exc:
        raise ValueError(f"The generated/advanced pattern is invalid: {exc}") from exc

    level = (sensitivity or "medium").lower()
    settings = LEVEL_SETTINGS.get(level, LEVEL_SETTINGS["medium"])
    return {
        "id": slugify(label),
        "label": label.strip(),
        "keywords": keywords,
        "regex": regex,
        "weight": settings["weight"],
        "priority": settings["priority"],
        "color": settings["color"],
        "enabled": bool(enabled),
        "source": "client_rule_builder",
        "sensitivity": level,
        "examples": example_values,
    }


def _bbox_for_match(line, compiled):
    items = line["items"]
    candidates = []
    for start in range(len(items)):
        for end in range(start, min(len(items), start + 8)):
            span = items[start : end + 1]
            text = " ".join(item["text"] for item in span)
            match = compiled.search(text) or compiled.search(re.sub(r"\s+", "", text))
            if not match:
                continue
            match_val = match.group(1).strip() if (match.lastindex and match.group(1)) else match.group(0).strip()
            if not match_val:
                continue

            # If capture group is present, bound only the tokens covering the capture group
            if match.lastindex and match.group(1) and match.start(1) is not None:
                m_start, m_end = match.start(1), match.end(1)
                tok_boxes = []
                cur_pos = 0
                for it in span:
                    tok_len = len(it.get("text", ""))
                    tok_start = cur_pos
                    tok_end = cur_pos + tok_len
                    if tok_start < m_end and tok_end > m_start and it.get("bbox"):
                        tok_boxes.append(it["bbox"])
                    cur_pos = tok_end + 1
                boxes = tok_boxes or [item["bbox"] for item in span if item.get("bbox")]
            else:
                boxes = [item["bbox"] for item in span if item.get("bbox")]

            if not boxes:
                continue
            x1 = min(min(point[0] for point in box) for box in boxes)
            y1 = min(min(point[1] for point in box) for box in boxes)
            x2 = max(max(point[0] for point in box) for box in boxes)
            y2 = max(max(point[1] for point in box) for box in boxes)
            candidates.append((len(span), match_val, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
    return min(candidates, key=lambda value: value[0]) if candidates else None


def detect_custom_rules(text, extracted=None, rules=None):
    findings = []
    seen = set()
    lines = group_ocr_lines(extracted)
    for rule in rules if rules is not None else load_rules():
        if not rule.get("enabled", True):
            continue
        try:
            compiled = re.compile(rule["regex"], flags=re.IGNORECASE)
        except (KeyError, re.error):
            continue

        def append_match(value, bbox=None, source="client_rule_builder"):
            if not value:
                return
            key = (rule.get("id"), re.sub(r"\W", "", value).lower())
            if key in seen:
                return
            finding = {
                "type": f"Custom: {rule.get('label', 'Sensitive Data')}",
                "value": value,
                "source": source,
                "weight": int(rule.get("weight", 2)),
                "priority": int(rule.get("priority", 60)),
                "color": rule.get("color", "orange"),
                "rule_id": rule.get("id"),
            }
            if bbox:
                finding["bbox"] = bbox
            findings.append(finding)
            seen.add(key)

        # Aliases act as layout headings. Search the same line and the next
        # three non-empty OCR lines so blank visual rows do not break matching.
        keywords = [keyword.lower() for keyword in rule.get("keywords", []) if keyword]
        for label_index, label_line in enumerate(lines):
            if not keywords or not any(keyword in label_line["text"].lower() for keyword in keywords):
                continue
            label_bottom = max(point[1] for point in label_line["bbox"])
            for candidate_line in lines[label_index : label_index + 4]:
                candidate_top = min(point[1] for point in candidate_line["bbox"])
                if candidate_top - label_bottom > 300:
                    break
                result = _bbox_for_match(candidate_line, compiled)
                if result:
                    _, value, bbox = result
                    append_match(value, bbox, "client_rule_builder_layout")
                    break

        # OCR-line matching gives the most accurate redaction box.
        for line in lines:
            result = _bbox_for_match(line, compiled)
            if not result:
                continue
            _, value, bbox = result
            append_match(value, bbox)

        # Full text catches values when an OCR engine returned a paragraph box.
        for match in compiled.finditer(text or ""):
            value = match.group(1).strip() if (match.lastindex and match.group(1)) else match.group(0).strip()
            append_match(value)
    return findings


def test_rule(rule, sample_text):
    try:
        compiled = re.compile(rule["regex"], flags=re.IGNORECASE)
    except (KeyError, re.error) as exc:
        return {"matches": [], "error": str(exc)}
    return {"matches": [match.group(0) for match in compiled.finditer(sample_text or "")], "error": None}
