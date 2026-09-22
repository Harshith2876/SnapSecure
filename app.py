"""SnapSecure Flask application.

Privacy note: original screenshots and preprocessing variants are never saved
to ``uploads/``. A random UUID addresses a short-lived, bounded in-memory scan.
Only generated preview/export PNG bytes can be requested for that UUID.
"""

import os
import threading
import time
import uuid
from collections import OrderedDict
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, abort, make_response, render_template, request, send_file

from modules.contextAnalyzer import analyze_context
from modules.custom_rules import (
    build_rule, detect_custom_rules, load_rules, save_rules, test_rule,
)
from modules.detector import detect_sensitive_data
from modules.finding_resolver import resolve_findings
from modules.hybrid_analyzer import enrich_with_hybrid_analysis
from modules.layout_detector import detect_layout_sensitive_data, group_ocr_lines
from modules.masker import (
    encode_png, highlight_sensitive, match_findings_to_regions, redact_sensitive,
)
from modules.memory_store import RAM_STORE
from modules.ocr import extract_text
from modules.preprocessor import decode_image, preprocess_image
from modules.riskScore import calculate_risk


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

DEBUG_DETECTIONS = False
SCAN_TTL_SECONDS = int(os.environ.get("SNAPSECURE_SCAN_TTL", "1800"))
MAX_ACTIVE_SCANS = int(os.environ.get("SNAPSECURE_MAX_SCANS", "20"))
_SCANS = OrderedDict()
_SCAN_LOCK = threading.RLock()


def normalize_ocr_text(text):
    normalized = text or ""
    replacements = (
        ("_com", ".com"), ("_in", ".in"), ("_org", ".org"),
        (" @", "@"), ("@ ", "@"), (" .", "."),
    )
    for source, target in replacements:
        normalized = normalized.replace(source, target)
    # Keep OCR line breaks because layout-aware detectors use line boundaries.
    return "\n".join(" ".join(line.split()) for line in normalized.splitlines())


def _cleanup_scans():
    cutoff = time.time() - SCAN_TTL_SECONDS
    with _SCAN_LOCK:
        expired = [scan_id for scan_id, scan in _SCANS.items() if scan["touched"] < cutoff]
        for scan_id in expired:
            _SCANS.pop(scan_id, None)
        while len(_SCANS) > MAX_ACTIVE_SCANS:
            _SCANS.popitem(last=False)


@app.before_request
def cleanup_expired_private_scans():
    # Removing the cache entry releases the original NumPy array and every
    # generated preview; no background upload directory cleanup is required.
    _cleanup_scans()


def _store_scan(scan):
    scan_id = str(uuid.uuid4())
    scan["created"] = scan["touched"] = time.time()
    scan["selected_indices"] = []
    with _SCAN_LOCK:
        _SCANS[scan_id] = scan
        _SCANS.move_to_end(scan_id)
    _cleanup_scans()
    return scan_id


def _get_scan(scan_id):
    try:
        uuid.UUID(scan_id)
    except (ValueError, TypeError, AttributeError):
        return None
    with _SCAN_LOCK:
        scan = _SCANS.get(scan_id)
        if scan:
            scan["touched"] = time.time()
            _SCANS.move_to_end(scan_id)
            return scan
    session = RAM_STORE.get_session(scan_id)
    if session and session.get("results"):
        scan = session["results"]
        with _SCAN_LOCK:
            _SCANS[scan_id] = scan
            _SCANS.move_to_end(scan_id)
        return scan
    return None


def _full_ocr_text(extracted):
    lines = group_ocr_lines(extracted)
    return normalize_ocr_text("\n".join(line["text"] for line in lines))


def analyze_image(image, ocr_mode="lite"):
    scan_start = time.perf_counter()
    variants = preprocess_image(image)
    extracted, ocr_status = extract_text(
        variants, mode=ocr_mode, return_status=True, debug=DEBUG_DETECTIONS
    )
    full_text = _full_ocr_text(extracted)

    findings = detect_sensitive_data(full_text, extracted)
    findings.extend(detect_layout_sensitive_data(extracted))
    findings.extend(detect_custom_rules(full_text, extracted))

    context = analyze_context(full_text, extracted, findings)
    findings.extend(context.get("derived_findings", []))
    findings, context = enrich_with_hybrid_analysis(
        full_text, extracted, findings, context
    )
    context["ocr"] = ocr_status
    findings = resolve_findings(findings, extracted, debug=DEBUG_DETECTIONS)
    risk = calculate_risk(findings, context)

    total_scan_time = round(time.perf_counter() - scan_start, 3)
    ocr_status["total_scan_time"] = total_scan_time
    print(
        f"Scan summary: mode={ocr_status.get('mode')} "
        f"total={total_scan_time}s "
        f"tesseract={ocr_status.get('tesseract_time')}s "
        f"({ocr_status.get('tesseract_calls')} calls) "
        f"easyocr={ocr_status.get('easyocr_time')}s "
        f"({ocr_status.get('easyocr_calls')} calls) "
        f"confidence={ocr_status.get('tesseract_confidence')} "
        f"fallback={ocr_status.get('easyocr_fallback_triggered')}"
    )
    return extracted, findings, risk, context


def parse_selected_indices(values, finding_count=None):
    selected = []
    for value in values:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if index < 0 or (finding_count is not None and index >= finding_count):
            continue
        if index not in selected:
            selected.append(index)
    return selected


def _refresh_rendered_images(scan, selected_indices):
    if selected_indices:
        preview, export = redact_sensitive(
            scan["image"], scan["extracted"], scan["findings"], selected_indices
        )
    else:
        preview = highlight_sensitive(scan["image"], scan["extracted"], scan["findings"])
        export = scan["image"].copy()
    scan["preview_png"] = encode_png(preview)
    scan["export_png"] = encode_png(export)
    scan["selected_indices"] = list(selected_indices)
    scan["risk"] = calculate_risk(scan["findings"], scan["context"], selected_indices)


def _render_scan(scan_id, scan):
    height, width = (scan["image"].shape[:2] if scan.get("image") is not None else (1, 1))
    regions = match_findings_to_regions(scan.get("extracted"), scan.get("findings"))
    return render_template(
        "result.html",
        scan_id=scan_id,
        risk=scan["risk"],
        findings=scan["findings"],
        context=scan["context"],
        selected_indices=scan["selected_indices"],
        image_width=width,
        image_height=height,
        regions=regions,
    )


@app.route("/")
def home():
    enabled_rules = load_rules()
    return render_template("index.html", custom_rule_labels=[rule.get("label") for rule in enabled_rules])


@app.route("/upload", methods=["POST"])
def upload():
    uploaded = request.files.get("screenshot")
    if not uploaded:
        return "No file uploaded!", 400
    image_bytes = uploaded.read()
    if not image_bytes:
        return "The uploaded image is empty.", 400

    try:
        image = decode_image(image_bytes)
        extracted, findings, risk, context = analyze_image(
            image, request.form.get("ocr_mode", "lite")
        )
    except (RuntimeError, ValueError) as exc:
        return render_template("error.html", title="Analysis issue", message=str(exc)), 422

    scan = {
        "image": image,
        "extracted": extracted,
        "findings": findings,
        "risk": risk,
        "context": context,
    }
    scan_id = _store_scan(scan)
    _refresh_rendered_images(scan, [])
    return _render_scan(scan_id, scan)


@app.route("/redact", methods=["POST"])
def redact():
    scan_id = request.form.get("scan_id", "")
    scan = _get_scan(scan_id)
    if not scan:
        return render_template(
            "error.html", title="Scan expired",
            message="This private scan has expired. Please upload the screenshot again.",
        ), 410

    selected = parse_selected_indices(
        request.form.getlist("selected_indices"), len(scan["findings"])
    )
    action = request.form.get("action", "single")
    if action == "all":
        selected = list(range(len(scan["findings"])))
    elif action == "clear":
        selected = []
    else:
        clicked = parse_selected_indices(
            [request.form.get("finding_index")], len(scan["findings"])
        )
        if clicked:
            index = clicked[0]
            selected = [value for value in selected if value != index] if index in selected else selected + [index]

    with _SCAN_LOCK:
        _refresh_rendered_images(scan, selected)
    return _render_scan(scan_id, scan)


@app.route("/scan/<scan_id>/preview")
def scan_preview(scan_id):
    scan = _get_scan(scan_id)
    if not scan:
        abort(404)
    response = make_response(scan["preview_png"])
    response.headers["Content-Type"] = "image/png"
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.route("/download", methods=["POST"])
def download():
    scan_id = request.form.get("scan_id", "")
    scan = _get_scan(scan_id)
    if not scan:
        return "Generated image expired. Please run the scan again.", 410
    response = send_file(
        BytesIO(scan["export_png"]), mimetype="image/png", as_attachment=True,
        download_name=f"snapsecure-redacted-{scan_id[:8]}.png", max_age=0,
    )
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _rule_form_values():
    return {
        "label": request.form.get("label", ""),
        "aliases": request.form.get("aliases", ""),
        "examples": request.form.get("examples", ""),
        "pattern_type": request.form.get("pattern_type", "infer"),
        "sensitivity": request.form.get("sensitivity", "medium"),
        "enabled": request.form.get("enabled") == "on",
        "advanced_regex": request.form.get("advanced_regex", ""),
        "fixed_value": request.form.get("fixed_value", ""),
        "fixed_length": request.form.get("fixed_length", ""),
    }


@app.route("/custom-rules", methods=["GET", "POST"])
def custom_rules():
    message = error = None
    test_result = None
    draft = _rule_form_values() if request.method == "POST" else {}
    rules = load_rules(include_disabled=True)

    if request.method == "POST":
        action = request.form.get("action", "save")
        rule_id = request.form.get("rule_id", "")
        try:
            if action in {"toggle", "delete"}:
                updated = []
                for rule in rules:
                    if rule.get("id") == rule_id:
                        if action == "delete":
                            continue
                        rule = dict(rule)
                        rule["enabled"] = not rule.get("enabled", True)
                    updated.append(rule)
                save_rules(updated)
                message = "Custom rule updated."
            else:
                rule = build_rule(**draft)
                if action == "test":
                    test_result = test_rule(rule, request.form.get("sample_text", ""))
                    test_result["label"] = rule["label"]
                    test_result["regex"] = rule["regex"]
                else:
                    rules = [existing for existing in rules if existing.get("id") != rule["id"]]
                    rules.append(rule)
                    save_rules(rules)
                    message = f"{rule['label']} is ready for future scans."
                    draft = {}
        except ValueError as exc:
            error = str(exc)
        rules = load_rules(include_disabled=True)

    return render_template(
        "custom_rules.html", rules=rules, message=message, error=error,
        test_result=test_result, draft=draft,
    )


def _async_analyze_surveillance(scan_id, image):
    """Background worker executing lazy on-demand analysis upon user request."""
    try:
        extracted, findings, risk, context = analyze_image(image, "lite")
        scan = {
            "image": image,
            "extracted": extracted,
            "findings": findings,
            "risk": risk,
            "context": context,
            "created": time.time(),
            "touched": time.time(),
            "selected_indices": [],
        }
        _refresh_rendered_images(scan, [])
        with _SCAN_LOCK:
            _SCANS[scan_id] = scan
            _SCANS.move_to_end(scan_id)
        RAM_STORE.update_status(scan_id, "READY", results=scan)
    except Exception as exc:
        RAM_STORE.update_status(scan_id, "FAILED", error=str(exc))


@app.route("/surveillance/<scan_id>")
def surveillance(scan_id):
    scan = _get_scan(scan_id)
    if scan:
        return _render_scan(scan_id, scan)

    session = RAM_STORE.get_session(scan_id)
    if not session:
        return render_template(
            "error.html",
            title="Screenshot expired",
            message="This surveillance screenshot has expired or is no longer in memory.",
        ), 410

    status = session.get("status", "WAITING_FOR_USER")

    if status == "READY" and session.get("results"):
        scan = session["results"]
        with _SCAN_LOCK:
            _SCANS[scan_id] = scan
            _SCANS.move_to_end(scan_id)
        return _render_scan(scan_id, scan)

    if status == "FAILED":
        return render_template(
            "error.html",
            title="Analysis issue",
            message=session.get("error", "Unable to analyze screenshot."),
        ), 422

    if status == "WAITING_FOR_USER":
        pil_image = session["image"]
        rgb_array = np.array(pil_image.convert("RGB"))
        image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        RAM_STORE.update_status(scan_id, "PROCESSING")
        worker = threading.Thread(
            target=_async_analyze_surveillance,
            args=(scan_id, image),
            daemon=True,
            name=f"SurveillanceWorker-{scan_id[:8]}",
        )
        worker.start()

    return render_template("scanning.html", scan_id=scan_id)


@app.route("/surveillance/status/<scan_id>")
def surveillance_status(scan_id):
    if _get_scan(scan_id):
        return {"status": "READY", "error": None}

    session = RAM_STORE.get_session(scan_id)
    if not session:
        return {"status": "EXPIRED", "error": "Screenshot session expired"}, 410

    return {
        "status": session.get("status", "WAITING_FOR_USER"),
        "error": session.get("error"),
    }


@app.route("/stream_image/<scan_id>")
@app.route("/image_stream/<scan_id>")
def stream_image(scan_id):
    scan = _get_scan(scan_id)
    if scan and scan.get("preview_png"):
        img_bytes = scan["preview_png"]
    else:
        img_bytes = RAM_STORE.get_png_bytes(scan_id)

    if not img_bytes:
        abort(404)

    response = make_response(img_bytes)
    response.headers["Content-Type"] = "image/png"
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


if __name__ == "__main__":
    # SnapSecure is privacy-focused, so the shared version listens only on
    # this computer. It is not exposed to other devices on the network.
    app.run(host="127.0.0.1", port=5000, debug=False)

