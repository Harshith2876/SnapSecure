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
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
from flask import (
    Flask, Response, abort, jsonify, make_response, redirect, render_template,
    request, send_file, url_for,
)
from werkzeug.utils import secure_filename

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
from modules.ml_classifier import _train_classifier
from modules.nlp_analyzer import _load_gliner_model, _load_spacy_model
from modules.ocr import _get_rapidocr_engine, extract_text, scan_with_patch_optimization
from modules.live_privacy import (
    availability as live_availability, current_stream_sink, live_status,
    set_live_blackout, start_live_session, stop_live_session, update_live_settings,
)
from modules.preprocessor import decode_image, preprocess_image
from modules.riskScore import calculate_risk
from core.canary_trap import default_registry as _canary_registry


app = Flask(__name__)

DEBUG_DETECTIONS = False
SCAN_TTL_SECONDS = int(os.environ.get("SNAPSECURE_SCAN_TTL", "1800"))
MAX_ACTIVE_SCANS = int(os.environ.get("SNAPSECURE_MAX_SCANS", "20"))
_SCANS = OrderedDict()
_SCAN_LOCK = threading.RLock()

# --- Upload limits -----------------------------------------------------------
# Per-screenshot limit (unchanged from the original 15 MB single upload).
MAX_UPLOAD_FILE_BYTES = int(os.environ.get("SNAPSECURE_MAX_FILE_MB", "15")) * 1024 * 1024
# Screenshots per batch. Capped at MAX_ACTIVE_SCANS so a finished batch can
# never evict its own results from the bounded in-memory scan cache.
MAX_BATCH_FILES = max(1, min(
    int(os.environ.get("SNAPSECURE_MAX_BATCH_FILES", "10")), MAX_ACTIVE_SCANS
))
# Whole multipart request (all screenshots together).
# Always serve the current templates/static files (no stale compiled template
# after an edit). Cheap for this local, single-user app.
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = (
    int(os.environ.get("SNAPSECURE_MAX_REQUEST_MB", "60")) * 1024 * 1024
)
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}

# --- Batch processing ----------------------------------------------------------
# Worker threads, not processes: Tesseract runs as a separate process per call
# and OpenCV/NumPy release the GIL, so threads overlap the heavy work while
# every result stays in this process's private in-memory scan cache.
BATCH_WORKERS = max(1, int(os.environ.get(
    "SNAPSECURE_BATCH_WORKERS", str(min(4, max(2, os.cpu_count() or 2)))
)))
MAX_ACTIVE_BATCHES = int(os.environ.get("SNAPSECURE_MAX_BATCHES", "10"))
_BATCHES = OrderedDict()
_BATCH_LOCK = threading.RLock()
_BATCH_EXECUTOR = None
_EXECUTOR_LOCK = threading.Lock()
_MODELS_WARM = False
_WARM_LOCK = threading.Lock()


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


def _cleanup_batches():
    cutoff = time.time() - SCAN_TTL_SECONDS
    with _BATCH_LOCK:
        expired = [batch_id for batch_id, batch in _BATCHES.items() if batch["touched"] < cutoff]
        for batch_id in expired:
            _BATCHES.pop(batch_id, None)
        while len(_BATCHES) > MAX_ACTIVE_BATCHES:
            _BATCHES.popitem(last=False)


@app.before_request
def cleanup_expired_private_scans():
    # Removing the cache entry releases the original NumPy array and every
    # generated preview; no background upload directory cleanup is required.
    _cleanup_scans()
    _cleanup_batches()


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


def analyze_image(image, ocr_mode="lite", progress=None):
    """Run the complete pipeline for ONE image.

    Every value here is local to this call, so concurrent calls from batch
    worker threads never share OCR output, findings, context or risk.
    ``progress`` is an optional callback receiving a stage name.
    """
    report = progress or (lambda stage: None)
    scan_start = time.perf_counter()
    report("preprocessing")
    report("ocr")
    extracted, ocr_status = scan_with_patch_optimization(
        image, return_status=True, debug=DEBUG_DETECTIONS
    )
    # The requested scan mode ("lite"/"deep") is user-facing metadata and must
    # be preserved separately from the internal OCR engine. Set it here so it is
    # correct regardless of what the engine reports as its own mode.
    if isinstance(ocr_status, dict):
        ocr_status.setdefault("engine_mode", ocr_status.get("mode", "rapidocr_full"))
        ocr_status["mode"] = ocr_mode
    full_text = _full_ocr_text(extracted)

    report("detecting")
    findings = detect_sensitive_data(full_text, extracted, image=image)
    findings.extend(detect_layout_sensitive_data(extracted))
    findings.extend(detect_custom_rules(full_text, extracted))

    context = analyze_context(full_text, extracted, findings)
    findings.extend(context.get("derived_findings", []))
    findings, context = enrich_with_hybrid_analysis(
        full_text, extracted, findings, context
    )
    context["ocr"] = ocr_status
    report("resolving")
    findings = resolve_findings(findings, extracted, debug=DEBUG_DETECTIONS)
    report("scoring")
    risk = calculate_risk(findings, context)

    total_scan_time = round(time.perf_counter() - scan_start, 3)
    ocr_status["total_scan_time"] = total_scan_time
    print(
        f"Scan summary: mode={ocr_status.get('mode')} "
        f"total={total_scan_time}s "
        f"ocr={ocr_status.get('total_ocr_time')}s "
        f"tokens={ocr_status.get('merged_count')}"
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


def _render_scan(scan_id, scan, embed=False):
    """Render the review page. ``embed`` drops page chrome for the batch viewer."""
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
        batch_id=scan.get("batch_id"),
        embed=embed,
    )


# --- Batch (multi-screenshot) processing ---------------------------------------

def _get_batch_executor():
    global _BATCH_EXECUTOR
    with _EXECUTOR_LOCK:
        if _BATCH_EXECUTOR is None:
            _BATCH_EXECUTOR = ThreadPoolExecutor(
                max_workers=BATCH_WORKERS, thread_name_prefix="SnapSecureBatch"
            )
        return _BATCH_EXECUTOR


def _ensure_models_warm():
    """Load shared lazy models once before workers use them in parallel.

    ``lru_cache`` does not stop two threads from building the same model at
    the same time; loading here under a lock avoids duplicate spaCy loads and
    classifier training when a batch starts. The OCR engine keeps its own
    lock and is loaded here so the first batch frame does not pay for it.
    """
    global _MODELS_WARM
    if _MODELS_WARM:
        return
    with _WARM_LOCK:
        if _MODELS_WARM:
            return
        for loader in (_get_rapidocr_engine, _load_gliner_model, _load_spacy_model, _train_classifier):
            try:
                loader()
            except Exception as exc:  # Each analyzer already has a fallback.
                print(f"Batch warm-up: {loader.__name__} unavailable ({type(exc).__name__})")
        _MODELS_WARM = True


def _display_name(filename, index):
    """Short, sanitized label for the UI; never used as a filesystem path."""
    safe = secure_filename(filename or "") or f"screenshot-{index + 1}"
    return safe[:80]


def _has_allowed_extension(filename):
    return "." in (filename or "") and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def _public_error(exc):
    """Error text safe for the browser: no stack traces, paths or OCR text."""
    if isinstance(exc, ValueError):
        return str(exc) or "The screenshot could not be processed."
    if isinstance(exc, RuntimeError) and str(exc).startswith("No OCR engine"):
        return "No text could be extracted from this screenshot."
    return "Analysis failed for this screenshot."


def _update_job(job, **fields):
    with _BATCH_LOCK:
        job.update(fields)


def _scan_summary(scan):
    counts = OrderedDict()
    for finding in scan["findings"]:
        counts[finding["type"]] = counts.get(finding["type"], 0) + 1
    risk = scan["risk"]
    ocr = scan["context"].get("ocr", {}) or {}
    return {
        "risk_level": risk.get("risk_level"),
        "risk_color": risk.get("color"),
        "original_score": risk.get("original_score"),
        "current_score": risk.get("current_score"),
        "finding_count": len(scan["findings"]),
        # Types and counts only: finding values stay out of the status JSON.
        "finding_types": [{"type": key, "count": value} for key, value in counts.items()],
        "ocr_label": ocr.get("label"),
        "ocr_mode": ocr.get("mode"),
        "ocr_engine": ocr.get("engine_mode"),
        "tesseract_confidence": ocr.get("tesseract_confidence"),
        "easyocr_fallback": ocr.get("easyocr_fallback_triggered"),
        "total_scan_time": ocr.get("total_scan_time"),
    }


def _run_batch_job(batch_id, job, image_bytes, ocr_mode):
    """Worker: one screenshot through the complete existing pipeline.

    All pipeline state (image, variants, OCR, findings, risk, rendered PNGs)
    is created inside this call and stored under a fresh scan UUID. A failure
    is recorded on this job only.
    """
    started = time.perf_counter()
    _update_job(job, status="processing", stage="decoding", started_at=time.time())
    try:
        # Models are warmed once in _start_batch before any worker is submitted,
        # so workers never contend on the warm-up lock or saturate the pool.
        image = decode_image(image_bytes)
        extracted, findings, risk, context = analyze_image(
            image, ocr_mode, progress=lambda stage: _update_job(job, stage=stage)
        )
        _update_job(job, stage="rendering")
        scan = {
            "image": image,
            "extracted": extracted,
            "findings": findings,
            "risk": risk,
            "context": context,
            "batch_id": batch_id,
        }
        # Render before publishing so the scan is never visible half-built.
        _refresh_rendered_images(scan, [])
        scan_id = _store_scan(scan)
        _update_job(
            job, status="completed", stage="completed", scan_id=scan_id,
            summary=_scan_summary(scan), elapsed=round(time.perf_counter() - started, 3),
            finished_at=time.time(),
        )
    except Exception as exc:
        # Log only the exception type: messages can contain OCR fragments.
        print(f"Batch job failed: batch={batch_id[:8]} job={job['index'] + 1} error={type(exc).__name__}")
        _update_job(
            job, status="failed", stage="failed", error=_public_error(exc),
            elapsed=round(time.perf_counter() - started, 3), finished_at=time.time(),
        )


def _start_batch(files, ocr_mode):
    batch_id = str(uuid.uuid4())
    now = time.time()
    batch = {"ocr_mode": ocr_mode, "jobs": [], "created": now, "touched": now}
    pending = []
    for index, uploaded in enumerate(files):
        job = {
            "job_id": str(uuid.uuid4()), "index": index,
            "name": _display_name(uploaded.filename, index),
            "status": "queued", "stage": "queued", "error": None,
            "scan_id": None, "summary": None, "elapsed": None,
        }
        batch["jobs"].append(job)
        # Validation failures are isolated to this screenshot's job.
        if not _has_allowed_extension(uploaded.filename):
            job.update(status="failed", stage="failed", error="Unsupported file type.")
            continue
        image_bytes = uploaded.read(MAX_UPLOAD_FILE_BYTES + 1)
        if not image_bytes:
            job.update(status="failed", stage="failed", error="The uploaded image is empty.")
        elif len(image_bytes) > MAX_UPLOAD_FILE_BYTES:
            job.update(status="failed", stage="failed", error="The screenshot exceeds the file size limit.")
        else:
            pending.append((job, image_bytes))

    with _BATCH_LOCK:
        _BATCHES[batch_id] = batch
        _BATCHES.move_to_end(batch_id)
    _cleanup_batches()

    # Warm shared models once, up front, while still on the request thread. This
    # keeps the heavy first-load out of the worker threads (which otherwise
    # serialize on the warm-up lock and stall the concurrency barrier) and out of
    # the client's status-poll window.
    if pending:
        _ensure_models_warm()

    executor = _get_batch_executor()
    for job, image_bytes in pending:
        executor.submit(_run_batch_job, batch_id, job, image_bytes, ocr_mode)
    return batch_id


def _get_batch(batch_id):
    try:
        uuid.UUID(batch_id)
    except (ValueError, TypeError, AttributeError):
        return None
    with _BATCH_LOCK:
        batch = _BATCHES.get(batch_id)
        if batch:
            batch["touched"] = time.time()
        return batch


def _public_job(job):
    return {
        key: job.get(key)
        for key in ("job_id", "index", "name", "status", "stage", "error", "scan_id", "summary", "elapsed")
    }


def _no_store(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.after_request
def restrict_framing(response):
    # The batch reviewer frames /scan/<id>?embed=1 from the same origin only.
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return response


@app.route("/")
def home():
    enabled_rules = load_rules()
    return render_template(
        "index.html",
        custom_rule_labels=[rule.get("label") for rule in enabled_rules],
        max_batch_files=MAX_BATCH_FILES,
    )


@app.route("/upload", methods=["POST"])
def upload():
    files = [item for item in request.files.getlist("screenshot") if item and item.filename]
    if len(files) > MAX_BATCH_FILES:
        return render_template(
            "error.html", title="Too many screenshots",
            message=f"Select up to {MAX_BATCH_FILES} screenshots per batch.",
        ), 400
    if len(files) > 1:
        batch_id = _start_batch(files, request.form.get("ocr_mode", "lite"))
        return redirect(url_for("batch_view", batch_id=batch_id), code=303)

    # Single screenshot: original synchronous flow.
    uploaded = request.files.get("screenshot")
    if not uploaded:
        return "No file uploaded!", 400
    image_bytes = uploaded.read(MAX_UPLOAD_FILE_BYTES + 1)
    if not image_bytes:
        return "The uploaded image is empty.", 400
    if len(image_bytes) > MAX_UPLOAD_FILE_BYTES:
        return "The uploaded image exceeds the file size limit.", 413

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
    return _render_scan(scan_id, scan, embed=request.form.get("embed") == "1")


@app.route("/batch/<batch_id>")
def batch_view(batch_id):
    batch = _get_batch(batch_id)
    if not batch:
        return render_template(
            "error.html", title="Batch expired",
            message="This batch has expired. Please upload the screenshots again.",
        ), 410
    with _BATCH_LOCK:
        jobs = [_public_job(job) for job in batch["jobs"]]
    return _no_store(make_response(render_template(
        "batch.html", batch_id=batch_id, jobs=jobs, ocr_mode=batch["ocr_mode"],
    )))


@app.route("/batch/<batch_id>/status")
def batch_status(batch_id):
    batch = _get_batch(batch_id)
    if not batch:
        return _no_store(jsonify({"error": "Batch expired"})), 410
    with _BATCH_LOCK:
        jobs = [_public_job(job) for job in batch["jobs"]]
    done = all(job["status"] in {"completed", "failed"} for job in jobs)
    return _no_store(jsonify({
        "batch_id": batch_id,
        "ocr_mode": batch["ocr_mode"],
        "total": len(jobs),
        "completed": sum(job["status"] == "completed" for job in jobs),
        "failed": sum(job["status"] == "failed" for job in jobs),
        "done": done,
        "jobs": jobs,
    }))


@app.route("/scan/<scan_id>")
def scan_review(scan_id):
    scan = _get_scan(scan_id)
    if not scan:
        return render_template(
            "error.html", title="Scan expired",
            message="This private scan has expired. Please upload the screenshot again.",
        ), 410
    # embed=1: the batch reviewer shows this page inside its viewer frame.
    return _render_scan(scan_id, scan, embed=request.args.get("embed") == "1")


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


# --- Invisible Protection -----------------------------------------------------------
# Encryption (adding noise + sealing recovery data) happens on the results page
# via /scan/<id>/protect. This page is the separate recovery (restore) side.

@app.route("/protect")
def protect_home():
    return _no_store(make_response(render_template("protect.html", max_mb=MAX_UPLOAD_FILE_BYTES // (1024 * 1024))))


def _uploaded_bytes(field):
    uploaded = request.files.get(field)
    if not uploaded or not uploaded.filename:
        return None, "Choose an image first."
    data = uploaded.read(MAX_UPLOAD_FILE_BYTES + 1)
    if not data:
        return None, "The uploaded file is empty."
    if len(data) > MAX_UPLOAD_FILE_BYTES:
        return None, "The image exceeds the file size limit."
    return data, None


@app.route("/scan/<scan_id>/protect", methods=["POST"])
def scan_protect(scan_id):
    """Add invisible noise to the sensitive regions already found for this scan.

    Runs only on this explicit request. It reuses the scan's pixels and its
    existing findings, so there is no second detection pass and no OCR engine
    is loaded; the original pixels are sealed for passphrase recovery.
    """
    from modules import invisible_protection as ip
    from modules.stego_manifest import ManifestError, generate_passphrase
    scan = _get_scan(scan_id)
    if not scan or scan.get("image") is None:
        return _no_store(jsonify({"ok": False, "error": "This private scan has expired. Please upload the screenshot again."})), 410
    if not scan.get("findings"):
        return _no_store(jsonify({"ok": False, "error": "No sensitive information was detected, so there is nothing to protect."})), 400
    passphrase = (request.form.get("passphrase") or "").strip()
    generated = not passphrase
    if generated:
        passphrase = generate_passphrase()
    # The scan image is BGR (OpenCV); the protector works in RGB.
    rgb = np.ascontiguousarray(scan["image"][:, :, ::-1])
    try:
        job_id, _result = ip.run_protect(
            rgb, passphrase,
            extracted=scan.get("extracted"), findings=scan.get("findings"),
        )
    except ManifestError as exc:
        return _no_store(jsonify({"ok": False, "error": str(exc)})), 400
    except Exception as exc:          # never echo internals (could contain OCR text)
        print(f"[InvisibleProtection] protect failed: {type(exc).__name__}")
        return _no_store(jsonify({"ok": False, "error": "Protection failed for this image."})), 500
    job = ip.get_job(job_id)
    # The generated passphrase is returned exactly once, to this uploader only.
    return _no_store(jsonify({
        "ok": True, "job_id": job_id,
        "passphrase": passphrase if generated else None,
        **ip.public_status(job),
    }))


@app.route("/protect/image/<job_id>/<kind>")
def protect_image_file(job_id, kind):
    from modules import invisible_protection as ip
    job = ip.get_job(job_id)
    if kind not in ("original", "protected") or not job or not job.get("result"):
        abort(404)
    png = job["result"].get(f"{kind}_png")
    if not png:
        abort(404)
    download = request.args.get("download") == "1"
    response = send_file(BytesIO(png), mimetype="image/png", as_attachment=download,
                         download_name=f"snapsecure-{kind}.png")
    return _no_store(response)


@app.route("/protect/restore", methods=["POST"])
def protect_restore():
    from modules import invisible_protection as ip
    from modules.stego_manifest import ManifestError
    data, error = _uploaded_bytes("protected")
    if error:
        return _no_store(jsonify({"ok": False, "error": error})), 400
    try:
        result = ip.restore_image(data, request.form.get("passphrase") or "")
    except ManifestError as exc:
        return _no_store(jsonify({"ok": False, "error": str(exc)})), 422
    except Exception as exc:
        print(f"[InvisibleProtection] restore failed: {type(exc).__name__}")
        return _no_store(jsonify({"ok": False, "error": "This image could not be restored."})), 422
    token = ip.store_restored(result)
    info = {k: v for k, v in result.items() if k != "restored_png"}
    return _no_store(jsonify({"ok": True, "token": token, **info}))


@app.route("/protect/restored/<token>")
def protect_restored_file(token):
    from modules import invisible_protection as ip
    png = ip.get_restored(token)
    if not png:
        abort(404)
    response = send_file(BytesIO(png), mimetype="image/png", as_attachment=request.args.get("download") == "1",
                         download_name="snapsecure-restored.png")
    return _no_store(response)


@app.route("/live")
def live_home():
    # No-store so the browser never shows a cached older version of this page.
    return _no_store(make_response(
        render_template("live.html", availability=live_availability())
    ))


@app.route("/live/start", methods=["POST"])
def live_start():
    # Live mode drives a local virtual camera; it is never triggered by page
    # content, only by this explicit user action.
    payload = request.get_json(silent=True) or {}
    result = start_live_session(payload)
    return _no_store(jsonify(result)), (200 if result.get("ok") else 503)


@app.route("/live/stop", methods=["POST"])
def live_stop():
    return _no_store(jsonify(stop_live_session()))


@app.route("/live/blackout", methods=["POST"])
def live_blackout():
    # Presenter control: {"on": true|false}, or no body to toggle. Hides the
    # whole shared view; sensitive-data masking keeps running underneath.
    payload = request.get_json(silent=True) or {}
    on = payload.get("on")
    result = set_live_blackout(None if on is None else bool(on))
    return _no_store(jsonify(result)), (200 if result.get("ok") else 409)


@app.route("/live/settings", methods=["POST"])
def live_settings():
    result = update_live_settings(request.get_json(silent=True) or {})
    return _no_store(jsonify(result)), (200 if result.get("ok") else 409)


@app.route("/live/status")
def live_status_route():
    return _no_store(jsonify(live_status()))


@app.route("/live/view")
def live_view():
    # A standalone page the user shares via Google Meet: Present now -> Chrome Tab.
    # It renders the live masked stream full-bleed; title is the share target name.
    return _no_store(make_response(render_template("live_view.html")))


@app.route("/live/stream")
def live_stream():
    """MJPEG stream of the masked desktop for the shared Chrome tab."""
    keepalive_s = 2.0  # resend the last frame on a static screen so the tab never shows a stale part

    def part(jpeg):
        # Content-Length lets the browser show each frame as soon as it arrives,
        # instead of waiting for the next boundary (frames are only sent on change).
        return (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

    def generate():
        last_seq = -1
        no_session = 0.0
        while True:
            sink = current_stream_sink()
            if sink is None:
                # Not running: end the request quickly instead of spinning; the
                # view page reconnects when Live Privacy starts.
                if no_session >= 2.0:
                    return
                time.sleep(0.25)
                no_session += 0.25
                continue
            no_session = 0.0
            # Blocks until a new masked frame exists (no polling while static).
            jpeg, seq = sink.wait_for(last_seq, timeout=keepalive_s)
            if getattr(sink, "closed", False):
                return
            if jpeg is None:
                continue
            last_seq = seq
            yield part(jpeg)

    response = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["X-Accel-Buffering"] = "no"
    return response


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
    if request.args.get("from_notification") == "1":
        try:
            from src.surveillance.camera_trigger import capture_and_check_surfer
            capture_and_check_surfer(event_type="watchdog_notification_click", async_exec=True)
        except Exception:
            pass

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


@app.route("/result")
def result_view():
    scan_id = request.args.get("scan_id")
    if scan_id:
        return redirect(url_for("scan_review", scan_id=scan_id))
    return redirect(url_for("home"))


@app.route("/api/surveillance/collab_status")
def api_collab_status():
    try:
        from src.surveillance.camera_trigger import is_collab_mode
        return jsonify({"collab_mode": is_collab_mode(), "status": "success"})
    except Exception as exc:
        return jsonify({"collab_mode": False, "error": str(exc)})


@app.route("/api/surveillance/toggle_collab", methods=["GET", "POST"])
def api_toggle_collab():
    try:
        from src.surveillance.camera_trigger import toggle_collab_mode
        new_state = toggle_collab_mode()
        return jsonify({"collab_mode": new_state, "status": "success"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/surveillance/set_collab", methods=["POST"])
def api_set_collab():
    try:
        from src.surveillance.camera_trigger import set_collab_mode, is_collab_mode
        data = request.get_json(silent=True) or request.form
        if data and "collab_mode" in data:
            val = str(data["collab_mode"]).lower() in ("true", "1", "yes")
            set_collab_mode(val)
        return jsonify({"collab_mode": is_collab_mode(), "status": "success"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/surveillance/camera_event", methods=["GET", "POST"])
def api_camera_event():
    try:
        from src.surveillance.camera_trigger import capture_and_check_surfer
        data = request.get_json(silent=True) or request.form
        event_type = "manual"
        if data and "event_type" in data:
            event_type = data["event_type"]
        elif request.args.get("event_type"):
            event_type = request.args.get("event_type")
        res = capture_and_check_surfer(event_type=event_type)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/api/surveillance/check_bystander", methods=["GET", "POST"])
def api_check_bystander():
    try:
        from src.surveillance.camera_trigger import capture_and_check_surfer, get_surveillance_state
        capture_and_check_surfer(event_type="manual", async_exec=True)
        return jsonify({"status": "triggered", **get_surveillance_state()})
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/api/surveillance/webcam_status")
def api_webcam_status():
    try:
        from src.surveillance.camera_trigger import get_surveillance_state
        return jsonify(get_surveillance_state())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/surveillance/incident_log")
def api_incident_log():
    try:
        from src.surveillance.camera_trigger import get_incident_log
        return jsonify({"incidents": get_incident_log(), "status": "success"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# --- Canary clipboard trap (honeytoken exfiltration detection) -----------------------
# The clipboard honeypot engine (core/clipboard.py) plants unique canaries and
# registers them in the same in-process registry these routes read. A scraper
# that harvests a planted canary and submits it here trips the trap.

_TRAP_LOOPBACK = {"127.0.0.1", "::1"}


def _trap_payload():
    return request.get_json(silent=True) or request.form.to_dict() or {}


@app.route("/internal/trap/register", methods=["POST"])
def trap_register():
    if (request.remote_addr or "") not in _TRAP_LOOPBACK:
        abort(403)
    data = _trap_payload()
    token = (data.get("token") or "").strip()
    user_id = (data.get("user_id") or "").strip()
    if not token or not user_id:
        return _no_store(jsonify({"ok": False, "error": "token and user_id are required"})), 400
    _canary_registry.register(token, user_id)
    return _no_store(jsonify({"ok": True})), 200


@app.route("/internal/trap/submit", methods=["POST"])
def trap_submit():
    # Not loopback-restricted: the point is to catch exfiltration wherever it
    # lands. The app binds to 127.0.0.1, so in practice it is local anyway.
    data = _trap_payload()
    token = (data.get("token") or "").strip()
    incident = _canary_registry.submit(
        token, source_ip=request.remote_addr or "",
        user_agent=request.headers.get("User-Agent", ""),
    )
    if incident is None:
        abort(404)                 # unknown token: look like nothing is here
    return _no_store(jsonify({"status": "ok"})), 200     # bland 200 for the scraper


@app.route("/internal/trap/incidents")
def trap_incidents():
    if (request.remote_addr or "") not in _TRAP_LOOPBACK:
        abort(403)
    return _no_store(jsonify({"incidents": _canary_registry.incidents()}))


if __name__ == "__main__":
    # SnapSecure is privacy-focused, so the shared version listens only on
    # this computer. It is not exposed to other devices on the network.
    app.run(host="127.0.0.1", port=5000, debug=False)

