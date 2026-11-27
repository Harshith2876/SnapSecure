"""
profile_run.py - run SnapSecure under the observe-only profiler (perf.py).
Put perf.py and this file in the repo root (next to app.py). No edits to app.py/modules/.

  Benchmark (repeatable, no browser; goes through the real /upload route):
      python profile_run.py shots/a.png shots/b.png --repeat 3
      python profile_run.py shots/a.png --repeat 5 --mode handwriting
      python profile_run.py shots/*.png --repeat 3 --cprofile     # + function-level hotspots
      python profile_run.py shots/*.png --repeat 3 --deep --hash  # + micro-op counts, identical-input check

  Live (upload through the normal UI; one summary per upload on the console):
      python profile_run.py
      python perf.py perf_log.jsonl        # aggregate afterwards

Scan #1 is the warm-up: it pays for importing/loading EasyOCR, spaCy and for training the
scikit-learn model. Steady-state numbers are scans #2 onwards (aggregate skips scan #1).
"""
import argparse
import functools
import io
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("images", nargs="*", help="benchmark mode: screenshots to scan")
parser.add_argument("--repeat", type=int, default=3, help="times to scan each image (default 3)")
parser.add_argument("--mode", default="lite", choices=["lite", "deep"], help="ocr_mode form field")
parser.add_argument("--deep", action="store_true", help="also count micro-ops (difflib, _normalized, ...)")
parser.add_argument("--hash", action="store_true", help="hash images given to OCR (detect identical inputs)")
parser.add_argument("--cprofile", action="store_true", help="benchmark mode: extra cProfile pass")
parser.add_argument("--port", type=int, default=5000)
ARGS = parser.parse_args()
BENCH = bool(ARGS.images)

os.environ["SNAPSECURE_PROFILE"] = "1"
if ARGS.deep:
    os.environ["SNAPSECURE_PROFILE_DEEP"] = "1"
if ARGS.hash:
    os.environ["SNAPSECURE_PROFILE_HASH"] = "1"
if BENCH:
    os.environ["SNAPSECURE_PROFILE_LOG"] = "perf_bench.jsonl"
    if os.path.exists("perf_bench.jsonl"):
        os.remove("perf_bench.jsonl")

import perf  # noqa: E402

SKIPPED = []


def hook(spec, label, kind="stage", **kw):
    """Install one hook; never let a renamed/missing function stop profiling."""
    try:
        perf.wrap_path(spec, label, kind, **kw)
    except (ImportError, AttributeError, TypeError) as exc:
        SKIPPED.append(f"{spec} ({type(exc).__name__})")


# ---- 1. cheap library-level hooks (import cost is negligible) -----------------------------
import cv2  # noqa: E402

for fn in ("imdecode", "imencode", "resize", "cvtColor", "bitwise_not", "fastNlMeansDenoising",
           "createCLAHE", "threshold", "adaptiveThreshold", "rectangle", "putText"):
    if hasattr(cv2, fn):
        perf.wrap(cv2, fn, f"cv2.{fn}", kind="op")

# Tesseract call anatomy: PIL conversion -> PNG temp-file write -> tesseract.exe process.
hook("PIL.Image:fromarray", "PIL.fromarray", "op")
hook("PIL.Image:Image.save", "PIL.save(temp png)", "op")
hook("pytesseract.pytesseract:run_tesseract", "tesseract.exec", "op")
hook("pytesseract.pytesseract:get_tesseract_version", "tesseract.version_probe", "op")
for _fn in ("image_to_data", "image_to_string", "image_to_boxes"):  # engine calls (any module)
    hook(f"pytesseract:{_fn}", "tesseract", "ocr", image_arg=0)

# ---- 2. pipeline stages ("module:function", stage key) -------------------------------------
def _image_note(args, kwargs, result, seconds):
    perf.note("image", f"{result.shape[1]}x{result.shape[0]}px", once=True)


def _variants_note(args, kwargs, result, seconds):
    for v in result:
        h, w = v["image"].shape[:2]
        perf.note_variant(v["name"], f"{w}x{h}")


def _merge_note(args, kwargs, result, seconds):
    perf.note("ocr_candidates", len(args[0]))
    perf.note("ocr_merged", len(result))


def _resolve_note(args, kwargs, result, seconds):
    perf.note("findings_raw", len(args[0]))
    perf.note("findings_final", len(result))


hook("modules.preprocessor:decode_image", "load", post=_image_note)
hook("modules.preprocessor:preprocess_image", "preprocess", post=_variants_note)
hook("modules.ocr:_tesseract_words", "", "variant_ctx", variant_arg=0)   # tags calls with variant
hook("modules.ocr:_easyocr_items", "", "variant_ctx", variant_arg=1)
hook("modules.ocr:extract_text", "ocr_other")                            # exclusive = glue only
hook("modules.ocr:merge_ocr_results", "ocr_merge", post=_merge_note)
hook("modules.detector:detect_sensitive_data", "rules")
hook("modules.custom_rules:detect_custom_rules", "rules")
hook("modules.layout_detector:detect_layout_sensitive_data", "layout")
hook("modules.contextAnalyzer:analyze_context", "layout")
hook("modules.hybrid_analyzer:enrich_with_hybrid_analysis", "hybrid")    # exclusive = dedupe glue
hook("modules.nlp_analyzer:analyze_nlp", "nlp")
hook("modules.ml_classifier:classify_sensitivity", "ml")
hook("modules.ml_classifier:classify_sensitive_lines", "ml")
hook("modules.finding_resolver:resolve_findings", "resolve", post=_resolve_note)
hook("modules.riskScore:calculate_risk", "risk")
hook("modules.masker:highlight_sensitive", "redact")
hook("modules.masker:redact_sensitive", "redact")
hook("modules.masker:encode_png", "redact")


# EasyOCR / spaCy / scikit-learn are heavy imports. Do NOT import them here (that would hide
# their warm-up cost); hook the app's own lazy loaders and instrument the objects they return.
_readers = set()


def _reader_post(args, kwargs, reader, seconds):
    if reader is None:
        return
    cls = type(reader)
    perf.wrap(cls, "readtext", "easyocr", "ocr", image_arg=1)
    for attr in ("detect", "recognize"):            # readtext = detect (CRAFT) + recognize
        if hasattr(cls, attr):
            perf.wrap(cls, attr, f"easyocr.{attr}", "op")
    if id(reader) not in _readers:                  # a new instance = a real (re)initialisation
        _readers.add(id(reader))
        perf.record_init("easyocr.Reader", seconds)


def _spacy_post(args, kwargs, result, seconds):
    nlp = result[0] if result else None
    if nlp is not None:
        owner = next(c for c in type(nlp).__mro__ if "__call__" in vars(c))
        perf.wrap(owner, "__call__", "spacy nlp(text)", "op")


def _sklearn_post(args, kwargs, model, seconds):
    if model is not None:
        perf.wrap(type(model), "predict_proba", "sklearn predict_proba", "op")


hook("modules.ocr:_get_easyocr_reader", "easyocr_setup", post=_reader_post)
hook("modules.nlp_analyzer:_load_spacy_model", "spacy.load", "init", post=_spacy_post)
hook("modules.ml_classifier:_train_classifier", "sklearn.train", "init", post=_sklearn_post)

# ---- 3. cheap internals: few calls each, but they show repeated work ------------------------
hook("modules.ocr:_configure_tesseract", "ocr._configure_tesseract", "op")
hook("modules.ocr:_remove_close_duplicates", "merge._remove_close_duplicates", "op")
hook("modules.ocr:_select_best_line_items", "merge._select_best_line_items", "op")
hook("modules.ocr:_assign_spatial_lines", "merge._assign_spatial_lines", "op")
hook("modules.layout_detector:group_ocr_lines", "regroup: layout.group_ocr_lines", "op")
hook("modules.detector:_group_ocr_lines", "regroup: detector._group_ocr_lines", "op")
hook("modules.contextAnalyzer:_group_ocr_lines", "regroup: context._group_ocr_lines", "op")
hook("modules.masker:match_findings_to_regions", "masker.match_findings_to_regions", "op")
hook("modules.masker:_group_by_line", "regroup: masker._group_by_line", "op")
hook("modules.masker:_best_region_for_finding", "masker._best_region_for_finding", "op")
hook("modules.finding_resolver:_are_duplicates", "resolver._are_duplicates", "op")
hook("modules.ml_classifier:_keyword_score", "ml._keyword_score", "op")
hook("modules.custom_rules:load_rules", "custom_rules.load_rules (file read)", "op")

# ---- 4. deep mode: micro-functions called thousands of times -------------------------------
if perf.DEEP:
    hook("modules.ocr:_normalized", "deep: ocr._normalized", "op")
    hook("modules.ocr:_bbox_overlap", "deep: ocr._bbox_overlap", "op")
    hook("difflib:SequenceMatcher.ratio", "deep: difflib.ratio", "op")

# ---- 5. import the app, then hook the app-level helpers, mark one request = one scan -------
import flask  # noqa: E402
import app as snap  # noqa: E402

hook("app:_full_ocr_text", "text_prep")
hook("app:_refresh_rendered_images", "redact")   # highlight + PNG encode + copies (children subtracted)
hook("app:_render_scan", "redact")               # Jinja render of result.html


def _label():
    try:
        return flask.request.files["screenshot"].filename
    except Exception:
        return ""


_view = snap.app.view_functions["upload"]


@functools.wraps(_view)
def _profiled_upload(*args, **kwargs):
    with perf.scan(_label()):
        return _view(*args, **kwargs)


snap.app.view_functions["upload"] = _profiled_upload


# ---------------------------------------------------------------------------------------------
def bench():
    client = snap.app.test_client()
    payloads = []
    for path in ARGS.images:
        with open(path, "rb") as fh:
            payloads.append((os.path.basename(path), fh.read()))
    for round_no in range(ARGS.repeat):
        for name, blob in payloads:
            resp = client.post(
                "/upload", content_type="multipart/form-data",
                data={"screenshot": (io.BytesIO(blob), name), "ocr_mode": ARGS.mode},
            )
            if resp.status_code != 200:
                sys.stderr.write(f"!! {name}: HTTP {resp.status_code} {resp.get_data(as_text=True)[:160]}\n")
    perf.aggregate("perf_bench.jsonl")
    if ARGS.cprofile:
        import cProfile
        import pstats
        name, blob = payloads[0]
        prof = cProfile.Profile()
        prof.enable()
        client.post("/upload", content_type="multipart/form-data",
                    data={"screenshot": (io.BytesIO(blob), name), "ocr_mode": ARGS.mode})
        prof.disable()
        print(f"\n=== cProfile of one warm scan of {name} (top 22 by own time; cProfile inflates "
              "pure-Python code, read as relative) ===")
        pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(22)


if __name__ == "__main__":
    if SKIPPED:
        sys.stderr.write("Hooks skipped (function not found): " + "; ".join(SKIPPED) + "\n")
    if BENCH:
        bench()
    else:
        sys.stderr.write(f"Profiling live uploads at http://127.0.0.1:{ARGS.port}  (Ctrl+C to stop)\n")
        # debug=False: the reloader would import the app (and build every model) twice.
        # threaded=False: concurrent requests would contaminate each other's timings.
        snap.app.run(host="127.0.0.1", port=ARGS.port, debug=False, threaded=False)
