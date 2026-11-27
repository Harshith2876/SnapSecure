"""
perf.py - observe-only profiler for the SnapSecure pipeline.

Nothing here changes what the pipeline computes: every wrapper calls the original
function with the original arguments and returns its result untouched.

Env switches
  SNAPSECURE_PROFILE=1        enable (profile_run.py sets this for you)
  SNAPSECURE_PROFILE_HASH=1   hash the image handed to each OCR call, to detect identical
                              inputs (hashing is done OUTSIDE the timed region)
  SNAPSECURE_PROFILE_DEEP=1   also hook micro-functions that run thousands of times
                              (adds a little overhead - use for a second diagnostic pass)
  SNAPSECURE_PROFILE_LOG=path JSONL log, one line per scan (default perf_log.jsonl)

Aggregate a log:   python perf.py perf_log.jsonl [scans_to_skip_as_warmup=1]
"""
import atexit
import contextvars
import functools
import hashlib
import importlib
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager

ENABLED = os.environ.get("SNAPSECURE_PROFILE", "0") == "1"
HASH_IMAGES = os.environ.get("SNAPSECURE_PROFILE_HASH", "0") == "1"
DEEP = os.environ.get("SNAPSECURE_PROFILE_DEEP", "0") == "1"
LOG_PATH = os.environ.get("SNAPSECURE_PROFILE_LOG", "perf_log.jsonl")

# (key, label). Keys are what you pass as `label` to wrap()/stage(). Times are EXCLUSIVE:
# a stage's children are subtracted, so the rows add up to (Total - Unaccounted).
STAGES = [
    ("load", "Load/decode"),
    ("preprocess", "Preprocessing"),
    ("easyocr_setup", "EasyOCR reader lookup"),
    ("tesseract", "Tesseract"),
    ("easyocr", "EasyOCR"),
    ("ocr_other", "OCR glue (parse/loops)"),
    ("ocr_merge", "OCR merge/dedup"),
    ("text_prep", "Text assembly"),
    ("rules", "Rules/regex (+custom)"),
    ("layout", "Layout/context"),
    ("nlp", "NLP (spaCy)"),
    ("ml", "ML classification"),
    ("hybrid", "Hybrid glue"),
    ("resolve", "Finding resolution"),
    ("risk", "Risk score"),
    ("redact", "Redaction/rendering"),
]

_current = contextvars.ContextVar("snapsecure_scan", default=None)
_lock = threading.Lock()
_init_stats = defaultdict(lambda: [0, 0.0])  # label -> [count, seconds], process-wide
_scan_count = 0


class ScanProfile:
    def __init__(self, label, idx):
        self.label, self.idx = label, idx
        self.t0 = time.perf_counter()
        self.total = 0.0
        self.excl = defaultdict(float)     # exclusive seconds per stage
        self.calls = defaultdict(int)
        self.ocr = []                      # one dict per OCR-engine call
        self.variants = []                 # names, in generation order (duplicates preserved)
        self.variant_info = {}             # name -> "WxH"
        self.current_variant = None
        self.inits = []                    # (label, seconds): resource inits DURING this scan
        self.ops = defaultdict(lambda: [0, 0.0])   # micro/low-level ops: [calls, seconds]
        self.notes = {}
        self._stack = []

    # ------------------------------------------------------------------ analysis
    def duplicates(self):
        seen = Counter()
        for c in self.ocr:
            ident = c["variant"] or c["digest"]
            if ident:
                seen[(c["engine"], ident, str(c["config"]))] += 1
        return [f"{e}/{i}" + (f" [{cfg}]" if cfg != "None" else "") + f" x{n}"
                for (e, i, cfg), n in seen.items() if n > 1]

    def as_dict(self):
        return {
            "scan": self.idx, "label": self.label, "total": round(self.total, 4),
            "stages": {k: round(v, 4) for k, v in self.excl.items()},
            "stage_calls": dict(self.calls),
            "ocr_calls": dict(Counter(c["engine"] for c in self.ocr)),
            "ocr": [[c["engine"], c["variant"], c["digest"], c["config"],
                     round(c["seconds"], 4), c["n"]] for c in self.ocr],
            "variants": self.variants, "variant_info": self.variant_info,
            "duplicates": self.duplicates(),
            "inits_during_scan": [[k, round(s, 4)] for k, s in self.inits],
            "ops": {k: [n, round(s, 4)] for k, (n, s) in self.ops.items()},
            "notes": self.notes,
        }

    # -------------------------------------------------------------------- report
    def _ocr_line(self, engine, title):
        calls = [c for c in self.ocr if c["engine"] == engine]
        if not calls:
            return None
        parts = []
        for c in calls:
            m = re.search(r"psm (\d+)", str(c["config"] or ""))
            tag = f"(psm{m.group(1)})" if m else ""
            parts.append(f"{c['variant'] or 'image'}{tag} {c['seconds']:.2f}s"
                         + (f"/{c['n']}" if c["n"] is not None else ""))
        return f"  {title}: " + ", ".join(parts)

    def report(self):
        calls = Counter(c["engine"] for c in self.ocr)
        known = {k for k, _ in STAGES}
        rows = STAGES + [(k, k) for k in self.excl if k not in known]
        head = f"Performance Summary  [scan #{self.idx}{' - warm-up' if self.idx == 1 else ''}] {self.label}"
        if "image" in self.notes:
            head += f"  ({self.notes['image']})"
        out = [head]
        accounted = 0.0
        for key, name in rows:
            if key in self.calls:
                accounted += self.excl[key]
                extra = f"  ({self.calls[key]} calls)" if self.calls[key] > 1 else ""
                out.append(f"  - {name + ':':<26}{self.excl[key]:6.2f}s{extra}")
            else:
                out.append(f"  - {name + ':':<26}    --")
        out.append(f"  - {'Unaccounted:':<26}{self.total - accounted:6.2f}s")
        out.append(f"  - {'Total:':<26}{self.total:6.2f}s")
        out.append(f"OCR calls: Tesseract {calls['tesseract']}, EasyOCR {calls['easyocr']}"
                   "   (name(psm) seconds/boxes)")
        for engine, title in (("tesseract", "Tesseract"), ("easyocr", "EasyOCR  ")):
            line = self._ocr_line(engine, title)
            if line:
                out.append(line)
        if self.variants:
            vc = Counter(self.variants)
            out.append(f"Preprocessing variants ({len(self.variants)}): " + ", ".join(
                f"{k}{' ' + self.variant_info[k] if k in self.variant_info else ''}"
                + (f" x{n}" if n > 1 else "") for k, n in vc.items()))
        else:
            out.append("Preprocessing variants: not reported (hook missing)")
        extras = {k: v for k, v in self.notes.items() if k != "image"}
        if extras:
            out.append("Counts: " + ", ".join(f"{k}={v}" for k, v in extras.items()))
        dups = self.duplicates()
        out.append("Repeated OCR inputs: " + ("; ".join(dups) if dups else "none"))
        out.append("Resource inits during scan: " +
                   (", ".join(f"{k} {s:.2f}s" for k, s in self.inits) if self.inits else "none"))
        hot = sorted(self.ops.items(), key=lambda kv: -kv[1][1])[:6]
        if hot:
            out.append("Top ops: " + ", ".join(f"{k} {s:.2f}s x{n}" for k, (n, s) in hot))
        sys.stderr.write("\n".join(out) + "\n")


# ---------------------------------------------------------------------- public API
@contextmanager
def scan(label=""):
    """Wrap one end-to-end request. Prints the summary and appends a JSONL line on exit."""
    global _scan_count
    if not ENABLED:
        yield None
        return
    with _lock:
        _scan_count += 1
        idx = _scan_count
    p = ScanProfile(label, idx)
    token = _current.set(p)
    try:
        yield p
    finally:
        p.total = time.perf_counter() - p.t0
        _current.reset(token)
        p.report()
        try:
            with _lock, open(LOG_PATH, "a") as f:
                f.write(json.dumps(p.as_dict()) + "\n")
        except OSError:
            pass


@contextmanager
def stage(name):
    """Time a block. Nested stages are handled: reported time is exclusive of children."""
    p = _current.get()
    if p is None:
        yield
        return
    frame = [time.perf_counter(), 0.0]  # start, seconds spent in child stages
    p._stack.append(frame)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - frame[0]
        p._stack.pop()
        if p._stack:
            p._stack[-1][1] += elapsed
        p.excl[name] += elapsed - frame[1]
        p.calls[name] += 1


def note(key, value, once=False):
    p = _current.get()
    if p is not None and not (once and key in p.notes):
        p.notes[key] = value


def note_variant(name, info=None):
    p = _current.get()
    if p is not None:
        p.variants.append(name)
        if info:
            p.variant_info[name] = info


def record_init(label, seconds):
    with _lock:
        _init_stats[label][0] += 1
        _init_stats[label][1] += seconds
    p = _current.get()
    if p is not None:
        p.inits.append((label, seconds))


def wrap(owner, attr, label, kind="stage", image_arg=0, post=None, variant_arg=None):
    """
    Replace owner.attr with a timing wrapper (owner = module or class). kind:
      stage       time the call as pipeline stage `label` (exclusive of nested stages)
      ocr         stage + record one OCR call (label 'tesseract' | 'easyocr');
                  image_arg = positional index of the image argument (1 for bound methods)
      op          low-level op: call count + seconds, outside stage accounting
      init        count/time a resource construction. If the callable is an lru_cache
                  function, only real (cache-miss) calls are counted.
      variant_ctx no timing; tags OCR calls made inside with variant name taken from
                  args[variant_arg]["name"]
    post(args, kwargs, result, seconds) runs after a successful call (errors are swallowed).
    Also rebinds `from x import attr` copies already made in other loaded modules.
    """
    if not ENABLED:
        return
    original = getattr(owner, attr)
    if getattr(original, "_perf_wrapped", False):
        return
    wrapped = _make(original, label, kind, image_arg, post, variant_arg)
    wrapped._perf_wrapped = True
    setattr(owner, attr, wrapped)
    if type(owner).__name__ == "module":
        for m in list(sys.modules.values()):
            d = getattr(m, "__dict__", None)
            if d is not None and d.get(attr) is original:
                d[attr] = wrapped


def wrap_path(spec, label, kind="stage", **kw):
    """wrap_path('modules.detector:detect_sensitive_data', 'rules')  or  'pkg.mod:Class.method'"""
    mod_name, _, qual = spec.partition(":")
    obj = importlib.import_module(mod_name)
    parts = qual.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    wrap(obj, parts[-1], label, kind, **kw)


def print_process_inits():
    if _init_stats:
        sys.stderr.write("Process-wide resource inits: " +
                         ", ".join(f"{k} x{c} ({s:.2f}s)" for k, (c, s) in _init_stats.items()) + "\n")


# ------------------------------------------------------------------------ internals
def _digest(img):
    if not HASH_IMAGES:
        return None
    try:
        if hasattr(img, "tobytes"):
            shape = getattr(img, "shape", None) or getattr(img, "size", "")
            return hashlib.blake2b(img.tobytes() + str(shape).encode(), digest_size=6).hexdigest()
        if isinstance(img, (bytes, bytearray)):
            return hashlib.blake2b(bytes(img), digest_size=6).hexdigest()
        if isinstance(img, str):
            return "path:" + os.path.basename(img)
    except Exception:
        pass
    return None


def _size(result):
    try:
        if isinstance(result, dict):
            return len(next(iter(result.values()), []))
        return len(result)
    except Exception:
        return None


def _run_post(post, args, kwargs, result, seconds):
    if post is not None:
        try:
            post(args, kwargs, result, seconds)
        except Exception:
            pass  # profiling must never break the pipeline


def _make(original, label, kind, image_arg, post, variant_arg):
    cache_info = getattr(original, "cache_info", None)

    @functools.wraps(original)
    def inner(*args, **kwargs):
        p = _current.get()
        if kind == "init":
            misses_before = cache_info().misses if cache_info else None
            t = time.perf_counter()
            result = original(*args, **kwargs)
            dt = time.perf_counter() - t
            if misses_before is None or cache_info().misses > misses_before:
                record_init(label, dt)
            _run_post(post, args, kwargs, result, dt)
            return result
        if p is None:
            result = original(*args, **kwargs)
            _run_post(post, args, kwargs, result, 0.0)
            return result
        if kind == "variant_ctx":
            try:
                name = args[variant_arg].get("name")
            except Exception:
                name = None
            prev, p.current_variant = p.current_variant, (name or p.current_variant)
            try:
                return original(*args, **kwargs)
            finally:
                p.current_variant = prev
        if kind == "op":
            t = time.perf_counter()
            try:
                result = original(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t
                o = p.ops[label]
                o[0] += 1
                o[1] += dt
            _run_post(post, args, kwargs, result, dt)
            return result
        if kind == "ocr":
            img = args[image_arg] if len(args) > image_arg else kwargs.get("image", kwargs.get("img"))
            digest = _digest(img)                      # computed before the timer starts
            with stage(label):
                t = time.perf_counter()
                result = original(*args, **kwargs)
                dt = time.perf_counter() - t
            p.ocr.append({"engine": label, "variant": p.current_variant, "digest": digest,
                          "config": kwargs.get("config"), "seconds": dt, "n": _size(result)})
            _run_post(post, args, kwargs, result, dt)
            return result
        t = time.perf_counter()
        with stage(label):
            result = original(*args, **kwargs)
        _run_post(post, args, kwargs, result, time.perf_counter() - t)
        return result
    for name in ("cache_info", "cache_clear"):  # keep lru_cache helpers on the wrapper
        if hasattr(original, name):
            setattr(inner, name, getattr(original, name))
    return inner


# ------------------------------------------------------- aggregate across scans
def aggregate(path, skip=1, out=print):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    used = rows[skip:] or rows
    p95 = lambda xs: sorted(xs)[int(0.95 * (len(xs) - 1))]
    med_total = statistics.median(r["total"] for r in used)
    out(f"\n=== {len(used)} scans analysed (first {len(rows) - len(used)} skipped as warm-up) ===")
    out(f"total: median {med_total:.2f}s, mean {statistics.mean(r['total'] for r in used):.2f}s, "
        f"p95 {p95([r['total'] for r in used]):.2f}s")

    keys = sorted({k for r in used for k in r["stages"]})
    series = {k: [r["stages"].get(k, 0.0) for r in used] for k in keys}
    series["unaccounted"] = [r["total"] - sum(r["stages"].values()) for r in used]
    out(f"\n{'stage (exclusive)':<20}{'median':>8}{'mean':>8}{'p95':>8}{'% of total':>12}")
    for k, xs in sorted(series.items(), key=lambda kv: -statistics.median(kv[1])):
        m = statistics.median(xs)
        out(f"{k:<20}{m:8.2f}{statistics.mean(xs):8.2f}{p95(xs):8.2f}{100 * m / med_total:11.0f}%")

    out("\nOCR calls per scan:")
    for eng in ("tesseract", "easyocr"):
        n = [r["ocr_calls"].get(eng, 0) for r in used]
        out(f"  {eng:<10} min {min(n)}, median {statistics.median(n)}, max {max(n)}")
    per = defaultdict(list)
    for r in used:
        for engine, variant, _d, cfg, sec, _n in r["ocr"]:
            m = re.search(r"psm (\d+)", str(cfg or ""))
            per[(engine, variant or "?", f"psm{m.group(1)}" if m else "")].append(sec)
    out(f"  {'engine/variant':<38}{'calls':>6}{'median s':>10}")
    for (engine, variant, psm), xs in sorted(per.items(), key=lambda kv: -statistics.median(kv[1])):
        out(f"  {engine + '/' + variant + ' ' + psm:<38}{len(xs):>6}{statistics.median(xs):>10.2f}")

    ops = defaultdict(lambda: ([], []))
    for r in used:
        for k, (n, s) in r["ops"].items():
            ops[k][0].append(n)
            ops[k][1].append(s)
    if ops:
        out(f"\n{'op':<40}{'calls/scan':>11}{'median s':>10}")
        for k, (ns, ss) in sorted(ops.items(), key=lambda kv: -statistics.median(kv[1][1]))[:14]:
            out(f"{k:<40}{statistics.median(ns):>11.0f}{statistics.median(ss):>10.3f}")

    notes = defaultdict(list)
    for r in used:
        for k, v in r.get("notes", {}).items():
            if isinstance(v, (int, float)):
                notes[k].append(v)
    if notes:
        out("\nmedian counts: " + ", ".join(f"{k}={statistics.median(v):g}" for k, v in notes.items()))
    vs = Counter(tuple(r["variants"]) for r in used)
    out("variant sets seen: " + "; ".join(f"[{', '.join(k)}] x{n}" for k, n in vs.items()))
    out(f"scans with repeated OCR inputs: {sum(1 for r in used if r['duplicates'])}/{len(used)}")
    out(f"scans with resource inits inside the scan: {sum(1 for r in used if r['inits_during_scan'])}/{len(used)}")


atexit.register(print_process_inits)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python perf.py perf_log.jsonl [scans_to_skip=1]")
    aggregate(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
