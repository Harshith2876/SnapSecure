"""Tests for Live Privacy Mode.

The OS adapters (mss screen capture, pyvirtualcam) are not exercised here; they
are thin and depend on a Windows install. The processing core - detection reuse,
coordinate mapping, masking, frame isolation, no value leakage, change detection,
and clean session start/stop - is tested with fabricated OCR tokens fed through
the real detector, resolver and region matcher.
"""

import contextlib
import sys
import io
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from modules import live_privacy
from modules.live_privacy import (
    LivePrivacyConfig, LivePrivacyProcessor, LiveSession, availability,
    default_categories,
)


def token(text, x, y, line, index=0, width=None, height=20):
    width = width or max(20, len(text) * 11)
    return {
        "text": text,
        "bbox": [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        "confidence": 0.95,
        "engine": "test",
        "line_key": (0, 0, line),
        "word_index": index,
    }


# One screenshot's worth of OCR tokens with distinct sensitive values.
TOKENS_A = [
    token("Email:", 20, 20, 0, 0), token("alpha@example.com", 160, 20, 0, 1),
    token("Phone:", 20, 60, 1, 0), token("9876543210", 160, 60, 1, 1),
    token("Notes:", 20, 100, 2, 0), token("lunch", 160, 100, 2, 1),
]
TOKENS_B = [
    token("Email:", 20, 20, 0, 0), token("bravo@example.com", 160, 20, 0, 1),
    token("Phone:", 20, 60, 1, 0), token("9123456780", 160, 60, 1, 1),
]


def blank_frame(h=200, w=900):
    return np.full((h, w, 3), 255, dtype=np.uint8)


class ProcessorTests(unittest.TestCase):
    def _processor(self, **cfg):
        return LivePrivacyProcessor(LivePrivacyConfig(**cfg))

    def test_detects_sensitive_and_maps_coordinates(self):
        proc = self._processor()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            regions = proc.analyze(blank_frame())
        types = {r["type"] for r in regions}
        self.assertIn("Email", types)
        self.assertIn("Phone Number", types)
        # The email region overlaps the email token's x/y, not the notes line.
        email = next(r for r in regions if r["type"] == "Email")
        x1, y1, x2, y2 = email["bbox"]
        self.assertLess(y1, 50)          # near the top line, not the notes line (y~100)
        self.assertGreater(x2, x1)

    def test_render_masks_sensitive_and_leaves_rest_untouched(self):
        proc = self._processor(mask_style="solid")
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            regions = proc.analyze(blank_frame())
        frame = blank_frame()
        # paint a marker in a NON-sensitive corner to prove it survives
        frame[180:195, 850:890] = (10, 20, 30)
        protected = proc.render(frame, regions)
        # sensitive email region is now black (changed from white)
        ex1, ey1, ex2, ey2 = next(r for r in regions if r["type"] == "Email")["bbox"]
        self.assertTrue((protected[ey1:ey2, ex1:ex2] == 0).all())
        # the non-sensitive marker is unchanged
        self.assertTrue((protected[180:195, 850:890] == frame[180:195, 850:890]).all())

    def test_original_frame_is_never_modified(self):
        proc = self._processor(mask_style="blur")
        frame = blank_frame()
        frame[30:40, 160:300] = (123, 50, 7)
        before = frame.copy()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            proc.process(frame)
        self.assertTrue((frame == before).all(), "process() mutated the input frame")

    def test_repeated_value_is_masked_everywhere(self):
        # The same number shown on three lines must be masked on all three,
        # not only where the masker's single best match lands.
        toks = []
        for i in range(3):
            toks += [token("Phone:", 20, 20 + 60 * i, i, 0), token("9876543210", 160, 20 + 60 * i, i, 1)]
        proc = self._processor()
        with patch.object(live_privacy, "extract_text_from_image", return_value=toks):
            regions = proc.analyze(blank_frame())
        phone_rows = sorted(r["bbox"][1] for r in regions if r["type"] == "Phone Number")
        self.assertEqual(3, len(phone_rows), regions)

    def test_masks_full_value_even_if_resolver_keeps_a_partial_one(self):
        # Seen live: the resolver kept an 8-digit "Bank Account Number" and
        # dropped the full 16-digit match, leaving half the number readable.
        toks = [token("Card:", 20, 20, 0, 0, width=50), token("4111", 160, 20, 0, 1, width=44),
                token("1111", 210, 20, 0, 2, width=44), token("1111", 260, 20, 0, 3, width=44),
                token("1111", 310, 20, 0, 4, width=44)]
        partial = [{"type": "Bank Account Number", "value": "41111111",
                    "bbox": [[160, 20], [254, 20], [254, 40], [160, 40]]}]
        proc = self._processor()
        with patch.object(live_privacy, "extract_text_from_image", return_value=toks), \
                patch.object(live_privacy, "resolve_findings", return_value=partial):
            regions = proc.analyze(blank_frame())
        right_edge = max(r["bbox"][2] for r in regions)
        self.assertGreaterEqual(right_edge, 350, regions)   # last group "1111" covered

    def test_safety_net_masks_numbers_and_emails_the_detectors_missed(self):
        # Seen live: OCR merged the account line with words from a window
        # beside it and the detectors flagged nothing on that line.
        toks = [token("011", 10, 20, 0, 0, width=30), token("Bank", 50, 20, 0, 1, width=40),
                token("Account:1234", 95, 20, 0, 2, width=119),
                token("5678", 220, 20, 0, 4, width=44), token("9012", 270, 20, 0, 5, width=44),
                token("3456real", 320, 20, 0, 6, width=80), token("leak.I'll", 410, 20, 0, 7, width=70),
                token("mail", 10, 80, 1, 0, width=40), token("priya.s@example.com", 60, 80, 1, 1, width=160),
                token("011", 10, 140, 2, 0, width=30), token("budget", 50, 140, 2, 1, width=60)]
        proc = self._processor()
        with patch.object(live_privacy, "extract_text_from_image", return_value=toks), \
                patch.object(live_privacy, "detect_sensitive_data", return_value=[]), \
                patch.object(live_privacy, "detect_layout_sensitive_data", return_value=[]), \
                patch.object(live_privacy, "detect_custom_rules", return_value=[]), \
                patch.object(live_privacy, "resolve_findings", return_value=[]):
            regions = proc.analyze(blank_frame())
        boxes = [r["bbox"] for r in regions]
        # 16 digits, outer groups glued to words: "Account:1234" ... "3456real"
        self.assertTrue(any(b[0] <= 170 and b[2] >= 352 and b[1] <= 20 for b in boxes), boxes)
        self.assertTrue(any(b[0] <= 60 and b[2] >= 220 and b[1] <= 80 <= b[3] for b in boxes), boxes)
        self.assertFalse(any(b[1] <= 140 <= b[3] for b in boxes), "a line number alone got masked")
        # category toggles still apply
        cats = default_categories(); cats["financial"] = False; cats["contact"] = False
        proc = LivePrivacyProcessor(LivePrivacyConfig(categories=cats))
        with patch.object(live_privacy, "extract_text_from_image", return_value=toks), \
                patch.object(live_privacy, "detect_sensitive_data", return_value=[]), \
                patch.object(live_privacy, "detect_layout_sensitive_data", return_value=[]), \
                patch.object(live_privacy, "detect_custom_rules", return_value=[]), \
                patch.object(live_privacy, "resolve_findings", return_value=[]):
            self.assertEqual([], proc.analyze(blank_frame()))

    def test_category_filtering(self):
        cats = default_categories()
        cats["contact"] = False  # stop hiding email/phone
        proc = LivePrivacyProcessor(LivePrivacyConfig(categories=cats))
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            regions = proc.analyze(blank_frame())
        self.assertNotIn("Email", {r["type"] for r in regions})
        self.assertNotIn("Phone Number", {r["type"] for r in regions})

    def test_change_detection_reuses_regions(self):
        proc = self._processor()
        calls = {"n": 0}
        real = proc.analyze

        def counting(frame):
            calls["n"] += 1
            return real(frame)

        frame = blank_frame()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                patch.object(proc, "analyze", side_effect=counting):
            proc.process(frame)
            proc.process(frame.copy())   # identical screen -> no re-analysis
            proc.process(frame.copy())
        self.assertEqual(1, calls["n"])

    def test_no_sensitive_values_in_logs_or_state(self):
        proc = self._processor()
        buf = io.StringIO()
        frame = blank_frame()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            proc.process(frame)
        output = buf.getvalue()
        self.assertNotIn("alpha@example.com", output)
        self.assertNotIn("9876543210", output)
        # cached regions carry type + bbox only, never the value
        for region in proc._regions:
            self.assertNotIn("value", region)
        self.assertNotIn("alpha@example.com", repr(proc.__dict__))


class _StaticSource:
    """Yields the same frame each grab; records nothing."""

    def __init__(self, frame):
        self._frame = frame
        self.width = frame.shape[1]
        self.height = frame.shape[0]

    def grab(self):
        return self._frame.copy()

    def close(self):
        pass


class _CollectorSink:
    def __init__(self, kind="camera"):
        self.frames = []
        self.device = "test-cam"
        self.kind = kind
        self.share_target = "test-cam"
        self.share_hint = "select as camera"
        self.closed = False
        self._lock = threading.Lock()

    def send(self, frame):
        with self._lock:
            self.frames.append(frame.copy())

    def close(self):
        self.closed = True


class _ChangingSource(_StaticSource):
    """A small moving block in a corner, so every grab differs."""

    def __init__(self, frame):
        super().__init__(frame)
        self._n = 0

    def grab(self):
        self._n += 1
        out = self._frame.copy()
        x = 10 + (self._n % 50)
        out[180:190, x:x + 8] = (200, 120, 0)
        return out


class _SwitchSource:
    """Serves one frame until switch() swaps in another; counts grabs and
    records the thread that closed it."""

    def __init__(self, frame):
        self._frame = frame
        self.width, self.height = frame.shape[1], frame.shape[0]
        self.grabs = 0
        self.closed = False
        self.close_thread = None
        self._lock = threading.Lock()

    def switch(self, frame):
        with self._lock:
            self._frame = frame

    def grab(self):
        with self._lock:
            self.grabs += 1
            return self._frame.copy()

    def close(self):
        if not self.closed:
            self.closed = True
            self.close_thread = threading.current_thread().name


SECRET_SHADE = 40  # grey level of a fake "secret"; must never reach the output


def secret_frame(h, w, blocks):
    """White frame with dark blocks standing in for rendered secret values."""
    frame = np.full((h, w, 3), 255, dtype=np.uint8)
    for (x, y, bw, bh) in blocks:
        frame[y:y + bh, x:x + bw] = SECRET_SHADE
    return frame


class _FakeOCR:
    """Reads the IMAGE it is given: every dark block becomes a 'Phone:' label
    plus a phone-number token at the block's position in that image. So crop
    offsets and composite mapping are exercised for real."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, img, *args, **kwargs):
        import cv2
        time.sleep(self.delay)
        gray = img.min(axis=2) if img.ndim == 3 else img
        mask = ((gray > 20) & (gray < 60)).astype(np.uint8)
        n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        toks = []
        for i in range(1, n):
            x, y, bw, bh, _area = (int(v) for v in stats[i])
            toks.append(token("Phone:", max(0, x - 90), y, i, 0, width=60, height=bh))
            toks.append(token("9876543210", x, y, i, 1, width=bw, height=bh))
        with self._lock:
            self.calls.append({"shape": img.shape, "blocks": n - 1})
        return toks


def _wait(cond, timeout=5.0):
    deadline = time.time() + timeout
    while not cond() and time.time() < deadline:
        time.sleep(0.005)
    return cond()


def _leaks(frame):
    """True if any output pixel still shows the raw secret shade."""
    return bool(np.all(frame == SECRET_SHADE, axis=2).any())


class SessionTests(unittest.TestCase):
    def test_session_streams_masked_frames_and_stops_clean(self):
        source_frame = blank_frame()
        source = _StaticSource(source_frame)
        sink = _CollectorSink()
        proc = LivePrivacyProcessor(LivePrivacyConfig(mask_style="solid"))
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            session = LiveSession(source, sink, proc, target_fps=30, detect_interval=0.05)
            session.start()
            # wait for at least one detection pass to populate the region map
            deadline = time.time() + 5
            while proc.detections_run < 1 and time.time() < deadline:
                time.sleep(0.02)
            time.sleep(0.2)
            session.stop()

        self.assertFalse(session.active)
        self.assertFalse(any(t.is_alive() for t in session._threads))
        self.assertGreater(len(sink.frames), 0)

        # a late frame should have the email region masked
        ex1, ey1, ex2, ey2 = next(r for r in proc._regions if r["type"] == "Email")["bbox"]
        last = sink.frames[-1]
        self.assertTrue((last[ey1:ey2, ex1:ex2] == 0).all())
        # the source frame itself is untouched (user keeps the original)
        self.assertTrue((source_frame == 255).all())

    def test_availability_never_raises(self):
        av = availability()
        self.assertIn("ready", av)
        self.assertIn("screen_capture", av)
        self.assertIn("browser_ready", av)


class BrowserOutputTests(unittest.TestCase):
    """Driver-free Google Meet path: masked MJPEG served to a Chrome tab."""

    def tearDown(self):
        live_privacy.stop_live_session()

    def test_browser_sink_buffers_jpeg_and_closes(self):
        sink = live_privacy.BrowserStreamSink(640, 480)
        self.assertEqual("browser", sink.kind)
        self.assertIn("Chrome Tab", sink.share_hint)
        sink.send(np.zeros((480, 640, 3), dtype=np.uint8))
        jpeg, seq = sink.latest()
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))   # JPEG SOI marker
        self.assertEqual(1, seq)
        sink.send(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(2, sink.latest()[1])
        sink.close()
        sink.send(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(2, sink.latest()[1])            # closed -> no new frames

    def test_browser_start_works_on_single_monitor_and_streams(self):
        frame = blank_frame()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)):
            result = live_privacy.start_live_session({"output": "browser"})
            self.assertTrue(result["ok"], result)
            self.assertEqual("browser", result["output"])
            sink = live_privacy.current_stream_sink()
            self.assertIsNotNone(sink)
            deadline = time.time() + 5
            while sink.latest()[0] is None and time.time() < deadline:
                time.sleep(0.02)
            self.assertIsNotNone(sink.latest()[0])        # masked frames flowing
            live_privacy.stop_live_session()
            self.assertIsNone(live_privacy.current_stream_sink())

    def test_live_stream_route_serves_mjpeg(self):
        import app
        client = app.app.test_client()
        frame = blank_frame()
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)):
            live_privacy.start_live_session({"output": "browser"})
            sink = live_privacy.current_stream_sink()
            deadline = time.time() + 5
            while sink.latest()[0] is None and time.time() < deadline:
                time.sleep(0.02)
            view = client.get("/live/view")
            self.assertEqual(200, view.status_code)
            self.assertIn(b"SnapSecure Protected View", view.data)
            resp = client.get("/live/stream")
            self.assertIn("multipart/x-mixed-replace", resp.headers["Content-Type"])
            chunk = next(resp.response)                    # first streamed part
            self.assertIn(b"image/jpeg", chunk)
            self.assertIn(b"\xff\xd8", chunk)             # a real JPEG frame
            resp.close()
            live_privacy.stop_live_session()


class SessionLifecycleViaAppHooks(unittest.TestCase):
    """start/stop/status through the module singleton, with fake OS adapters."""

    def tearDown(self):
        live_privacy.stop_live_session()

    def test_start_status_stop(self):
        frame = blank_frame()

        def fake_source(config):
            return _StaticSource(frame)

        def fake_sink(output_kind, width, height, config):
            sink = _CollectorSink()
            sink.kind = output_kind
            return sink

        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                patch.object(live_privacy, "_build_source", side_effect=fake_source), \
                patch.object(live_privacy, "_build_sink", side_effect=fake_sink):
            started = live_privacy.start_live_session({"mask_style": "solid"})
            self.assertTrue(started["ok"], started)
            # starting twice is refused, not duplicated
            again = live_privacy.start_live_session({})
            self.assertFalse(again["ok"])
            status = live_privacy.live_status()
            self.assertTrue(status["active"])
            self.assertEqual("test-cam", status["device"])
            stopped = live_privacy.stop_live_session()
            self.assertTrue(stopped["ok"])
            self.assertFalse(live_privacy.live_status()["active"])

    def test_start_reports_missing_dependency(self):
        def boom(config):
            raise live_privacy.LiveDependencyError("no screen capture", ["pip install mss"])

        with patch.object(live_privacy, "_build_source", side_effect=boom):
            result = live_privacy.start_live_session({})
        self.assertFalse(result["ok"])
        self.assertIn("setup", result)
        self.assertIn("pip install mss", result["setup"])


class OutputAndRendererTests(unittest.TestCase):
    """Browser-tab output, renderer lifecycle, privacy, and the MSS thread fix."""

    def tearDown(self):
        live_privacy.stop_live_session()

    def test_window_title_constant(self):
        self.assertEqual("SnapSecure Protected View", live_privacy.WINDOW_TITLE)

    def test_status_never_leaks_sensitive_values(self):
        frame = blank_frame()
        fake = _CollectorSink(kind="browser")
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A), \
                patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)), \
                patch.object(live_privacy, "_build_sink", side_effect=lambda ok, w, h, c: fake):
            live_privacy.start_live_session({})
            time.sleep(0.1)
            blob = repr(live_privacy.live_status())
            live_privacy.stop_live_session()
        self.assertNotIn("alpha@example.com", blob)
        self.assertNotIn("9876543210", blob)

    def test_start_failure_is_surfaced_not_hidden(self):
        frame = blank_frame()

        def boom_sink(output_kind, width, height, config):
            raise live_privacy.LiveDependencyError("capture backend missing", ["do the setup"])

        with patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)), \
                patch.object(live_privacy, "_build_sink", side_effect=boom_sink):
            result = live_privacy.start_live_session({})
        self.assertFalse(result["ok"])
        self.assertTrue(result.get("error"))
        self.assertTrue(result.get("setup"))
        self.assertFalse(live_privacy.live_status()["active"])

    def test_renderer_owns_sink_on_render_thread_and_stays_alive(self):
        # Guards the "Frames processed: 1" class of bug: the sink is created AND
        # torn down on the render (pump) thread and the renderer keeps sending.
        class _FakeSink:
            def __init__(self):
                self.kind = "browser"
                self.device = live_privacy.WINDOW_TITLE
                self.share_target = live_privacy.WINDOW_TITLE
                self.share_hint = "share the tab"
                self.created = False
                self.closed = False
                self.sends = 0
                self.create_thread = None
                self.close_thread = None

            def send(self, frame):
                if not self.created:
                    self.created = True
                    self.create_thread = threading.current_thread().name
                self.sends += 1

            def close(self):
                if self.closed:
                    return
                self.closed = True
                self.close_thread = threading.current_thread().name

        # The screen keeps changing here: the renderer only sends when the output
        # changes (a static screen is covered by the no-redundant-work test).
        sink = _FakeSink()
        proc = LivePrivacyProcessor(LivePrivacyConfig(mask_style="solid"))
        with patch.object(live_privacy, "extract_text_from_image", return_value=TOKENS_A):
            session = LiveSession(_ChangingSource(blank_frame()), sink, proc, target_fps=120,
                                  detect_interval=0.05)
            session.start()
            deadline = time.time() + 5
            while sink.sends < 5 and time.time() < deadline:
                time.sleep(0.02)
            self.assertGreater(sink.sends, 4, "renderer stalled (Frames=1 bug)")
            self.assertIn("LivePump", sink.create_thread or "")
            session.stop()
        self.assertTrue(sink.closed)
        self.assertIn("LivePump", sink.close_thread or "")

    def test_mss_source_creates_capture_handle_on_grab_thread(self):
        # The real Frames=0 cause: mss was created in the request thread but used
        # on the pump thread. MSSSource must only read geometry in __init__ and
        # create the capture handle lazily inside grab() (the grabbing thread).
        import sys as _sys
        import types

        created_on = {}

        class _FakeSCT:
            monitors = [{"left": 0, "top": 0, "width": 1920, "height": 1200},
                        {"left": 0, "top": 0, "width": 1920, "height": 1200}]

            def __init__(self):
                created_on["thread"] = threading.current_thread().name

            def grab(self, mon):
                import numpy as _np
                return _np.zeros((mon["height"], mon["width"], 4), dtype=_np.uint8)

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        fake = types.ModuleType("mss")
        fake.mss = _FakeSCT
        _sys.modules["mss"] = fake
        try:
            src = live_privacy.MSSSource(monitor=1)       # __init__ on this thread
            self.assertEqual(1920, src.width)
            self.assertIsNone(src._sct)                   # no live handle yet
            result = {}

            def grab_on_thread():
                src.grab()
                result["thread"] = created_on["thread"]

            t = threading.Thread(target=grab_on_thread, name="GrabThread")
            t.start(); t.join(timeout=3)
            self.assertEqual("GrabThread", result["thread"])  # handle made on grab thread
            self.assertIsNotNone(src._sct)
            src.close()
        finally:
            _sys.modules.pop("mss", None)

    def test_availability_is_browser_only(self):
        av = live_privacy.availability()
        for key in ("screen_capture", "browser_ready", "ready", "setup", "notes"):
            self.assertIn(key, av)
        self.assertNotIn("virtual_camera", av)   # webcam removed
        self.assertNotIn("window_ready", av)     # dual-monitor removed


class PerformanceAndFailSafeTests(unittest.TestCase):
    """CPU only when active, no redundant work on a static screen, fail-safe
    masking on change, cropped OCR, and the change -> mask latency path."""

    H, W = 600, 1200
    A = (300, 100, 120, 18)   # secret block positions (x, y, w, h)
    B = (700, 470, 120, 18)

    def tearDown(self):
        live_privacy.stop_live_session()

    def _session(self, source, ocr, style="solid", failsafe=True, **kw):
        # Most tests here check the opt-in "blur changed areas" fail-safe, so it
        # is on unless a test asks for the default (off) behaviour.
        sink = _CollectorSink()
        proc = LivePrivacyProcessor(LivePrivacyConfig(mask_style=style, failsafe_blur=failsafe))
        session = LiveSession(source, sink, proc, target_fps=kw.pop("fps", 30), **kw)
        self.addCleanup(session.stop)   # a failed assertion must not leak threads into other tests
        return session, sink, proc

    def test_zero_work_when_inactive(self):
        source = _SwitchSource(secret_frame(self.H, self.W, [self.A]))
        ocr = _FakeOCR()
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, _proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: session.processor.detections_run >= 1))
            session.stop()
        names = {t.name for t in threading.enumerate()}
        self.assertNotIn("LivePump", names)
        self.assertNotIn("LiveDetect", names)
        self.assertEqual(0, session.threads_alive())
        # capture handle closed on the thread that owns it
        self.assertTrue(source.closed)
        self.assertEqual("LivePump", source.close_thread)
        self.assertTrue(sink.closed)
        grabs, calls = source.grabs, len(ocr.calls)
        time.sleep(0.3)
        self.assertEqual(grabs, source.grabs, "screen still being captured after stop")
        self.assertEqual(calls, len(ocr.calls), "OCR still running after stop")

    def test_stream_generator_ends_when_inactive(self):
        import app
        client = app.app.test_client()
        # No session: the stream request ends on its own instead of looping.
        start = time.time()
        resp = client.get("/live/stream")
        self.assertEqual([], list(resp.response))
        self.assertLess(time.time() - start, 4.0)
        # Running session: generator exits promptly once the session stops.
        frame = secret_frame(self.H, self.W, [self.A])
        ocr = _FakeOCR()
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr), \
                patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)):
            self.assertTrue(live_privacy.start_live_session({"mask_style": "solid"})["ok"])
            resp = client.get("/live/stream")
            first = next(resp.response)
            self.assertIn(b"Content-Length:", first)
            done = threading.Event()

            def drain():
                for _ in resp.response:
                    pass
                done.set()

            threading.Thread(target=drain, daemon=True).start()
            live_privacy.stop_live_session()
            self.assertTrue(done.wait(4.0), "stream generator kept running after stop")

    def test_static_screen_does_no_redundant_work(self):
        source = _SwitchSource(secret_frame(self.H, self.W, [self.A]))
        ocr = _FakeOCR()
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, _proc = self._session(source, ocr)
            session.start()
            time.sleep(1.5)
            session.stop()
        self.assertEqual(1, len(ocr.calls), "static screen was re-OCR'd")
        self.assertLessEqual(len(sink.frames), 2, "static screen was re-encoded/re-sent")
        self.assertGreater(session.frames_skipped, 5)
        # after the active window it drops to the idle capture rate
        self.assertEqual("idle", session.mode)

    def test_fail_safe_never_leaks_changed_content(self):
        # Slow OCR: the screen changes long before the detector can catch up.
        source = _SwitchSource(secret_frame(self.H, self.W, [self.A]))
        ocr = _FakeOCR(delay=0.4)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1))
            source.switch(secret_frame(self.H, self.W, [self.B]))     # secret moved
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0))
            time.sleep(0.1)
            session.stop()
        self.assertGreater(len(sink.frames), 2)
        for i, out in enumerate(sink.frames):
            self.assertFalse(_leaks(out), f"frame {i} showed the secret unmasked")
        # the final frame is masked by a real region at B, not just blurred
        bx, by, bw, bh = self.B
        self.assertTrue(any(r["bbox"][1] <= by and r["bbox"][3] >= by + bh for r in proc._regions))

    def test_fail_safe_blur_style_hides_changed_area(self):
        source = _SwitchSource(secret_frame(self.H, self.W, []))
        ocr = _FakeOCR(delay=0.5)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr, style="blur")
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0))
            time.sleep(0.15)
            n = len(sink.frames)
            source.switch(secret_frame(self.H, self.W, [self.B]))
            self.assertTrue(_wait(lambda: len(sink.frames) > n, 2.0))
            out = sink.frames[n]
            session.stop()
        bx, by, bw, bh = self.B
        block = out[by:by + bh, bx:bx + bw].astype(int)
        # raw block is grey 40; the fail-safe blur leaves it far lighter
        self.assertGreater(block.min(), SECRET_SHADE + 60)

    def test_dirty_region_is_ocrd_as_a_crop(self):
        source = _SwitchSource(secret_frame(self.H, self.W, [self.A]))
        ocr = _FakeOCR()
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1))
            source.switch(secret_frame(self.H, self.W, [self.A, self.B]))   # new secret in a corner
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0))
            session.stop()
        self.assertEqual(2, ocr.calls[0]["blocks"] + 1)         # first pass: full frame, secret A
        second = ocr.calls[1]
        self.assertEqual(1, second["blocks"], "second pass re-read the unchanged secret")
        self.assertLess(session.last_band_rows, self.H // 2)
        # box mapped back to full-frame coordinates, and the old region kept
        bx, by, bw, bh = self.B
        ax, ay, aw, ah = self.A
        ys = sorted(r["bbox"][1] for r in proc._regions if r["type"] == "Phone Number")
        self.assertTrue(any(abs(y - by) <= 8 for y in ys), ys)
        self.assertTrue(any(abs(y - ay) <= 8 for y in ys), ys)

    def _scroll_page(self, extra=()):
        rows = [(300, 80 + 40 * i, 120, 18) for i in range(10)] + list(extra)
        page = secret_frame(self.H + 400, self.W, rows)
        for i in range(0, self.H + 400, 40):
            page[i + 5:i + 12, 600:600 + 200 + (i * 7) % 300] = 120
        return page

    def test_scroll_tracked_under_a_floating_panel(self):
        # Seen live: the Windows clipboard panel floated over the document; it
        # does not move when the text scrolls, so every scroll was rejected.
        page = self._scroll_page()
        rng = np.random.default_rng(1)
        panel = np.full((260, 300, 3), 200, dtype=np.uint8)
        panel[rng.random((260, 300)) > 0.95] = 90

        def view(off):
            f = page[off:off + self.H].copy()
            f[60:320, 280:580] = panel                # static, on top of the secrets column
            return f

        source = _SwitchSource(view(0))
        ocr = _FakeOCR(delay=0.3)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0, 4.0))
            time.sleep(0.15)
            n = len(sink.frames)
            source.switch(view(64))
            self.assertTrue(_wait(lambda: len(sink.frames) > n, 2.0))
            first_after = sink.frames[n]
            self.assertTrue(_wait(lambda: session.dirty_tiles == 0, 4.0))
            session.stop()
        self.assertGreaterEqual(session.scrolls_compensated, 1)
        for out in sink.frames:
            self.assertFalse(_leaks(out))
        # scrolled document beside the panel stays visible, the panel too
        self.assertTrue((first_after[350:500, 600:800] == 120).any(), "document fully obscured")
        self.assertTrue((first_after[100:300, 300:560] == 90).any(), "static panel obscured")
        # text in the panel's own columns, below it, also scrolled and must stay
        # visible (white gaps between the masked secrets survive)
        self.assertTrue((first_after[360:540, 300:440] == 255).any(), "column under the panel obscured")

    def test_scroll_during_first_read_reuses_it(self):
        # Seen live: the first full read took ~50 s and the user scrolled
        # meanwhile; the result was thrown away and the whole screen re-read.
        page = self._scroll_page()
        view = lambda off: page[off:off + self.H].copy()
        source = _SwitchSource(view(0))
        ocr = _FakeOCR(delay=0.6)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: len(ocr.calls) == 0 and session.processor.frames_processed > 3, 2.0))
            time.sleep(0.2)
            source.switch(view(64))                  # scroll while the first read runs
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0, 6.0))
            session.stop()
        self.assertGreaterEqual(session.scrolls_compensated, 1)
        self.assertLess(session.last_band_rows, self.H // 2, "whole screen was re-read")
        for out in sink.frames:
            self.assertFalse(_leaks(out))

    def test_scroll_during_a_later_read_replays_its_result(self):
        page = self._scroll_page()
        newpage = self._scroll_page(extra=[(700, 520, 120, 18)])   # a new secret appears low down
        view = lambda p, off: p[off:off + self.H].copy()
        source = _SwitchSource(view(page, 0))
        ocr = _FakeOCR(delay=0.6)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0, 4.0))
            time.sleep(0.15)
            source.switch(view(newpage, 0))          # change -> a band read starts
            self.assertTrue(_wait(lambda: session._job is not None, 2.0))
            time.sleep(0.15)
            source.switch(view(newpage, 64))         # scroll while that read runs
            self.assertTrue(_wait(lambda: session.jobs_replayed >= 1, 4.0), "result was discarded")
            self.assertTrue(_wait(lambda: session.dirty_tiles == 0, 6.0))
            session.stop()
        self.assertEqual(0, session.jobs_discarded)
        # the new secret's mask followed it to its scrolled position (520 - 64)
        self.assertTrue(any(abs(r["bbox"][1] - 456) <= 8 and r["bbox"][0] <= 700 for r in proc._regions),
                        proc._regions)
        for out in sink.frames:
            self.assertFalse(_leaks(out))

    def test_scroll_detected_next_to_a_window_that_changes_on_its_own(self):
        # Seen live: a chat window beside the scrolled document changed at the
        # same time, so a whole-area shift estimate failed and every scroll
        # blurred (and re-OCR'd) the full screen.
        rows = [(300, 80 + 40 * i, 120, 18) for i in range(10)]
        page = secret_frame(self.H + 400, self.W, rows)
        for i in range(0, self.H + 400, 40):
            page[i + 5:i + 12, 500:500 + 150 + (i * 7) % 250] = 120
        rng = np.random.default_rng(0)

        def view(off):
            f = page[off:off + self.H].copy()
            f[:, 860:] = 230
            f[:, 860:][rng.random((self.H, self.W - 860)) > 0.97] = 100   # busy side window
            return f

        source = _SwitchSource(view(0))
        ocr = _FakeOCR(delay=0.3)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0))
            time.sleep(0.15)
            n = len(sink.frames)
            source.switch(view(64))
            self.assertTrue(_wait(lambda: len(sink.frames) > n, 2.0))
            first_after = sink.frames[n]
            self.assertTrue(_wait(lambda: session.dirty_tiles == 0, 4.0))
            session.stop()
        self.assertGreaterEqual(session.scrolls_compensated, 1)
        for out in sink.frames:
            self.assertFalse(_leaks(out))
        self.assertTrue((first_after[200:400, 500:650] == 120).any(), "scrolled document fully obscured")

    def test_unchecked_strip_moves_with_scroll_instead_of_growing(self):
        mask = np.zeros((10, 6), dtype=bool)
        mask[8:10, :] = True                          # strip exposed by an earlier scroll
        moved = LiveSession._shift_tiles(mask, -64, 0, 6 * 32)   # content moves up 2 tiles
        self.assertTrue(moved[6:8].all())             # strip followed the content
        self.assertFalse(moved[8:10].any())           # old spot not kept (new strip is flagged separately)
        straddle = LiveSession._shift_tiles(mask, -40, 0, 6 * 32)
        self.assertTrue(straddle[6:9].all())          # non-aligned shift covers both tiles

    def test_tint_shift_is_not_a_change_but_new_text_is(self):
        from modules.live_privacy import _dirty_tiles
        base = np.full((256, 256), 60, dtype=np.uint8)
        base[100:112, 40:200] = 200                       # existing text line
        tinted = np.clip(base.astype(int) + 25, 0, 255).astype(np.uint8)   # Windows re-tint
        self.assertFalse(_dirty_tiles(base, tinted).any())
        typed = tinted.copy()
        typed[150:162, 40:90] = 140                       # new, fairly low-contrast word
        mask = _dirty_tiles(base, typed)
        self.assertTrue(mask[150 // 32, 40 // 32])
        self.assertEqual(int(mask.sum()), int(mask[4:6, 1:3].sum()))   # only the new word's tiles

    def test_unchanged_mask_survives_a_narrower_pass(self):
        # A secret sits just above a line that changes. The band pass for the
        # change also covers the secret but (missing context) does not flag it.
        # Its content did not change, so its mask must stay.
        source = _SwitchSource(secret_frame(self.H, self.W, [self.A]))
        ocr = _FakeOCR()
        first_only = {"n": 0}

        def blind_after_first(img, *a, **k):
            first_only["n"] += 1
            toks = ocr(img)
            return toks if first_only["n"] == 1 else []

        with patch.object(live_privacy, "extract_text_from_image", side_effect=blind_after_first):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0))
            changed = secret_frame(self.H, self.W, [self.A])
            ax, ay, aw, ah = self.A
            changed[ay + 40:ay + 50, 600:700] = 150          # non-secret change just below
            source.switch(changed)
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0))
            time.sleep(0.1)
            session.stop()
        self.assertTrue(any(abs(r["bbox"][1] - ay) <= 8 for r in proc._regions), proc._regions)
        for out in sink.frames:
            self.assertFalse(_leaks(out))

    def test_change_to_mask_latency(self):
        source = _SwitchSource(secret_frame(self.H, self.W, []))
        ocr = _FakeOCR(delay=0.05)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1))
            time.sleep(1.2)                          # let it settle into idle mode
            self.assertEqual("idle", session.mode)
            t0 = time.perf_counter()
            source.switch(secret_frame(self.H, self.W, [self.B]))
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0, 3.0))
            latency = time.perf_counter() - t0
            session.stop()
        self.assertLess(latency, 0.3, f"change -> mask took {latency * 1000:.0f} ms")

    def test_scroll_keeps_checked_content_visible_and_masked(self):
        # Content scrolls up by 64 px: the shifted text keeps its mask and only
        # the newly exposed strip waits for OCR.
        rows = [(300, 80 + 40 * i, 120, 18) for i in range(10)]
        page = secret_frame(self.H + 400, self.W, rows)
        for i in range(0, self.H + 400, 40):         # non-secret texture so the shift is measurable
            page[i + 5:i + 12, 600:600 + 200 + (i * 7) % 300] = 120
        view = lambda off: page[off:off + self.H].copy()
        source = _SwitchSource(view(0))
        ocr = _FakeOCR(delay=0.3)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source, ocr)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0))
            time.sleep(0.15)                         # let the post-detection frame go out first
            n = len(sink.frames)
            source.switch(view(64))
            self.assertTrue(_wait(lambda: len(sink.frames) > n, 2.0))
            first_after = sink.frames[n]
            self.assertTrue(_wait(lambda: session.dirty_tiles == 0, 3.0))
            session.stop()
        self.assertGreaterEqual(session.scrolls_compensated, 1)
        for out in sink.frames:
            self.assertFalse(_leaks(out))
        # the middle of the screen is NOT blanket-blurred right after the scroll:
        # the non-secret texture survives in the first post-scroll frame
        mid = first_after[200:400, 600:800]
        self.assertTrue((mid == 120).any(), "scrolled content was fully obscured")



class PresenterControlsTests(unittest.TestCase):
    """Default (no fail-safe blur), presenter blackout, live setting changes."""

    H, W = 600, 1200
    B = (700, 470, 120, 18)

    def tearDown(self):
        live_privacy.stop_live_session()

    def _session(self, source, style="solid", failsafe=False):
        sink = _CollectorSink()
        proc = LivePrivacyProcessor(LivePrivacyConfig(mask_style=style, failsafe_blur=failsafe))
        session = LiveSession(source, sink, proc, target_fps=30)
        self.addCleanup(session.stop)
        return session, sink, proc

    def _region_masked(self, frame, box, value=0):
        x, y, w, h = box
        return bool((frame[y:y + h, x:x + w] == value).all())

    def test_default_does_not_blur_the_screen(self):
        # Start: the screen is shown as-is (no whole-screen blur); only what the
        # detector finds is masked.
        frame = secret_frame(self.H, self.W, [])
        frame[100:110, 100:400] = 120                      # ordinary content
        ocr = _FakeOCR(delay=0.4)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(_SwitchSource(frame))
            session.start()
            self.assertTrue(_wait(lambda: len(sink.frames) >= 1, 2.0))
            first = sink.frames[0]
            session.stop()
        self.assertTrue((first == frame).all(), "screen was obscured before anything was detected")

    def test_blackout_hides_everything_while_detection_keeps_running(self):
        # The user's example: hide the screen, a secret appears meanwhile, the
        # system masks it in the background, unhide -> secret already masked.
        source = _SwitchSource(secret_frame(self.H, self.W, []))
        ocr = _FakeOCR(delay=0.3)
        with patch.object(live_privacy, "extract_text_from_image", side_effect=ocr):
            session, sink, proc = self._session(source)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0, 3.0))
            session.set_blackout(True)
            self.assertTrue(_wait(lambda: session._blackout_shown, 1.0))
            hidden = sink.frames[-1]
            sent_while_hidden = len(sink.frames)
            source.switch(secret_frame(self.H, self.W, [self.B]))      # secret appears while hidden
            self.assertTrue(_wait(lambda: proc.detections_run >= 2 and session.dirty_tiles == 0, 3.0),
                            "detection stopped during blackout")
            self.assertEqual(sent_while_hidden, len(sink.frames), "re-encoded while hidden")
            session.set_blackout(False)
            self.assertTrue(_wait(lambda: len(sink.frames) > sent_while_hidden, 1.0))
            shown = sink.frames[-1]
            session.stop()
        # nothing of the screen shows through (its white background is gone;
        # only the grey "hidden" caption is drawn)
        self.assertEqual(0, int(np.count_nonzero(hidden[:, :, 0] > 200)), "blackout frame shows content")
        self.assertTrue(self._region_masked(shown, self.B), "secret not masked after unhiding")
        self.assertFalse(_leaks(shown))
        # the rest of the screen is visible again (white background)
        self.assertTrue((shown[300:400, 100:600] == 255).all())

    def test_masking_works_without_blackout_too(self):
        source = _SwitchSource(secret_frame(self.H, self.W, [self.B]))
        with patch.object(live_privacy, "extract_text_from_image", side_effect=_FakeOCR()):
            session, sink, proc = self._session(source)
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0, 3.0))
            time.sleep(0.1)
            session.stop()
        self.assertTrue(self._region_masked(sink.frames[-1], self.B))

    def test_mask_style_change_applies_to_running_session(self):
        source = _SwitchSource(secret_frame(self.H, self.W, [self.B]))
        with patch.object(live_privacy, "extract_text_from_image", side_effect=_FakeOCR()):
            session, sink, proc = self._session(source, style="blur")
            session.start()
            self.assertTrue(_wait(lambda: proc.detections_run >= 1 and session.dirty_tiles == 0, 3.0))
            time.sleep(0.1)
            self.assertFalse(self._region_masked(sink.frames[-1], self.B))   # blurred, not black
            n = len(sink.frames)
            session.update_settings(mask_style="solid")
            self.assertTrue(_wait(lambda: len(sink.frames) > n, 1.0))
            session.stop()
        self.assertTrue(self._region_masked(sink.frames[-1], self.B), "solid black not applied live")

    def test_blackout_route_settings_route_and_hotkey(self):
        import app
        client = app.app.test_client()
        self.assertEqual(409, client.post("/live/blackout").status_code)      # not running
        pressed = {}

        class _FakeHotkey:
            registered = True

            def __init__(self, on_press):
                pressed["fn"] = on_press

            def start(self):
                pass

            def stop(self):
                pressed["stopped"] = True

        frame = secret_frame(self.H, self.W, [self.B])
        with patch.object(live_privacy, "extract_text_from_image", side_effect=_FakeOCR()),                 patch.object(live_privacy, "_build_source", side_effect=lambda c: _StaticSource(frame)),                 patch.object(live_privacy, "_build_hotkey", side_effect=_FakeHotkey):
            self.assertTrue(live_privacy.start_live_session({"mask_style": "blur"})["ok"])
            self.assertEqual("Ctrl+Alt+B", live_privacy.live_status()["hotkey"])
            pressed["fn"]()                                            # hotkey press
            self.assertTrue(live_privacy.live_status()["blackout"])
            r = client.post("/live/blackout", json={"on": False})
            self.assertEqual(200, r.status_code)
            self.assertFalse(r.get_json()["blackout"])
            self.assertTrue(client.post("/live/blackout").get_json()["blackout"])   # toggle
            r = client.post("/live/settings", json={"mask_style": "solid"})
            self.assertEqual("solid", r.get_json()["mask_style"])
            live_privacy.stop_live_session()
        self.assertTrue(pressed.get("stopped"), "hotkey not released on stop")

    @unittest.skipUnless(sys.platform == "win32", "Windows global hotkey")
    def test_real_hotkey_listener_starts_and_stops(self):
        hk = live_privacy.BlackoutHotkey(lambda: None)
        hk.start()
        hk.stop()
        self.assertFalse(hk._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
