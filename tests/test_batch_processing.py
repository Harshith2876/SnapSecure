"""Multi-screenshot batch tests.

Most tests run the REAL pipeline (preprocess -> Tesseract OCR -> detection ->
resolution -> risk -> highlight/redact). They are skipped when Tesseract is
not installed. The concurrency-proof test patches analyze_image so it can
force overlap deterministically on any CPU count.
"""

import glob
import io
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import app as snapsecure
from modules.ocr import _get_rapidocr_engine


def _ocr_available():
    try:
        _get_rapidocr_engine()
        return True
    except Exception:
        return False


HAS_OCR = _ocr_available()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Distinct values per screenshot. Phones use the Indian mobile format and PAN
# the ABCDE1234F format that modules/detector.py recognises.
PROFILES = {
    "A": {"email": "alpha@example.com", "phone": "9876543210", "pan": "ABCDE1234F"},
    "B": {"email": "bravo@example.com", "phone": "9123456780", "pan": "PQRST5678Z"},
    "C": {"email": "charlie@example.com", "phone": "8765432109", "pan": "LMNOP2468K"},
    "D": {"email": "delta@example.com", "phone": "7654321098", "pan": "FGHIJ1357Q"},
    "E": {"email": "echo@example.com", "phone": "9988776655", "pan": "UVWXY9753M"},
    "F": {"email": "foxtrot@example.com", "phone": "8899001122", "pan": "KLMNO8642R"},
}


def _font(size=48):
    for path in (
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def screenshot_png(profile_key):
    """Render large, well-spaced, high-contrast sensitive text for the pipeline.

    Each field is drawn on its own generously spaced line at 48px so RapidOCR
    reads every character cleanly (including uncommon glyphs such as 'W'). The
    test exercises detection on legible input rather than fighting OCR noise.
    Values and assertions are unchanged.
    """
    profile = PROFILES[profile_key]
    lines = [
        f"Email: {profile['email']}",
        f"Phone: {profile['phone']}",
        f"PAN: {profile['pan']}",
    ]
    font = _font()
    line_h = 96
    pad = 60
    image = Image.new("RGB", (1280, pad * 2 + line_h * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        draw.text((pad, pad + line_h * row), line, fill=(0, 0, 0), font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _normalized_values(findings):
    return {"".join(ch for ch in str(f.get("value", "")).lower() if ch.isalnum()) for f in findings}


def _key(value):
    return "".join(ch for ch in value.lower() if ch.isalnum())


class BatchTestBase(unittest.TestCase):
    def setUp(self):
        snapsecure.app.config["TESTING"] = True
        self.client = snapsecure.app.test_client()

    def post_files(self, files, ocr_mode="lite"):
        data = {"ocr_mode": ocr_mode, "screenshot": [(io.BytesIO(b), name) for name, b in files]}
        return self.client.post("/upload", data=data, content_type="multipart/form-data")

    def run_batch(self, files, ocr_mode="lite", timeout=240):
        response = self.post_files(files, ocr_mode)
        self.assertEqual(303, response.status_code, response.data[:300])
        batch_id = response.headers["Location"].rstrip("/").split("/")[-1]
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.client.get(f"/batch/{batch_id}/status")
            self.assertEqual(200, status.status_code)
            data = status.get_json()
            if data["done"]:
                return batch_id, data
            time.sleep(0.25)
        self.fail("Batch did not finish in time")

    def assert_isolated(self, data, keys):
        """Each job holds ONLY its own screenshot's values."""
        self.assertEqual(len(keys), len(data["jobs"]))
        for job, key in zip(data["jobs"], keys):
            self.assertEqual("completed", job["status"], job)
            scan = snapsecure._get_scan(job["scan_id"])
            self.assertIsNotNone(scan)
            values = _normalized_values(scan["findings"])
            own = PROFILES[key]
            for field in ("email", "phone", "pan"):
                self.assertIn(_key(own[field]), values, f"{key} missing its {field}: {values}")
            joined = " ".join(values)
            for other_key, other in PROFILES.items():
                if other_key == key:
                    continue
                for field in ("email", "phone", "pan"):
                    self.assertNotIn(_key(other[field]), joined, f"{key} contains {other_key}'s {field}")
            # OCR text also stays per image.
            ocr_text = " ".join(item["text"] for item in scan["extracted"]).lower()
            self.assertIn(own["email"].split("@")[0], ocr_text)


@unittest.skipUnless(HAS_OCR, "RapidOCR engine not available")
class RealPipelineBatchTests(BatchTestBase):
    def test_1_single_screenshot_uses_original_flow(self):
        response = self.post_files([("a.png", screenshot_png("A"))])
        self.assertEqual(200, response.status_code)
        self.assertIn(b"SnapSecure Results", response.data)
        self.assertNotIn(b"Back to batch results", response.data)

    def test_2_two_screenshots(self):
        _, data = self.run_batch([("a.png", screenshot_png("A")), ("b.png", screenshot_png("B"))])
        self.assertEqual(2, data["completed"])
        self.assert_isolated(data, ["A", "B"])

    def test_3_five_screenshots_isolated(self):
        keys = ["A", "B", "C", "D", "E"]
        _, data = self.run_batch([(f"{k}.png", screenshot_png(k)) for k in keys])
        self.assertEqual(5, data["completed"])
        self.assert_isolated(data, keys)
        scan_ids = [job["scan_id"] for job in data["jobs"]]
        self.assertEqual(len(scan_ids), len(set(scan_ids)))
        # Independent rendered outputs.
        previews = {snapsecure._get_scan(s)["preview_png"] for s in scan_ids}
        self.assertEqual(5, len(previews))

    def test_4_repeated_batches_do_not_leak(self):
        _, first = self.run_batch([(f"{k}.png", screenshot_png(k)) for k in "ABC"])
        self.assert_isolated(first, list("ABC"))
        _, second = self.run_batch([(f"{k}.png", screenshot_png(k)) for k in "DEF"])
        self.assert_isolated(second, list("DEF"))
        _, third = self.run_batch([(f"{k}.png", screenshot_png(k)) for k in "ABC"])
        self.assert_isolated(third, list("ABC"))
        ids = [j["scan_id"] for d in (first, second, third) for j in d["jobs"]]
        self.assertEqual(9, len(set(ids)))
        # Same input, separate runs -> same findings, different scans.
        for a, b in zip(first["jobs"], third["jobs"]):
            self.assertEqual(a["summary"]["finding_types"], b["summary"]["finding_types"])
            self.assertEqual(a["summary"]["original_score"], b["summary"]["original_score"])

    def test_5_invalid_files_fail_individually(self):
        files = [
            ("a.png", screenshot_png("A")),
            ("broken.png", b"this is not an image"),
            ("b.png", screenshot_png("B")),
            ("notes.txt", b"Email: x@example.com"),
            ("empty.png", b""),
            ("c.png", screenshot_png("C")),
        ]
        _, data = self.run_batch(files)
        statuses = [job["status"] for job in data["jobs"]]
        self.assertEqual(
            ["completed", "failed", "completed", "failed", "failed", "completed"], statuses
        )
        self.assertEqual("Unable to read the uploaded image.", data["jobs"][1]["error"])
        self.assertEqual("Unsupported file type.", data["jobs"][3]["error"])
        self.assertEqual("The uploaded image is empty.", data["jobs"][4]["error"])
        for job in data["jobs"]:
            if job["error"]:
                self.assertNotIn("Traceback", job["error"])
                self.assertNotIn(PROJECT_ROOT, job["error"])
        valid = [data["jobs"][i] for i in (0, 2, 5)]
        self.assert_isolated({"jobs": valid}, list("ABC"))

    def test_6_real_jobs_overlap_in_time(self):
        if snapsecure.BATCH_WORKERS < 2:
            self.skipTest("Only one batch worker configured")
        batch_id, _ = self.run_batch([(f"{k}.png", screenshot_png(k)) for k in "ABCD"])
        jobs = snapsecure._BATCHES[batch_id]["jobs"]
        spans = sorted((job["started_at"], job["finished_at"]) for job in jobs)
        overlapping = any(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))
        self.assertTrue(overlapping, f"No overlapping job execution: {spans}")

    def test_7_no_project_files_and_no_leftover_ocr_temp_files(self):
        def project_files():
            found = set()
            for root, dirs, files in os.walk(PROJECT_ROOT):
                dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".venv"}]
                found.update(os.path.join(root, name) for name in files)
            return found

        tess_pattern = os.path.join(tempfile.gettempdir(), "tess_*")
        before_project, before_tmp = project_files(), set(glob.glob(tess_pattern))
        self.run_batch([(f"{k}.png", screenshot_png(k)) for k in "ABCDE"])
        self.assertEqual(before_project, project_files())
        self.assertEqual(before_tmp, set(glob.glob(tess_pattern)))

    def test_8_ocr_modes_preserved(self):
        for mode in ("lite", "deep"):
            _, data = self.run_batch([("a.png", screenshot_png("A")), ("b.png", screenshot_png("B"))], mode)
            self.assertEqual(mode, data["ocr_mode"])
            for job in data["jobs"]:
                self.assertEqual(mode, job["summary"]["ocr_mode"])
            self.assert_isolated(data, ["A", "B"])

    def test_9_redaction_is_per_scan(self):
        _, data = self.run_batch([("a.png", screenshot_png("A")), ("b.png", screenshot_png("B"))])
        first, second = (job["scan_id"] for job in data["jobs"])
        before_second = snapsecure._get_scan(second)["export_png"]

        # Redaction inside the batch viewer (embedded review page).
        response = self.client.post("/redact", data={"scan_id": first, "action": "all", "embed": "1"})
        self.assertEqual(200, response.status_code)
        self.assertIn(b'class="embedded"', response.data)
        self.assertIn(b'name="embed" value="1"', response.data)
        scan_a = snapsecure._get_scan(first)
        self.assertEqual(len(scan_a["findings"]), scan_a["risk"]["masked_count"])
        self.assertEqual(0, scan_a["risk"]["remaining_count"])

        scan_b = snapsecure._get_scan(second)
        self.assertEqual([], scan_b["selected_indices"])
        self.assertEqual(before_second, scan_b["export_png"])
        self.assertEqual(0, scan_b["risk"]["masked_count"])

        # Navigating back to screenshot 1 in the viewer shows its saved redactions;
        # screenshot 2 is still unredacted.
        view_a = self.client.get(f"/scan/{first}?embed=1").data
        view_b = self.client.get(f"/scan/{second}?embed=1").data
        self.assertIn(b"finding-overlay redacted", view_a)
        self.assertNotIn(b"finding-overlay redacted", view_b)

        download = self.client.post("/download", data={"scan_id": first})
        self.assertEqual(200, download.status_code)
        self.assertEqual(scan_a["export_png"], download.data)


class DetectorPanRegressionTests(unittest.TestCase):
    """Every fixture PAN must be detectable from clean text (no OCR involved).

    This guards the detector itself: if a real-pipeline PAN test fails, this
    pins whether the fault is detection (fails here) or OCR legibility (passes
    here). All five fixture PANs are structurally valid (5 letters, 4 digits,
    1 letter) and must be found.
    """

    def test_all_profile_pans_detected_from_text(self):
        from modules.detector import detect_sensitive_data
        from modules.finding_resolver import resolve_findings
        for key, profile in PROFILES.items():
            pan = profile["pan"]
            findings = resolve_findings(detect_sensitive_data(f"PAN: {pan}"))
            values = {"".join(ch for ch in f["value"].lower() if ch.isalnum()) for f in findings}
            self.assertIn(pan.lower(), values, f"profile {key} PAN {pan} not detected from text")


class BatchValidationTests(BatchTestBase):
    def test_concurrency_is_real_and_state_is_isolated(self):
        """Force N jobs to be inside analyze_image at the same moment."""
        workers = min(3, snapsecure.BATCH_WORKERS)
        if workers < 2:
            self.skipTest("Only one batch worker configured")
        barrier = threading.Barrier(workers, timeout=15)
        threads = set()

        def fake_analyze(image, ocr_mode="lite", progress=None):
            threads.add(threading.current_thread().name)
            marker = int(image[0, 0, 0])  # each test image encodes its own id
            if progress:
                progress("ocr")
            barrier.wait()  # raises if the jobs are not truly concurrent
            findings = [{"type": "Email", "value": f"user{marker}@example.com",
                         "bbox": [[1, 1], [20, 1], [20, 8], [1, 8]]}]
            risk = snapsecure.calculate_risk(findings, {})
            return [], findings, risk, {"ocr": {"label": "fake", "mode": ocr_mode}}

        files = []
        for marker in range(workers):
            image = np.full((40, 60, 3), 255, dtype=np.uint8)
            image[0, 0] = (marker, marker, marker)
            ok, encoded = cv2.imencode(".png", image)
            self.assertTrue(ok)
            files.append((f"m{marker}.png", encoded.tobytes()))

        with patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            _, data = self.run_batch(files, timeout=30)

        self.assertEqual(workers, data["completed"], data)
        self.assertEqual(workers, len(threads))
        for marker, job in enumerate(data["jobs"]):
            scan = snapsecure._get_scan(job["scan_id"])
            self.assertEqual([f"user{marker}@example.com"], [f["value"] for f in scan["findings"]])

    def test_status_json_does_not_expose_finding_values(self):
        def fake_analyze(image, ocr_mode="lite", progress=None):
            findings = [{"type": "Password", "value": "SuperSecret99"}]
            return [], findings, snapsecure.calculate_risk(findings, {}), {"ocr": {}}

        image = np.full((40, 60, 3), 255, dtype=np.uint8)
        png = cv2.imencode(".png", image)[1].tobytes()
        with patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            batch_id, data = self.run_batch([("a.png", png), ("b.png", png)], timeout=30)
        raw = self.client.get(f"/batch/{batch_id}/status").data
        self.assertNotIn(b"SuperSecret99", raw)
        self.assertEqual([{"type": "Password", "count": 1}], data["jobs"][0]["summary"]["finding_types"])
        page = self.client.get(f"/batch/{batch_id}")
        self.assertEqual(200, page.status_code)
        self.assertNotIn(b"SuperSecret99", page.data)

    def test_too_many_files_rejected(self):
        image = cv2.imencode(".png", np.full((10, 10, 3), 255, dtype=np.uint8))[1].tobytes()
        files = [(f"{i}.png", image) for i in range(snapsecure.MAX_BATCH_FILES + 1)]
        response = self.post_files(files)
        self.assertEqual(400, response.status_code)

    def test_oversized_file_rejected_per_file(self):
        def fake_analyze(image, ocr_mode="lite", progress=None):
            return [], [], snapsecure.calculate_risk([], {}), {"ocr": {}}

        small = cv2.imencode(".png", np.full((10, 10, 3), 255, dtype=np.uint8))[1].tobytes()
        big = small + b"\0" * 5000
        with patch.object(snapsecure, "MAX_UPLOAD_FILE_BYTES", 1000), \
                patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            _, data = self.run_batch([("ok.png", small), ("big.png", big)], timeout=30)
            single = self.post_files([("big.png", big)])
        self.assertEqual(["completed", "failed"], [job["status"] for job in data["jobs"]])
        self.assertIn("size limit", data["jobs"][1]["error"])
        self.assertEqual(413, single.status_code)

    def test_path_like_names_are_display_only(self):
        def fake_analyze(image, ocr_mode="lite", progress=None):
            return [], [], snapsecure.calculate_risk([], {}), {"ocr": {}}

        png = cv2.imencode(".png", np.full((10, 10, 3), 255, dtype=np.uint8))[1].tobytes()
        with patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            _, data = self.run_batch(
                [("../../etc/passwd.png", png), ("..\\..\\win.png", png)], timeout=30
            )
        for job in data["jobs"]:
            self.assertNotIn("..", job["name"])
            self.assertNotIn("/", job["name"])
            self.assertNotIn("\\", job["name"])

    def test_invalid_and_unknown_batch_ids(self):
        self.assertEqual(410, self.client.get("/batch/not-a-uuid").status_code)
        self.assertEqual(410, self.client.get("/batch/not-a-uuid/status").status_code)
        unknown = "00000000-0000-4000-8000-000000000000"
        self.assertEqual(410, self.client.get(f"/batch/{unknown}/status").status_code)
        self.assertEqual(410, self.client.get(f"/scan/{unknown}?embed=1").status_code)
        self.assertEqual(410, self.client.get(f"/scan/{unknown}").status_code)

    def test_batch_page_is_a_single_screenshot_viewer(self):
        def fake_analyze(image, ocr_mode="lite", progress=None):
            return [], [], snapsecure.calculate_risk([], {}), {"ocr": {}}

        png = cv2.imencode(".png", np.full((10, 10, 3), 255, dtype=np.uint8))[1].tobytes()
        with patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            batch_id, _ = self.run_batch([(f"{k}.png", png) for k in "ABCD"], timeout=30)
        page = self.client.get(f"/batch/{batch_id}").data
        self.assertIn(b"Screenshot 1 of 4", page)
        self.assertIn(b'id="reviewFrame"', page)
        self.assertIn(b'id="prevButton" disabled', page)
        self.assertNotIn(b'class="card"', page)  # no per-job processing cards
        self.assertEqual(4, page.count(b'"job_id"'))  # upload order kept for navigation

    def test_embedded_review_hides_page_chrome_and_is_frame_protected(self):
        def fake_analyze(image, ocr_mode="lite", progress=None):
            findings = [{"type": "Email", "value": "a@example.com", "bbox": [[1, 1], [8, 1], [8, 8], [1, 8]]}]
            return [], findings, snapsecure.calculate_risk(findings, {}), {"ocr": {}}

        png = cv2.imencode(".png", np.full((20, 20, 3), 255, dtype=np.uint8))[1].tobytes()
        with patch.object(snapsecure, "analyze_image", side_effect=fake_analyze):
            _, data = self.run_batch([("a.png", png), ("b.png", png)], timeout=30)
        scan_id = data["jobs"][0]["scan_id"]
        embedded = self.client.get(f"/scan/{scan_id}?embed=1")
        standalone = self.client.get(f"/scan/{scan_id}")
        self.assertEqual("SAMEORIGIN", embedded.headers["X-Frame-Options"])
        self.assertNotIn(b'class="topbar"', embedded.data)
        self.assertNotIn(b"Start A New Scan", embedded.data)
        self.assertIn(b'class="topbar"', standalone.data)
        self.assertNotIn(b'name="embed"', standalone.data)

    def test_index_allows_multiple_selection(self):
        page = self.client.get("/").data
        self.assertIn(b'name="screenshot"', page)
        self.assertIn(b"multiple", page)


if __name__ == "__main__":
    unittest.main()
