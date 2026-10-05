"""
Unit tests for Event-Driven Shoulder Surfer Detection, Camera Trigger,
and Collaboration Mode (Team Mode).
"""

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app import app
from src.surveillance.camera_trigger import (
    _camera_lock,
    _last_trigger_times,
    async_capture_and_check_surfer,
    capture_and_check_surfer,
    capture_single_camera_frame,
    clear_incident_log,
    detect_faces,
    get_incident_log,
    get_surveillance_state,
    is_collab_mode,
    set_collab_mode,
    toggle_collab_mode,
    DEBOUNCE_COOLDOWN_SECONDS,
)


class TestCameraTriggerAndCollabMode(unittest.TestCase):
    def setUp(self):
        set_collab_mode(False)
        clear_incident_log()
        _last_trigger_times.clear()
        for _ in range(50):
            if not _camera_lock.locked():
                break
            time.sleep(0.01)
        if _camera_lock.locked():
            try:
                _camera_lock.release()
            except RuntimeError:
                pass

    def tearDown(self):
        set_collab_mode(False)
        clear_incident_log()
        _last_trigger_times.clear()
        if _camera_lock.locked():
            try:
                _camera_lock.release()
            except RuntimeError:
                pass

    # 1. State Management & Toggle
    def test_collab_mode_toggle_and_set(self):
        self.assertFalse(is_collab_mode())

        # Toggle to True
        new_state = toggle_collab_mode()
        self.assertTrue(new_state)
        self.assertTrue(is_collab_mode())

        # Toggle to False
        new_state = toggle_collab_mode()
        self.assertFalse(new_state)
        self.assertFalse(is_collab_mode())

        # Explicit set
        set_collab_mode(True)
        self.assertTrue(is_collab_mode())
        set_collab_mode(False)
        self.assertFalse(is_collab_mode())

    # 2. Hardware Conservation & Clean Camera Lifecycle
    def test_camera_hardware_conservation_single_frame_and_immediate_release(self):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, dummy_frame)

        with patch("cv2.VideoCapture", return_value=mock_cap) as mock_video_capture:
            frame = capture_single_camera_frame()
            self.assertIsNotNone(frame)
            # Camera device must be released immediately in finally block to turn off LED
            mock_cap.release.assert_called_once()
            # Verify read was called exactly once (single frame capture)
            mock_cap.read.assert_called_once()

    def test_camera_lock_concurrency_prevention(self):
        _camera_lock.acquire()
        try:
            res = capture_and_check_surfer(event_type="test_concurrency")
            self.assertEqual("camera_busy", res["status"])
            self.assertFalse(res["surfer_detected"])
            self.assertEqual("none", res["action"])
        finally:
            _camera_lock.release()

    # 3. Face Detection in-memory
    def test_detect_faces_empty_frame(self):
        res = detect_faces(None)
        self.assertEqual(0, res["count"])
        self.assertFalse(res["surfer_detected"])

        res2 = detect_faces(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertEqual(0, res2["count"])
        self.assertFalse(res2["surfer_detected"])

    def test_detect_faces_mock_single_and_multiple(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cascade = MagicMock()
        mock_cascade.empty.return_value = False

        # Single face detected
        mock_cascade.detectMultiScale.return_value = [(100, 100, 80, 80)]
        with patch("src.surveillance.camera_trigger._get_face_cascade", return_value=mock_cascade):
            res_single = detect_faces(dummy_frame)
            self.assertEqual(1, res_single["count"])
            self.assertFalse(res_single["surfer_detected"])
            self.assertIsNotNone(res_single["primary_face"])
            self.assertEqual(0, len(res_single["secondary_faces"]))

        # Multiple faces detected (bystander over shoulder)
        mock_cascade.detectMultiScale.return_value = [
            (100, 100, 120, 120),  # Primary user (large)
            (350, 80, 50, 50),     # Secondary bystander in background/peripheral
        ]
        with patch("src.surveillance.camera_trigger._get_face_cascade", return_value=mock_cascade):
            res_multi = detect_faces(dummy_frame)
            self.assertEqual(2, res_multi["count"])
            self.assertTrue(res_multi["surfer_detected"])
            self.assertIsNotNone(res_multi["primary_face"])
            self.assertEqual(1, len(res_multi["secondary_faces"]))

    # 4. Strict Privacy Mode vs Collaboration Mode Behavior
    def test_strict_mode_triggers_alert_and_blur_when_multiple_faces(self):
        set_collab_mode(False)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        mock_detection = {
            "count": 2,
            "faces": [{"x": 10, "y": 10, "w": 100, "h": 100, "area": 10000}, {"x": 200, "y": 50, "w": 40, "h": 40, "area": 1600}],
            "primary_face": {"x": 10, "y": 10, "w": 100, "h": 100, "area": 10000},
            "secondary_faces": [{"x": 200, "y": 50, "w": 40, "h": 40, "area": 1600}],
            "surfer_detected": True,
        }

        with patch("src.surveillance.camera_trigger.detect_faces", return_value=mock_detection):
            res = capture_and_check_surfer(event_type="pii_output_mount", frame_override=dummy_frame)
            self.assertTrue(res["surfer_detected"])
            self.assertEqual(2, res["face_count"])
            self.assertFalse(res["collab_mode"])
            self.assertEqual("alert_triggered", res["status"])
            self.assertEqual("blur", res["action"])

            # Verify high-severity incident logged
            log = get_incident_log()
            self.assertEqual(1, len(log))
            self.assertEqual("high", log[0]["severity"])
            self.assertEqual("pii_output_mount", log[0]["event_type"])
            self.assertEqual("alert_triggered", log[0]["status"])

    def test_collab_mode_suppresses_alerts_and_blur_when_multiple_faces(self):
        set_collab_mode(True)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        mock_detection = {
            "count": 3,
            "faces": [{"x": 10, "y": 10, "w": 100, "h": 100, "area": 10000}],
            "primary_face": {"x": 10, "y": 10, "w": 100, "h": 100, "area": 10000},
            "secondary_faces": [],
            "surfer_detected": True,
        }

        with patch("src.surveillance.camera_trigger.detect_faces", return_value=mock_detection):
            res = capture_and_check_surfer(event_type="watchdog_notification_click", frame_override=dummy_frame)
            self.assertTrue(res["surfer_detected"])
            self.assertEqual(3, res["face_count"])
            self.assertTrue(res["collab_mode"])
            self.assertEqual("multi_face_bypassed_collab_mode", res["status"])
            self.assertEqual("none", res["action"])  # Blur suppressed

            # Verify low-priority telemetry logged
            log = get_incident_log()
            self.assertEqual(1, len(log))
            self.assertEqual("low", log[0]["severity"])
            self.assertEqual("watchdog_notification_click", log[0]["event_type"])
            self.assertEqual("multi_face_bypassed_collab_mode", log[0]["status"])

    # 5. Core Trigger 1: Watchdog Notification Click
    def test_watchdog_notification_click_event(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 1, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": False}):
            res = capture_and_check_surfer(event_type="watchdog_notification_click", frame_override=dummy_frame)
            self.assertEqual("watchdog_notification_click", res["event_type"])
            self.assertEqual("safe", res["status"])
            self.assertEqual("none", res["action"])

    # 6. Core Trigger 2: PII Output Mount
    def test_pii_output_mount_event(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 1, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": False}):
            res = capture_and_check_surfer(event_type="pii_output_mount", frame_override=dummy_frame)
            self.assertEqual("pii_output_mount", res["event_type"])
            self.assertEqual("safe", res["status"])
            self.assertEqual("none", res["action"])

    # 7. Core Trigger 3: Carousel Navigation & 1.5s Debounce
    def test_carousel_navigation_debounce_cooldown(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_detection = {"count": 1, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": False}

        with patch("src.surveillance.camera_trigger.detect_faces", return_value=mock_detection):
            # First call: executes normally
            res1 = capture_and_check_surfer(event_type="carousel_navigation", frame_override=dummy_frame)
            self.assertEqual("safe", res1["status"])
            self.assertFalse(res1.get("bypassed", False))

            # Immediate second call (< 1.5s): debounced!
            res2 = capture_and_check_surfer(event_type="carousel_navigation", frame_override=dummy_frame)
            self.assertEqual("debounced", res2["status"])
            self.assertTrue(res2["bypassed"])
            self.assertEqual("none", res2["action"])

            # Simulate 1.6s elapsed
            _last_trigger_times["carousel_navigation"] = time.time() - 2.0
            res3 = capture_and_check_surfer(event_type="carousel_navigation", frame_override=dummy_frame)
            self.assertEqual("safe", res3["status"])
            self.assertFalse(res3.get("bypassed", False))

    # 8. Async Execution
    def test_async_capture_and_check_surfer(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        completed = threading.Event()
        callback_res = {}

        def _on_done(result):
            callback_res.update(result)
            completed.set()

        with patch("src.surveillance.camera_trigger.capture_single_camera_frame", return_value=dummy_frame), \
             patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 0, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": False}):
            th = async_capture_and_check_surfer(event_type="async_test", callback=_on_done)
            self.assertTrue(th.is_alive() or completed.is_set())
            completed.wait(timeout=2.0)
            self.assertTrue(completed.is_set())
            self.assertEqual("async_test", callback_res.get("event_type"))
            self.assertEqual("safe", callback_res.get("status"))

    # 9. Flask API Endpoints
    def test_flask_surveillance_endpoints(self):
        client = app.test_client()

        # 1. Collab Status
        res = client.get("/api/surveillance/collab_status")
        self.assertEqual(200, res.status_code)
        data = res.get_json()
        self.assertFalse(data["collab_mode"])

        # 2. Toggle Collab Mode
        res = client.post("/api/surveillance/toggle_collab")
        self.assertEqual(200, res.status_code)
        data = res.get_json()
        self.assertTrue(data["collab_mode"])

        # 3. Set Collab Mode
        res = client.post("/api/surveillance/set_collab", json={"collab_mode": False})
        self.assertEqual(200, res.status_code)
        data = res.get_json()
        self.assertFalse(data["collab_mode"])

        # 4. Camera Event endpoint
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("src.surveillance.camera_trigger.capture_single_camera_frame", return_value=dummy_frame), \
             patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 1, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": False}):
            res = client.post("/api/surveillance/camera_event", json={"event_type": "pii_output_mount"})
            self.assertEqual(200, res.status_code)
            data = res.get_json()
            self.assertEqual("pii_output_mount", data["event_type"])
            self.assertEqual("safe", data["status"])

        # 5. Incident Log endpoint
        res = client.get("/api/surveillance/incident_log")
        self.assertEqual(200, res.status_code)
        data = res.get_json()
        self.assertIn("incidents", data)

        # 6. Webcam status
        res = client.get("/api/surveillance/webcam_status")
        self.assertEqual(200, res.status_code)
        data = res.get_json()
        self.assertIn("collab_mode", data)

    # 10. YuNet & Rapid Warmup Enhancements
    def test_yunet_detector_initialization_and_inference(self):
        from src.surveillance.camera_trigger import _get_yunet_detector
        detector = _get_yunet_detector()
        self.assertIsNotNone(detector)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detect_faces(dummy_frame)
        self.assertIn("count", res)
        self.assertIn("faces", res)
        self.assertIn("surfer_detected", res)
        self.assertEqual(0, res["count"])

    def test_camera_warmup_grab_called(self):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, dummy_frame)

        with patch("cv2.VideoCapture", return_value=mock_cap):
            frame = capture_single_camera_frame()
            self.assertIsNotNone(frame)
            self.assertEqual(2, mock_cap.grab.call_count)
            mock_cap.read.assert_called_once()
            mock_cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()

