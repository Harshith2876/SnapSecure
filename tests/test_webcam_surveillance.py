"""
Unit tests for webcam surveillance backwards compatibility.
"""

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app import app
from modules.webcam_surveillance import (
    _camera_lock,
    async_bystander_check,
    capture_single_webcam_frame,
    check_for_bystanders,
    detect_faces_in_frame,
    get_surveillance_state,
    is_collab_mode,
    set_collab_mode,
    toggle_collab_mode,
)


class TestWebcamSurveillanceCompat(unittest.TestCase):
    def setUp(self):
        set_collab_mode(False)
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
        if _camera_lock.locked():
            try:
                _camera_lock.release()
            except RuntimeError:
                pass

    def test_collab_mode_toggle(self):
        self.assertFalse(is_collab_mode())
        state = toggle_collab_mode()
        self.assertTrue(state)
        self.assertTrue(is_collab_mode())
        state = toggle_collab_mode()
        self.assertFalse(state)

    def test_bystander_check_multiple_faces_strict(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        set_collab_mode(False)
        with patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 2, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": True}):
            res = check_for_bystanders(frame_override=dummy_frame)
            self.assertTrue(res["surfer_detected"])
            self.assertEqual("alert_triggered", res["status"])
            self.assertEqual("blur", res["action"])

    def test_bystander_check_multiple_faces_collab(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        set_collab_mode(True)
        with patch("src.surveillance.camera_trigger.detect_faces", return_value={"count": 2, "faces": [], "primary_face": None, "secondary_faces": [], "surfer_detected": True}):
            res = check_for_bystanders(frame_override=dummy_frame)
            self.assertTrue(res["surfer_detected"])
            self.assertEqual("multi_face_bypassed_collab_mode", res["status"])
            self.assertEqual("none", res["action"])


if __name__ == "__main__":
    unittest.main()
