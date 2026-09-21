import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import app as snapsecure


class PrivacyFlowTests(unittest.TestCase):
    def test_upload_uses_random_memory_scan_and_no_upload_route(self):
        image = np.full((80, 160, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        analysis = (
            [],
            [],
            {"original_score": 0, "current_score": 0, "score": 0,
             "risk_level": "No Risk", "color": "green", "masked_count": 0,
             "remaining_count": 0, "score_reduction": 0, "context_boost": 0,
             "original_context_boost": 0},
            {"ocr": {"label": "test OCR"}, "ml": {}},
        )
        client = snapsecure.app.test_client()
        with patch.object(snapsecure, "analyze_image", return_value=analysis):
            response = client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(encoded.tobytes()), "private-name.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(200, response.status_code)
        self.assertNotIn(b"private-name.png", response.data)
        self.assertIn(b"/scan/", response.data)
        self.assertEqual(404, client.get("/uploads/private-name.png").status_code)


if __name__ == "__main__":
    unittest.main()
