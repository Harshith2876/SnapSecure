import io
import re
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import app as snapsecure


class UIImprovementsTests(unittest.TestCase):
    def setUp(self):
        snapsecure.app.config["TESTING"] = True
        self.client = snapsecure.app.test_client()

    def _create_test_image(self, width, height, text_items):
        img = np.full((height, width, 3), 255, dtype=np.uint8)
        extracted = []
        for i, (text, x, y, w, h) in enumerate(text_items):
            cv2.putText(img, text, (x, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            extracted.append({
                "text": text,
                "bbox": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                "confidence": 95,
                "line_key": ("line", y // 20),
                "word_index": i,
            })
        ok, encoded = cv2.imencode(".png", img)
        return img, extracted, encoded.tobytes()

    def test_portrait_image_with_findings(self):
        # 1080w x 2400h portrait phone screenshot
        text_items = [
            ("user@example.com", 100, 400, 300, 40),
            ("9876543210", 100, 800, 200, 40),
            ("ABCD1234E", 100, 1200, 220, 40),
        ]
        img, extracted, png_bytes = self._create_test_image(1080, 2400, text_items)
        findings = [
            {"type": "Email", "value": "user@example.com", "bbox": [[100, 400], [400, 400], [400, 440], [100, 440]]},
            {"type": "Phone Number", "value": "9876543210", "bbox": [[100, 800], [300, 800], [300, 840], [100, 840]]},
            {"type": "PAN Number", "value": "ABCD1234E", "bbox": [[100, 1200], [320, 1200], [320, 1240], [100, 1240]]},
        ]
        risk = {
            "risk_level": "High Risk", "score_reduction": 0, "original_score": 85,
            "current_score": 85, "masked_count": 0, "remaining_count": 3, "color": "red",
        }
        context = {"ocr": {"label": "Tesseract"}}

        with patch("app.analyze_image", return_value=(extracted, findings, risk, context)):
            resp = self.client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(png_bytes), "portrait.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertIn('data-natural-width="1080"', html)
            self.assertIn('data-natural-height="2400"', html)
            self.assertIn("finding-overlay", html)
            self.assertIn('data-finding-index="0"', html)
            self.assertIn('data-finding-index="1"', html)
            self.assertIn('data-finding-index="2"', html)

    def test_landscape_image_with_findings(self):
        # 1920w x 1080h landscape screenshot
        text_items = [("test@snapsecure.local", 200, 300, 350, 40)]
        img, extracted, png_bytes = self._create_test_image(1920, 1080, text_items)
        findings = [
            {"type": "Email", "value": "test@snapsecure.local", "bbox": [[200, 300], [550, 300], [550, 340], [200, 340]]}
        ]
        risk = {
            "risk_level": "Medium Risk", "score_reduction": 0, "original_score": 45,
            "current_score": 45, "masked_count": 0, "remaining_count": 1, "color": "orange",
        }
        context = {"ocr": {"label": "Tesseract"}}

        with patch("app.analyze_image", return_value=(extracted, findings, risk, context)):
            resp = self.client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(png_bytes), "landscape.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertIn('data-natural-width="1920"', html)
            self.assertIn('data-natural-height="1080"', html)

    def test_square_and_large_images(self):
        # 3000 x 3000 large square image
        text_items = [("admin@snap.internal", 500, 500, 400, 50)]
        img, extracted, png_bytes = self._create_test_image(3000, 3000, text_items)
        findings = [
            {"type": "Email", "value": "admin@snap.internal", "bbox": [[500, 500], [900, 500], [900, 550], [500, 550]]}
        ]
        risk = {
            "risk_level": "Medium Risk", "score_reduction": 0, "original_score": 45,
            "current_score": 45, "masked_count": 0, "remaining_count": 1, "color": "orange",
        }
        context = {"ocr": {"label": "Tesseract"}}

        with patch("app.analyze_image", return_value=(extracted, findings, risk, context)):
            resp = self.client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(png_bytes), "square_large.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertIn('data-natural-width="3000"', html)
            self.assertIn('data-natural-height="3000"', html)

    def test_click_redaction_and_sequential_toggling(self):
        text_items = [("user1@example.com", 50, 100, 200, 30), ("user2@example.com", 50, 200, 200, 30)]
        img, extracted, png_bytes = self._create_test_image(800, 600, text_items)
        findings = [
            {"type": "Email", "value": "user1@example.com", "bbox": [[50, 100], [250, 100], [250, 130], [50, 130]]},
            {"type": "Email", "value": "user2@example.com", "bbox": [[50, 200], [250, 200], [250, 230], [50, 230]]},
        ]
        risk = {
            "risk_level": "High Risk", "score_reduction": 0, "original_score": 80,
            "current_score": 80, "masked_count": 0, "remaining_count": 2, "color": "red",
        }
        context = {"ocr": {"label": "Tesseract"}}

        with patch("app.analyze_image", return_value=(extracted, findings, risk, context)):
            resp = self.client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(png_bytes), "test.png")},
                content_type="multipart/form-data",
            )
            html = resp.data.decode("utf-8")
            scan_id = re.search(r'name="scan_id" value="([^"]+)"', html).group(1)

        # 1. Redact finding 0
        resp1 = self.client.post(
            "/redact",
            data={"scan_id": scan_id, "action": "single", "finding_index": "0", "selected_indices": []},
        )
        self.assertEqual(resp1.status_code, 200)
        html1 = resp1.data.decode("utf-8")
        self.assertIn('name="selected_indices" value="0"', html1)

        # 2. Redact finding 1 sequentially
        resp2 = self.client.post(
            "/redact",
            data={"scan_id": scan_id, "action": "single", "finding_index": "1", "selected_indices": ["0"]},
        )
        self.assertEqual(resp2.status_code, 200)
        html2 = resp2.data.decode("utf-8")
        self.assertIn('name="selected_indices" value="0"', html2)
        self.assertIn('name="selected_indices" value="1"', html2)

        # 3. Toggle finding 0 (restore)
        resp3 = self.client.post(
            "/redact",
            data={"scan_id": scan_id, "action": "single", "finding_index": "0", "selected_indices": ["0", "1"]},
        )
        self.assertEqual(resp3.status_code, 200)
        html3 = resp3.data.decode("utf-8")
        self.assertNotIn('name="selected_indices" value="0"', html3)
        self.assertIn('name="selected_indices" value="1"', html3)

        # 4. Redact All
        resp_all = self.client.post(
            "/redact",
            data={"scan_id": scan_id, "action": "all", "selected_indices": ["1"]},
        )
        self.assertEqual(resp_all.status_code, 200)
        html_all = resp_all.data.decode("utf-8")
        self.assertIn('name="selected_indices" value="0"', html_all)
        self.assertIn('name="selected_indices" value="1"', html_all)

        # 5. Clear All
        resp_clear = self.client.post(
            "/redact",
            data={"scan_id": scan_id, "action": "clear"},
        )
        self.assertEqual(resp_clear.status_code, 200)
        html_clear = resp_clear.data.decode("utf-8")
        self.assertNotIn('name="selected_indices"', html_clear)

        # 6. Download
        resp_dl = self.client.post("/download", data={"scan_id": scan_id})
        self.assertEqual(resp_dl.status_code, 200)
        self.assertEqual(resp_dl.mimetype, "image/png")
        self.assertTrue(len(resp_dl.data) > 0)

    def test_coordinate_mapping_accuracy(self):
        # Original image 3000 x 5000
        nat_w, nat_h = 3000, 5000
        # Displayed rendered geometry in viewport e.g. 300 x 500
        rend_w, rend_h = 300, 500
        # Finding bbox in original coords
        f_bbox = [1000, 2000, 1600, 2400]  # x1, y1, x2, y2

        # Click at displayed coordinate (130, 220) relative to image
        click_disp_x, click_disp_y = 130, 220
        orig_x = click_disp_x * (nat_w / rend_w)
        orig_y = click_disp_y * (nat_h / rend_h)

        self.assertEqual(orig_x, 1300)
        self.assertEqual(orig_y, 2200)
        self.assertTrue(f_bbox[0] <= orig_x <= f_bbox[2])
        self.assertTrue(f_bbox[1] <= orig_y <= f_bbox[3])

        # Click outside (10, 10)
        click_out_x, click_out_y = 10, 10
        out_orig_x = click_out_x * (nat_w / rend_w)
        out_orig_y = click_out_y * (nat_h / rend_h)
        self.assertFalse(f_bbox[0] <= out_orig_x <= f_bbox[2])

    def test_overlay_inverse_zindex_and_click_isolation(self):
        text_items = [
            ("Macro Transaction Line Description", 100, 100, 800, 50),
            ("INR 5,000", 120, 100, 100, 50),
        ]
        img, extracted, png_bytes = self._create_test_image(1920, 1080, text_items)
        findings = [
            {"type": "Transaction ID", "value": "Macro Transaction Line Description", "bbox": [[100, 100], [900, 100], [900, 150], [100, 150]]},
            {"type": "Transaction Amount", "value": "INR 5,000", "bbox": [[120, 100], [220, 100], [220, 150], [120, 150]]},
        ]
        risk = {
            "risk_level": "Medium Risk", "score_reduction": 0, "original_score": 50,
            "current_score": 50, "masked_count": 0, "remaining_count": 2, "color": "orange",
        }
        context = {"ocr": {"label": "RapidOCR ONNX"}}

        with patch("app.analyze_image", return_value=(extracted, findings, risk, context)):
            resp = self.client.post(
                "/upload",
                data={"screenshot": (io.BytesIO(png_bytes), "test_zindex.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertIn("z-index:", html)
            self.assertIn("stopPropagation", html)
            self.assertIn("preventDefault", html)


if __name__ == "__main__":
    unittest.main()
