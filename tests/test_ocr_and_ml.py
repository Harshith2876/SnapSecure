"""Unit tests for OCR coordinate padding/merging, IoU/IoA deduplication, local ML classifier, and OS hooks."""

import tempfile
import unittest
from pathlib import Path

from modules.finding_resolver import calculate_ioa, calculate_iou, resolve_findings
from modules.masker import match_findings_to_regions
from modules.ml_classifier import (
    DEFAULT_MODEL_PATH,
    classify_sensitivity,
    load_classifier,
    save_classifier,
    train_classifier_model,
)
from modules.ocr import _convert_rapidocr_result, merge_ocr_results
from modules.os_surveillance import (
    get_root_hwnd,
    reset_notification_cooldowns,
    set_window_display_affinity,
    show_ghost_hud,
    show_privacy_shield,
)


class CoordinatePaddingAndMergingTests(unittest.TestCase):
    def test_edge_clamped_padding_preserves_right_and_bottom_bounds(self):
        raw = [[[[2, 10], [100, 10], [100, 30], [2, 30]], "482913", 0.99]]
        items = _convert_rapidocr_result(raw, img_w=200.0, img_h=100.0)
        self.assertEqual(1, len(items))
        bbox = items[0]["bbox"]
        self.assertEqual([0.0, 7.0], bbox[0])
        self.assertEqual([106.0, 33.0], bbox[2])

    def test_multi_token_padding_does_not_drop_tokens_in_merge(self):
        raw = [[[[10, 10], [210, 10], [210, 30], [10, 30]], "OTP 482913", 0.98]]
        items = _convert_rapidocr_result(raw, img_w=300.0, img_h=100.0)
        self.assertEqual(2, len(items))
        merged = merge_ocr_results(items)
        self.assertEqual(["OTP", "482913"], [m["text"] for m in merged])

    def test_single_token_substring_slicing_excludes_label(self):
        tokens = [
            {
                "text": "OTP:482913",
                "bbox": [[10, 10], [110, 10], [110, 30], [10, 30]],
                "line_key": (0, 0, 0),
                "word_index": 0,
            }
        ]
        regions = match_findings_to_regions(tokens, [{"type": "OTP", "value": "482913"}])
        self.assertEqual(1, len(regions))
        x1, _y1, x2, _y2 = regions[0]["bbox"]
        self.assertGreaterEqual(x1, 48)
        self.assertLessEqual(x2, 110)


class SpatialDeduplicationTests(unittest.TestCase):
    def test_iou_and_ioa_metrics(self):
        outer = [[0, 0], [100, 0], [100, 40], [0, 40]]
        inner = [[20, 5], [70, 5], [70, 35], [20, 35]]
        self.assertAlmostEqual(1.0, calculate_ioa(inner, outer), places=5)
        iou = calculate_iou(inner, outer)
        self.assertGreater(iou, 0.30)
        self.assertLess(iou, 0.45)

    def test_same_type_containment_keeps_fuller_entity(self):
        outer = [[10, 10], [240, 10], [240, 35], [10, 35]]
        inner = [[90, 12], [170, 12], [170, 33], [90, 33]]
        resolved = resolve_findings(
            [
                {"type": "NLP Person Name", "value": "Podduturi Harshith Reddy", "bbox": outer, "source": "gliner"},
                {"type": "NLP Person Name", "value": "Harshith", "bbox": inner, "source": "spacy"},
            ]
        )
        self.assertEqual(1, len(resolved))
        self.assertEqual("Podduturi Harshith Reddy", resolved[0]["value"])


class LocalMLClassifierTests(unittest.TestCase):
    def test_offline_train_save_and_load_round_trip(self):
        model = train_classifier_model()
        self.assertIsNotNone(model)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "clf.pkl"
            save_classifier(model, artifact)
            loaded = load_classifier(artifact)
            self.assertIsNotNone(loaded)
            probs = loaded.predict_proba(["Your OTP is 482913"])[0]
            self.assertEqual(2, len(probs))

    def test_default_artifact_and_scoring(self):
        self.assertIsNotNone(load_classifier(DEFAULT_MODEL_PATH))
        sensitive = classify_sensitivity("Your OTP verification code is 482913")
        normal = classify_sensitivity("The meeting room schedule is posted")
        self.assertEqual("sensitive", sensitive["label"])
        self.assertEqual("normal", normal["label"])
        self.assertGreater(sensitive["confidence"], normal["confidence"])


class OSSurveillanceTests(unittest.TestCase):
    def test_invalid_hwnd_and_cooldowns(self):
        self.assertIsNone(get_root_hwnd(None))
        self.assertIsNone(get_root_hwnd(-1))
        self.assertFalse(set_window_display_affinity(None))

        reset_notification_cooldowns()
        self.assertTrue(show_ghost_hud("Mode", "Strict", cooldown_seconds=5.0))
        self.assertFalse(show_ghost_hud("Mode", "Strict", cooldown_seconds=5.0))
        self.assertTrue(show_privacy_shield("Alert", "Bystander", cooldown_seconds=5.0))
        self.assertFalse(show_privacy_shield("Alert", "Bystander", cooldown_seconds=5.0))


if __name__ == "__main__":
    unittest.main()
