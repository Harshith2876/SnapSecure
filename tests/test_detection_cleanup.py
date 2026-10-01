import unittest

from modules.detector import detect_sensitive_data
from modules.finding_resolver import normalize_finding_value, resolve_findings
from modules.nlp_analyzer import analyze_nlp
from modules.ocr import merge_ocr_results


BOX = [[10, 10], [300, 10], [300, 50], [10, 50]]


class DetectionCleanupTests(unittest.TestCase):
    def test_overlapping_ocr_email_fragments_merge(self):
        candidates = [
            {"text": "rahul.sharma2002@gmail.com", "bbox": BOX,
             "confidence": 0.92, "engine": "easyocr"},
            {"text": "sharma2002@gmail.com", "bbox": BOX,
             "confidence": 0.75, "engine": "tesseract"},
            {"text": "sharma202@gmail.com", "bbox": BOX,
             "confidence": 0.55, "engine": "tesseract"},
        ]
        merged = merge_ocr_results(candidates)
        self.assertEqual(1, len(merged))
        self.assertEqual("rahul.sharma2002@gmail.com", merged[0]["text"])

    def test_rupee_clue_beats_higher_confidence_wrong_prefix(self):
        candidates = [
            {"text": "71,24,567.89", "bbox": BOX,
             "confidence": 0.68, "engine": "tesseract"},
            {"text": "%1,24,567.89", "bbox": BOX,
             "confidence": 0.41, "engine": "tesseract"},
        ]
        merged = merge_ocr_results(candidates)
        self.assertEqual("%1,24,567.89", merged[0]["text"])

    def test_email_duplicates_collapse_to_complete_email(self):
        values = [
            "rahul.sharmaze0z@gmail.com",
            "comrahul.sharma2e02@gmail.com",
            "sharma2002@gmail.com",
            "sharma202@gmail.com",
            "sharma22@gmail.com",
            "rahul.sharma2002@gmail.com",
        ]
        findings = [
            {"type": "Email", "value": value, "bbox": BOX, "confidence": 0.6}
            for value in values
        ]
        final = resolve_findings(findings)
        self.assertEqual(1, len(final))
        self.assertEqual("rahul.sharma2002@gmail.com", final[0]["value"])

    def test_aadhaar_duplicates_collapse(self):
        findings = [
            {"type": "Aadhaar Number", "value": "123456789012", "bbox": BOX},
            {"type": "Aadhaar Number", "value": "1234 5678 9012", "bbox": BOX,
             "source": "layout_detector", "confidence": 0.84},
        ]
        final = resolve_findings(findings)
        self.assertEqual(1, len(final))
        self.assertEqual("1234 5678 9012", final[0]["value"])

    def test_credit_card_duplicates_collapse(self):
        findings = [
            {"type": "Credit Card", "value": "4111111111111111", "bbox": BOX},
            {"type": "Credit Card", "value": "4111 1111 1111 1111", "bbox": BOX},
        ]
        self.assertEqual(1, len(resolve_findings(findings)))

    def test_aadhaar_substring_inside_card_is_removed(self):
        findings = [
            {"type": "Credit Card", "value": "4111 1234 5678 9012"},
            {"type": "Aadhaar Number", "value": "1234 5678 9012"},
        ]
        final = resolve_findings(findings)
        self.assertEqual(["Credit Card"], [finding["type"] for finding in final])

    def test_available_balance_on_next_line(self):
        findings = detect_sensitive_data("Available Balance:\n₹1,24,567.89")
        balances = [item for item in findings if item["type"] == "Available Balance"]
        self.assertEqual(1, len(balances))
        self.assertEqual("₹1,24,567.89", balances[0]["value"])

    def test_bank_account_heading_is_not_nlp_organization(self):
        findings = analyze_nlp("Bank Account:")["findings"]
        self.assertFalse(any(item["type"] == "NLP Organization" for item in findings))

    def test_final_values_are_unique(self):
        findings = [
            {"type": "Email", "value": "a@example.com", "bbox": BOX},
            {"type": "Email", "value": "a@example.com", "bbox": BOX},
            {"type": "Aadhaar Number", "value": "1234 5678 9012", "bbox": BOX},
            {"type": "Aadhaar Number", "value": "123456789012", "bbox": BOX},
        ]
        final = resolve_findings(findings)
        normalized = [normalize_finding_value(item["value"]) for item in final]
        self.assertEqual(len(normalized), len(set(normalized)))

    def test_macro_containment_suppression(self):
        # Macro container: a full line match [0, 0] to [500, 30]
        macro_line = {
            "type": "ML Sensitive Context",
            "value": "Paid INR 5,000 to merchant on 15/08/2023",
            "bbox": [[0, 0], [500, 0], [500, 30], [0, 30]],
            "source": "ml_classifier",
            "confidence": 0.8,
        }
        # Granular micro box 1: INR 5,000 [50, 0] to [150, 30] inside macro
        micro_amount = {
            "type": "Transaction Amount",
            "value": "INR 5,000",
            "bbox": [[50, 0], [150, 0], [150, 30], [50, 30]],
            "source": "rules",
            "confidence": 0.95,
        }
        # Granular micro box 2: Date 15/08/2023 [300, 0] to [420, 30] inside macro
        micro_date = {
            "type": "Date of Birth",
            "value": "15/08/2023",
            "bbox": [[300, 0], [420, 0], [420, 30], [300, 30]],
            "source": "rules",
            "confidence": 0.95,
        }
        resolved = resolve_findings([macro_line, micro_amount, micro_date])
        types = {f["type"] for f in resolved}
        self.assertIn("Transaction Amount", types)
        self.assertIn("Date of Birth", types)
        self.assertNotIn("ML Sensitive Context", types)

    def test_source_priority_hierarchy(self):
        # High IoU overlap between regex detection and NER detection
        box = [[100, 100], [200, 100], [200, 130], [100, 130]]
        regex_finding = {
            "type": "UPI ID",
            "value": "user@okaxis",
            "bbox": box,
            "source": "regex",
            "confidence": 0.85,
        }
        nlp_finding = {
            "type": "NLP Organization",
            "value": "user@okaxis",
            "bbox": box,
            "source": "nlp",
            "confidence": 0.90,
        }
        resolved = resolve_findings([regex_finding, nlp_finding])
        self.assertEqual(1, len(resolved))
        self.assertEqual("UPI ID", resolved[0]["type"])


if __name__ == "__main__":
    unittest.main()
