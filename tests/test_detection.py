import unittest

from modules.custom_rules import detect_custom_rules, infer_regex_from_examples
from modules.detector import detect_sensitive_data, extract_email_candidates
from modules.finding_resolver import resolve_findings
from modules.layout_detector import detect_layout_sensitive_data
from modules.riskScore import calculate_risk


def word(text, x, y, line, index=0, width=None):
    width = width or max(20, len(text) * 9)
    return {
        "text": text,
        "bbox": [[x, y], [x + width, y], [x + width, y + 20], [x, y + 20]],
        "confidence": 0.95,
        "engine": "test",
        "line_key": (0, 0, line),
        "word_index": index,
    }


class DetectionTests(unittest.TestCase):
    def test_credit_card_suppresses_embedded_aadhaar(self):
        text = "Card 4111 1111 1111 1111"
        findings = resolve_findings(detect_sensitive_data(text))
        self.assertIn("Credit Card", {finding["type"] for finding in findings})
        self.assertNotIn("Aadhaar Number", {finding["type"] for finding in findings})

    def test_real_aadhaar_is_preserved(self):
        findings = resolve_findings(detect_sensitive_data("UID 1234 5678 9012"))
        self.assertIn("Aadhaar Number", {finding["type"] for finding in findings})

    def test_email_ocr_repairs(self):
        cases = {
            "kalkireddy11@gmail.comm": "kalkireddy11@gmail.com",
            "kalkireddy11 @ gmail . com": "kalkireddy11@gmail.com",
            "kalki reddy11@gmail.com": "kalkireddy11@gmail.com",
            "kalkireddy1 1 @ gmail . com": "kalkireddy11@gmail.com",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertIn(expected, extract_email_candidates(source))

    def test_otp_below_heading(self):
        extracted = [word("OTP", 10, 10, 0), word("482913", 12, 170, 1)]
        findings = detect_layout_sensitive_data(extracted)
        self.assertTrue(any(item["type"] == "OTP" and item["value"] == "482913" for item in findings))

    def test_transaction_id_below_heading(self):
        extracted = [
            word("Transaction", 10, 10, 0, 0), word("ID", 115, 10, 0, 1),
            word("UTR9AB123456", 12, 145, 1),
        ]
        findings = detect_layout_sensitive_data(extracted)
        self.assertTrue(any(item["type"] == "Transaction ID" for item in findings))

    def test_name_categories_merge(self):
        findings = resolve_findings([
            {"type": "Sensitive Info Name", "value": "Ramesh Kumar"},
            {"type": "NLP Person Name", "value": "Ramesh Kumar", "source": "nlp"},
        ])
        self.assertEqual(1, len(findings))
        self.assertEqual("NLP Person Name", findings[0]["type"])

    def test_risk_decreases_after_masking(self):
        findings = [
            {"type": "Credit Card", "value": "4111111111111111"},
            {"type": "Email", "value": "a@example.com"},
        ]
        original = calculate_risk(findings)
        masked = calculate_risk(findings, masked_indices=[0])
        self.assertLess(masked["current_score"], original["current_score"])
        self.assertEqual(1, masked["masked_count"])

        context = {
            "categories": ["Authentication"],
            "ml": {"label": "sensitive", "confidence": 0.9},
            "hybrid_score_boost": 1,
        }
        otp_only = [{"type": "OTP", "value": "482913"}]
        fully_masked = calculate_risk(otp_only, context, masked_indices=[0])
        self.assertLessEqual(fully_masked["current_score"], 1)

    def test_custom_rule_detection_and_weight(self):
        regex = infer_regex_from_examples(["EMP12345", "EMP67890"])
        self.assertEqual(r"\bEMP[0-9]{5}\b", regex)
        rule = {
            "id": "employee_id", "label": "Employee ID", "keywords": ["employee id"],
            "regex": regex, "weight": 3, "priority": 60, "enabled": True,
        }
        extracted = [word("Employee", 10, 10, 0, 0), word("ID", 90, 10, 0, 1), word("EMP12345", 120, 10, 0, 2)]
        findings = detect_custom_rules("Employee ID EMP12345", extracted, [rule])
        self.assertEqual("Custom: Employee ID", findings[0]["type"])
        self.assertGreaterEqual(calculate_risk(findings)["original_score"], 3)


if __name__ == "__main__":
    unittest.main()
