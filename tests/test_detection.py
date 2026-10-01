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

    def test_vertical_address_block_merging(self):
        extracted = [
            word("Flat", 10, 10, 0, 0), word("No", 60, 10, 0, 1), word("402", 95, 10, 0, 2),
            word("Road", 12, 35, 1, 0), word("No", 62, 35, 1, 1), word("12", 95, 35, 1, 2), word("Banjara", 130, 35, 1, 3), word("Hills", 210, 35, 1, 4),
            word("Hyderabad", 10, 60, 2, 0), word("500034", 110, 60, 2, 1),
        ]
        findings = detect_sensitive_data("", extracted=extracted)
        address_findings = [f for f in findings if f["type"] == "NLP Address"]
        self.assertGreaterEqual(len(address_findings), 1)
        merged = address_findings[0]
        self.assertIn("Flat No 402", merged["value"])
        self.assertIn("Road No 12 Banjara Hills", merged["value"])
        self.assertIn("Hyderabad 500034", merged["value"])
        # Check that macro bounding box encompasses all three lines
        bbox = merged["bbox"]
        self.assertEqual(bbox[0][0], 10)  # min_x
        self.assertEqual(bbox[0][1], 10)  # min_y
        self.assertEqual(bbox[2][1], 80)  # max_y (60 + 20)

    def test_aadhaar_slash_boundary_rejection(self):
        # Slashes around 12-digit references (like UPI/UTR/URLs) must not trigger Aadhaar match
        text = "Payment Ref: UPI/CR/412345678901/ICICI or https://bank.com/txn/987654321098"
        findings = detect_sensitive_data(text)
        aadhaar_findings = [f for f in findings if f["type"] == "Aadhaar Number"]
        self.assertEqual(0, len(aadhaar_findings))

        # Real Aadhaar with whitespace or hyphen must still be detected
        valid_text = "My UID is 4123 4567 8901 and another is 9876-5432-1098"
        valid_findings = detect_sensitive_data(valid_text)
        valid_aadhaar = [f for f in valid_findings if f["type"] == "Aadhaar Number"]
        self.assertEqual(2, len(valid_aadhaar))

    def test_hardened_currency_parsing(self):
        text = "Amount Paid: ?5,000.00\nAvailable Balance: -Rs.12,500.50"
        findings = detect_sensitive_data(text)
        amounts = {f["type"]: f["value"] for f in findings if f["type"] in {"Transaction Amount", "Available Balance"}}
        self.assertIn("Transaction Amount", amounts)
        self.assertEqual("₹5,000.00", amounts["Transaction Amount"])
        self.assertIn("Available Balance", amounts)
        self.assertEqual("-Rs.12,500.50", amounts["Available Balance"])

    def test_credit_card_rejects_order_txn_prefixes(self):
        # Order/Txn prefixes must NOT be detected as credit cards
        text = "TXN12345678901234 ORD-1234567890123456 BK 98765432101234 REF12345678901234"
        findings = detect_sensitive_data(text)
        cards = [f for f in findings if f["type"] == "Credit Card"]
        self.assertEqual(0, len(cards))

        # Genuine credit card must still be detected
        card_text = "Card: 4111 2222 3333 4444"
        card_findings = detect_sensitive_data(card_text)
        cards = [f for f in card_findings if f["type"] == "Credit Card"]
        self.assertEqual(1, len(cards))

    def test_pan_ocr_typo_tolerance(self):
        # Allow 'O' in place of '0' for the 4 digits
        text = "PAN: ABCDE12O4F and XYZPQ98O1K"
        findings = detect_sensitive_data(text)
        pans = [f["value"] for f in findings if f["type"] == "PAN Number"]
        self.assertIn("ABCDE12O4F", pans)
        self.assertIn("XYZPQ98O1K", pans)

    def test_travel_and_ecommerce_rules(self):
        text = "Passport: A12 34567, PNR: PNR-1234567890, Order: ORD-ABC123456, Booking: BK-98765432"
        findings = detect_sensitive_data(text)
        types = {f["type"] for f in findings}
        self.assertIn("Passport Number", types)
        self.assertIn("PNR", types)
        self.assertIn("Order ID", types)

    def test_multi_token_bounding_box_union_split_otp(self):
        # RapidOCR splits OTP 531842 into "5318" and "42"
        extracted = [
            word("Your", 10, 10, 0, 0, width=30),
            word("OTP", 45, 10, 0, 1, width=25),
            word("is", 75, 10, 0, 2, width=15),
            word("5318", 95, 10, 0, 3, width=35),
            word("42", 135, 10, 0, 4, width=20),
        ]
        findings = detect_sensitive_data("Your OTP is 5318 42", extracted=extracted)
        otp_findings = [f for f in findings if f["type"] == "OTP" and f.get("bbox")]
        self.assertGreaterEqual(len(otp_findings), 1)
        # Master union bbox must span from 95 (start of 5318) to 155 (135+20, end of 42)
        bbox = otp_findings[0]["bbox"]
        self.assertEqual(bbox[0][0], 95)   # min_x
        self.assertEqual(bbox[1][0], 155)  # max_x

    def test_greedy_right_ward_surname_expansion(self):
        from modules.nlp_analyzer import expand_person_surnames
        # Entity tagged as PERSON: "RAHUL", with adjacent ALL CAPS tokens "KUMAR" and "SINGH"
        findings = [{
            "type": "NLP Person Name",
            "value": "RAHUL",
            "bbox": [[10, 20], [60, 20], [60, 40], [10, 40]],
        }]
        extracted = [
            {"text": "RAHUL", "bbox": [[10, 20], [60, 20], [60, 40], [10, 40]]},
            {"text": "KUMAR", "bbox": [[70, 22], [120, 22], [120, 41], [70, 41]]},
            {"text": "SINGH", "bbox": [[130, 20], [180, 20], [180, 40], [130, 40]]},
        ]
        expanded = expand_person_surnames(findings, extracted)
        self.assertEqual(1, len(expanded))
        self.assertEqual("RAHUL KUMAR SINGH", expanded[0]["value"])
        self.assertEqual(expanded[0]["bbox"][0][0], 10)   # min_x
        self.assertEqual(expanded[0]["bbox"][1][0], 180)  # max_x

    def test_vertical_address_merging_excludes_pure_anchor_label(self):
        # Anchor line: "Shipping Details" (pure anchor label)
        # Address lines below: Flat 402, Banjara Hills, Hyderabad
        extracted = [
            word("Shipping", 10, 10, 0, 0, width=50), word("Details", 65, 10, 0, 1, width=40),
            word("Flat", 10, 40, 1, 0, width=30), word("No", 45, 40, 1, 1, width=20), word("402", 70, 40, 1, 2, width=25),
            word("Banjara", 10, 65, 2, 0, width=50), word("Hills", 65, 65, 2, 1, width=35),
            word("Hyderabad", 12, 90, 3, 0, width=60), word("500034", 75, 90, 3, 1, width=45),
        ]
        findings = detect_sensitive_data("", extracted=extracted)
        address_findings = [f for f in findings if f["type"] == "NLP Address"]
        self.assertGreaterEqual(len(address_findings), 1)
        merged = address_findings[0]
        # The word "Shipping Details" should NOT be in the address value
        self.assertNotIn("Shipping Details", merged["value"])
        self.assertIn("Flat No 402", merged["value"])
        self.assertIn("Banjara Hills", merged["value"])
        self.assertIn("Hyderabad 500034", merged["value"])
        # Bbox min_y must start at 40 (Flat No 402), NOT at 10 (Shipping Details)
        self.assertEqual(merged["bbox"][0][1], 40)
        self.assertEqual(merged["bbox"][2][1], 110)  # max_y (90 + 20)


if __name__ == "__main__":
    unittest.main()
