"""Unit tests for core/clipboard.py (Production-Ready Dual-Path Clipboard Guard)."""

import hashlib
import time
from unittest.mock import MagicMock, patch

from PIL import Image
import pytest

from core.clipboard import (
    CANARY_KEY,
    PROTECTED_KEY_PLACEHOLDER,
    ClipboardGuard,
    ImageDedupCache,
    calculate_verhoeff_check_digit,
    classify_clipboard_text,
    clear_clipboard,
    compute_dhash,
    dhash_distance,
    get_clipboard_text,
    set_clipboard_text,
    simulate_ctrl_v,
    validate_luhn,
    validate_verhoeff,
)


class TestAlgorithmicValidation:
    """Test Luhn and Verhoeff checksum algorithms."""

    def test_luhn_valid_cards(self):
        # 16-digit Visa
        assert validate_luhn("4532015112830366") is True
        # Formatted with spaces and dashes
        assert validate_luhn("4532 0151 1283 0366") is True
        assert validate_luhn("4532-0151-1283-0366") is True
        # 15-digit Amex
        assert validate_luhn("378282246310005") is True
        # 13-digit Visa
        assert validate_luhn("4012888888881") is True

    def test_luhn_invalid_cards(self):
        # Corrupted check digit
        assert validate_luhn("4532015112830367") is False
        assert validate_luhn("4532 0151 1283 0367") is False
        # Too short (< 13 digits)
        assert validate_luhn("123456789012") is False
        # Too long (> 19 digits)
        assert validate_luhn("12345678901234567890") is False
        # Non-digits
        assert validate_luhn("abcdefghijklmno") is False
        assert validate_luhn("") is False

    def test_verhoeff_valid_national_id(self):
        # 12-digit Aadhaar
        base = "23456789012"
        check_digit = calculate_verhoeff_check_digit(base)
        valid_id = f"{base}{check_digit}"
        assert validate_verhoeff(valid_id) is True
        # Formatted with spaces
        assert validate_verhoeff(f"{valid_id[:4]} {valid_id[4:8]} {valid_id[8:]}") is True
        # Formatted with hyphens
        assert validate_verhoeff(f"{valid_id[:4]}-{valid_id[4:8]}-{valid_id[8:]}") is True

    def test_verhoeff_invalid_national_id(self):
        base = "23456789012"
        check_digit = calculate_verhoeff_check_digit(base)
        invalid_check = (check_digit + 1) % 10
        invalid_id = f"{base}{invalid_check}"
        assert validate_verhoeff(invalid_id) is False
        # Length != 12
        assert validate_verhoeff("23456789012") is False
        assert validate_verhoeff("2345678901245") is False
        assert validate_verhoeff("") is False


class TestDataClassification:
    """Test Category A and Category B pattern classification."""

    @pytest.mark.parametrize(
        "secret_text,expected_type",
        [
            ("AKIAIOSFODNN7EXAMPLE", "AWS_ACCESS_KEY"),
            ("A3TA1234567890123456", "AWS_ACCESS_KEY"),
            ("ghp_123456789012345678901234567890123456", "GITHUB_PAT"),
            ("gho_123456789012345678901234567890123456", "GITHUB_PAT"),
            ("sk-proj-abc123456789012345678901234567890123", "OPENAI_KEY"),
            ("sk-admin-abc123456789012345678901234567890123", "OPENAI_KEY"),
            ("sk-ant-api03-1234567890123456789012345678901234", "ANTHROPIC_KEY"),
            ("xai-1234567890123456789012345678901234567890", "GROK_XAI_KEY"),
            ("AIzaSy123456789012345678901234567890123", "GOOGLE_AI_KEY"),
            ("xoxb-123456789012-1234567890123", "SLACK_TOKEN"),
            (
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
                "JWT_TOKEN",
            ),
            ("-----BEGIN RSA PRIVATE KEY-----", "PRIVATE_KEY"),
            ("-----BEGIN EC PRIVATE KEY-----", "PRIVATE_KEY"),
            ("postgres://admin:secret123@localhost:5432/mydb", "DB_CONNECTION_URI"),
            ("mysql://user:pass@db.prod.internal:3306/db", "DB_CONNECTION_URI"),
            ("mongodb://usr:pass@cluster.internal:27017/admin", "DB_CONNECTION_URI"),
            ("redis://user:secret@cache.redis.net:6379", "DB_CONNECTION_URI"),
        ],
    )
    def test_category_a_classification(self, secret_text, expected_type):
        res = classify_clipboard_text(secret_text)
        assert res is not None, f"Failed to classify {secret_text}"
        assert res.category == "CATEGORY_A"
        assert res.data_type == expected_type

    def test_category_b_payment_card(self):
        # Valid Luhn card
        res = classify_clipboard_text("Card number: 4532 0151 1283 0366 on invoice")
        assert res is not None
        assert res.category == "CATEGORY_B"
        assert res.data_type == "PAYMENT_CARD"

        # Invalid Luhn card -> discarded
        res_bad = classify_clipboard_text("Card number: 4532 0151 1283 0367 on invoice")
        assert res_bad is None

    def test_category_b_national_id(self):
        # Valid Aadhaar
        res = classify_clipboard_text("Aadhaar: 2345 6789 0124")
        assert res is not None
        assert res.category == "CATEGORY_B"
        assert res.data_type == "NATIONAL_ID"

        # Invalid Aadhaar -> discarded
        res_bad = classify_clipboard_text("Aadhaar: 2345 6789 0125")
        assert res_bad is None

    def test_category_b_pan_card(self):
        res = classify_clipboard_text("PAN: ABCDE1234F")
        assert res is not None
        assert res.category == "CATEGORY_B"
        assert res.data_type == "PAN_CARD"

    def test_category_b_upi_vpa(self):
        res = classify_clipboard_text("Pay to merchant@okhdfcbank")
        assert res is not None
        assert res.category == "CATEGORY_B"
        assert res.data_type == "UPI_VPA"

    def test_category_b_otp_code(self):
        res = classify_clipboard_text("Your verification code is 586473")
        assert res is not None
        assert res.category == "CATEGORY_B"
        assert res.data_type == "OTP_2FA"
        assert res.value == "586473"

    def test_non_sensitive_text_ignored(self):
        assert classify_clipboard_text("Hello world!") is None
        assert classify_clipboard_text("9876543210") is None  # 10-digit phone
        assert classify_clipboard_text(PROTECTED_KEY_PLACEHOLDER) is None
        assert classify_clipboard_text(CANARY_KEY) is None


class TestImageDedupCache:
    """Test 64-bit dHash perceptual image hashing and TTL cache."""

    def test_compute_dhash(self):
        img1 = Image.new("RGB", (64, 64), color=(10, 20, 30))
        img2 = Image.new("RGB", (128, 128), color=(10, 20, 30))
        h1 = compute_dhash(img1)
        h2 = compute_dhash(img2)
        assert len(h1) == 16
        assert h1 == h2

        # Patterned images
        pattern_img = Image.new("RGB", (64, 64))
        for y in range(64):
            for x in range(64):
                pattern_img.putpixel((x, y), ((64 - x) * 3, y * 3, x + y))
        h_pat = compute_dhash(pattern_img)
        assert h_pat != h1

    def test_dhash_distance(self):
        assert dhash_distance("0000000000000000", "0000000000000000") == 0
        assert dhash_distance("0000000000000000", "0000000000000001") == 1
        assert dhash_distance("0000000000000000", "ffffffffffffffff") == 64

    def test_cache_deduplication_and_ttl(self):
        cache = ImageDedupCache(ttl=0.2)
        img = Image.new("RGB", (32, 32), color=(50, 100, 150))

        # First query: records entry, returns False (not duplicate)
        assert cache.is_duplicate_and_record(img) is False
        # Second query immediately: returns True (duplicate within TTL)
        assert cache.is_duplicate_and_record(img) is True
        assert cache.has(img) is True

        # Wait for TTL to expire
        time.sleep(0.25)
        # Entry should now be expired
        assert cache.has(img) is False
        # New record should succeed
        assert cache.is_duplicate_and_record(img) is False


class TestClipboardGuardPipelines:
    """Test Category A isolation, Category B auto-purge, and Honeypot Canary."""

    def setup_method(self):
        self.toasts = []
        self.statuses = []
        self.guard = ClipboardGuard(
            ring_buffer_ttl=60.0,
            category_b_ttl=0.15,  # Short TTL for unit test speed
            idle_threshold=35.0,
            image_dedup_ttl=0.2,
            on_toast_callback=lambda msg, lvl: self.toasts.append((msg, lvl)),
            on_status_change=lambda st: self.statuses.append(st),
            listener_mode="sequence",
        )

    def teardown_method(self):
        self.guard.stop()
        clear_clipboard()

    def test_category_a_pipeline_isolates_and_replaces(self):
        api_key = "sk-proj-testkey123456789012345678901234567890"
        set_clipboard_text(api_key)

        res = self.guard.process_text(api_key)
        assert res is not None
        assert res.category == "CATEGORY_A"

        # OS clipboard replaced with placeholder
        assert get_clipboard_text() == PROTECTED_KEY_PLACEHOLDER

        # Ring buffer holds secret
        assert self.guard.get_active_secret_count() == 1

        # Toast notification triggered
        assert any("Secret guarded in secure memory" in m for m, _ in self.toasts)

    def test_secure_paste_trigger_workflow(self):
        api_key = "AKIAIOSFODNN7EXAMPLE"
        set_clipboard_text(api_key)
        self.guard.process_text(api_key)

        # Trigger secure paste
        success = self.guard.secure_paste_trigger(consume=True)
        assert success is True
        assert self.guard._last_pasted_secret == api_key

        # After 150ms sleep, clipboard is wiped with empty string
        clip_val = get_clipboard_text()
        assert clip_val == "" or clip_val is None

    def test_category_b_pipeline_identity_with_toast_purge(self):
        pan = "ABCDE1234F"
        set_clipboard_text(pan)

        res = self.guard.process_text(pan)
        assert res is not None
        assert res.category == "CATEGORY_B"

        # Plaintext remains in OS clipboard
        assert get_clipboard_text() == pan
        assert self.guard.is_purge_timer_active() is True

        # Wait for auto-purge timer (0.15s TTL)
        time.sleep(0.3)
        assert self.guard.is_purge_timer_active() is False
        assert get_clipboard_text() == "" or get_clipboard_text() is None

        # Toast notification fired for identity purge
        assert any("auto-purged" in m for m, _ in self.toasts)

    def test_category_b_pipeline_otp_silent_purge(self):
        otp = "586473"
        set_clipboard_text(otp)

        res = self.guard.process_text(otp)
        assert res is not None
        assert res.data_type == "OTP_2FA"

        # Wait for auto-purge timer
        time.sleep(0.3)
        assert get_clipboard_text() == "" or get_clipboard_text() is None

        # Silent purge: NO toast notification fired for OTP
        assert not any("auto-purged" in m for m, _ in self.toasts)

    def test_non_sensitive_copy_cancels_pending_category_b_timer(self):
        pan = "ABCDE1234F"
        set_clipboard_text(pan)
        self.guard.process_text(pan)
        assert self.guard.is_purge_timer_active() is True

        # User copies non-sensitive text
        innocent_text = "Shopping list: apples, oranges"
        set_clipboard_text(innocent_text)
        self.guard.process_text(innocent_text)

        # Purge timer cancelled!
        assert self.guard.is_purge_timer_active() is False
        assert get_clipboard_text() == innocent_text

    def test_image_deduplication_feed(self):
        img = Image.new("RGB", (64, 64), color=(100, 150, 200))
        # First feed -> True
        assert self.guard.process_image(img) is True
        # Second feed -> False (suppressed)
        assert self.guard.process_image(img) is False

    def test_honeypot_canary_force_arm_and_disarm(self):
        # Mock the clipboard layer so this verifies the integration (unique token
        # + trap registration + decoy planting) deterministically, instead of
        # depending on a live OS clipboard.
        from unittest.mock import patch
        from core.canary_trap import default_registry

        clip = {"text": None}
        with patch("core.clipboard.set_clipboard_text",
                   side_effect=lambda t, *a, **k: (clip.__setitem__("text", t), True)[1]), \
                patch("core.clipboard.get_clipboard_text", side_effect=lambda *a, **k: clip["text"]), \
                patch("core.clipboard.clear_clipboard",
                      side_effect=lambda *a, **k: (clip.__setitem__("text", None), True)[1]):
            self.guard.force_arm_canary()
            assert self.guard.canary_active is True
            token = self.guard.current_canary_token
            assert token is not None
            # A unique canary is planted (not a static token) and registered with the trap.
            assert default_registry.is_registered(token)
            assert clip["text"] and token in clip["text"]     # decoy planted, carries the token
            assert "Honeypot Armed (Idle)" in self.statuses

            self.guard.disarm_canary()
            assert self.guard.canary_active is False
            assert self.guard.current_canary_token is None
            assert clip["text"] in (None, "")                 # our own decoy was wiped
            assert "Guarding" in self.statuses

    def test_idle_auto_arm_skips_when_a_canary_is_already_on_clipboard(self):
        # An on-demand plant already put a registered canary on the clipboard;
        # the idle engine must NOT overwrite it (that bug wiped the demo bait).
        from unittest.mock import patch
        from core import canary_trap

        tok = canary_trap.generate_canary_token()
        canary_trap.default_registry.register(tok, "alice")
        decoy = canary_trap.build_decoy_secret(tok)
        deployed = []
        with patch("core.clipboard.get_clipboard_text", return_value=decoy), \
                patch.object(self.guard, "_deploy_canary", side_effect=lambda: deployed.append(1)):
            self.guard._maybe_auto_arm()
        assert deployed == [], "idle engine overwrote an existing canary"

    def test_idle_auto_arm_deploys_when_no_canary_present(self):
        from unittest.mock import patch

        deployed = []
        with patch("core.clipboard.get_clipboard_text", return_value="just some notes"), \
                patch.object(self.guard, "_deploy_canary", side_effect=lambda: deployed.append(1)):
            self.guard._maybe_auto_arm()
        assert deployed == [1]

    def test_retract_leaves_foreign_clipboard_untouched(self):
        # If the clipboard no longer holds our own decoy, retract must not wipe it.
        from unittest.mock import patch

        self.guard._canary_active = True
        self.guard._canary_payload = "sk-ant-live-CNRY-" + "a" * 32 + "-deadbeef12ab"
        cleared = []
        with patch("core.clipboard.get_clipboard_text", return_value="user copied something else"), \
                patch("core.clipboard.clear_clipboard", side_effect=lambda *a, **k: cleared.append(1)):
            self.guard._retract_canary()
        assert cleared == [], "retract wiped foreign clipboard content"
        assert self.guard.canary_active is False
        assert "Guarding" in self.statuses

    def test_secure_paste_empty_buffer_returns_false_and_toasts(self):
        # When no secret is buffered, secure_paste_trigger should fail gracefully
        success = self.guard.secure_paste_trigger(consume=True)
        assert success is False
        assert any("No guarded secret in memory" in m for m, _ in self.toasts)

    def test_secure_paste_success_triggers_info_toast(self):
        api_key = "ghp_123456789012345678901234567890123456"
        set_clipboard_text(api_key)
        self.guard.process_text(api_key)

        success = self.guard.secure_paste_trigger(consume=True)
        assert success is True
        assert any("Secret securely pasted" in m for m, lvl in self.toasts if lvl == "info")

    def test_simulate_ctrl_v_execution(self):
        # Confirms simulate_ctrl_v executes cleanly without unhandled exceptions
        res = simulate_ctrl_v()
        assert isinstance(res, bool)
