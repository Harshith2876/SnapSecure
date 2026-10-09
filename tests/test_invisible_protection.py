"""Tests for Invisible Protection (OCR cloak + encrypted, embedded recovery).

Fast tests use synthetic images, fake detection results and a fake cloak so
they need no OCR models. The real end-to-end OCR test is slow (it runs the
adversarial optimisation and two OCR engines) and only runs with
SNAPSECURE_SLOW_TESTS=1.

All values are synthetic test data.
"""

import io
import os
import struct
import unittest
from unittest.mock import patch

import numpy as np

from modules import invisible_protection as ip
from modules import region_noise
from modules import stego_manifest as sm

PASS = "TEST-PASS-PHRASE-42"


def token(text, x, y, line, index=0, width=None, height=20):
    width = width or max(20, len(text) * 11)
    return {"text": text, "bbox": [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
            "confidence": 0.95, "engine": "test", "line_key": (0, 0, line), "word_index": index}


def screenshot(h=300, w=700, seed=3):
    """Busy synthetic 'screenshot' (texture everywhere) with dark text blocks."""
    rng = np.random.default_rng(seed)
    img = rng.integers(180, 256, (h, w, 3), dtype=np.uint8)
    for y in (20, 60, 100, 140, 200):
        img[y:y + 20, 40:300] = 30
    return img


def png_of(rgb):
    return sm.png_bytes(rgb)


class PassphraseAndContainerTests(unittest.TestCase):
    def test_generated_passphrase_is_long_and_random(self):
        a, b = sm.generate_passphrase(), sm.generate_passphrase()
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a.replace("-", "")), 20)
        sm.check_passphrase("12345")                    # 5 chars is the minimum and is allowed
        with self.assertRaises(sm.ManifestError):
            sm.check_passphrase("abcd")                 # 4 chars is too short

    def _sealed(self):
        img = screenshot()
        regions = [sm.RegionRecord((40, 20, 300, 40), "Aadhaar Number", sm.encode_region_png(img[20:40, 40:300]))]
        container = sm.seal(img, {"v": 1}, regions, PASS)
        return img, regions, container

    def test_round_trip_and_wrong_passphrase(self):
        img, regions, container = self._sealed()
        manifest, back = sm.unseal(container, img, PASS)
        self.assertEqual(regions[0].bbox, back[0].bbox)
        self.assertEqual(regions[0].original_png, back[0].original_png)
        with self.assertRaises(sm.ManifestError) as ctx:
            sm.unseal(container, img, "WRONG-PASS-PHRASE-00")
        self.assertIn("Wrong recovery passphrase", str(ctx.exception))

    def test_container_holds_no_plaintext(self):
        img, regions, container = self._sealed()
        self.assertNotIn(b"Aadhaar", container)
        self.assertNotIn(PASS.encode(), container)
        self.assertNotIn(b'"bbox"', container)

    def test_fresh_salt_and_nonce_every_time(self):
        img, regions, c1 = self._sealed()
        c2 = sm.seal(img, {"v": 1}, regions, PASS)
        self.assertNotEqual(c1[9:9 + 28], c2[9:9 + 28])      # salt + nonce differ

    def test_corruption_is_detected(self):
        img, regions, container = self._sealed()
        bad = bytearray(container)
        bad[100] ^= 0x01
        with self.assertRaises(sm.ManifestError) as ctx:
            sm.unseal(bytes(bad), img, PASS)
        self.assertIn("corrupted", str(ctx.exception))

    def test_tampering_with_valid_checksum_fails_authentication(self):
        import zlib
        img, regions, container = self._sealed()
        body = bytearray(container[:-4])
        body[-20] ^= 0x01                                       # flip a ciphertext bit
        forged = bytes(body) + struct.pack(">I", zlib.crc32(bytes(body)) & 0xFFFFFFFF)
        with self.assertRaises(sm.ManifestError) as ctx:
            sm.unseal(forged, img, PASS)
        self.assertIn("tampered", str(ctx.exception))

    def test_modified_or_resized_image_is_refused(self):
        img, regions, container = self._sealed()
        edited = img.copy()
        edited[250, 600] ^= 0x10                                # change a non-LSB bit
        with self.assertRaises(sm.ManifestError) as ctx:
            sm.unseal(container, edited, PASS)
        self.assertIn("modified", str(ctx.exception))
        with self.assertRaises(sm.ManifestError) as ctx:
            sm.unseal(container, img[:, :-1], PASS)
        self.assertIn("resized", str(ctx.exception))

    def test_malformed_and_oversized_payloads_fail_safely(self):
        img = screenshot()
        for junk in (b"", b"SNSC" + b"\x00" * 10, os.urandom(500), b"SNSC" + os.urandom(200)):
            with self.assertRaises(sm.ManifestError):
                sm.unseal(junk, img, PASS)
        with self.assertRaises(sm.ManifestError):
            sm.unseal(b"x" * (sm.MAX_CONTAINER_BYTES + 10), img, PASS)

    def test_out_of_bounds_region_is_rejected(self):
        with self.assertRaises(sm.ManifestError):
            sm._unpack_plaintext(sm._pack_plaintext({"v": 1}, [sm.RegionRecord((0, 0, 9999, 10), "x", b"png")]),
                                 700, 300)


class EmbeddingTests(unittest.TestCase):
    def test_lsb_embedding_changes_each_value_by_at_most_one(self):
        img = screenshot()
        payload = b"SNSC" + os.urandom(3000)
        out = sm.embed_lsb(img, payload)
        self.assertLessEqual(int(np.abs(out.astype(int) - img).max()), 1)
        self.assertEqual(payload, sm.extract_lsb(out))
        self.assertEqual(sm.content_hash(img), sm.content_hash(out))   # LSB-insensitive fingerprint

    def test_plain_image_has_no_payload(self):
        self.assertIsNone(sm.extract_lsb(screenshot()))

    def test_lossless_png_round_trip_keeps_pixels_and_chunk(self):
        img = screenshot()
        data = sm.png_bytes(img, b"SNSC-test-container")
        back, fmt, chunk = sm.load_image(data)
        self.assertEqual("PNG", fmt)
        self.assertTrue((back == img).all())
        self.assertEqual(b"SNSC-test-container", chunk)

    def test_invalid_images_are_rejected(self):
        for bad in (b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + os.urandom(50)):
            with self.assertRaises(sm.ManifestError):
                sm.load_image(bad)


# --- full workflow with fake detection / fake cloak --------------------------------

SECRET = "2345 6789 0123"


def fake_analyze_factory(tokens, findings):
    def fake(_bgr):
        return tokens, findings, {}, {}
    return fake


def synthetic_case():
    img = screenshot()
    tokens = [token("Aadhaar:", 40, 20, 0, 0, width=70), token("2345", 120, 20, 0, 1, width=44),
              token("6789", 170, 20, 0, 2, width=44), token("0123", 220, 20, 0, 3, width=44),
              token("Notes:", 40, 100, 2, 0, width=60), token("lunch", 110, 100, 2, 1, width=50),
              token("Ref:", 40, 200, 4, 0, width=40), token("2345", 90, 200, 4, 1, width=44),
              token("6789", 140, 200, 4, 2, width=44), token("0123", 190, 200, 4, 3, width=44)]
    findings = [{"type": "Aadhaar Number", "value": SECRET,
                 "bbox": [[120, 20], [264, 20], [264, 40], [120, 40]]}]
    return img, tokens, findings


class WorkflowTests(unittest.TestCase):
    def _protect(self):
        img, tokens, findings = synthetic_case()
        result = ip.protect_image(png_of(img), PASS, analyze=fake_analyze_factory(tokens, findings), seed=1)
        return img, result

    def test_every_occurrence_is_protected_and_rest_untouched(self):
        img, result = self._protect()
        self.assertEqual(2, result["regions_detected"])          # value + its repeat on line 4
        prot, _fmt, _chunk = sm.load_image(result["protected_png"])
        changed = np.abs(prot.astype(int) - img).max(axis=2) > 1
        self.assertTrue(changed[22:38, 125:260].any(), "first occurrence not protected")
        self.assertTrue(changed[202:218, 95:230].any(), "repeated occurrence not protected")
        self.assertFalse(changed[100:120, 40:160].any(), "unrelated 'Notes' line changed")
        outside = np.ones(img.shape[:2], bool)
        # protected boxes incl. padding and the digit safety net's 1-char slack
        outside[8:52, 95:290] = False
        outside[186:234, 70:260] = False
        self.assertLessEqual(int(np.abs(prot.astype(int) - img)[outside].max()), 1)
        self.assertTrue(result["embedded_in_pixels"])
        self.assertTrue(result["recoverable"])
        self.assertNotIn(SECRET.encode(), result["protected_png"])

    def test_restore_on_another_installation(self):
        img, result = self._protect()
        data = result["protected_png"]
        # "Another installation": only the PNG bytes and the passphrase travel.
        with patch.dict(ip._JOBS, clear=True), patch.dict(ip._RESTORED, clear=True):
            restored = ip.restore_image(data, PASS)
        out, _f, _c = sm.load_image(restored["restored_png"])
        self.assertEqual(2, restored["regions_restored"])
        self.assertTrue((out[18:42, 116:268] == img[18:42, 116:268]).all())
        self.assertLessEqual(int(np.abs(out.astype(int) - img).max()), 1)   # only carrier LSBs differ

    def test_restore_failures_are_safe(self):
        img, result = self._protect()
        data = result["protected_png"]
        with self.assertRaises(sm.ManifestError):
            ip.restore_image(data, "WRONG-PASS-PHRASE-00")
        with self.assertRaises(sm.ManifestError) as ctx:
            ip.restore_image(png_of(img), PASS)                  # never protected
        self.assertIn("No SnapSecure protection", str(ctx.exception))
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(data)).convert("RGB").save(buf, format="JPEG", quality=95)
        with self.assertRaises(sm.ManifestError) as ctx:
            ip.restore_image(buf.getvalue(), PASS)
        self.assertIn("lossily", str(ctx.exception))
        # pixels edited after protection -> refused even with the right passphrase
        prot, _f, _c = sm.load_image(data)
        prot[5:15, 650:690] = 0
        with self.assertRaises(sm.ManifestError):
            ip.restore_image(sm.png_bytes(prot), PASS)

    def test_png_chunk_backup_when_pixel_copy_is_damaged(self):
        img, result = self._protect()
        prot, _f, chunk = sm.load_image(result["protected_png"])
        flat = prot.reshape(-1)
        flat ^= 1                                               # every LSB flipped
        restored = ip.restore_image(sm.png_bytes(prot, chunk), PASS)
        self.assertEqual(2, restored["regions_restored"])

    def test_noise_actually_changes_the_protected_regions(self):
        img, result = self._protect()
        prot, _fmt, _chunk = sm.load_image(result["protected_png"])
        # The noise is strong: the mean absolute change across a protected region
        # is large (far more than the <=1 that LSB embedding alone would cause).
        diff = np.abs(prot[22:38, 125:260].astype(int) - img[22:38, 125:260]).mean()
        self.assertGreater(diff, 10, "noise is too faint to block a reader")

    def test_no_sensitive_information_leaves_image_alone(self):
        img = screenshot()
        tokens = [token("Notes:", 40, 100, 0, 0), token("lunch", 110, 100, 0, 1)]
        result = ip.protect_image(png_of(img), PASS, analyze=fake_analyze_factory(tokens, []))
        self.assertIsNone(result["protected_png"])
        self.assertEqual(0, result["regions_detected"])
        self.assertTrue(result["warnings"])

    def test_region_selection_handles_partial_and_overlapping_matches(self):
        img, tokens, _ = synthetic_case()
        partial = [{"type": "Bank Account Number", "value": "23456789",            # resolver kept 8 digits
                    "bbox": [[120, 20], [214, 20], [214, 40], [120, 40]]}]
        regions, info = ip.find_regions(img[:, :, ::-1].copy(), fake_analyze_factory(tokens, partial))
        first = [r for r in regions if r.bbox[1] < 60]
        self.assertEqual(1, len(first), "overlapping boxes were not merged")
        self.assertGreaterEqual(first[0].bbox[2], 260, "full 12-digit value not covered")
        self.assertTrue(any(r.bbox[1] > 180 for r in regions), "repeat on another line missed")

    def test_label_is_left_alone_when_ocr_merges_the_line_into_one_word(self):
        # Seen in the real app: OCR returned "Aadhaar No: 2345 6789 0123" as ONE
        # word box, so the detector's box covered the label too.
        img = screenshot()
        line = "AadhaarNo:234567890123"
        tokens = [token(line, 30, 60, 0, 0, width=22 * 10)]          # 10 px per character
        findings = [{"type": "Aadhaar Number", "value": SECRET,
                     "bbox": [[30, 60], [250, 60], [250, 80], [30, 80]]}]
        regions, _ = ip.find_regions(img[:, :, ::-1].copy(), fake_analyze_factory(tokens, findings))
        self.assertEqual(1, len(regions))
        x1, _y1, x2, _y2 = regions[0].bbox
        # value starts at char 10 (x=130); 1 char of slack + 4 px padding may reach the colon
        self.assertGreaterEqual(x1, 30 + 10 * 8, "label AadhaarNo: got covered")
        self.assertGreaterEqual(x2, 250 - 2, "end of the value not covered")

    def test_merge_boxes(self):
        merged = region_noise.merge_boxes([region_noise.Region((0, 0, 10, 10), "A", ["x"]),
                                           region_noise.Region((8, 2, 20, 12), "B", ["y"]),
                                           region_noise.Region((100, 100, 110, 110), "C", ["z"])])
        self.assertEqual(2, len(merged))
        self.assertEqual((0, 0, 20, 12), merged[0].bbox)


class RouteTests(unittest.TestCase):
    def setUp(self):
        import app
        self.app = app
        self.client = app.app.test_client()

    def _store_scan(self):
        """Inject a ready scan (image + findings) so no real OCR is needed."""
        img, tokens, findings = synthetic_case()
        scan = {"image": img, "extracted": tokens, "findings": findings, "risk": {}, "context": {}}
        return img, self.app._store_scan(scan)

    def test_results_page_protect_flow(self):
        self.assertEqual(200, self.client.get("/protect").status_code)   # restore page
        img, scan_id = self._store_scan()

        # One click on the results page: add noise, seal, return the key once.
        body = self.client.post(f"/scan/{scan_id}/protect").get_json()
        self.assertTrue(body["ok"], body)
        passphrase = body["passphrase"]
        self.assertTrue(passphrase)                                      # generated, returned once
        self.assertGreaterEqual(body["result"]["regions_protected"], 2)
        self.assertNotIn(SECRET, str(body["result"]))                    # status carries no values

        png = self.client.get(f"/protect/image/{body['job_id']}/protected").data
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertNotIn(SECRET.encode(), png)

        bad = self.client.post("/protect/restore", data={"protected": (io.BytesIO(png), "p.png"),
                                                         "passphrase": "WRONG-PASS-PHRASE-00"},
                               content_type="multipart/form-data")
        self.assertEqual(422, bad.status_code)
        ok = self.client.post("/protect/restore", data={"protected": (io.BytesIO(png), "p.png"),
                                                        "passphrase": passphrase},
                              content_type="multipart/form-data").get_json()
        self.assertTrue(ok["ok"], ok)
        self.assertGreaterEqual(ok["regions_restored"], 2)
        restored = self.client.get(f"/protect/restored/{ok['token']}").data
        out, _f, _c = sm.load_image(restored)
        rgb = img[:, :, ::-1]                                            # the route protects RGB pixels
        self.assertTrue((out[18:42, 116:268] == rgb[18:42, 116:268]).all())

    def test_bad_requests(self):
        # Expired / unknown scan.
        import uuid
        r = self.client.post(f"/scan/{uuid.uuid4()}/protect")
        self.assertEqual(410, r.status_code)
        # A scan with no findings has nothing to protect.
        img = screenshot()
        scan_id = self.app._store_scan({"image": img, "extracted": [], "findings": [], "risk": {}, "context": {}})
        r = self.client.post(f"/scan/{scan_id}/protect")
        self.assertEqual(400, r.status_code)
        # Restore rejects unreadable input.
        r = self.client.post("/protect/restore", data={"protected": (io.BytesIO(b"junk"), "p.png"),
                                                       "passphrase": PASS}, content_type="multipart/form-data")
        self.assertEqual(422, r.status_code)


@unittest.skipUnless(os.environ.get("SNAPSECURE_SLOW_TESTS") == "1", "set SNAPSECURE_SLOW_TESTS=1 (runs real OCR)")
class RealOcrEndToEndTests(unittest.TestCase):
    """Real detection (loads the OCR models) + noise + seal + restore."""

    def test_real_pipeline(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (900, 220), (30, 30, 34))
        d = ImageDraw.Draw(img)
        try:
            f = ImageFont.truetype("segoeui.ttf", 18)
        except OSError:
            f = ImageFont.load_default()
        d.text((30, 30), "Weekly notes for the platform team", fill=(225, 225, 225), font=f)
        d.text((30, 80), "Aadhaar No: 2345 6789 0123", fill=(225, 225, 225), font=f)
        d.text((30, 130), "Email: priya.test@example.com", fill=(225, 225, 225), font=f)
        rgb = np.asarray(img)
        result = ip.protect_image(png_of(rgb), PASS, seed=1)
        print("\n[real pipeline] detected", result["regions_detected"],
              "protected", result["regions_protected"], "recoverable", result["recoverable"])
        self.assertGreaterEqual(result["regions_detected"], 2)
        self.assertTrue(result["recoverable"])
        restored = ip.restore_image(result["protected_png"], PASS)
        out, _f, _c = sm.load_image(restored["restored_png"])
        self.assertLessEqual(int(np.abs(out.astype(int) - rgb).max()), 1)


if __name__ == "__main__":
    unittest.main()
