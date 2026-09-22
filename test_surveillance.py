"""Comprehensive automated tests for SnapSecure Zero-Disk Surveillance."""

import io
import time
import numpy as np
from PIL import Image, ImageDraw

from app import app
from modules.memory_store import MemoryStore, RAM_STORE
from modules.screenshot_watcher import ScreenshotWatcher


def create_test_image(text="SECRET API_KEY=sk_live_987654321012345678"):
    img = Image.new("RGB", (400, 100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((10, 40), text, fill=(0, 0, 0))
    return img


def test_memory_store():
    print("[TEST] Testing MemoryStore...")
    store = MemoryStore(default_ttl=1, max_items=2)
    img1 = create_test_image("Img 1")
    img2 = create_test_image("Img 2")

    id1 = store.put(img1)
    assert id1 in store
    assert store.get(id1) is not None
    session = store.get_session(id1)
    assert session["status"] == "WAITING_FOR_USER"

    # Test PNG bytes retrieval
    png_bytes = store.get_png_bytes(id1)
    assert png_bytes is not None
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # Test max capacity
    id2 = store.put(img2)
    img3 = create_test_image("Img 3")
    id3 = store.put(img3)
    # Since max_items is 2, id1 should have been evicted
    assert id1 not in store
    assert id2 in store
    assert id3 in store

    # Test lazy TTL expiry
    time.sleep(1.1)
    # After sleep, get should trigger lazy cleanup
    assert store.get(id2) is None
    assert len(store) == 0
    print(" [OK] MemoryStore tests passed.")


def test_watcher_deduplication():
    print("[TEST] Testing ScreenshotWatcher deduplication...")
    watcher = ScreenshotWatcher(dedup_ttl=2.0)
    img = create_test_image("Test Dedup")

    hash1 = watcher._hash_image(img)
    assert not watcher._is_duplicate_and_record(hash1)
    assert watcher._is_duplicate_and_record(hash1)  # Duplicate within 2s

    time.sleep(2.1)
    assert not watcher._is_duplicate_and_record(hash1)  # Allowed after TTL
    print(" [OK] Watcher deduplication tests passed.")


def test_surveillance_pipeline_and_routes():
    print("[TEST] Testing Surveillance Flask routes & async execution...")
    client = app.test_client()

    img = create_test_image("Confidential API Key: sk_live_abcdef1234567890")
    scan_id = RAM_STORE.put(img)

    # 1. First request to /surveillance/<scan_id> should trigger async worker and return scanning.html
    res = client.get(f"/surveillance/{scan_id}")
    assert res.status_code == 200
    assert b"Analyzing Screenshot" in res.data or b"Scanning Screenshot" in res.data

    # 2. Check polling endpoint /surveillance/status/<scan_id>
    max_wait = 30
    ready = False
    for _ in range(max_wait):
        status_res = client.get(f"/surveillance/status/{scan_id}")
        assert status_res.status_code == 200
        data = status_res.get_json()
        if data.get("status") == "READY":
            ready = True
            break
        time.sleep(0.5)

    assert ready, "Async surveillance analysis did not complete in time"

    # 3. Subsequent request to /surveillance/<scan_id> should render result.html
    res_ready = client.get(f"/surveillance/{scan_id}")
    assert res_ready.status_code == 200
    assert b"SnapSecure Results" in res_ready.data

    # 4. Stream image endpoint
    stream_res = client.get(f"/stream_image/{scan_id}")
    assert stream_res.status_code == 200
    assert stream_res.headers["Content-Type"] == "image/png"
    assert stream_res.data.startswith(b"\x89PNG\r\n\x1a\n")

    # 5. Redaction route on surveillance scan
    redact_res = client.post("/redact", data={
        "scan_id": scan_id,
        "action": "all"
    })
    assert redact_res.status_code == 200
    assert b"SnapSecure Results" in redact_res.data

    # 6. Manual upload regression test
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    upload_res = client.post("/upload", data={
        "screenshot": (buf, "test.png"),
        "ocr_mode": "auto"
    }, content_type="multipart/form-data")
    assert upload_res.status_code == 200
    assert b"SnapSecure Results" in upload_res.data

    print(" [OK] Surveillance routes and async pipeline tests passed.")


if __name__ == "__main__":
    test_memory_store()
    test_watcher_deduplication()
    test_surveillance_pipeline_and_routes()
    print("\nALL TESTS PASSED SUCCESSFULLY!")

