"""Compare one-by-one scans with a concurrent batch of the same screenshots.

Usage (from the project root, venv active):
    python scripts\\benchmark_batch.py [count] [lite|deep]

Screenshots are generated in memory; nothing is written to disk.
"""

import contextlib
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import app as snapsecure  # noqa: E402
from modules.preprocessor import decode_image  # noqa: E402


def _font():
    for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, 28)
    return ImageFont.load_default()


def make_png(index):
    lines = [f"Email: user{index}@example.com", f"Phone: 98765432{index % 10}{(index + 3) % 10}",
             f"PAN: ABCDE{1000 + index}F"]
    image = Image.new("RGB", (900, 210), "white")
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        draw.text((20, 20 + 50 * row), line, fill="black", font=_font())
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    mode = sys.argv[2] if len(sys.argv) > 2 else "lite"
    count = min(count, snapsecure.MAX_BATCH_FILES)
    pngs = [make_png(i) for i in range(count)]
    quiet = contextlib.redirect_stdout(io.StringIO())

    with quiet:
        snapsecure.analyze_image(decode_image(pngs[0]), mode)  # warm-up (model/OCR init)
        snapsecure._ensure_models_warm()
        start = time.perf_counter()
        for png in pngs:
            snapsecure.analyze_image(decode_image(png), mode)
        sequential = time.perf_counter() - start

    client = snapsecure.app.test_client()
    with contextlib.redirect_stdout(io.StringIO()):
        start = time.perf_counter()
        response = client.post(
            "/upload",
            data={"ocr_mode": mode, "screenshot": [(io.BytesIO(p), f"{i}.png") for i, p in enumerate(pngs)]},
            content_type="multipart/form-data",
        )
        batch_id = response.headers["Location"].rstrip("/").split("/")[-1]
        while True:
            data = client.get(f"/batch/{batch_id}/status").get_json()
            if data["done"]:
                break
            time.sleep(0.05)
        concurrent = time.perf_counter() - start

    print(f"CPU cores: {os.cpu_count()}  batch workers: {snapsecure.BATCH_WORKERS}  mode: {mode}")
    print(f"OMP_THREAD_LIMIT: {os.environ.get('OMP_THREAD_LIMIT', '(unset)')}")
    print(f"One-by-one ({count} screenshots): {sequential:.2f}s  (avg {sequential / count:.2f}s each)")
    print(f"Concurrent batch ({count} screenshots): {concurrent:.2f}s  "
          f"-> {data['completed']} completed, {data['failed']} failed")
    print(f"Speed-up: {sequential / concurrent:.2f}x")


if __name__ == "__main__":
    main()
