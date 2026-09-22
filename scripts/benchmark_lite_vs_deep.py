"""Compare Lite Scan vs Deep Scan on one or more local images.

Run locally (where Tesseract + EasyOCR are installed) — this repo's sandbox
here has neither the Tesseract binary nor EasyOCR/torch available, so the
numbers below MUST come from a real run, not be assumed.

Usage:
    python scripts/benchmark_lite_vs_deep.py path/to/image1.png path/to/image2.png ...

For each image, runs both modes and prints:
    total scan time, Tesseract time/calls, EasyOCR time/calls,
    Tesseract confidence, whether the EasyOCR fallback triggered (Lite only).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr import extract_text
from modules.preprocessor import decode_image, preprocess_image


def run_one(image_path, mode):
    image_bytes = Path(image_path).read_bytes()
    image = decode_image(image_bytes)
    variants = preprocess_image(image)

    start = time.perf_counter()
    _extracted, status = extract_text(variants, mode=mode, return_status=True)
    wall_time = round(time.perf_counter() - start, 3)

    return {
        "mode": mode,
        "wall_time": wall_time,
        "tesseract_time": status["tesseract_time"],
        "tesseract_calls": status["tesseract_calls"],
        "easyocr_time": status["easyocr_time"],
        "easyocr_calls": status["easyocr_calls"],
        "tesseract_confidence": status["tesseract_confidence"],
        "fallback_triggered": status["easyocr_fallback_triggered"],
    }


def main(paths):
    if not paths:
        print("Usage: python scripts/benchmark_lite_vs_deep.py <image1> [image2 ...]")
        return

    for path in paths:
        print(f"\n=== {path} ===")
        for mode in ("lite", "deep"):
            result = run_one(path, mode)
            print(
                f"  {mode:>4}: total={result['wall_time']}s  "
                f"tesseract={result['tesseract_time']}s x{result['tesseract_calls']}  "
                f"easyocr={result['easyocr_time']}s x{result['easyocr_calls']}  "
                f"confidence={result['tesseract_confidence']}  "
                f"fallback_triggered={result['fallback_triggered']}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
