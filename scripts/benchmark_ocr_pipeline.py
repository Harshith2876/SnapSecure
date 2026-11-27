"""Benchmark for SnapSecure's raw-RGB RapidOCR and end-to-end detection pipeline.

Measures per-stage and P50 / P95 latencies across repeated runs:
1. Image preprocessing (in-memory raw RGB preservation).
2. RapidOCR full-frame extraction.
3. End-to-End pipeline (Preprocess -> OCR -> Detection -> Resolution -> Risk Scoring).

Usage:
    python scripts/benchmark_ocr_pipeline.py [--repeat 3] [image_path_1] [image_path_2] ...
    If no paths are provided, runs synthetic 1080p, 4K, and dense terminal benchmarks.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import analyze_image
from modules.ocr import extract_text_from_image
from modules.preprocessor import decode_image, preprocess_image


def _percentile(values, pct):
    if not values:
        return 0.0
    return float(np.percentile(values, pct))


def generate_benchmark_images():
    """Generate realistic synthetic test canvases: 1080p, 4K, and dense terminal."""
    # 1. 1080p Normal UI screenshot (1920x1080) with sparse credentials
    img_1080p = np.full((1080, 1920, 3), 250, dtype=np.uint8)
    cv2.putText(img_1080p, "Dashboard Overview", (80, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 2)
    cv2.putText(img_1080p, "User: admin@snapsecure.org", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.putText(img_1080p, "API_KEY=sk_live_51M3a8bc72def0192847162534", (80, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.putText(img_1080p, "Payment ID: PAY-9988776655", (1200, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.putText(img_1080p, "OTP Verification: 482910", (1200, 750), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)

    # 2. 4K High-Res Screenshot (3840x2160)
    img_4k = np.full((2160, 3840, 3), 245, dtype=np.uint8)
    cv2.putText(img_4k, "Production Console - AWS us-east-1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    cv2.putText(img_4k, "Database URL: postgres://admin:P@ssword123@db.internal:5432/prod", (150, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    cv2.putText(img_4k, "Access Key: AKIAIOSFODNN7EXAMPLE", (150, 650), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    cv2.putText(img_4k, "Secret Key: wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", (150, 900), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)

    # 3. Dense Terminal / IDE Code Dump
    img_dense = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    for y in range(40, 1050, 22):
        cv2.putText(img_dense, "const config = { auth: 'bearer_token_xyz987', env: 'production', port: 8080 };", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(img_dense, "export AWS_SESSION_TOKEN=AQoDYXdzEJr1...EXAMPLE_TOKEN_STRING_1234567890;", (980, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    return [
        ("1080p Sparse UI (1920x1080)", img_1080p),
        ("4K High-Res Console (3840x2160)", img_4k),
        ("Dense Terminal Dump (1920x1080)", img_dense),
    ]


def benchmark_single_image(name, image, repeat=3):
    print(f"\n{'='*76}")
    print(f" Benchmark Case: {name} (repeats={repeat})")
    print(f" Resolution: {image.shape[1]}x{image.shape[0]} | Channels: {image.shape[2]}")
    print(f"{'='*76}")

    prep_times, ocr_times, e2e_times = [], [], []
    last_tokens = 0
    last_findings = []
    last_risk = {}

    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        _variants = preprocess_image(image)
        prep_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        extracted, _status = extract_text_from_image(image, return_status=True)
        ocr_times.append((time.perf_counter() - t0) * 1000.0)
        last_tokens = len(extracted)

        t0 = time.perf_counter()
        _ext, findings, risk, _ctx = analyze_image(image)
        e2e_times.append((time.perf_counter() - t0) * 1000.0)
        last_findings = findings
        last_risk = risk

    prep_p50 = _percentile(prep_times, 50)
    ocr_p50, ocr_p95 = _percentile(ocr_times, 50), _percentile(ocr_times, 95)
    e2e_p50, e2e_p95 = _percentile(e2e_times, 50), _percentile(e2e_times, 95)

    print(f" [Preprocess] P50: {prep_p50:.2f} ms")
    print(f" [RapidOCR]   P50: {ocr_p50:.2f} ms | P95: {ocr_p95:.2f} ms ({last_tokens} tokens)")
    print(f" [End-to-End] P50: {e2e_p50:.2f} ms | P95: {e2e_p95:.2f} ms")
    print(f"              Findings: {len(last_findings)} | Risk: {last_risk.get('risk_level')} ({last_risk.get('original_score')})")

    return {
        "name": name,
        "prep_p50_ms": prep_p50,
        "ocr_p50_ms": ocr_p50,
        "ocr_p95_ms": ocr_p95,
        "e2e_p50_ms": e2e_p50,
        "e2e_p95_ms": e2e_p95,
        "tokens": last_tokens,
        "findings": len(last_findings),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark SnapSecure OCR and detection pipeline.")
    parser.add_argument("paths", nargs="*", help="Optional image file paths to benchmark.")
    parser.add_argument("--repeat", type=int, default=3, help="Iterations per image for P50/P95 (default: 3).")
    args = parser.parse_args(argv)

    print("\n--- Warming up RapidOCR ONNX models and NLP components ---")
    dummy = np.full((100, 300, 3), 255, dtype=np.uint8)
    cv2.putText(dummy, "WARMUP", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    analyze_image(dummy)
    print("--- Warmup complete ---\n")

    results = []
    if args.paths:
        for path in args.paths:
            img = decode_image(Path(path).read_bytes())
            results.append(benchmark_single_image(Path(path).name, img, repeat=args.repeat))
    else:
        for name, img in generate_benchmark_images():
            results.append(benchmark_single_image(name, img, repeat=args.repeat))

    print(f"\n\n{'='*88}")
    print("                             BENCHMARK SUMMARY REPORT (ms)")
    print(f"{'='*88}")
    print(f"{'Benchmark Case':<34} | {'Prep P50':>8} | {'OCR P50':>8} | {'OCR P95':>8} | {'E2E P50':>8} | {'E2E P95':>8} | {'Hits':>4}")
    print(f"{'-'*88}")
    for r in results:
        print(
            f"{r['name']:<34} | {r['prep_p50_ms']:>6.1f}ms | {r['ocr_p50_ms']:>6.1f}ms | "
            f"{r['ocr_p95_ms']:>6.1f}ms | {r['e2e_p50_ms']:>6.1f}ms | {r['e2e_p95_ms']:>6.1f}ms | {r['findings']:>4}"
        )
    print(f"{'='*88}\n")


if __name__ == "__main__":
    main()
