"""Comprehensive benchmark for the RapidOCR 3-Tier Compute Gate pipeline.

Measures:
1. Tier 2 Morphological Patch Extraction latency.
2. Tier 3 Cropped Patch RapidOCR inference latency.
3. High-Density Full-Scan Fallback latency.
4. End-to-End pipeline execution latency.

Usage:
    python scripts/benchmark_ocr_pipeline.py [image_path_1] [image_path_2] ...
    If no paths provided, runs automated synthetic 1080p, 4K, and dense terminal benchmarks.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import analyze_image
from modules.ocr import extract_text_from_image, scan_with_patch_optimization
from modules.preprocessor import decode_image, extract_text_regions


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

    # 3. Dense Terminal / IDE Code Dump (>65% coverage fallback)
    img_dense = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    for y in range(40, 1050, 22):
        cv2.putText(img_dense, "const config = { auth: 'bearer_token_xyz987', env: 'production', port: 8080 };", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(img_dense, "export AWS_SESSION_TOKEN=AQoDYXdzEJr1...EXAMPLE_TOKEN_STRING_1234567890;", (980, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    return [
        ("1080p Sparse UI Screenshot (1920x1080)", img_1080p),
        ("4K High-Res Console (3840x2160)", img_4k),
        ("High-Density Terminal Dump (>65% Density)", img_dense),
    ]


def benchmark_single_image(name, image):
    print(f"\n{'='*70}")
    print(f" Benchmark Case: {name}")
    print(f" Resolution: {image.shape[1]}x{image.shape[0]} | Channels: {image.shape[2]}")
    print(f"{'='*70}")

    # 1. Tier 2: Morphological Region Extraction Latency
    t0 = time.perf_counter()
    regions, fallback = extract_text_regions(image)
    t_morph = (time.perf_counter() - t0) * 1000.0

    print(f" [Tier 2] Morphological Extractor: {t_morph:.2f} ms")
    print(f"          Candidate Patches Detected: {len(regions)}")
    print(f"          Full-Scan Fallback Triggered: {fallback}")

    # 2. Tier 3 / Fallback: Patch-Optimized RapidOCR Latency
    t0 = time.perf_counter()
    extracted, ocr_status = scan_with_patch_optimization(image, return_status=True)
    t_ocr = (time.perf_counter() - t0) * 1000.0

    print(f" [Tier 3] RapidOCR Execution: {t_ocr:.2f} ms")
    print(f"          Mode: {ocr_status.get('mode')}")
    print(f"          Tokens Extracted: {len(extracted)}")

    # 3. Full Raw Frame Direct Baseline (for comparison)
    t0 = time.perf_counter()
    raw_extracted, raw_status = extract_text_from_image(image, return_status=True)
    t_raw = (time.perf_counter() - t0) * 1000.0
    print(f" [Baseline] Direct Full-Frame Raw OCR: {t_raw:.2f} ms ({len(raw_extracted)} tokens)")

    # 4. End-to-End Pipeline (Ingestion -> Patch OCR -> Detector -> Resolver -> Risk Scoring)
    t0 = time.perf_counter()
    _ext, findings, risk, _ctx = analyze_image(image)
    t_e2e = (time.perf_counter() - t0) * 1000.0

    print(f" [End-to-End Pipeline]: {t_e2e:.2f} ms")
    print(f"          Sensitive Findings: {len(findings)}")
    print(f"          Risk Assessment: {risk.get('risk_level')} (Score: {risk.get('original_score')})")

    is_sub_second = t_e2e < 1000.0
    status_str = "PASSED (<1.0s)" if is_sub_second else "WARNING (>1.0s on cold/heavy pass)"
    print(f" Performance Gate: {status_str}")

    return {
        "name": name,
        "morph_ms": t_morph,
        "ocr_ms": t_ocr,
        "raw_ocr_ms": t_raw,
        "e2e_ms": t_e2e,
        "findings": len(findings),
        "patches": len(regions),
        "fallback": fallback,
    }


def main(paths=None):
    # Warm up ONNX model weights and Spacy once
    print("\n--- Warming up RapidOCR ONNX models and NLP components ---")
    dummy = np.full((100, 300, 3), 255, dtype=np.uint8)
    cv2.putText(dummy, "WARMUP", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    analyze_image(dummy)
    print("--- Warmup complete ---\n")

    results = []
    if paths:
        for path in paths:
            img = decode_image(Path(path).read_bytes())
            res = benchmark_single_image(Path(path).name, img)
            results.append(res)
    else:
        test_cases = generate_benchmark_images()
        for name, img in test_cases:
            res = benchmark_single_image(name, img)
            results.append(res)

    print(f"\n\n{'='*70}")
    print("                     BENCHMARK SUMMARY REPORT")
    print(f"{'='*70}")
    print(f"{'Benchmark Case':<42} | {'Morph':<8} | {'OCR':<8} | {'E2E':<8} | {'Status'}")
    print(f"{'-'*70}")
    for r in results:
        status = "PASSED" if r["e2e_ms"] < 1000.0 else "SLOW"
        print(f"{r['name']:<42} | {r['morph_ms']:>6.1f}ms | {r['ocr_ms']:>6.1f}ms | {r['e2e_ms']:>6.1f}ms | {status}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
