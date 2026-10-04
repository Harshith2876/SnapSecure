"""Diagnose how the REAL RapidOCR pipeline reads a test-fixture screenshot.

Run on the machine where RapidOCR is installed:

    .\\.venv\\Scripts\\Activate.ps1
    python scripts\\diagnose_ocr_e.py        # defaults to profile E (UVWXY9753M)
    python scripts\\diagnose_ocr_e.py A       # any profile key

It renders the exact fixture image, runs RapidOCR, and prints:
  - every OCR token (text, confidence, box)
  - the reconstructed visual lines
  - the per-line despaced text
  - whether the expected PAN is present anywhere, and what the detector finds

This is a developer diagnostic (no logging, nothing written to disk); the PAN
shown is a synthetic test value, not real data.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))

from test_batch_processing import PROFILES, screenshot_png  # noqa: E402

from modules.detector import detect_sensitive_data  # noqa: E402
from modules.finding_resolver import resolve_findings  # noqa: E402
from modules.layout_detector import group_ocr_lines  # noqa: E402
from modules.ocr import extract_text_from_image  # noqa: E402
from modules.preprocessor import decode_image  # noqa: E402


def _rect(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys)))


def main():
    key = (sys.argv[1] if len(sys.argv) > 1 else "E").upper()
    profile = PROFILES[key]
    expected = profile["pan"]
    print(f"Profile {key}: expected PAN = {expected}")
    print("=" * 70)

    image = decode_image(screenshot_png(key))
    extracted, status = extract_text_from_image(image, return_status=True, debug=True)

    print(f"\nRapidOCR returned {len(extracted)} tokens "
          f"(engine mode: {status.get('engine_mode', status.get('mode'))}):")
    for tok in extracted:
        print(f"  text={tok.get('text')!r:40} conf={tok.get('confidence'):.2f} box={_rect(tok['bbox'])}")

    print("\nReconstructed visual lines:")
    lines = [ln["text"] for ln in group_ocr_lines(extracted)]
    for ln in lines:
        print(f"  {ln!r}")

    print("\nPer-line despaced (what split-recovery scans):")
    import re
    for ln in lines:
        print(f"  {re.sub(r'\s+', '', ln)!r}")

    joined = " ".join(t.get("text", "") for t in extracted)
    print("\nChecks:")
    print(f"  exact '{expected}' in any token : {any(expected in (t.get('text') or '') for t in extracted)}")
    print(f"  exact '{expected}' in joined    : {expected in joined}")
    print(f"  exact '{expected}' in despaced  : {expected in re.sub(r'\s+', '', joined)}")

    full_text = "\n".join(lines)
    findings = resolve_findings(detect_sensitive_data(full_text, extracted, image=image))
    pans = [f["value"] for f in findings if f["type"] == "PAN Number"]
    print(f"\nDetector PAN findings: {pans}")
    print(f"All finding types: {sorted({f['type'] for f in findings})}")
    if expected.lower() in {''.join(c for c in p.lower() if c.isalnum()) for p in pans}:
        print("\nRESULT: PAN detected correctly.")
    else:
        print("\nRESULT: PAN MISSING. Look above — if the token text is garbled, RapidOCR")
        print("misread a glyph (fix = clearer input); if it is split across tokens/lines,")
        print("the reconstruction needs to span them.")


if __name__ == "__main__":
    main()
