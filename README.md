# SnapSecure — Zero-Egress Endpoint Privacy & Counter-Surveillance

SnapSecure is a local-first Windows endpoint privacy and counter-surveillance application. It detects and redacts sensitive PII, financial data, and credentials in screenshots and live screen-sharing feeds **entirely in memory**—with zero disk persistence of original images and zero external network egress.

---

## Problem & Zero-Egress Architecture

Sharing screenshots, recording demos, or presenting on video calls frequently leaks credentials (API keys, OTPs, PAN/Aadhaar numbers, credit cards, bank balances, and addresses). Cloud DLP tools require uploading sensitive screen captures to external servers, creating a secondary data-exposure surface.

SnapSecure solves this locally:
- **In-Memory Scan Lifecycle:** Uploaded or watched screenshots are decoded into NumPy arrays and stored in a bounded, TTL-expiring in-memory cache (`_SCANS` / `RAM_STORE`) keyed by random UUIDs. Original images are never written to `uploads/`.
- **Loopback-Only Binding:** The Flask server binds strictly to `127.0.0.1:5000`.
- **Offline ML & NER:** RapidOCR (ONNX), GLiNER / spaCy NER, and a local scikit-learn TF-IDF + LogisticRegression classifier (`models/sensitivity_classifier.pkl`) run locally on CPU.

```mermaid
flowchart LR
    A["Screenshot / Screen Watcher / Live Frame"] --> B["In-Memory Raw RGB Decode"]
    B --> C["RapidOCR Full-Frame Extraction"]
    C --> D["Hybrid Detection (Regex + Custom Rules + Layout)"]
    C --> E["Local NLP (GLiNER / spaCy) & ML Classifier"]
    D --> F["Spatial Resolver (IoU / IoA Deduplication)"]
    E --> F
    F --> G["Adaptive Risk Scoring"]
    G --> H["Interactive Canvas / Redact / Invisible Noise"]
    G --> I["Live Virtual-Cam / Browser Stream"]
```

---

## Key Features

- **Fast Raw-RGB RapidOCR Pipeline:** Single-pass full-frame RapidOCR extraction without destructive binarization, preserving low-contrast colored/gray UI text with symmetric edge-clamped bounding-box padding and proportional single-token substring slicing.
- **Hybrid Sensitive Data Detection:**
  - Deterministic regex + checksum validation (Luhn for cards, Verhoeff for Aadhaar, PAN, IFSC, UPI, OTP, API keys, JWTs, DB URIs).
  - User-editable rules in [`config/sensitive_rules.json`](config/sensitive_rules.json) with slash-boundary hardening.
  - Layout-aware anchor detection (values beside or below headings) and CV cursive signature detection.
  - Local NER (`GLiNER` with `spaCy` fallback) + offline scikit-learn sensitivity classifier (`scripts/train_classifier.py`).
- **Spatial Deduplication (`IoU` / `IoA`):** [`modules/finding_resolver.py`](modules/finding_resolver.py) collapses duplicate detections, merges multi-line address blocks, and resolves parent-child bounding boxes without swallowing granular tokens.
- **Interactive Result Canvas:** Area-ordered `z-index` layering and `stopPropagation()` click isolation in [`templates/result.html`](templates/result.html) allow toggling nested findings independently, alongside live risk-score recalculation.
- **Endpoint Counter-Surveillance:**
  - **Live Privacy Mode:** Captures screen regions, masks detected secrets in real time, and serves a masked stream for screen sharing.
  - **Clipboard Guard & Canary Trap:** Detects copied secrets, auto-purges sensitive clipboard items, and plants localhost canary tokens to detect clipboard scrapers.
  - **Event-Driven Shoulder-Surfer Check:** Single-frame webcam check (`src/surveillance/camera_trigger.py`) with immediate hardware release, Collaboration Mode toggle, and cooldown-guarded OS hooks (`modules/os_surveillance.py`).
  - **Invisible Protection:** AES-256-GCM encrypted recovery manifest embedded via steganography (`modules/invisible_protection.py`).

---

## Benchmark Results

Measured locally on CPU using `python scripts/benchmark_ocr_pipeline.py --repeat 3` (after model warmup):

| Benchmark Case | Preprocess P50 | OCR P50 | OCR P95 | E2E P50 | E2E P95 | Findings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p Sparse UI (`1920x1080`) | 2.4 ms | 730.0 ms | 1313.6 ms | **826.9 ms** | 1469.6 ms | 6 |
| 4K High-Res Console (`3840x2160`) | 7.9 ms | 1816.4 ms | 3394.8 ms | **1919.0 ms** | 3049.4 ms | 3 |
| Dense Terminal Dump (`1920x1080`) | 2.6 ms | 13407.2 ms | 13803.2 ms | **15472.3 ms** | 15823.8 ms | 1 |

**Offline ML Sensitivity Classifier** (`python scripts/train_classifier.py`):
- Trained on 324 local examples in **185.4 ms**
- Stratified 5-fold CV: **Accuracy = 0.901**, **Sensitive F1 = 0.905**

---

## Local Setup & Usage

### Prerequisites
- Python 3.11+ (Windows 10/11 recommended for Win32 clipboard, display affinity, and screenshot-watcher hooks)

### Installation
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Application
```bash
python run.py
```
Open `http://127.0.0.1:5000` in your browser.

### Train the Local ML Classifier
```bash
python scripts/train_classifier.py
```

### Run Benchmarks & Tests
```bash
# Run OCR & end-to-end latency benchmark
python scripts/benchmark_ocr_pipeline.py --repeat 3

# Run unit test suite (fast CI suite)
python -m pytest tests --ignore=tests/test_batch_processing.py --ignore=tests/test_surveillance.py -v
```

---

## Known Limitations

- **Dense Text CPU Latency:** Full-frame RapidOCR + GLiNER inference on dense 1080p terminal dumps (~500 tokens) takes ~15s on CPU without GPU acceleration.
- **First-Run Model Warmup:** Initial cold-start loading of RapidOCR ONNX and GLiNER weights adds ~15–25s on the first request; subsequent scans reuse cached in-memory models.
- **Windows-Specific Hooks:** Win32 display affinity (`SetWindowDisplayAffinity`), `pywin32` clipboard listeners, and `ScreenshotWatcher` are Windows-only; non-Windows hosts fall back gracefully to the web scanner and browser live-privacy stream.
