# SnapSecure

SnapSecure is a college project for finding and hiding sensitive information in screenshots. It reads text from an image, detects private values, shows the risk level, and lets the user select which values should be redacted.

**SnapSecure is provided as a portable local Python application. It runs on the user’s own system through Flask at `127.0.0.1:5000`.**

## Main features

- Tesseract and EasyOCR hybrid text recognition
- Extra OCR mode for handwriting or low-quality screenshots
- Detection for Aadhaar, PAN, cards, email, phone, OTP, UPI, transaction details, names, addresses, and other sensitive values
- Detection when a value is beside or below a heading
- Duplicate and overlapping finding cleanup
- Original and current risk scores that change after redaction
- Select one finding, redact all, or clear the selected redactions
- Download the current redacted image
- Add new client-specific sensitive types without editing Python

## Privacy note

Uploaded screenshots are processed locally on the user's own PC. SnapSecure does not permanently save the original screenshot or its OCR preprocessing images.

Each scan is kept temporarily in memory under a random scan ID. Old scans expire automatically, and restarting SnapSecure clears all scans. Only the current generated preview and redacted download are available temporarily. The Flask server listens only on `127.0.0.1`, so it is not shared with other computers on the network.

Older versions of this project may have created files inside `uploads/` or `downloads/`. These folders are not used or served by the current version. Delete old screenshots manually before sharing the project.

## Windows requirements

- Windows 10 or Windows 11
- Python 3.10, 3.11, or 3.12
- Internet connection during installation
- Tesseract OCR is recommended

When installing Python, select **Add Python to PATH**.

Tesseract should be available on `PATH` or installed at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

EasyOCR is installed automatically from `requirements.txt`. Its free English model may be downloaded the first time it is used, so the first scan can take longer.

## Install on another Windows PC

1. Extract the complete SnapSecure ZIP file. Do not run it from inside the ZIP preview.
2. Open the extracted `SnapSecure` folder.
3. Open the `scripts` folder.
4. Double-click `install_windows.bat` once.
5. Wait while it creates `.venv` and installs the Python packages.
6. Double-click `run_windows.bat`.
7. Open `http://127.0.0.1:5000` if the browser does not open automatically.

The `.venv` folder belongs only to that PC. It is intentionally not included in the portable ZIP.

### Manual installation

If batch files are blocked, open Command Prompt inside the project folder and run:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run SnapSecure

Double-click:

```text
scripts\run_windows.bat
```

The script activates `.venv`, opens the browser, and starts SnapSecure at:

```text
http://127.0.0.1:5000
```

Keep the Command Prompt window open while using the app.

## Stop SnapSecure

Click the Command Prompt window and press:

```text
CTRL + C
```

Then close the window. All in-memory scans are removed when the program stops.

## Scan several screenshots at once

On the homepage, select multiple screenshots in the file picker (Ctrl+click or
Shift+click) and click **Start Processing**. Selecting one screenshot keeps the
original single-scan flow.

Each screenshot becomes an independent job with its own scan ID and runs
through the full pipeline (preprocessing, OCR, detection, resolution, risk,
highlighting) on a small background thread pool. You review one screenshot at
a time, in upload order, with **Previous / Next**: the normal result view
(highlights, click-to-redact, Redact All, Download) is shown for the current
screenshot while the rest keep processing in the background. Screenshots that
finished while you were reviewing open instantly; one still in progress shows
a loading state and appears automatically when ready. A failed screenshot
shows its own error and does not stop the others.

Settings (environment variables):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SNAPSECURE_MAX_BATCH_FILES` | `10` | Screenshots per batch (capped at `SNAPSECURE_MAX_SCANS`) |
| `SNAPSECURE_BATCH_WORKERS` | `min(4, CPU cores)`, at least 2 | Screenshots processed at the same time |
| `SNAPSECURE_MAX_FILE_MB` | `15` | Size limit per screenshot |
| `SNAPSECURE_MAX_REQUEST_MB` | `60` | Size limit for the whole upload |

The OCR engine (RapidOCR via ONNX Runtime) uses several CPU threads per image.
If a batch is slower than expected on your PC, try setting `OMP_THREAD_LIMIT=1`
before starting the app, then compare with `python scripts\benchmark_batch.py 5`.

## Live Privacy Mode (protected screen sharing)

Open **Live Privacy Mode** from the homepage (or go to `/live`). SnapSecure
captures your screen, hides sensitive regions, and publishes the masked video to
a **virtual camera**. Your monitor keeps showing the original; anyone who selects
the SnapSecure virtual camera in Google Meet / Zoom / Teams sees the masked
version. The real screen is never modified and nothing is written to disk or sent
off the machine.

Why a virtual camera and not an on-screen overlay: Windows composites one image
that both your monitor and every screen-capture API read, so an overlay that
hides data from viewers also hides it from you, and `SetWindowDisplayAffinity`
only works on windows your own process created (it is denied on Chrome or the
desktop). A separate video source is the only way to show you the original while
viewers get the masked frames.

One-time setup on the PC:

```bat
.venv\Scripts\activate
pip install mss pyvirtualcam
```

Install OBS Studio and click **Start Virtual Camera** once (then close OBS) so
the virtual-camera device is registered on Windows. After that, start SnapSecure,
open Live Privacy Mode, choose the categories to protect and a masking style
(blur / solid / pixelate), and click **Start**. In your meeting app, pick the
virtual camera shown on the status panel as your camera source.

Performance: the outgoing video runs at the target frame rate while OCR and
detection run on a background thread and refresh the masked regions a few times a
second; unchanged screens skip OCR entirely. Fast-moving content can briefly lag
the mask by one detection cycle, so treat it as a strong aid, not a guarantee for
rapidly scrolling secrets.

Not included (emergency blackout): a full-screen panic shield that blacks out the
screen for both you and viewers is a different, symmetric tool; it is documented
as an option but not wired in, because it hides the screen from you as well.

## Add a custom sensitive-data type

1. Start SnapSecure.
2. Click **Add a sensitive-data type without writing Python** on the homepage.
3. Enter a name such as `Patient ID`, `Employee ID`, or `Policy Number`.
4. Add alternate labels such as `UHID, MRN, Hospital No`.
5. Add example values such as `PAT123456, PAT987654`.
6. Select the pattern type and sensitivity level.
7. Enter sample text and click **Test Before Saving**.
8. Save the rule when the detected value is correct.

Rules are saved in `config/sensitive_rules.json`. For example, values `EMP12345` and `EMP67890` produce a pattern similar to `\bEMP[0-9]{5}\b`. The advanced regex field is optional.

## Create a clean portable ZIP

Run:

```bat
python packaging\create_package.py
```

This creates:

```text
packaging\SnapSecure_Portable.zip
```

The package includes the application code, templates, configuration, requirements, Windows scripts, and README. It excludes `.venv`, caches, `uploads`, `downloads`, temporary files, logs, old screenshots, and test outputs.

## Troubleshooting

### “Python was not found”

Install Python 3.10–3.12 and select **Add Python to PATH**. Close and reopen the project folder, then run `scripts\install_windows.bat` again.

### Package installation failed

Check the internet connection. Delete an incomplete `.venv` folder and run `scripts\install_windows.bat` again. EasyOCR and its supporting packages are large, so installation can take several minutes.

### Tesseract was not found

Install the Windows Tesseract OCR program. Add it to `PATH`, set the `TESSERACT_CMD` environment variable, or install it in `C:\Program Files\Tesseract-OCR`. SnapSecure can still try EasyOCR when Tesseract is unavailable.

### The first scan is slow

EasyOCR may be downloading or loading its model for the first time. Later scans reuse the same loaded reader.

### Port 5000 is already in use

Another Flask program may already be running. Stop the other program with `CTRL + C`, then run `scripts\run_windows.bat` again.

### A scan expired

For privacy, scans expire from memory. Upload the screenshot again and continue the review.

### OCR misses handwriting

Choose **Handwriting / low quality** from the OCR mode list before scanning. Clearer, tightly cropped images still give the best results.

### Detection debugging for development

`app.py` contains `DEBUG_DETECTIONS = False`. Keep it false during normal use.
Setting it to true prints OCR and finding counts plus removed duplicates in the
terminal. It does not save debug screenshots.

## Project structure

```text
SnapSecure/
|-- app.py
|-- modules/
|-- templates/
|-- static/
|-- config/
|-- temp/
|-- scripts/
|   |-- install_windows.bat
|   `-- run_windows.bat
|-- packaging/
|   `-- create_package.py
|-- tests/
|-- requirements.txt
|-- README.md
`-- .gitignore
```

The development copy also contains `tests/`. The clean portable ZIP may omit
the tests because they are not needed to run the application.

The easiest learning order is:

1. `app.py` – Flask routes and the complete scan flow
2. `modules/preprocessor.py` and `modules/ocr.py` – image preparation and OCR
3. `modules/detector.py` and `modules/layout_detector.py` – sensitive-data detection
4. `modules/finding_resolver.py` – duplicate finding cleanup
5. `modules/riskScore.py` – adaptive risk calculation
6. `modules/masker.py` – highlighting and redaction
7. `modules/custom_rules.py` – client rule builder

## Run the tests

If the `tests/` folder is present in your development copy, use:

```bat
.venv\Scripts\activate
python -m unittest discover -s tests -v
```

The tests cover Live Privacy Mode (detection reuse, masking, frame isolation, no value leakage, session start/stop), multi-screenshot batches (isolation, concurrency, per-image errors), privacy-safe uploads, duplicate resolution, email repair, heading-based detection, custom rules, and risk reduction.
