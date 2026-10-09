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

Open **Live Privacy Mode** from the homepage (or go to `/live`) and click
**Start**. SnapSecure captures your screen, masks sensitive values (solid black
by default; blur and pixelate are also available) and serves the masked copy as
a browser tab called **SnapSecure Protected View**. In Google Meet choose
**Present now -> Chrome Tab -> SnapSecure Protected View**. Viewers see the
masked copy; your own screen is never changed. No driver, second monitor or
webcam is needed, and nothing is written to disk.

* **Hide the whole screen** with the button on the Live page or the global
  hotkey **Ctrl+Alt+B**. Viewers see a black screen while sensitive-data
  detection keeps running underneath, so when you show the screen again the
  sensitive values are already masked.
* Mask style and categories can be changed while live.
* Optional: "blur changed areas until they are checked" is the safest mode
  (nothing new is shown before it has been checked) but blurrier.
* Keep the Protected View tab out of sight on the screen you share, otherwise it
  films itself and never goes idle.

## Invisible Protection (noisy screenshots you can restore)

**Protect:** scan a screenshot as usual, then on the results page click **Add
Noise & Download**. SnapSecure reuses the sensitive values it already found
(every occurrence, including repeats) and overwrites only those areas with
strong, low-contrast noise, then downloads the protected PNG. It runs in a
fraction of a second: no second scan, and no OCR engine is loaded. A recovery
key is generated and shown once on the page — save it, it is the only way back.

**Restore:** open **Invisible Protection** from the homepage (or go to
`/protect`), upload the protected PNG, enter the recovery key and click
**Restore Protected Image**. SnapSecure removes the noise and puts the original
values back.

How it works:

* The original pixels of each protected region are encrypted with **AES-256-GCM**
  using a key derived from the recovery key with **scrypt** (fresh random salt
  and nonce per image). The encrypted data also authenticates a fingerprint of
  the protected image, so a modified image is refused.
* The encrypted data is hidden in the lowest bit of pixels spread over the image
  (each changed value moves by 1) and copied into a PNG text chunk. Hiding is not
  the security: without the key the data is unreadable.
* The recovery key is generated for you (about 100 bits). The minimum length for
  a key you type on the Restore page is 5 characters. It is never stored or
  logged, and nothing in the image or the app can decrypt the data without it.

Only the original PNG works for restoring. JPEG copies, screenshots of the
image, resizing or chat-app recompression destroy the hidden data (restoring
then fails safely with a clear message). Pixels outside the protected boxes are
left unchanged apart from the hidden recovery data (+-1).

On blocking machine readers: the noise is tuned aggressively to defeat OCR and
vision models while a person who knows the format can still make the characters
out. These two abilities overlap a lot, so this is a genuine trade-off — a
top-tier vision model may still read a value that a human can, and pushing the
noise harder also makes it harder for people. The strength is three constants in
`modules/region_noise.py`. For data that must never be read by anyone, use a
solid mask (redact) instead.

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
