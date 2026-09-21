"""In-memory image preprocessing for SnapSecure.

Sensitive screenshots must not be copied into ``uploads/``.  Every variant in
this module is a NumPy array and exists only for the lifetime of the scan cache.
"""

import os

import cv2
import numpy as np


def decode_image(image_source):
    """Decode bytes/arrays (and legacy file paths) into a BGR image array."""
    if isinstance(image_source, np.ndarray):
        image = image_source.copy()
    elif isinstance(image_source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(image_source, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    elif isinstance(image_source, (str, os.PathLike)):
        # Kept for small scripts that still call this module directly.  The
        # Flask upload route never creates or passes a persistent upload path.
        image = cv2.imread(os.fspath(image_source), cv2.IMREAD_COLOR)
    else:
        image = None

    if image is None or image.size == 0:
        raise ValueError("Unable to read the uploaded image.")
    return image


def _variant(name, image, scale=1.0):
    return {"name": name, "image": image, "scale": float(scale)}


def preprocess_image(image_source, upscale=True):
    """Return OCR-friendly variants without writing any processed files.

    ``scale`` records how coordinates in a variant map back to the original:
    original_coordinate = variant_coordinate / scale.
    """
    original = decode_image(image_source)
    height, width = original.shape[:2]

    scale = 1.0
    if upscale and max(width, height) < 1600:
        scale = min(2.0, 1600.0 / max(width, height, 1))

    working = original
    if scale > 1.0:
        working = cv2.resize(
            original,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(denoised)
    _, otsu = cv2.threshold(
        contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    adaptive = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    variants = [
        _variant("original", original, 1.0),
        _variant("grayscale_contrast", contrast, scale),
        _variant("adaptive", adaptive, scale),
        _variant("otsu", otsu, scale),
    ]

    # Dark screenshots often become much easier to read after inversion.
    if float(np.mean(gray)) < 145:
        variants.append(_variant("inverted", cv2.bitwise_not(adaptive), scale))

    if scale > 1.0:
        variants.append(_variant("upscaled", working, scale))

    return variants
