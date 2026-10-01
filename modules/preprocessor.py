"""In-memory image preprocessing for SnapSecure.

Sensitive screenshots must not be copied into ``uploads/``. Every variant in
this module is a NumPy array and exists only for the lifetime of the scan cache.
Preserves raw RGB color channels to prevent color washout of light-green or gray UI text.
"""

import os

import cv2
import numpy as np


def decode_image(image_source):
    """Decode bytes/arrays/paths into an uncompressed BGR/RGB image array without destructive binarization."""
    if isinstance(image_source, np.ndarray):
        image = image_source.copy()
    elif isinstance(image_source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(image_source, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    elif isinstance(image_source, (str, os.PathLike)):
        image = cv2.imread(os.fspath(image_source), cv2.IMREAD_COLOR)
    elif hasattr(image_source, "convert"):  # PIL Image
        rgb = np.array(image_source.convert("RGB"))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    elif isinstance(image_source, dict) and "image" in image_source:
        return decode_image(image_source["image"])
    elif isinstance(image_source, (list, tuple)) and len(image_source) > 0:
        return decode_image(image_source[0])
    else:
        image = None

    if image is None or image.size == 0:
        raise ValueError("Unable to read the uploaded image.")
    return image


def preprocess_image(image_source, upscale=False):
    """Return raw uncompressed image variants preserving full color fidelity."""
    original = decode_image(image_source)
    return [{"name": "original", "image": original, "scale": 1.0}]


def extract_text_regions(image_source, target_height=720, padding=10):
    """Legacy helper returning full-scan pass-through to prevent sequential crop latency."""
    return [], True
