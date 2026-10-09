"""Encrypted recovery manifest for Invisible Protection, hidden inside a PNG.

What this module does
---------------------
* Seals the recovery data (original pixels of each protected region plus a small
  JSON manifest) with AES-256-GCM. The key comes from the recipient passphrase
  through scrypt (salt and nonce are fresh random bytes per image). Nothing in
  the image can decrypt itself: without the passphrase the payload is opaque.
* Binds the sealed payload to the protected image: the AES-GCM additional data
  contains a SHA-256 of the image with every pixel's lowest bit cleared, so any
  pixel edit (other than the embedding itself) makes restoration fail.
* Hides the sealed container in the lowest bit of the R, G and B values of the
  pixels OUTSIDE the protected regions (each touched value changes by at most
  1), and also stores a copy in a PNG text chunk. The pixel copy survives tools
  that drop PNG metadata but keep pixels; the chunk survives tools that keep
  the file but alter pixels slightly. Lossy formats (JPEG, chat-app
  recompression, resizing) destroy both; restoration then fails safely.

Steganography only hides WHERE the data is. Confidentiality and integrity come
from AES-256-GCM, not from hiding.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import secrets
import struct
import zlib
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

MAGIC = b"SNSC"
FORMAT_VERSION = 1
KDF_SCRYPT = 1
SCRYPT_LOG2_N = 15            # n = 32768, r = 8 -> ~32 MB, ~0.1-0.3 s per derivation
SCRYPT_R = 8
SCRYPT_P = 1
SALT_LEN = 16
NONCE_LEN = 12
PNG_TEXT_KEY = "SnapSecure-Protection"
MAX_CONTAINER_BYTES = 16 * 1024 * 1024      # refuse anything larger (malicious payloads)
MAX_MANIFEST_JSON = 256 * 1024
MAX_REGIONS = 512
MIN_PASSPHRASE_LEN = 5

# MAGIC(4) ver(1) kdf(1) log2n(1) r(1) p(1) salt(16) nonce(12) w(4) h(4) hash(32) ct_len(4)
_HEADER = struct.Struct(">4sBBBBB16s12sII32sI")


class ManifestError(Exception):
    """Restoration problem with a message that is safe to show the user."""


@dataclass
class RegionRecord:
    bbox: Tuple[int, int, int, int]      # x1, y1, x2, y2 (exclusive)
    kind: str                            # finding type label, e.g. "Aadhaar Number"
    original_png: bytes                  # lossless original pixels of the region


# --- passphrases ----------------------------------------------------------------

_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # no 0/O/1/I confusion


def generate_passphrase(groups: int = 5) -> str:
    """Random recovery passphrase, ~100 bits: e.g. 'K7Q2-M9XD-4TPA-HW3N-R8BE'."""
    return "-".join("".join(secrets.choice(_ALPHABET) for _ in range(4)) for _ in range(groups))


def check_passphrase(passphrase: str) -> None:
    if not isinstance(passphrase, str) or len(passphrase.strip()) < MIN_PASSPHRASE_LEN:
        raise ManifestError(f"Use a recovery passphrase of at least {MIN_PASSPHRASE_LEN} characters.")


def _derive_key(passphrase: str, salt: bytes, log2n: int, r: int, p: int) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    if not (10 <= log2n <= 20 and 1 <= r <= 16 and 1 <= p <= 4):
        raise ManifestError("The protection data uses unsupported key settings.")
    return Scrypt(salt=salt, length=32, n=1 << log2n, r=r, p=p).derive(passphrase.strip().encode("utf-8"))


# --- image fingerprint ------------------------------------------------------------

def content_hash(rgb: np.ndarray) -> bytes:
    """SHA-256 of the image with every value's lowest bit cleared.

    Embedding only ever touches lowest bits, so this is identical before and
    after embedding, and changes if anything else in the image changes.
    """
    arr = np.ascontiguousarray(rgb[:, :, :3] & 0xFE, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(struct.pack(">II", arr.shape[1], arr.shape[0]))
    h.update(arr.tobytes())
    return h.digest()


# --- sealing ------------------------------------------------------------------------

def _pack_plaintext(manifest: dict, regions: List[RegionRecord]) -> bytes:
    blobs, entries, offset = [], [], 0
    for r in regions:
        entries.append({"bbox": list(map(int, r.bbox)), "type": str(r.kind)[:64],
                        "offset": offset, "length": len(r.original_png)})
        blobs.append(r.original_png)
        offset += len(r.original_png)
    body = dict(manifest)
    body["regions"] = entries
    js = json.dumps(body, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(js)) + js + b"".join(blobs)


def seal(protected_rgb: np.ndarray, manifest: dict, regions: List[RegionRecord], passphrase: str) -> bytes:
    """Return the sealed container bytes for this protected image."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    check_passphrase(passphrase)
    if len(regions) > MAX_REGIONS:
        raise ManifestError("Too many regions to protect in one image.")
    h, w = protected_rgb.shape[:2]
    salt, nonce = secrets.token_bytes(SALT_LEN), secrets.token_bytes(NONCE_LEN)
    key = _derive_key(passphrase, salt, SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P)
    plaintext = zlib.compress(_pack_plaintext(manifest, regions), 6)
    digest = content_hash(protected_rgb)
    # ct_len is known up front: GCM adds a 16-byte tag.
    header = _HEADER.pack(MAGIC, FORMAT_VERSION, KDF_SCRYPT, SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P,
                          salt, nonce, w, h, digest, len(plaintext) + 16)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, header)    # header = authenticated data
    body = header + ciphertext
    if len(body) + 4 > MAX_CONTAINER_BYTES:
        raise ManifestError("The recovery data is too large for this image.")
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def parse_header(container: bytes, image_rgb: np.ndarray) -> dict:
    """Structural checks that need no passphrase. Raises ManifestError."""
    if len(container) < _HEADER.size + 16 + 4 or len(container) > MAX_CONTAINER_BYTES:
        raise ManifestError("No valid SnapSecure protection data was found in this image.")
    body, crc = container[:-4], struct.unpack(">I", container[-4:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise ManifestError("The protection data in this image is corrupted.")
    (magic, ver, kdf, log2n, r, p, salt, nonce, w, h, digest, ct_len) = _HEADER.unpack(body[:_HEADER.size])
    if magic != MAGIC:
        raise ManifestError("No valid SnapSecure protection data was found in this image.")
    if ver != FORMAT_VERSION or kdf != KDF_SCRYPT:
        raise ManifestError("This image was protected by an unsupported SnapSecure version.")
    if ct_len != len(body) - _HEADER.size:
        raise ManifestError("The protection data in this image is corrupted.")
    ih, iw = image_rgb.shape[:2]
    if (w, h) != (iw, ih):
        raise ManifestError(f"The image was resized ({w}x{h} expected, got {iw}x{ih}); "
                            "it can only be restored from the original PNG.")
    if content_hash(image_rgb) != digest:
        raise ManifestError("The image was modified after it was protected; restoration was refused.")
    return {"header": body[:_HEADER.size], "ciphertext": body[_HEADER.size:], "log2n": log2n,
            "r": r, "p": p, "salt": salt, "nonce": nonce, "width": w, "height": h}


def unseal(container: bytes, image_rgb: np.ndarray, passphrase: str) -> Tuple[dict, List[RegionRecord]]:
    """Authenticate + decrypt. Raises ManifestError with a user-safe message."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    check_passphrase(passphrase)
    info = parse_header(container, image_rgb)
    key = _derive_key(passphrase, info["salt"], info["log2n"], info["r"], info["p"])
    try:
        compressed = AESGCM(key).decrypt(info["nonce"], info["ciphertext"], info["header"])
    except InvalidTag:
        raise ManifestError("Wrong recovery passphrase, or the protection data was tampered with.") from None
    plaintext = _bounded_decompress(compressed, MAX_CONTAINER_BYTES * 4)
    return _unpack_plaintext(plaintext, info["width"], info["height"])


def _bounded_decompress(data: bytes, limit: int) -> bytes:
    d = zlib.decompressobj()
    out = d.decompress(data, limit)
    if d.unconsumed_tail:
        raise ManifestError("The protection data is larger than allowed.")
    return out


def _unpack_plaintext(plaintext: bytes, width: int, height: int):
    if len(plaintext) < 4:
        raise ManifestError("The protection data is incomplete.")
    js_len = struct.unpack(">I", plaintext[:4])[0]
    if js_len > MAX_MANIFEST_JSON or 4 + js_len > len(plaintext):
        raise ManifestError("The protection data is malformed.")
    try:
        manifest = json.loads(plaintext[4:4 + js_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ManifestError("The protection data is malformed.") from None
    blob = plaintext[4 + js_len:]
    entries = manifest.get("regions")
    if not isinstance(entries, list) or len(entries) > MAX_REGIONS:
        raise ManifestError("The protection data is malformed.")
    regions = []
    for e in entries:
        try:
            x1, y1, x2, y2 = (int(v) for v in e["bbox"])
            off, ln = int(e["offset"]), int(e["length"])
        except (KeyError, TypeError, ValueError):
            raise ManifestError("The protection data is malformed.") from None
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ManifestError("The protection data has an invalid region.")
        if off < 0 or ln <= 0 or off + ln > len(blob):
            raise ManifestError("The protection data is malformed.")
        regions.append(RegionRecord((x1, y1, x2, y2), str(e.get("type", ""))[:64], blob[off:off + ln]))
    return manifest, regions


# --- hiding the container in pixel LSBs ---------------------------------------------
#
# Carrier positions depend only on the image size, never on the (encrypted)
# region list, so a recipient can find the data before decrypting anything.
# Slot i is value index (i * step) mod N over all R,G,B values, with step
# coprime to N: the bits spread evenly over the whole image instead of
# piling up in the top rows. Slots that fall inside a protected region are
# harmless: those pixels are replaced on restore, and the OCR-resistance
# check runs on the final (embedded) image.

def _carrier_step(n: int) -> int:
    import math
    step = int(n * 0.6180339887) | 1
    while math.gcd(step, n) != 1:
        step += 2
    return step


def _carrier_slots(n_values: int, count: int, start: int = 0) -> np.ndarray:
    step = _carrier_step(n_values)
    i = np.arange(start, start + count, dtype=np.int64)
    return (i * step) % n_values


def lsb_capacity_bytes(h: int, w: int) -> int:
    return (h * w * 3) // 8 - 4


def embed_lsb(rgb: np.ndarray, container: bytes) -> np.ndarray:
    """Copy of ``rgb`` with a 4-byte length prefix + ``container`` in the
    lowest bits of the carrier values (each changes by at most 1)."""
    out = np.ascontiguousarray(rgb[:, :, :3]).copy()
    payload = struct.pack(">I", len(container)) + container
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = out.reshape(-1)
    if bits.size > flat.size:
        raise ManifestError("The image is too small to hide the recovery data in its pixels.")
    idx = _carrier_slots(flat.size, bits.size)
    flat[idx] = (flat[idx] & 0xFE) | bits
    return out


def extract_lsb(rgb: np.ndarray) -> Optional[bytes]:
    """Read a container back; None if there is no plausible one."""
    flat = np.ascontiguousarray(rgb[:, :, :3]).reshape(-1)
    if flat.size < 32 + _HEADER.size * 8:
        return None
    n = int.from_bytes(np.packbits(flat[_carrier_slots(flat.size, 32)] & 1).tobytes(), "big")
    if n < _HEADER.size + 20 or n > MAX_CONTAINER_BYTES or 32 + n * 8 > flat.size:
        return None
    data = np.packbits(flat[_carrier_slots(flat.size, n * 8, start=32)] & 1).tobytes()
    return data if data[:4] == MAGIC else None


# --- PNG I/O -------------------------------------------------------------------------

def png_bytes(rgb: np.ndarray, container: Optional[bytes] = None) -> bytes:
    """Lossless PNG; optionally with the container in a text chunk as well."""
    from PIL import Image, PngImagePlugin
    info = None
    if container is not None:
        info = PngImagePlugin.PngInfo()
        info.add_text(PNG_TEXT_KEY, base64.b64encode(container).decode("ascii"), zip=True)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb[:, :, :3])).save(buf, format="PNG", pnginfo=info, optimize=False)
    return buf.getvalue()


def load_image(data: bytes, max_pixels: int = 40_000_000):
    """Decode an uploaded image -> (rgb uint8 array, format, png_text_container or None)."""
    from PIL import Image, UnidentifiedImageError
    if not data:
        raise ManifestError("The uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = (img.format or "").upper()
        if img.width * img.height > max_pixels:
            raise ManifestError("The image is too large.")
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ManifestError("The file is not a readable image.") from None
    chunk = None
    text = getattr(img, "text", None) or {}
    raw = text.get(PNG_TEXT_KEY)
    if raw and len(raw) <= MAX_CONTAINER_BYTES * 2:
        try:
            chunk = base64.b64decode(raw, validate=True)
        except (ValueError, TypeError):
            chunk = None
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    return rgb, fmt, chunk


def encode_region_png(rgb_region: np.ndarray) -> bytes:
    return png_bytes(rgb_region)


def decode_region_png(data: bytes, expect_w: int, expect_h: int) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError
    try:
        img = Image.open(io.BytesIO(data))
        if img.format != "PNG" or img.size != (expect_w, expect_h):
            raise ManifestError("The protection data has an invalid region image.")
        img.load()
    except (UnidentifiedImageError, OSError):
        raise ManifestError("The protection data has an invalid region image.") from None
    return np.asarray(img.convert("RGB"), dtype=np.uint8)
