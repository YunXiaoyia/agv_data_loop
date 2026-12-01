"""Zero-dependency pure-Python PNG encoder & image resize helper.

Ensures live camera browser previews and pure-Python MP4 sample muxing work
even on bare Python installations without OpenCV or Pillow.
"""

from __future__ import annotations

import struct
import zlib
from typing import Optional
import numpy as np


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_to_png(rgb: np.ndarray, compress_level: int = 1) -> bytes:
    """Encode an (H, W, 3) uint8 RGB numpy array into standard PNG bytes."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape {arr.shape}")

    try:
        import cv2  # type: ignore

        ok, buf = cv2.imencode(
            ".png",
            arr[:, :, ::-1],
            [int(cv2.IMWRITE_PNG_COMPRESSION), max(0, min(9, int(compress_level)))],
        )
        if ok:
            return buf.tobytes()
    except Exception:
        pass

    h, w, _ = arr.shape
    arr_c = np.ascontiguousarray(arr)
    # Prepend filter byte 0 (None) to each scanline
    scanlines = np.empty((h, w * 3 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = arr_c.reshape(h, w * 3)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit truecolor RGB
    idat = zlib.compress(scanlines.tobytes(), level=compress_level)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_rgb_to_bmp(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB numpy array into uncompressed 24-bit BGR BMP bytes."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape {arr.shape}")

    try:
        import cv2  # type: ignore

        ok, buf = cv2.imencode(".bmp", arr[:, :, ::-1])
        if ok:
            return buf.tobytes()
    except Exception:
        pass

    h, w, _ = arr.shape
    row_bytes = w * 3
    row_stride = (row_bytes + 3) & ~3
    pixel_size = row_stride * h
    file_size = 54 + pixel_size

    # Standard 24-bit uncompressed bottom-up BGR DIB
    bgr_flipped = np.ascontiguousarray(arr[::-1, :, ::-1], dtype=np.uint8)
    if row_stride == row_bytes:
        pixel_bytes = bgr_flipped.tobytes()
    else:
        padded = np.zeros((h, row_stride), dtype=np.uint8)
        padded[:, :row_bytes] = bgr_flipped.reshape(h, row_bytes)
        pixel_bytes = padded.tobytes()

    file_hdr = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    dib_hdr = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, pixel_size, 2835, 2835, 0, 0)
    return file_hdr + dib_hdr + pixel_bytes


def encode_rgb_to_jpeg(rgb: np.ndarray, quality: int = 75) -> Optional[bytes]:
    """Encode an (H, W, 3) uint8 RGB image into compact JPEG bytes via OpenCV if available."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape {arr.shape}")
    try:
        import cv2  # type: ignore

        ok, buf = cv2.imencode(
            ".jpg",
            arr[:, :, ::-1],
            [int(cv2.IMWRITE_JPEG_QUALITY), max(10, min(95, int(quality)))],
        )
        if ok:
            return buf.tobytes()
    except Exception:
        pass
    return None


def resize_rgb_nearest(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize (H, W, 3) uint8 image using cv2 if available, else fast vectorized numpy indexing."""
    h, w = img.shape[:2]
    if w == target_w and h == target_h:
        return np.ascontiguousarray(img, dtype=np.uint8)
    try:
        import cv2  # type: ignore

        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    except Exception:
        row_idx = (np.arange(target_h) * h // target_h).astype(np.intp)
        col_idx = (np.arange(target_w) * w // target_w).astype(np.intp)
        return np.ascontiguousarray(img[row_idx[:, None], col_idx[None, :]], dtype=np.uint8)
