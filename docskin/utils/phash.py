"""Perceptual hash (pHash) + Hamming distance — the trademark-similarity gate.

Used by verify.py to confirm a replaced logo/figure is visually *different* from
the original it covers (so we never accidentally reproduce a real trademark).
DCT-based pHash, numpy/scipy only — no model weights, runs everywhere.
"""
from __future__ import annotations

import numpy as np
import cv2


def phash(image_bgr: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """64-bit DCT perceptual hash (returned as a Python int bitmask)."""
    img_size = hash_size * highfreq_factor
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(gray.astype(np.float32))
    low = dct[:hash_size, :hash_size]
    # Exclude the DC term (low[0, 0]) from the median to keep the hash informative.
    med = np.median(low[1:, 1:]) if hash_size > 1 else low.mean()
    bits = (low > med).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(bool(b))
    return value


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two integer hashes."""
    return bin(a ^ b).count("1")


def distance(image_a_bgr: np.ndarray, image_b_bgr: np.ndarray,
             hash_size: int = 8) -> int:
    """Convenience: pHash Hamming distance between two image crops (0 == identical)."""
    return hamming(phash(image_a_bgr, hash_size), phash(image_b_bgr, hash_size))
