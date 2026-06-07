"""Stage 9 — Verify (privacy/quality gate).

Two checks; a document ships only if both pass:
  1. Text leak: re-OCR the synthetic page and confirm no original token survived.
  2. Trademark similarity: every replaced figure/logo must be visually different
     from the original it covers (pHash Hamming distance over the gate), so we
     never accidentally reproduce a real mark.

Failure here drives the pipeline's reseed-and-retry / drop-on-doubt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set
import numpy as np

from ..idr import Document
from ..adapters.ocr_base import OCRAdapter
from ..utils.phash import distance as phash_distance

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(s: str, min_len: int = 4) -> Set[str]:
    return {t for t in _WORD.findall(s.lower()) if len(t) >= min_len}


def _crop(img: np.ndarray, box) -> Optional[np.ndarray]:
    H, W = img.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return img[y0:y1, x0:x1]


@dataclass
class VerifyReport:
    passed: bool
    leaked_tokens: List[str] = field(default_factory=list)
    original_token_count: int = 0
    synthetic_token_count: int = 0
    too_similar: List[str] = field(default_factory=list)   # ids of figures/logos
    figure_checks: int = 0

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (f"[{status}] privacy gate — original tokens: "
                f"{self.original_token_count}, leaked: {len(self.leaked_tokens)}, "
                f"figure/logo checks: {self.figure_checks}, "
                f"too-similar: {len(self.too_similar)}")


def verify(synthetic_page_bgr: np.ndarray, doc: Document, ocr: OCRAdapter,
           leak_threshold: int = 0, original_page_bgr: Optional[np.ndarray] = None,
           trademark_min_hamming: int = 10) -> VerifyReport:
    # 1) text leak
    original: Set[str] = set()
    for page in doc.pages:
        for el in page.all_elements():
            if el.original and el.original.text:
                original |= _tokens(el.original.text)

    out_words = ocr.recognize(synthetic_page_bgr)
    out_tokens: Set[str] = set()
    for w in out_words:
        out_tokens |= _tokens(w.text)
    leaked = sorted(original & out_tokens)

    # 2) trademark similarity (only if we have the original to compare against)
    too_similar: List[str] = []
    checks = 0
    if original_page_bgr is not None:
        for page in doc.pages:
            for el in page.all_elements():
                if el.type not in ("figure", "logo"):
                    continue
                a = _crop(original_page_bgr, el.bbox_aabb)
                b = _crop(synthetic_page_bgr, el.bbox_aabb)
                if a is None or b is None:
                    continue
                checks += 1
                if phash_distance(a, b) < trademark_min_hamming:
                    too_similar.append(el.id)

    passed = len(leaked) <= leak_threshold and not too_similar
    return VerifyReport(
        passed=passed,
        leaked_tokens=leaked,
        original_token_count=len(original),
        synthetic_token_count=len(out_tokens),
        too_similar=too_similar,
        figure_checks=checks,
    )
