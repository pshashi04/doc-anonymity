"""Stage 9 — Verify (privacy/quality gate).

Re-OCR the synthetic rectified page and confirm none of the original tokens
survived. A document only ships if it passes. (Trademark / perceptual-hash
checks for figures & logos attach here in later phases.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set, Optional
import numpy as np
import cv2

from ..idr import Document
from ..adapters.ocr_base import OCRAdapter

_WORD = re.compile(r"[a-z0-9]+")


def _ahash(gray_box: np.ndarray) -> int:
    if gray_box.size == 0:
        return 0
    small = cv2.resize(gray_box, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _tokens(s: str, min_len: int = 4) -> Set[str]:
    return {t for t in _WORD.findall(s.lower()) if len(t) >= min_len}


_NUMSEQ = re.compile(r"\d{4,}")  # long digit runs (ids, account/VAT numbers)


def _num_tokens(s: str) -> Set[str]:
    return set(_NUMSEQ.findall(s))


def _content_mask(page_bgr: np.ndarray) -> np.ndarray:
    """Foreground 'content' = ink/graphics that is not paper-white."""
    hsv = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    return ((S > 45) | (V < 170)).astype(np.uint8)


def _detected_mask(page_bgr, doc) -> np.ndarray:
    m = np.zeros(page_bgr.shape[:2], np.uint8)
    for page in doc.pages:
        for el in page.all_elements():
            if el.type in ("word", "cell", "figure", "logo", "text_line"):
                x, y, w, h = [int(round(v)) for v in el.bbox_aabb]
                cv2.rectangle(m, (max(0, x), max(0, y)), (x + w, y + h), 1, -1)
    return m


@dataclass
class VerifyReport:
    passed: bool
    leaked_tokens: List[str] = field(default_factory=list)
    original_token_count: int = 0
    synthetic_token_count: int = 0
    similar_figures: List[str] = field(default_factory=list)  # ids too close to original
    coverage: float = 1.0                                     # detected/content area
    low_coverage: bool = False
    review: bool = False                                      # passed text/fig but needs human review

    def summary(self) -> str:
        if self.review:
            status = "REVIEW"
        elif self.passed:
            status = "PASS"
        else:
            status = "FAIL"
        return (f"[{status}] privacy gate — original tokens: "
                f"{self.original_token_count}, leaked: {len(self.leaked_tokens)}, "
                f"unchanged figures/logos: {len(self.similar_figures)}, "
                f"coverage: {self.coverage:.0%}")


def verify(synthetic_page_bgr: np.ndarray, doc: Document, ocr: OCRAdapter,
           leak_threshold: int = 0, original_page_bgr: Optional[np.ndarray] = None,
           fig_min_hamming: int = 8, min_coverage: float = 0.45) -> VerifyReport:
    # --- text leakage ---
    original: Set[str] = set()
    for page in doc.pages:
        for el in page.all_elements():
            if el.original and el.original.text:
                original |= _tokens(el.original.text)

    out_words = ocr.recognize(synthetic_page_bgr)
    out_tokens: Set[str] = set()
    out_nums: Set[str] = set()
    for w in out_words:
        out_tokens |= _tokens(w.text)
        out_nums |= _num_tokens(w.text)
    # long original digit sequences (VAT/account/ids) must not survive either
    orig_nums: Set[str] = set()
    for page in doc.pages:
        for el in page.all_elements():
            if el.original and el.original.text:
                orig_nums |= _num_tokens(el.original.text)
    leaked = sorted((original & out_tokens) | (orig_nums & out_nums))

    # --- figure/logo dissimilarity (must differ from original region) ---
    similar: List[str] = []
    if original_page_bgr is not None:
        og = cv2.cvtColor(original_page_bgr, cv2.COLOR_BGR2GRAY)
        sg = cv2.cvtColor(synthetic_page_bgr, cv2.COLOR_BGR2GRAY)
        for page in doc.pages:
            for el in page.all_elements():
                if el.type not in ("figure", "logo"):
                    continue
                x, y, w, h = [int(round(v)) for v in el.bbox_aabb]
                d = _hamming(_ahash(og[max(0, y):y + h, max(0, x):x + w]),
                             _ahash(sg[max(0, y):y + h, max(0, x):x + w]))
                if d < fig_min_hamming:
                    similar.append(el.id)

    # --- content coverage: did we actually detect most of the page's content? ---
    coverage = 1.0
    if original_page_bgr is not None:
        content = _content_mask(original_page_bgr)
        det = _detected_mask(original_page_bgr, doc)
        content_area = int(content.sum())
        if content_area > 0:
            coverage = float(((content == 1) & (det == 1)).sum()) / content_area
    low_coverage = coverage < min_coverage

    text_fig_ok = (len(leaked) <= leak_threshold) and (len(similar) == 0)
    # low coverage means undetected content may remain -> needs review, not a clean pass
    passed = text_fig_ok and not low_coverage
    review = text_fig_ok and low_coverage
    return VerifyReport(passed=passed, leaked_tokens=leaked,
                        original_token_count=len(original),
                        synthetic_token_count=len(out_tokens),
                        similar_figures=similar, coverage=coverage,
                        low_coverage=low_coverage, review=review)
