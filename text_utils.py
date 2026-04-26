"""
text_utils.py — Text cleaning and normalization for Arabic and English.

Normalization is used only for comparison; original (lightly cleaned) text
is returned in the diff response so callers see readable output.
"""

import re
import unicodedata
from typing import List

# Arabic diacritics (tashkeel / harakat) range
_DIACRITICS_RE = re.compile(
    r"[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۤۧۨ-ۭ]"
)

# Alef variants → plain alef
_ALEF_RE = re.compile(r"[أإآٱ]")

# Alef maqsura → ya
_ALEF_MAQSURA_RE = re.compile(r"ى")

# Ta marbuta → ha (aggressive; required by spec)
_TA_MARBUTA_RE = re.compile(r"ة")

# Waw with hamza → waw
_WAW_HAMZA_RE = re.compile(r"ؤ")

# Ya with hamza → ya
_YA_HAMZA_RE = re.compile(r"ئ")

# Collapse any run of whitespace (including Arabic zero-width chars) to a single space
_WHITESPACE_RE = re.compile(r"[\s​‌‍﻿]+")


def remove_diacritics(text: str) -> str:
    return _DIACRITICS_RE.sub("", text)


def normalize_arabic(text: str) -> str:
    text = _ALEF_RE.sub("ا", text)
    text = _ALEF_MAQSURA_RE.sub("ي", text)
    text = _TA_MARBUTA_RE.sub("ه", text)
    text = _WAW_HAMZA_RE.sub("و", text)
    text = _YA_HAMZA_RE.sub("ي", text)
    return text


def clean_text(text: str) -> str:
    """Light cleaning: collapse whitespace, strip edges. Preserves original chars."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_for_comparison(text: str) -> str:
    """
    Full pipeline used when feeding text into the diff algorithm.
    Returns lowercase, diacritic-free, normalized Arabic + trimmed whitespace.
    """
    text = remove_diacritics(text)
    text = normalize_arabic(text)
    text = clean_text(text)
    text = text.lower()  # handles English tokens inside Arabic docs
    return text


def split_into_sections(text: str) -> List[str]:
    """
    Split extracted OCR text into comparable line-level sections.
    Empty / whitespace-only lines are dropped.
    """
    lines = text.splitlines()
    return [clean_text(line) for line in lines if clean_text(line)]
