"""
ocr.py — PaddleOCR 3.x (PP-OCRv5) extraction.

Preprocessing:  resize → denoise → CLAHE → unsharp mask
Detection:      PP-OCRv5_mobile_det  (default params — best for this document)
Recognition:    arabic_PP-OCRv5_mobile_rec
Post-process:   RTL-aware row merge + Arabic/digit spacing fix
"""

import io
import logging
import re

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine singleton
# ---------------------------------------------------------------------------

_ocr = None

_PADDLE_KWARGS = dict(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
)


def get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        logger.info("Initialising PaddleOCR…")
        _ocr = PaddleOCR(**_PADDLE_KWARGS)
        logger.info("PaddleOCR ready.")
    return _ocr


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def _is_arabic(c: str) -> bool:
    cp = ord(c)
    return (0x0600 <= cp <= 0x06FF or
            0xFB50 <= cp <= 0xFDFF or
            0xFE70 <= cp <= 0xFEFF)


def _fix_direction(text: str) -> str:
    # PP-OCRv5 outputs Arabic in correct Unicode logical order.
    return text


def _fix_spacing(text: str) -> str:
    """
    Fix space-merging errors that can be detected without Arabic NLP.

    Only the Arabic↔digit boundary is reliable without a morphological analyser:
    Arabic words naturally contain ال, و, ب internally (e.g. "فودافون", "إرسال",
    "خلال") so simple regex on those letters splits valid words incorrectly.
    """
    # Arabic ↔ digit boundary  ("الموافق2023" → "الموافق 2023")
    text = re.sub(r'([؀-ۿﭐ-﷿ﹰ-﻿])([0-9])', r'\1 \2', text)
    text = re.sub(r'([0-9])([؀-ۿﭐ-﷿ﹰ-﻿])', r'\1 \2', text)
    # Collapse multiple spaces
    return re.sub(r'  +', ' ', text).strip()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

_TARGET_LONG_EDGE = 1600
_MIN_LONG_EDGE = 1000


def _resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if _MIN_LONG_EDGE <= long_edge <= _TARGET_LONG_EDGE:
        return img
    target = _MIN_LONG_EDGE if long_edge < _MIN_LONG_EDGE else _TARGET_LONG_EDGE
    scale = target / long_edge
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interp)


def _crop_to_content(img: np.ndarray, margin: int = 20) -> np.ndarray:
    """Remove white scanner borders so the model focuses on text."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    ih, iw = img.shape[:2]
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(iw - x, w + 2 * margin)
    h = min(ih - y, h + 2 * margin)
    return img[y:y + h, x:x + w]



def _preprocess(img: np.ndarray) -> np.ndarray:
    """
    Minimal proven pipeline for clean Arabic contract scans.

    Tested and rejected (hurt accuracy on flat scanner output):
      - Shadow removal   — designed for phone photos with uneven lighting
      - Gamma correction — darkens bright scanner output into text strokes
      - Morph closing    — merges Arabic strokes that should stay separate
      - Adaptive sharpen — over-sharpens already-clear scans

    Only the border crop is added over the original baseline.
    """
    img = _crop_to_content(img)
    img = _resize(img)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    gray = np.clip(cv2.addWeighted(gray, 1.5, blurred, -0.5, 0), 0, 255).astype(np.uint8)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


# ---------------------------------------------------------------------------
# Row merging (RTL-aware)
# ---------------------------------------------------------------------------

def _merge_rows(detections: list, y_tol: int = 15,
                col_gap_ratio: float = 0.40) -> list:
    """
    Group boxes on the same text line (y-centers within y_tol px) then join
    in reading order: rightmost-first for Arabic (RTL), leftmost-first for LTR.
    Boxes separated by > col_gap_ratio × image width are kept as separate lines
    (handles two-column table layouts).
    """
    if not detections:
        return []

    detections = sorted(detections, key=lambda d: d["y_center"])
    img_width = max(d["x_center"] for d in detections) * 1.3
    max_col_gap = img_width * col_gap_ratio

    rows: list[list] = []
    current_row = [detections[0]]
    for det in detections[1:]:
        if det["y_center"] - current_row[0]["y_center"] <= y_tol:
            current_row.append(det)
        else:
            rows.append(current_row)
            current_row = [det]
    rows.append(current_row)

    merged = []
    for row in rows:
        row_by_x = sorted(row, key=lambda d: d["x_center"])
        segments: list[list] = [[row_by_x[0]]]
        for box in row_by_x[1:]:
            gap = box["x_center"] - segments[-1][-1]["x_center"]
            if gap > max_col_gap:
                segments.append([box])
            else:
                segments[-1].append(box)

        for seg in segments:
            if len(seg) == 1:
                merged.append(seg[0])
                continue
            all_text = " ".join(d["text"] for d in seg)
            stripped = all_text.replace(" ", "")
            is_rtl = (
                sum(1 for c in stripped if _is_arabic(c)) / len(stripped) >= 0.35
                if stripped else False
            )
            seg_sorted = sorted(seg, key=lambda d: d["x_center"], reverse=is_rtl)
            merged_text = " ".join(d["text"] for d in seg_sorted).strip()
            merged.append({
                "text": merged_text,
                "confidence": round(
                    sum(d["confidence"] for d in seg_sorted) / len(seg_sorted), 4
                ),
                "y_center": round(
                    sum(d["y_center"] for d in seg_sorted) / len(seg_sorted), 1
                ),
            })

    merged.sort(key=lambda d: d["y_center"])
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _load_rgb(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Image bytes are empty.")
    try:
        pil = Image.open(io.BytesIO(image_bytes))
        pil.verify()
    except UnidentifiedImageError:
        raise ValueError("Cannot identify image — unsupported or corrupt.")
    except Exception as exc:
        raise ValueError(f"Invalid image: {exc}") from exc
    pil = Image.open(io.BytesIO(image_bytes))
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    return np.array(pil)


def extract_text_from_bytes(image_bytes: bytes) -> str:
    raw = _load_rgb(image_bytes)
    processed = _preprocess(raw)

    try:
        result = get_ocr().predict(processed)
    except Exception as exc:
        logger.exception("PaddleOCR predict() failed.")
        raise ValueError(f"OCR engine error: {exc}") from exc

    if not result:
        logger.warning("OCR returned no result.")
        return ""

    detections = []
    for item in result:
        texts  = item.get("rec_texts",  [])
        scores = item.get("rec_scores", [])
        polys  = item.get("dt_polys",   [])

        for i, (text, score) in enumerate(zip(texts, scores)):
            text = text.strip()
            if score < 0.3 or not text:
                continue
            text = _fix_direction(text)

            if i < len(polys):
                poly = np.asarray(polys[i], dtype=float)
                y_center = float(poly[:, 1].mean())
                x_center = float(poly[:, 0].mean())
            else:
                continue

            detections.append({
                "text": text,
                "confidence": round(float(score), 4),
                "y_center": round(y_center, 1),
                "x_center": round(x_center, 1),
            })

    detections = _merge_rows(detections, y_tol=15, col_gap_ratio=0.40)
    lines = [_fix_spacing(d["text"]) for d in detections if d.get("text")]
    logger.info("Extracted %d lines.", len(lines))
    return "\n".join(lines)
