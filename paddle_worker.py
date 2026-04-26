"""
paddle_worker.py — Standalone PaddleOCR worker (Python 3.11).

Key fixes applied:
  1. enable_mkldnn=False     — avoids oneDNN crash on this machine
  2. _fix_direction()        — reverses Arabic text from visual→logical order
  3. _merge_rows()           — groups boxes on the same line; merges RTL
  4. No binarisation         — preserves digit / numeral detail
"""

import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

_ocr: "PaddleOCR | None" = None


def get_ocr() -> "PaddleOCR":
    global _ocr
    if _ocr is None:
        _ocr = PaddleOCR(
            use_angle_cls=True,
            lang="ar",
            show_log=False,
            use_gpu=False,
            enable_mkldnn=False,
            cpu_threads=4,
            det_db_score_mode="slow",
            det_db_unclip_ratio=2.0,   # larger boxes → fewer split words
            det_db_thresh=0.3,         # detect fainter strokes
            det_db_box_thresh=0.4,
        )
    return _ocr


# ---------------------------------------------------------------------------
# Direction correction
# ---------------------------------------------------------------------------

def _is_arabic(c: str) -> bool:
    cp = ord(c)
    return (0x0600 <= cp <= 0x06FF or
            0xFB50 <= cp <= 0xFDFF or
            0xFE70 <= cp <= 0xFEFF)


def _fix_direction(text: str) -> str:
    """
    PaddleOCR 2.x Arabic model outputs characters in visual L→R order.
    Reversing the string restores the correct Unicode logical (RTL) order.
    Only applied when text is ≥35 % Arabic characters.
    """
    stripped = text.replace(" ", "")
    if not stripped:
        return text
    ratio = sum(1 for c in stripped if _is_arabic(c)) / len(stripped)
    return text[::-1] if ratio >= 0.35 else text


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


def _preprocess(img: np.ndarray) -> np.ndarray:
    """Grayscale + denoise + CLAHE + sharpen. No binarisation (preserves digits)."""
    img = _resize(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = np.clip(cv2.filter2D(enhanced, -1, kernel), 0, 255).astype(np.uint8)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)


# ---------------------------------------------------------------------------
# Row merging
# ---------------------------------------------------------------------------

def _merge_rows(detections: list, y_tol: int = 12, col_gap_ratio: float = 0.25) -> list:
    """
    Group detection boxes whose y-centers are within y_tol pixels of each other
    (same text line), then merge their texts in right-to-left order (Arabic RTL).

    col_gap_ratio: if the horizontal gap between two consecutive boxes in a row
    exceeds this fraction of the image width, they are treated as separate
    columns (table layout) and kept as separate output lines instead of merged.
    This prevents "أولاً:" from being glued to the name on the next column.
    """
    if not detections:
        return []

    detections = sorted(detections, key=lambda d: d["y_center"])

    # Estimate image width from max x_center seen
    img_width = max(d["x_center"] for d in detections) * 1.3 if detections else 1600
    max_col_gap = img_width * col_gap_ratio

    # --- Group into rows by y proximity ---
    rows: list[list] = []
    current_row: list = [detections[0]]

    for det in detections[1:]:
        if det["y_center"] - current_row[0]["y_center"] <= y_tol:
            current_row.append(det)
        else:
            rows.append(current_row)
            current_row = [det]
    rows.append(current_row)

    # --- Within each row: split on column gaps, then merge each segment RTL ---
    merged = []
    for row in rows:
        # Sort boxes by x_center to detect gaps
        row_by_x = sorted(row, key=lambda d: d["x_center"])

        # Split row into column segments where horizontal gap is too large
        segments: list[list] = [[row_by_x[0]]]
        for box in row_by_x[1:]:
            prev = segments[-1][-1]
            gap = box["x_center"] - prev["x_center"]
            if gap > max_col_gap:
                segments.append([box])
            else:
                segments[-1].append(box)

        for seg in segments:
            if len(seg) == 1:
                merged.append(seg[0])
                continue

            # RTL: join largest-x-center first
            all_text = " ".join(d["text"] for d in seg)
            stripped = all_text.replace(" ", "")
            is_rtl = (
                sum(1 for c in stripped if _is_arabic(c)) / len(stripped) >= 0.35
                if stripped else False
            )
            seg_sorted = sorted(seg, key=lambda d: d["x_center"], reverse=is_rtl)
            merged_text = " ".join(d["text"] for d in seg_sorted).strip()
            avg_conf = sum(d["confidence"] for d in seg_sorted) / len(seg_sorted)
            avg_y = sum(d["y_center"] for d in seg_sorted) / len(seg_sorted)
            merged.append({
                "text": merged_text,
                "confidence": round(avg_conf, 4),
                "y_center": round(avg_y, 1),
            })

    # Re-sort after column splitting may reorder items
    merged.sort(key=lambda d: d["y_center"])
    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _write(data: list) -> None:
    sys.stdout.buffer.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.write(b"\n")
    sys.stdout.buffer.flush()


def main() -> None:
    if len(sys.argv) < 2:
        _write([])
        return

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        sys.stderr.write(f"File not found: {image_path}\n")
        _write([])
        sys.exit(1)

    pil = Image.open(image_path)
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    img = _preprocess(np.array(pil))

    raw = get_ocr().ocr(img, cls=True)

    detections = []
    if raw and raw[0]:
        for line in raw[0]:
            box, (text, confidence) = line[0], line[1]
            text = text.strip()
            if confidence < 0.3 or not text:
                continue
            text = _fix_direction(text)
            y_center = sum(pt[1] for pt in box) / len(box)
            x_center = sum(pt[0] for pt in box) / len(box)
            detections.append({
                "text": text,
                "confidence": round(confidence, 4),
                "y_center": round(y_center, 1),
                "x_center": round(x_center, 1),
            })

    detections = _merge_rows(detections, y_tol=18)
    _write(detections)


if __name__ == "__main__":
    main()
