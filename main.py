"""
main.py — FastAPI application entry point.

Run locally:
    uvicorn main:app --reload --port 8000

Interactive docs:
    http://localhost:8000/docs
"""

import logging
import sys
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from diff_service import compare_texts
from ocr import extract_text_from_bytes

# ---------------------------------------------------------------------------
# Logging — structured, goes to stdout so Docker / k8s can capture it
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Document Comparison API",
    description=(
        "Upload two contract images and receive a structured diff of their text "
        "content. Supports Arabic and English via PaddleOCR."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ALLOWED_MIME = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
}
_MAX_BYTES = 15 * 1024 * 1024  # 15 MB per file


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_upload(name: str, file: UploadFile) -> None:
    if file.content_type not in _ALLOWED_MIME:
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{name}' has unsupported type '{file.content_type}'. "
                f"Accepted: {', '.join(sorted(_ALLOWED_MIME))}"
            ),
        )


async def _read_file(name: str, file: UploadFile) -> bytes:
    try:
        data = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read '{name}': {exc}") from exc

    if not data:
        raise HTTPException(status_code=400, detail=f"'{name}' is empty.")

    if len(data) > _MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"'{name}' exceeds the {_MAX_BYTES // (1024 * 1024)} MB limit.",
        )
    return data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post(
    "/compare-documents",
    summary="Compare two document images",
    response_description="Structured list of differences between the two documents",
)
async def compare_documents(
    document1: UploadFile = File(..., description="Reference document image"),
    document2: UploadFile = File(..., description="Revised document image"),
) -> Dict[str, Any]:
    """
    Accept two document images, run OCR on each, normalise the Arabic/English
    text, and return a structured diff.

    **Response shape**
    ```json
    {
        "differences": [
            {
                "type": "modified | added | removed | modified (numeric)",
                "section": "Doc1 line 3 → Doc2 line 3",
                "old_value": "...",
                "new_value": "..."
            }
        ],
        "summary": "Found 2 difference(s): ..."
    }
    ```
    """
    logger.info(
        "Comparison request received — file1=%r file2=%r",
        document1.filename,
        document2.filename,
    )

    # Validate & read ------------------------------------------------------
    _validate_upload("document1", document1)
    _validate_upload("document2", document2)

    bytes1 = await _read_file("document1", document1)
    bytes2 = await _read_file("document2", document2)

    # OCR ------------------------------------------------------------------
    try:
        logger.info("Running OCR on document1…")
        text1 = extract_text_from_bytes(bytes1)
        logger.info("Running OCR on document2…")
        text2 = extract_text_from_bytes(bytes2)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected OCR failure.")
        raise HTTPException(status_code=500, detail="OCR processing failed unexpectedly.") from exc

    if not text1.strip() and not text2.strip():
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted from either document. "
                   "Check image quality or file format.",
        )

    logger.debug("doc1 text (%d chars): %r", len(text1), text1[:200])
    logger.debug("doc2 text (%d chars): %r", len(text2), text2[:200])

    # Diff -----------------------------------------------------------------
    try:
        result = compare_texts(text1, text2)
    except Exception as exc:
        logger.exception("Comparison step failed.")
        raise HTTPException(status_code=500, detail="Document comparison failed.") from exc

    logger.info(
        "Done — %d difference(s) found.", len(result.get("differences", []))
    )
    return result


@app.post("/ocr", summary="Extract text from a single image")
async def ocr_image(
    image: UploadFile = File(..., description="Document image to read"),
) -> Dict[str, Any]:
    """
    Upload one image and get back the extracted text lines.

    ```json
    {
        "lines": ["line 1 text", "line 2 text", ...],
        "full_text": "line 1 text\nline 2 text\n...",
        "line_count": 12
    }
    ```
    """
    _validate_upload("image", image)
    data = await _read_file("image", image)

    try:
        text = extract_text_from_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("OCR failure.")
        raise HTTPException(status_code=500, detail="OCR processing failed.") from exc

    lines = [l for l in text.splitlines() if l.strip()]
    return {"lines": lines, "full_text": text, "line_count": len(lines)}


@app.get("/health", summary="Service health check")
async def health() -> Dict[str, str]:
    return {"status": "ok", "service": "document-comparison"}


@app.get("/", include_in_schema=False)
async def root() -> Dict[str, str]:
    return {"message": "Document Comparison API — see /docs for usage."}
