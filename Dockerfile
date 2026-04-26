FROM python:3.11-slim

WORKDIR /app

# System libs required by OpenCV and PaddlePaddle on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgomp1 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download PP-OCRv5 Arabic models so runtime cold-start is instant.
# PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK skips the connectivity test.
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
RUN python - <<'EOF'
from paddleocr import PaddleOCR
print("Downloading PP-OCRv5 Arabic models...")
PaddleOCR(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
)
print("Models downloaded successfully.")
EOF

# Application source (after pip install so code changes don't bust the layer cache)
COPY main.py ocr.py text_utils.py diff_service.py ./

EXPOSE 8000

# Single worker — OCR is CPU-bound and stateful (singleton engine)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
