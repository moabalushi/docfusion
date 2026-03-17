"""OCR engine (DocTR, GPU when available)."""

from docfusion.ocr.engine import (
    get_device,
    create_predictor,
    run_ocr_on_image,
    run_ocr_on_image_bytes,
    run_ocr_on_records,
    doctr_to_words_bboxes,
)

__all__ = [
    "get_device",
    "create_predictor",
    "run_ocr_on_image",
    "run_ocr_on_image_bytes",
    "run_ocr_on_records",
    "doctr_to_words_bboxes",
]
