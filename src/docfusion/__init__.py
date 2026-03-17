"""
DocFusion: document understanding and structured extraction.
Production-ready pipeline (OCR + LayoutLMv3 extraction).
"""

__version__ = "0.2.0"

from docfusion.io import load_jsonl, save_jsonl, resolve_image_path, iter_records_with_images
from docfusion.preprocessing import (
    normalize_total,
    normalize_date,
    clean_vendor,
    clean_record_fields,
    build_cleaned_records,
)
from docfusion.ocr import (
    get_device,
    create_predictor,
    run_ocr_on_image,
    run_ocr_on_records,
    doctr_to_words_bboxes,
)
from docfusion.extraction import (
    assign_word_labels_from_fields,
    ExtractionModel,
    build_extraction_dataset,
    train_extraction_model,
    extract_fields_from_document,
)
from docfusion.pipeline import DocumentPipeline

__all__ = [
    "load_jsonl",
    "save_jsonl",
    "resolve_image_path",
    "iter_records_with_images",
    "normalize_total",
    "normalize_date",
    "clean_vendor",
    "clean_record_fields",
    "build_cleaned_records",
    "get_device",
    "create_predictor",
    "run_ocr_on_image",
    "run_ocr_on_records",
    "doctr_to_words_bboxes",
    "assign_word_labels_from_fields",
    "ExtractionModel",
    "build_extraction_dataset",
    "train_extraction_model",
    "extract_fields_from_document",
    "DocumentPipeline",
]
