"""Structured field extraction (LayoutLMv3 token classification)."""

from docfusion.extraction.labeler import assign_word_labels_from_fields
from docfusion.extraction.layoutlmv3 import (
    ExtractionModel,
    build_extraction_dataset,
    train_extraction_model,
    extract_fields_from_document,
)

__all__ = [
    "assign_word_labels_from_fields",
    "ExtractionModel",
    "build_extraction_dataset",
    "train_extraction_model",
    "extract_fields_from_document",
]
