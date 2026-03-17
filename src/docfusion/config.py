"""
Model and asset paths for offline use.
All transformer/OCR models are loaded from the project models directory when present.
"""

from __future__ import annotations

import os
from pathlib import Path

# Project root: directory containing run.py (parent of src/)
def _project_root() -> Path:
    # From docfusion package: __file__ is .../src/docfusion/config.py -> parent.parent = src, parent.parent.parent = ML
    p = Path(__file__).resolve().parent.parent.parent
    if (p / "src" / "docfusion").exists():
        return p
    # Fallback: cwd or env
    return Path(os.environ.get("DOCFUSION_PROJECT_ROOT", os.getcwd()))

PROJECT_ROOT = _project_root()
MODELS_DIR = PROJECT_ROOT / "models"
LAYOUTLMV3_BASE_DIR = MODELS_DIR / "layoutlmv3-base"
DOCTR_CACHE_DIR = MODELS_DIR / "doctr"
# OCR cache: work/ocr_cache/train and work/ocr_cache/test (shared, not under pipeline work_dir)
OCR_CACHE_ROOT = PROJECT_ROOT / "work" / "ocr_cache"


def get_layoutlmv3_base_path() -> Path:
    """Path to LayoutLMv3 base tokenizer and config (offline). Must run download_models first."""
    return LAYOUTLMV3_BASE_DIR


def layoutlmv3_base_available() -> bool:
    """True if local LayoutLMv3 base model exists (config.json present)."""
    return (LAYOUTLMV3_BASE_DIR / "config.json").exists()


def get_doctr_cache_path() -> Path:
    """Path where DocTR weights can be stored for offline use (optional)."""
    return DOCTR_CACHE_DIR
