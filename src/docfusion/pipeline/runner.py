"""
Unified document pipeline: load → OCR → (train extraction model or extract) → output.
Combines document understanding and structured field extraction in one flow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from docfusion.config import OCR_CACHE_ROOT
from docfusion.io import load_jsonl, save_jsonl
from docfusion.ocr import create_predictor, run_ocr_on_records
from docfusion.preprocessing import build_cleaned_records, group_words_into_lines
from docfusion.extraction import (
    ExtractionModel,
    build_extraction_dataset,
    train_extraction_model,
    extract_fields_from_document,
)


def predict_single_document(
    words: list[str],
    bboxes: list[list[float]],
    img_width: int,
    img_height: int,
    model: ExtractionModel,
    *,
    image: Any | None = None,
    return_word_level: bool = False,
    return_line_level: bool = False,
) -> dict[str, Any]:
    """
    Run extraction on one document (same logic as mass prediction).
    Uses same steps: trim bboxes to len(words), group into lines, model.extract().
    """
    # Preserve original word boxes for font-size features.
    orig_bboxes = bboxes[: len(words)]
    word_height_by_idx: dict[int, float] = {}
    word_bbox_by_idx: dict[int, tuple[float, float, float, float]] = {}
    for i, b in enumerate(orig_bboxes):
        if b and len(b) >= 4:
            word_height_by_idx[i] = float(max(1e-6, float(b[3]) - float(b[1])))
            word_bbox_by_idx[i] = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    bboxes = group_words_into_lines(words, orig_bboxes)
    return model.extract(
        words,
        bboxes,
        img_width,
        img_height,
        word_height_by_idx=word_height_by_idx,
        word_bbox_by_idx=word_bbox_by_idx,
        return_word_level=return_word_level,
        return_line_level=return_line_level,
    )


class DocumentPipeline:
    """
    Production document pipeline: understanding + extraction.
    - Train: load train.jsonl → OCR (DocTR GPU) → assign labels → train LayoutLMv3 → save model + stats.
    - Predict: load model → OCR on images → extract vendor/date/total → write predictions JSONL.
    """

    def __init__(
        self,
        *,
        ocr_device: str | None = None,
    ):
        self.ocr_device = ocr_device

    def train(
        self,
        train_dir: str | Path,
        work_dir: str | Path,
        *,
        extraction_epochs: int = 15,
        extraction_batch_size: int = 4,
    ) -> dict[str, Any]:
        """
        Run full training: load data, run OCR on all records, train extraction model on OCR data,
        write cleaned data and stats. Box directory is not used; bboxes come from OCR only.
        """
        train_dir = Path(train_dir)
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        train_jsonl = train_dir / "train.jsonl"
        if not train_jsonl.exists():
            raise FileNotFoundError(f"Expected {train_jsonl}")

        records = load_jsonl(train_jsonl)
        if not records:
            raise ValueError("train.jsonl is empty")

        ocr_cache_dir = OCR_CACHE_ROOT / "train"
        run_ocr_on_records(
            records,
            train_dir,
            predictor=None,
            device=self.ocr_device,
            max_images=None,
            cache_dir=ocr_cache_dir,
        )

        cleaned = build_cleaned_records(records)
        cleaned_path = work_dir / "cleaned_train.jsonl"
        save_jsonl(cleaned, cleaned_path)

        stats = self._compute_stats(records, cleaned)
        stats["train_dir"] = str(train_dir)
        stats["work_dir"] = str(work_dir)
        stats["cleaned_jsonl"] = str(cleaned_path)
        stats["num_records"] = len(records)
        stats["num_cleaned"] = len(cleaned)
        stats["num_with_ocr"] = sum(1 for r in records if "_ocr_words" in r)

        stats_path = work_dir / "pipeline_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        model_dir = work_dir / "extraction_model"
        if stats["num_with_ocr"] <= 0:
            raise RuntimeError("OCR produced no words/bboxes; cannot train extraction model.")
        from docfusion.config import get_layoutlmv3_base_path, layoutlmv3_base_available
        from transformers import LayoutLMv3Tokenizer
        if not layoutlmv3_base_available():
            raise FileNotFoundError(
                "LayoutLMv3 base not found. Run: python scripts/download_models.py"
            )
        tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(get_layoutlmv3_base_path()))
        dataset = build_extraction_dataset(records, train_dir, tokenizer, box_dir=None)
        if len(dataset) <= 0:
            raise RuntimeError("Extraction dataset is empty; cannot train extraction model.")
        train_extraction_model(
            dataset,
            model_dir,
            tokenizer=tokenizer,
            num_epochs=extraction_epochs,
            batch_size=extraction_batch_size,
        )
        stats["extraction_model_dir"] = str(model_dir)

        return stats

    def predict(
        self,
        model_dir: str | Path,
        data_dir: str | Path,
        out_path: str | Path,
    ) -> None:
        """
        Run extraction on data_dir (test.jsonl + images); write predictions JSONL to out_path.
        Each line: {"id", "vendor", "date", "total", ...} (competition format may add is_forged later).
        """
        model_dir = Path(model_dir)
        data_dir = Path(data_dir)
        out_path = Path(out_path)

        test_jsonl = data_dir / "test.jsonl"
        if not test_jsonl.exists():
            raise FileNotFoundError(f"Expected {test_jsonl}")

        records = load_jsonl(test_jsonl)
        if not records:
            raise ValueError("test.jsonl is empty")

        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"Extraction model not found at: {model_dir}")
        model = ExtractionModel(model_dir=model_dir, device=self.ocr_device or None)

        ocr_cache_dir = OCR_CACHE_ROOT / "test"
        run_ocr_on_records(
            records,
            data_dir,
            predictor=create_predictor(self.ocr_device),
            max_images=None,
            cache_dir=ocr_cache_dir,
        )

        predictions = []
        for rec in tqdm(records, desc="Predict", unit="doc"):
            words = rec.get("_ocr_words")
            bboxes = rec.get("_ocr_bboxes")
            if not words or not bboxes:
                raise RuntimeError(f"Missing OCR results for record id={rec.get('id')!r}")

            from PIL import Image
            img_path = data_dir / (rec.get("image_path") or "")
            w, h = (1000, 1000)
            image = None
            if img_path.exists():
                with Image.open(img_path) as im:
                    w, h = im.size
                    try:
                        image = im.copy()
                    except Exception:
                        image = None
            full = predict_single_document(words, bboxes, w, h, model, image=image)
            pred = {
                "id": rec["id"],
                "vendor": full.get("vendor"),
                "date": full.get("date"),
                "total": full.get("total"),
                "is_forged": 0,
            }
            predictions.append(pred)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(predictions, out_path)

    def _compute_stats(
        self,
        raw_records: list[dict],
        cleaned_records: list[dict],
    ) -> dict[str, Any]:
        """Compute EDA-style stats."""
        totals = [r["total"] for r in cleaned_records if r.get("total") is not None]
        vendors = [r["vendor"] for r in cleaned_records if r.get("vendor")]
        dates = [r["date"] for r in cleaned_records if r.get("date")]

        total_count = len(totals)
        total_mean = sum(totals) / total_count if total_count else None
        total_min = min(totals) if totals else None
        total_max = max(totals) if totals else None

        vendor_counts: dict[str, int] = {}
        for v in vendors:
            vendor_counts[v] = vendor_counts.get(v, 0) + 1
        top_vendors = sorted(vendor_counts.items(), key=lambda x: -x[1])[:20]

        return {
            "total_count": total_count,
            "total_mean": total_mean,
            "total_min": total_min,
            "total_max": total_max,
            "vendor_count": len(vendor_counts),
            "top_vendors": top_vendors,
            "date_count": len(dates),
        }
