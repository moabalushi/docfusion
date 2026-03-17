"""
OCR engine using DocTR (PyTorch backend, CUDA when available).
Produces word-level text and bounding boxes for downstream extraction.
Supports disk cache under work/ocr_cache/train and work/ocr_cache/test.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_TF", "0")

# Use project models dir for offline cache (DocTR/HF weights)
try:
    from docfusion.config import MODELS_DIR
    _cache = MODELS_DIR / "hf_cache"
    if _cache.parent.exists():
        os.environ.setdefault("HF_HOME", str(_cache))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(_cache))
except Exception:
    pass


def get_device() -> str:
    """Return torch device. GPU-only: always use cuda."""
    return "cuda"


def create_predictor(device: str | None = None) -> Any:
    """Create DocTR OCR predictor on the given device (default: auto)."""
    from doctr.io import DocumentFile  # noqa: F401
    from doctr.models import ocr_predictor
    import torch
    # GPU-only: always run OCR on cuda unless caller overrides with a different device string.
    dev = device or get_device()
    predictor = ocr_predictor(pretrained=True)
    predictor = predictor.to(torch.device(dev))
    return predictor


def doctr_to_words_bboxes(
    doc: Any,
    page_width: int | float = 1,
    page_height: int | float = 1,
) -> tuple[list[str], list[list[float]]]:
    """
    Convert DocTR document to (words, bboxes).
    DocTR geometry: ((xmin, ymin), (xmax, ymax)); may be normalized 0–1.
    Returns pixel-scale [x0, y0, x1, y1] when page_width/height are image dimensions.
    """
    words: list[str] = []
    bboxes: list[list[float]] = []
    if not getattr(doc, "pages", None):
        return words, bboxes
    page = doc.pages[0]
    for block in getattr(page, "blocks", []) or []:
        for line in getattr(block, "lines", []) or []:
            for word in getattr(line, "words", []) or []:
                val = getattr(word, "value", None) or ""
                if not val:
                    continue
                words.append(val)
                geom = getattr(word, "geometry", None)
                if geom and len(geom) >= 2:
                    p0, p1 = geom[0], geom[1]
                    x0 = min(p0[0], p1[0]) * page_width
                    y0 = min(p0[1], p1[1]) * page_height
                    x1 = max(p0[0], p1[0]) * page_width
                    y1 = max(p0[1], p1[1]) * page_height
                    bboxes.append([float(x0), float(y0), float(x1), float(y1)])
                else:
                    bboxes.append([0.0, 0.0, 100.0, 20.0])
    return words, bboxes


_CACHE_FILENAME = "ocr_cache.jsonl"


def _image_content_hash(image_path: Path) -> str:
    """SHA256 hash of image file content for cache key."""
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ocr_cache_file(cache_dir: Path) -> Path:
    """Path to the single .jsonl cache file for this cache dir."""
    return cache_dir / _CACHE_FILENAME


def _load_ocr_cache_index(cache_path: Path) -> dict[str, dict]:
    """Load full cache .jsonl into a dict keyed by content hash. Empty dict if file missing."""
    index: dict[str, dict] = {}
    if not cache_path.exists():
        return index
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            key = data.get("hash")
            if key is not None:
                index[key] = {"words": data.get("words") or [], "bboxes": data.get("bboxes") or []}
    return index


def _get_from_ocr_cache(
    index: dict[str, dict],
    content_hash: str,
    page_width: int | float,
    page_height: int | float,
) -> tuple[list[str], list[list[float]]] | None:
    """Return (words, pixel bboxes) from index if present, else None."""
    entry = index.get(content_hash)
    if not entry:
        return None
    words = entry.get("words") or []
    bboxes_norm = entry.get("bboxes") or []
    bboxes = [
        [x0 * page_width, y0 * page_height, x1 * page_width, y1 * page_height]
        for x0, y0, x1, y1 in bboxes_norm
    ]
    return words, bboxes


def _append_ocr_cache(
    cache_path: Path,
    content_hash: str,
    words: list[str],
    bboxes_normalized: list[list[float]],
) -> None:
    """Append one entry to the cache .jsonl file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {"hash": content_hash, "words": words, "bboxes": bboxes_normalized},
        ensure_ascii=False,
    ) + "\n"
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(line)


def run_ocr_on_image(predictor: Any, image_path: Path | str) -> Any:
    """Run DocTR OCR on a single image path; returns DocTR document."""
    from doctr.io import DocumentFile
    doc = DocumentFile.from_images(str(image_path))
    return predictor(doc)


def run_ocr_on_image_bytes(
    predictor: Any,
    image_bytes: bytes,
    page_width: int = 1,
    page_height: int = 1,
    suffix: str = ".jpg",
) -> tuple[list[str], list[list[float]]]:
    """
    Run OCR on in-memory image bytes (e.g. Streamlit upload).
    Returns (words, bboxes) in pixel coordinates using page_width/page_height.
    Uses delete=False so another process (DocTR) can open the file on Windows.
    """
    import tempfile
    from doctr.io import DocumentFile
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(image_bytes)
        f.flush()
        path = f.name
    try:
        doc = DocumentFile.from_images(path)
        doc = predictor(doc)
        return doctr_to_words_bboxes(doc, page_width=page_width, page_height=page_height)
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


def run_ocr_on_records(
    records: list[dict],
    base_dir: Path | str,
    predictor: Any | None = None,
    *,
    device: str | None = None,
    max_images: int | None = None,
    cache_dir: Path | str | None = None,
) -> list[dict]:
    """
    Run OCR on each record that has an existing image; attach _ocr_words and _ocr_bboxes.
    If cache_dir is set (e.g. work/ocr_cache/train or work/ocr_cache/test), skip OCR
    for images already present in the cache .jsonl and load from it instead.
    """
    from PIL import Image
    from tqdm import tqdm

    if predictor is None:
        predictor = create_predictor(device)
    base_dir = Path(base_dir)
    cache_dir = Path(cache_dir) if cache_dir else None
    # Build list of (record, image_path) for records with existing images
    to_process = []
    for rec in records:
        img_path = base_dir / (rec.get("image_path") or "")
        if img_path.exists():
            to_process.append((rec, img_path))
            if max_images is not None and len(to_process) >= max_images:
                break
    cache_path = _ocr_cache_file(cache_dir) if cache_dir is not None else None
    cache_index = _load_ocr_cache_index(cache_path) if cache_path is not None else {}
    for rec, img_path in tqdm(to_process, desc="OCR", unit="img"):
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            w, h = 1, 1
        content_hash = _image_content_hash(img_path) if cache_dir is not None else None
        if cache_dir is not None and content_hash is not None:
            cached = _get_from_ocr_cache(cache_index, content_hash, page_width=w, page_height=h)
            if cached is not None:
                rec["_ocr_words"], rec["_ocr_bboxes"] = cached
                continue
        doc = run_ocr_on_image(predictor, img_path)
        words, bboxes = doctr_to_words_bboxes(doc, page_width=w, page_height=h)
        rec["_ocr_words"] = words
        rec["_ocr_bboxes"] = bboxes
        if cache_dir is not None and content_hash is not None:
            words_norm, bboxes_norm = doctr_to_words_bboxes(doc, page_width=1, page_height=1)
            _append_ocr_cache(cache_path, content_hash, words_norm, bboxes_norm)
            cache_index[content_hash] = {"words": words_norm, "bboxes": bboxes_norm}
    return records
