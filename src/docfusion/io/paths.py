"""Path resolution for document and image paths."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator


def resolve_image_path(record: dict, base_dir: Path | str) -> Path:
    """
    Resolve image path from a record. record['image_path'] is relative to base_dir.
    """
    base_dir = Path(base_dir)
    rel = record.get("image_path") or ""
    return (base_dir / rel).resolve()


def iter_records_with_images(
    records: list[dict], base_dir: Path | str
) -> Iterator[tuple[dict, Path]]:
    """Yield (record, absolute_image_path) only when the image file exists."""
    base_dir = Path(base_dir)
    for rec in records:
        path = resolve_image_path(rec, base_dir)
        if path.exists():
            yield rec, path
