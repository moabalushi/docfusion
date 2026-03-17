"""Dataset and builders for LayoutLMv3 extraction training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docfusion.extraction.encoding import encode_words_boxes, normalize_bbox_to_1000
from docfusion.extraction.labeler import LABEL_TO_ID, assign_word_labels_from_fields


class DocumentExtractionDataset:
    """
    PyTorch Dataset for LayoutLMv3 token classification from (words, bboxes, labels).
    Notebook-style: one label per word, padded to max_length with -100 (no subword alignment).
    """

    def __init__(
        self,
        samples: list[dict],
        tokenizer: Any,
        image_dir: Path | str,
        max_length: int = 512,
        image_size: tuple[int, int] = (224, 224),
    ):
        """
        samples: list of {
            "id", "image_path", "words": [...], "bboxes": [...], "labels": ["S-VENDOR", "O", ...]
        }
        """
        from torchvision import transforms

        self.samples = [s for s in samples if s.get("words") and s.get("labels")]
        self.tokenizer = tokenizer
        self.image_dir = Path(image_dir)
        self.max_length = max_length
        self.label_to_id = LABEL_TO_ID
        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        import torch

        sample = self.samples[idx]
        words = sample["words"]
        bboxes = sample["bboxes"]
        labels = sample["labels"]
        image_path = self.image_dir / (sample.get("image_path") or sample.get("image_rel", ""))

        if not image_path.exists():
            image_path = self.image_dir / sample["id"] if "id" in sample else image_path

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (255, 255, 255))
        img_w, img_h = image.size
        image = self.transform(image)

        norm_bboxes = []
        for b in bboxes[: len(words)]:
            if len(b) >= 4:
                norm_bboxes.append(normalize_bbox_to_1000(b, img_w, img_h))
            else:
                norm_bboxes.append([0, 0, 100, 20])
        while len(norm_bboxes) < len(words):
            norm_bboxes.append([0, 0, 100, 20])
        norm_bboxes = norm_bboxes[: len(words)]

        try:
            enc = self.tokenizer(
                words,
                boxes=norm_bboxes,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
                is_split_into_words=True,
            )
        except TypeError:
            enc = encode_words_boxes(
                self.tokenizer, words, norm_bboxes, self.max_length,
            )
        word_ids = enc.get("word_ids")
        if word_ids is None and hasattr(enc, "word_ids"):
            try:
                word_ids = enc.word_ids(0)
            except Exception:
                word_ids = None
        if word_ids is None:
            enc = encode_words_boxes(
                self.tokenizer, words, norm_bboxes, self.max_length,
            )
            word_ids = enc.get("word_ids")

        n_labels = len(labels)
        if word_ids is not None:
            token_label_ids = []
            for i, wid in enumerate(word_ids):
                if wid is None:
                    token_label_ids.append(-100)
                elif wid < n_labels and (i == 0 or word_ids[i - 1] != wid):
                    token_label_ids.append(self.label_to_id.get(labels[wid], 0))
                else:
                    token_label_ids.append(-100)
            pad_len = self.max_length - len(token_label_ids)
            token_label_ids = token_label_ids[: self.max_length] + [-100] * max(0, pad_len)
        else:
            label_ids = [self.label_to_id.get(l, 0) for l in labels[: self.max_length]]
            token_label_ids = label_ids + [-100] * (self.max_length - len(label_ids))
        labels_tensor = torch.tensor(token_label_ids, dtype=torch.long)

        bbox_tensor = enc["bbox"].squeeze(0)
        if bbox_tensor.size(0) < self.max_length:
            padding = torch.zeros((self.max_length - bbox_tensor.size(0), 4), dtype=torch.long)
            bbox_tensor = torch.cat([bbox_tensor, padding], dim=0)

        return {
            "input_ids": enc["input_ids"].squeeze(0).long(),
            "attention_mask": enc["attention_mask"].squeeze(0).long(),
            "bbox": bbox_tensor,
            "labels": labels_tensor,
            "pixel_values": image,
        }


def read_gt_boxes_from_file(path: Path) -> tuple[list[str], list[list[float]]]:
    """
    Read SROIE-style GT box file: one line per text line, format
    x0,y0,x1,y1,x2,y2,x3,y3,text (text may contain commas).
    Returns (words, bboxes) at word level: each line is split by space,
    each word gets the line bbox [x0, y0, x2, y2].
    """
    words: list[str] = []
    bboxes: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 9:
                continue
            try:
                x0, y0, x1, y1, x2, y2, x3, y3 = (
                    int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]),
                    int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]),
                )
            except (ValueError, IndexError):
                continue
            text = ",".join(parts[8:]).strip()
            if not text:
                continue
            line_bbox = [float(x0), float(y0), float(x2), float(y2)]
            for word in text.split():
                if word:
                    words.append(word)
                    bboxes.append(line_bbox)
    return words, bboxes


def build_extraction_dataset(
    records: list[dict],
    image_dir: Path | str,
    tokenizer: Any,
    max_length: int = 512,
    *,
    box_dir: Path | str | None = None,
) -> DocumentExtractionDataset:
    """
    Build extraction dataset from records. When box_dir is set and a record has
    a GT box file (box_dir / "{id}.txt"), use those words/bboxes; otherwise use
    _ocr_words and _ocr_bboxes (line-grouped). Labels come from fields via
    assign_word_labels_from_fields.
    """
    from docfusion.preprocessing import group_words_into_lines

    image_dir = Path(image_dir)
    box_dir = Path(box_dir) if box_dir else None

    samples = []
    for rec in records:
        doc_id = rec.get("id")
        fields = (rec.get("fields") or {}).copy()
        words: list[str]
        bboxes: list[list[float]]

        gt_box_path = None
        if box_dir and doc_id is not None:
            gt_box_path = box_dir / f"{doc_id}.txt"
        if gt_box_path is not None and gt_box_path.exists():
            words, bboxes = read_gt_boxes_from_file(gt_box_path)
            if not words or len(bboxes) < len(words):
                continue
            bboxes = bboxes[: len(words)]
        else:
            words = rec.get("_ocr_words") or []
            bboxes = rec.get("_ocr_bboxes") or []
            if not words or len(bboxes) < len(words):
                continue
            bboxes = bboxes[: len(words)]
            bboxes = group_words_into_lines(words, bboxes)

        labels = assign_word_labels_from_fields(words, fields, bboxes=bboxes)
        if not labels:
            continue
        samples.append({
            "id": doc_id,
            "image_path": rec.get("image_path"),
            "image_rel": rec.get("image_path"),
            "words": words,
            "bboxes": bboxes,
            "labels": labels,
        })
    return DocumentExtractionDataset(
        samples,
        tokenizer=tokenizer,
        image_dir=image_dir,
        max_length=max_length,
    )
