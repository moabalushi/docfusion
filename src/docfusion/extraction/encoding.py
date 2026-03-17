"""LayoutLMv3 encoding: bbox normalization and word/box tokenization."""

from __future__ import annotations

from typing import Any


def normalize_bbox_to_1000(
    bbox: list[float], img_width: int | float, img_height: int | float
) -> list[int]:
    """Scale bbox [x0,y0,x1,y1] to 0-1000 range for LayoutLMv3."""
    if img_width <= 0:
        img_width = 1
    if img_height <= 0:
        img_height = 1
    return [
        int(bbox[0] * 1000 / img_width),
        int(bbox[1] * 1000 / img_height),
        int(bbox[2] * 1000 / img_width),
        int(bbox[3] * 1000 / img_height),
    ]


def encode_words_boxes(
    tokenizer: Any,
    words: list[str],
    norm_bboxes: list[list[int]],
    max_length: int,
    *,
    label_to_id: dict | None = None,
    labels: list[str] | None = None,
) -> dict:
    """
    Encode words and boxes without is_split_into_words. Repeats each word's box for every subword.
    If labels and label_to_id are provided, returns token-aligned labels (first subword gets label, rest -100).
    """
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    input_ids = [cls_id] if cls_id is not None else []
    bbox_list = [[0, 0, 0, 0]] * (1 if cls_id is not None else 0)
    token_labels = [-100] * (1 if cls_id is not None else 0) if labels and label_to_id else None
    word_ids_list: list[int | None] = [None] * (1 if cls_id is not None else 0)
    for i, (w, box) in enumerate(zip(words, norm_bboxes)):
        out = tokenizer(
            [w],
            boxes=[box],
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        raw_ids = out["input_ids"]
        if raw_ids and isinstance(raw_ids[0], (list, tuple)):
            ids = raw_ids[0]
        else:
            ids = raw_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        else:
            ids = list(ids)
        ids = [int(x) for x in ids]
        input_ids.extend(ids)
        n_subwords = len(ids)
        bbox_list.extend([box] * n_subwords)
        if token_labels is not None and label_to_id and i < len(labels):
            lid = label_to_id.get(labels[i], 0)
            token_labels.append(lid)
            token_labels.extend([-100] * (n_subwords - 1))
        word_ids_list.extend([i] * n_subwords)
    if sep_id is not None:
        input_ids.append(sep_id)
        bbox_list.append([0, 0, 0, 0])
        if token_labels is not None:
            token_labels.append(-100)
        word_ids_list.append(None)
    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        bbox_list = bbox_list[:max_length]
        word_ids_list = word_ids_list[:max_length]
        if token_labels is not None:
            token_labels = token_labels[:max_length]
    pad_len = max_length - len(input_ids)
    attention_mask = [1] * len(input_ids) + [0] * pad_len
    input_ids = input_ids + [pad_id] * pad_len
    bbox_list = bbox_list + [[0, 0, 0, 0]] * pad_len
    word_ids_list = word_ids_list + [None] * pad_len
    if token_labels is not None:
        token_labels = token_labels + [-100] * pad_len
    out = {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        "bbox": torch.tensor([bbox_list], dtype=torch.long),
    }
    if token_labels is not None:
        out["labels"] = torch.tensor(token_labels, dtype=torch.long)
    out["word_ids"] = word_ids_list
    return out
